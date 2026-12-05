"""Train the terminal market-by-count table on actual reverse prefixes."""
import argparse
import json
import time

import numpy as np
import torch

from rc3kernel import ROOT,SEEDS
from student import read,ScaleHead,scale_reference,summarize_prefix
from terminal import FrozenTerminal


def path(n,s,kind,steps=12):
    return ROOT/'results'/f'scale_{n}_{s}_{kind}_{steps}.pt'


@torch.inference_mode()
def bank(n,seed,split,steps,ckpt=None):
    root=ROOT/'results'
    label='original' if ckpt is None else ckpt
    name=f'prefix_{n}_{seed}_{label}_{split}_{steps}.pt'
    f=root/name
    if f.exists():
        return torch.load(f,map_location='cpu',weights_only=True)
    a,x,y,ids,slot,chain=read(n,seed)
    if ckpt:
        chain.base.load_state_dict(torch.load(root/f'chain_{n}_{seed}_{ckpt}_{steps}.pt',map_location='cuda',weights_only=True))
    chain.eval()
    term=FrozenTerminal(n,seed,x.shape[-1])
    use=np.flatnonzero(a['split']==split)
    paths=(5 if n==64 else 4) if split==0 else 20
    refs=[]; features=[]; offsets=[]
    g=torch.Generator(device=x.device).manual_seed(seed+71213+55*split+steps)
    start=time.perf_counter()
    for ii in np.array_split(use,int(np.ceil(len(use)/24))):
        z=chain.generate_prefix(x[ii],ids,slot[ii],steps,paths,g)
        reference=scale_reference(z[3],z[1])[0]
        features.append(summarize_prefix(z).reshape(len(ii),paths,-1).half().cpu())
        refs.append(reference.reshape(len(ii),paths,7,n+1).half().cpu())
        target=y[ii].repeat_interleave(paths,0)
        ident,grade=term.logprob(chain,z,x[ii,:-1].repeat_interleave(paths,0),ids,target)
        offsets.append((ident+grade).reshape(len(ii),paths).half().cpu())
    result=dict(indices=torch.as_tensor(use),reference=torch.cat(refs),features=torch.cat(features),offset=torch.cat(offsets))
    torch.save(result,f)
    print('Bank',n,seed,label,split,steps,len(use),round(time.perf_counter()-start,1),flush=True)
    return result


def teacher(n,rows):
    root=ROOT/'results'
    result=torch.zeros((rows,7,n+1),dtype=torch.float16)
    eligible=torch.zeros(rows,dtype=torch.bool)
    for p in sorted(root.glob(f'oof_{n}_?.npz')):
        with np.load(p) as f:
            idx=f['indices']
            z=f['scale'].astype(np.float32)
            z=z/z.sum((1,2),keepdims=True)
            # The folded scale teacher is a proper full table; 65% of the
            # structured target comes from the empirical AR scenario law.
            ar=f['ar']
            w=np.zeros_like(z)
            np.add.at(w,(np.arange(len(idx))[:,None],ar[:,:,-1],(ar[:,:,:-1]<2).sum(-1)),1/ar.shape[1])
            result[idx]=torch.as_tensor((.35*z+.65*w).astype(np.float16))
            eligible[idx]=True
    return result,eligible


def losses(head,b,where,x,y,n,teacher=None,mode='prefix'):
    ids=b['indices'][where]
    ref=b['reference'][where].cuda().float()
    f=b['features'][where].cuda().float()
    offset=b['offset'][where].cuda().float()
    k=len(where)
    p=ref.shape[1]
    lbl=y[ids.cuda()]
    table=ref if head is None else head(head.encode(x[ids.cuda()]).repeat_interleave(p,0),f.flatten(0,1),
                                       ref.flatten(0,1),history_only=mode=='history_only').reshape(k,p,7,n+1)
    ix=torch.arange(k,device=y.device)
    m=lbl[:,-1]
    c=(lbl[:,:-1]<2).sum(-1)
    row=table[ix,:,m]
    lc=row[ix,:,c]
    coarse=-lc.logsumexp(1)+np.log(p)
    joint=-(lc+offset).logsumexp(1)+np.log(p)
    cond=row.logsumexp(1).softmax(-1).cumsum(-1)[:,:-1]
    rps=(cond-(c[:,None]<=torch.arange(n,device=y.device)).float()).square().mean(-1)
    if teacher is None:
        soft=0.
    else:
        dist,mask=teacher
        targets=dist[ids].float().cuda()
        flat=(table.logsumexp(1)-np.log(p)).flatten(1)
        v=mask[ids].float().cuda()
        soft=(-(targets.flatten(1)*flat).sum(-1)*v).sum()/v.sum().clamp_min(1)
    loss={'prefix':coarse.mean(),'supervised':.42*coarse.mean()+.58*soft,
          'joint':.32*coarse.mean()+.58*joint.mean()+3.5*rps.mean()+.18*soft,
          'history_only':.32*coarse.mean()+.58*joint.mean()+3.5*rps.mean()+.18*soft}[mode]
    return torch.stack((coarse,joint/n,rps),-1),loss


def fit(n,seed,steps,budget,kinds,ckpt=None):
    root=ROOT/'results'
    d,x,y,ids,slot,ch=read(n,seed)
    train=bank(n,seed,0,steps,ckpt)
    val=bank(n,seed,1,steps,ckpt)
    te=teacher(n,len(y)) if any(k!='prefix' for k in kinds) else None
    if te is not None and not te[1].any():
        raise ValueError('Out-of-fold teacher tape not available.')
    gen=torch.Generator().manual_seed(928+seed)
    def status(head,mode='prefix'):
        with torch.inference_mode():
            return torch.cat([losses(head,val,b,x,y,n,mode=mode)[0] for b in torch.arange(len(val['indices'])).split(24)]).mean(0).tolist()
    for mode in kinds:
        file=path(n,seed,(ckpt+'_' if ckpt else '')+mode,steps)
        if file.with_suffix('.json').exists():
            continue
        torch.manual_seed(seed+82171)
        m=ScaleHead(x.shape[-1],n).cuda()
        if ckpt and path(n,seed,mode,12).exists():
            m.load_state_dict(torch.load(path(n,seed,mode,12),map_location='cuda',weights_only=True))
        opt=torch.optim.AdamW(m.parameters(),lr=.0023 if not ckpt else .0012,weight_decay=.024)
        best=float('inf')
        history=[]
        start=time.perf_counter()
        for t in range(budget+1):
            if t%80==0 or t==budget:
                obs=status(m,mode)
                criterion=obs[1]+.08*obs[2]
                history.append([t,*obs])
                if criterion<best:
                    best=criterion
                    torch.save(m.state_dict(),file)
            if t==budget:
                break
            i=torch.randint(len(train['indices']),(72,),generator=gen)
            opt.zero_grad(set_to_none=True)
            _,q=losses(m,train,i,x,y,n,te,mode)
            q.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
            opt.step()
        file.with_suffix('.json').write_text(json.dumps(dict(reference=status(None),val=history,best=best,seconds=time.perf_counter()-start),indent=2))
        print('Scale',n,seed,mode,ckpt,steps,best,round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--kinds',nargs='+',default=['prefix','supervised','joint'])
    p.add_argument('--ckpt')
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--budget',type=int,default=640)
    a=p.parse_args()
    torch.set_num_threads(3)
    for s in a.seeds:
        fit(a.width,s,a.steps,a.budget,a.kinds,a.ckpt)
