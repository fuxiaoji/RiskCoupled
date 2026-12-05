"""Validation-selected extreme severity on archived genuine reverse prefixes."""
import argparse
import json
import time

import numpy as np
import torch

from rc3kernel import ROOT,SEEDS
from experiment import model_for,ident_model,cached,severity_data,load_severity
from extreme import ExtremeHead,tilted_components,tilted_logprob
from severity import severity_logprob

KINDS=('static','context','refit','joint_tail')


def weights_file(n,seed,kind):
    return ROOT/'results'/f'extreme_{n}_{seed}_{kind}.pt'


def load_extreme(n,seed,features,kind):
    model=ExtremeHead(features,kind).cuda().eval()
    model.load_state_dict(torch.load(weights_file(n,seed,kind),map_location='cuda',weights_only=True))
    return model


def selected(n,seeds=SEEDS):
    vals=[json.loads((ROOT/'results'/f'validation_{n}_{seed}.json').read_text()) for seed in seeds]
    choices=set.intersection(*(set(v) for v in vals))
    ranking={k:float(np.mean([v[k]['best'] for v in vals])) for k in sorted(choices)}
    result=dict(selected=min(ranking,key=ranking.get),ranking=ranking,seeds=list(seeds))
    (ROOT/'results'/f'selected_{n}.json').write_text(json.dumps(result,indent=2))
    return result['selected']


def batch(data,indices,x,y,ids,prior):
    idx=data['index'][indices].cuda()
    p=data['reference'].shape[1]
    h=x[idx,:-1].repeat_interleave(p,0)
    label=y[idx].repeat_interleave(p,0)
    m=label[:,-1]
    gt=label[:,:-1]
    flags=gt<2
    ref=data['reference'][indices].reshape(-1,len(ids)-1,7).cuda().float()
    with torch.no_grad():
        g,w=prior(h,ids[:-1],m,flags,ref)
    return h,m,gt,flags,g,w,data['weight'][indices].cuda()


def objective(head,b,ids,threshold,tail_weight):
    h,m,y,f,g,w,log_mass=b
    if head is None:
        lp=severity_logprob(g,w,y)
        aux=0.
    else:
        g,w,j=head(h,ids[:-1],m,f,g,w)
        comp=tilted_components(g,w,j)
        lp=tilted_logprob(g,w,j,y,comp)
        aux=0.
        if tail_weight:
            prob=(comp[0][:,:,threshold:].sum((1,2))*torch.exp(-comp[1])).reshape(log_mass.shape)
            risk=(log_mass.softmax(-1)*prob).sum(-1)
            target=((y.reshape(*log_mass.shape,y.shape[-1])[:,0]==0).sum(-1)>=threshold).float()
            aux=tail_weight*(risk-target).square().mean()
    log_cond=(lp.reshape(log_mass.shape)+log_mass).logsumexp(-1)-log_mass.logsumexp(-1)
    fit=-log_cond.mean()/y.shape[-1]
    return fit,fit+aux


def run(n,seed,budget):
    root=ROOT/'results'
    dest=root/f'validation_{n}_{seed}.json'
    records=json.loads(dest.read_text()) if dest.exists() else {}
    panel,x,y,ids,base=model_for(n,seed,'rolling')
    identity=ident_model(n,seed,'rolling',x.shape[-1])
    prior=load_severity(n,seed,'rolling',12,x.shape[-1],'modes')
    train_raw=cached(n,seed,'rolling',12,0,6,x,y,ids,panel,base)
    val_raw=cached(n,seed,'rolling',12,1,32 if n==64 else 24,x,y,ids,panel,base)
    tr,va=(severity_data(v,identity,x,y,ids) for v in (train_raw,val_raw))
    del train_raw,val_raw,base,identity
    threshold=max(2,int(np.ceil(np.quantile((panel['y'][panel['split']==0,:-1]==0).sum(-1),.92))))
    def validation(net):
        with torch.no_grad():
            losses=[]
            for idx in torch.arange(len(va['index'])).split(16):
                v,_=objective(net,batch(va,idx,x,y,ids,prior),ids,threshold,0.)
                losses.append((len(idx),float(v)))
        return np.average([q[1] for q in losses],weights=[q[0] for q in losses]).item()

    if 'modes' not in records:
        records['modes']=dict(best=validation(None),parameters=0,curve=[],seconds=0.,threshold=threshold)
    for kind in KINDS:
        if kind in records:
            continue
        torch.manual_seed(seed+1460)
        g=torch.Generator().manual_seed(seed+4894)
        head=ExtremeHead(x.shape[-1],kind).cuda()
        if kind=='joint_tail' and weights_file(n,seed,'refit').exists():
            head.load_state_dict(torch.load(weights_file(n,seed,'refit'),map_location='cuda',weights_only=True))
        lr={'static':.014,'context':.003,'refit':.002,'joint_tail':.0012}[kind]
        max_steps={'static':min(240,budget),'context':min(480,budget),'refit':budget,'joint_tail':min(360,budget)}[kind]
        opt=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.025)
        best=float('inf')
        log=[]
        start=time.perf_counter()
        for i in range(max_steps+1):
            if i%60==0 or i==max_steps:
                head.eval()
                score=validation(head)
                log.append([i,score])
                if score<best:
                    best=score
                    torch.save(head.state_dict(),weights_file(n,seed,kind))
                head.train()
            if i==max_steps:
                break
            idx=torch.randint(len(tr['index']),(24 if n==64 else 18,),generator=g)
            opt.zero_grad(set_to_none=True)
            _,loss=objective(head,batch(tr,idx,x,y,ids,prior),ids,threshold,.12 if kind=='joint_tail' else 0.)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite objective for {n} {seed} {kind}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
            opt.step()
        records[kind]=dict(best=best,parameters=sum(p.numel() for p in head.parameters()),curve=log,
                           seconds=time.perf_counter()-start,threshold=threshold)
        out=dest.with_suffix('.tmp')
        out.write_text(json.dumps(records,indent=2))
        out.replace(dest)
        print(n,seed,kind,best,round(records[kind]['seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--budget',type=int,default=600)
    a=p.parse_args()
    torch.set_num_threads(3)
    for s in a.seeds:
        run(a.width,s,a.budget)
    selected(a.width,a.seeds)
