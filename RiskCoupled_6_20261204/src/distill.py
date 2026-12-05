"""Train real and teacher-generated reverse bridges under the same budget."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from rc3kernel import ROOT,SEEDS,draw,score_count
from student import read,ScaleHead,scale_reference,observed_cell,summarize_prefix
from scale_fit import path as scale_path
from terminal import FrozenTerminal


def chain_file(n,seed,kind,steps):
    return ROOT/'results'/f'chain_{n}_{seed}_{kind}_{steps}.pt'


def teacher_samples(n,rows,device):
    files=sorted((ROOT/'results').glob(f'oof_{n}_?.npz'))
    if not files:
        raise ValueError('No predated teacher tapes.')
    mask=np.zeros(rows,dtype=np.int32)-1
    a=[]; b=[]
    offset=0
    for p in files:
        with np.load(p) as z:
            ids=z['indices']
            mask[ids]=np.arange(offset,offset+len(ids))
            offset+=len(ids)
            a.append(z['ar']); b.append(z['countfirst'])
    return (torch.from_numpy(mask).to(device),torch.from_numpy(np.concatenate(a)).to(device),
            torch.from_numpy(np.concatenate(b)).to(device))


def borrowed(y,ix,teachers,g):
    where,ar,count=teachers
    z=where[ix]
    i=torch.randint(ar.shape[1],(len(ix),),device=y.device,generator=g)
    r=torch.rand(len(ix),device=y.device,generator=g)
    j=z.clamp_min(0).long()
    what=torch.where((r<.65)[:,None],ar[j,i],count[j,i]).long()
    selected=(z>=0)&(torch.rand(len(ix),device=y.device,generator=g)<.55)
    return torch.where(selected[:,None],what,y[ix])


def terms(model,x,ids,slot,y,g,steps=None):
    state,s,t,bridge,truth=model.perturb(y,slot,g,steps)
    logits,phi,adapter,prev=model.read(model.forward_context(x,ids),state,slot,s,t,bridge)
    product=-(truth*prev.clamp_min(1e-30).log()).sum(-1).mean(-1)
    # The true D3PM posterior is sampled here, not reconstructed from a target token shortcut.
    p=draw(truth,g)
    market=p[:,-1]
    f=p[:,:-1]<2
    count=f.sum(-1)
    laws=model.laws(logits,adapter,market,slot,bridge)
    loglaw=laws.clamp_min(1e-30).log()
    positive=laws[...,:2].sum(-1).clamp_min(1e-30).log()
    negative=laws[...,2:].sum(-1).clamp_min(1e-30).log()
    identity_mass=torch.where(f,positive,negative)
    log_count,_=score_count((positive-negative).double(),count)
    identity=-(identity_mass.sum(-1)-log_count)/f.shape[1]
    grade=-(loglaw.gather(-1,p[:,:-1,None]).squeeze(-1)-identity_mass).mean(-1)
    _,norm,_=scale_reference(prev,phi,True)
    macro=-observed_cell(prev,phi,norm,market,count)
    return product,macro,identity,grade


def terminal_training(chain,head,term,x,ids,slot,y,steps,rng):
    b=len(y); p=2
    # Alternating training: sample the discrete history, then backpropagate
    # through the live terminal denoiser and normalized terminal table.
    with torch.no_grad():
        out=chain.generate_prefix(x,ids,slot,steps,p,rng)
    state,local=out[-2:]
    s=state[:,0].new_zeros(len(state))
    logit,phi,adapter,prev=chain.read(chain.forward_context(x,ids).repeat_interleave(p,0),state,local,s,s+12//steps)
    r=scale_reference(prev,phi)[0]
    z=(logit,phi,adapter,prev,state,local)
    table=head(head.encode(x).repeat_interleave(p,0),summarize_prefix(z),r).reshape(b,p,7,-1)
    n=y.shape[1]-1
    mark=y[:,-1]
    count=(y[:,:-1]<2).sum(-1)
    ix=torch.arange(b,device=y.device)
    row=table[ix,:,mark]
    cell=row[ix,:,count]
    label=y.repeat_interleave(p,0)
    i,g=term.logprob(chain,z,x[:,:-1].repeat_interleave(p,0),ids,label)
    joint=-(cell+(i+g).reshape(b,p)).logsumexp(1).mean()/n
    scale=-cell.logsumexp(1).mean()/n
    rps=(row.logsumexp(1).softmax(-1).cumsum(-1)[:,:-1]-(count[:,None]<=torch.arange(n,device=y.device)).float()).square().mean()
    return joint+.4*scale+.38*rps


def run(n,seed,kind,steps,budget):
    destination=chain_file(n,seed,kind,steps)
    if destination.with_suffix('.json').exists():
        return
    root=ROOT/'results'
    a,x,y,ids,slot,chain=read(n,seed)
    if steps!=12 and chain_file(n,seed,'structured',12).exists():
        chain.base.load_state_dict(torch.load(chain_file(n,seed,'structured',12),map_location='cuda',weights_only=True))
    te=teacher_samples(n,len(y),x.device) if kind in ('augmented','structured') else None
    rn=torch.Generator(device=x.device).manual_seed(8233+seed)
    training=torch.as_tensor(np.flatnonzero(a['split']==0),device=x.device)
    validation=torch.as_tensor(np.flatnonzero(a['split']==1),device=x.device)
    head=None; term=None
    if kind=='structured' and scale_path(n,seed,'prefix').exists():
        head=ScaleHead(x.shape[-1],n).cuda()
        source=scale_path(n,seed,'prefix',12)
        head.load_state_dict(torch.load(source,map_location='cuda',weights_only=True))
        term=FrozenTerminal(n,seed,x.shape[-1])
        for m in (term.anchor,term.grade,term.tail):
            m.requires_grad_(False)
    opt=torch.optim.AdamW(list(chain.base.parameters())+(list(head.parameters()) if head else []),
                          lr=.00035 if steps==12 else .00024,weight_decay=.03)
    record=[]
    best=float('inf')
    start=time.perf_counter()
    for step in range(budget+1):
        if step%100==0 or step==budget:
            chain.eval()
            vg=torch.Generator(device=x.device).manual_seed(7841+seed)
            with torch.no_grad():
                pane=torch.cat([torch.stack(terms(chain,x[b],ids,slot[b],y[b],vg,steps),-1) for b in validation.split(24)],0).mean(0).tolist()
            criterion=.4*pane[0]+pane[1]/n+pane[2]+pane[3]
            record.append([step,*pane])
            if criterion<best:
                best=criterion
                torch.save(chain.base.state_dict(),destination)
                if head:
                    torch.save(head.state_dict(),scale_path(n,seed,'live',steps))
            chain.train()
        if step==budget:
            break
        b=training[torch.randint(len(training),(30 if n==64 else 24,),device=x.device,generator=rn)]
        lab=y[b] if te is None else borrowed(y,b,te,rn)
        opt.zero_grad(set_to_none=True)
        p,macro,identity,grade=terms(chain,x[b],ids,slot[b],lab,rn,steps if steps!=12 else None)
        loss=.4*p.mean()+macro.mean()/n+identity.mean()+grade.mean()
        if kind=='structured':
            p2,m2,i2,g2=terms(chain,x[b],ids,slot[b],y[b],rn,steps if steps!=12 else None)
            # Additional actual-historical supervision anchors all three risk layers.
            loss=.68*loss+.32*(.3*p2.mean()+1.7*m2.mean()/n+1.06*i2.mean()+g2.mean())
            if head and step%8==0:
                b0=b[:min(10,len(b))]
                loss=loss+.5*terminal_training(chain,head,term,x[b0],ids,slot[b0],y[b0],steps,rn)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Invalid reverse loss {n} {seed} {kind} {step}')
        loss.backward()
        nn.utils.clip_grad_norm_(chain.parameters(),1.5)
        opt.step()
    destination.with_suffix('.json').write_text(json.dumps(dict(best=best,path=record,seconds=time.perf_counter()-start,
        optimizer_updates=budget,teacher_target_fraction='55 percent on eligible rows' if te else None,live_terminal=head is not None),indent=2))
    print(n,seed,kind,steps,best,round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--kinds',nargs='+',default=['real','augmented','structured'])
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--budget',type=int,default=650)
    a=p.parse_args()
    torch.set_num_threads(3)
    for kind in a.kinds:
        for seed in a.seeds:
            run(a.width,seed,kind,a.steps,a.budget)
