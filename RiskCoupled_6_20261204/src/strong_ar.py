"""Budget-extended full-sequence AR with exact two-order averaging."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from rc3kernel import ROOT,SEEDS,load,draw
from experiment import brier_events


class StrongAR(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.asset=nn.Embedding(129,16)
        self.token=nn.Embedding(8,14)
        self.history=nn.Sequential(nn.Linear(features+16,56),nn.SiLU(),nn.Linear(56,48),nn.SiLU())
        self.global_init=nn.Linear(144,128)
        self.recur=nn.GRU(62,128,batch_first=True)
        self.read=nn.Linear(128,7)

    def contexts(self,x,ids,reverse):
        hist=self.history(torch.cat((x,self.asset(ids)[None].expand(len(x),-1,-1)),-1))
        market=hist[:,-1:]
        assets=hist[:,:-1]
        pool=torch.cat((market[:,0],assets.mean(1),assets.std(1,unbiased=False)),-1)
        init=self.global_init(pool).tanh()[None]
        local=torch.cat((market,assets.flip(1) if reverse else assets),1)
        return local,init

    def logprob(self,x,ids,y,reverse=False,valid=None):
        local,init=self.contexts(x,ids,reverse)
        assets=y[:,:-1]
        target=torch.cat((y[:,-1:],assets.flip(1) if reverse else assets),1)
        shifted=torch.cat((target.new_full((len(y),1),7),target[:,:-1]),1)
        out,_=self.recur(torch.cat((local,self.token(shifted)),-1),init)
        logits=self.read(out)
        if valid is not None:
            s=valid[:,:-1].flip(1) if reverse else valid[:,:-1]
            logits=logits.masked_fill(~torch.cat((valid[:,-1:],s),1),-torch.inf)
        values=logits.log_softmax(-1)
        return values.gather(-1,target[...,None])[...,0].sum(-1),values[:,0]

    def mixture(self,x,ids,y):
        a,pa=self.logprob(x,ids,y)
        b,pb=self.logprob(x,ids,y,True)
        return torch.logaddexp(a,b)-np.log(2),torch.logaddexp(pa,pb)-np.log(2)

    @torch.inference_mode()
    def paths(self,x,ids,amount,rng,m=None,reverse=False,valid=None):
        h,init=self.contexts(x,ids,reverse)
        n=h.shape[1]
        h=h.repeat_interleave(amount,0)
        init=init.repeat_interleave(amount,1)
        prev=torch.full((len(h),),7,device=x.device,dtype=torch.long)
        items=[]
        if valid is not None:
            s=valid[:,:-1].flip(1) if reverse else valid[:,:-1]
            valid=torch.cat((valid[:,-1:],s),1).repeat_interleave(amount,0)
        for i in range(n):
            z,init=self.recur(torch.cat((h[:,i],self.token(prev)),-1)[:,None],init)
            logits=self.read(z[:,0])
            if valid is not None:
                logits=logits.masked_fill(~valid[:,i],-torch.inf)
            law=logits.softmax(-1)
            prev=m.repeat_interleave(amount) if i==0 and m is not None else draw(law,rng)
            items.append(prev)
        step=torch.stack(items,1).reshape(len(x),amount,n)
        stock=step[:,:,1:].flip(-1) if reverse else step[:,:,1:]
        return torch.cat((stock,step[:,:,:1]),-1)

    def draw(self,x,ids,amount,rng,m=None):
        # The macro law is the same for the two orders. Fixed allocation reduces Monte Carlo noise.
        return torch.cat((self.paths(x,ids,amount//2,rng,m),self.paths(x,ids,amount-amount//2,rng,m,True)),1)


@torch.inference_mode()
def sample_model(n,seed,paths,model,a,x,y,ids):
    rng=torch.Generator(device=x.device).manual_seed(seed+84633)
    use=np.flatnonzero(a['split']>0)
    out=[]
    scores=[]
    for at in range(0,len(use),6):
        ix=use[at:at+6]
        lab=y[ix]
        unconditional=model.draw(x[ix],ids,paths,rng)
        out.append(unconditional.to(torch.uint8).cpu().numpy())
        keep=a['split'][ix]==2
        if not keep.any():
            continue
        cond=model.draw(x[ix],ids,paths,rng,lab[:,-1])[:,:,:-1]
        q=cond<2
        g=q.sum(-1)
        target=(lab[:,:-1]<2).sum(-1)
        grid=torch.arange(n,device=y.device)
        rps=((g[...,None]<=grid).float().mean(1)-(target[:,None]<=grid).float()).square().mean(-1)
        lp,_=model.mixture(x[ix],ids,lab)
        tails=brier_events(q,cond,lab,torch.ones((len(ix),paths),device=lab.device))
        scores.append(torch.stack((-lp/n,rps,*tails),-1)[keep].cpu().numpy())
    dest=ROOT/'results'/f'tape_{n}_{seed}_arplus_{paths}.npz'
    np.savez_compressed(dest,tokens=np.concatenate(out),dates=a['dates'][use],slot=a['slot'][use],split=a['split'][use],labels=a['y'][use],raw=a['raw'][use])
    keep=use[a['split'][use]==2]
    np.savez_compressed(ROOT/'results'/f'arplus_{n}_{seed}_{paths}.npz',score=np.concatenate(scores),dates=a['dates'][keep],slot=a['slot'][keep],
                        metrics=('joint_nll','count_rps','distress_brier','distress_pair_brier','extreme_pair_brier','extreme_breadth_brier',
                                 'extreme_breadth_probability','extreme_breadth_observed'))


def fit(n,seed,budget,paths):
    if (ROOT/'results'/f'arplus_{n}_{seed}_{paths}.npz').exists():
        return
    a,x,y,ids=load(n,True)
    training=torch.as_tensor(np.flatnonzero(a['split']==0),device=x.device)
    validation=torch.as_tensor(np.flatnonzero(a['split']==1),device=x.device)
    torch.manual_seed(seed+7524)
    rng=torch.Generator(device=x.device).manual_seed(seed+5591)
    model=StrongAR(x.shape[-1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00145,weight_decay=.032)
    dest=ROOT/'results'/f'arplus_{n}_{seed}.pt'
    best=float('inf')
    record=[]
    start=time.perf_counter()
    for i in range(budget+1):
        if i%100==0 or i==budget:
            with torch.no_grad():
                score=torch.cat([-model.mixture(x[b],ids,y[b])[0]/n for b in validation.split(48)]).mean().item()
            record.append([i,score])
            if score<best:
                best=score
                torch.save(model.state_dict(),dest)
        if i==budget:
            break
        b=training[torch.randint(len(training),(48 if n==64 else 32,),device=x.device,generator=rng)]
        opt.zero_grad(set_to_none=True)
        (-model.logprob(x[b],ids,y[b],bool(i%2))[0].mean()/n).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
        opt.step()
    dest.with_suffix('.json').write_text(json.dumps(dict(best=best,validation=record,params=sum(p.numel() for p in model.parameters()),
                                                        seconds=time.perf_counter()-start),indent=2))
    model.load_state_dict(torch.load(dest,map_location='cuda',weights_only=True))
    sample_model(n,seed,paths,model.eval(),a,x,y,ids)
    print(n,seed,'AR extended',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--budget',type=int,default=1600)
    p.add_argument('--paths',type=int,default=384)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(3)
    for s in a.seeds:
        fit(a.width,s,a.budget,a.paths)
