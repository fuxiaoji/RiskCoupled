"""A direct normalized macro table for a separate system-level comparison."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from rc3kernel import ROOT,SEEDS,load


class Scale(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(features,48),nn.SiLU(),nn.Linear(48,32))
        self.global_head=nn.Sequential(nn.Linear(96,80),nn.SiLU(),nn.Linear(80,64),nn.SiLU())
        self.market=nn.Linear(64,7)
        self.mode=nn.Linear(64,7*3*3)
        self.perturb=nn.Linear(64,7*5)

    def forward(self,x):
        n=x.shape[1]-1
        y=self.local(x)
        h=self.global_head(torch.cat((y[:,-1],y[:,:-1].mean(1),y[:,:-1].std(1,unbiased=False)),-1))
        m=self.market(h).log_softmax(-1)
        means,concs,gate=self.mode(h).reshape(-1,7,3,3).unbind(-1)
        a=.006+.988*means.sigmoid()
        conc=1.+45*concs.sigmoid()
        left=(a*conc)[...,None]
        right=((1-a)*conc)[...,None]
        c=torch.arange(n+1,device=x.device,dtype=x.dtype)
        denom=torch.lgamma(c+1)+torch.lgamma(n-c+1)
        raw=torch.lgamma(left+c)+torch.lgamma(right+n-c)-denom
        count=(raw.log_softmax(-1)+gate.log_softmax(-1)[...,None]).logsumexp(-2)
        u=c/n
        basis=torch.stack((u,u.square(),u**3,(u-.33).relu(),(u-.66).relu()),0)
        count=(count+2*self.perturb(h).reshape(-1,7,5).tanh()@basis).log_softmax(-1)
        return m[...,None]+count


def weigh(q,y):
    d=y.shape[-1]-1
    k=y[:,-1]
    c=(y[:,:-1]<2).sum(-1)
    rows=torch.arange(len(y),device=y.device)
    logloss=-q[rows,k,c]
    cond=q[rows,k].softmax(-1).cumsum(-1)[:,:-1]
    truth=c[:,None]<=torch.arange(d,device=y.device)[None]
    rps=(cond-truth.float()).square().mean(-1)
    return logloss,rps


def fit(n,seed,steps):
    a,x,y,_=load(n,True)
    p=ROOT/'results'/f'direct_scale_{n}_{seed}.pt'
    if p.exists():
        return
    tr=torch.as_tensor(np.flatnonzero(a['split']==0),device=x.device)
    va=torch.as_tensor(np.flatnonzero(a['split']==1),device=x.device)
    torch.manual_seed(seed+23809)
    rng=torch.Generator(device=x.device).manual_seed(seed+519)
    model=Scale(x.shape[-1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0019,weight_decay=.035)
    best=float('inf')
    records=[]
    for i in range(steps+1):
        if i%100==0 or i==steps:
            with torch.no_grad():
                scores=[]
                for ix in va.split(96):
                    l,r=weigh(model(x[ix]),y[ix]); scores.append(torch.stack((l,r),-1))
                val=torch.cat(scores).mean(0).tolist()
            records.append([i,*val])
            objective=val[0]+3*val[1]
            if objective<best:
                best=objective
                torch.save(model.state_dict(),p)
        if i==steps:
            break
        ix=tr[torch.randint(len(tr),(72,),generator=rng,device=x.device)]
        logloss,rps=weigh(model(x[ix]),y[ix])
        opt.zero_grad(set_to_none=True)
        (logloss+3*rps).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
    p.with_suffix('.json').write_text(json.dumps(dict(validation=records,selected=best),indent=2))
    print(n,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--widths',type=int,nargs='+',default=[64,128])
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--budget',type=int,default=1000)
    a=p.parse_args()
    torch.set_num_threads(3)
    for w in a.widths:
        for s in a.seeds:
            fit(w,s,a.budget)
