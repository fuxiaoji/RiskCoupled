"""Exact count-constrained sequential identity as a compositional comparator."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rc3kernel import ROOT, SEEDS, load


class SequentialIdentity(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.key=nn.Embedding(129,12)
        self.market=nn.Embedding(7,12)
        self.prev=nn.Embedding(3,6)
        self.history=nn.Sequential(nn.Linear(features+12,40),nn.SiLU(),nn.Linear(40,32))
        self.global_in=nn.Linear(45,88)
        self.step=nn.GRU(40,88,batch_first=True)
        self.out=nn.Linear(88,1)

    def context(self,x,ids,m,c):
        d=x.shape[1]
        feature=self.key(ids)[None].expand(len(x),-1,-1)
        h=self.history(torch.cat((x,feature),-1))
        init=self.global_in(torch.cat((h.mean(1),self.market(m),(c/d)[:,None]),-1)).tanh()[None]
        return h,init

    def logprob(self,x,ids,m,flags):
        d=flags.shape[-1]
        f=flags.long()
        c=f.sum(-1)
        h,init=self.context(x,ids,m,c)
        prev=torch.cat((torch.full_like(f[:,:1],2),f[:,:-1]),1)
        remaining_count=c[:,None]-(f.cumsum(-1)-f)
        remaining_names=torch.arange(d,0,-1,device=f.device)[None]
        frac=(remaining_count/remaining_names).clamp(1e-6,1-1e-6)
        features=torch.cat((h,self.prev(prev),frac[...,None],(remaining_names/d)[...,None].expand(len(f),-1,-1)),-1)
        hidden,_=self.step(features,init)
        logit=frac.logit()+self.out(hidden).squeeze(-1)
        forced=(remaining_count==0)|(remaining_count==remaining_names)
        log_density=-F.binary_cross_entropy_with_logits(logit,f.float(),reduction='none')
        return log_density.masked_fill(forced,0).sum(-1)

    @torch.inference_mode()
    def sample(self,x,ids,m,c,gen):
        h,init=self.context(x,ids,m,c)
        d=x.shape[1]
        remaining=c.clone()
        prev=c.new_full((len(c),),2)
        result=[]
        for i in range(d):
            frac=(remaining/(d-i)).clamp(1e-6,1-1e-6)
            inputs=torch.cat((h[:,i],self.prev(prev),frac[:,None],frac.new_full((len(c),1),(d-i)/d)),-1)
            value,init=self.step(inputs[:,None],init)
            prob=(frac.logit()+self.out(value[:,0]).squeeze(-1)).sigmoid()
            rnd=torch.rand(len(c),generator=gen,device=c.device)
            take=((rnd<prob)&(remaining>0))|(remaining==d-i)
            prev=take.long()
            remaining=remaining-prev
            result.append(take)
        return torch.stack(result,1)


def selfcheck():
    from itertools import combinations
    g=torch.Generator().manual_seed(872)
    model=SequentialIdentity(3).eval()
    n=5
    x=torch.randn(1,n,3,generator=g)
    ids=torch.arange(n)
    for c in range(n+1):
        exact=[]
        for group in combinations(range(n),c):
            flag=torch.zeros(1,n,dtype=torch.bool)
            flag[:,list(group)]=True
            exact.append(model.logprob(x,ids,torch.tensor([4]),flag).exp())
        torch.testing.assert_close(torch.cat(exact).sum(),torch.tensor(1.),rtol=0,atol=1e-6)
        y=model.sample(x.expand(24,-1,-1),ids,torch.full((24,),4),torch.full((24,),c),g)
        assert (y.sum(-1)==c).all()


def train(n,seed,budget):
    a,x,y,ids=load(n,True)
    x,ids=x[:,:-1],ids[:-1]
    train=torch.as_tensor(np.flatnonzero(a['split']==0),device='cuda')
    val=torch.as_tensor(np.flatnonzero(a['split']==1),device='cuda')
    test=torch.as_tensor(np.flatnonzero(a['split']==2),device='cuda')
    torch.manual_seed(seed+2453)
    gen=torch.Generator(device='cuda').manual_seed(seed+646)
    model=SequentialIdentity(x.shape[-1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.03)
    path=ROOT/'results'/f'sequential_identity_{n}_{seed}.pt'

    def loss(i):
        return -model.logprob(x[i],ids,y[i,-1],y[i,:-1]<2)/n

    curve=[]
    best=float('inf')
    for update in range(budget+1):
        if update%100==0:
            with torch.no_grad():
                score=torch.cat([loss(i) for i in val.split(48)]).mean().item()
            curve.append((update,score))
            if score<best:
                best=score
                torch.save(model.state_dict(),path)
        if update==budget:
            break
        cur=train[torch.randint(len(train),(48,),generator=gen,device='cuda')]
        opt.zero_grad(set_to_none=True)
        loss(cur).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
        opt.step()
    model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
    with torch.inference_mode():
        score=torch.cat([loss(i) for i in test.split(48)]).cpu().numpy()
    np.savez_compressed(path.with_suffix('.npz'),dates=a['dates'][a['split']==2],slot=a['slot'][a['split']==2],identity_nll=score)
    path.with_suffix('.json').write_text(json.dumps(dict(validation=curve,parameters=sum(p.numel() for p in model.parameters())),indent=2))
    print('Sequential identity',n,seed,best,float(score.mean()),flush=True)


if __name__=='__main__':
    ag=argparse.ArgumentParser(description=__doc__)
    ag.add_argument('--width',type=int,default=64)
    ag.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ag.add_argument('--budget',type=int,default=1000)
    args=ag.parse_args()
    torch.set_num_threads(3)
    selfcheck()
    for seed in args.seeds:
        train(args.width,seed,args.budget)
