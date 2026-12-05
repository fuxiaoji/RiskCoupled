"""An exact count-first severity readout with a quota-constrained allocation."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rc3kernel import ROOT,V4,SEEDS,load,draw


class CountFirst(nn.Module):
    def __init__(self,features,hidden):
        super().__init__()
        self.name=nn.Embedding(129,16)
        self.market=nn.Embedding(7,10)
        self.grade=nn.Embedding(8,12)
        self.previous=nn.Embedding(3,6)
        self.history=nn.Sequential(nn.Linear(features+17,56),nn.SiLU(),nn.Linear(56,40),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(92,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.count=nn.Linear(48,10)
        self.id_init=nn.Linear(49,hidden)
        self.identity=nn.GRU(48,hidden,batch_first=True)
        self.id_output=nn.Linear(hidden,1)
        self.grade_init=nn.Linear(90,hidden)
        self.returns=nn.GRU(54,hidden,batch_first=True)
        self.grade_output=nn.Linear(hidden,5)

    def features(self,x,ids,m,f):
        b,d=f.shape
        flags=f[...,None].to(x.dtype)
        code=self.name(ids)[None].expand(b,-1,-1)
        a=self.history(torch.cat((x,code,flags),-1))
        c=f.sum(-1)
        vol=x[...,:7].square().mean((1,2)).sqrt()
        full=torch.cat((a.mean(1),(a*flags).mean(1),self.market(m),(c/d)[:,None],vol[:,None]),-1)
        return a,self.context(full),c

    def quota_law(self,context,c,d):
        z=self.count(context)
        raw=torch.arange(d+1,device=c.device,dtype=context.dtype)[None]
        c=c[:,None].to(context.dtype)
        k=torch.minimum(raw,c)
        u=k/c.clamp_min(1)
        # Beta-binomial reference with a context-dependent bounded cardinality residual.
        mean=.012+.976*z[:,:1].sigmoid()
        concentration=2.+35*z[:,1:2].sigmoid()
        left,right=mean*concentration,(1-mean)*concentration
        logcomb=torch.lgamma(c+1)-torch.lgamma(k+1)-torch.lgamma(c-k+1)
        logbeta=torch.lgamma(left+k)+torch.lgamma(right+c-k)-torch.lgamma(left+right+c)
        basis=torch.stack((u,u**2,u**3,(u-.25).relu(),(u-.5).relu(),(u-.75).relu(),(u<=0).float(),(u>=1).float()),-1)
        score=logcomb+logbeta+(basis*z[:,None,2:].tanh()*2.).sum(-1)
        return score.masked_fill(raw>c,-torch.inf).log_softmax(-1)

    def flag_parts(self,a,context,f,e):
        s=e.sum(-1)
        active=f.long()
        extreme=e.long()
        remaining_n=active.sum(-1,keepdim=True)-(active.cumsum(-1)-active)
        remaining_k=s[:,None]-(extreme.cumsum(-1)-extreme)
        frac=(remaining_k/remaining_n.clamp_min(1)).clamp(1e-6,1-1e-6)
        prev=torch.cat((torch.full_like(e[:,:1],2,dtype=torch.long),e[:,:-1].long()),1)
        u=torch.cat((a,self.previous(prev),(remaining_n/a.shape[1])[...,None],frac[...,None]),-1)
        init=self.id_init(torch.cat((context,(s/a.shape[1])[:,None]),-1)).tanh()[None]
        out,_=self.identity(u,init)
        logit=frac.logit()+self.id_output(out)[...,0]
        force=(remaining_k==0)|(remaining_k==remaining_n)|(~f)
        lp=-F.binary_cross_entropy_with_logits(logit,e.float(),reduction='none')
        return lp.masked_fill(force,0).sum(-1)

    def grade_state(self,a,context,f,e):
        q=e[...,None].to(a.dtype)
        n=a.shape[1]
        h=torch.cat((context,(a*q).mean(1),e.float().mean(1)[:,None],f.float().mean(1)[:,None]),-1)
        state=self.grade_init(h).tanh()[None]
        data=torch.cat((a,q,f.float()[...,None]),-1)
        return data,state

    def logprob(self,x,ids,m,y,reverse=False,valid=None):
        if reverse:
            x,ids,y=x.flip(1),ids.flip(0),y.flip(1)
        f=y<2
        e=y==0
        a,context,c=self.features(x,ids,m,f)
        quota=self.quota_law(context,c,y.shape[1]).gather(-1,e.sum(-1)[:,None])[:,0]
        extreme_identity=self.flag_parts(a,context,f,e)
        g,state=self.grade_state(a,context,f,e)
        prev=torch.cat((torch.full_like(y[:,:1],7),y[:,:-1]),1)
        out,_=self.returns(torch.cat((g,self.grade(prev)),-1),state)
        logits=self.grade_output(out)
        if valid is not None:
            v=valid.flip(1) if reverse else valid
            logits=logits.masked_fill(~v[...,2:],-torch.inf)
        lp=logits.log_softmax(-1).gather(-1,(y-2).clamp_min(0)[...,None])[...,0]
        return quota+extreme_identity+lp.masked_fill(f,0).sum(-1)

    def full_logprob(self,x,ids,m,y):
        return torch.logaddexp(self.logprob(x,ids,m,y),self.logprob(x,ids,m,y,True))-np.log(2)

    @torch.inference_mode()
    def sample(self,x,ids,m,f,rng,reverse=False,valid=None):
        if reverse:
            x,ids,f=x.flip(1),ids.flip(0),f.flip(1)
        a,context,c=self.features(x,ids,m,f)
        d=f.shape[1]
        s=draw(self.quota_law(context,c,d).exp(),rng)
        init=self.id_init(torch.cat((context,(s/d)[:,None]),-1)).tanh()[None]
        left=f.long().sum(-1)
        remaining=s.clone()
        prev=s.new_full((len(s),),2)
        out=[]
        for i in range(d):
            frac=(remaining/left.clamp_min(1)).clamp(1e-6,1-1e-6)
            inp=torch.cat((a[:,i],self.previous(prev),(left/d)[:,None],frac[:,None]),-1)
            z,init=self.identity(inp[:,None],init)
            chance=(frac.logit()+self.id_output(z)[:,0,0]).sigmoid()
            coin=torch.rand(len(s),device=s.device,generator=rng)<chance
            mark=f[:,i]&(((remaining>0)&coin)|(remaining==left))
            out.append(mark)
            prev=mark.long()
            remaining=remaining-prev
            left=left-f[:,i].long()
        e=torch.stack(out,1)
        g,state=self.grade_state(a,context,f,e)
        prev=s.new_full((len(s),),7)
        grades=[]
        for i in range(d):
            out,state=self.returns(torch.cat((g[:,i],self.grade(prev)),-1)[:,None],state)
            logits=self.grade_output(out[:,0])
            if valid is not None:
                logits=logits.masked_fill(~valid[:,d-1-i if reverse else i,2:],-torch.inf)
            token=draw(logits.softmax(-1),rng)+2
            prev=torch.where(f[:,i],(~e[:,i]).long(),token)
            grades.append(prev)
        y=torch.stack(grades,1)
        return y.flip(1) if reverse else y


def file(n,seed,width):
    return ROOT/'results'/f'countfirst_{n}_{seed}_{width}.pt'


def fit(n,seed,hidden,budget):
    a,x,y,ids=load(n,True)
    x=x[:,:-1]
    ids=ids[:-1]
    train=torch.as_tensor(np.flatnonzero(a['split']==0),device='cuda')
    val=torch.as_tensor(np.flatnonzero(a['split']==1),device='cuda')
    test=torch.as_tensor(np.flatnonzero(a['split']==2),device='cuda')
    dest=file(n,seed,hidden)
    if dest.with_suffix('.npz').exists():
        return
    torch.manual_seed(seed+7764)
    rng=torch.Generator(device='cuda').manual_seed(seed+334)
    net=CountFirst(x.shape[-1],hidden).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0016 if hidden<=64 else .00125,weight_decay=.032)
    best=float('inf')
    history=[]
    tick=time.perf_counter()
    for i in range(budget+1):
        if i%100==0 or i==budget:
            net.eval()
            with torch.inference_mode():
                loss=torch.cat([-net.full_logprob(x[g],ids,y[g,-1],y[g,:-1])/n for g in val.split(48)]).mean().item()
            if loss<best:
                best=loss
                torch.save(net.state_dict(),dest)
            history.append([i,loss])
            net.train()
        if i==budget:
            break
        g=train[torch.randint(len(train),(48 if n==64 else 32,),device='cuda',generator=rng)]
        opt.zero_grad(set_to_none=True)
        loss=-net.logprob(x[g],ids,y[g,-1],y[g,:-1],bool(i%2)).mean()/n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
    net.load_state_dict(torch.load(dest,map_location='cuda',weights_only=True))
    net.eval()
    with torch.inference_mode():
        score=torch.cat([-net.full_logprob(x[g],ids,y[g,-1],y[g,:-1])/n for g in test.split(48)]).cpu().numpy()
    dest.with_suffix('.json').write_text(json.dumps(dict(validation=history,best=best,seconds=time.perf_counter()-tick,
                                                       parameters=sum(p.numel() for p in net.parameters())),indent=2))
    np.savez_compressed(dest.with_suffix('.npz'),dates=a['dates'][a['split']==2],slot=a['slot'][a['split']==2],severity=score)
    print(n,seed,hidden,best,score.mean(),round(time.perf_counter()-tick,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--hidden',type=int,nargs='+',default=[64,96])
    p.add_argument('--budget',type=int,default=1400)
    a=p.parse_args()
    torch.set_num_threads(3)
    for h in a.hidden:
        for seed in a.seeds:
            fit(a.width,seed,h,a.budget)
