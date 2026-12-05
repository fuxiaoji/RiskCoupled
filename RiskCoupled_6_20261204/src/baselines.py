"""Shared-input joint baselines on the fixed 64-stock panel."""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import t as student_t

from rc3kernel import (ROOT,SEEDS,K,CompositionHead,load,read_old,context,emission_logs,
                       sample_emission,old_emission,count_mass,count_tree,log_joint,draw,score_count)
from stage_train import posterior
from eval_rc import METRICS,origin_scores


class History(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.embedding=nn.Embedding(129,40)
        self.local=nn.Sequential(nn.Linear(size,40),nn.SiLU(),nn.Linear(40,40))
    def forward(self,x,ids):
        return self.local(x)+self.embedding(ids)


class AR(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.history=History(features)
        self.global_init=nn.Linear(40,98)
        self.symbol=nn.Embedding(8,8)
        self.recur=nn.GRU(48,98,batch_first=True)
        self.token=nn.Linear(98,7)

    def inputs(self,x,ids):
        xy=self.history(x,ids).roll(1,1)
        return xy,self.global_init(xy.mean(1)).tanh()[None]

    def log_prob(self,x,y,ids):
        h,init=self.inputs(x,ids)
        target=y.roll(1,1)
        shift=torch.cat((torch.full_like(target[:,:1],7),target[:,:-1]),1)
        out,_=self.recur(torch.cat((h,self.symbol(shift)),-1),init)
        return self.token(out).log_softmax(-1)

    def loss(self,x,y,ids):
        return -self.log_prob(x,y,ids).gather(-1,y.roll(1,1)[...,None]).mean()

    def forecast(self,x,y,ids,paths,gen):
        h,init=self.inputs(x,ids)
        n,d=y.shape
        h=h.repeat_interleave(paths,0)
        init=init.repeat_interleave(paths,1)
        token=torch.full((len(h),),7,device=x.device,dtype=torch.long)
        out=[]
        for i in range(d):
            p,init=self.recur(torch.cat((h[:,i],self.symbol(token)),-1)[:,None],init)
            law=self.token(p[:,0]).softmax(-1)
            if i==0:
                p_market=law.reshape(n,paths,7)[:,0]
                token=y[:,-1].repeat_interleave(paths)
            else:
                token=draw(law,gen)
                out.append(token)
        conditional=torch.stack(out,-1).reshape(n,paths,d-1)
        lp=self.log_prob(x,y,ids).gather(-1,y.roll(1,1)[...,None]).sum((1,2))
        return conditional,p_market,lp


class Structured(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.history=History(features)
        block=nn.TransformerEncoderLayer(40,4,128,.12,batch_first=True,norm_first=True)
        self.mix=nn.TransformerEncoder(block,2,enable_nested_tensor=False)
        self.marginal=nn.Linear(40,7)
        self.potential=nn.Linear(40,7*9)
        self.comp=CompositionHead(2,features,True)
    def laws(self,x,ids):
        h=self.mix(self.history(x,ids))
        base=self.marginal(h).softmax(-1)*.9995+.0005/7
        phi=F.interpolate(self.potential(h.mean(1)).reshape(-1,7,9),size=x.shape[1],mode='linear',align_corners=True)
        return base,3*torch.tanh(phi/3)
    def loss(self,x,y,ids):
        base,phi=self.laws(x,ids)
        j,_,_=log_joint(base,phi,precise=True)
        points=torch.arange(len(y),device=y.device)
        m=y[:,-1]
        c=(y[:,:-1]<2).sum(-1)
        a=base[:,:-1]
        li,lf=emission_logs(*self.comp(a,a,x[:,:-1],m,c,ids),y[:,:-1])
        return -(j[points,m,c]+lf+.07*li).mean()/y.shape[1]
    def forecast(self,x,y,ids,paths,gen):
        base,phi=self.laws(x,ids)
        j,_,_=log_joint(base,phi,precise=True)
        n,d=y.shape
        m=y[:,-1]
        c=(y[:,:-1]<2).sum(-1)
        row=j[torch.arange(n,device=x.device),m].exp()
        cgen=draw(row.repeat_interleave(paths,0),gen)
        a=base[:,:-1]
        ra=a.repeat_interleave(paths,0)
        rx=x[:,:-1].repeat_interleave(paths,0)
        rm=m.repeat_interleave(paths)
        bins=sample_emission(*self.comp(ra,ra,rx,rm,cgen,ids),cgen,gen).reshape(n,paths,d-1)
        li,lf=emission_logs(*self.comp(a,a,x[:,:-1],m,c,ids),y[:,:-1])
        score=origin_scores(row,(j.exp().sum(1),j[torch.arange(n,device=x.device),m,c][:,None]),
                            li[:,None],lf[:,None],y,bins<2,row.new_ones(n,paths))
        return score


class Marginals(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.history=History(features)
        self.out=nn.Sequential(nn.Linear(80,64),nn.GELU(),nn.Dropout(.12),nn.Linear(64,7))
    def forward(self,x,ids):
        h=self.history(x,ids)
        return self.out(torch.cat((h,h.mean(1)[:,None].expand_as(h)),-1))
    def loss(self,x,y,ids):
        return -self(x,ids).log_softmax(-1).gather(-1,y[...,None]).mean()


class MixDiffusion(nn.Module):
    def __init__(self,n,seed):
        super().__init__()
        self.bridge=read_old(n,'coupled',seed)
        self.offset=nn.Sequential(nn.Linear(48,24),nn.GELU(),nn.Linear(24,7))
        self.gate=nn.Linear(48,2)
    def laws(self,ctx,state,s,t,bridge=None):
        parent=self.bridge
        h=parent.net.hidden(ctx,state,s,t)
        logits=parent.net.head(h)
        shift=2*torch.tanh(self.offset(h)/2)
        clean=parent.clean(logits[:,None]+torch.stack((shift,-shift),1))
        law=clean if bridge is None else (clean[...,None]*bridge[:,None]).sum(-2)
        return law,self.gate(h.mean(1)).log_softmax(-1)
    def loss(self,x,y,ids):
        rng=torch.default_generator if x.device.type=='cpu' else None
        s,t,state,bridge,q=posterior(self.bridge,y,rng)
        law,logmix=self.laws(context(self.bridge,x,ids),state,s,t,bridge)
        z=draw(q,None)
        log=law.gather(-1,z[:,None,:,None].expand(-1,2,-1,1)).log().sum((-1,-2))
        return -(logmix+log).logsumexp(-1).div(y.shape[1]).mean()
    def forecast(self,x,y,ids,paths,gen):
        n,d=y.shape
        ctx=context(self.bridge,x,ids).repeat_interleave(paths,0)
        state=torch.randint(K,(len(ctx),d),device=x.device,generator=gen)
        ix=torch.arange(len(state),device=x.device)
        for t in range(12,0,-1):
            a=torch.full_like(state[:,0],t-1)
            b=a+1
            bridge=None if t==1 else self._components(state,a,b)
            law,pi=self.laws(ctx,state,a,b,bridge)
            if t>1:
                state=draw(law[ix,draw(pi.exp(),gen)],gen)
        target=y.repeat_interleave(paths,0)
        c=(target[:,:-1]<2).sum(-1)
        m=target[:,-1]
        qm=law[ix,:,-1,m]
        industry=law[:,:,:-1]
        n_mass=count_mass(count_tree(industry.double()),d-1)
        tables=((pi.exp()[...,None,None]*law[:,:,-1,:,None])*n_mass[:,:,None]).sum(1)
        lw=(pi+qm.log())
        if d>65:
            # The observed count cell can be smaller than the floating-point PMF range.
            # Its exponentially tilted coefficient gives the same exact log mass.
            odds=industry[...,:2].sum(-1).log()-industry[...,2:].sum(-1).log()
            log_count,_=score_count(odds,c[:,None].expand(-1,odds.shape[1]))
            cw=(lw+log_count).logsumexp(-1)
        else:
            cw=tables[ix,m,c].log()
        cell=tables[ix,m]
        state=draw(industry[ix,draw(lw.exp(),gen)],gen)
        q=industry.gather(-1,target[:,None,:-1,None].expand(-1,2,-1,1))[...,0]
        flag=target[:,:-1]<2
        identities=torch.where(flag[:,None],industry[...,:2].sum(-1),industry[...,2:].sum(-1))
        lf=(lw+q.log().sum(-1)).logsumexp(-1)-cw
        li=(lw+identities.log().sum(-1)).logsumexp(-1)-cw
        return origin_scores(cell.reshape(n,paths,d).mean(1),
                             (tables.sum(1).reshape(n,paths,d).mean(1),cw.reshape(n,paths)),
                             li.reshape(n,paths),lf.reshape(n,paths),y,
                             state.reshape(n,paths,d-1)<2,cell.reshape(n,paths,d).sum(-1))
    def _components(self,state,s,t):
        from rc3kernel import bridge_components
        return bridge_components(self.bridge.cumul,self.bridge.jumps,state,s,t)


def direct_metrics(conditional,p_market,lp,y):
    d=y.shape[1]-1
    m=y[:,-1]
    idx=torch.arange(len(y),device=y.device)
    totals=(conditional<2).sum(-1)
    rps=((totals[...,None]<=torch.arange(d,device=y.device)).float().mean(1)-
         (((y[:,:-1]<2).sum(1)[:,None]<=torch.arange(d,device=y.device)).float())).square().mean(1)
    targets=y[:,:-1]<2
    z=(conditional<2).float()
    i,j=torch.triu_indices(d,d,1,device=y.device)
    pb=((z.transpose(1,2)@z)/z.shape[1])[:,i,j]
    nan=torch.full_like(rps,torch.nan)
    return torch.stack((-lp/d,nan,nan,nan,nan,rps,(z.mean(1)-targets.float()).square().mean(1),
                        (pb-(targets[:,i]&targets[:,j]).float()).square().mean(1),-p_market[idx,m].log()),-1)


def copula_fit(model,x,y,ids,train):
    prob=model(x[train],ids).softmax(-1).cpu().numpy()
    yy=y[train].cpu().numpy()
    c=prob.cumsum(-1)
    selected=np.take_along_axis(c,yy[...,None],-1)[...,0]
    mass=np.take_along_axis(prob,yy[...,None],-1)[...,0]
    latent=student_t.ppf(np.clip(selected-.5*mass,1e-5,1-1e-5),6)
    vol=x[:, -1,:7].square().mean(-1).sqrt().cpu().numpy()
    cutoff=np.median(vol[train])
    matrices=[]
    for subgroup in (vol[train]<=cutoff,vol[train]>cutoff):
        r=np.corrcoef(latent[subgroup],rowvar=False)
        val,vec=np.linalg.eigh(r)
        f=(vec[:,-4:]*val[-4:])@vec[:,-4:].T
        a=.9*f+np.diag(1-.9*np.diag(f))
        beta=a[:-1,-1]
        chol=np.linalg.cholesky(a[:-1,:-1]-beta[:,None]*beta)
        matrices.append((beta,chol))
    return vol>cutoff,matrices


def copula_condition(prob,y,regimes,matrices,ran,paths):
    c=prob.cumsum(-1)
    y_device=y.device
    y=y.cpu().numpy()
    result=[]
    for p,actual,regime in zip(c,y,regimes):
        m=actual[-1]
        hi=p[-1,m]
        lo=p[-1,m-1] if m else 0
        um=ran.uniform(lo,hi,paths)
        seen=student_t.ppf(um.clip(1e-7,1-1e-7),6)
        beta,chol=matrices[int(regime)]
        z=(ran.standard_normal((paths,len(beta)))@chol.T)*np.sqrt((6+seen**2)/ran.chisquare(7,paths))[:,None]+seen[:,None]*beta
        u=student_t.cdf(z,6)
        result.append((u[...,None]>p[None,:-1]).sum(-1).clip(0,6))
    return torch.as_tensor(np.stack(result),device=y_device)


def run(arm,n,seed,budget,paths):
    device='cpu' if arm=='copula' else 'cuda'
    a,x,y,ids=load(n,True,device=device)
    models={'ar':AR,'structured':Structured,'copula':Marginals}
    model=(MixDiffusion(n,seed) if arm=='mixture_diffusion' else models[arm](x.shape[-1])).to(device)
    if arm=='mixture_diffusion':
        from stage_train import ExtraHistory
        model.bridge.extra_features=ExtraHistory(x.shape[-1]-14).to(device)
    train=np.flatnonzero(a['split']==0)
    valid=np.flatnonzero(a['split']==1)
    test=np.flatnonzero(a['split']==2)
    loc=ROOT/'results'/f'baseline_{arm}_{n}_{seed}.pt'
    tor=torch.Generator(device=device).manual_seed(seed+4325)
    if not loc.exists():
        opt=torch.optim.AdamW(model.parameters(),lr=.001 if arm!='mixture_diffusion' else .00025,weight_decay=.04)
        best=float('inf')
        trajectory=[]
        start=time.perf_counter()
        itrain=torch.as_tensor(train,device=device)
        for t in range(budget+1):
            if t%60==0:
                model.eval()
                with torch.no_grad():
                    torch.manual_seed(seed+3461)
                    ls=[float(model.loss(x[i],y[i],ids)) for i in np.array_split(valid,12)]
                mean=float(np.mean(ls))
                trajectory.append([t,mean])
                if mean<best:
                    best=mean
                    torch.save(model.state_dict(),loc)
                model.train()
            if t==budget:
                break
            i=itrain[torch.randint(len(train),(32,),generator=tor,device=device)]
            loss=model.loss(x[i],y[i],ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        stat={'validation':trajectory,'seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters())}
        (loc.with_suffix('.json')).write_text(json.dumps(stat))
    model.load_state_dict(torch.load(loc,map_location=device,weights_only=True))
    model.eval()
    scores=[]
    batches=[]
    begin=time.perf_counter()
    ran=np.random.default_rng(seed+953)
    with torch.inference_mode():
        if arm=='copula':
            regime,matrices=copula_fit(model,x,y,ids,train)
        batch_size=3 if n>64 and arm in ('mixture_diffusion','structured') else 8
        for i in range(0,len(test),batch_size):
            s=test[i:i+batch_size]
            mark=time.perf_counter()
            if arm=='copula':
                prob=model(x[s],ids).softmax(-1)
                paths_m=copula_condition(prob.cpu().numpy(),y[s],regime[s],matrices,ran,paths)
                result=direct_metrics(paths_m,prob[:,-1],torch.full_like(prob[:,0,0],torch.nan),y[s])
            elif arm=='ar':
                tokens,p_market,lp=model.forecast(x[s],y[s],ids,paths,tor)
                result=direct_metrics(tokens,p_market,lp,y[s])
            else:
                result=model.forecast(x[s],y[s],ids,paths,tor)
            scores.append(result.cpu().numpy())
            batches.append(1000*(time.perf_counter()-mark)/len(s))
    destination=ROOT/'results'/f'control_{arm}_{n}_{seed}_{paths}.npz'
    values=np.concatenate(scores)
    if arm!='copula' and not np.isfinite(values[:,0]).all():
        raise ValueError(f'Unusable held-out joint scores for {arm}, width {n}, seed {seed}.')
    np.savez_compressed(destination,dates=a['dates'][test],metrics=METRICS,scores=values,
                        elapsed=time.perf_counter()-begin,latency_ms=float(np.median(batches)),device=device,paths=paths)
    print(arm,n,seed,round(time.perf_counter()-begin,1),np.mean(scores[0],0),flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=('ar','structured','copula','mixture_diffusion'))
    p.add_argument('--n',type=int,default=64)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--budget',type=int,default=360)
    p.add_argument('--paths',type=int,default=384)
    p.add_argument('--refresh',action='store_true')
    q=p.parse_args()
    for seed in q.seeds:
        if q.refresh or not (ROOT/'results'/f'control_{q.arm}_{q.n}_{seed}_{q.paths}.npz').exists():
            torch.manual_seed(seed)
            run(q.arm,q.n,seed,q.budget,q.paths)

