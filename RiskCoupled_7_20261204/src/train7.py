"""Train direct, ordinary D3PM and quota-preserving identity models."""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from archive7 import RESULT
from rc3kernel import SEEDS,load
from quota7 import IdentityNet,binary_bridge,conditioned_logprob,forward_pair,masks,proposal_logprob


def ckpt(n,seed,kind,steps):
    return RESULT/f"identity_{n}_{seed}_{kind}_{steps}.pt"


def data(n):
    a,x,y,ids=load(n,True)
    from support import legal_edges
    full=torch.as_tensor(legal_edges(a["edges"]),device=x.device)
    legal=full[torch.as_tensor(a["slot"],device=x.device)]
    free,forced=masks(legal[:,:-1])
    return a,x,y,ids,free,forced,legal


def endpoint(model,h,m,c,f,u,v,rng,p,shortcut=False):
    if model.kind=="direct":
        l,w=model.law(h,m,c,c.new_zeros(len(c)),None,u,v)
        return conditioned_logprob(l,w,f,u,v,c)
    z=proposal_logprob(model,h,m,c,u,v,f,p,rng,shortcut)
    return z.logsumexp(-1)-math.log(p)


def path_loss(model,h,m,c,f,u,v,rng):
    steps=model.steps
    t=torch.randint(1,steps+1,(len(c),),device=c.device,generator=rng)
    if model.kind=="quota":
        with torch.no_grad():
            q,y=forward_pair(f,u,v,c,t,steps,rng)
        l,w=model.law(h,m,c,t,y,u,v)
        return -conditioned_logprob(l,w,q,u,v,c).mean()/f.shape[-1]
    with torch.no_grad():
        y,q=binary_bridge(f,t,steps,u,v,rng)
    l,w=model.law(h,m,c,t,y,u,v)
    probs=(l.sigmoid()*w.exp()[...,None]).sum(1).clamp(1e-7,1-1e-7)
    loss=F.binary_cross_entropy(probs,q,reduction="none").mul(u).sum(-1)
    ends=-conditioned_logprob(l,w,f,u,v,c)
    return torch.where(t==1,ends,loss).mean()/f.shape[-1]


def on_policy(model,h,m,c,f,u,v,rng,p=6):
    expand=lambda a:a.repeat_interleave(p,0)
    with torch.no_grad():
        prefix=model.path(expand(h.detach()),expand(m),expand(c),expand(u),expand(v),rng,stop=2)
    ll,w=model.law(expand(h),expand(m),expand(c),expand(c.new_ones(len(c))),prefix,expand(u),expand(v))
    val=conditioned_logprob(ll,w,expand(f),expand(u),expand(v),expand(c)).reshape(len(c),p)
    return -(val.logsumexp(-1)-math.log(p)).mean()/f.shape[-1]


def fit(n,seed,kind,steps,budget,features=48):
    file=ckpt(n,seed,kind,steps)
    if file.with_suffix(".json").exists():
        return
    a,x,y,ids,u,v,legal=data(n)
    f=y[:,:-1]<2
    m=y[:,-1]
    c=f.sum(-1)
    assert torch.all((f&v)==v) and torch.all((~f|u|v))
    fit=torch.as_tensor(np.flatnonzero(a["split"]==0),device=x.device)
    val=torch.as_tensor(np.flatnonzero(a["split"]==1),device=x.device)
    torch.manual_seed(seed+5761)
    g=torch.Generator(device=x.device).manual_seed(seed+66091)
    refit=kind=="quota_refit"
    direct=kind in ("direct","direct_long")
    architecture="quota" if refit else "direct" if direct else kind
    model=IdentityNet(x.shape[-1],steps,architecture,features).cuda()
    init=ckpt(n,seed,"quota",steps) if refit else ckpt(n,seed,"direct",1)
    if kind!="direct" and init.exists():
        model.load_state_dict(torch.load(init,map_location="cuda",weights_only=True))
    lr=.00125 if kind=="direct" else .00027 if refit else .00065
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.04)
    best=float("inf")
    series=[]
    start=time.perf_counter()
    for update in range(budget+1):
        if update%200==0 or update==budget:
            model.eval()
            with torch.no_grad():
                e=torch.Generator(device=x.device).manual_seed(30308+seed)
                p=1 if direct else 20
                ll=torch.cat([endpoint(model,model.history(x[i,:-1],ids[:-1]),m[i],c[i],f[i],u[i],v[i],e,p)
                              for i in val.split(20)])
                trial=-ll.mean().item()/n
            series.append([update,trial])
            if trial<best:
                best=trial
                torch.save(model.state_dict(),file)
            print(n,seed,kind,steps,update,round(trial,7),round(time.perf_counter()-start,1),flush=True)
            model.train()
        if update==budget:
            break
        idx=fit[torch.randint(len(fit),(48 if n==64 else 36,),device=x.device,generator=g)]
        h=model.history(x[idx,:-1],ids[:-1])
        inputs=(h,m[idx],c[idx],f[idx],u[idx],v[idx],g)
        if direct:
            loss=-endpoint(model,*inputs,1).mean()/n
        elif refit:
            loss=.28*path_loss(model,*inputs)+.72*on_policy(model,*inputs,p=8)
        else:
            loss=path_loss(model,*inputs)
            if update%5==0:
                loss=.53*loss+1.6*on_policy(model,*inputs)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss {kind} {update}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
        optimizer.step()
    file.with_suffix(".json").write_text(json.dumps({"best":best,"validation":series,"updates":budget,
                                     "seconds":time.perf_counter()-start,"features":features,"parameters":sum(p.numel() for p in model.parameters())},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("width",type=int)
    p.add_argument("--kind",choices=("direct","direct_long","quota","ordinary","quota_refit"),required=True)
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--budget",type=int,default=1000)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    for s in a.seeds:
        fit(a.width,s,a.kind,1 if a.kind in ("direct","direct_long") else a.steps,a.budget)
