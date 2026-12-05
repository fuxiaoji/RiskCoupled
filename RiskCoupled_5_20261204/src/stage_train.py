"""Calibrate stage strength with reverse KL and fine-tune a shared rolling-window chain."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rc3kernel import (ROOT,SEEDS,K,T,load,read_old,context,bridge_components,draw,
                       variational_kl,score_count,count_tree,count_mass,split_law,
                       emission_logs,old_emission)


def posterior(model,y,gen):
    n=len(y)
    d=y.device
    span=(1<<torch.randint(3,(n,),device=d,generator=gen))
    s=torch.randint(T,(n,),device=d,generator=gen)//span*span
    t=s+span
    state=draw(model.cumul[t][torch.arange(n,device=d)[:,None],y],gen)
    bridge=bridge_components(model.cumul,model.jumps,state,s,t)
    q=bridge.gather(2,y[...,None,None].expand(-1,-1,1,K)).squeeze(2)
    return s,t,state,bridge,q


def fit_strength(n,seed):
    a,x,y,ids=load(n)
    model=read_old(n,'composition',seed).requires_grad_(False)
    indices=torch.as_tensor(np.flatnonzero(a['split']==0),device=x.device)
    gen=torch.Generator(device=x.device).manual_seed(seed+84012)
    stage_net=nn.Sequential(nn.Linear(3,12),nn.Tanh(),nn.Linear(12,1)).cuda()
    nn.init.zeros_(stage_net[-1].weight)
    nn.init.zeros_(stage_net[-1].bias)
    opt=torch.optim.AdamW(stage_net.parameters(),lr=.015,weight_decay=.025)
    markets=torch.arange(K,device=x.device).expand(16,-1)
    for _ in range(90):
        pick=indices[torch.randint(len(indices),(16,),device=x.device,generator=gen)]
        sy,tx,state,bridge,q=posterior(model,y[pick],gen)
        with torch.no_grad():
            logits,phi,adapter=model.readout(context(model,x[pick],ids),state,sy,tx)
            base=(model.clean(logits)[...,None]*bridge).sum(-2)
        amp=2*stage_net(torch.stack((sy/T,tx/T,(tx-sy)/T),-1)).sigmoid()
        conditional=model.industry_law(logits,(adapter[0]*amp[:,:,None,None],adapter[1]),markets,bridge)
        loss=(variational_kl(q,base,phi,conditional)/(n+1)).mean()+.02*((amp-1)**2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    s,t=torch.meshgrid(torch.arange(13,device='cuda'),torch.arange(13,device='cuda'),indexing='ij')
    amp=2*stage_net(torch.stack((s/T,t/T,(t-s)/T),-1)).sigmoid()[...,0]
    torch.save({'strengths':amp.detach().cpu()},ROOT/'results'/f'gate_{n}_{seed}.pt')
    print('Learned strengths',n,seed,amp[0,1].item(),amp[6,7].item(),amp[11,12].item(),flush=True)


class ExtraHistory(nn.Module):
    def __init__(self,n_features):
        super().__init__()
        self.map=nn.Linear(n_features,48)
        self.width=nn.Parameter(torch.zeros(48))
        nn.init.zeros_(self.map.weight)
        nn.init.zeros_(self.map.bias)

    def forward(self,x):
        return self.map(x)+self.width*((x.shape[1]-1)/64-1)


def fit_dense(n,seed,budget,rolling):
    a,x,y,ids=load(n,True)
    model=read_old(n,'composition',seed).train()
    model.extra_features=ExtraHistory(x.shape[-1]-14).cuda()
    idx=np.flatnonzero((a['split']==0)&((a['cut']==12)|rolling))
    validation=np.flatnonzero(a['split']==1)
    fit_index=torch.as_tensor(idx,device='cuda')
    valid_index=torch.as_tensor(validation,device='cuda')
    gen=torch.Generator(device='cuda').manual_seed(11906+seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.035)
    results=ROOT/'results'
    ref=f'{n}_{seed}_{int(rolling)}'
    def objective(bx,by,keys,r):
        s,t,state,bridge,q=posterior(model,by,r)
        logits,phi,adapter=model.readout(context(model,bx,keys),state,s,t)
        base=(model.clean(logits)[...,None]*bridge).sum(-2)
        points=draw(q,r)
        m=points[:,-1]
        c=(points[:,:-1]<2).sum(-1)
        rows=torch.arange(len(points),device='cuda')
        good=base[:,:-1].double()
        mass=count_mass(count_tree(good),good.shape[1])
        table=base[:,-1,:,None]*mass[:,None]*phi.exp()
        lm=table.sum((-1,-2)).log()
        b0,_=split_law(base[:,:-1])
        lb,_=score_count(b0,c)
        pcell=base[rows,-1,m].log()+lb+phi[rows,m,c]-lm
        stoch_law=model.industry_law(logits,(adapter[0]*(s>0)[:,None,None,None],adapter[1]),m,bridge)
        _,rx=emission_logs(*old_emission(stoch_law),points[:,:-1])
        # Monte Carlo cross-entropy under the exact product forward posterior.
        loss=-(pcell+rx).mean()/(by.shape[-1])
        return loss-.01*model.clean(logits).gather(-1,by[...,None]).log().mean()
    history=[]
    best=float('inf')
    start=time.perf_counter()
    for i in range(budget+1):
        if i%60==0:
            model.eval()
            check=torch.Generator(device='cuda').manual_seed(92417+seed)
            with torch.no_grad():
                paths=[float(objective(x[batch],y[batch],ids,check)) for batch in valid_index.split(24)]
            val=float(np.mean(paths))
            history.append({'update':i,'validation_bridge_crossentropy':val})
            if val<best:
                best=val
                torch.save(model.state_dict(),results/f'dense_{ref}.pt')
            print('Dense',n,seed,rolling,i,val,flush=True)
            model.train()
        if i==budget:
            break
        batch=fit_index[torch.randint(len(fit_index),(24,),device='cuda',generator=gen)]
        if i%4==3:
            subset=torch.randperm(n,device='cuda',generator=gen)[:max(12,n//2)].sort().values
            subset=torch.cat((subset,subset.new_tensor([n])))
            bx,by,keys=x[batch][:,subset],y[batch][:,subset],ids[subset]
        else:
            bx,by,keys=x[batch],y[batch],ids
        loss=objective(bx,by,keys,gen)
        if not loss.isfinite():
            raise RuntimeError('Nonfinite reverse objective.')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
    (results/f'dense_{ref}.json').write_text(json.dumps({'elapsed':time.perf_counter()-start,'origins':len(idx),'curve':history},indent=2))


def apply_dense(model,n,seed,features,rolling=True):
    model.extra_features=ExtraHistory(features-14).cuda()
    from rc3kernel import V4
    source=ROOT/'results'/f'dense_{n}_{seed}_{int(rolling)}.pt'
    if not source.exists():
        source=V4/'results'/source.name
    model.load_state_dict(torch.load(source,map_location='cuda',weights_only=True))
    model.eval()


if __name__=='__main__':
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=('stage','dense'))
    p.add_argument('width',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--budget',type=int,default=180)
    p.add_argument('--fixed',action='store_true')
    a=p.parse_args()
    for seed in a.seeds:
        if a.operation=='stage':
            fit_strength(a.width,seed)
        else:
            fit_dense(a.width,seed,a.budget,not a.fixed)

