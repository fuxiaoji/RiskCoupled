"""An internal normalized identity and severity decoder for the last reverse jump."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from rc3kernel import ROOT,SEEDS,load
from support import legal_panel
from terminal import V5
from sequential_identity import SequentialIdentity
from count_first import CountFirst
from distill import teacher_samples,borrowed


class Native(nn.Module):
    def __init__(self,feat):
        super().__init__()
        self.identity=SequentialIdentity(feat)
        self.mark=CountFirst(feat,64)
        self.grade_context=nn.Linear(feat,feat)
        self.id_context=nn.Linear(feat,feat)
        nn.init.zeros_(self.grade_context.weight); nn.init.zeros_(self.grade_context.bias)
        nn.init.zeros_(self.id_context.weight); nn.init.zeros_(self.id_context.bias)

    def log_parts(self,x,ids,m,y,valid,exact=True,reverse=False):
        flag=y<2
        i=x+.25*self.id_context(x).tanh()
        h=x+.25*self.grade_context(x).tanh()
        if exact:
            p=self.identity.logprob(i,ids,m,flag)
            q=self.identity.logprob(i.flip(1),ids.flip(0),m,flag.flip(1))
            f=torch.logaddexp(p,q)-np.log(2)
            v=self.mark.logprob(h,ids,m,y,False,valid)
            w=self.mark.logprob(h,ids,m,y,True,valid)
            g=torch.logaddexp(v,w)-np.log(2)
        else:
            f=self.identity.logprob(i.flip(1),ids.flip(0),m,flag.flip(1)) if reverse else self.identity.logprob(i,ids,m,flag)
            g=self.mark.logprob(h,ids,m,y,reverse,valid)
        return f,g

    @torch.inference_mode()
    def sample(self,x,ids,m,c,valid,rng):
        i=x+.25*self.id_context(x).tanh()
        h=x+.25*self.grade_context(x).tanh()
        reverse_i=torch.rand(len(x),generator=rng,device=x.device)<.5
        reverse_h=torch.rand(len(x),generator=rng,device=x.device)<.5
        flags=torch.empty_like(valid[...,0])
        out=torch.empty_like(flags,dtype=torch.long)
        for r in (False,True):
            match=reverse_i==r
            if match.any():
                flags[match]=self.identity.sample(i[match].flip(1),ids.flip(0),m[match],c[match],rng).flip(1) if r else self.identity.sample(i[match],ids,m[match],c[match],rng)
        for r in (False,True):
            match=reverse_h==r
            if match.any():
                out[match]=self.mark.sample(h[match],ids,m[match],flags[match],rng,r,valid[match])
        return flags,out


def checkpoint(n,seed,kind):
    return ROOT/'results'/f'native_{n}_{seed}_{kind}.pt'


def run(n,seed,budget,mode):
    file=checkpoint(n,seed,mode)
    if file.with_suffix('.json').exists():
        return
    a,x,y,ids=load(n,True)
    valid=legal_panel(a,x.device)
    x=x[:,:-1]; ids=ids[:-1]
    i=torch.as_tensor(np.flatnonzero(a['split']==0),device=x.device)
    v=torch.as_tensor(np.flatnonzero(a['split']==1),device=x.device)
    torch.manual_seed(seed+99167)
    net=Native(x.shape[-1]).cuda()
    for name,arm in (('sequential_identity',net.identity),('countfirst',net.mark)):
        p=V5/'results'/f'{name}_{n}_{seed}{"_64" if name=="countfirst" else ""}.pt'
        if p.exists():
            arm.load_state_dict(torch.load(p,map_location='cuda',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.0010 if n==64 else .0015,weight_decay=.034)
    teachers=teacher_samples(n,len(y),x.device) if mode=='distilled' else None
    g=torch.Generator(device=x.device).manual_seed(7223+seed)
    best=float('inf'); history=[]
    start=time.perf_counter()
    for t in range(budget+1):
        if t%100==0 or t==budget:
            net.eval()
            with torch.inference_mode():
                vals=[]
                for b in v.split(48):
                    f,q=net.log_parts(x[b],ids,y[b,-1],y[b,:-1],valid[b,:-1])
                    vals.append(torch.stack((-f/n,-q/n),-1))
                values=torch.cat(vals).mean(0).tolist()
            criterion=sum(values)
            history.append([t,*values])
            if criterion<best:
                best=criterion
                torch.save(net.state_dict(),file)
            net.train()
        if t==budget:
            break
        b=i[torch.randint(len(i),(44 if n==64 else 28,),device=x.device,generator=g)]
        real=y[b]
        if teachers is not None and t%2==1:
            real=borrowed(y,b,teachers,g)
        opt.zero_grad(set_to_none=True)
        f,q=net.log_parts(x[b],ids,real[:,-1],real[:,:-1],valid[b,:-1],False,bool((t//2)%2))
        (-(f+q).mean()/n).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.7)
        opt.step()
    file.with_suffix('.json').write_text(json.dumps(dict(best=best,curve=history,seconds=time.perf_counter()-start),indent=2))
    print('Native',n,seed,mode,best,round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--modes',nargs='+',default=['real','distilled'])
    p.add_argument('--budget',type=int,default=900)
    a=p.parse_args()
    torch.set_num_threads(3)
    for s in a.seeds:
        for mode in a.modes:
            run(a.width,s,a.budget,mode)
