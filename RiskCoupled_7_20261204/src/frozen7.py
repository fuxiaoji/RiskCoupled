"""Freeze scale and ordinal severity across the identity comparisons."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from archive7 import ROOT,RESULT,V5,V6
from rc3kernel import SEEDS
from quota7 import masks
from train7 import data
from deploy import Deployed
from student import ScaleHead,scale_reference,summarize_prefix
from severity import SeverityHead,empirical_grades
from extreme import ExtremeHead,tilted_logprob,sample_tilted
from experiment import load_severity


def bundle(n,seed):
    return V6/"results"/f"student_bundle_{n}_{seed}_12.pt"


def macro_path(n,seed):
    return RESULT/f"macro_{n}_{seed}.npz"


def grade_path(n,seed):
    return RESULT/f"grade_reference_{n}_{seed}.pt"


def valid_joint(scores,legal):
    p,q=masks(legal[:,:-1])
    grid=torch.arange(legal.shape[1],device=legal.device)
    allowed=(grid[None]>=q.sum(-1,keepdim=True))&(grid[None]<=(p|q).sum(-1,keepdim=True))
    z=scores*allowed[:,None]*legal[:,-1,:,None]
    return z/z.sum((-1,-2),keepdim=True)


@torch.inference_mode()
def scale_forecast(model,h,slot,p,rng):
    out=model.chain.generate_prefix(h,model.ids,slot,model.steps,p,rng)
    ref=scale_reference(out[3],out[1])[0]
    args=(model.scale.encode(h).repeat_interleave(p,0),summarize_prefix(out),ref)
    law=model.scale(*args).exp().reshape(len(h),p,7,h.shape[1]).mean(1)
    return valid_joint(law,model.chain.valid[slot])


@torch.inference_mode()
def scale_direct(model,h,legal):
    z=model(model.encode(h),h.new_zeros((len(h),21)),None,history_only=True).exp()
    return valid_joint(z,legal)


def load_direct(n,seed,features,device):
    net=ScaleHead(features,n).to(device).eval()
    source=V6/"results"/f"scale_{n}_{seed}_history_only_12.pt"
    net.load_state_dict(torch.load(source,weights_only=True,map_location=device))
    return net


@torch.inference_mode()
def bank(n,seed,p=64):
    target=macro_path(n,seed)
    if target.exists():
        return
    a,x,y,ids,_,_,legal=data(n)
    use=np.flatnonzero(a["split"]>0)
    slot=torch.as_tensor(a["slot"],device=x.device)
    mac=Deployed(bundle(n,seed))
    direct=load_direct(n,seed,x.shape[-1],x.device)
    g=torch.Generator(device=x.device).manual_seed(24066+seed)
    cols=[]; hcols=[]
    start=time.perf_counter()
    for b in np.array_split(use,int(np.ceil(len(use)/12))):
        cols.append(scale_forecast(mac,x[b],slot[b],p,g).float().cpu().numpy())
        hcols.append(scale_direct(direct,x[b],legal[b]).float().cpu().numpy())
    np.savez_compressed(target,indices=use,joint=np.concatenate(cols),direct=np.concatenate(hcols),paths=p)
    print("Macro",n,seed,p,round(time.perf_counter()-start,1),flush=True)


class Reference(nn.Module):
    """A history-only input calibration for the archived severity modules."""
    def __init__(self,f):
        super().__init__()
        self.asset=nn.Embedding(129,12)
        self.market=nn.Embedding(7,10)
        self.local=nn.Sequential(nn.Linear(f+12,40),nn.SiLU(),nn.Linear(40,36),nn.SiLU())
        self.out=nn.Sequential(nn.Linear(83,48),nn.SiLU(),nn.Linear(48,7))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,h,ids,m,c,emp):
        u=self.local(torch.cat((h,self.asset(ids)[None].expand(len(h),-1,-1)),-1))
        ctx=torch.cat((u.mean(1),self.market(m),(c/h.shape[1])[:,None]),-1)
        shift=self.out(torch.cat((u,ctx[:,None].expand(-1,h.shape[1],-1)),-1))
        return emp[m]+8*(shift/8).tanh()


class Marks(nn.Module):
    def __init__(self,n,seed,f,y_fit,trained=True):
        super().__init__()
        self.early=load_severity(n,seed,"rolling",12,f,"modes").requires_grad_(False)
        self.late=ExtremeHead(f,"joint_tail").cuda().eval()
        self.late.load_state_dict(torch.load(V5/"results"/f"extreme_{n}_{seed}_joint_tail.pt",map_location="cuda",weights_only=True))
        self.late.requires_grad_(False)
        self.reference=Reference(f).cuda()
        if trained:
            self.reference.load_state_dict(torch.load(grade_path(n,seed),map_location="cuda",weights_only=True))
        self.register_buffer("emp",empirical_grades(y_fit),persistent=False)

    def law(self,h,ids,m,flags,legal):
        c=flags.sum(-1)
        r=self.reference(h,ids,m,c,self.emp)
        p,w=self.early(h,ids,m,flags,r)
        # Only the active class participates in the likelihood or sampler.
        p=(p.masked_fill(~legal[:,None],-torch.inf)).log_softmax(-1)
        p,w,phi=self.late(h,ids,m,flags,p,w)
        p=(p.masked_fill(~legal[:,None],-torch.inf)).log_softmax(-1)
        return p,w,phi

    def logp(self,h,ids,m,y,legal):
        p,w,phi=self.law(h,ids,m,y<2,legal)
        return tilted_logprob(p,w,phi,y)

    def sample(self,h,ids,m,f,legal,rng):
        p,w,phi=self.law(h,ids,m,f,legal)
        return sample_tilted(p,w,phi,rng)


def fit_grade(n,seed,budget=600):
    path=grade_path(n,seed)
    if path.with_suffix(".json").exists():
        return
    a,x,y,ids,_,_,legal=data(n)
    i=torch.as_tensor(np.flatnonzero(a["split"]==0),device=x.device)
    v=torch.as_tensor(np.flatnonzero(a["split"]==1),device=x.device)
    torch.manual_seed(seed+7712)
    rng=torch.Generator(device=x.device).manual_seed(seed+7119)
    mark=Marks(n,seed,x.shape[-1],y[i],False).eval()
    opt=torch.optim.AdamW(mark.reference.parameters(),lr=.0018,weight_decay=.034)
    best=float("inf"); curve=[]
    now=time.perf_counter()
    for j in range(budget+1):
        if j%100==0 or j==budget:
            with torch.no_grad():
                z=torch.cat([mark.logp(x[b,:-1],ids[:-1],y[b,-1],y[b,:-1],legal[b,:-1]) for b in v.split(56)])
                trial=-z.mean().item()/n
            curve.append([j,trial])
            if trial<best:
                best=trial
                torch.save(mark.reference.state_dict(),path)
        if j==budget:
            break
        idx=i[torch.randint(len(i),(56 if n==64 else 48,),device=x.device,generator=rng)]
        opt.zero_grad(set_to_none=True)
        loss=-mark.logp(x[idx,:-1],ids[:-1],y[idx,-1],y[idx,:-1],legal[idx,:-1]).mean()/n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mark.reference.parameters(),1.7)
        opt.step()
    path.with_suffix(".json").write_text(json.dumps(dict(best=best,curve=curve,seconds=time.perf_counter()-now),indent=2))
    print("Frozen multimode severity",n,seed,best,round(time.perf_counter()-now,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("width",type=int)
    p.add_argument("operation",choices=("macro","grade"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=p.parse_args()
    torch.set_num_threads(3)
    for s in args.seeds:
        (bank if args.operation=="macro" else fit_grade)(args.width,s)
