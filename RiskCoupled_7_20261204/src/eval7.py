"""Measure forecast composition at realized conditions and generate ex-ante scenarios."""
import argparse
import json
import math
import time

import numpy as np
import torch

from archive7 import ROOT,RESULT,V4,V5,V6
from rc3kernel import SEEDS,draw
from quota7 import IdentityNet,conditioned_logprob,conditioned_sample
from train7 import data,ckpt
from frozen7 import Marks,macro_path,bundle
from deploy import Deployed
from sequential_identity import SequentialIdentity


def result_key(n,seed,kind):
    return RESULT/f"eval_{n}_{seed}_{kind}.npz"


def writing(target,**data):
    temp=target.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f,**data)
    temp.replace(target)


class Composition:
    def __init__(self,n,seed,kind,features,device):
        self.kind=kind; self.old=None; self.m=kind
        if kind.startswith(("quota","ordinary")) or kind in ("direct","history"):
            tag="direct" if kind=="history" else kind.rstrip("36")
            k=int(kind[-1]) if kind[-1] in "36" else 1
            self.net=IdentityNet(features,k,"quota" if tag=="quota_refit" else tag).to(device).eval()
            self.net.load_state_dict(torch.load(ckpt(n,seed,tag,k),map_location=device,weights_only=True))
        else:
            if kind=="matched6":
                old=Deployed(bundle(n,seed),device)
                self.net=old.decoder.identity
                self.old=old.decoder.id_context
            else:
                self.net=SequentialIdentity(features).to(device).eval()
                base=V4 if n==64 else V5
                self.net.load_state_dict(torch.load(base/"results"/f"sequential_identity_{n}_{seed}.pt",
                                                    map_location=device,weights_only=True))

    def history(self,x,ids):
        if self.kind in ("sequential","matched6"):
            return x if self.old is None else x+.25*self.old(x).tanh()
        return self.net.history(x,ids)

    def score_sample(self,h,ids,m,c,u,v,f,p,rng,laps=None,shortcut=False):
        """Exact one-step scores or IID reverse-prefix probability averages."""
        n=len(h); d=len(ids)
        expanded=lambda x:x.repeat_interleave(p,0)
        e=lambda a:a.reshape(n,p,d)
        if self.kind in ("sequential","matched6"):
            la=self.net.logprob(h,ids,m,f)
            lb=self.net.logprob(h.flip(1),ids.flip(0),m,f.flip(1))
            ll=torch.logaddexp(la,lb)-math.log(2)
            vals=self.sample(expanded(h),ids,expanded(m),expanded(c),expanded(u),expanded(v),p,rng)
            return ll,vals,torch.zeros_like(ll),torch.zeros_like(ll)
        if self.kind in ("direct","history"):
            l,q=self.net.law(h,m,c,c.new_zeros(n),None,u,v)
            ll=conditioned_logprob(l,q,f,u,v,c)
            ff=conditioned_sample(expanded(l),expanded(q),expanded(u),expanded(v),expanded(c),rng)
            return ll,e(ff),torch.zeros_like(ll),torch.zeros_like(ll)
        log=[]; flags=[]
        rounds=(p+127)//128
        for k in range(rounds):
            take=min(p-128*k,128)
            ex=lambda a:a.repeat_interleave(take,0)
            l,q=self.net.path(ex(h),ex(m),ex(c),ex(u),ex(v),rng,shortcut=shortcut)
            log.append(conditioned_logprob(l,q,ex(f),ex(u),ex(v),ex(c)).reshape(n,take))
            row=conditioned_sample(l,q,ex(u),ex(v),ex(c),rng).reshape(n,take,d)
            flags.append(row)
        z=torch.cat(log,1)
        exact=z.logsumexp(-1)-math.log(p)
        cut=p//2
        delta=z[:,:cut].logsumexp(-1)-math.log(cut)-exact
        rel=(torch.exp(2*(z-z.logsumexp(-1,keepdim=True))).sum(-1)*p-1).clamp_min(0).sqrt()/math.sqrt(p-1)
        return exact,torch.cat(flags,1),delta,rel

    def sample(self,h,ids,m,c,u,v,p,rng,shortcut=False):
        """m and c are flattened and aligned with per-scenario histories."""
        if self.kind in ("sequential","matched6"):
            a=m.new_empty((len(m),len(ids)),dtype=torch.bool)
            order=torch.rand(len(m),generator=rng,device=m.device)<.5
            a[order]=self.net.sample(h[order],ids,m[order],c[order],rng)
            a[~order]=self.net.sample(h[~order].flip(1),ids.flip(0),m[~order],c[~order],rng).flip(1)
            return a if p is None else a.reshape(len(h)//p,p,-1)
        if shortcut:
            l,q=self.net.path(h,m,c,u,v,rng,shortcut=True)
            flag=conditioned_sample(l,q,u,v,c,rng)
        else:
            flag=self.net.sample(h,m,c,u,v,rng)
        return flag if p is None else flag.reshape(len(h)//p,p,-1)


def score_pairs(z,hit):
    p=z.float()
    d=p.shape[-1]
    a,b=torch.triu_indices(d,d,1,device=z.device)
    joint=(p.transpose(1,2)@p)/p.shape[1]
    err=(joint[:,a,b]-(hit[:,a]&hit[:,b]).float()).square().mean(-1)
    return err,joint[:,a,b].mean(-1)


def nll_columns(j,m,c):
    z=j[torch.arange(len(m),device=m.device),m]
    ids=torch.arange(len(c),device=c.device)
    mass=z[ids,c]
    cdf=(z/z.sum(-1,keepdim=True)).cumsum(-1)[:,:-1]
    event=c[:,None]<=torch.arange(j.shape[-1]-1,device=c.device)
    rps=(cdf-event.float()).square().mean(-1)
    return mass.clamp_min(1e-30).log(),rps


METRICS=("joint_nll","identity_nll","severity_nll","conditional_count_rps",
         "asset_brier_given_market_count","pair_brier_given_market_count","pair_probability_given_market_count",
         "asset_brier_ex_ante","pair_brier_ex_ante","pair_probability_ex_ante",
         "bottom_pair_brier_ex_ante","joint_bottom_brier_ex_ante","joint_bottom_probability_ex_ante",
         "native6_marks_joint_nll","half_minus_full_identity_nll","mc_relative_se")

@torch.inference_mode()
def sampling(comp,grade,h,ids,j,u,v,legal,p,rng,shortcut=False):
    b,d=h.shape[:2]
    ctx=comp.history(h,ids)
    pieces=[]
    limit=max(32,2048//b)
    for left in range(0,p,limit):
        take=min(limit,p-left)
        exp=lambda a:a.repeat_interleave(take,0)
        cell=draw(j.flatten(1).repeat_interleave(take,0),rng)
        m,c=cell//(d+1),cell%(d+1)
        f=comp.sample(exp(ctx),ids,m,c,exp(u),exp(v),None,rng,shortcut=shortcut)
        allowed=exp(legal)
        y=grade.sample(exp(h),ids,m,f,allowed,rng)
        if not ((f.sum(-1)==c).all() and ((y<2)==f).all() and allowed.gather(-1,y[...,None]).all()):
            raise ValueError("Invalid realized quota or grade.")
        pieces.append(torch.cat((y,m[:,None]),-1).reshape(b,take,d+1))
    return torch.cat(pieces,1)


@torch.inference_mode()
def evaluate(n,seed,kind,p=384,likelihood_paths=256):
    target=result_key(n,seed,kind)
    tape=RESULT/f"tape_{n}_{seed}_{kind}.npz"
    if target.exists() and tape.exists():
        return
    a,x,y,ids,u,v,legal=data(n)
    if v.any() or (not u.all()):
        raise ValueError("Archived AR controls require free identity support on the historic panel.")
    with np.load(macro_path(n,seed)) as z:
        use=z["indices"]
        j=torch.as_tensor(z["direct" if kind=="history" else "joint"],device=x.device)
        archive_budget=int(z["paths"])
    d=x.shape[1]-1
    mark=Marks(n,seed,x.shape[-1],y[a["split"]==0]).eval()
    native=Deployed(bundle(n,seed)).decoder
    comp=Composition(n,seed,kind,x.shape[-1],x.device)
    rng=torch.Generator(device=x.device).manual_seed(seed+119394)
    rng_paths=torch.Generator(device=x.device).manual_seed(seed+129392)
    rng_short=torch.Generator(device=x.device).manual_seed(seed+153998)
    columns=[]; tapes=[]; diag=[]
    start=time.perf_counter()
    for ix in np.array_split(np.arange(len(use)),int(np.ceil(len(use)/12))):
        indices=use[ix]; hist=x[indices,:-1]; sy=y[indices,:-1]
        m=y[indices,-1]; flag=sy<2; c=flag.sum(-1)
        legal_set=legal[indices,:-1]; free,forced=u[indices],v[indices]
        context=comp.history(hist,ids[:-1])
        l,sf,h,rel=comp.score_sample(context,ids[:-1],m,c,free,forced,flag,likelihood_paths,rng)
        if kind.startswith("quota"):
            sh,_,_,_=comp.score_sample(context,ids[:-1],m,c,free,forced,flag,likelihood_paths,rng_short,shortcut=True)
            diag.append((-sh/n).cpu().numpy())
        if not (sf.sum(-1)==c[:,None]).all():
            raise ValueError("Illegal conditional identity")
        asset=(sf.float().mean(1)-flag.float()).square().mean(-1)
        pair,mean=score_pairs(sf,flag)
        g=mark.logp(hist,ids[:-1],m,sy,legal_set)
        nn=hist+.25*native.grade_context(hist).tanh()
        ga=native.mark.logprob(nn,ids[:-1],m,sy,False,legal_set)
        gb=native.mark.logprob(nn,ids[:-1],m,sy,True,legal_set)
        nativegrade=torch.logaddexp(ga,gb)-math.log(2)
        lp,rps=nll_columns(j[ix],m,c)
        zx=sampling(comp,mark,hist,ids[:-1],j[ix],free,forced,legal_set,p,rng_paths)
        ef=zx[:,:,:-1]<2
        ex_asset=(ef.float().mean(1)-flag.float()).square().mean(-1)
        ex_pair,ex_p=score_pairs(ef,flag)
        low=zx[:,:,:-1]==0
        actual_low=sy==0
        low_pair,_=score_pairs(low,actual_low)
        threshold=(n+7)//8
        Pr=(low.sum(-1)>=threshold).float().mean(1)
        breadth=(Pr-(actual_low.sum(-1)>=threshold).float()).square()
        cols=(-(lp+l+g)/n,-l/n,-g/n,rps,asset,pair,mean,ex_asset,ex_pair,ex_p,low_pair,breadth,Pr,
              -(lp+l+nativegrade)/n,-h/n,rel)
        columns.append(torch.stack(cols,-1).cpu().numpy())
        tapes.append(zx.cpu().numpy().astype(np.uint8))
    extra={"shortcut_nll":np.concatenate(diag)} if diag else {}
    writing(target,dates=a["dates"][use],slot=a["slot"][use],split=a["split"][use],metrics=METRICS,
            scores=np.concatenate(columns),paths=p,prefixes=likelihood_paths,scale_prefixes=archive_budget,
            elapsed=time.perf_counter()-start,**extra)
    writing(tape,dates=a["dates"][use],slot=a["slot"][use],split=a["split"][use],
            tokens=np.concatenate(tapes))
    print("Evaluate",n,seed,kind,round(time.perf_counter()-start,1),flush=True)


def choose(n):
    ranks={}
    for tag in ("quota3","quota6","quota_refit3"):
        vals=[]
        for seed in SEEDS:
            with np.load(result_key(n,seed,tag)) as a:
                vals.append(a["scores"][a["split"]==1,1].mean().item())
        ranks[tag]=float(np.mean(vals))
    selected=min(ranks,key=ranks.get)
    (RESULT/f"selection_{n}.json").write_text(json.dumps({"winner":selected,"validation":ranks},indent=2))
    print("Selection",n,selected,ranks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("width",type=int)
    p.add_argument("--kinds",nargs="+",default=("direct","history","sequential","matched6","ordinary3","quota3","quota6","quota_refit3"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--paths",type=int,default=384)
    p.add_argument("--prefixes",type=int,default=256)
    p.add_argument("--choose",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    for k in a.kinds:
        for s in a.seeds:
            evaluate(a.width,s,k,a.paths,a.prefixes)
    if a.choose:
        choose(a.width)
