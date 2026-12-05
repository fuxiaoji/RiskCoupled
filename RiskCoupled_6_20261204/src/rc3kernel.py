"""RiskCoupled exact count-conditioned mixture with separate identity and grade laws."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
V2=ROOT.parent/'RiskCoupled_2_20261204'
V3=ROOT.parent/'RiskCoupled_3_20261204'
V4=ROOT.parent/'RiskCoupled_4_20261204'
sys.dont_write_bytecode=True
sys.path.insert(0,str(V2/'src'))
from risk_model import RiskComposition,bridge_components,GRIDS,K,T
from cardinality import count_tree,count_mass,draw,allocate,log_joint,variational_kl
SEEDS=(42,1024,2026)


def score_count(odds,count):
    """Exact selected coefficient, with a tilt to keep its evaluation in range."""
    n=odds.shape[-1]
    if n<=32:
        op=odds.double()
        tree=count_tree(torch.stack((op.sigmoid(),(-op).sigmoid()),-1),distress=1)
        log_mass=count_mass(tree,n).gather(-1,count[...,None])[...,0].log()
        return log_mass.to(odds.dtype),tree
    with torch.no_grad():
        target=(count.to(odds.dtype).clamp(.1,n-.1)/n).logit()
        lo=target-odds.amax(-1)
        hi=target-odds.amin(-1)
        for _ in range(6 if n<=64 else 7):
            mid=(lo+hi)/2
            small=(odds+mid[...,None]).sigmoid().sum(-1)<count
            lo=torch.where(small,mid,lo)
            hi=torch.where(small,hi,mid)
        shift=(lo+hi)/2
    tilted=odds+shift[...,None]
    tree=count_tree(torch.stack((tilted.sigmoid(),(-tilted).sigmoid()),-1),distress=1)
    mass=count_mass(tree,n).gather(-1,count[...,None])[...,0]
    out=mass.clamp_min(1e-35).log()+(F.softplus(tilted)-F.softplus(odds)).sum(-1)-shift*count
    out=torch.where(count==0,F.logsigmoid(-odds).sum(-1),out)
    out=torch.where(count==n,F.logsigmoid(odds).sum(-1),out)
    return out,tree


def split_law(p):
    logp=p.clamp_min(1e-24).log()
    low=logp[...,:2].logsumexp(-1)
    high=logp[...,2:].logsumexp(-1)
    return low-high,torch.cat((logp[...,:2]-low[...,None],logp[...,2:]-high[...,None]),-1)


def emission_logs(odds,grades,pi,y):
    flag=y<2
    count=flag.sum(-1)[:,None].expand(-1,odds.shape[1])
    lb,_=score_count(odds,count)
    ll=F.logsigmoid(torch.where(flag[:,None],odds,-odds)).sum(-1)-lb
    bands=grades.gather(-1,y[:,None,:,None].expand(-1,odds.shape[1],-1,1))[...,0].sum(-1)
    return (ll+pi).logsumexp(-1),(ll+bands+pi).logsumexp(-1)


def sample_emission(odds,grades,pi,count,gen):
    selected=draw(pi.exp(),gen)
    rows=torch.arange(len(selected),device=odds.device)
    odds,grades=odds[rows,selected],grades[rows,selected]
    _,tree=score_count(odds,count)
    flags=allocate(tree,count,gen,odds.shape[-1])
    return draw(grades.exp()*(flags[...,None]==(torch.arange(7,device=count.device)<2)),gen)


class CompositionHead(nn.Module):
    def __init__(self,modes,features,joint=False):
        super().__init__()
        self.modes=modes
        self.joint=joint
        self.identity_temp=nn.Parameter(torch.tensor(-.48))
        self.grade_temp=nn.Parameter(torch.tensor([-.54,-.54]))
        self.anchor=nn.Parameter(torch.tensor(-.35))
        self.context=nn.Sequential(nn.Linear(features,16),nn.SiLU(),nn.Linear(16,4))
        self.assets=nn.Embedding(129,4)
        self.market=nn.Embedding(7,4)
        self.base_grade=nn.Embedding(129,7)
        self.mode=nn.Parameter(torch.randn(modes,4)*.12)
        self.gate=nn.Linear(7,modes)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.base_grade.weight)
        if joint:
            self.base_delta=nn.Linear(features,7)
            nn.init.zeros_(self.base_delta.weight)
            nn.init.zeros_(self.base_delta.bias)

    def forward(self,base,legacy,x,m,c,ids):
        a,grade=split_law(base)
        b,old_grade=split_law(legacy)
        anchor=self.anchor.sigmoid()
        ident=(1-anchor)*a+anchor*b
        grade=(1-anchor)*grade+anchor*old_grade
        if self.joint:
            delta=.6*torch.tanh(self.base_delta(x))
            ident=ident+delta[...,:2].mean(-1)-delta[...,2:].mean(-1)
            grade=grade+delta
        features=self.context(x)+self.assets(ids[:-1])[None]
        market=self.market(m)
        load=(features*market[:,None,:]).sum(-1)*.18
        mode=(features[:,None]*self.mode[None,:,None]).sum(-1)
        odds=ident[:,None]*self.identity_temp.exp().clamp(.12,2)+load[:,None]+mode
        temp=self.grade_temp.exp().clamp(.12,2)
        grade=grade*torch.cat((temp[0].expand(2),temp[1].expand(5)))+self.base_grade(ids[:-1])*.3
        grade=torch.cat((grade[...,:2].log_softmax(-1),grade[...,2:].log_softmax(-1)),-1)
        gate=torch.cat((market,c[:,None]/x.shape[1],x.mean((1,2))[:,None],x[:,:,0].std(1)[:,None]),-1)
        return odds,grade[:,None].expand(-1,self.modes,-1,-1),self.gate(gate).log_softmax(-1)


def old_emission(p):
    odds,grades=split_law(p)
    return odds[:,None],grades[:,None],odds.new_zeros(len(odds),1)


def read_old(n,name,seed):
    model=RiskComposition(name,n,'stocks').cuda().eval()
    path=V2/'results'/f'stocks{min(n,64)}'/'models'/name/str(seed)/'600.pt'
    model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['model'])
    return model


def context(model,x,ids):
    h=model.history(x[...,:14],ids)
    if hasattr(model,'extra_features'):
        h=h+model.extra_features(x[...,14:])
    return h


def rollout(model,x,ids,steps,paths,gen,strengths=None):
    ctx=context(model,x,ids).repeat_interleave(paths,0)
    d=x.shape[1]
    state=torch.randint(K,(len(ctx),d),device=x.device,generator=gen)
    grid=GRIDS[steps]
    for t,s in zip(grid,grid[1:]):
        a=torch.full_like(state[:,0],s)
        b=torch.full_like(a,t)
        logits,phi,adapter=model.readout(ctx,state,a,b)
        base=model.clean(logits)
        if s==0:
            return logits,phi,adapter,base
        bridge=bridge_components(model.cumul,model.jumps,state,a,b)
        base=(base[...,None]*bridge).sum(-2)
        j,_,tree=log_joint(base,phi)
        selected=draw(j.flatten(-2),gen)
        market,count=selected//d,selected%d
        if adapter is None:
            law=base[:,:-1]
        else:
            if strengths is not None:
                adapter=(adapter[0]*strengths[s,t],adapter[1])
            law=model.industry_law(logits,adapter,market,bridge)
            tree=count_tree(law)
        flag=allocate(tree,count,gen,d-1)
        tokens=draw(law*(flag[...,None]==(torch.arange(7,device=x.device)<2)),gen)
        state=torch.cat((tokens,market[:,None]),-1)
    raise ValueError('Expected a terminal transition.')


def terminal_cell(model,output,market,count):
    logits,phi,adapter,base=output
    j,_,_=log_joint(base,phi,precise=True)
    rows=torch.arange(len(j),device=base.device)
    b=base[:,:-1]
    legacy=b if adapter is None else model.industry_law(logits,adapter,market,None)
    observed=j[rows,market,count]
    if b.shape[1]>64:
        odds,_=split_law(b)
        lb,_=score_count(odds,count)
        bm=count_mass(count_tree(b.double()),b.shape[1]).log()
        logz=(base[:,-1].double().log()[...,None]+phi+bm[:,None]).logsumexp((-1,-2))
        observed=base[rows,-1,market].double().log()+phi[rows,market,count]+lb-logz
    return b,legacy,j[rows,market].exp(),observed,j.exp()


def load(n,dense=False,device="cuda"):
    filename=V3/'results'/f'panel{n}.npz' if dense else V2/'results'/f'stocks{n}'/'panel.npz'
    with np.load(filename) as data:
        a=dict(data)
    return a,torch.as_tensor(a['x'],device=device),torch.as_tensor(a['y'],device=device),torch.as_tensor(a['ids'],device=device)

