"""A quota-preserving Markov chain and normalized neural reverse bridges."""
import math

import torch
from torch import nn
from torch.nn import functional as F

import archive7
from rc3kernel import count_tree,count_mass,allocate,draw


def masks(legal):
    low=legal[...,:2].any(-1)
    high=legal[...,2:].any(-1)
    return low&high,low&~high


def ranks(u):
    order=u.argsort(-1,descending=True)
    return torch.empty_like(order).scatter_(-1,order,torch.arange(u.shape[-1],device=u.device).expand_as(order))


def random_scores(shape,device,rng):
    return torch.rand(shape,device=device,generator=rng)


def uniform(feasible,forced,quota,rng):
    keys=random_scores(feasible.shape,feasible.device,rng)
    need=quota-forced.sum(-1)
    return (ranks(keys.masked_fill(~feasible,-1))<need[:,None])|forced


def block(state,feasible,size,rng):
    keys=random_scores(state.shape,state.device,rng)
    inside=ranks(keys.masked_fill(~feasible,-1))<size[:,None]
    local=(state&inside).sum(-1)
    new=ranks(random_scores(state.shape,state.device,rng).masked_fill(~inside,-1))<local[:,None]
    return torch.where(inside,new,state)


def swap(state,feasible,rng):
    keys=random_scores(state.shape,state.device,rng)
    yes=state&feasible; no=(~state)&feasible
    a=keys.masked_fill(~yes,-1).argmax(-1)
    b=keys.masked_fill(~no,-1).argmax(-1)
    ok=yes.any(-1)&no.any(-1)
    rows=torch.arange(len(state),device=state.device)
    out=state.clone()
    out[rows,a]=torch.where(ok,False,state[rows,a])
    out[rows,b]=torch.where(ok,True,state[rows,b])
    return out


def mixing(t,steps):
    return (.71+.19*(t-1)/max(steps-2,1)).clamp(max=.93)


def forward_step(state,free,forced,c,t,steps,rng):
    count=free.sum(-1)
    k=(count*mixing(t,steps)).round().long().clamp_min(1).minimum(count)
    moved=block(state,free,k,rng)
    exchange=random_scores((len(state),),state.device,rng)<.055
    moved=torch.where(exchange[:,None],swap(state,free,rng),moved)
    fresh=uniform(free,forced,c,rng)
    return torch.where((t==steps)[:,None],fresh,moved)


def forward_pair(clean,free,forced,c,t,steps,rng):
    earlier=clean
    current=clean
    for s in range(1,steps+1):
        tau=torch.full_like(t,s)
        branched=forward_step(current,free,forced,c,tau,steps,rng)
        earlier=torch.where((t==s)[:,None],current,earlier)
        current=torch.where((t>=s)[:,None],branched,current)
    return earlier,current


def tilted_tree(logits,free,forced,c):
    # A detached exponential tilt improves selected coefficient conditioning.
    # The conditional distribution and its gradients are invariant to the tilt.
    with torch.no_grad():
        op=logits.detach()
        need=(c-forced.sum(-1)).to(op.dtype)
        total=free.sum(-1).clamp_min(1).to(op.dtype)
        frac=(need/total).clamp(.004,.996)
        offset=frac.logit()-(op*free).sum(-1)/total
        for _ in range(5):
            p=(op+offset[:,None]).sigmoid()
            a=((p*free).sum(-1)-need)/((p*(1-p)*free).sum(-1).clamp_min(.08))
            offset=offset-a.clamp(-1.7,1.7)
    raw=logits+offset[:,None]
    p=torch.where(free,raw.sigmoid(),forced.to(raw.dtype))
    levels=count_tree(torch.stack((p,1-p),-1),distress=1)
    return levels,raw


def conditioned_logprob(logits,weights,chosen,free,forced,c):
    b,z,d=logits.shape
    expanded=lambda a:a.repeat_interleave(z,0)
    e=expanded(free)
    levels,xxx=tilted_tree(logits.flatten(0,1),e,expanded(forced),expanded(c))
    logp=F.logsigmoid(torch.where(expanded(chosen),xxx,-xxx))
    raw=(logp*e).sum(-1)
    mass=count_mass(levels,d).gather(-1,expanded(c)[:,None])[:,0]
    result=(raw-mass.clamp_min(1e-30).log()).reshape(b,z)
    return (result+weights).logsumexp(-1)


def conditioned_sample(logits,weights,free,forced,c,rng):
    pick=draw(weights.exp(),rng)
    selected=logits[torch.arange(len(logits),device=logits.device),pick]
    levels,_=tilted_tree(selected,free,forced,c)
    return allocate(levels,c,rng,logits.shape[-1])


class IdentityNet(nn.Module):
    def __init__(self,features,steps,kind="quota",hidden=48,modes=4):
        super().__init__()
        self.steps=steps
        self.kind=kind
        self.modes=modes
        self.asset=nn.Embedding(129,12)
        self.market=nn.Embedding(7,12)
        self.encode=nn.Sequential(nn.Linear(features+12,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.condition=nn.Sequential(nn.Linear(17,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.noisy=nn.Embedding(3,hidden)
        layer=nn.TransformerEncoderLayer(hidden,4,hidden*2,0.03,activation="gelu",batch_first=True,norm_first=True)
        self.attention=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.out=nn.LayerNorm(hidden)
        self.individual=nn.Linear(hidden,1)
        self.loading=nn.Linear(hidden,4)
        self.mode=nn.Parameter(torch.randn(modes,4)*.28)
        self.mixture=nn.Linear(hidden,modes)
        self.echo=nn.Linear(hidden,1)

    def history(self,x,ids):
        return self.encode(torch.cat((x,self.asset(ids)[None].expand(len(x),-1,-1)),-1))

    def law(self,h,m,c,t,state,free,forced):
        d=h.shape[1]
        clock=t.float()/max(self.steps,1)
        frac=c.float()/d
        local=(c-forced.sum(-1)).float()/free.sum(-1).clamp_min(1)
        f=torch.stack((frac,local,clock,clock.square(),(t==1).float()),-1)
        context=self.condition(torch.cat((self.market(m),f),-1))
        token=self.noisy(state.long() if state is not None else torch.full_like(free,2,dtype=torch.long))
        z=self.out(self.attention(h+context[:,None]+token))
        pooled=z.mean(1)
        base=self.individual(z).squeeze(-1)
        amplitude=self.loading(z).tanh()
        mixture=self.mixture(pooled).log_softmax(-1)
        coeff=(self.mode*.8).tanh()
        odds=base[:,None]+torch.einsum('bdf,kf->bkd',amplitude,coeff)*2
        if state is not None and self.kind=="quota":
            decay=torch.where(t==1,.45,1.0)
            bias=2*self.echo(context).sigmoid()*decay[:,None]
            odds=odds+(state.float()-.5)[:,None]*bias[...,None]
        return odds.clamp(-10,10),mixture

    def path(self,h,m,c,free,forced,rng,stop=0,shortcut=False):
        n=len(m)
        if self.kind=="direct":
            t=c.new_zeros(n)
            return self.law(h,m,c,t,None,free,forced)
        f=uniform(free,forced,c,rng) if self.kind=="quota" else (
            (random_scores(free.shape,free.device,rng)<.5)&free)|forced
        start=1 if shortcut else self.steps
        for level in range(start,max(stop,1)-1,-1):
            t=c.new_full((n,),level)
            l,p=self.law(h,m,c,t,f,free,forced)
            if level==1:
                return l,p
            if self.kind=="quota":
                f=conditioned_sample(l,p,free,forced,c,rng)
            else:
                avg=(l.sigmoid()*p.exp()[...,None]).sum(1)
                f=((random_scores(avg.shape,avg.device,rng)<avg)&free)|forced
        return f

    def sample(self,h,m,c,free,forced,rng):
        l,p=self.path(h,m,c,free,forced,rng)
        return conditioned_sample(l,p,free,forced,c,rng)


def proposal_logprob(model,h,m,c,free,forced,clean,paths,rng,shortcut=False):
    n=len(h)
    expanded=lambda a:a.repeat_interleave(paths,0)
    l,w=model.path(expanded(h),expanded(m),expanded(c),expanded(free),expanded(forced),rng,shortcut=shortcut)
    logs=conditioned_logprob(l,w,expanded(clean),expanded(free),expanded(forced),expanded(c))
    return logs.reshape(n,paths)


def binary_bridge(clean,t,steps,free,forced,rng):
    # D3PM B_t = alpha_t I + (1-alpha_t) U, with an exact final refresh.
    alpha=.56-.20*(t-1).float()/max(steps-1,1)
    alpha=torch.where(t==steps,0,alpha)
    prev=torch.ones_like(alpha)
    for s in range(1,steps):
        prev=torch.where(t>s,prev*(.56-.20*(s-1)/max(steps-1,1)),prev)
    clean=clean.float()
    p=.5+(clean-.5)*prev[:,None]
    r=.5+(p-.5)*alpha[:,None]
    state=((random_scores(r.shape,r.device,rng)<r)&free)|forced
    lk=torch.where(state,(1+alpha[:,None])*.5,(1-alpha[:,None])*.5)
    q=(p*lk)/(p*lk+(1-p)*(1-lk)).clamp_min(1e-20)
    q=torch.where(free,q,forced.float())
    return state,q
