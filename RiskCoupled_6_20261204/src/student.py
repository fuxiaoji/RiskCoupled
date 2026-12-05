"""Support-correct discrete diffusion and the learnable terminal scale bridge."""
import torch
from torch import nn
from torch.nn import functional as F

from rc3kernel import V3,SEEDS,read_old,context,count_tree,count_mass,draw,allocate,score_count,K,T,GRIDS,load
from stage_train import apply_dense
from support import legal_edges,legal_panel,restrict


class SupportedChain(nn.Module):
    def __init__(self,base,edges):
        super().__init__()
        self.base=base
        valid=torch.as_tensor(legal_edges(edges),device=base.q.device)
        self.register_buffer('valid',valid,persistent=False)
        raw=base.q.double()[None,None].expand(2,valid.shape[1],-1,-1,-1)
        q=restrict(raw,valid[:,:,None,None,:])
        # Row-wise projection before composition defines a new valid Markov chain.
        # Archive transitions end at uniform; restriction preserves row independence.
        jumps=torch.zeros((2,T+1,T+1,valid.shape[1],K,K),device=q.device,dtype=torch.float64)
        eye=torch.eye(K,device=q.device,dtype=q.dtype)
        for s in range(T+1):
            jumps[:,s,s]=eye
            for t in range(s+1,T+1):
                jumps[:,s,t]=jumps[:,s,t-1]@q[:,:,t-1]
        self.register_buffer('bridge_table',jumps.float(),persistent=False)

    def posterior(self,state,slot,s,t):
        qst=self.bridge_table[slot,s,t]
        terminal=qst.gather(-1,state[...,None,None].expand(-1,-1,K,1)).squeeze(-1)
        q0s=self.bridge_table[slot,torch.zeros_like(s),s]
        mass=q0s*terminal[...,None,:]
        return mass/mass.sum(-1,keepdim=True).clamp_min(1e-28)

    def perturb(self,y,slot,g,steps=None):
        b=len(y)
        if steps is None:
            h=(1<<torch.randint(3,(b,),device=y.device,generator=g))
        else:
            h=y.new_full((b,),12//steps)
        s=torch.randint(T,(b,),device=y.device,generator=g)//h*h
        t=s+h
        q0=self.bridge_table[slot,torch.zeros_like(s),t]
        cumulative=q0.gather(-2,y[...,None,None].expand(-1,-1,1,K)).squeeze(-2)
        state=draw(cumulative,g)
        bridges=self.posterior(state,slot,s,t)
        real=bridges.gather(-2,y[...,None,None].expand(-1,-1,1,K)).squeeze(-2)
        return state,s,t,bridges,real

    def read(self,c,state,slot,s,t,bridge=None):
        b=self.base
        logits,phi,adapter=b.readout(c,state,s,t)
        valid=self.valid[slot]
        clean=restrict(b.clean(logits),valid)
        prev=clean if bridge is None else (clean[...,None]*bridge).sum(-2)
        return logits,phi,adapter,prev

    def laws(self,logits,adapter,market,slot,bridge=None):
        clean=restrict(self.base.industry_law(logits,adapter,market,None),self.valid[slot,:-1])
        return clean if bridge is None else (clean[...,None]*bridge[:,:-1]).sum(-2)

    def forward_context(self,x,ids):
        return context(self.base,x,ids)

    def generate_prefix(self,x,ids,slot,steps,paths,g):
        ctx=self.forward_context(x,ids).repeat_interleave(paths,0)
        slot=slot.repeat_interleave(paths)
        state=draw(self.valid[slot].float(),g)
        n=state.shape[-1]-1
        for t,s in zip(GRIDS[steps],GRIDS[steps][1:]):
            ss=state[:,0].new_full((len(state),),s)
            tt=ss+int(t-s)
            bridge=None if s==0 else self.posterior(state,slot,ss,tt)
            logits,phi,adapter,prev=self.read(ctx,state,slot,ss,tt,bridge)
            if s==0:
                return logits,phi,adapter,prev,state,slot
            table,_,_=scale_reference(prev,phi,False)
            z=draw(table.exp().flatten(-2),g)
            m,c=z//(n+1),z%(n+1)
            laws=self.laws(logits,adapter,m,slot,bridge)
            tree=count_tree(laws)
            flags=allocate(tree,c,g,n)
            sample=draw(laws*(flags[...,None]==(torch.arange(K,device=ctx.device)<2)),g)
            state=torch.cat((sample,m[:,None]),-1)
        raise RuntimeError('Missing terminal bridge.')


def scale_reference(prev,phi,precise=True):
    p=prev.double() if precise else prev
    mass=count_mass(count_tree(p[:,:-1]),p.shape[1]-1)
    raw=p[:,-1].clamp_min(1e-35).log()[...,None]+mass.clamp_min(1e-35 if not precise else 1e-300).log()[:,None]+phi
    norm=raw.flatten(1).logsumexp(-1)
    return raw-norm[:,None,None],norm,mass


def observed_cell(prev,phi,norm,market,count):
    p=prev[:,:-1].double()
    odds=p[...,:2].sum(-1).clamp_min(1e-30).log()-p[...,2:].sum(-1).clamp_min(1e-30).log()
    logc,_=score_count(odds,count)
    b=torch.arange(len(p),device=p.device)
    return prev[b,-1,market].double().log()+logc+phi[b,market,count]-norm


def read(n,seed):
    a,x,y,ids=load(n,True)
    base=read_old(n,'composition',seed)
    apply_dense(base,n,seed,x.shape[-1])
    chain=SupportedChain(base,a['edges']).cuda()
    slots=torch.as_tensor(a['slot'],device=x.device)
    legal_panel(a,x.device)
    return a,x,y,ids,slots,chain


class ScaleHead(nn.Module):
    """Prefix-conditional distributional readout with an internal reference gate."""
    def __init__(self,features,n):
        super().__init__()
        self.n=n
        self.history=nn.Sequential(nn.Linear(features,48),nn.SiLU(),nn.Linear(48,36))
        self.mix=nn.Sequential(nn.Linear(108+21,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.market=nn.Linear(64,7)
        self.params=nn.Linear(64,7*3*3)
        self.tilt=nn.Linear(64,7*5)
        self.gate=nn.Linear(64,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,1.7)
        grid=torch.arange(n+1)/n
        self.register_buffer('grid',grid,persistent=False)
        self.register_buffer('basis',torch.stack((grid,grid.square(),grid**3,(grid-.33).relu(),(grid-.67).relu()),0),persistent=False)

    def encode(self,x):
        h=self.history(x)
        return torch.cat((h[:,-1],h[:,:-1].mean(1),h[:,:-1].std(1,unbiased=False)),-1)

    def forward(self,h,prefix,reference,history_only=False):
        if history_only:
            prefix=torch.zeros_like(prefix)
        z=self.mix(torch.cat((h,prefix),-1))
        means,concs,mix=self.params(z).reshape(-1,7,3,3).unbind(-1)
        c=self.grid*self.n
        frac=.004+.992*means.sigmoid()
        tau=1.05+55*concs.sigmoid()
        a=(frac*tau)[...,None]
        b=((1-frac)*tau)[...,None]
        logp=torch.lgamma(a+c)+torch.lgamma(b+self.n-c)-torch.lgamma(c+1)-torch.lgamma(self.n-c+1)
        base=(logp.log_softmax(-1)+mix.log_softmax(-1)[...,None]).logsumexp(-2)
        cond=(base+(2*self.tilt(z).reshape(-1,7,5).tanh())@self.basis).log_softmax(-1)
        mq=self.market(z).log_softmax(-1)[...,None]+cond
        if history_only:
            return mq
        # Internal mixture of normalized tables. Both depend on the student's prefix.
        g=self.gate(z)[...,None]
        return torch.logaddexp(reference+F.logsigmoid(-g),mq+F.logsigmoid(g))


def summarize_prefix(out):
    _,_,_,p,state,_=out
    cats=F.one_hot(state[:,:-1],7).float().mean(1)
    return torch.cat((p[:,-1],p[:,:-1].mean(1),cats),-1)
