"""Finite cardinality tilts of a count-preserving terminal severity mixture."""
import torch
from torch import nn

from rc3kernel import count_tree,count_mass,allocate,draw
from severity import class_mask,severity_logprob,sample_severity


def independent_law(logits,weights):
    """Product of the exact stock marginals under a shared latent mode."""
    # A masked grade has exactly zero mass in every mode.
    p=(logits.exp()*weights.exp()[:,:,None,None]).sum(1,keepdim=True)
    return p.log(),weights.new_zeros((len(weights),1))


def analytic_pairs(logits,weights):
    p=logits[...,0].exp().double()
    w=weights.exp().double()
    mean=(p*w[...,None]).sum(1)
    common=(p*w[...,None]).transpose(1,2)@p
    independent=mean[:,:,None]*mean[:,None,:]
    ids=torch.arange(mean.shape[-1],device=p.device)
    common[:,ids,ids]=mean
    independent[:,ids,ids]=mean
    return mean,common,independent


def extreme_counts(logits):
    # The nondistressed stocks become deterministic zero leaves without discarding them.
    p=logits[...,0].double().exp()
    laws=torch.stack((p,1-p),-1)
    tree=count_tree(laws,distress=1)
    return count_mass(tree,p.shape[-1]),tree


def tilted_components(logits,weights,potential):
    mass,tree=extreme_counts(logits)
    weighted=mass*torch.exp(weights.double()[:,:,None]+potential.double()[:,None,:])
    z=weighted.sum((-1,-2))
    return weighted,z.log(),tree


def tilted_logprob(logits,weights,potential,labels,components=None):
    if components is None:
        components=tilted_components(logits,weights,potential)
    _,z,_=components
    s=(labels==0).sum(-1)
    tilt=potential.gather(-1,s[:,None]).squeeze(-1)
    return severity_logprob(logits,weights,labels)+tilt-z


def sample_tilted(logits,weights,potential,rng,components=None):
    weighted,_,tree=tilted_components(logits,weights,potential) if components is None else components
    b,z,k=weighted.shape
    cell=draw(weighted.reshape(b,-1),rng)
    mode,quota=cell//k,cell%k
    at=torch.arange(b,device=weights.device)
    selected_tree=[x[at,mode] for x in tree]
    extremes=allocate(selected_tree,quota,rng,k-1)
    grades=logits[at,mode].exp()
    # Draw remaining grades conditional on the new extreme identities.
    grades=grades.clone()
    grades[...,0]=0
    y=draw(grades,rng)
    return torch.where(extremes,torch.zeros_like(y),y)


class ExtremeHead(nn.Module):
    def __init__(self,features,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer('bins',torch.arange(7)<2)
        if kind=='static':
            self.coefficient=nn.Parameter(torch.zeros(4))
        else:
            self.market=nn.Embedding(7,10)
            self.asset=nn.Embedding(129,16)
            self.encode=nn.Sequential(nn.Linear(features+17,48),nn.SiLU(),nn.Linear(48,24))
            self.context=nn.Sequential(nn.Linear(24*2+12,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
            self.coef=nn.Linear(24,4)
            nn.init.zeros_(self.coef.weight)
            nn.init.zeros_(self.coef.bias)
            if kind in ('refit','joint_tail'):
                self.local=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
                self.grade=nn.Linear(32,7)
                self.shift=nn.Linear(32,14)
                self.gate=nn.Linear(24,4)
                self.mode=nn.Parameter(torch.randn(4,2)*.15)
                for layer in (self.grade,self.shift,self.gate):
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(self,h,ids,m,flags,logits,weights):
        c=flags.sum(-1)
        d=flags.shape[-1]
        ar=torch.arange(d+1,device=h.device)
        u=(ar[None]/c[:,None].clamp_min(1)).clamp_max(1)
        basis=torch.stack((u,u.square(),u**3,(u-.65).clamp_min(0)),-1)
        if self.kind=='static':
            coef=self.coefficient[None].expand(len(h),-1)
        else:
            ft=flags[...,None].to(h.dtype)
            local=self.encode(torch.cat((h,self.asset(ids)[None].expand(len(h),-1,-1),ft),-1))
            vol=h[...,:7].square().mean((1,2)).sqrt()[:,None]
            context=self.context(torch.cat((local.mean(1),(local*ft).mean(1),self.market(m),(c/d)[:,None],vol),-1))
            coef=self.coef(context)
            if self.kind in ('refit','joint_tail'):
                z=self.local(torch.cat((local,context[:,None].expand(-1,d,-1)),-1))
                shift=torch.einsum('bdkr,zr->bzdk',self.shift(z).reshape(len(h),d,7,2),self.mode)
                logits=(logits+1.75*self.grade(z)[:,None].tanh()+shift.tanh()).masked_fill(~class_mask(flags)[:,None],-torch.inf).log_softmax(-1)
                weights=(weights+self.gate(context).tanh()).log_softmax(-1)
        potential=(basis*coef[:,None].tanh()*2.).sum(-1)
        return logits,weights,potential
