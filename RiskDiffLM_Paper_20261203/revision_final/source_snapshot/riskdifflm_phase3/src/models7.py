"""Genuine categorical Markov and absorbing-mask diffusion with coordinate-aware tokens."""
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"riskdifflm_phase1"/"src"))
from models import SharedRiskTransformer

K=7
STEPS=12

def draw(p,gen=None):
    uniform=torch.rand(p.shape[:-1],device=p.device,generator=gen)
    return (uniform[...,None]>p.cumsum(-1)[...,:-1]).sum(-1)

def backbone(f,d,mode,k):
    module=SharedRiskTransformer(f,d,k+(mode!="d3pm"),d_model=48,n_heads=4,n_layers=2,d_ff=96,
                                 dropout=.05,use_time=(mode!="ar"),causal_target=(mode=="ar"))
    module.head=nn.Linear(48,k)
    return module

class FinanceModel(nn.Module):
    def __init__(self,f,d,mode,k=K):
        super().__init__()
        self.mode=mode
        self.d=d
        self.k=k
        self.net=backbone(f,d,mode,k)
        if mode=="d3pm":
            identity=torch.eye(self.k,dtype=torch.float64)
            uniform=torch.full_like(identity,1/self.k)
            walks=torch.zeros_like(identity)
            steps=torch.arange(self.k-1)
            walks[steps,steps+1]=.5
            walks[steps+1,steps]=.5
            walks[0,0]=walks[-1,-1]=.5
            grid=torch.arange(STEPS+1,dtype=torch.float64)/STEPS
            curve=torch.cos((grid+.008)/1.008*math.pi/2).square()
            beta=1-curve[1:]/curve[:-1]
            q=(1-beta[:,None,None])*identity+beta[:,None,None]*(.6*uniform+.4*walks)
            q[-1]=uniform
            cumul=[identity]
            for step in q:
                cumul.append(cumul[-1]@step)
            torch.testing.assert_close(q.sum(-1),torch.ones_like(q[:,:,0]))
            self.register_buffer("q",q.float())
            self.register_buffer("cumul",torch.stack(cumul).float())

    def posterior(self,x,clean,t):
        q=self.q[t-1]
        qcol=q.gather(2,x[:,None,:].expand(-1,self.k,-1)).transpose(1,2)
        prev=self.cumul[t-1]
        num=prev[:,None,:,:]*qcol[:,:,None,:]
        cond=num/num.sum(-1,keepdim=True).clamp_min(1e-18)
        return (clean[:,:,:,None]*cond).sum(2)

    def ar_logp(self,ctx,y):
        bos=torch.full_like(y[:,:1],self.k)
        shift=torch.cat([bos,y[:,:-1]],dim=1)
        return self.net.forward_from_ctx(ctx,shift).log_softmax(-1)

    def loss(self,history,y,gen=None):
        ctx=self.net.encode_history(history)
        if self.mode=="ar":
            return -self.ar_logp(ctx,y).gather(2,y[:,:,None]).mean()
        batch=len(y)
        step=torch.randint(1,STEPS+1,(batch,),device=y.device,generator=gen)
        time=step.to(ctx.dtype)/STEPS
        if self.mode=="mdlm":
            mask=torch.rand(y.shape,device=y.device,generator=gen)<time[:,None]
            x=torch.where(mask,self.k,y)
            log=self.net.forward_from_ctx(ctx,x,time).log_softmax(-1)
            nll=-log.gather(2,y[:,:,None])[:,:,0]
            return ((nll*mask).mean(1)*STEPS/step).mean()
        q0=self.cumul[step]
        x=draw(q0[torch.arange(batch,device=y.device)[:,None],y],gen)
        log=self.net.forward_from_ctx(ctx,x,time).float().log_softmax(-1)
        clean=F.one_hot(y,self.k).float()
        truth=self.posterior(x,clean,step)
        pred=self.posterior(x,log.exp(),step)
        ce=-log.gather(2,y[:,:,None])[:,:,0].mean(1)
        kl=(truth*(truth.clamp_min(1e-18).log()-pred.clamp_min(1e-18).log())).sum(-1).mean(1)
        return (torch.where(step==1,ce,kl)*STEPS+.01*ce).mean()

    def components(self,ctx,gen=None):
        """Last reverse-step factor law for independent unconditional prefixes."""
        b=len(ctx)
        dev=ctx.device
        if self.mode=="ar":
            raise ValueError("AR uses its ordered ancestral sample")
        if self.mode=="d3pm":
            x=torch.randint(self.k,(b,self.d),device=dev,generator=gen)
        else:
            x=torch.full((b,self.d),self.k,device=dev,dtype=torch.long)
        for step in range(STEPS,0,-1):
            idx=torch.full((b,),step,device=dev,dtype=torch.long)
            p=self.net.forward_from_ctx(ctx,x,idx.float()/STEPS).float().softmax(-1)
            if step==1:
                if self.mode=="d3pm":
                    return p
                known=F.one_hot(x.clamp(max=self.k-1),self.k).float()
                return torch.where((x==self.k)[:,:,None],p,known)
            if self.mode=="d3pm":
                x=draw(self.posterior(x,p,idx),gen)
            else:
                new=(x==self.k)&(torch.rand(x.shape,device=dev,generator=gen)<1/step)
                x=torch.where(new,draw(p,gen),x)
        raise RuntimeError("Invalid timestep")

    @torch.inference_mode()
    def sample(self,x,n,gen=None):
        ctx=self.net.encode_history(x).repeat_interleave(n,dim=0)
        if self.mode=="ar":
            b=len(ctx)
            tokens=torch.full((b,self.d),self.k,device=x.device,dtype=torch.long)
            for i in range(self.d):
                logits=self.net.forward_from_ctx(ctx,tokens)[:,i].float()
                if i+1<self.d:
                    tokens[:,i+1]=draw(logits.softmax(-1),gen)
                else:
                    last=draw(logits.softmax(-1),gen)
            return torch.cat([tokens[:,1:],last[:,None]],1).reshape(len(x),n,self.d)
        out=draw(self.components(ctx,gen),gen)
        return out.reshape(len(x),n,self.d)

    @torch.inference_mode()
    def condition(self,x,n,allowed,gen=None):
        """Return draws inside a general coordinate-subset event, and its estimated probability."""
        if len(x)!=1:
            raise ValueError("Condition one historical context at a time")
        if allowed.shape!=(self.d,self.k) or not allowed.any(1).all():
            raise ValueError("Each coordinate needs at least one allowed token")
        if self.mode=="ar":
            states=self.sample(x,n,gen)[0]
            ok=allowed[torch.arange(self.d,device=x.device),states].all(1)
            return states[ok],float(ok.float().mean()),int(ok.sum())
        p=self.components(self.net.encode_history(x).expand(n,-1,-1),gen)
        mass=p*allowed
        corr=mass.sum(-1)
        z=corr.prod(1)
        valid=z.sum()
        if not valid>0:
            return torch.empty((0,self.d),device=x.device,dtype=torch.long),0.,0.
        idx=torch.multinomial(z,n,replacement=True,generator=gen)
        draws=draw(mass[idx]/corr[idx,:,None],gen)
        return draws,float(z.mean()),float(valid.square()/z.square().sum())

    @torch.inference_mode()
    def point_logprob(self,x,y,n,gen=None):
        """Log of an unbiased probability estimate for each observed joint cell."""
        ctx=self.net.encode_history(x)
        if self.mode=="ar":
            return self.ar_logp(ctx,y).gather(2,y[:,:,None]).sum(1)[:,0]
        ctx=ctx.repeat_interleave(n,dim=0)
        y=y.repeat_interleave(n,dim=0)
        b=len(y)
        logw=torch.zeros(b,device=x.device,dtype=torch.float64)
        if self.mode=="d3pm":
            state=torch.randint(self.k,y.shape,device=x.device,generator=gen)
            clean=F.one_hot(y,self.k).float()
        else:
            activation=torch.randint(1,STEPS+1,y.shape,device=x.device,generator=gen)
        for step in range(STEPS,0,-1):
            t=torch.full((b,),step,device=x.device,dtype=torch.long)
            if self.mode=="mdlm":
                state=torch.where(activation>step,y,self.k)
            logp=self.net.forward_from_ctx(ctx,state,t.float()/STEPS).float().log_softmax(-1)
            if self.mode=="mdlm" or step==1:
                chosen=logp.gather(2,y[:,:,None])[:,:,0]
                if self.mode=="mdlm":
                    chosen=chosen*(activation==step)
                logw+=chosen.double().sum(1)
                continue
            proposal=self.posterior(state,clean,t)
            pred=self.posterior(state,logp.exp(),t)
            state=draw(proposal,gen)
            ix=state[:,:,None]
            logw+=(pred.gather(2,ix).clamp_min(1e-30).log()-proposal.gather(2,ix).clamp_min(1e-30).log()).double().sum((1,2))
        return torch.logsumexp(logw.reshape(len(x),n),dim=1)-math.log(n)

