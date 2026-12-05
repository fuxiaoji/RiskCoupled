"""Terminal identity/severity laws and path-integrated probability scoring."""
from pathlib import Path

import torch

from rc3kernel import ROOT,draw
from experiment import ident_model,load_severity,exact_identity,draw_identity
from extreme import ExtremeHead,sample_tilted,tilted_logprob
from support import restrict

V5=ROOT.parent/'RiskCoupled_5_20261204'


class FrozenTerminal:
    def __init__(self,n,seed,feats):
        self.anchor=ident_model(n,seed,'rolling',feats)
        self.grade=load_severity(n,seed,'rolling',12,feats,'modes')
        self.tail=ExtremeHead(feats,'joint_tail').cuda().eval()
        self.tail.load_state_dict(torch.load(V5/'results'/f'extreme_{n}_{seed}_joint_tail.pt',weights_only=True,map_location='cuda'))

    def read(self,chain,out,h,ids,m,c):
        logits,_,adapter,p,_,slot=out
        g=chain.laws(logits,adapter,m,slot)
        return self.anchor(p[:,:-1],g,h,m,c,ids)

    def grade_law(self,chain,out,h,ids,m,flags,ref):
        logits,mode=self.grade(h,ids[:-1],m,flags,ref)
        logits=(restrict(logits.exp(),chain.valid[out[-1],None,:-1]).clamp_min(1e-35)).log()
        p,q,phi=self.tail(h,ids[:-1],m,flags,logits,mode)
        p=p.masked_fill(~chain.valid[out[-1],None,:-1],-torch.inf).log_softmax(-1)
        return p,q,phi

    def logprob(self,chain,out,h,ids,y):
        m=y[:,-1]
        labels=y[:,:-1]
        f=labels<2
        c=f.sum(-1)
        odds,ref,pi=self.read(chain,out,h,ids,m,c)
        u=exact_identity(odds,pi,f)
        p,q,phi=self.grade_law(chain,out,h,ids,m,f,ref[:,0])
        return u,tilted_logprob(p,q,phi,labels)

    def sample(self,chain,out,h,ids,m,c,rng):
        odds,ref,pi=self.read(chain,out,h,ids,m,c)
        flags=draw_identity(odds,pi,c,rng)
        p,q,phi=self.grade_law(chain,out,h,ids,m,flags,ref[:,0])
        return flags,sample_tilted(p,q,phi,rng)
