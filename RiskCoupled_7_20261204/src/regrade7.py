"""Realize the predeclared fixed-6.0-severity likelihood sensitivity as a generator."""
import argparse

import numpy as np
import torch

from archive7 import RESULT
from rc3kernel import SEEDS
from frozen7 import bundle
from train7 import data
from deploy import Deployed
from eval7 import writing
from summarize7 import winner


class NativeMarks:
    def __init__(self,decoder):
        self.decomposer=decoder

    def sample(self,h,ids,m,flags,legal,rng):
        head=self.decomposer
        h=h+.25*head.grade_context(h).tanh()
        order=torch.rand(len(m),device=h.device,generator=rng)<.5
        out=m.new_empty(flags.shape)
        for reverse in (False,True):
            a=order==reverse
            if a.any():
                out[a]=head.mark.sample(h[a],ids,m[a],flags[a],rng,reverse,legal[a])
        return out


@torch.inference_mode()
def generate(n,s,source):
    target=RESULT/f"tape_{n}_{s}_quota_native6.npz"
    if target.exists():
        return
    with np.load(RESULT/f"tape_{n}_{s}_{source}.npz") as z:
        tokens=z["tokens"]; dates=z["dates"]; slot=z["slot"]; split=z["split"]
    panel,x,y,ids,_,_,legal=data(n)
    native=NativeMarks(Deployed(bundle(n,s)).decoder)
    test=np.flatnonzero(panel["split"]>0)
    assert np.array_equal(dates,panel["dates"][test]) and np.array_equal(slot,panel["slot"][test])
    rng=torch.Generator(device=x.device).manual_seed(13352+s)
    out=[]
    for b in np.array_split(np.arange(len(test)),int(np.ceil(len(test)/12))):
        row=test[b]
        p=tokens.shape[1]
        h=x[row,:-1]
        v=legal[row,:-1]
        model=torch.as_tensor(tokens[b],device=x.device).long()
        block=[]
        for jj in range(0,p,128):
            t=model[:,jj:jj+128]
            k=t.shape[1]
            m=t[:,:,-1].reshape(-1)
            f=(t[:,:,:-1]<2).flatten(0,1)
            sup=v.repeat_interleave(k,0)
            sy=native.sample(h.repeat_interleave(k,0),ids[:-1],m,f,sup,rng)
            assert ((sy<2)==f).all() and sup.gather(-1,sy[...,None]).all()
            block.append(torch.cat((sy,m[:,None]),-1).reshape(len(b),k,n+1))
        out.append(torch.cat(block,1).byte().cpu().numpy())
    writing(target,tokens=np.concatenate(out),dates=dates,slot=slot,split=split)
    print("Fixed 6.0 marks scenarios",n,s,source,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("width",type=int)
    a=p.parse_args()
    choice=winner(a.width)
    if not choice:
        raise FileNotFoundError("Validation selection required.")
    torch.set_num_threads(3)
    for s in SEEDS:
        generate(a.width,s,choice)
