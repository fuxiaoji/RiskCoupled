"""Diagnose how much terminal performance depends on the sampled reverse history."""
import argparse
import json
import time

import numpy as np
import torch

from rc3kernel import ROOT,SEEDS,load
from support import legal_panel
from student import ScaleHead
from evaluate import compare,identity_choice,stage_key
from scale_fit import path,fit
from native import Native,checkpoint

@torch.inference_mode()
def score(w,s,split):
    file=stage_key(w,s,split,0,12)
    if file.exists():
        return
    a,x,y,ids=load(w,True)
    v=legal_panel(a,x.device)
    h=ScaleHead(x.shape[-1],w).cuda().eval()
    h.load_state_dict(torch.load(path(w,s,"history_only",12),map_location="cuda",weights_only=True))
    n=Native(x.shape[-1]).cuda().eval()
    n.load_state_dict(torch.load(checkpoint(w,s,identity_choice(w)),map_location="cuda",weights_only=True))
    use=np.flatnonzero(a["split"]==split)
    out=[]
    for batch in np.array_split(use,int(np.ceil(len(use)/64))):
        lab=y[batch]
        i,g=n.log_parts(x[batch,:-1],ids[:-1],lab[:,-1],lab[:,:-1],v[batch,:-1])
        j=h(h.encode(x[batch]),x.new_zeros((len(batch),21)),None,history_only=True)
        out.append(compare(j,(i+g)[:,None],i[:,None],lab,1).cpu().numpy())
    from evaluate import PROB_KEYS
    np.savez_compressed(file,dates=a["dates"][use],slot=a["slot"][use],metrics=PROB_KEYS,history_only=np.concatenate(out))
    print("History only",w,s,split,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("width",type=int)
    args=p.parse_args()
    torch.set_num_threads(2)
    for seed in SEEDS:
        fit(args.width,seed,12,640,["history_only"])
        for split in (1,2):
            score(args.width,seed,split)
