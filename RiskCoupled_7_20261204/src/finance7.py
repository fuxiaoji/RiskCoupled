"""Common within-bin decoder and portfolio scoring of saved scenario tokens."""
import argparse
import csv
import time

import numpy as np

from archive7 import RESULT,V6
from continuous import LEVELS,score
from eval7 import writing
from finance import decode_returns,prepare,PORT_METRICS
from rc3kernel import SEEDS


def path(n,s,k):
    return RESULT/f"finance_{n}_{s}_{k}.npz"


def measure(n,seed,arm,env):
    out=path(n,seed,arm)
    if out.exists():
        return
    tape=RESULT/f"tape_{n}_{seed}_{arm}.npz"
    panel,infit,fact,tail,table,edges,weights,thresholds,vol=env
    with np.load(tape) as data:
        tok=data["tokens"]; dates=data["dates"]; slot=data["slot"]; split=data["split"]
    on=np.flatnonzero(panel["split"]>0)
    if not (np.array_equal(dates,panel["dates"][on]) and np.array_equal(slot,panel["slot"][on])):
        raise ValueError("Scenario calendar mismatch")
    from archive7 import V3
    with np.load(V3/"results"/f"panel{n}.npz") as z:
        observed=-z["raw"][on,:-1]@weights.T
    p=tok.shape[1]; sample=np.full(p,1/p)
    i,j=np.triu_indices(3,1)
    values=[]; extremes=[]
    now=time.perf_counter()
    for k,s in enumerate(slot):
        rng=np.random.default_rng(seed+1939+831*k)
        ret=decode_returns("independent",table,edges,tok[k,:,:-1],tok[k,:,-1],int(s),int(vol[on[k]]),infit,fact,tail,rng)
        losses=-ret@weights.T
        test=observed[k]
        values.append(score(losses,sample,test))
        events=losses>thresholds[None]
        mass=(events[:,i]&events[:,j]).mean(0)
        hit=((test[i]>thresholds[i])&(test[j]>thresholds[j])).astype(float)
        extremes.append(np.stack((mass,hit,(mass-hit)**2),-1))
    writing(out,dates=dates,slot=slot,split=split,independent=np.asarray(values),independent_joint=np.asarray(extremes),paths=p)
    print("Portfolio",n,seed,arm,round(time.perf_counter()-now,1),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("width",type=int)
    a.add_argument("--only")
    q=a.parse_args()
    env=prepare(q.width)
    for p in sorted(RESULT.glob(f"tape_{q.width}_*.npz")):
        _,_,seed,arm=p.stem.split("_",3)
        if q.only is None or q.only==arm:
            measure(q.width,int(seed),arm,env)
