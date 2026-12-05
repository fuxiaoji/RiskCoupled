"""Unconditional financial scenarios from frozen rolling strong controls."""
import argparse
import time

import numpy as np
from scipy.special import stdtr
import torch

from rc3kernel import ROOT,V4,SEEDS,load
from baselines import AR,Structured,Marginals,copula_fit
from benchmark import draw_control


def copula_scenarios(probs,regimes,matrices,rng,paths):
    result=[]
    for p,regime in zip(probs,regimes):
        beta,chol=matrices[int(regime)]
        market=rng.normal(size=(paths,1))
        latent=rng.normal(size=(paths,len(beta)))@chol.T + market*beta
        scale=np.sqrt(6/rng.chisquare(6,size=(paths,1)))
        u=stdtr(6,np.concatenate((latent,market),axis=1)*scale)
        result.append((u[...,None]>p.cumsum(-1)[None]).sum(-1).clip(0,6))
    return np.stack(result)


@torch.inference_mode()
def run(width,seed,paths,arm):
    file=ROOT/'results'/f'tape_{width}_{seed}_{arm}_{paths}.npz'
    if file.exists():
        return
    device='cpu' if arm=='copula' else 'cuda'
    a,x,y,ids=load(width,True,device=device)
    model={'ar':AR,'structured':Structured,'copula':Marginals}[arm](x.shape[-1]).to(device).eval()
    model.load_state_dict(torch.load(V4/'results'/f'baseline_{arm}_{width}_{seed}.pt',map_location=device,weights_only=True))
    used=np.flatnonzero(a['split']>0)
    torch_rng=torch.Generator(device=device).manual_seed(seed+11704)
    cpu_rng=np.random.default_rng(seed+11704)
    if arm=='copula':
        regime,matrices=copula_fit(model,x,y,ids,np.flatnonzero(a['split']==0))
    output=[]
    start=time.perf_counter()
    for at in range(0,len(used),8):
        ix=used[at:at+8]
        if arm=='copula':
            z=copula_scenarios(model(x[ix],ids).softmax(-1).numpy(),regime[ix],matrices,cpu_rng,paths)
        else:
            z=draw_control(arm,model,x[ix],ids,paths,torch_rng).reshape(len(ix),paths,width+1).cpu().numpy()
            if arm=='ar':
                z=np.roll(z,-1,axis=-1)
        output.append(z.astype(np.uint8))
    np.savez_compressed(file,tokens=np.concatenate(output),dates=a['dates'][used],slot=a['slot'][used],
                        split=a['split'][used],labels=a['y'][used],raw=a['raw'][used],elapsed=time.perf_counter()-start)
    print(file.name,len(used),round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',nargs='+',choices=('ar','structured','copula'))
    p.add_argument('--widths',type=int,nargs='+',default=[64,128])
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--paths',type=int,default=384)
    a=p.parse_args()
    torch.set_num_threads(3)
    for width in a.widths:
        for arm in a.arms:
            for seed in a.seeds:
                run(width,seed,a.paths,arm)
