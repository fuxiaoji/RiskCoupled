"""Expanding-date teachers. Each tape row is unseen by each of its teachers."""
import argparse
import json
import time

import numpy as np
import torch

from rc3kernel import ROOT,load,draw
from strong_ar import StrongAR
from sequential_identity import SequentialIdentity
from count_first import CountFirst
from scale import Scale,weigh
from support import legal_panel


def fold_train(n,fold,fit,emit,x,y,ids,valid,draws):
    root=ROOT/'results'
    destination=root/f'oof_{n}_{fold}.npz'
    if destination.exists():
        return
    torch.manual_seed(7309+fold+n)
    rng=torch.Generator(device=x.device).manual_seed(4301+fold+n)
    feat=x.shape[-1]
    ar=StrongAR(feat).cuda()
    scale=Scale(feat).cuda()
    identity=SequentialIdentity(feat).cuda()
    marks=CountFirst(feat,64).cuda()
    fit=torch.as_tensor(fit,device=x.device)
    setup=[('ar',ar,1000,.0014),('scale',scale,650,.0018),('identity',identity,700,.0015),('marks',marks,1000,.0015)]
    start=time.perf_counter()
    for key,model,steps,lr in setup:
        file=root/f'oof_teacher_{n}_{fold}_{key}.pt'
        if not file.exists():
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.033)
            model.train()
            for i in range(steps):
                ix=fit[torch.randint(len(fit),(40 if n==64 else 28,),generator=rng,device=x.device)]
                label=y[ix]
                h=x[ix]
                m=label[:,-1]
                if key=='ar':
                    loss=-model.logprob(h,ids,label,bool(i%2),valid[ix])[0].mean()/n
                elif key=='scale':
                    score,rs=weigh(model(h),label)
                    loss=(score+3*rs).mean()
                elif key=='identity':
                    loss=-model.logprob(h[:,:-1],ids[:-1],m,label[:,:-1]<2).mean()/n
                else:
                    loss=-model.logprob(h[:,:-1],ids[:-1],m,label[:,:-1],bool(i%2),valid[ix,:-1]).mean()/n
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
                opt.step()
            torch.save(model.state_dict(),file)
        else:
            model.load_state_dict(torch.load(file,map_location='cuda',weights_only=True))
        model.eval()
        print(n,fold,key,'teacher ready',round(time.perf_counter()-start,1),flush=True)
    all_ar=[]; all_struct=[]; all_macro=[]
    with torch.inference_mode():
        for chunk in np.array_split(emit,int(np.ceil(len(emit)/20))):
            h=x[chunk]
            okay=valid[chunk]
            a=ar.paths(h,ids,draws//2,rng,valid=okay)
            b=ar.paths(h,ids,draws-draws//2,rng,reverse=True,valid=okay)
            all_ar.append(torch.cat((a,b),1).to(torch.uint8).cpu().numpy())
            log_j=scale(h)
            cell=draw(log_j.exp().flatten(1).repeat_interleave(draws,0),rng)
            m,c=cell//(n+1),cell%(n+1)
            step=h[:,:-1].repeat_interleave(draws,0)
            support=okay[:,:-1].repeat_interleave(draws,0)
            flags=identity.sample(step,ids[:-1],m,c,rng)
            t=marks.sample(step,ids[:-1],m,flags,rng,valid=support)
            all_struct.append(torch.cat((t,m[:,None]),-1).reshape(len(chunk),draws,n+1).to(torch.uint8).cpu().numpy())
            all_macro.append(log_j.exp().half().cpu().numpy())
    np.savez_compressed(destination,indices=emit,ar=np.concatenate(all_ar),countfirst=np.concatenate(all_struct),
                        scale=np.concatenate(all_macro))


def main(n,draws):
    a,x,y,ids=load(n,True)
    valid=legal_panel(a,x.device)
    days=np.unique(a['dates'][a['split']==0])
    edges=[round(len(days)*f) for f in (.40,.60,.80,1.)]
    record=[]
    for fold,(k,l) in enumerate(zip(edges,edges[1:])):
        first,last=days[k],days[l-1]
        fit=np.flatnonzero((a['split']==0)&(a['dates']<first))
        emit=np.flatnonzero((a['split']==0)&(a['dates']>=first)&(a['dates']<=last))
        fold_train(n,fold,fit,emit,x,y,ids,valid,draws)
        record.append(dict(fold=fold,trained_through=max(a['dates'][fit].tolist()),forecast_from=str(first),forecast_through=str(last),
                           fit_origins=len(fit),out_of_fold_origins=len(emit),scenarios_per_teacher=draws))
    (ROOT/'results'/f'folds_{n}.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--draws',type=int,default=12)
    a=p.parse_args()
    torch.set_num_threads(3)
    main(a.width,a.draws)
