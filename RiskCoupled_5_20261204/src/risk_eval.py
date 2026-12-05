"""Paired prefix intervention, exact tail-count scoring, and unconditional tapes."""
import argparse
import json
import time

import numpy as np
import torch

from rc3kernel import ROOT,SEEDS,rollout,terminal_cell,draw,log_joint
from experiment import model_for,ident_model,load_severity,exact_identity,draw_identity
from extreme import independent_law,extreme_counts,tilted_components,tilted_logprob,sample_tilted
from fit import load_extreme,selected
from severity import sample_severity,severity_logprob


COLUMNS=('joint_nll','identity_nll','severity_nll','count_rps','distress_brier','distress_pair_brier',
         'extreme_pair_brier','exact_extreme_pair_brier','mean_extreme_pair_probability','extreme_breadth_brier',
         'extreme_count_rps','extreme_breadth_probability','extreme_breadth_observed')


def pair_matrix(values,weights):
    return (values*weights[...,None]).transpose(1,2)@values


def pair_score(mat,truth):
    i,j=torch.triu_indices(mat.shape[-1],mat.shape[-1],1,device=mat.device)
    return (mat[:,i,j]-(truth[:,i]&truth[:,j]).double()).square().mean(-1)


def exact_pair_mats(q,logweight,weights,b,p,d):
    mode=q[...,0].exp().double()
    mixture=logweight.exp().double()
    common=pair_matrix(mode.reshape(b,-1,d),(weights[:,:,None]*mixture.reshape(b,p,-1)).flatten(-2))
    marginal=(mode*mixture[...,None]).sum(1).reshape(b,p,d)
    independent=pair_matrix(marginal,weights)
    i=torch.arange(d,device=q.device)
    diag=(marginal*weights[...,None]).sum(1)
    common[:,i,i]=diag
    independent[:,i,i]=diag
    return common,independent


def transforms(kind,model,h,ids,m,f,q,w):
    if kind=='shared':
        return q,w,None
    if kind=='independent':
        g,v=independent_law(q,w)
        return g,v,None
    return model(h,ids[:-1],m,f,q,w)


def risk_case(a,n):
    y=a['y']
    count=(y[:,:-1]<2).sum(-1)
    eligible=np.flatnonzero((a['split']==2)&(y[:,-1]==0)&(count>=n//4)&(count<=3*n//4))
    return int(eligible[np.argmin(a['raw'][eligible,-1])])


@torch.inference_mode()
def evaluate(n,seed,steps,paths,run_tapes,arms,best):
    dest=ROOT/'results'/f'joint_{n}_{seed}_{steps}_{paths}.npz'
    if dest.exists():
        return
    a,x,y,ids,base=model_for(n,seed,'rolling')
    anchor=ident_model(n,seed,'rolling',x.shape[-1])
    prior=load_severity(n,seed,'rolling',12,x.shape[-1],'modes')
    models={kind:load_extreme(n,seed,x.shape[-1],kind) for kind in arms if kind not in ('shared','independent')}
    gen=torch.Generator(device='cuda').manual_seed(657395+seed)
    cond_gen=torch.Generator(device='cuda').manual_seed(64719+seed)
    forecast_gen=torch.Generator(device='cuda').manual_seed(308691+seed)
    tape_arms=tuple(dict.fromkeys(('shared','independent',best))) if run_tapes else ()
    scores={k:[] for k in arms}
    tapes={k:[] for k in tape_arms}
    take=np.flatnonzero(a['split']>0) if run_tapes else np.flatnonzero(a['split']==2)
    test=np.flatnonzero(a['split']==2)
    size=max(1,min(8,2180//paths)//(2 if n>64 else 1))
    case=risk_case(a,n)
    tick=time.perf_counter()
    count_levels=torch.arange(n+1,device=y.device)
    case_data=None
    for at in range(0,len(take),size):
        idx=take[at:at+size]
        history,label=x[idx],y[idx]
        b=len(idx)
        target=label.repeat_interleave(paths,0)
        observed_m=target[:,-1]
        flags=target[:,:-1]<2
        c=flags.sum(-1)
        h=history[:,:-1].repeat_interleave(paths,0)
        out=rollout(base,history,ids,steps,paths,gen)
        raw,legacy,row,jcell,table=terminal_cell(base,out,observed_m,c)
        if run_tapes:
            cell=draw(table.flatten(-2),forecast_gen)
            market,quota=cell//(n+1),cell%(n+1)
            old=raw if out[2] is None else base.industry_law(out[0],out[2],market,None)
            od,g,w=anchor(raw,old,h,market,quota,ids)
            drawn=draw_identity(od,w,quota,forecast_gen)
            q,w=prior(h,ids[:-1],market,drawn,g[:,0])
            tape_state=forecast_gen.get_state()
            for kind in tape_arms:
                forecast_gen.set_state(tape_state)
                u,v,j=transforms(kind,models.get(kind),h,ids,market,drawn,q,w)
                sample=sample_severity(u,v,forecast_gen) if j is None else sample_tilted(u,v,j,forecast_gen)
                z=torch.cat((sample,market[:,None]),-1).reshape(b,paths,n+1)
                tapes[kind].append(z.to(torch.uint8).cpu().numpy())
        if not np.any(a['split'][idx]==2):
            continue
        odds,grades,weights=anchor(raw,legacy,h,observed_m,c,ids)
        ident=exact_identity(odds,weights,flags)
        mass_f=(jcell+ident).reshape(b,paths).logsumexp(-1)
        mass_cell=jcell.reshape(b,paths).logsumexp(-1)
        q_true,w_true=prior(h,ids[:-1],observed_m,flags,grades[:,0])
        qc=draw(row,cond_gen)
        od,grade,pi=anchor(raw,legacy,h,observed_m,qc,ids)
        identity=draw_identity(od,pi,qc,cond_gen)
        q,w=prior(h,ids[:-1],observed_m,identity,grade[:,0])
        original=cond_gen.get_state()
        prob_count=row.reshape(b,paths,-1).mean(1)
        prob_count=prob_count/prob_count.sum(-1,keepdim=True)
        actual_c=(label[:,:-1]<2).sum(-1)
        rps=(prob_count.cumsum(-1)[:,:-1]-(actual_c[:,None]<=count_levels[:-1]).double()).square().mean(-1)
        rweight=row.sum(-1).reshape(b,paths)
        rweight=rweight/rweight.sum(-1,keepdim=True)
        fi=identity.reshape(b,paths,n).double()
        yflag=label[:,:-1]<2
        yext=label[:,:-1]==0
        fpair=pair_score(pair_matrix(fi,rweight),yflag)
        fbrier=((fi*rweight[...,None]).sum(1)-yflag.double()).square().mean(-1)
        exact_a,exact_b=exact_pair_mats(q,w,rweight,b,paths,n)
        case_mats={}
        s=yext.sum(-1)
        truth_s=(s[:,None]<=count_levels[:-1]).double()
        cutoff=(n+7)//8
        for kind in arms:
            head=models.get(kind)
            u,v,j=transforms(kind,head,h,ids,observed_m,flags,q_true,w_true)
            lk=severity_logprob(u,v,target[:,:-1]) if j is None else tilted_logprob(u,v,j,target[:,:-1])
            log_y=(jcell+ident+lk).reshape(b,paths).logsumexp(-1)
            cond_gen.set_state(original)
            u,v,j=transforms(kind,head,h,ids,observed_m,identity,q,w)
            if j is None:
                dist=extreme_counts(u)[0]
                p=(dist*v.exp().double()[...,None]).sum(1)
                z=sample_severity(u,v,cond_gen)
            else:
                comp=tilted_components(u,v,j)
                p=comp[0].sum(1)*(-comp[1]).exp()[:,None]
                z=sample_tilted(u,v,j,cond_gen,comp)
            p=(p.reshape(b,paths,-1)*rweight[...,None]).sum(1)
            zm=(z.reshape(b,paths,n)==0).double()
            sampled_pairs=pair_matrix(zm,rweight)
            macro_pairs=exact_a if kind=='shared' else (exact_b if kind=='independent' else sampled_pairs)
            ar=torch.triu_indices(n,n,1,device=y.device)
            tail=p[:,cutoff:].sum(-1)
            goal=(s>=cutoff).double()
            array=torch.stack(((np.log(paths)-log_y)/n,(mass_cell-mass_f)/n,(mass_f-log_y)/n,rps,
                               fbrier,fpair,pair_score(sampled_pairs,yext),pair_score(macro_pairs,yext),
                               macro_pairs[:,ar[0],ar[1]].mean(1),(tail-goal).square(),
                               (p.cumsum(-1)[:,:-1]-truth_s).square().mean(-1),tail,goal),-1)
            scores[kind].append(array[a['split'][idx]==2].cpu().numpy())
            if case in idx:
                k=int(np.flatnonzero(idx==case)[0])
                case_mats[kind]=macro_pairs[k].cpu().numpy()
        if case_mats:
            case_data=dict(case=case,date=str(a['dates'][case]),slot=int(a['slot'][case]),actual_count=int((a['y'][case,:-1]<2).sum()),
                           market_return=float(a['raw'][case,-1]),**case_mats)
    outputs={k:np.concatenate(v) for k,v in scores.items()}
    if not all(np.isfinite(v).all() and len(v)==len(test) for v in outputs.values()):
        raise ValueError('Joint evaluator produced nonfinite scores or omitted dates.')
    np.savez_compressed(dest,dates=a['dates'][test],slot=a['slot'][test],metrics=COLUMNS,elapsed=time.perf_counter()-tick,**outputs)
    if case_data is not None:
        np.savez_compressed(ROOT/'results'/f'case_{n}_{seed}_{steps}_{paths}.npz',**case_data)
    for arm in tape_arms:
        method='v4' if arm=='shared' else ('independent' if arm=='independent' else 'v5')
        np.savez_compressed(ROOT/'results'/f'tape_{n}_{seed}_{method}_{paths}.npz',tokens=np.concatenate(tapes[arm]),
                            dates=a['dates'][take],slot=a['slot'][take],split=a['split'][take],labels=a['y'][take],raw=a['raw'][take])
    print('Scored',n,seed,steps,paths,arms,round(time.perf_counter()-tick,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--steps',type=int,nargs='+',default=[12])
    p.add_argument('--paths',type=int,default=384)
    p.add_argument('--tapes',action='store_true')
    p.add_argument('--all',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    best=selected(a.width)
    arms=tuple(dict.fromkeys(('shared','independent',*(['static','context','refit','joint_tail'] if a.all else [best]))))
    for steps in a.steps:
        for seed in a.seeds:
            evaluate(a.width,seed,steps,a.paths,a.tapes,arms,best)
