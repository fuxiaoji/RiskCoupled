"""Compare normalized scale laws and autonomous diffusion forecasts on held calendars."""
import argparse
import json
import time

import numpy as np
import torch

from rc3kernel import ROOT,SEEDS,draw
from student import read,ScaleHead,scale_reference,summarize_prefix
from terminal import FrozenTerminal
from native import Native,checkpoint
from scale_fit import path as scale_file
from distill import chain_file
from experiment import brier_events


PROB_KEYS=('joint_nll','macro_nll','conditional_count_rps','identity_nll','severity_nll')
RISK_KEYS=('asset_brier','distress_pair_brier','extreme_pair_brier','extreme_breadth_brier','extreme_breadth_probability','extreme_breadth_observed')


def identity_choice(w):
    return min(('real','distilled'),key=lambda x:np.mean([json.loads(checkpoint(w,s,x).with_suffix('.json').read_text())['best'] for s in SEEDS]))


def macro_head(n,seed,features,kind,steps=12):
    if kind=='original':
        return None
    p=scale_file(n,seed,kind,steps)
    if not p.exists():
        p=scale_file(n,seed,kind,12)
    b=ScaleHead(features,n).cuda().eval()
    b.load_state_dict(torch.load(p,map_location='cuda',weights_only=True))
    return b


def table_with(head,h,prefix,ref,paths):
    if head is None:
        return ref
    return head(head.encode(h).repeat_interleave(paths,0),prefix,ref)


def setups(n,steps=12,short=False):
    if short:
        return [('structured','live','native','independent'),('structured','joint','native','transfer')]
    return [('original','original','frozen','original'),('original','prefix','frozen','prefix'),
            ('original','supervised','frozen','supervised'),('original','joint','frozen','joint'),
            ('original','joint','native','local_native'),('real','joint','native','real'),
            ('augmented','joint','native','augmented'),('structured','joint','native','structured'),
            ('structured','live','native','live_joint')]


def stage_key(n,seed,split,paths,step,selected=False,distilled=False,compute=False):
    prefix='compute' if compute else 'distilled' if distilled else 'winner' if selected else 'abl'
    return ROOT/'results'/f'{prefix}_{n}_{seed}_{split}_{paths}_{step}.npz'


def save_npz(destination,**data):
    temporary=destination.with_suffix('.part')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle,**data)
    temporary.replace(destination)


def compare(table,offset,ident,label,paths):
    b=len(label)
    n=label.shape[1]-1
    idx=torch.arange(b,device=label.device)
    m=label[:,-1]
    c=(label[:,:-1]<2).sum(-1)
    l=table.reshape(b,paths,7,n+1)
    row=l[idx,:,m]
    cell=row[idx,:,c]
    log_macro=cell.logsumexp(-1)-np.log(paths)
    log_identity=(cell+ident).logsumexp(-1)-np.log(paths)
    logjoint=(cell+offset).logsumexp(-1)-np.log(paths)
    p_count=row.logsumexp(1).softmax(-1)
    rps=(p_count.cumsum(-1)[:,:-1]-(c[:,None]<=torch.arange(n,device=label.device)).float()).square().mean(-1)
    return torch.stack((-logjoint/n,-log_macro,rps,(log_macro-log_identity)/n,(log_identity-logjoint)/n),-1)


def native_rollouts(native,h,ids,labels,slot,supports,cond_cells,full_cells,p,rng):
    """Batch categorical sampling across origins after the prefix phase."""
    k=len(ids)+1
    score=[]
    paths=[]
    combined=cond_cells is not None and full_cells is not None
    amount=p*(2 if combined else 1)
    chunk=max(2,4800//amount)
    for start in range(0,len(h),chunk):
        stop=start+chunk
        sl=slice(start,stop)
        b=len(h[sl])
        if combined:
            cell=torch.cat((cond_cells[sl],full_cells[sl]),-1)
        else:
            cell=(cond_cells if cond_cells is not None else full_cells)[sl]
        m,c=(cell//k).flatten(),(cell%k).flatten()
        hist=h[sl].repeat_interleave(amount,0)
        valid=supports[slot[sl],:-1].repeat_interleave(amount,0)
        f,z=native.sample(hist,ids,m,c,valid,rng)
        f,z=f.reshape(b,amount,k-1),z.reshape(b,amount,k-1)
        if cond_cells is not None:
            weights=torch.ones((b,p),device=z.device)
            score.append(torch.stack(brier_events(f[:,:p],z[:,:p],labels[sl],weights),-1).cpu().numpy())
        if full_cells is not None:
            market=m.reshape(b,amount)[:,-p:]
            tokens=torch.cat((z[:,-p:],market[...,None]),-1).to(torch.uint8)
            paths.append(tokens.cpu().numpy())
    return score,paths


@torch.inference_mode()
def evaluate(n,seed,split,paths,steps,selected=None,tape=False,short=False,distilled=False,compute=False):
    target=stage_key(n,seed,split,paths,steps,selected is not None,distilled,compute)
    tape_path=ROOT/'results'/f'{"valtape" if split==1 else "tape"}_{n}_{seed}_student_{paths}_{steps}.npz'
    if target.exists() and (not tape or tape_path.exists()):
        return
    a,x,y,ids,slot,ch=read(n,seed)
    init={k:v.detach().cpu() for k,v in ch.base.state_dict().items()}
    norm=FrozenTerminal(n,seed,x.shape[-1])
    native=Native(x.shape[-1]).cuda().eval()
    nk=identity_choice(n)
    native.load_state_dict(torch.load(checkpoint(n,seed,nk),map_location='cuda',weights_only=True))
    scenarios=[]
    conditional_cells=[]
    unconditional_cells=[]
    use=np.flatnonzero(a['split']==split)
    pick=[('real_compute','joint','native','real_compute')] if compute else setups(n,steps,short)
    if selected:
        pick=[v for v in pick if v[-1]==selected]
        if not pick:
            raise ValueError(f'No configuration {selected}')
    t0=time.perf_counter()
    scores={t[-1]:[] for t in pick}
    supports=ch.valid
    measure_risk=bool(selected and not distilled and split==2)
    for core in dict.fromkeys(c[0] for c in pick):
        if core=='original':
            ch.base.load_state_dict(init)
        else:
            ch.base.load_state_dict(torch.load(chain_file(n,seed,core,steps),map_location='cuda',weights_only=True))
        group=[t for t in pick if t[0]==core]
        heads={name:macro_head(n,seed,x.shape[-1],name,steps) for name in dict.fromkeys(t[1] for t in group)}
        g=torch.Generator(device=x.device).manual_seed(429518+seed+split+steps)
        cond_rng=torch.Generator(device=x.device).manual_seed(81401+seed+split)
        full=torch.Generator(device=x.device).manual_seed(71807+seed+split)
        size=max(2,min(24,1800//paths//(1 if n==64 else 2)))
        for batch in np.array_split(use,int(np.ceil(len(use)/size))):
            h=x[batch]
            labels=y[batch]
            p=paths
            b=len(batch)
            out=ch.generate_prefix(h,ids,slot[batch],steps,p,g)
            ref=scale_reference(out[3],out[1])[0]
            prefix=summarize_prefix(out)
            if any(c[2]=='frozen' for c in group):
                lab=labels.repeat_interleave(paths,0)
                i,q=norm.logprob(ch,out,h[:,:-1].repeat_interleave(paths,0),ids,lab)
                fo=(i+q).reshape(b,p); fi=i.reshape(b,p)
            if any(c[2]=='native' for c in group):
                valid=supports[slot[batch],:-1]
                ni,ng=native.log_parts(h[:,:-1],ids[:-1],labels[:,-1],labels[:,:-1],valid)
                ni=ni[:,None]; no=ni+ng[:,None]
            for _,scale,last,arm in group:
                j=table_with(heads[scale],h,prefix,ref,p)
                stats=compare(j,fo if last=='frozen' else no,fi if last=='frozen' else ni,labels,p)
                if measure_risk:
                    # Conditional-on-market scenarios, sampled at their correct prefix probabilities.
                    J=j.exp().reshape(b,p,7,n+1).mean(1) if last=='native' else j.exp().reshape(b,p,7,n+1)
                    m=labels[:,-1]
                    rows=torch.arange(b,device=x.device)
                    rep=h[:,:-1].repeat_interleave(p,0)
                    mrep=m.repeat_interleave(p)
                    if last=='native':
                        c=draw(J[rows,m].repeat_interleave(p,0),cond_rng)
                        conditional_cells.append((mrep*(n+1)+c).reshape(b,p))
                    else:
                        q=J[rows,:,m,:].reshape(-1,n+1)
                        c=draw(q,cond_rng)
                        f,z=norm.sample(ch,out,rep,ids,mrep,c,cond_rng)
                        weights=q.sum(-1).reshape(b,p).float()
                        measured=brier_events(f.reshape(b,p,n),z.reshape(b,p,n),labels,weights)
                        stats=torch.cat((stats,torch.stack(measured,-1)),1)
                if tape:
                    cell=draw(j.exp().flatten(-2),full)
                    if last=='native':
                        unconditional_cells.append(cell.reshape(b,p))
                    else:
                        m,c=cell//(n+1),cell%(n+1)
                        rep=h[:,:-1].repeat_interleave(p,0)
                        _,z=norm.sample(ch,out,rep,ids,m,c,full)
                        scenarios.append(torch.cat((z,m[:,None]),-1).reshape(b,p,n+1).to(torch.uint8).cpu().numpy())
                scores[arm].append(stats.cpu().numpy())
    if conditional_cells or unconditional_cells:
        print('Prefix tables complete',n,seed,split,steps,paths,len(use),flush=True)
        cr=torch.cat(conditional_cells) if conditional_cells else None
        ur=torch.cat(unconditional_cells) if unconditional_cells else None
        rn=torch.Generator(device=x.device).manual_seed(559643+seed+split+steps)
        q,scenarios=native_rollouts(native,x[use,:-1],ids[:-1],y[use],slot[use],supports,cr,ur,paths,rn)
        if q:
            scores[selected]=[np.concatenate((np.concatenate(scores[selected]),np.concatenate(q)),axis=1)]
    save_npz(target,dates=a['dates'][use],slot=a['slot'][use],metrics=PROB_KEYS+(RISK_KEYS if measure_risk else ()),
                        elapsed=time.perf_counter()-t0,**{k:np.concatenate(v) for k,v in scores.items()})
    if tape:
        save_npz(tape_path,tokens=np.concatenate(scenarios),dates=a['dates'][use],slot=a['slot'][use],split=a['split'][use],
                            labels=a['y'][use],raw=a['raw'][use])
    print('Evaluate',n,seed,split,steps,paths,selected,round(time.perf_counter()-t0,1),flush=True)


def choose(n,step,prefixes,short=False):
    vals={}
    for s in SEEDS:
        with np.load(stage_key(n,s,1,prefixes,step)) as v:
            for name in {k[-1] for k in setups(n,step,short)}:
                v0=v[name]
                vals.setdefault(name,[]).append(float(v0[:,0].mean()+.08*v0[:,2].mean()))
    ranking={k:float(np.mean(z)) for k,z in vals.items()}
    selected=min(ranking,key=ranking.get)
    (ROOT/'results'/f'selected_{n}_{step}.json').write_text(json.dumps(dict(winner=selected,ranking=ranking,native=identity_choice(n)),indent=2))
    return selected


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--paths',type=int,default=384)
    p.add_argument('--selection-paths',type=int,default=64)
    p.add_argument('--tapes',action='store_true')
    p.add_argument('--short',action='store_true')
    p.add_argument('--ablation-only',action='store_true')
    p.add_argument('--distilled-only',action='store_true')
    p.add_argument('--compute-only',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    if a.compute_only:
        for s in SEEDS:
            for split in (1,2):
                evaluate(a.width,s,split,a.selection_paths,a.steps,compute=True)
        raise SystemExit
    if a.distilled_only:
        selected=json.loads((ROOT/'results'/f'selected_{a.width}_{a.steps}.json').read_text())
        candidates=['independent','transfer'] if a.short else ['structured','live_joint']
        arm=min(candidates,key=selected['ranking'].get)
        target=ROOT/'results'/f'selected_distilled_{a.width}_{a.steps}.json'
        target.write_text(json.dumps(dict(winner=arm,ranking={k:selected['ranking'][k] for k in candidates},
                                         native=selected['native']),indent=2))
        for s in SEEDS:
            if arm!=selected['winner']:
                evaluate(a.width,s,2,a.paths,a.steps,arm,False,a.short,True)
        raise SystemExit
    for s in SEEDS:
        evaluate(a.width,s,1,a.selection_paths,a.steps,short=a.short)
    arm=choose(a.width,a.steps,a.selection_paths,a.short)
    if not a.ablation_only:
        for s in SEEDS:
            evaluate(a.width,s,2,a.paths,a.steps,arm,a.tapes,a.short)
            if a.tapes:
                evaluate(a.width,s,1,a.paths,a.steps,arm,True,a.short)
    for s in SEEDS:
        evaluate(a.width,s,2,a.selection_paths,a.steps,short=a.short)
