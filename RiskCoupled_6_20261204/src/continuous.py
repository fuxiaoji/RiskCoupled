"""Bin-constrained joint returns and reference diagnostics for portfolio tails."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri, stdtr

from summarize_rc import pair_test

ROOT=Path(__file__).resolve().parents[1]
V3=ROOT.parent/'RiskCoupled_3_20261204'
MODELS=('independent','shared','factor_t','shock')
LEVELS=np.array([.8,.85,.9,.925,.95,.975,.99])
Q=np.linspace(0,1,129)


def write(name, rows):
    with (ROOT/'results'/name).open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def training(width):
    with np.load(V3/'results'/f'panel{width}.npz') as f:
        tr=f['split']==0
        return f['y'][tr], f['raw'][tr], f['slot'][tr], f['edges']


def marginals(y,raw,slot):
    n=y.shape[1]-1
    table=np.empty((2,7,n,7,len(Q)))
    rank=np.empty((len(y),n))
    for s in range(2):
        for a in range(n):
            for g in range(7):
                group=(slot==s)&(y[:,a]==g)
                fallback=raw[group,a]
                if not len(fallback):
                    # A tied training cut can give a zero-width grade. Financial
                    # sampling filters unsupported scenarios before decoding.
                    table[s,:,a,g]=np.nan
                    continue
                for m in range(7):
                    idx=np.flatnonzero(group&(y[:,-1]==m))
                    observed=raw[idx,a]
                    ext=np.sort(observed if len(observed)>=32 else fallback)
                    table[s,m,a,g]=np.quantile(ext,Q)
                    left=np.searchsorted(ext,observed,side='left')
                    right=np.searchsorted(ext,observed,side='right')
                    rank[idx,a]=(left+right+.5)/(2*len(ext)+1)
    return table, rank


def fit_factor(ranks, y):
    scores=ndtri(ranks.clip(.002,.998))
    fits=[]
    for market in range(7):
        mat=np.corrcoef(scores[y[:,-1]==market],rowvar=False)
        eig,vec=np.linalg.eigh(mat)
        factor=vec[:,-4:]*np.sqrt(np.maximum(eig[-4:]-1,0))
        var=(factor**2).sum(-1)
        scale=np.minimum(1,np.sqrt(.85/np.maximum(var,1e-8)))
        factor=factor*scale[:,None]
        tail=np.sqrt(1-(factor**2).sum(-1))
        avg=np.corrcoef(scores[y[:,-1]==market],rowvar=False)
        shared=np.sqrt(np.clip(avg[np.triu_indices(len(tail),1)].mean(),.03,.65))
        fits.append((factor,tail,shared))
    return fits


def uniforms(kind,market,fit,rng,width):
    n=len(market)
    independent=rng.standard_normal((n,width))
    shared=rng.standard_normal((n,4))
    u=ndtr(independent)
    if kind=='independent':
        return u
    if kind=='shock':
        # One latent regime puts all returns into their lower ranks together.
        # Marginally the two disjoint rank intervals reconstruct Uniform(0,1).
        chance=np.where(market<2,.24,.14)[:,None]
        return np.where(ndtr(shared[:,:1])<chance,chance*u,chance+(1-chance)*u)
    result=np.empty_like(u)
    chi=rng.chisquare(5,len(market))
    for m in range(7):
        keep=market==m
        fac,resid,common=fit[m]
        if kind=='shared':
            z=independent[keep]*np.sqrt(1-common**2)+common*shared[keep,:1]
            result[keep]=ndtr(z)
        else:
            z=independent[keep]*resid+shared[keep]@fac.T
            result[keep]=stdtr(5,z*np.sqrt(5/chi[keep])[:,None])
    return result


def decode(table,edges,token,m,slot,u):
    names=np.arange(token.shape[1])[None]
    k=np.minimum((u*(len(Q)-1)).astype(np.int32),len(Q)-2)
    f=u*(len(Q)-1)-k
    lo=table[slot,m[:,None],names,token,k]
    hi=table[slot,m[:,None],names,token,k+1]
    ret=lo+f*(hi-lo)
    if not valid_bands(ret,edges,slot,token):
        raise ValueError('A decoded return left its generated bin.')
    return ret


def valid_bands(ret,edges,slot,token):
    e=edges[slot,:-1]
    lo=np.concatenate((np.full((len(e),1),-np.inf),e),axis=-1)
    hi=np.concatenate((e,np.full((len(e),1),np.inf)),axis=-1)
    i=np.arange(e.shape[0])[None]
    return np.all((ret>lo[i,token])&(ret<=hi[i,token]))


def score(loss,weights,actual):
    ordered=np.argsort(loss,axis=0)
    L=np.take_along_axis(loss,ordered,axis=0)
    w=weights[ordered]
    c=w.cumsum(0)
    crps=(w*np.abs(L-actual)).sum(0)-(w*L*(2*c-w-1)).sum(0)
    q=L[(c[:,:,None]>=LEVELS).argmax(0),np.arange(loss.shape[1])[:,None]]
    es=q+(weights[:,None,None]*np.maximum(loss[:,:,None]-q,0)).sum(0)/(1-LEVELS)
    error=actual[:,None]-q
    with np.errstate(invalid='ignore',divide='ignore'):
        fz=np.where(es>0,(np.maximum(error,0)/(1-LEVELS)+q)/es+np.log(es)-1,np.nan)
    return np.stack((q,es,(error>0).astype(float),fz,np.broadcast_to(crps[:,None],q.shape)),axis=-1)


def portfolio_weights(names):
    return np.stack([np.ones(len(names)),1+np.char.startswith(names,'sh'),1+np.char.startswith(names,'sz')]).astype(float)


def run(file,table,fit,y_train,raw_train,edges,policy):
    with np.load(file) as f:
        data=dict(f)
    _,width,seed,flavor,steps,paths,candidate=file.stem.split('_')
    names=np.load(ROOT.parent/'RiskCoupled_2_20261204'/'results'/f'stocks{min(64,int(width))}'/'panel.npz')['names'][:-1]
    if int(width)>64:
        meta=json.loads((V3/'results/cohorts.json').read_text())
        names=np.asarray(meta['selected'][:int(width)])
    portfolios=portfolio_weights(names)
    portfolios/=portfolios.sum(-1,keepdims=True)
    thresholds=np.quantile(-raw_train[:,:-1]@portfolios.T,.95,axis=0)
    visits=np.flatnonzero(data['split']>0)
    caches={}
    pairs_i,pairs_j=np.triu_indices(3,1)
    for scope in ('ex_ante','observed','oracle'):
        relevant=[('oracle',data['labels'][:,:-1])] if scope=='oracle' else [(k,data[f'{scope}_{k}']) for k in dict.fromkeys(('legacy',candidate))]
        sz=int(paths)
        for arm,tape in relevant:
            for method in MODELS:
                risk,joint=[],[]
                for i in visits:
                    if scope=='oracle':
                        token=np.broadcast_to(tape[i],(sz,len(names)))
                        m=np.full(sz,data['labels'][i,-1])
                        w=np.full(sz,1/sz)
                    else:
                        token=tape[i]
                        m=data[f'{scope}_market'][i]
                        w=data[f'{scope}_weight'][i].astype(float)
                        w=w/w.sum()
                    rng=np.random.default_rng(int(seed)+8353+103*i)
                    u=uniforms(method,m,fit,rng,len(names))
                    ret=decode(table,edges,token,m,data['slot'][i],u)
                    loss=-ret@portfolios.T
                    actual=-data['raw'][i,:-1]@portfolios.T
                    risk.append(score(loss,w,actual))
                    exceed=loss>thresholds[None]
                    pp=(exceed[:,pairs_i]&exceed[:,pairs_j]).T@w
                    truth=(actual[pairs_i]>thresholds[pairs_i])&(actual[pairs_j]>thresholds[pairs_j])
                    joint.append(np.stack((pp,truth,(pp-truth)**2),-1))
                caches[(scope,arm,method)]=(np.asarray(risk),np.asarray(joint))
    return data,caches


def summarize(files):
    width=int(files[0].stem.split('_')[1])
    y,raw,slot,edges=training(width)
    table,ranks=marginals(y,raw,slot)
    fit=fit_factor(ranks,y)
    all_seeds=[]
    for file in files:
        data,res=run(file,table,fit,y,raw,edges,None)
        all_seeds.append((file.stem.split('_')[2],data,res))
        print('Continuous',file.name,len(res),'combinations',flush=True)
    risk_rows=[]
    joint_rows=[]
    pairs=[]
    severity_pairs=[]
    scope_metrics=('VaR','ES','breach','FZ0','CRPS')
    for (scope,arm,method) in all_seeds[0][2]:
        for split in (1,2):
            for seed,data,res in all_seeds:
                mask=data['split']==split
                arr,joint=res[(scope,arm,method)]
                block=arr[mask]
                avg=np.nanmean(block,axis=0)
                for k in range(3):
                    for j,lvl in enumerate(LEVELS):
                        risk_rows.append(dict(scope=scope,severity=arm,decoder=method,split=split,seed=seed,
                                              portfolio=k,level=lvl,points=int(mask.sum()),FZ0_points=int(np.isfinite(block[:,k,j,3]).sum()),
                                              **dict(zip(scope_metrics,avg[k,j]))))
                for k,row in enumerate(joint[mask].mean(0)):
                    joint_rows.append(dict(scope=scope,severity=arm,decoder=method,split=split,seed=seed,pair=k,
                                           probability=row[0],frequency=row[1],Brier=row[2]))
        if method=='independent':
            continue
        dates=all_seeds[0][1]['dates'][all_seeds[0][1]['split']==2]
        for k in range(3):
            for metric in (2,3,4,6):
                deltas=[]
                for _,data,res in all_seeds:
                    mask=data['split']==2
                    a,b=res[(scope,arm,method)],res[(scope,arm,'independent')]
                    diff=a[0][:,k,4,metric]-b[0][:,k,4,metric] if metric<5 else a[1][:,k,2]-b[1][:,k,2]
                    deltas.append(diff[mask])
                d=np.mean(deltas,axis=0)
                if np.isfinite(d).all():
                    x,lo,hi,p,n_dates=pair_test(d,dates)
                    pairs.append(dict(scope=scope,severity=arm,decoder=method,portfolio_or_pair=k,
                                      metric=scope_metrics[metric] if metric<5 else 'joint_Brier',point=x,lower=lo,upper=hi,p=p,dates=n_dates))
    methods_by_key=set(all_seeds[0][2])
    for scope,arm,method in sorted(methods_by_key):
        if arm in ('oracle','legacy') or (scope,'legacy',method) not in methods_by_key:
            continue
        dates=all_seeds[0][1]['dates'][all_seeds[0][1]['split']==2]
        for k in range(3):
            for field in (*scope_metrics,'joint_probability','joint_Brier'):
                deltas=[]
                for _,data,res in all_seeds:
                    keep=data['split']==2
                    a,b=res[(scope,arm,method)],res[(scope,'legacy',method)]
                    if field in scope_metrics:
                        ix=scope_metrics.index(field)
                        value=a[0][:,k,4,ix]-b[0][:,k,4,ix]
                    else:
                        ix=0 if field=='joint_probability' else 2
                        value=a[1][:,k,ix]-b[1][:,k,ix]
                    deltas.append(value[keep])
                d=np.mean(deltas,axis=0)
                if np.isfinite(d).all():
                    x,lo,hi,p,ndate=pair_test(d,dates)
                    severity_pairs.append(dict(scope=scope,severity=arm,decoder=method,portfolio_or_pair=k,
                                               metric=field,point=x,lower=lo,upper=hi,p=p,dates=ndate))
    ranking={m:float(np.mean([r['CRPS'] for r in risk_rows if r['scope']=='ex_ante' and r['severity']=='legacy'
                             and r['split']==1 and r['decoder']==m and r['level']==.95])) for m in MODELS}
    out=ROOT/'results'
    (out/f'decoder_selection_{width}.json').write_text(json.dumps(dict(selected=min(ranking,key=ranking.get), validation_CRPS=ranking),indent=2))
    write(f'risk_{width}.csv',risk_rows)
    write(f'joint_{width}.csv',joint_rows)
    write(f'decoder_paired_{width}.csv',pairs)
    if severity_pairs:
        write(f'financial_severity_paired_{width}.csv',severity_pairs)


if __name__=='__main__':
    ag=argparse.ArgumentParser(description=__doc__)
    ag.add_argument('files',nargs='+',type=Path)
    summarize(ag.parse_args().files)
