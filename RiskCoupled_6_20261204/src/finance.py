"""Paired portfolio comparison with bin-preserving conditional tail decoders."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr,ndtri,stdtr

from continuous import training,marginals,fit_factor,uniforms,decode,valid_bands,score,portfolio_weights,LEVELS
from summarize_rc import pair_test


ROOT=Path(__file__).resolve().parents[1]
V3=ROOT.parent/'RiskCoupled_3_20261204'
RESULT=ROOT/'results'
COUPLINGS=('independent','shared','dynamic_t','extreme_shock','conditional_tail')
PORT_METRICS=('VaR','ES','breach','FZ0','CRPS')


def write(name,rows):
    with (RESULT/name).open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def historical_vol(panel):
    # These features are observable at the forecast start and use the frozen standardization.
    x=panel['x']
    v=(x[:,-1,:7].astype(float)**2).mean(-1)**.5
    return (v>np.median(v[panel['split']==0])).astype(np.int32)


def mixed_factor(rank,lab,vol):
    z=ndtri(rank.clip(.002,.998))
    out=[]
    for v in (0,1):
        regimes=[]
        for m in range(7):
            in_market=lab[:,-1]==m
            pooled=np.corrcoef(z[in_market],rowvar=False)
            subset=z[in_market&(vol==v)]
            blend=len(subset)/(len(subset)+200.)
            a=blend*np.corrcoef(subset,rowvar=False)+(1-blend)*pooled if len(subset)>8 else pooled
            eig,vec=np.linalg.eigh(a)
            fac=vec[:,-4:]*np.sqrt(np.maximum(eig[-4:]-1,0))
            vfac=np.sum(fac**2,axis=1)
            fac=fac*np.minimum(1.,np.sqrt(.87/np.maximum(vfac,1e-8)))[:,None]
            resid=np.sqrt(1-(fac**2).sum(-1))
            regimes.append((fac,resid))
        out.append(regimes)
    return out


def fit_tail(raw,labels,vol):
    d=labels.shape[1]-1
    # Fit only the lower tail of the open-ended bottom grade, with pooled GPD shape.
    fit=np.zeros((2,2,d,3))
    for state in (0,1):
        for stress in (0,1):
            scaled=[]
            for k in range(d):
                active=(labels[:,k]==0)
                select=active&(vol==state)&((labels[:,-1]<2)==stress)
                group=raw[select,k] if select.sum()>=45 else raw[active,k]
                threshold=np.quantile(group,.20)
                excess=threshold-group[group<threshold]
                mean=max(excess.mean(),1e-7) if len(excess) else 1e-7
                fit[state,stress,k]=threshold,mean,0
                scaled.extend((excess/mean).tolist())
            ratio=np.var(scaled)
            xi=np.clip((1-1/max(ratio,1e-6))/2,-.12,.26)
            fit[state,stress,:,1]*=1-xi
            fit[state,stress,:,2]=xi
    return fit


def ranks(method,market,token,vol,index_fit,factor_fit,rng):
    d=token.shape[-1]
    if method in ('shared','independent'):
        return uniforms(method,market,index_fit,rng,d)
    n=len(token)
    local=rng.standard_normal((n,d))
    global_factor=rng.standard_normal((n,4))
    if method=='extreme_shock':
        r=ndtr(local)
        alpha=np.where(market<2,.28,.15)[:,None]*(1.+.12*vol)
        shared=ndtr(global_factor[:,:1])<alpha
        extreme_ranks=np.where(shared,alpha*r,alpha+(1-alpha)*r)
        return np.where(token==0,extreme_ranks,r)
    z=np.empty_like(local)
    dgf=5 if vol else 8
    chi=rng.chisquare(dgf,len(market))
    for m in np.unique(market):
        take=market==m
        loading,residual=factor_fit[vol][m]
        x=local[take]*residual+global_factor[take]@loading.T
        z[take]=stdtr(dgf,x*np.sqrt(dgf/chi[take])[:,None])
    return z


def decode_returns(method,table,edges,token,market,slot,vol,index_fit,factor_fit,tail_fit,rng):
    u=ranks(method,market,token,vol,index_fit,factor_fit,rng)
    q=decode(table,edges,token,market,slot,u)
    if method!='conditional_tail':
        return q
    fit=tail_fit[vol,(market<2).astype(np.int32)]
    threshold,beta,xi=np.moveaxis(fit,-1,0)
    v=np.clip(u/.20,1e-7,1.)
    xi_safe=np.where(np.abs(xi)<1e-5,1.,xi)
    growth=np.where(np.abs(xi)<1e-5,-np.log(v),np.expm1(-xi*np.log(v))/xi_safe)
    tail=np.minimum(np.maximum(-.99,threshold-beta*growth),edges[slot,:-1,0][None])
    # Blend around the threshold to avoid a discontinuity between the pooled tail and local body.
    blend=np.clip((.2-u)/.04,0,1)
    result=np.where((token==0)&(u<.2),blend*tail+(1-blend)*q,q)
    if not valid_bands(result,edges,slot,token):
        raise ValueError('Conditional tail decoder crossed a band edge.')
    return result


def wealth_file(width,seed,arm,p):
    return RESULT/f'wealth_{width}_{seed}_{arm}_{p}.npz'


def feasible_tokens(tape,slot,edges,seed):
    lo=np.concatenate((np.full((*edges.shape[:2],1),-np.inf),edges),axis=-1)
    hi=np.concatenate((edges,np.full((*edges.shape[:2],1),np.inf)),axis=-1)
    feasible=hi>lo
    paths=tape.shape[1]
    indices=np.arange(tape.shape[-1])[None]
    result=tape.copy()
    proportions=np.ones(len(tape))
    for i,t in enumerate(tape):
        support=feasible[slot[i],indices,t].all(-1)
        proportions[i]=support.mean()
        if not support.any():
            raise ValueError(f'No feasible scenario at origin {i}.')
        if not support.all():
            rng=np.random.default_rng(seed+93421+551*i)
            # Keep the original feasible paths. Replace only rejected paths with
            # uniform draws from the conditional empirical distribution.
            result[i,~support]=t[rng.choice(np.flatnonzero(support),size=(~support).sum(),replace=True)]
    return result,proportions


def run(width,seed,paths,arm,methods,env,tape_files=None):
    dest=wealth_file(width,seed,arm,paths)
    if dest.exists():
        return
    input_arm='v4' if arm=='oracle' else arm
    file=RESULT/f'tape_{width}_{seed}_{input_arm}_{paths}.npz'
    if tape_files:
        pieces=[]
        for p in tape_files:
            with np.load(p) as src:
                pieces.append({k:src[k] for k in ('tokens','dates','slot','split','labels','raw')})
        data={k:np.concatenate([p[k] for p in pieces],axis=0) for k in pieces[0]}
    else:
        if not file.exists():
            raise FileNotFoundError(file)
        with np.load(file) as src:
            data=dict(src)
    panel,index_fit,factor_fit,tail_fit,table,edges,port,thresholds,volatility=env
    ix=np.flatnonzero(panel['split']>0)
    assert np.array_equal(panel['dates'][ix],data['dates']) and np.array_equal(panel['slot'][ix],data['slot'])
    if arm=='oracle':
        proportions=np.ones(len(ix))
    elif arm not in ('student','arlegal','teacher') and np.any(np.diff(edges,axis=-1)==0):
        data['tokens'],proportions=feasible_tokens(data['tokens'],data['slot'],edges,seed)
    else:
        proportions=np.ones(len(ix))
    risk={}
    t0=time.perf_counter()
    pairs_i,pairs_j=np.triu_indices(3,1)
    weights=np.full(paths,1/paths)
    for method in methods:
        values=[]
        pair=[]
        timing=[]
        for i,r in enumerate(ix):
            if arm=='oracle':
                token=np.broadcast_to(data['labels'][i,:-1],(paths,width))
                market=np.full(paths,data['labels'][i,-1])
            else:
                token=data['tokens'][i,:,:-1]
                market=data['tokens'][i,:,-1]
            rng=np.random.default_rng(seed+12447+307*i)
            begin=time.perf_counter()
            ret=decode_returns(method,table,edges,token,market,data['slot'][i],int(volatility[r]),index_fit,factor_fit,tail_fit,rng)
            timing.append((time.perf_counter()-begin)*1000)
            losses=-ret@port.T
            actual=-data['raw'][i,:-1]@port.T
            values.append(score(losses,weights,actual))
            exceed=losses>thresholds[None]
            hit=(actual[pairs_i]>thresholds[pairs_i])&(actual[pairs_j]>thresholds[pairs_j])
            prob=(exceed[:,pairs_i]&exceed[:,pairs_j]).mean(axis=0)
            pair.append(np.stack((prob,hit,(prob-hit)**2),axis=-1))
        risk[method]=np.asarray(values)
        risk[method+'_joint']=np.asarray(pair)
        risk[method+'_time']=np.asarray(timing)
    local=dest.with_suffix('.part')
    with local.open('wb') as handle:
        np.savez_compressed(handle,dates=data['dates'],slot=data['slot'],split=data['split'],feasible_share=proportions,**risk)
    local.replace(dest)
    print(dest.name,round(time.perf_counter()-t0,2),'s',flush=True)


def prepare(width):
    with np.load(V3/'results'/f'panel{width}.npz') as f:
        panel={k:f[k] for k in ('x','split','dates','slot')}
    y,raw,slot,edges=training(width)
    vol=historical_vol(panel)
    train=panel['split']==0
    table,rank=marginals(y,raw,slot)
    names=np.asarray(json.loads((V3/'results/cohorts.json').read_text())['selected'][:width])
    port=portfolio_weights(names)
    port/=port.sum(-1,keepdims=True)
    thresholds=np.quantile(-raw[:,:-1]@port.T,.95,axis=0)
    return panel,fit_factor(rank,y),mixed_factor(rank,y,vol[train]),fit_tail(raw,y,vol[train]),table,edges,port,thresholds,vol


def aggregate(width,paths,arms,seeds):
    data={}
    for arm in arms:
        for seed in seeds:
            with np.load(wealth_file(width,seed,arm,paths)) as f:
                data[(arm,seed)]=dict(f)
    model_rows=[]
    joint_rows=[]
    selections={}
    timing=[]
    feasibility=[]
    for arm in arms:
        for seed in seeds:
            x=data[arm,seed]
            subset=x['split']==2
            f=x.get('feasible_share',np.ones(len(subset)))[subset]
            feasibility.append(dict(width=width,arm=arm,seed=seed,feasible_share=f.mean(),affected_origins=int((f<1).sum()),origins=len(f)))
        available=[m for m in COUPLINGS if m in data[arm,seeds[0]]]
        val={}
        for method in available:
            val[method]=float(np.mean([data[arm,s][method][data[arm,s]['split']==1,:,:,4].mean() for s in seeds]))
            for seed in seeds:
                x=data[arm,seed]
                timing.append(dict(width=width,arm=arm,decoder=method,seed=seed,median_ms=np.median(x[method+'_time'])))
                for split in (1,2):
                    keep=x['split']==split
                    q=x[method][keep]
                    qj=x[method+'_joint'][keep]
                    m=np.nanmean(q,axis=0)
                    for k in range(3):
                        for i,l in enumerate(LEVELS):
                            model_rows.append(dict(width=width,arm=arm,decoder=method,seed=seed,split=split,portfolio=k,level=l,
                                                   **dict(zip(PORT_METRICS,m[k,i])),fz0_valid=int(np.isfinite(q[:,k,i,3]).sum()),origins=len(q)))
                    for ii,vec in enumerate(qj.mean(0)):
                        joint_rows.append(dict(width=width,arm=arm,decoder=method,seed=seed,split=split,pair=ii,
                                               forecast=vec[0],actual=vec[1],brier=vec[2]))
        selections[arm]=dict(selected=min(val,key=val.get),validation_crps=val)
    ref=data['v4',seeds[0]]
    dates=ref['dates'][ref['split']==2]
    comparisons=[('v5','v4','independent','independent'),('v4','independent','independent','independent')]
    for arm in ('v5','v4','ar','arplus','hybrid','stack','copula','structured'):
        if arm in arms:
            native=selections[arm]['selected']
            if arm!='v5':
                comparisons.append(('v5',arm,'independent','independent'))
                comparisons.append(('v5',arm,selections['v5']['selected'],native))
            if native!='independent':
                comparisons.append((arm,arm,native,'independent'))
    if 'hybrid' in arms and 'arplus' in arms:
        comparisons.extend([('hybrid','arplus','independent','independent'),
                            ('hybrid','arplus',selections['hybrid']['selected'],selections['arplus']['selected']),
                            ('hybrid','v4','independent','independent')])
    if 'stack' in arms and 'arplus' in arms:
        comparisons.extend([('stack','arplus','independent','independent'),
                            ('stack','arplus',selections['stack']['selected'],selections['arplus']['selected'])])
    contrasts=[]
    for a,b,ma,mb in dict.fromkeys(comparisons):
        for level in (.95,.99):
            l=np.flatnonzero(LEVELS==level)[0]
            for port in range(3):
                for k,field in enumerate((*PORT_METRICS,'joint_probability','joint_brier')):
                    if k>=5 and level!=.95:
                        continue
                    samples=[]
                    for s in seeds:
                        u,v=data[a,s],data[b,s]
                        ia,ib=u['split']==2,v['split']==2
                        assert np.array_equal(u['dates'][ia],dates) and np.array_equal(v['dates'][ib],dates)
                        if k<5:
                            diff=u[ma][ia,port,l,k]-v[mb][ib,port,l,k]
                        else:
                            j=(0,2)[k-5]
                            diff=u[ma+'_joint'][ia,port,j]-v[mb+'_joint'][ib,port,j]
                        samples.append(diff)
                    r=np.mean(samples,axis=0)
                    if np.isfinite(r).all():
                        point,lo,high,p,nd=pair_test(r,dates)
                        contrasts.append(dict(width=width,arm=a,ref=b,decoder=ma,ref_decoder=mb,portfolio=port,level=level,
                                              metric=field,diff=point,lower=lo,upper=high,p=p,dates=nd))
    write(f'portfolio_{width}.csv',model_rows)
    write(f'portfolio_joint_{width}.csv',joint_rows)
    write(f'finance_pairs_{width}.csv',contrasts)
    write(f'decoder_cost_{width}.csv',timing)
    write(f'feasible_{width}.csv',feasibility)
    (RESULT/f'decoder_{width}.json').write_text(json.dumps(selections,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--paths',type=int,default=384)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,1024,2026])
    p.add_argument('--extras',nargs='*',choices=('hybrid','arplus','stack'),default=[])
    p.add_argument('--only',nargs='+',choices=('v4','v5','independent','ar','copula','structured','oracle','hybrid','arplus','stack'))
    a=p.parse_args()
    models=tuple(a.only) if a.only else ('v4','v5','independent','ar','copula','structured','oracle',*a.extras)
    env=prepare(a.width)
    for arm in models:
        for s in a.seeds:
            run(a.width,s,a.paths,arm,('independent',) if arm=='independent' else COUPLINGS,env)
    if not a.only:
        aggregate(a.width,a.paths,models,a.seeds)
