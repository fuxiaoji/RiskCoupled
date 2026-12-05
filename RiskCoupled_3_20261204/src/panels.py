"""Read rolling 60-minute training examples from the archived 5-minute bars."""
import json
from pathlib import Path
import sys
import zipfile
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / 'RiskCoupled_2_20261204'
sys.dont_write_bytecode = True
sys.path.insert(0, str(V2/'src'))
from stock_panel import census, members_for, MARKET, END_TRAIN, END_VAL, CFG, market_mean
from cn_panel import bars, TIMES

OLD = json.loads((V2/'results/stocks_coverage.json').read_text())
CUTS = (4, 6, 8, 10, 12)
CLOCK = {value:i for i,value in enumerate(TIMES)}


def parse(years, daily, annual, symbols):
    records = {}
    for year in years:
        sources = [annual[year]] if year in annual else daily[year]
        for path in sources:
            with zipfile.ZipFile(path) as archive:
                members = members_for(archive)
                for at, symbol in enumerate(symbols):
                    if symbol not in members:
                        continue
                    for day,timestr,record in bars(archive,members[symbol]):
                        idx = CLOCK.get(timestr)
                        if idx is None or len(record)!=6:
                            continue
                        if day not in records:
                            records[day] = np.full((len(symbols),48,3),np.nan)
                        o,c,h,l,vol,amount=record
                        if np.isfinite(record).all() and 0<l<=min(o,c)+1e-7 and h>=max(o,c)-1e-7 and vol>=0 and amount>=0:
                            records[day][at,idx]=o,c,vol
        print('Archive',year,len(records),'dates',len(symbols),'symbols',flush=True)
    dates=np.array(sorted(records))
    return dates,np.stack([records.pop(day) for day in dates])


def returns(x, lo, hi):
    window=x[...,lo:hi,:]
    complete=np.isfinite(window).all(axis=(-2,-1))
    complete &= (window[...,0,2]>0) & (window[...,-1,2]>0)
    return np.where(complete,window[...,-1,1]/window[...,0,0]-1,np.nan)


def choose(raw, names):
    winners = [names.index(s) for s in OLD['selected']]
    good = np.stack([np.isfinite(returns(raw,12,24)) & np.isfinite(returns(raw,0,12)),
                     np.isfinite(returns(raw,36,48)) & np.isfinite(returns(raw,24,36))],-1)
    valid=good[:,winners].all(1)
    for j in range(64,128):
        exchange = 'sh' if j%2==0 else 'sz'
        candidates=[i for i,s in enumerate(names) if s.startswith(exchange) and i not in winners]
        winner=max(candidates,key=lambda i:np.count_nonzero(valid&good[:,i]))
        winners.append(winner)
        valid &= good[:,winner]
    return winners


def reduce_market(r):
    return np.concatenate((r[:,:-6],market_mean(r[:,-6:])[:,None]),1)


def make(dates,bars128,n):
    x=bars128[:,np.r_[np.arange(n),np.arange(128,134)]]
    intervals=np.stack([reduce_market(returns(x,i,i+12)) for i in (0,12,24,36)],1)
    timeline=intervals.reshape(-1,n+1)
    out=[]
    ids=np.r_[np.arange(n),128]
    for half,start in enumerate((0,24)):
        for cut in CUTS:
            t=start+cut
            y=reduce_market(returns(x,t,t+12))
            intraday=reduce_market(returns(x,start,t))
            closes=x[:,:,max(start,t-6):t,1]
            volumes=x[:,:,max(start,t-6):t,2]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                vol=np.sqrt(np.nanmean(np.diff(np.log(closes),axis=-1)**2,axis=-1))
                volume=np.log1p(np.nanmean(volumes,axis=-1))
            vol=reduce_market(vol)
            volume=reduce_market(volume)
            # Relative performance against the observable broad basket and universe.
            broad=intraday[:,-1:]
            peer=np.nanmedian(intraday[:,:n],axis=1,keepdims=True)
            extra=np.stack((intraday,vol,volume,intraday-broad,intraday-peer,
                           np.full_like(y,cut/12),np.full_like(y,half)),axis=-1)
            index=4*np.arange(len(dates))+2*half
            prior=index[:,None]-np.arange(6,0,-1)[None,:]
            hist=timeline[prior.clip(0)].copy()
            hist[prior<0]=np.nan
            hist=np.concatenate((hist,intraday[:,None]),axis=1)
            keep=np.isfinite(y).all(1) & np.isfinite(intraday).all(1)
            # Evaluation remains at the two archived forecast origins.
            keep &= (dates<=END_TRAIN) | (cut==12)
            j=np.flatnonzero(keep)
            out.append((dates[j],np.full(len(j),half),np.full(len(j),cut),y[j],hist[j],extra[j]))
    days,slot,cuts,raw,hist,extras=map(np.concatenate,zip(*out))
    order=np.lexsort((cuts,slot,days))
    days,slot,cuts,raw,hist,extras=[v[order] for v in (days,slot,cuts,raw,hist,extras)]
    split=np.where(days<=END_TRAIN,0,np.where(days<=END_VAL,1,2))
    if n<=64:
        with np.load(V2/'results'/f'stocks{n}'/'panel.npz') as frozen:
            edges=frozen['edges']
            frozen_key={(d,int(k)):i for i,(d,k) in enumerate(zip(frozen['dates'],frozen['slot']))}
            eligible=np.array([(date,int(k)) in frozen_key for date,k in zip(days,slot)])
            keep=(split==0)|(eligible&(cuts==12))
            days,slot,cuts,raw,hist,extras,split=[r[keep] for r in (days,slot,cuts,raw,hist,extras,split)]
            old_index=np.array([frozen_key.get((date,int(k)),-1) for date,k in zip(days,slot)])
            old_rows=(cuts==12)&(old_index>=0)
            assert (split==2).sum()==(frozen['split']==2).sum()
            assert np.allclose(raw[old_rows],frozen['raw'][old_index[old_rows]])
            frozen_x=frozen['x'][old_index[old_rows]]
    else:
        edges=np.stack([np.quantile(raw[(split==0)&(slot==k)&(cuts==12)],CFG['quantiles'],axis=0).T for k in (0,1)])
    train=split==0
    hist_finite=np.isfinite(hist)
    hm=np.nanmean(hist[train & (cuts==12)],0)
    hs=np.maximum(np.nanstd(hist[train & (cuts==12)],0),1e-8)
    hist=np.clip((np.where(hist_finite,hist,hm)-hm)/hs,-8,8)
    basic=np.concatenate((hist.transpose(0,2,1),hist_finite.transpose(0,2,1)),-1)
    if n<=64:
        basic[old_rows]=frozen_x
    exm=np.nanmean(extras[train],0)
    exs=np.maximum(np.nanstd(extras[train],0),1e-8)
    extras=np.clip((np.where(np.isfinite(extras),extras,exm)-exm)/exs,-8,8)
    y=(raw[...,None]>edges[slot]).sum(-1)
    path=ROOT/'results'/f'panel{n}.npz'
    np.savez_compressed(path,x=np.concatenate((basic,extras),-1).astype('float32'),
                        y=y,raw=raw,dates=days,slot=slot,cut=cuts,split=split,ids=ids,edges=edges)
    print(n,'rolling and fixed train',int(train.sum()),int((train&(cuts==12)).sum()),'eval',[(int((split==k).sum()),len(set(days[split==k]))) for k in (1,2)],flush=True)


def main():
    daily,annual,_=census()
    names=OLD['reference_candidate_pool']
    train_dates,train=parse(range(2019,2023),daily,annual,names+MARKET)
    winners=choose(train,names)
    symbols=[names[i] for i in winners]
    train=train[:,winners+list(range(len(names),len(names)+len(MARKET)))]
    later_dates,later=parse(range(2023,2026),daily,annual,symbols+MARKET)
    dates=np.concatenate((train_dates,later_dates))
    full=np.concatenate((train,later))
    if not np.all(dates[1:]>dates[:-1]):
        raise ValueError('Unexpected archive date chronology')
    for n in (12,32,64,128):
        make(dates,full,n)
    (ROOT/'results/cohorts.json').write_text(json.dumps({'selected':symbols,'market':MARKET,'cutoffs':CUTS},indent=2))


if __name__=='__main__':
    main()

