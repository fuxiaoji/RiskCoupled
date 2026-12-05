"""Summarize paired history experiments and timing without mixing forecast protocols."""
import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
V2=ROOT.parent/'RiskCoupled_2_20261204'
sys.dont_write_bytecode=True
sys.path.insert(0,str(V2/'src'))
from analyze import write_csv

RESULT=ROOT/'results'


def dayscore(arr,dates):
    _,keys=np.unique(dates,return_inverse=True)
    return (np.bincount(keys,weights=arr)/np.bincount(keys)).mean()


@lru_cache
def bootstrap_bounds(n,block=20,reps=4000):
    rng=np.random.default_rng(90751)
    lengths=np.minimum(block,n-np.arange(0,n,block))
    starts=rng.integers(n,size=(reps,len(lengths)))
    return starts,starts+lengths


def pair_test(diff,dates):
    unique,ix=np.unique(dates,return_inverse=True)
    daily=np.bincount(ix,weights=diff)/np.bincount(ix)
    n=len(unique)
    start,end=bootstrap_bounds(n)
    cumulative=np.r_[0.,np.tile(daily,2)].cumsum()
    samples=(cumulative[end]-cumulative[start]).sum(1)/n
    center=daily.mean()
    p=(1+(np.abs(samples-center)>=abs(center)).sum())/(1+len(samples))
    return center,*np.quantile(samples,[.025,.975]),p,n


def summarize():
    data=defaultdict(dict)
    absolute=[]
    for file in sorted([*RESULT.glob('eval_*.npz'),*RESULT.glob('control_*.npz')]):
        with np.load(file) as f:
            all_scores={}
            if file.name.startswith('eval_'):
                _,width,seed,_paths,steps,stage,dense=file.stem.split('_',6)
                # Stage names with underscores appear in the suffix.
                if '_' in dense:
                    stage,dense=stage+'_'+dense.rsplit('_',1)[0],dense.rsplit('_',1)[1]
                for key in f.files:
                    matching=re.fullmatch(r'(.+)_(\d+)',key)
                    if not matching:
                        continue
                    raw,sample_paths=matching.groups()
                    method=raw if stage=='fixed' else stage+':'+raw
                    dataset='rolling' if dense=='1' else 'fixed'
                    all_scores[(int(width),int(steps),int(sample_paths),dataset,method)]=f[key]
            else:
                parts=file.stem.split('_')
                arm='_'.join(parts[1:-3])
                width,seed,paths=map(int,parts[-3:])
                all_scores[(width,12,paths,'fixed',arm)]=f['scores']
            date=f['dates'].astype(str)
            features=list(f['metrics'])
            for k,v in all_scores.items():
                if int(seed) in data[k]:
                    raise ValueError(f'Duplicate saved forecast {k} {seed}')
                data[k][int(seed)]=(date,v,features)
                for m,column in enumerate(features):
                    observed=v[:,m]
                    if not np.isfinite(observed).all():
                        continue
                    absolute.append(dict(width=k[0],steps=k[1],prefixes=k[2],training_data=k[3],method=k[4],
                                         seed=int(seed),origins=len(v),dates=len(np.unique(date)),
                                         metric=column,value=dayscore(observed,date)))
    comparisons=[]
    for key,o in data.items():
        width,steps,count,dataset,method=key
        if method in ('all','baseline:baseline','ar','copula','structured','mixture_diffusion'):
            continue
        for alt,g in data.items():
            if alt==key or alt[0]!=width or alt[2]!=count:
                continue
            if alt[3]!=dataset and not (width==64 and alt[3]=='fixed'):
                continue
            if alt[1]!=steps and alt[4] not in (method,'all','baseline:baseline','two_joint','one_joint'):
                continue
            seeds=sorted(set(o)&set(g))
            if not seeds:
                continue
            date=o[seeds[0]][0]
            for col,name in enumerate(o[seeds[0]][2]):
                delta=[]
                for seed in seeds:
                    if not (np.array_equal(o[seed][0],date) and np.array_equal(g[seed][0],date)):
                        raise ValueError(f'Unpaired dates {key} {alt}')
                    d=o[seed][1][:,col]-g[seed][1][:,col]
                    if np.isfinite(d).all():
                        delta.append(d)
                if len(delta)!=len(seeds):
                    continue
                point,lo,hi,p,n=pair_test(np.stack(delta).mean(0),date)
                comparisons.append(dict(width=width,steps=steps,ref_steps=alt[1],prefixes=count,
                                        training_data=dataset,ref_data=alt[3],method=method,reference=alt[4],
                                        metric=name,seeds=len(seeds),dates=n,delta=point,lower=lo,upper=hi,
                                        p=p,seed_signs=' '.join('+' if dayscore(v,date)>0 else ('-' if dayscore(v,date)<0 else '0') for v in delta)))
    write_csv(RESULT/'scores.csv',absolute)
    write_csv(RESULT/'paired.csv',comparisons)
    print('Summary',len(data),len(absolute),len(comparisons),flush=True)


if __name__=='__main__':
    summarize()

