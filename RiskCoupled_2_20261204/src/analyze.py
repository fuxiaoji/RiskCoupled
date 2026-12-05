"""Analysis of completed validation curves, predictions, and financial applications."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent/'RiskDiffLM_Paper_20261203'
CFG=json.loads((ROOT/'configs/study.json').read_text(encoding='utf-8-sig'))
FIELDS=('count_rps','conditional_rps','joint_nll','composition_nll')
PANELS=('cn_daily','cn_daily_shared','cn_hourly','cn_hourly_shared','stocks12','stocks32','stocks64','stocks64_combo')


def write_csv(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,keys)
        writer.writeheader()
        writer.writerows(rows)


def learning():
    result=[]
    for p in sorted((ROOT/'results').glob('*/models/*/*/curve.json')):
        panel, _, arm, seed, _ = p.relative_to(ROOT/'results').parts
        result.extend(dict(panel=panel,arm=arm,seed=int(seed), **r) for r in json.loads(p.read_text()))
    return result


def choose(rows, max_budget=9600):
    selected={}
    decisions=[]
    for panel in PANELS:
        for arm in CFG['model_arms']:
            rs=[r for r in rows if r['panel']==panel and r['arm']==arm and r['update']<=max_budget]
            options=[]
            for b in CFG['budgets']:
                fold=[r for r in rs if r['update']==b]
                if {r['seed'] for r in fold} != set(CFG['seed']) or any(not np.isfinite(r['validation_composition_nll']) for r in fold):
                    continue
                options.append((np.mean([r['validation_composition_nll'] for r in fold]),b,fold))
            if not options:
                continue
            score,best,chosen=min(options,key=lambda x:(x[0],x[1]))
            selected.setdefault(panel,{})[arm]=best
            decisions.append(dict(panel=panel,arm=arm,seed_count=len(chosen),update=best,
                                  validation_composition_nll=float(score),
                                  validation_conditional_rps=float(np.mean([r['validation_conditional_rps'] for r in chosen])),
                                  parameters=chosen[0]['parameters'], evaluated_budgets=';'.join(str(r[1]) for r in options)))
    return selected,decisions


def pair_test(diff, dates, block=20, reps=4000):
    if not np.isfinite(diff).all():
        raise ValueError('Paired scores contain a nonfinite value')
    unique, ix = np.unique(dates,return_inverse=True)
    val = np.bincount(ix,weights=diff)/np.bincount(ix)
    rng=np.random.default_rng(90751)
    starts = rng.integers(len(unique),size=(reps, int(np.ceil(len(unique)/block))))
    ids = (starts[...,None]+np.arange(block)).reshape(reps,-1)[:,:len(unique)] % len(unique)
    center = val.mean()
    samples=val[ids].mean(1)
    return (float(center),*map(float,np.quantile(samples,[.025,.975])),
            float((1+(np.abs(samples-center)>=abs(center)).sum())/(1+reps)),len(unique))


def load(panel):
    source=ROOT/'results'/panel.removesuffix('_combo')/'panel.npz' if panel.startswith('stocks') else PARENT/'results'/panel.removesuffix('_shared')/'panel.npz'
    with np.load(source) as f:
        a=dict(f)
    a['train_raw']=a['raw'][a['split']==0]
    a['train_slot']=a['slot'][a['split']==0]
    test=a['split']==2
    for k in ('y','raw','dates','slot'):
        a[k]=a[k][test]
    return a


def probabilities(tokens, weight):
    z=tokens<2
    w=weight.astype('float64')
    total=w.sum(-1,keepdims=True)
    if not (np.isfinite(total).all() and (total>0).all()):
        raise ValueError('A conditional likelihood weight row has no usable mass')
    w /= total
    p=np.einsum('bsi,bs->bi',z,w)
    return p,w,z


def observed(data, y):
    n_assets=y.shape[1]-1
    i,j=np.triu_indices(n_assets,1)
    flag=y[:,:n_assets]<2
    result={name:data['score'][:,i] for i,name in enumerate(FIELDS)}
    for set_name,weight_name,o in (('market','market_weight','observed_market'),('cell','cell_weight','observed_cell')):
        p,w,z=probabilities(data[o],data[weight_name])
        result[f'{set_name}_asset_brier']=((p-flag)**2).mean(1)
        result[f'{set_name}_prefix_ess']=1/(w*w).sum(1)
        if set_name=='market':
            # Multiplication of [origin,asset,draw] with [origin,draw,asset].
            zz=z.astype('float32')
            predicted=((zz * w.astype('float32')[...,None]).transpose(0,2,1) @ zz)[:,i,j]
            result['market_pair_brier']=((predicted-(flag[:,i]&flag[:,j]))**2).mean(1)
    return result


def portfolios(data,a):
    paths=data['scen'][:,:,:-1]
    size=paths.shape[-1]
    weights=np.stack((np.ones(size),1+(np.arange(size)<size//2),1+(np.arange(size)>=size//2)))
    weights=weights/weights.sum(1,keepdims=True)
    lookup=a['decode'][a['slot'], :size]
    decoded=lookup[np.arange(len(paths))[:,None,None],np.arange(size)[None,None,:],paths]
    loss=-(decoded @ weights.T)
    realiz=-a['raw'][:,:size] @ weights.T
    rows=[]
    for j,p in enumerate(('equal','first_half_tilt','second_half_tilt')):
        for quant in (.95,.975):
            var=np.quantile(loss[:,:,j],quant,axis=1,method='higher')
            es=var+np.maximum(loss[:,:,j]-var[:,None],0).mean(1)/(1-quant)
            realized=realiz[:,j]
            miss=realized>var
            err=realized-var
            valid=es>0
            fz=np.full_like(es,np.nan)
            fz[valid]=(np.maximum(err[valid],0)/(1-quant)+var[valid])/es[valid]+np.log(es[valid])-1
            rows.append(dict(portfolio=p,quantile=quant,var=var.mean(),es=es.mean(),
                             expected_breach=1-quant,breach=miss.mean(),
                             pinball=np.maximum(quant*err,(quant-1)*err).mean(),
                             es_exceedance_mean=np.mean(realized[miss]-es[miss]) if miss.any() else np.nan,
                             positive_es_share=valid.mean(),
                             fz0=float(fz[valid].mean()) if valid.any() else np.nan))
    locks=[]
    train_loss=-a['train_raw'][:,:size] @ weights.T
    limits=np.stack([np.quantile(train_loss[a['train_slot']==slot],.95,axis=0) for slot in range(len(a['decode']))])
    cutoff=limits[a['slot']]
    predicted=loss>cutoff[:,None,:]
    actual=realiz>cutoff
    for i,j in ((0,1),(0,2),(1,2)):
        z=actual[:,i]&actual[:,j]
        p=(predicted[:,:,i]&predicted[:,:,j]).mean(1)
        locks.append(dict(portfolio_a=i,portfolio_b=j,brier=float(((p-z)**2).mean()),
                          forecast_probability=float(p.mean()),event_rate=float(z.mean())))
    return rows,locks


def scenario_results():
    score_rows, pairs, cost, port, by_bin, port_joint = [],[],[],[],[],[]
    trained_widths={}
    for panel in PANELS:
        files=list((ROOT/'results'/panel/'test').glob('*.npz'))
        if not files:
            continue
        a=load(panel)
        unique_groups={}
        _,groups=np.unique(a['dates'],return_inverse=True)
        sizes=np.bincount(groups)
        for p in sorted(files):
            parsed=re.fullmatch(r'(.*)_(\d+)_(\d+)_(\d+)',p.stem)
            arm,seed,budget,step=parsed.groups()
            seed,budget,step=map(int,(seed,budget,step))
            m=dict(panel=panel,arm=arm,seed=seed,update=budget,steps=step)
            with np.load(p) as d:
                assert np.array_equal(a['dates'],d['dates'])
                s=observed(d,a['y'])
                score_rows.extend(dict(**m,metric=k,score=float((np.bincount(groups,weights=v)/sizes).mean()),
                                       origin_mean=float(np.mean(v))) for k,v in s.items())
                unique_groups.setdefault((arm,budget,step),{})[seed]=s
                paths=int(d['paths'])
                cost.append(dict(**m,n_paths=paths,ms_single=float(d['time_tree'][0]),
                                 ms_batch=float(d['time_tree'][1]),end_to_end_score_ms=float(d['mean_eval_ms']),
                                 ref_ms_single=float(d['time_ref'][0]),ref_ms_batch=float(d['time_ref'][1])))
                if step==12:
                    distributions,joint=portfolios(d,a)
                    port.extend(dict(**m,**pr) for pr in distributions)
                    port_joint.extend(dict(**m,**row) for row in joint)
                for bin_id in range(7):
                    keep = a['y'][:,-1] == bin_id
                    for k in ('conditional_rps','market_asset_brier','market_pair_brier','composition_nll'):
                        if keep.any():
                            by_bin.append(dict(**m,market_bin=bin_id,origins=keep.sum(),metric=k,score=s[k][keep].mean()))
        if panel in ('stocks64','stocks64_combo'):
            trained_widths[panel]=(a['dates'],unique_groups)
        for (arm,budget,step),seeds in unique_groups.items():
            if arm!='composition':
                continue
            for (ref,ref_budget,ref_step), ref_seed in unique_groups.items():
                if ref == 'composition':
                    continue
                common=sorted(set(seeds).intersection(ref_seed))
                if not common:
                    continue
                for metric in next(iter(seeds.values())):
                    if metric.endswith('ess'):
                        continue
                    raw=np.stack([seeds[i][metric]-ref_seed[i][metric] for i in common])
                    d,lo,hi,pv,n=pair_test(raw.mean(0),a['dates'])
                    pairs.append(dict(panel=panel,arm=arm,comparator=ref,update=budget,ref_update=ref_budget,
                                      steps=step,ref_steps=ref_step,n_seeds=len(common),n_dates=n,metric=metric,delta=d,lower=lo,upper=hi,
                                      p=pv,seed_signs=' '.join('+' if (np.bincount(groups,weights=r)/sizes).mean()>0 else '-' for r in raw)))
    output=ROOT/'results'
    if set(trained_widths)=={'stocks64','stocks64_combo'}:
        dates,a=trained_widths['stocks64']
        dates2,b=trained_widths['stocks64_combo']
        assert np.array_equal(dates,dates2)
        cross=[]
        for (arm,update,steps), combo in b.items():
            for (ref,ref_update,ref_steps), fixed in a.items():
                if arm!=ref or steps!=ref_steps:
                    continue
                seeds=sorted(set(combo).intersection(fixed))
                if len(seeds)!=3:
                    continue
                for metric in ('composition_nll','conditional_rps','market_asset_brier','market_pair_brier'):
                    delta=np.stack([combo[i][metric]-fixed[i][metric] for i in seeds])
                    d,lo,hi,pv,n=pair_test(delta.mean(0),dates)
                    cross.append(dict(arm=arm,metric=metric,delta=d,lower=lo,upper=hi,p=pv,n_dates=n,
                                      update=update,ref_update=ref_update,steps=steps))
        write_csv(output/'width_combo.csv',cross)
    write_csv(output/'scores.csv',score_rows)
    write_csv(output/'paired.csv',pairs)
    write_csv(output/'cost.csv',cost)
    write_csv(output/'portfolio.csv',port)
    write_csv(output/'portfolio_joint.csv',port_joint)
    write_csv(output/'market_bins.csv',by_bin)
    print('Summary rows:',len(score_rows),len(pairs),len(cost),len(port),len(by_bin))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--max-budget', type=int, default=9600)
    p.add_argument('--scores', action='store_true')
    args=p.parse_args()
    rows=learning()
    picked,decision=choose(rows,args.max_budget)
    write_csv(ROOT/'results/learning.csv',rows)
    write_csv(ROOT/'results/selection.csv',decision)
    (ROOT/'results/selection.json').write_text(json.dumps(picked,indent=2)+'\n')
    print(picked)
    if args.scores:
        scenario_results()


if __name__=='__main__':
    main()

