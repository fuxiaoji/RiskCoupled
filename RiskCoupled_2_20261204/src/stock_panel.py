"""Construct nested stock cohorts from licensed local five-minute archives."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent/'RiskDiffLM_Paper_20261203'
sys.dont_write_bytecode = True
sys.path.insert(0,str(PARENT/'revision_final/src'))
from cn_panel import ARCHIVE, bars, census, members_for, stock_returns

CFG = json.loads((PARENT/'configs/ashare_daily.json').read_text(encoding='utf-8-sig'))
MARKET = CFG['market_proxy']
END_TRAIN, END_VAL, END_TEST = (CFG[k] for k in ('train_end','validation_end','test_end'))


def digest(symbol):
    return hashlib.sha256(f'RC2-stocks-20261204-{symbol}'.encode()).digest()


def read_archives(years, daily, annual, symbols):
    data = {s:{} for s in symbols}
    for year in years:
        archives = [annual[year]] if year in annual else daily[year]
        for path in archives:
            date_filter = None if year in annual else f'{path.name[:4]}-{path.name[4:6]}-{path.name[6:8]}'
            with zipfile.ZipFile(path) as z:
                members = members_for(z)
                for s in symbols:
                    if s not in members:
                        continue
                    per_day = defaultdict(dict)
                    for day, tm, row in bars(z, members[s]):
                        if date_filter and day != date_filter:
                            raise RuntimeError(f'Mislabeled archive {path}')
                        stamp = per_day[day]
                        stamp[tm] = row if tm not in stamp and len(row)==6 else None
                    for day, values in per_day.items():
                        if day in data[s]:
                            raise RuntimeError(f'Repeated day for {s}: {day}')
                        data[s][day] = stock_returns(values, Counter())[1:]
        print(year, len(archives), len(symbols), flush=True)
    return data


def matrix(data, names):
    dates = np.array(sorted(set().union(*(set(data[name]) for name in names))))
    raw = np.array([[data[s].get(day, np.full(4, np.nan)) for s in names] for day in dates])
    return dates, raw


def cohort(training, candidates):
    _, r = matrix(training, candidates + MARKET)
    coverage = np.isfinite(r).reshape(len(r), len(candidates)+len(MARKET), 2, 2).all(-1)
    market_ok = (coverage[:, -len(MARKET):].sum(1) >= 5)
    winners = []
    for j in range(64):
        prefix = 'sh' if j % 2 == 0 else 'sz'
        acceptable = [i for i, s in enumerate(candidates) if s.startswith(prefix) and i not in winners]
        winner = max(acceptable, key=lambda i: np.count_nonzero(market_ok & coverage[:, i]))
        winners.append(winner)
        market_ok &= coverage[:, winner]
    return [candidates[i] for i in winners], int(market_ok.sum())


def market_mean(raw):
    value = np.isfinite(raw).sum(1)
    return np.where(value >= 5, np.nansum(raw, axis=1)/value.clip(1), np.nan)


def prepare():
    daily, annual, _ = census()
    with zipfile.ZipFile(annual[2019]) as archive:
        universe = set(members_for(archive))-set(MARKET)
    candidates = []
    for regular in (r'sh60\d{4}',r'sz00\d{4}'):
        candidates.extend(sorted((s for s in universe if re.fullmatch(regular,s)), key=digest)[:80])
    training = read_archives(range(2019,2023), daily, annual, candidates+MARKET)
    selected, n_train = cohort(training, candidates)
    recent = read_archives(range(2023,2026), daily, annual, selected+MARKET)
    merged = {s:{**training[s], **recent[s]} for s in selected+MARKET}
    dates, raw = matrix(merged, selected+MARKET)
    a = np.concatenate([raw[:, :64], market_mean(raw[:, 64:])[:, None]], 1)
    timeline = a.transpose(0,2,1).reshape(-1,65)
    origin = np.arange(1, len(timeline), 2)
    prior = origin[:, None]-np.arange(7,0,-1)
    history = timeline[prior.clip(0)]
    history[prior < 0] = np.nan
    target = timeline[origin]
    dates = dates.repeat(2)
    slot = np.tile([0,1],len(dates)//2)
    keep = np.isfinite(target).all(1) & np.isfinite(history[:, -1]).all(1) & (dates <= END_TEST)
    split = np.where(dates <= END_TRAIN,0,np.where(dates<=END_VAL,1,2))
    train = keep & (split == 0)
    mean = np.nanmean(history[train],0)
    stdev = np.nanstd(history[train],0)
    finite = np.isfinite(history)
    h = np.clip((np.where(finite,history,mean)-mean)/np.maximum(stdev,1e-8),-8,8)
    x = np.concatenate([h.transpose(0,2,1), finite.transpose(0,2,1)],-1).astype('float32')
    edges = np.stack([np.quantile(target[train & (slot==s)], CFG['quantiles'], axis=0).T for s in (0,1)])
    y = (target[...,None] > edges[slot]).sum(-1).astype('int64')
    decode = np.empty((2,65,7))
    for s in range(2):
        for i in range(65):
            for k in range(7):
                z = target[train & (slot==s) & (y[:,i]==k),i]
                if not len(z):
                    raise ValueError(f'Empty training bin: {s}, {i}, {k}')
                decode[s,i,k] = np.mean(z)
    names = np.array(selected+['market'])
    for n in (12,32,64):
        ids = np.r_[np.arange(n),128]
        ix = np.r_[np.arange(n),64]
        path = ROOT/'results'/f'stocks{n}'
        path.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path/'panel.npz', x=x[keep][:,ix], y=y[keep][:,ix], raw=target[keep][:,ix],
                            decode=decode[:,ix], edges=edges[:,ix], dates=dates[keep], slot=slot[keep],
                            split=split[keep], ids=ids, names=names[ix])
    coverage = {
        'reference_candidate_pool':candidates,'selected':selected,'market':MARKET,
        'training_complete_window_greedy_score':n_train,
        'resolution':'two second-hour targets per date, first hour observed in same continuous session',
        'origins_by_split':[int(np.count_nonzero(keep & (split==s))) for s in (0,1,2)],
        'dates_by_split':[len(set(dates[keep & (split==s)])) for s in (0,1,2)],
        'candidate_origins_by_split':[int(np.count_nonzero(split==s)) for s in (0,1,2)]
    }
    (ROOT/'results/stocks_coverage.json').write_text(json.dumps(coverage,indent=2)+'\n',encoding='utf-8')
    print(coverage,flush=True)


if __name__=='__main__':
    prepare()

