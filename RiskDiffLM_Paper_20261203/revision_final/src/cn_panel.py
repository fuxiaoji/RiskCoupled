"""Minute archive reader and predeclared equal-weight basket reconstruction."""
import argparse
import collections
import csv
import io
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.getenv("RISKCOUPLED_BARS_ROOT", "authorized_bars"))
CONFIG = json.loads((ROOT / 'configs/ashare_daily.json').read_text(encoding='utf-8-sig'))
GROUPS = CONFIG['groups']
MARKET = CONFIG['market_proxy']
SYMBOLS = list(dict.fromkeys(x for members in [*GROUPS.values(), MARKET] for x in members))
TIMES = tuple(f'{minutes // 60:02}:{minutes % 60:02}'
              for start in (9*60+35, 13*60+5) for minutes in range(start, start+120, 5))
INTERVALS = ((0, 48), (0, 12), (12, 24), (24, 36), (36, 48))

def bars(archive, member):
    with archive.open(member) as raw:
        # CSV text uses UTF-8 or a Chinese legacy encoding. Only ASCII fields are decoded.
        stream = io.TextIOWrapper(raw, encoding='ascii', errors='replace')
        for row in csv.reader(stream):
            if not row or not re.match(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}', row[0]):
                continue
            stamp = row[0].strip().replace('T', ' ').replace('/', '-').split()
            if len(stamp) != 2:
                raise ValueError(f'Unexpected timestamp: {row[0]}')
            year, month, day = map(int, stamp[0].split('-'))
            date = f'{year:04}-{month:02}-{day:02}'
            try:
                values = tuple(float(x) for x in row[3:9])
            except ValueError:
                values = ()
            yield date, stamp[1][:5], values

def stock_returns(data, audit):
    result = np.full(5, np.nan)
    if set(data) - set(TIMES):
        audit['other_bar_labels'] += 1
    for i, (begin, end) in enumerate(INTERVALS):
        window = [data.get(tm) for tm in TIMES[begin:end]]
        if any(v is None for v in window):
            audit[f'incomplete_{i}'] += 1
            continue
        matrix = np.asarray(window)
        o, c, h, low, volume, turnover = matrix.T
        if (not np.isfinite(matrix).all() or
                np.any(low <= 0) or np.any(low > np.minimum(o, c)+1e-7) or
                np.any(h < np.maximum(o, c)-1e-7) or np.any(volume < 0) or
                np.any(turnover < 0)):
            audit[f'bad_ohlcv_{i}'] += 1
            continue
        if volume.sum() <= 0:
            audit[f'zero_interval_volume_{i}'] += 1
            continue
        if i == 0 and (volume[0] <= 0 or volume[-1] <= 0):
            audit['zero_endpoint_volume'] += 1
            continue
        if i > 0 and (volume[0] <= 0 or volume[-1] <= 0):
            audit[f'zero_endpoint_volume_{i}'] += 1
            continue
        result[i] = c[-1] / o[0] - 1
        audit[f'valid_{i}'] += 1
    return result

def members_for(folder):
    members = {
        match[1]: name for name in folder.namelist()
        if (match := re.fullmatch(r'(s[hz]\d{6}|bj\d{6})(?:_\d{4})?\.csv',
                                  Path(name).name.lower())) is not None
    }
    return members

def census():
    records = {}
    daily, yearly = {}, {}
    for year in range(2019, 2026):
        annual = ARCHIVE / f'{year}_5min.zip'
        if annual.exists():
            yearly[year] = annual
            with zipfile.ZipFile(annual) as archive:
                members = members_for(archive)
                records[year] = {'archive_type': 'per-stock annual', 'files': 1,
                                 'stock_csv': len(members), 'bytes': annual.stat().st_size}
        else:
            paths = sorted(ARCHIVE.glob(f'{year}-??/{year}????_5min.zip'))
            daily[year] = paths
            records[year] = {'archive_type': 'per-day, per-stock members', 'files': len(paths),
                             'first': paths[0].name, 'last': paths[-1].name,
                             'bytes': sum(p.stat().st_size for p in paths)}
    return daily, yearly, records

def prepare():
    daily, yearly, coverage = census()
    values = {symbol: {} for symbol in SYMBOLS}
    audits = collections.defaultdict(collections.Counter)

    def parse(path, year, known_date=None):
        with zipfile.ZipFile(path) as archive:
            members = members_for(archive)
            for symbol in SYMBOLS:
                audit = audits[year, symbol]
                if symbol not in members:
                    audit['missing_members'] += 1
                    continue
                per_day = collections.defaultdict(dict)
                for date, clock, data in bars(archive, members[symbol]):
                    if known_date is not None and date != known_date:
                        raise ValueError(f'Date mismatch: {known_date} != {date}')
                    if clock in per_day[date]:
                        audit['duplicates'] += 1
                        per_day[date][clock] = None
                    else:
                        per_day[date][clock] = data if len(data) == 6 else None
                for date, data in per_day.items():
                    values[symbol][date] = stock_returns(data, audit)
                    audit['rows_with_at_least_one_bar'] += 1
    for year, annual in yearly.items():
        parse(annual, year)
        print('annual', year, flush=True)
    for year, paths in daily.items():
        for path in paths:
            stamp = path.name[:8]
            parse(path, year, f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}')
        print('daily', year, flush=True)

    dates = sorted(set().union(*(set(v) for v in values.values())))
    raw = np.array([[values[s].get(date, np.full(5, np.nan)) for s in SYMBOLS] for date in dates])
    indices = {s:i for i,s in enumerate(SYMBOLS)}
    group_list = list(GROUPS.items()) + [('market', MARKET), ('market_alternative', MARKET[:3])]
    basket = np.full((len(dates),len(group_list),5), np.nan)
    for j, (_, group) in enumerate(group_list):
        returns = raw[:, [indices[s] for s in group]]
        count = np.isfinite(returns).sum(1)
        threshold = 2 if j < 12 else 5 if j == 12 else 3
        basket[:, j] = np.where(count >= threshold, np.nansum(returns,1)/np.maximum(1,count),np.nan)
    years = np.array([int(x[:4]) for x in dates])
    output = ROOT / 'results/cn_data'
    output.mkdir(parents=True, exist_ok=True)
    for year, record in coverage.items():
        sel = years == year
        d = np.array(dates)[sel]
        record.update(sessions=int(sel.sum()), first_date=str(d[0]), last_date=str(d[-1]),
                      complete_daily=int(np.isfinite(basket[sel,:13,0]).all(1).sum()),
                      complete_am=int(np.isfinite(basket[sel,:13,1:3]).all((1,2)).sum()),
                      complete_pm=int(np.isfinite(basket[sel,:13,3:5]).all((1,2)).sum()))
    (output/'coverage.json').write_text(json.dumps(coverage, indent=2)+'\n',encoding='utf-8')
    with (output/'industry_coverage.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['year','basket','members','valid_daily','valid_morning_pairs','valid_afternoon_pairs'])
        for year in coverage:
            sel = years == year
            for k, (group, symbols) in enumerate(group_list):
                x = basket[sel,k]
                writer.writerow([year,group,' '.join(symbols),int(np.isfinite(x[:,0]).sum()),
                                 int(np.isfinite(x[:,1:3]).all(1).sum()),int(np.isfinite(x[:,3:5]).all(1).sum())])
    with (output/'asset_audit.csv').open('w',newline='',encoding='utf-8') as stream:
        keys = sorted(set().union(*(set(v) for v in audits.values())))
        writer=csv.writer(stream)
        writer.writerow(['year','symbol']+keys)
        for (year,symbol),audit in sorted(audits.items()):
            writer.writerow([year,symbol]+[audit[k] for k in keys])
    np.savez_compressed(output/'basket_returns.npz', dates=np.array(dates), returns=basket,
                        names=np.array([p[0] for p in group_list]))
    print(json.dumps(coverage), flush=True)

if __name__ == '__main__':
    prepare()
