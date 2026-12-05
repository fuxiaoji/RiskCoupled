"""Generate missing primary-severity portfolio scores for frozen Extended Direct."""

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch


def load_code(archives):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(archives / "RiskCoupled_6_20261204" / "src"))
    sys.path.insert(0, str(archives / "RiskCoupled_7_20261204" / "src"))


def direct_model(width, seed, features, device):
    from eval7 import Composition
    from quota7 import IdentityNet
    from train7 import ckpt

    direct = Composition.__new__(Composition)
    direct.kind = "direct"
    direct.net = IdentityNet(features, 1, "direct").to(device).eval()
    direct.net.load_state_dict(torch.load(ckpt(width, seed, "direct_long", 1),
                                          map_location=device, weights_only=True))
    return direct


@torch.inference_mode()
def replay(width, seed, output, batch):
    from continuous import LEVELS, score
    from eval7 import sampling, writing
    from finance import decode_returns, prepare
    from frozen7 import Marks, macro_path
    from train7 import data

    target = output / f"extended_direct_finance_{width}_{seed}.npz"
    if target.exists():
        return
    panel, x, y, ids, free, forced, legal = data(width)
    _, index_factor, dynamic, tail, table, edges, portfolios, _, vol = prepare(width)
    mark = Marks(width, seed, x.shape[-1], y[panel["split"] == 0]).eval()
    direct = direct_model(width, seed, x.shape[-1], x.device)
    with np.load(macro_path(width, seed)) as bank:
        use = bank["indices"]
        joint = torch.as_tensor(bank["joint"], device=x.device)
        assert int(bank["paths"]) == 64
    np.testing.assert_array_equal(use, np.flatnonzero(panel["split"] > 0))
    idx = np.flatnonzero(panel["split"][use] == 2)
    count = 384
    equal = [i for i, level in enumerate(LEVELS) if np.isclose(level, .95)][0]
    weight = np.full(count, 1 / count)
    engine = torch.Generator(device=x.device).manual_seed(seed + 119394)
    results = []
    start = time.perf_counter()
    for block in np.array_split(idx, int(np.ceil(len(idx) / batch))):
        rows = use[block]
        tokens = sampling(direct, mark, x[rows, :-1], ids[:-1], joint[block],
                          free[rows], forced[rows], legal[rows, :-1], count, engine).cpu().numpy()
        for i, row, grades in zip(block, rows, tokens):
            rand = np.random.default_rng(seed + 1939 + 831 * i)
            ret = decode_returns("independent", table, edges, grades[:, :-1], grades[:, -1],
                                 int(panel["slot"][row]), int(vol[row]), index_factor, dynamic, tail, rand)
            scores = score(-ret @ portfolios.T, weight, -panel["raw"][row, :-1] @ portfolios.T)
            results.append(scores[0, equal])
        if len(results) % 100 < batch:
            print(f"Extended Direct {width}/{seed} {len(results)}/{len(idx)}", flush=True)
    rows = use[idx]
    writing(target, dates=panel["dates"][rows], slot=panel["slot"][rows], scores=np.array(results),
            seconds=time.perf_counter()-start, paths=count)


@torch.inference_mode()
def timing(width, output):
    from deploy import Deployed
    from eval7 import sampling, Composition
    from finance import decode_returns, prepare
    from frozen7 import Marks, bundle, macro_path, scale_forecast
    from train7 import data

    seed, paths = 42, 384
    panel, x, y, ids, free, forced, legal = data(width)
    _, fact, dynamic, tail, table, edges, portfolios, _, vol = prepare(width)
    dates = np.flatnonzero(panel["split"] == 1)[:8]
    slot = torch.as_tensor(panel["slot"], device=x.device)
    marks = Marks(width, seed, x.shape[-1], y[panel["split"] == 0]).eval()
    scale = Deployed(bundle(width, seed))
    with np.load(macro_path(width, seed)) as bank:
        np.testing.assert_array_equal(bank["indices"][:8], dates)
        joint = torch.as_tensor(bank["joint"][:8], device=x.device)
    arms = {"riskcoupled": Composition(width, seed, "quota_refit3", x.shape[-1], x.device),
            "extended_direct": direct_model(width, seed, x.shape[-1], x.device)}
    rows = []
    for batch in (1, 8):
        i = dates[:batch]
        for scope in ("cold", "cached"):
            times = {label: [] for label in arms}
            for rep in range(7):
                for label in list(arms)[::1 if rep % 2 == 0 else -1]:
                    rng = torch.Generator(device=x.device).manual_seed(318019 + rep)
                    dr = np.random.default_rng(23968 + rep)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    law = joint[:batch] if scope == "cached" else scale_forecast(scale, x[i], slot[i], 64, rng)
                    tokens = sampling(arms[label], marks, x[i, :-1], ids[:-1], law, free[i], forced[i],
                                      legal[i, :-1], paths, rng).cpu().numpy()
                    for q, row in enumerate(i):
                        grades = tokens[q]
                        ret = decode_returns("independent", table, edges, grades[:, :-1], grades[:, -1],
                                             int(panel["slot"][row]), int(vol[row]), fact, dynamic, tail, dr)
                        _ = -ret @ portfolios.T
                    if rep >= 2:
                        times[label].append(1000 * (time.perf_counter() - start) / batch)
            for label, durations in times.items():
                rows.append(dict(width=width, seed=seed, model=label, batch=batch, scope=scope,
                                 paths=paths, median_ms_per_origin=np.median(durations),
                                 min_ms_per_origin=min(durations), max_ms_per_origin=max(durations),
                                 hardware=torch.cuda.get_device_name()))
    with (output / f"extended_direct_timing_{width}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--widths", type=int, nargs="+", default=(64, 128))
    p.add_argument("--seeds", type=int, nargs="+", default=(42, 1024, 2026))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--timing-only", action="store_true")
    ns = p.parse_args()
    load_code(ns.archive_root.resolve())
    ns.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if not ns.timing_only:
        torch.cuda.set_per_process_memory_fraction(.25)
    for width in ns.widths:
        if ns.timing_only:
            timing(width, ns.output)
        else:
            for seed in ns.seeds:
                replay(width, seed, ns.output, ns.batch)


if __name__ == "__main__":
    main()
