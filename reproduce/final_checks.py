"""Regenerate the final review statistics from archived probabilities and scores."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INPUTS = RESULTS / "review_inputs"
WIDTHS, SEEDS = (64, 128), (42, 1024, 2026)
PORTFOLIO_METRICS = ("VaR", "ES", "breach", "FZ0", "CRPS")


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def daily(value, dates):
    _, index = np.unique(dates, return_inverse=True)
    return np.bincount(index, weights=value) / np.bincount(index)


@lru_cache
def bootstrap_bounds(n):
    lengths = np.minimum(20, n - np.arange(0, n, 20))
    starts = np.random.default_rng(90751).integers(n, size=(4000, len(lengths)))
    return starts, starts + lengths


def paired(value, dates):
    d = daily(value, dates)
    n = len(d)
    first, last = bootstrap_bounds(n)
    c = np.r_[0., np.tile(d, 2)].cumsum()
    draws = (c[last] - c[first]).sum(axis=1) / n
    return dict(delta=d.mean(), lower=np.quantile(draws, .025), upper=np.quantile(draws, .975), days=n)


def extract(archives):
    """Extract only derived predictions, outcome flags for a two-cell audit, and scores."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    v7 = archives / "RiskCoupled_7_20261204" / "results"
    v5 = archives / "RiskCoupled_5_20261204" / "results"
    v6 = archives / "RiskCoupled_6_20261204" / "results"
    for width in WIDTHS:
        phase3 = archives / "RiskCoupled_3_20261204" / "results" / f"panel{width}.npz"
        with np.load(phase3) as panel:
            truth = panel["y"]
        case = [load(v5 / f"case_{width}_{seed}_12_384.npz") for seed in SEEDS]
        idx = int(case[0]["case"])
        for data in case:
            assert int(data["case"]) == idx and int(data["slot"]) == int(case[0]["slot"])
            assert str(data["date"]) == str(case[0]["date"])
            assert int(data["actual_count"]) == (truth[idx, :-1] < 2).sum()
        np.savez_compressed(INPUTS / f"severity_seeds_{width}.npz", seeds=SEEDS, date=case[0]["date"],
                            slot=case[0]["slot"], market=truth[idx, -1], flags=truth[idx, :-1] < 2,
                            shared=[data["shared"] for data in case],
                            independent=[data["independent"] for data in case])
        for seed in SEEDS:
            keep = {}
            for kind in ("quota_refit3", "direct_long"):
                with np.load(v7 / f"eval_{width}_{seed}_{kind}.npz") as exam:
                    hold = exam["split"] == 2
                    dates, slots = exam["dates"][hold], exam["slot"][hold]
                    if "dates" in keep:
                        np.testing.assert_array_equal(dates, keep["dates"])
                        np.testing.assert_array_equal(slots, keep["slots"])
                    keep.update(dates=dates, slots=slots)
                    for col, key in enumerate(exam["metrics"]):
                        if key in ("conditional_count_rps", "identity_nll", "joint_nll", "native6_marks_joint_nll"):
                            keep[f"{kind}_{key}"] = exam["scores"][hold, col]
            ar = v5 / f"wealth_{width}_{seed}_arplus_384.npz" if width == 64 else v6 / f"wealth_{width}_{seed}_arlegal_384.npz"
            for kind, path in (("quota_refit3", v7 / f"finance_{width}_{seed}_quota_refit3.npz"), ("arplus", ar)):
                with np.load(path) as exam:
                    hold = exam["split"] == 2
                    np.testing.assert_array_equal(exam["dates"][hold], keep["dates"])
                    np.testing.assert_array_equal(exam["slot"][hold], keep["slots"])
                    keep[f"{kind}_finance"] = exam["independent"][hold, 0, 4]
            np.savez_compressed(INPUTS / f"scores_{width}_{seed}.npz", **keep)


def cells():
    output = []
    for width in WIDTHS:
        source = load(INPUTS / f"severity_seeds_{width}.npz")
        archived = load(RESULTS / "archive" / f"severity_case_{width}.npz")
        a, b, flags = source["shared"], source["independent"], source["flags"]
        np.testing.assert_allclose(a.mean(0), archived["shared"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(b.mean(0), archived["independent"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(np.diagonal(a, axis1=-2, axis2=-1),
                                   np.diagonal(b, axis1=-2, axis2=-1), atol=1e-13, rtol=0)
        rng = np.random.default_rng(56119 + width)
        i, j = np.triu_indices(width, 1)
        unrestricted = int(rng.integers(len(i)))
        candidates = np.flatnonzero(~flags[i] | ~flags[j])
        noncase = int(rng.choice(candidates[candidates != unrestricted]))
        for group, k in (("uniform_pair", unrestricted), ("includes_realized_nondistress", noncase)):
            ii, jj = i[k], j[k]
            shared, independent = a[:, ii, jj], b[:, ii, jj]
            output.append(dict(width=width, date=str(source["date"]), slot=int(source["slot"]),
                               market_grade=int(source["market"]), case=group,
                               i=int(ii), j=int(jj), actual_i=int(flags[ii]), actual_j=int(flags[jj]),
                               shared=shared.mean(), independent=independent.mean(),
                               delta_pp=100 * (shared - independent).mean(),
                               seed_delta_pp=" ".join(f"{z:.12g}" for z in 100 * (shared - independent))))
    write(RESULTS / "figure5_cell_checks.csv", output)
    return output


def direct_scores():
    records, audit = [], []
    comparison = rows(RESULTS / "archive" / "wide_finance_pairs.csv")
    for width in WIDTHS:
        data = [load(INPUTS / f"scores_{width}_{seed}.npz") for seed in SEEDS]
        dates = data[0]["dates"]
        for d in data:
            np.testing.assert_array_equal(d["dates"], dates)
        for out, inp in (("identity_nll", "identity_nll"), ("joint_nll_primary", "joint_nll"),
                         ("joint_nll_alternate", "native6_marks_joint_nll")):
            arrays = (np.stack([d[f"quota_refit3_{inp}"] for d in data]),
                      np.stack([d[f"direct_long_{inp}"] for d in data]))
            records.append(direct_row(width, out, dates, *arrays))
        without_nonfinite = dict()
        for seed, original in zip(SEEDS, data):
            replay = load(RESULTS / "matched_direct" / f"extended_direct_finance_{width}_{seed}.npz")
            np.testing.assert_array_equal(replay["dates"], dates)
            np.testing.assert_array_equal(replay["slot"], original["slots"])
            assert int(replay["paths"]) == 384
            without_nonfinite[seed] = replay["scores"]
        for metric in ("CRPS", "FZ0", "breach"):
            i = PORTFOLIO_METRICS.index(metric)
            records.append(direct_row(width, metric, dates,
                                      np.stack([d["quota_refit3_finance"][:, i] for d in data]),
                                      np.stack([s[:, i] for s in without_nonfinite.values()])))
        ar = np.stack([d["quota_refit3_finance"][:, 4] - d["arplus_finance"][:, 4] for d in data])
        interval = paired(ar.mean(0), dates)
        target, = [item for item in comparison if item["width"] == str(width) and item["model"] == "quota_refit3"
                   and item["reference"] == "arplus" and item["portfolio"] == "0"
                   and float(item["level"]) == .95 and item["metric"] == "CRPS"]
        np.testing.assert_allclose([interval[k] for k in ("delta", "lower", "upper")],
                                   [float(target[k]) for k in ("delta", "lower", "upper")], atol=1e-12, rtol=0)
        audit.append(dict(width=width, metric="CRPS", portfolio="equal_weight",
                          comparison="primary_riskcoupled_minus_extended_ar", **interval))
    write(RESULTS / "matched_direct_pairs.csv", records)
    write(RESULTS / "table7_replay.csv", audit)


def direct_row(width, metric, dates, rc, direct):
    keep = (np.isfinite(rc) & np.isfinite(direct)).all(0)
    a, b, calendar = rc[:, keep], direct[:, keep], dates[keep]
    expectation = (lambda x: daily(x.mean(0), calendar).mean()) if "nll" in metric else np.mean
    return dict(width=width, metric=metric, riskcoupled=expectation(a), extended_direct=expectation(b),
                origins=keep.sum(), **paired((a - b).mean(0), calendar),
                by_seed=" ".join(f"{daily(r, calendar).mean():+.10g}" for r in a-b))


def score_budget(histogram, sumsq, actual):
    normalizer = histogram.sum(-1, keepdims=True)
    shape = histogram.shape[1] - 1
    if np.any(normalizer <= 0):
        raise ValueError("Zero market-evidence sum")
    cdf = histogram.cumsum(-1)[:, :-1] / normalizer
    errors = cdf - (actual[:, None] <= np.arange(shape))
    rps = (errors**2).mean(1)
    scaled = 2 / shape * errors
    suffix = np.c_[scaled[:, ::-1].cumsum(1)[:, ::-1], np.zeros(len(scaled))]
    influence = suffix - (scaled * cdf).sum(1, keepdims=True)
    var = (sumsq * influence**2).sum(1) / normalizer[:, 0]**2
    ess = normalizer[:, 0]**2 / sumsq.sum(1)
    return rps, var, ess


def mdlm():
    records, diagnostics = [], []
    for width in WIDTHS:
        collection = [load(RESULTS / "mdlm_budget" / f"mdlm_budget_{width}_{seed}.npz") for seed in SEEDS]
        reference = [load(INPUTS / f"scores_{width}_{seed}.npz") for seed in SEEDS]
        dates, market = collection[0]["dates"], collection[0]["market"]
        actual = collection[0]["observed"]
        for observed, rc in zip(collection, reference):
            for name in ("dates", "market", "observed", "slots"):
                np.testing.assert_array_equal(observed[name], collection[0][name])
            for name in ("dates", "slots"):
                np.testing.assert_array_equal(observed[name], rc[name])
        c = np.stack([x["quota_refit3_conditional_count_rps"] for x in reference])
        for blocks in (1, 2, 4):
            scope = []
            for data, seed in zip(collection, SEEDS):
                h = data["mass"][:, :blocks, 0].sum(1)
                s = data["mass"][:, :blocks, 1].sum(1)
                rps, var, ess = score_budget(h, s, actual)
                pos = data["positive"][:, :blocks].sum(1)
                sec = data["seconds"][:, :blocks].sum(1)
                for i in range(len(dates)):
                    diagnostics.append(dict(width=width, seed=seed, date=str(dates[i]), slot=int(data["slots"][i]),
                                            budget=blocks * int(data["block_paths"]), market_grade=int(market[i]),
                                            rps=rps[i], ess=ess[i], positive_weight_paths=pos[i],
                                            rps_mc_se=var[i]**.5, seconds=sec[i]))
                scope.append((rps, var, ess, pos, sec))
            a, v, e, z, sec = np.moveaxis(np.array(scope), 1, 0)
            for name, ids in [("all", np.ones(len(dates), dtype=bool)), ("market_0_1", market < 2),
                              *[(f"grade_{g}", market == g) for g in range(7)]]:
                if not ids.any():
                    continue
                dd = dates[ids]
                unique, ix, n_day = np.unique(dd, return_inverse=True, return_counts=True)
                w = 1 / (len(unique) * n_day[ix])
                diff = c[:, ids] - a[:, ids]
                r = daily(c[:, ids].mean(0), dd).mean()
                m = daily(a[:, ids].mean(0), dd).mean()
                old = np.stack([data["old_rps"] for data in collection])
                records.append(dict(width=width, stratum=name, budget=blocks * int(collection[0]["block_paths"]),
                                    origins=int(ids.sum()), mdlm_rps=m, riskcoupled_rps=r,
                                    archived_384_rps=daily(old[:, ids].mean(0), dd).mean(),
                                    relative_improvement=1 - r / m, **paired(diff.mean(0), dd),
                                    ess_mean=e[:, ids].mean(), ess_p10=np.quantile(e[:, ids], .1),
                                    mean_positive=z[:, ids].mean(), median_origin_mc_se=np.median(v[:, ids]**.5),
                                    aggregate_mc_se=np.sqrt((v[:, ids] * w**2).sum()) / len(SEEDS),
                                    timed_seconds=sec[:, ids].sum(),
                                    elapsed_full_seconds=sum(float(x["seconds_total"]) for x in collection) if blocks == 4 and name == "all" else "",
                                    by_seed=" ".join(f"{daily(x, dd).mean():+.10g}" for x in diff)))
    write(RESULTS / "mdlm_budget_summary.csv", records)
    write(RESULTS / "mdlm_budget_origin_scores.csv", diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--heat-only", action="store_true")
    parser.add_argument("--direct-only", action="store_true")
    args = parser.parse_args()
    if args.extract:
        extract(args.extract.resolve())
    checks = cells()
    if not args.heat_only:
        direct_scores()
        if not args.direct_only:
            mdlm()
    print(json.dumps({"figure5_cells": checks, "paired_tables": not args.heat_only}, default=str))


if __name__ == "__main__":
    main()
