"""Capacity-matched absorbing-mask diffusion on the frozen wide RiskCoupled panels."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "baselines"
SEEDS = (42, 1024, 2026)
WIDTHS = (64, 128)
MASK = 7
METRICS = (
    "conditional_count_rps", "asset_brier_ex_ante", "pair_brier_ex_ante",
    "asset_brier_given_market", "pair_brier_given_market",
    "joint_bottom_brier_ex_ante", "bottom_pair_brier_ex_ante",
    "conditioning_ess", "market_grade_brier", "observed_market_mass",
)
PORT_METRICS = ("VaR", "ES", "breach", "FZ0", "CRPS")


class MaskedDiffusion(nn.Module):
    """SUBS denoiser. Observed tokens stay fixed and MASK is absent from its output."""

    def __init__(self, features, hidden=48):
        super().__init__()
        self.asset = nn.Embedding(129, 12)
        self.grade = nn.Embedding(8, hidden)
        self.history = nn.Sequential(nn.Linear(features + 12, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.clock = nn.Sequential(nn.Linear(3, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        block = nn.TransformerEncoderLayer(
            hidden, 4, hidden * 2, .03, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 7))

    def encode_history(self, history, ids):
        return self.history(torch.cat((history, self.asset(ids)[None].expand(len(history), -1, -1)), dim=-1))

    def forward(self, history, noisy, rate, legal):
        clock = self.clock(torch.stack((rate, rate.square(), (1.0 - rate).square()), dim=-1))
        hidden = self.encoder(history + self.grade(noisy) + clock[:, None])
        return self.head(hidden).float().masked_fill(~legal, -torch.inf)


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def load_panel(archive, n, device):
    path = archive / "RiskCoupled_3_20261204" / "results" / f"panel{n}.npz"
    with np.load(path) as f:
        panel = dict(f)
    edges = panel["edges"]
    valid = np.concatenate((np.full((*edges.shape[:-1], 1), -np.inf), edges), -1)
    valid = valid < np.concatenate((edges, np.full((*edges.shape[:-1], 1), np.inf)), -1)
    valid = valid[panel["slot"]]
    if not np.take_along_axis(valid, panel["y"][..., None], axis=-1).all():
        raise ValueError("A historical target is outside its session-specific token support")
    x, y, ids, legal = [torch.as_tensor(a, device=device) for a in (panel["x"], panel["y"], panel["ids"], valid)]
    return panel, x, y, ids, legal


def mdlm_loss(net, encoded, clean, legal, rng):
    # For alpha(t)=1-t, the SUBS negative VLB integrand is masked CE divided by t.
    rate = torch.rand(len(clean), device=clean.device, generator=rng).clamp_min(1e-6)
    mask = torch.rand(clean.shape, device=clean.device, generator=rng) < rate[:, None]
    logp = net(encoded, clean.masked_fill(mask, MASK), rate, legal).log_softmax(dim=-1)
    loss = -logp.gather(-1, clean[..., None])[..., 0]
    return ((loss * mask).mean(dim=-1) / rate).mean()


@torch.inference_mode()
def draw_encoded(net, encoded, allowed, levels, paths, rng, observed_market=None):
    origins, positions, _ = encoded.shape
    device = encoded.device
    h = encoded.repeat_interleave(paths, dim=0)
    valid = allowed.repeat_interleave(paths, dim=0)
    if observed_market is not None:
        market = observed_market.repeat_interleave(paths)
    shape = h.shape[:2]
    state = torch.full(shape, MASK, dtype=torch.long, device=device)
    reveal = torch.randint(1, levels + 1, shape, device=device, generator=rng)
    evidence = torch.ones((len(h),), dtype=torch.float32, device=device)
    uniforms = torch.rand(shape, device=device, generator=rng)
    for step in range(levels, 0, -1):
        rate = torch.full((len(h),), step / levels, dtype=h.dtype, device=device)
        probabilities = net(h, state, rate, valid).softmax(dim=-1)
        # The reverse mask posterior reveals each token with 1/step. Drawing its
        # uniform reveal level in advance gives the same independent schedule.
        cdf = probabilities.cumsum(dim=-1)
        # Force the final nonzero-bin boundary to unity using the row total.
        cdf = cdf / cdf[..., -1:]
        sample = (uniforms[..., None] >= cdf).sum(dim=-1)
        now = reveal == step
        if observed_market is not None:
            mass = probabilities[:, -1].gather(-1, market[:, None])[:, 0]
            evidence = torch.where(now[:, -1], mass, evidence)
            sample[:, -1] = market
        state = torch.where(now, sample, state)
    if (state == MASK).any() or not valid.gather(-1, state[..., None]).all():
        raise ValueError("MDLM reverse draw violated the legal return-bin support")
    return state.reshape(origins, paths, positions), evidence.reshape(origins, paths)


def count_rps(tokens, weights, truth):
    count = (tokens[..., :-1] < 2).sum(-1)
    width = tokens.shape[-1] - 1
    histogram = weights.new_zeros((len(count), width + 1)).scatter_add_(1, count, weights)
    cdf = histogram.cumsum(dim=-1)[:, :-1]
    cut = torch.arange(width, device=tokens.device)
    actual = (truth[..., :-1] < 2).sum(-1)[:, None] <= cut
    return (cdf - actual.float()).square().mean(dim=-1)


def validation_loss(net, x, y, ids, legal, val, seed):
    rng = generator(x.device, seed + 235291)
    out = []
    with torch.inference_mode():
        for rows in val.split(48):
            h = net.encode_history(x[rows], ids)
            losses = [mdlm_loss(net, h, y[rows], legal[rows], rng) for _ in range(3)]
            out.append((len(rows), torch.stack(losses).mean().item()))
    return sum(a * b for a, b in out) / len(val)


def fit_inputs(archive, n, seed, budget, device):
    panel, x, y, ids, legal = load_panel(archive, n, device)
    modelfile = OUTPUT / f"mdlm_{n}_{seed}.pt"
    train_record = modelfile.with_suffix(".json")
    torch.manual_seed(seed + 5761)
    net = MaskedDiffusion(x.shape[-1]).to(device)
    train = torch.tensor(np.flatnonzero(panel["split"] == 0), device=device)
    val = torch.tensor(np.flatnonzero(panel["split"] == 1), device=device)
    if train_record.exists():
        record = json.loads(train_record.read_text(encoding="utf-8"))
        if record["updates"] != budget:
            raise ValueError(f"Existing run used a different budget: {modelfile.name}")
        net.load_state_dict(torch.load(modelfile, map_location=device, weights_only=True))
        return panel, x, y, ids, legal, val, net.eval(), record
    seen = []
    best = float("inf")
    fit_rng = generator(device, seed + 66091)
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.04)
    tick = time.perf_counter()
    for update in range(budget + 1):
        if update % 200 == 0 or update == budget:
            net.eval()
            loss = validation_loss(net, x, y, ids, legal, val, seed)
            seen.append([update, loss])
            print(f"MDLM train {n} {seed} {update} {loss:.6f} {time.perf_counter() - tick:.1f}s", flush=True)
            if loss < best:
                best, best_update = loss, update
                torch.save(net.state_dict(), modelfile)
            net.train()
        if update == budget:
            break
        batch = 48 if n == 64 else 36
        i = train[torch.randint(len(train), (batch,), device=device, generator=fit_rng)]
        opt.zero_grad(set_to_none=True)
        loss = mdlm_loss(net, net.encode_history(x[i], ids), y[i], legal[i], fit_rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
    net.load_state_dict(torch.load(modelfile, map_location=device, weights_only=True))
    record = {
        "width": n, "seed": seed, "device": str(device),
        "parameters": sum(a.numel() for a in net.parameters()), "updates": budget,
        "selected_update": best_update, "validation_mask_vlb": best, "validation_curve": seen,
        "fit_seconds": time.perf_counter() - tick,
        "training_origins": len(train), "validation_origins": len(val), "batch_size": batch,
    }
    train_record.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return panel, x, y, ids, legal, val, net.eval(), record


@torch.inference_mode()
def select_levels(net, x, y, ids, legal, val, seed, chunk):
    # Restrict the grid search to deterministic calendar-spaced validation origins.
    subset = val[torch.linspace(0, len(val) - 1, 64, device=x.device).round().long()]
    results = {}
    for levels in (3, 6, 12):
        scores = []
        rng = generator(x.device, seed + 57863)
        for rows in subset.split(chunk):
            h = net.encode_history(x[rows], ids)
            path, evidence = draw_encoded(net, h, legal[rows], levels, 96, rng, y[rows, -1])
            weight = evidence / evidence.sum(dim=-1, keepdim=True)
            scores.append(count_rps(path, weight, y[rows]))
        results[levels] = torch.cat(scores).mean().item()
    return min(results, key=results.get), results


def pair_brier(z, actual, weight):
    width = z.shape[-1]
    a, b = torch.triu_indices(width, width, offset=1, device=z.device)
    f = z.float()
    joint = f.transpose(1, 2) @ (f * weight[..., None])
    return (joint[:, a, b] - (actual[:, a] & actual[:, b]).float()).square().mean(dim=-1)


def metrics(tokens, conditional, evidence, observed):
    paths = tokens.shape[1]
    weights = torch.full(evidence.shape, 1 / paths, dtype=torch.float32, device=tokens.device)
    cond_weight = evidence / evidence.sum(dim=-1, keepdim=True)
    hit = observed[:, :-1] < 2
    future = tokens[..., :-1] < 2
    cond = conditional[..., :-1] < 2
    actual_bottom = observed[:, :-1] == 0
    bottom = tokens[..., :-1] == 0
    bottom_threshold = (hit.shape[-1] + 7) // 8
    bottom_hat = (bottom.sum(-1) >= bottom_threshold).float().mean(dim=-1)
    bottom_hit = actual_bottom.sum(dim=-1) >= bottom_threshold
    market_pred = torch.nn.functional.one_hot(tokens[..., -1], 7).float().mean(dim=1)
    market_obs = torch.nn.functional.one_hot(observed[:, -1], 7).float()
    return torch.stack((
        count_rps(conditional, cond_weight, observed),
        (future.float().mean(dim=1) - hit.float()).square().mean(dim=-1),
        pair_brier(future, hit, weights),
        ((cond * cond_weight[..., None]).sum(dim=1) - hit.float()).square().mean(dim=-1),
        pair_brier(cond, hit, cond_weight),
        (bottom_hat - bottom_hit.float()).square(),
        pair_brier(bottom, actual_bottom, weights),
        cond_weight.square().sum(-1).reciprocal(),
        (market_pred - market_obs).square().sum(dim=-1),
        evidence.mean(dim=-1),
    ), dim=-1)


def finance_operators(archive, n, panel):
    from continuous import decode, LEVELS, marginals, portfolio_weights, score
    from scipy.special import ndtr
    fit = panel["split"] == 0
    table, _ = marginals(panel["y"][fit], panel["raw"][fit], panel["slot"][fit])
    cohortfile = archive / "RiskCoupled_3_20261204" / "results" / "cohorts.json"
    names = np.asarray(json.loads(cohortfile.read_text(encoding="utf-8"))["selected"][:n])
    portfolios = portfolio_weights(names)
    portfolios /= portfolios.sum(axis=-1, keepdims=True)
    thresholds = np.quantile(-panel["raw"][fit, :-1] @ portfolios.T, .95, axis=0)
    first, second = np.triu_indices(3, 1)
    order = np.flatnonzero(panel["split"] > 0)
    archive_index = dict(zip(order, np.arange(len(order))))

    def apply(paths, row, seed):
        rng = np.random.default_rng(seed + 1939 + 831 * archive_index[row])
        ret = decode(table, panel["edges"], paths[:, :-1], paths[:, -1], panel["slot"][row],
                     ndtr(rng.standard_normal(paths[:, :-1].shape)))
        losses = -ret @ portfolios.T
        observed = -panel["raw"][row, :-1] @ portfolios.T
        forecast = losses > thresholds
        prob = (forecast[:, first] & forecast[:, second]).mean(axis=0)
        hit = (observed[first] > thresholds[first]) & (observed[second] > thresholds[second])
        return score(losses, np.full(len(paths), 1 / len(paths)), observed), np.stack((prob, hit, (prob - hit) ** 2), -1)

    return apply, LEVELS


def evaluate(archive, n, seed, budget, device, paths, chunk):
    dest = OUTPUT / f"mdlm_eval_{n}_{seed}.npz"
    if dest.exists():
        with np.load(dest) as out:
            requested = (paths, budget)
            if requested != (int(out["paths"]), int(out["updates"])):
                raise ValueError(f"{dest.name} used a different evaluation specification")
        return
    panel, x, y, ids, legal, val, net, record = fit_inputs(archive, n, seed, budget, device)
    levels, selection = select_levels(net, x, y, ids, legal, val, seed, chunk)
    record["validation_grid_rps"] = selection
    record["reverse_levels"] = levels
    indices = np.flatnonzero(panel["split"] == 2)
    apply, _ = finance_operators(archive, n, panel)
    raw, finance, exceed, ms = [], [], [], []
    rng = generator(device, seed + 935821)
    condition = generator(device, seed + 1043231)
    tick = time.perf_counter()
    print(f"MDLM evaluate {n} {seed} {levels} steps {len(indices)} origins {paths} scenarios", flush=True)
    for start in range(0, len(indices), chunk):
        rows = indices[start:start + chunk]
        if device.type == "cuda":
            torch.cuda.synchronize()
        begin = time.perf_counter()
        with torch.inference_mode():
            h = net.encode_history(x[rows], ids)
            ex, _ = draw_encoded(net, h, legal[rows], levels, paths, rng)
        ex_np = ex.cpu().numpy()
        for i, row in enumerate(rows):
            f, e = apply(ex_np[i], row, seed)
            finance.append(f)
            exceed.append(e)
        ms.append(1000 * (time.perf_counter() - begin) / len(rows))
        with torch.inference_mode():
            cond, evidence = draw_encoded(net, h, legal[rows], levels, paths, condition, y[rows, -1])
            raw.append(metrics(ex, cond, evidence, y[rows]).cpu().numpy())
        if start % (chunk * 50) == 0:
            print(f"MDLM evaluation {n} {seed} {start}/{len(indices)} {time.perf_counter() - tick:.1f}s", flush=True)
    record["test_seconds"] = time.perf_counter() - tick
    record["ex_ante_generation_decode_score_ms_per_origin_median"] = float(np.median(ms))
    record["ex_ante_wall_ms_batch_origins"] = chunk
    record["paths"] = paths
    record["finance_common_decoder"] = "independent"
    record["joint_nll"] = "missing: marginal path likelihood was not estimated reliably"
    dest_json = OUTPUT / f"mdlm_eval_{n}_{seed}.json"
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(
            f, dates=panel["dates"][indices], slot=panel["slot"][indices],
            metrics=METRICS, scores=np.concatenate(raw), independent=finance, independent_joint=exceed,
            paths=paths, updates=budget, levels=levels,
        )
    dest.with_suffix(".partial").replace(dest)
    dest_json.write_text(json.dumps(record, indent=2), encoding="utf-8")


def write_csv(path, data):
    if data:
        with path.open("w", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(data[0]))
            out.writeheader()
            out.writerows(data)


def aggregate(archive):
    from continuous import LEVELS
    from summarize_rc import dayscore, pair_test
    against = archive / "RiskCoupled_7_20261204" / "results"
    discrete, portfolios, exceedance, paired, summary = [], [], [], [], []
    for n in WIDTHS:
        collected = {}
        absolute = {}
        for seed in SEEDS:
            path = OUTPUT / f"mdlm_eval_{n}_{seed}.npz"
            if not path.exists():
                continue
            with np.load(path) as f:
                data = dict(f)
            ref = {}
            for kind in ("eval", "finance"):
                with np.load(against / f"{kind}_{n}_{seed}_quota_refit3.npz") as original:
                    keep = original["split"] == 2
                    np.testing.assert_array_equal(original["dates"][keep], data["dates"])
                    np.testing.assert_array_equal(original["slot"][keep], data["slot"])
                    if kind == "eval":
                        ref.update(dict(zip(original["metrics"], original["scores"][keep].T)))
                    else:
                        ref["finance"] = original["independent"][keep]
                        ref["joint"] = original["independent_joint"][keep]
            dates = data["dates"]
            delta, values = {}, {}
            for key, value in zip(data["metrics"], data["scores"].T):
                discrete.append(dict(width=n, model="mdlm", seed=seed, metric=key,
                                     dates=len(np.unique(dates)), origins=len(dates), value=dayscore(value, dates)))
                domain = "diagnostic" if key in ("conditioning_ess", "observed_market_mass") else "discrete"
                values[(domain, "", "", key)] = value
                if key in ref:
                    delta[(domain, "", "", key)] = ref[key] - value
            for i in range(3):
                now_i = data["independent_joint"][:, i]
                exceedance.append(dict(width=n, model="mdlm", seed=seed, pair=i,
                                       probability=now_i[:, 0].mean(), observed=now_i[:, 1].mean(),
                                       brier=now_i[:, 2].mean()))
                for k, key in enumerate(("joint_event_probability", "joint_event_observed", "joint_event_brier")):
                    values[("joint", i, .95, key)] = now_i[:, k]
                for index, level in enumerate(LEVELS):
                    bank = data["independent"][:, i, index]
                    portfolios.append(dict(width=n, model="mdlm", seed=seed, portfolio=i, level=level,
                                           origins=len(bank), fz_valid=np.isfinite(bank[:, 3]).sum(),
                                           **dict(zip(PORT_METRICS, np.nanmean(bank, axis=0)))))
                    for k, metric in enumerate(PORT_METRICS):
                        values[("portfolio", i, level, metric)] = bank[:, k]
                    if level not in (.95, .99):
                        continue
                    for k, metric in enumerate(PORT_METRICS):
                        if level == .99 and metric == "CRPS":
                            continue
                        delta[("portfolio", i, level, metric)] = ref["finance"][:, i, index, k] - bank[:, k]
                    if level == .95:
                        delta[("joint", i, level, "joint_event_brier")] = ref["joint"][:, i, 2] - now_i[:, 2]
            collected[seed] = delta
            absolute[seed] = values
        if len(collected) != len(SEEDS):
            continue
        for col in absolute[SEEDS[0]]:
            domain, portfolio, level, key = col
            values = np.stack([absolute[seed][col] for seed in SEEDS])
            valid = np.isfinite(values).all(axis=0)
            if not valid.any():
                continue
            average = values[:, valid].mean(axis=0)
            summary.append(dict(width=n, model="mdlm", family="Diffusion", domain=domain, metric=key,
                                portfolio=portfolio, level=level,
                                value=dayscore(average, dates[valid]) if domain in ("discrete", "diagnostic") else average.mean(),
                                n_seeds=len(SEEDS), origins=valid.sum(), dates=len(np.unique(dates[valid]))))
        for col in collected[SEEDS[0]]:
            domain, portfolio, level, key = col
            values = [collected[seed][col] for seed in SEEDS]
            valid = np.isfinite(values).all(axis=0)
            if not valid.any():
                continue
            mean, lo, hi, p, ndays = pair_test(np.mean(values, axis=0)[valid], dates[valid])
            paired.append(dict(width=n, model="mdlm", family="Diffusion", domain=domain, metric=key,
                               portfolio=portfolio, level=level, reference="quota_refit3",
                               delta=mean, lower=lo, upper=hi, p=p,
                               dates=ndays, origins=valid.sum(),
                               by_seed=" ".join(f"{dayscore(v[valid], dates[valid]):+.7g}" for v in values)))
    write_csv(OUTPUT / "mdlm_scores.csv", discrete)
    write_csv(OUTPUT / "mdlm_finance.csv", portfolios)
    write_csv(OUTPUT / "mdlm_joint_events.csv", exceedance)
    write_csv(OUTPUT / "mdlm_pairs.csv", paired)
    write_csv(OUTPUT / "mdlm_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ROOT.parent)
    parser.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--budget", type=int, default=1450)
    parser.add_argument("--paths", type=int, default=384)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    archive = args.archive_root.resolve()
    sys.path.insert(0, str(archive / "RiskCoupled_6_20261204" / "src"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
        if "MDLM_CUDA_MEM_FRACTION" in os.environ:
            torch.cuda.set_per_process_memory_fraction(float(os.environ["MDLM_CUDA_MEM_FRACTION"]))
    if not args.aggregate_only:
        for n in args.widths:
            for seed in args.seeds:
                if args.fit_only:
                    fit_inputs(archive, n, seed, args.budget, torch.device(args.device))
                else:
                    evaluate(archive, n, seed, args.budget, torch.device(args.device), args.paths, args.chunk)
    if not args.fit_only:
        aggregate(archive)


if __name__ == "__main__":
    main()
