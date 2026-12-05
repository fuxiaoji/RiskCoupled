"""Replay frozen market-conditioned MDLM proposals at nested budgets."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from mdlm_baseline import MaskedDiffusion, draw_encoded, generator, load_panel, SEEDS


@torch.inference_mode()
def evaluate(archive, checkpoints, output, width, seed, batch, device, limit):
    checkpoint = checkpoints / f"mdlm_{width}_{seed}.pt"
    reference = checkpoints / f"mdlm_eval_{width}_{seed}.npz"
    target = output / f"mdlm_budget_{width}_{seed}.npz"
    if not limit and target.exists():
        return
    panel, x, y, ids, legal = load_panel(archive, width, device)
    rows = np.flatnonzero(panel["split"] == 2)
    with np.load(reference) as prior:
        old_paths, levels = int(prior["paths"]), int(prior["levels"])
        np.testing.assert_array_equal(prior["dates"], panel["dates"][rows])
        np.testing.assert_array_equal(prior["slot"], panel["slot"][rows])
        baseline = prior["scores"][:, list(prior["metrics"]).index("conditional_count_rps")]
    if old_paths % batch:
        raise ValueError("The kernel batch must divide the archived path budget")
    model = MaskedDiffusion(x.shape[-1]).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    rows = rows[:limit] if limit else rows
    records = []
    engine = [generator(device, 906537 + seed * 11 + k) for k in range(4)]
    start = time.perf_counter()
    for position, row in enumerate(rows):
        local = slice(row, row + 1)
        history = model.encode_history(x[local], ids)
        jobs = []
        for rng in engine:
            if device.type == "cuda":
                torch.cuda.synchronize()
            tick = time.perf_counter()
            density = torch.zeros((width + 1,), dtype=torch.float64, device=device)
            squared = torch.zeros_like(density)
            positive = torch.zeros((), dtype=torch.int64, device=device)
            for _ in range(old_paths // batch):
                grades, likelihood = draw_encoded(model, history, legal[local],
                                                  levels, batch, rng, y[local, -1])
                count = (grades[0, :, :-1] < 2).sum(-1)
                weights = likelihood[0].double()
                density.scatter_add_(0, count, weights)
                squared.scatter_add_(0, count, weights.square())
                positive += (weights > 0).sum()
            stats = torch.stack((density, squared)).cpu().numpy()
            jobs.append((stats, int(positive), time.perf_counter() - tick))
        records.append(jobs)
        if position % 25 == 0 or position + 1 == len(rows):
            print(f"{width}/{seed} {position + 1}/{len(rows)} origins, "
                  f"{time.perf_counter() - start:.1f}s", flush=True)
    if not limit:
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as file:
            np.savez_compressed(file, dates=panel["dates"][rows], slots=panel["slot"][rows],
                                market=panel["y"][rows, -1],
                                observed=(panel["y"][rows, :-1] < 2).sum(-1),
                                old_rps=baseline, block_paths=old_paths, reverse_steps=levels,
                                mass=np.array([[item[0] for item in row] for row in records]),
                                positive=np.array([[item[1] for item in row] for row in records]),
                                seconds=np.array([[item[2] for item in row] for row in records]),
                                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                seconds_total=time.perf_counter() - start, device=str(device))
        tmp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--widths", nargs="+", type=int, default=(64, 128))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.set_per_process_memory_fraction(.32)
    for width in args.widths:
        for seed in args.seeds:
            evaluate(args.archive_root, args.checkpoints, args.output, width, seed,
                     args.batch, device, args.limit)


if __name__ == "__main__":
    main()
