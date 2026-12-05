"""Test the archived bridge and global severity tilt on synthetic inputs."""

import argparse
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


def run(source):
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / f"RiskCoupled_{phase}_20261204" / "src") for phase in (7, 6)]
    from train7 import data
    from models7 import FinanceModel
    from extreme import tilted_components, tilted_logprob, sample_tilted
    from quota7 import forward_step
    assert callable(data)
    q = torch.tensor([[[.7, .3], [.2, .8]], [[.9, .1], [.4, .6]]], dtype=torch.float64)
    cumul = torch.stack((torch.eye(2, dtype=q.dtype), q[0], q[0] @ q[1]))
    prior = torch.tensor([.45, .55], dtype=q.dtype)
    current = 1
    posterior_clean = prior * cumul[2, :, current]
    posterior_clean /= posterior_clean.sum()
    computed = FinanceModel.posterior(SimpleNamespace(q=q, cumul=cumul, k=2),
                                     torch.tensor([[current]]), posterior_clean[None, None],
                                     torch.tensor([2]))[0, 0]
    direct = (prior @ q[0]) * q[1, :, current]
    torch.testing.assert_close(computed, direct / direct.sum())

    p = torch.tensor([[[.22, .71, .00], [.81, .43, .00]]], dtype=torch.float64)
    pgrade = torch.zeros((1, 2, 3, 7), dtype=p.dtype)
    pgrade[..., :2, 0] = p[..., :2]
    pgrade[..., :2, 1] = 1 - p[..., :2]
    pgrade[..., 2, 2] = 1
    logits = pgrade.log()
    weights = torch.tensor([[.4, .6]], dtype=p.dtype).log()
    potential = torch.tensor([[0., .21, .87, 1.0]], dtype=p.dtype)
    states = [(*state, 2) for state in product(range(2), repeat=2)]
    masses = torch.stack([(pgrade[0, :, 0, a] * pgrade[0, :, 1, b] *
                           potential[0, int(a == 0) + int(b == 0)].exp()) for a, b, _ in states])
    globally = masses @ weights[0].exp() / (masses @ weights[0].exp()).sum()
    separate = (masses / masses.sum(0)) @ weights[0].exp()
    assert np.max(abs((globally - separate).numpy())) > .01
    component = tilted_components(logits, weights, potential)
    actual = torch.stack([tilted_logprob(logits, weights, potential, torch.tensor([state]), component)[0].exp()
                          for state in states])
    torch.testing.assert_close(actual, globally)
    rng = torch.Generator().manual_seed(6937)
    draws = sample_tilted(logits.repeat(128, 1, 1, 1), weights.repeat(128, 1),
                          potential.repeat(128, 1), rng)
    assert (draws[:, :2] < 2).all() and (draws[:, 2] == 2).all()
    free = torch.tensor([[True, True, True, True, False, False]]).repeat(128, 1)
    forced = torch.tensor([[False, False, False, False, True, False]]).repeat(128, 1)
    state = torch.tensor([[True, False, True, False, True, False]]).repeat(128, 1)
    c = state.sum(1)
    for step in (1, 2, 3):
        state = forward_step(state, free, forced, c, torch.full_like(c, step), 3, rng)
        assert (state.sum(1) == c).all() and state[:, 4].all() and not state[:, 5].any()
    print("PASS: population Bayes mixture, global severity partition, legal sampling and quota chain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    run(parser.parse_args().source.resolve())
