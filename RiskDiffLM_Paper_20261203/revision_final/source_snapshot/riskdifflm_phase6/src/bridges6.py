"""Train nonadjacent categorical D3PM bridges on their actual forward posterior."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PHASE5 = ROOT.parent / "riskdifflm_phase5"
sys.path.insert(0, str(PHASE5 / "src"))
from model5 import D, K, N, STEPS, RiskCoupled, joint_table, load_model
from models7 import draw
from coupling5 import coupled_kl
from mixture5 import mixture_kl, mixture_table

ARMS = ("frozen", "matched", "mixture2", "all_count", "market_count")
GRIDS = {n: tuple(range(12, -1, -(12//n))) for n in (12, 6, 3)}


def bridge_components(cumulative, jumps, state, stop, step):
    """Return q(x_s=j | x_t, x_0=i) for every candidate clean i."""
    tail = jumps[stop, step]
    endings = tail.gather(2, state[:, None, :].expand(-1, K, -1)).transpose(1, 2)
    mass = cumulative[stop, None, :, :] * endings[:, :, None, :]
    return mass / mass.sum(-1, keepdim=True)


class JumpD3PM(RiskCoupled):
    def __init__(self, arm):
        if arm not in ARMS[1:]:
            raise ValueError(arm)
        super().__init__(arm)
        self.span_context = nn.Embedding(STEPS+1, self.net.d_model)
        nn.init.zeros_(self.span_context.weight)
        grids = torch.tensor([1, 2, 4])
        self.register_buffer("grid_span", grids, persistent=False)

    def bridge_readout(self, ctx, state, stop, step):
        span = step-stop
        return self.readout(ctx + self.span_context(span)[:, None], state, step)

    def loss(self, history, clean_tokens, forward_rng=None, kl_rng=None):
        device = clean_tokens.device
        n = len(clean_tokens)
        chosen_grid = torch.randint(3, (n,), generator=forward_rng, device=device)
        span = self.grid_span[chosen_grid]
        # Uniform integer 0..11 mapped to the chosen grid's transition slots.
        position = torch.randint(STEPS, (n,), generator=forward_rng, device=device)
        stop = (position//span)*span
        step = stop+span
        known = self.cumul[step][torch.arange(n, device=device)[:, None], clean_tokens]
        state = draw(known, forward_rng)
        logits, potential = self.bridge_readout(self.net.encode_history(history), state, stop, step)
        logclean = logits.log_softmax(-1)
        bridge = bridge_components(self.cumul, self.jumps, state, stop, step)
        q = bridge.gather(2, clean_tokens[:, :, None, None].expand(-1, -1, 1, K)).squeeze(2)
        base = (logclean.exp()[..., None] * bridge).sum(-2)
        if self.arm == "mixture2":
            divergence = mixture_kl(q, base, potential, kl_rng)
        elif potential is None:
            divergence = (q*(q.clamp_min(1e-30).log()-base.clamp_min(1e-30).log())).sum((-1,-2))
        else:
            divergence = coupled_kl(q, base, potential, fast=True)
        ce = -logclean.gather(2, clean_tokens[..., None]).mean((1,2))
        return (((STEPS/span)*divergence/D)+.01*ce).mean()

    def last_law(self, ctx, gen, grid=None):
        grid = GRIDS[12] if grid is None else grid
        state = torch.randint(K, (len(ctx), D), device=ctx.device, generator=gen)
        for step, stop in zip(grid, grid[1:]):
            t = torch.full((len(ctx),), step, device=ctx.device, dtype=torch.long)
            s = torch.full_like(t, stop)
            logits, factor = self.bridge_readout(ctx, state, s, t)
            p = logits.softmax(-1)
            if stop == 0:
                return p, factor
            base = self.bridge(state, p, t, stop)
            state = self.draw_law(base, factor, gen)
        raise ValueError("Grid must end at zero.")


def terminal(model, mode, history, n, gen, calls, tokens):
    ctx = model.net.encode_history(history).repeat_interleave(n, dim=0)
    grid = GRIDS[calls]
    if mode == "frozen":
        # No re-training of the large legacy reference. The last skip uses its
        # x_0 prediction at the actual origin time.
        state = torch.randint(K, (len(ctx),D), device=ctx.device, generator=gen)
        for step, stop in zip(grid, grid[1:]):
            t = torch.full((len(ctx),),step,device=ctx.device,dtype=torch.long)
            logits, _ = model.readout(ctx,state,t)
            p = logits.softmax(-1)
            if stop:
                state = draw(model.bridge(state,p,t,stop),gen)
        factor = None
    else:
        p, factor = model.last_law(ctx,gen,grid)
    if mode == "mixture2":
        table = mixture_table(p,factor)
    else:
        potential = p.new_zeros((1,N+1)) if factor is None else factor
        table,_ = joint_table(p,potential,fast=True)
    draws = model.draw_law(p,factor,gen) if tokens else None
    return table, draws


def active_path(arm, seed):
    return ROOT / "results/checkpoints" / f"{arm}_{seed}.pt"


def open_model(arm, seed, device):
    if arm == "frozen":
        return load_model(arm,seed,device)
    model = JumpD3PM(arm).to(device)
    checkpoint = torch.load(active_path(arm,seed),weights_only=True,map_location=device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()

