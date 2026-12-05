"""D3PM with exact cardinality-coupled reverse transitions."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PHASE3 = ROOT.parent / "riskdifflm_phase3"
PHASE4 = ROOT.parent / "riskdifflm_phase4"
sys.path.insert(0, str(PHASE3 / "src"))
from models7 import FinanceModel, STEPS, draw
from coupling5 import coupled_kl, joint_table, sample_coupled
from mixture5 import mixture_kl, mixture_table, sample_mixture

D = 16
N = 12
K = 7
ARMS = ("frozen", "refit", "matched", "last_count", "all_count", "market_count")
OPTIONAL = ("mixture2", "hmm_prior")
SHORT_GRID = (12, 10, 8, 5, 3, 1)


class RiskCoupled(nn.Module):
    """Uses an actual density on the next reverse state, including at step one."""

    def __init__(self, arm):
        if arm not in ARMS + OPTIONAL:
            raise ValueError(arm)
        super().__init__()
        standard = FinanceModel(99, D, "d3pm")
        self.mode, self.d, self.k = standard.mode, standard.d, standard.k
        self.net = standard.net
        self.register_buffer("q", standard.q)
        self.register_buffer("cumul", standard.cumul)
        self.arm = arm
        if self.augmented:
            self.token = self.net.head
            self.net.head = nn.Identity()
            self.extra = nn.Linear(48, K * (N + 1))
            nn.init.zeros_(self.extra.weight)
            nn.init.zeros_(self.extra.bias)
        if arm == "mixture2":
            # A nonuniform gate breaks the symmetric offset gradient at zero while
            # preserving the same initial product law in both components.
            with torch.no_grad():
                self.extra.bias[0] = .4
        if arm == "hmm_prior":
            from hmm5 import StaticHMM
            self.hmm = StaticHMM()
        # Powers for the exact skipped forward bridge used only by the short-grid diagnostic.
        jumps = self.q.new_zeros((STEPS + 1, STEPS + 1, K, K))
        for stop in range(STEPS):
            prod = torch.eye(K)
            for t in range(stop + 1, STEPS + 1):
                prod = prod @ self.q[t - 1]
                jumps[stop, t] = prod
        self.register_buffer("jumps", jumps, persistent=False)

    @property
    def augmented(self):
        return self.arm not in ("frozen", "refit")

    posterior = FinanceModel.posterior

    def readout(self, ctx, state, step):
        state_features = self.net.forward_from_ctx(ctx, state, step.float() / STEPS)
        if not self.augmented:
            return state_features.float(), None
        logits = self.token(state_features).float()
        table = self.extra(state_features.mean(1)).float().reshape(-1, K, N + 1)
        if self.arm == "mixture2":
            return logits, table.flatten(1)
        if self.arm in ("matched", "hmm_prior"):
            # A rank-91 linear update to independent token contrasts, no coupling.
            offset = F.pad(table.flatten(1), (0, D * (K - 1) - K * (N + 1)))
            logits = logits + F.pad(offset.reshape(-1, D, K - 1), (0, 1))
            return logits, None

        # All coefficients can contribute to count-only arms. The gate observes the
        # noisy INPUT market token, independently of the proposed output market token.
        gate = .65 * F.one_hot(state[:, N], K).float() + .35 / K
        count = (gate[:, :, None] * table).sum(1, keepdim=True)
        count = 4 * torch.tanh((count - count.mean(-1, keepdim=True)) / 4)
        if self.arm == "market_count":
            direct = table - table.mean(1, keepdim=True)
            direct = direct - direct.mean(2, keepdim=True)
            interaction = 2 * torch.tanh(direct / 2)
            interaction = interaction - interaction.mean(1, keepdim=True)
            interaction = interaction - interaction.mean(2, keepdim=True)
            count = count + interaction
        return logits, count

    def bridge(self, state, clean, step, stop=None):
        if stop is None:
            return self.posterior(state, clean, step)
        if stop == 0:
            return clean
        row = self.jumps[stop, step]
        qcol = row.gather(2, state[:, None, :].expand(-1, K, -1)).transpose(1, 2)
        numerator = self.cumul[stop][None, None] * qcol[:, :, None]
        conditional = numerator / numerator.sum(-1, keepdim=True)
        return (clean[..., None] * conditional).sum(2)

    def loss(self, history, y, gen=None, kl_gen=None):
        if not self.augmented:
            return FinanceModel.loss(self, history, y, gen)
        ctx = self.net.encode_history(history)
        b = torch.arange(len(y), device=y.device)
        step = torch.randint(1, STEPS + 1, (len(y),), device=y.device, generator=gen)
        state = draw(self.cumul[step][b[:, None], y], gen)
        logits, phi = self.readout(ctx, state, step)
        logclean = logits.log_softmax(-1)
        clean = F.one_hot(y, K).float()
        q_truth = self.posterior(state, clean, step)
        base = self.posterior(state, logclean.exp(), step)
        ce = -logclean.gather(2, y[..., None]).mean((1, 2))
        if self.arm == "last_count":
            phi = phi * (step == 1)[:, None, None]
        if self.arm == "mixture2":
            divergence = mixture_kl(q_truth, base, phi, kl_gen)
        elif phi is None:
            divergence = (q_truth * (q_truth.clamp_min(1e-18).log() - base.clamp_min(1e-18).log())).sum((1, 2))
            if self.arm == "hmm_prior":
                divergence = divergence + self.hmm.target_correction(q_truth, base, kl_gen)
        else:
            divergence = coupled_kl(q_truth, base, phi, fast=True)
        return (STEPS * divergence / D + .01 * ce).mean()

    def last_law(self, ctx, gen, grid=None, strength=1.):
        times = tuple(range(STEPS, 0, -1)) if grid is None else grid
        if times[0] != STEPS or times[-1] != 1:
            raise ValueError("The reverse grid must start at the known terminal prior and end at step one.")
        state = torch.randint(K, (len(ctx), D), device=ctx.device, generator=gen)
        for step, stop in zip(times, times[1:] + (0,)):
            t = torch.full((len(ctx),), step, device=ctx.device, dtype=torch.long)
            logits, phi = self.readout(ctx, state, t)
            clean = logits.softmax(-1)
            base = (self.posterior(state, clean, t) if stop > 0 and stop == step - 1 else
                    self.bridge(state, clean, t, stop))
            if strength == 0 or (self.arm == "last_count" and stop != 0):
                phi = None
            elif phi is not None and strength != 1:
                phi = phi * strength
            if not stop:
                return base, phi
            state = self.draw_law(base, phi, gen)
        raise RuntimeError("Invalid reverse grid")

    def draw_law(self, base, phi, gen):
        if self.arm == "hmm_prior":
            return self.hmm.sample(base, gen)
        if phi is None:
            return draw(base, gen)
        if self.arm == "mixture2":
            return sample_mixture(base, phi, gen)
        return sample_coupled(base, phi, gen, fast=True)

    def terminal_readouts(self, ctx, gen, grid=None, tokens=True):
        base, phi = self.last_law(ctx, gen, grid)
        sample = self.draw_law(base, phi, gen) if tokens else None
        if self.arm == "hmm_prior":
            return self.hmm.table(base), sample
        if self.arm == "mixture2":
            return mixture_table(base, phi), sample
        effective = base.new_zeros((1, N + 1)) if phi is None else phi
        table, _ = joint_table(base, effective, fast=True)
        return table, sample

    @torch.inference_mode()
    def sample(self, history, n, gen=None, grid=None):
        ctx = self.net.encode_history(history).repeat_interleave(n, dim=0)
        base, phi = self.last_law(ctx, gen, grid)
        result = self.draw_law(base, phi, gen)
        return result.reshape(len(history), n, D)


def checkpoint_path(arm, seed):
    if arm == "frozen":
        return PHASE3 / "results/checkpoints" / f"d3pm_{seed}.pt"
    if arm == "refit":
        return ROOT / "results/representation" / f"true_ordered_{seed}.pt"
    return ROOT / "results/checkpoints" / f"{arm}_{seed}.pt"


def load_model(arm, seed, device):
    model = RiskCoupled(arm).to(device)
    checkpoint = torch.load(checkpoint_path(arm, seed), weights_only=True, map_location=device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()

