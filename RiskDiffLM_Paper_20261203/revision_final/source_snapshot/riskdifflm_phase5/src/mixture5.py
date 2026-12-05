"""Two-component reverse mixture as a capacity-matched joint comparator."""
import torch
from torch.nn import functional as F

from coupling5 import joint_table


def components(base, raw):
    d, k = base.shape[-2:]
    offset = F.pad(raw[:, 1:], (0, d * (k-1) - raw.shape[-1] + 1))
    offset = F.pad(offset.reshape(-1, d, k-1), (0, 1))
    log_base = base.clamp_min(1e-30).log()
    log_prob = (log_base[:, None] +
                torch.stack((offset, -offset), 1)).log_softmax(-1)
    gate = raw[:, 0]
    log_mix = torch.stack((F.logsigmoid(gate), F.logsigmoid(-gate)), dim=1)
    return log_prob, log_mix


def mixture_table(base, raw):
    log_prob, log_mix = components(base, raw)
    prob = log_prob.exp()
    tilt = base.new_zeros((1, 13))
    tables, _ = joint_table(prob, tilt, fast=True)
    return (tables * log_mix.exp()[:, :, None, None]).sum(1)


def categorical(probs, gen):
    cdf = probs.cumsum(-1)
    u = torch.rand(cdf.shape[:-1] + (1,), dtype=probs.dtype, device=probs.device, generator=gen)
    return (u * cdf[..., -1:] >= cdf[..., :-1]).sum(-1)


def sample_mixture(base, raw, gen):
    log_prob, log_mix = components(base, raw)
    z = categorical(log_mix.exp(), gen)
    return categorical(log_prob.exp()[torch.arange(len(z), device=z.device), z], gen)


def mixture_kl(q, base, raw, gen, draws=4):
    log_prob, log_mix = components(base, raw)
    # Reuse the exact product KL. The residual expectation against q is unbiased.
    draw = categorical(q[:, None].expand(-1, draws, -1, -1), gen)
    observed = draw[:, None, :, :, None]
    shape = (-1, -1, draws, -1, -1)
    component_log_prob = log_prob[:, :, None].expand(*shape).gather(-1, observed.expand(-1, 2, -1, -1, -1))
    log_density = torch.logsumexp(component_log_prob[..., 0].sum(-1) + log_mix[:, :, None], dim=1)
    log_base = base.clamp_min(1e-30).log()
    old_draw = log_base[:, None].expand(-1, draws, -1, -1).gather(-1, draw[..., None])[..., 0].sum(-1)
    exact = (q * (q.clamp_min(1e-30).log() - log_base)).sum((-1, -2))
    return exact + (old_draw-log_density).mean(-1)

