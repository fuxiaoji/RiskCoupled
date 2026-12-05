"""Normalized market/count coupling of a categorical product reverse kernel.

The industry count recurrence and exact-count backward sampler generalize
Phase 2's pb_pmf and sample_conditional_terminal. The market coordinate
immediately follows the industry coordinates. Remaining coordinates retain
their base laws. Public functions assume normalized base coordinates.
"""
from __future__ import annotations

import torch


def _log_mass(mass: torch.Tensor) -> torch.Tensor:
    """Log on positive support, with a zero gradient for structural zeros."""
    positive = mass > 0
    return torch.where(positive, torch.where(positive, mass, 1.).log(), -torch.inf)


def _logadd(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Avoid undefined gradients of logaddexp(-inf, -inf)."""
    supported = torch.isfinite(x) | torch.isfinite(y)
    a = torch.where(supported, x, 0.)
    b = torch.where(supported, y, 0.)
    return torch.logaddexp(a, b).masked_fill(~supported, -torch.inf)


def _shape(base, phi, n_industries, distress):
    k = base.shape[-1]
    if not (0 < n_industries < base.shape[-2] and 0 < distress < k):
        raise ValueError("Industry count, market coordinate, or distress token boundary is invalid")
    if phi.shape[-1] != n_industries + 1 or phi.shape[-2] not in (1, k):
        raise ValueError("Potential must end in (one or all market tokens, count states)")


def _categories(base, n, distress, log):
    industries = base[..., :n, :]
    # Directly sum each category to retain small complement probabilities.
    good = industries[..., distress:].sum(-1)
    bad = industries[..., :distress].sum(-1)
    if log:
        return _log_mass(good), _log_mass(bad)
    return good, bad


def _advance(total, good, bad, log):
    stay = total + good if log else total * good
    move = total + bad if log else total * bad
    carry = _logadd(stay[..., 1:], move[..., :-1]) if log else stay[..., 1:] + move[..., :-1]
    return torch.cat((stay[..., :1], carry, move[..., -1:]), dim=-1)


def _counts(good, bad, log, reverse=False):
    current = torch.full_like(good[..., :1], 0. if log else 1.)
    prefixes = [current]
    indices = range(good.shape[-1] - 1, -1, -1) if reverse else range(good.shape[-1])
    for j in indices:
        current = _advance(current, good[..., j:j+1], bad[..., j:j+1], log)
        prefixes.append(current)
    return prefixes


def _base_table(base, count, n, log):
    market = base[..., n, :]
    if log:
        return _log_mass(market)[..., None] + count[..., None, :]
    return market[..., None] * count[..., None, :]


def _normalizer(count, base, phi, n, fast, all_market=False):
    # For a count-only tilt the unfixed market marginal sums to one.
    table = (_base_table(base, count, n, not fast) if phi.shape[-2] != 1 or all_market
             else count[..., None, :])
    if not fast:
        tilted = table + phi
        logz = torch.logsumexp(tilted, dim=(-2, -1))
        return tilted - logz[..., None, None], logz
    shift = phi.amax(dim=(-2, -1), keepdim=True)
    tilted = table * (phi - shift).exp()
    scaled_sum = tilted.sum(dim=(-2, -1), keepdim=True)
    return tilted / scaled_sum, scaled_sum[..., 0, 0].log() + shift[..., 0, 0]


def joint_table(base, phi, n_industries=12, distress=2, *, fast=False):
    """Return exact probabilities P(M=m,C=c) and log Z.

    base ends in (coordinates, tokens). phi ends in (tokens or 1, n+1);
    both leading shapes broadcast. The fast recurrence is for moderate,
    finite potentials, such as the model's bounded tanh contrasts.
    """
    _shape(base, phi, n_industries, distress)
    good, bad = _categories(base, n_industries, distress, not fast)
    total = _counts(good, bad, not fast)[-1]
    measure, logz = _normalizer(total, base, phi, n_industries, fast, all_market=True)
    return (measure if fast else measure.exp()), logz


def potential_expectation(q, phi, n_industries=12, distress=2, *, fast=False):
    """E_q[phi(M,C)] for the product law of the true forward posterior."""
    _shape(q, phi, n_industries, distress)
    good, bad = _categories(q, n_industries, distress, not fast)
    count = _counts(good, bad, not fast)[-1]
    law = count[..., None, :] if phi.shape[-2] == 1 else _base_table(q, count, n_industries, not fast)
    if fast:
        return (law * phi).sum(dim=(-2, -1))
    # Preserve support in log space even when positive mass underflows in exp.
    forbidden = (torch.isfinite(law) & torch.isneginf(phi)).any(dim=(-2, -1))
    finite_potential = torch.where(torch.isfinite(phi), phi, 0.)
    value = (law.exp() * finite_potential).sum(dim=(-2, -1))
    return value.masked_fill(forbidden, -torch.inf)


def coupled_kl(q, base, phi, n_industries=12, distress=2, *, fast=False):
    """Exact joint KL(q || K_phi), summed over the coordinates of each row."""
    _shape(base, phi, n_industries, distress)
    good, bad = _categories(base, n_industries, distress, not fast)
    total = _counts(good, bad, not fast)[-1]
    _, logz = _normalizer(total, base, phi, n_industries, fast)
    safe_base = torch.where(q > 0., base, 1.)
    safe_q = torch.where(q > 0., q, 1.)
    independent_kl = (q * (safe_q.log() - safe_base.log())).sum(dim=(-2, -1))
    return independent_kl + logz - potential_expectation(q, phi, n_industries, distress, fast=fast)


def _draw(probs, generator):
    cdf = probs.cumsum(dim=-1)
    # Scale by the actually accumulated mass to avoid rounding to a zero final cell.
    u = torch.rand(cdf.shape[:-1] + (1,), device=cdf.device, dtype=cdf.dtype, generator=generator)
    return (u * cdf[..., -1:] >= cdf[..., :-1]).sum(dim=-1)


def _take(values, at):
    return values.gather(-1, at[..., None].clamp(0, values.shape[-1]-1))[..., 0]


@torch.no_grad()
def sample_coupled(base, phi, generator=None, n_industries=12, distress=2, *, fast=False):
    """Sample the exact tilted reverse law by market/count and category backtracking."""
    _shape(base, phi, n_industries, distress)
    n = n_industries
    good, bad = _categories(base, n, distress, not fast)
    suffix = _counts(good, bad, not fast, reverse=True)
    measure, _ = _normalizer(suffix[-1], base, phi, n, fast)
    chosen = _draw((measure if fast else measure.exp()).flatten(-2), generator)
    remaining = chosen % (n + 1)
    market = (_draw(base[..., n, :].expand(chosen.shape + (base.shape[-1],)), generator)
              if phi.shape[-2] == 1 else chosen // (n + 1))
    if remaining.shape != base.shape[:-2]:
        base = base.expand(remaining.shape + base.shape[-2:])
        suffix = [law.expand(remaining.shape + law.shape[-1:]) for law in suffix]
    uniforms = torch.rand(remaining.shape + (n,), device=base.device, dtype=base.dtype, generator=generator)
    distress_path = []
    for j in range(n):
        rest = suffix[n-j-1]
        if fast:
            stay = good[..., j] * _take(rest, remaining)
            stay = torch.where(remaining <= n-j-1, stay, 0.)
            move = bad[..., j] * _take(rest, remaining-1)
            move = torch.where(remaining > 0, move, 0.)
            selected = uniforms[..., j] * (move + stay) < move
        else:
            stay = good[..., j] + _take(rest, remaining)
            stay = torch.where(remaining <= n-j-1, stay, -torch.inf)
            move = bad[..., j] + _take(rest, remaining-1)
            move = torch.where(remaining > 0, move, -torch.inf)
            selected = uniforms[..., j] < torch.sigmoid(move - stay)
        remaining = remaining - selected.to(remaining.dtype)
        distress_path.append(selected)
    flags = torch.stack(distress_path, dim=-1)
    low = torch.arange(base.shape[-1], device=base.device) < distress
    unrestricted = torch.ones_like(base[..., n+1:, :], dtype=torch.bool)
    allowed = torch.cat((flags[..., None] == low, unrestricted), dim=-2)
    coord_probs = torch.cat((base[..., :n, :], base[..., n+1:, :]), dim=-2)
    draws = _draw(coord_probs * allowed, generator)
    return torch.cat((draws[..., :n], market[..., None], draws[..., n:]), dim=-1)


@torch.no_grad()
def coupled_marginals(base, phi, n_industries=12, distress=2, *, fast=False):
    """Exact one-coordinate marginals via forward and soft-tilted backward DP."""
    _shape(base, phi, n_industries, distress)
    n = n_industries
    good, bad = _categories(base, n, distress, not fast)
    prefixes = _counts(good, bad, not fast)
    table, _ = _normalizer(prefixes[-1], base, phi, n, fast, all_market=True)
    market = table.sum(dim=-1) if fast else torch.logsumexp(table, dim=-1).exp()
    marginals = []
    if fast:
        shift = phi.amax(dim=(-2, -1), keepdim=True)
        tilt = (base[..., n, :, None] * (phi-shift).exp()).sum(dim=-2)
        for j in range(n-1, -1, -1):
            good_tilt = (prefixes[j] * tilt[..., :-1]).sum(-1)
            bad_tilt = (prefixes[j] * tilt[..., 1:]).sum(-1)
            merged = torch.cat((base[..., j, :distress] * bad_tilt[..., None],
                                base[..., j, distress:] * good_tilt[..., None]), dim=-1)
            marginals.append(merged / merged.sum(-1, keepdim=True))
            tilt = tilt[..., :-1]*good[..., j:j+1] + tilt[..., 1:]*bad[..., j:j+1]
    else:
        tilt = torch.logsumexp(_log_mass(base[..., n, :, None]) + phi, dim=-2)
        for j in range(n-1, -1, -1):
            good_tilt = torch.logsumexp(prefixes[j] + tilt[..., :-1], dim=-1)
            bad_tilt = torch.logsumexp(prefixes[j] + tilt[..., 1:], dim=-1)
            combined = torch.cat((_log_mass(base[..., j, :distress]) + bad_tilt[..., None],
                                  _log_mass(base[..., j, distress:]) + good_tilt[..., None]), dim=-1)
            marginals.append(torch.softmax(combined, dim=-1))
            tilt = _logadd(tilt[..., :-1] + good[..., j:j+1], tilt[..., 1:] + bad[..., j:j+1])
    sectors = torch.stack(marginals[::-1], dim=-2)
    extras = base[..., n+1:, :]
    return torch.cat((sectors, market[..., None, :], extras.expand(sectors.shape[:-2] + extras.shape[-2:])), dim=-2)

