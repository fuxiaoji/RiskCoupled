"""CoDD-inspired static HMM factor for a categorical diffusion reverse law.

The reverse kernel is proportional to the product D3PM reverse law times
a two-regime HMM prior on coordinate-ordered tokens. Normalization and
generation are exact. The training correction estimates the expectation
of log prior with draws from the true forward posterior.
"""
from __future__ import annotations

import torch
from torch import nn

from coupling5 import _draw


class StaticHMM(nn.Module):
    def __init__(self, n_industries=12, d=16, k=7, states=2, distress=2):
        super().__init__()
        if not (0 < n_industries < d and 0 < distress < k and states > 1):
            raise ValueError("Expected industries, market, and at least two hidden states")
        self.n = n_industries
        self.d = d
        self.k = k
        self.distress = distress
        self.init_logits = nn.Parameter(torch.zeros(states))
        # A persistent but overlapping initial regime prior. Emissions are
        # slightly asymmetric so the regime states can learn different roles.
        self.trans_logits = nn.Parameter(torch.eye(states) * 1.5)
        self.emit_logits = nn.Parameter(torch.randn(d, states, k) * .02)

    def _law(self):
        init = self.init_logits.softmax(dim=-1)
        transition = self.trans_logits.softmax(dim=-1)
        emission = self.emit_logits.softmax(dim=-1) * self.k
        return init, transition, emission

    @staticmethod
    def _scan(weights, init, transition):
        """Scaled forward likelihood for weights [..., coordinate, regime]."""
        current = init
        normalization = weights.new_zeros(weights.shape[:-2])
        for j, weight in enumerate(weights.unbind(dim=-2)):
            if j:
                current = current @ transition
            current = current * weight
            scale = current.sum(dim=-1)
            normalization = normalization + scale.log()
            current = current / scale[..., None]
        return normalization

    @staticmethod
    def _future(weights, transition):
        """Backward factors for dates strictly after the current coordinate."""
        current = torch.ones_like(weights[..., -1, :])
        rest = [current]
        for weight in reversed(weights[..., 1:, :].unbind(dim=-2)):
            current = (current * weight) @ transition.T
            current = current / current.sum(-1, keepdim=True)
            rest.append(current)
        return torch.stack(rest[::-1], dim=-2)

    def _local_weight(self, base, emission):
        return base[..., None, :] * emission

    def _obs_weight(self, observations, emission):
        pos = torch.arange(self.d, device=observations.device)
        return emission.transpose(-1, -2)[pos, observations]

    def log_weight(self, observations):
        """Log HMM factor, centered by D*log(K); observations end in D."""
        init, transition, emission = self._law()
        weights = self._obs_weight(observations, emission)
        return self._scan(weights, init, transition)

    def log_normalizer(self, base):
        init, transition, emission = self._law()
        weights = self._local_weight(base, emission).sum(-1)
        return self._scan(weights, init, transition)

    def target_correction(self, q, base, gen=None, draws=4):
        """log Z − E_q log HMM factor, with exact Z and unbiased MC expectation."""
        if draws < 1:
            raise ValueError("Need at least one forward-posterior draw")
        init, transition, emission = self._law()
        weight = self._local_weight(base, emission).sum(-1)
        z = self._scan(weight, init, transition)
        with torch.no_grad():
            tokens = _draw(q.unsqueeze(-3).expand(q.shape[:-2] + (draws,) + q.shape[-2:]), gen)
        values = self._obs_weight(tokens, emission)
        return z - self._scan(values, init, transition).mean(-1)

    @torch.no_grad()
    def table(self, base):
        """Exact market/count table under the full tilted joint transition."""
        init, transition, emission = self._law()
        local = self._local_weight(base, emission)
        weighted = local.sum(-1)
        # At entry alpha[..., h, c] describes the next regime and accumulated count.
        lead = base.shape[:-2]
        alpha = init.expand(lead + init.shape)[..., None]
        for j in range(self.n):
            low = local[..., j, :, :self.distress].sum(-1, keepdim=True)
            high = local[..., j, :, self.distress:].sum(-1, keepdim=True)
            stay, move = alpha * high, alpha * low
            alpha = torch.cat((stay[..., :1], stay[..., 1:]+move[..., :-1], move[..., -1:]), dim=-1)
            alpha = (alpha.transpose(-1,-2) @ transition).transpose(-1,-2)
            alpha = alpha / alpha.sum(dim=(-2,-1), keepdim=True)
        future = self._future(weighted[..., self.n:, :], transition)[..., 0, :]
        here = local[..., self.n, :, :] * future[..., None]
        joint = here.transpose(-1,-2) @ alpha
        return joint / joint.sum(dim=(-2,-1), keepdim=True)

    @torch.no_grad()
    def marginals(self, base):
        init, transition, emission = self._law()
        local = self._local_weight(base, emission)
        weighted = local.sum(-1)
        future = self._future(weighted, transition)
        current, results = init, []
        for j in range(self.d):
            middle = current * future[..., j, :]
            p = (middle[..., None] * local[..., j, :, :]).sum(-2)
            results.append(p / p.sum(-1, keepdim=True))
            current = (current * weighted[..., j, :]) @ transition
            current = current / current.sum(-1, keepdim=True)
        return torch.stack(results, dim=-2)

    @torch.no_grad()
    def sample(self, base, gen=None):
        init, transition, emission = self._law()
        local = self._local_weight(base, emission)
        weighted = local.sum(-1)
        factors = self._future(weighted, transition) * weighted
        regime = _draw(factors[..., 0, :] * init, gen)
        regimes = [regime]
        for j in range(1, self.d):
            regime = _draw(factors[..., j, :] * transition[regime], gen)
            regimes.append(regime)
        regimes = torch.stack(regimes, dim=-1)
        selected = local.gather(-2, regimes[..., None, None].expand(regimes.shape + (1, self.k)))[..., 0, :]
        return _draw(selected, gen)

