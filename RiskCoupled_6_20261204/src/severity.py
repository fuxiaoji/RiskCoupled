"""Conditional categorical severity. All paths preserve the supplied distress vector."""
import torch
from torch import nn

from rc3kernel import draw


def class_mask(flags):
    return flags[..., None] == (torch.arange(7, device=flags.device) < 2)


def within_class(logits, flags):
    return logits.masked_fill(~class_mask(flags)[:, None], -torch.inf).log_softmax(-1)


def severity_logprob(logits, weights, labels):
    index = labels[:, None, :, None].expand(-1, logits.shape[1], -1, 1)
    return (weights + logits.gather(-1, index).squeeze(-1).sum(-1)).logsumexp(-1)


def sample_severity(logits, weights, generator):
    mode = draw(weights.exp(), generator)
    return draw(logits[torch.arange(len(mode), device=mode.device), mode].exp(), generator)


class SeverityHead(nn.Module):
    def __init__(self, features, kind):
        super().__init__()
        self.kind = kind
        self.n_modes = {'legacy': 1, 'uniform': 1, 'empirical': 1, 'temp': 1,
                        'product': 1, 'direct': 1, 'factor': 3, 'modes': 4}[kind]
        if kind == 'temp':
            self.temperature = nn.Parameter(torch.zeros(2))
            self.intercept = nn.Parameter(torch.zeros(7))
        elif kind in ('product', 'direct', 'factor', 'modes'):
            self.asset = nn.Embedding(129, 12)
            self.market = nn.Embedding(7, 8)
            self.encode = nn.Sequential(nn.Linear(features + 13, 32), nn.SiLU(), nn.Linear(32, 24))
            self.global_in = nn.Linear(24 * 2 + 8 + 1, 24)
            self.local = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
            self.readout = nn.Linear(24, 7)
            self.anchor = nn.Parameter(torch.zeros(2) - 1.7)
            self.gate = nn.Linear(24, self.n_modes)
            if kind == 'factor':
                self.loading = nn.Linear(24, 1)
                self.register_buffer('factor_score', torch.tensor([-1.5, 0.0, 1.5]))
                self.register_buffer('direction', torch.tensor([-1., 1., -1., -.5, 0., .5, 1.]))
            if kind == 'modes':
                self.loading = nn.Linear(24, 14)
                self.mode = nn.Parameter(torch.randn(self.n_modes, 2) * .22)

    def forward(self, history, ids, market, flags, reference, empirical=None):
        b, d = flags.shape
        empty_gate = reference.new_zeros(b, 1)
        if self.kind in ('legacy', 'uniform', 'empirical'):
            if self.kind == 'empirical':
                logits = empirical[market].expand_as(reference)
            elif self.kind == 'legacy':
                logits = reference
            else:
                logits = torch.zeros_like(reference)
            return within_class(logits[:, None], flags), empty_gate
        if self.kind == 'temp':
            scale = self.temperature.mul(.8).exp().repeat_interleave(self.temperature.new_tensor([2, 5], dtype=torch.long))
            return within_class((scale * reference + self.intercept)[:, None], flags), empty_gate
        indicator = flags[..., None].to(history.dtype)
        code = self.asset(ids)[None].expand(b, -1, -1)
        emb = self.encode(torch.cat((history, code, indicator), -1))
        breadth = indicator.mean(1)
        pooled = torch.cat((emb.mean(1), (emb * indicator).mean(1), self.market(market), breadth), -1)
        context = self.global_in(pooled).tanh()
        hidden = self.local(torch.cat((emb, context[:, None].expand(-1, d, -1)), -1))
        logits = self.readout(hidden)
        if self.kind != 'direct':
            scale = self.anchor.sigmoid().repeat_interleave(self.anchor.new_tensor([2, 5], dtype=torch.long))
            logits = logits + scale * reference
        logits = logits[:, None]
        if self.kind == 'factor':
            loading = .75 * self.loading(hidden).tanh()
            logits = logits + loading[:, None] * self.factor_score[None, :, None, None] * self.direction
        if self.kind == 'modes':
            loading = self.loading(hidden).reshape(b, d, 7, 2)
            logits = logits + torch.einsum('bdkr,zr->bzdk', loading, self.mode)
        return within_class(logits, flags), self.gate(context).log_softmax(-1)


def empirical_grades(labels):
    """Smoothed empirical class bands by asset and realized market band."""
    n = labels.shape[1] - 1
    counts = torch.nn.functional.one_hot(labels[:, :-1], 7).float()
    pooled = counts.mean(0) * 30 + 1
    return torch.stack([(counts[labels[:, -1] == m].sum(0) + pooled).log() for m in range(7)]).reshape(7, n, 7)
