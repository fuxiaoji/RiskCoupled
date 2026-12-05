"""Market-conditioned asset composition in a seven-bin reverse diffusion."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from cardinality import count_mass, count_tree, draw, emit, log_joint, log_probability, variational_kl

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent / 'RiskDiffLM_Paper_20261203'
FROZEN = PARENT / 'revision_final'
# Reuse the exact forward chain and the frozen feature/backbone implementation.
sys.dont_write_bytecode = True
sys.path.insert(0, str(FROZEN / 'src'))
from paper_models import PaperBridge, bridge_components, GRIDS

K = 7
T = 12


class AssetBackbone(nn.Module):
    """Shared seven-lag encoder and keyed embeddings for nested stock panels."""

    def __init__(self):
        super().__init__()
        self.lag = nn.Sequential(nn.Linear(14, 48), nn.GELU(), nn.Linear(48, 48))
        self.asset = nn.Embedding(129, 48)
        self.token = nn.Embedding(K, 48)
        self.clock = nn.Sequential(nn.Linear(2, 48), nn.SiLU(), nn.Linear(48, 48))
        layer = nn.TransformerEncoderLayer(48, 4, 96, .05, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.attention = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(48)
        self.head = nn.Linear(48, K)

    def history(self, inputs, ids):
        return self.lag(inputs) + self.asset(ids)

    def hidden(self, ctx, state, s, t):
        time = torch.stack((t / T, (t - s) / T), -1)
        return self.norm(self.attention(ctx + self.token(state) + self.clock(time)[:, None]))


class RiskComposition(nn.Module):
    def __init__(self, name, size=12, layout='industry', rank=4):
        super().__init__()
        if name not in ('coupled', 'context_control', 'composition'):
            raise ValueError(name)
        self.name = name
        self.size = size
        self.layout = layout
        self.smooth = True
        template = PaperBridge('market_count')
        self.register_buffer('q', template.model.q)
        self.register_buffer('cumul', template.model.cumul)
        self.register_buffer('jumps', template.jumps)
        if layout == 'industry':
            self.net = template.model.net
            self.head = template.token
            self.span = template.span
            self.potential_head = template.extra
        else:
            self.net = AssetBackbone()
            self.potential_head = nn.Linear(48, K * 9)
            nn.init.zeros_(self.potential_head.weight)
            nn.init.zeros_(self.potential_head.bias)
        if name != 'coupled':
            self.loading = nn.Linear(48, rank * K)
            self.market = nn.Embedding(K, rank)
            nn.init.zeros_(self.loading.weight)
            nn.init.zeros_(self.loading.bias)

    def history(self, inputs, ids=None):
        if self.layout == 'industry':
            return self.net.encode_history(inputs)
        return self.net.history(inputs, ids)

    def readout(self, ctx, state, s, t):
        n = state.shape[-1] - 1
        if self.layout == 'industry':
            hidden = self.net.forward_from_ctx(ctx + self.span(t-s)[:, None], state, t.float()/T)
            logits = self.head(hidden).float()
            table = self.potential_head(hidden.mean(1)).float().reshape(-1, K, n+1)
        else:
            hidden = self.net.hidden(ctx, state, s, t)
            logits = self.net.head(hidden).float()
            # Shared knots indexed by fractional distress, so trainable capacity
            # stays constant as the stock set changes.
            knots = self.potential_head(hidden.mean(1)).float().reshape(-1, K, 9)
            table = F.interpolate(knots, size=n+1, mode='linear', align_corners=True)
        noisy_market = state[:, -1]
        gate = .65 * F.one_hot(noisy_market, K).float() + .35 / K
        count = (gate[..., None] * table).sum(1, keepdim=True)
        count = 4 * torch.tanh((count-count.mean(-1, keepdim=True))/4)
        centered = table - table.mean(1, keepdim=True)
        centered = centered - centered.mean(2, keepdim=True)
        interaction = 2 * torch.tanh(centered/2)
        interaction = interaction - interaction.mean(1, keepdim=True)
        phi = count + interaction - interaction.mean(2, keepdim=True)
        if self.name == 'coupled':
            return logits, phi, None
        loading = self.loading(hidden[:, :n]).float().reshape(len(state), n, -1, K)
        return logits, phi, (loading, noisy_market)

    def clean(self, logits):
        # A common finite bound controls round-off on extreme count cells.
        if self.smooth:
            return logits.clamp(-8, 8).softmax(-1) * .9995 + .0005 / K
        return logits.softmax(-1)

    def industry_law(self, logits, adapter, market, bridge):
        if adapter is None:
            clean = self.clean(logits[:, :-1])
            if market.ndim == 2:
                clean = clean[:, None].expand(-1, market.shape[1], -1, -1)
        else:
            loading, noisy_market = adapter
            select = market if self.name == 'composition' else noisy_market
            embedding = self.market(select)
            if market.ndim == 1:
                delta = (loading * embedding[:, None, :, None]).sum(-2)
                clean = self.clean(logits[:, :-1] + 3 * torch.tanh(delta/3))
            elif self.name == 'composition':
                delta = torch.einsum('bnrk,bmr->bmnk', loading, embedding)
                clean = self.clean(logits[:, None, :-1] + 3 * torch.tanh(delta/3))
            else:
                delta = (loading * embedding[:, None, :, None]).sum(-2)
                clean = self.clean(logits[:, :-1] + 3 * torch.tanh(delta/3))
                clean = clean[:, None].expand(-1, market.shape[1], -1, -1)
        if bridge is None:
            return clean
        industry_bridge = bridge[:, :-1]
        if clean.ndim == 4:
            industry_bridge = industry_bridge[:, None]
        return (clean[..., None] * industry_bridge).sum(-2)

    def loss(self, inputs, y, gen, ids=None):
        batch = len(y)
        n = y.shape[-1]-1
        device = y.device
        span = (1 << torch.randint(3, (batch,), device=device, generator=gen))
        s = torch.randint(T, (batch,), device=device, generator=gen) // span * span
        t = s + span
        state = draw(self.cumul[t][torch.arange(batch, device=device)[:, None], y], gen)
        logits, phi, adapter = self.readout(self.history(inputs, ids), state, s, t)
        bridge = bridge_components(self.cumul, self.jumps, state, s, t)
        q = bridge.gather(2, y[..., None, None].expand(-1, -1, 1, K)).squeeze(2)
        clean = self.clean(logits)
        base = (clean[..., None] * bridge).sum(-2)
        a = None
        if adapter is not None:
            markets = torch.arange(K, device=device).expand(batch, -1)
            a = self.industry_law(logits, adapter, markets, bridge)
        kl = variational_kl(q, base, phi, a)
        aux = -log_probability(clean, y).mean(-1)
        return ((T / span) * kl / (n+1) + .01 * aux).mean()

    def terminal(self, inputs, n_paths, steps, gen, ids=None, tree=True):
        ctx = self.history(inputs, ids).repeat_interleave(n_paths, 0)
        d = self.size + 1 if self.layout == 'industry' else inputs.shape[1]
        state = torch.randint(K, (len(ctx), d), device=ctx.device, generator=gen)
        grid = GRIDS[steps]
        for t, s in zip(grid, grid[1:]):
            time = torch.full_like(state[:, 0], t)
            stop = torch.full_like(time, s)
            logits, phi, adapter = self.readout(ctx, state, stop, time)
            base = self.clean(logits)
            bridge = None
            if s:
                bridge = bridge_components(self.cumul, self.jumps, state, stop, time)
                base = (base[..., None] * bridge).sum(-2)
            if not tree:
                # The frozen serial recurrence/sampler is the matched timing control.
                from coupling5 import joint_table, sample_coupled
                if s == 0:
                    j, _ = joint_table(base, phi, n_industries=d-1, fast=True)
                    return j, logits, adapter, base, phi
                state = sample_coupled(base, phi, gen, n_industries=d-1, fast=True)
                continue
            if s == 0 and d > 33:
                log_j, _, levels = log_joint(base, phi, precise=True)
                return log_j.exp(), logits, adapter, base, levels
            j, _, levels = log_joint(base, phi)
            if s == 0:
                return j, logits, adapter, base, levels
            chosen = draw(j.flatten(-2), gen)
            market, count = chosen // d, chosen % d
            if adapter is None:
                law = base[:, :-1]
            else:
                law = self.industry_law(logits, adapter, market, bridge)
                levels = count_tree(law)
            state = torch.cat((emit(law, levels, count, gen), market[:, None]), -1)
        raise ValueError('Grid must end at the clean state.')

    def from_cell(self, logits, adapter, base, market, count, gen, levels=None):
        law = base[:, :-1] if adapter is None else self.industry_law(logits, adapter, market, None)
        return emit(law, count_tree(law) if levels is None or adapter is not None else levels, count, gen)

