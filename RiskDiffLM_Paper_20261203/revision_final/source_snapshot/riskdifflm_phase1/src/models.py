"""Genuine implementations of the 5 neural models for RiskDiffLM Phase 1.

Models (all sharing identical causal history H_t and matched ~120k parameter budget):
1. MDLMModel: Genuine continuous-time Masked Diffusion Language Model (Sahoo et al., 2024)
   with SUBS parameterization and exact continuous-time NELBO loss.
2. D3PMModel: Genuine non-absorbing Discrete Denoising Diffusion Probabilistic Model
   (Austin et al., 2021) with uniform Markov transition matrix Q_t on {0,1,2} (NO mask token)
   and hybrid VLB + lambda * CE loss.
3. ARTransformerModel: Fixed-order causal Autoregressive Transformer.
4. RandomOrderARModel: Order-agnostic Autoregressive Model (AO-ARM / ARDM) trained with
   uniform random permutations and exact AO-ARM ELBO.
5. DirectJointClassifier: Small-scale direct 3^D-way joint distribution MLP (D=5 only).

Includes exact finite-space Markov propagation and order-DAG probability engines for D=5
(zero Monte Carlo variance) as well as scalable sampling & conditional inference for D=12.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_STATES = 3
MASK_ID = 3  # used ONLY by MDLM and RandomOrderAR (NOT by non-absorbing D3PM)
BOS_ID = 3   # used ONLY by ARTransformer


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) float in [0, 1]
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class SharedRiskTransformer(nn.Module):
    """Shared Transformer backbone conditioned on history H_t via 2 context prefix tokens."""

    def __init__(
        self,
        n_features: int,
        n_industries: int,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 128,
        dropout: float = 0.1,
        use_time: bool = False,
        causal_target: bool = False,
    ):
        super().__init__()
        self.n_features = n_features
        self.n_industries = n_industries
        self.d_model = d_model
        self.use_time = use_time
        self.causal_target = causal_target
        self.n_ctx = 2

        self.hist_proj = nn.Sequential(
            nn.Linear(n_features, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, self.n_ctx * d_model),
        )
        self.ctx_pos = nn.Parameter(torch.randn(1, self.n_ctx, d_model) * 0.02)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.ind_emb = nn.Embedding(n_industries, d_model)
        self.time_emb = SinusoidalTimeEmb(d_model) if use_time else None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, NUM_STATES)

        if causal_target:
            L = self.n_ctx + n_industries
            # Context tokens attend to context tokens; target token i attends to all context
            # tokens and target tokens <= i.
            mask = torch.zeros(L, L, dtype=torch.bool)
            # Context cannot attend to targets
            mask[: self.n_ctx, self.n_ctx :] = True
            # Target causal upper triangle
            triu = torch.triu(torch.ones(n_industries, n_industries, dtype=torch.bool), diagonal=1)
            mask[self.n_ctx :, self.n_ctx :] = triu
            self.register_buffer("attn_mask", mask)
        else:
            self.register_buffer("attn_mask", None)

    def encode_history(self, H: torch.Tensor) -> torch.Tensor:
        B = H.shape[0]
        return self.hist_proj(H).view(B, self.n_ctx, self.d_model) + self.ctx_pos

    def forward_from_ctx(
        self,
        ctx: torch.Tensor,
        x_tok: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        max_chunk: int = 16384,
    ) -> torch.Tensor:
        # ctx: (B, n_ctx, d_model), x_tok: (B, D) long
        B, D = x_tok.shape
        if B > max_chunk:
            outs = []
            for s in range(0, B, max_chunk):
                e = min(B, s + max_chunk)
                ts = t[s:e] if t is not None else None
                outs.append(self.forward_from_ctx(ctx[s:e], x_tok[s:e], ts, max_chunk=max_chunk))
            return torch.cat(outs, dim=0)
        pos_ids = torch.arange(D, device=x_tok.device).unsqueeze(0)
        tgt = self.tok_emb(x_tok) + self.ind_emb(pos_ids)
        if self.use_time:
            assert t is not None
            te = self.time_emb(t).unsqueeze(1)
            tgt = tgt + te
            ctx = ctx + te
        seq = torch.cat([ctx, tgt], dim=1)
        out = self.encoder(seq, mask=self.attn_mask)
        tgt_out = self.norm_out(out[:, self.n_ctx :, :])
        return self.head(tgt_out)  # (B, D, 3)

    def forward(
        self,
        H: torch.Tensor,
        x_tok: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx = self.encode_history(H)
        return self.forward_from_ctx(ctx, x_tok, t)


# =============================================================================
# 1. Genuine Continuous-Time MDLM (Sahoo et al., 2024)
# =============================================================================
class MDLMModel(nn.Module):
    """Real Masked Diffusion Language Model (SUBS parameterization, log-linear schedule)."""

    def __init__(self, n_features: int, n_industries: int, d_model: int = 64, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.n_industries = n_industries
        self.eps = 1e-3
        self.backbone = SharedRiskTransformer(
            n_features=n_features,
            n_industries=n_industries,
            vocab_size=NUM_STATES + 1,  # 0, 1, 2, MASK=3
            d_model=d_model,
            n_heads=4,
            n_layers=n_layers,
            d_ff=d_model * 2,
            dropout=dropout,
            use_time=True,
            causal_target=False,
        )

    def subs_log_probs(self, H: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """SUBS parameterization: clean-state log-probs on masked coords, carry-over on unmasked."""
        logits = self.backbone(H, x_t, t)  # (B, D, 3)
        return self._apply_subs(logits, x_t)

    def subs_log_probs_from_ctx(self, ctx: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        logits = self.backbone.forward_from_ctx(ctx, x_t, t)
        return self._apply_subs(logits, x_t)

    @staticmethod
    def _apply_subs(logits: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        unmasked = x_t != MASK_ID
        if unmasked.any():
            safe_x = x_t.clamp(0, NUM_STATES - 1)
            oh = F.one_hot(safe_x, num_classes=NUM_STATES).to(log_p.dtype)
            carry_log_p = torch.where(oh > 0.5, torch.zeros_like(log_p), torch.full_like(log_p, -1e9))
            log_p = torch.where(unmasked.unsqueeze(-1), carry_log_p, log_p)
        return log_p

    def loss(self, H: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """Exact continuous-time MDLM NELBO with low-discrepancy stratified t."""
        B, D = x0.shape
        device = x0.device
        # Low-discrepancy stratified sampling of t in [eps, 1]
        u = (torch.arange(B, device=device, dtype=torch.float32) + torch.rand(B, device=device)) / B
        t = self.eps + (1.0 - self.eps) * u  # (B,)
        # Forward masking: prob(MASK) = 1 - alpha_t = t
        mask = torch.rand(B, D, device=device) < t[:, None]
        x_t = torch.where(mask, torch.full_like(x0, MASK_ID), x0)

        log_p = self.subs_log_probs(H, x_t, t)  # (B, D, 3)
        nll_tok = -log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)  # (B, D)
        # Continuous-time weight: -alpha'(t)/(1 - alpha(t)) = 1/t
        weighted = (nll_tok * mask.float()).sum(dim=-1) / t
        return weighted.mean()

    @torch.no_grad()
    def nelbo_estimate(self, H: torch.Tensor, x0: torch.Tensor, n_mc: int = 32, seed: int = 0) -> np.ndarray:
        """Per-sample Monte Carlo estimate of continuous-time MDLM NELBO (exact upper bound on NLL)."""
        B, D = x0.shape
        device = x0.device
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        ctx = self.backbone.encode_history(H)
        total = torch.zeros(B, device=device, dtype=torch.float64)
        for m in range(n_mc):
            t = self.eps + (1.0 - self.eps) * ((m + torch.rand(B, device=device, generator=g)) / n_mc)
            mask = torch.rand(B, D, device=device, generator=g) < t[:, None]
            x_t = torch.where(mask, torch.full_like(x0, MASK_ID), x0)
            log_p = self.subs_log_probs_from_ctx(ctx, x_t, t)
            nll_tok = -log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            total += ((nll_tok * mask.float()).sum(dim=-1) / t).double()
        return (total / n_mc).cpu().numpy()

    @torch.no_grad()
    def sample_ancestral(
        self,
        H: torch.Tensor,
        n_steps: int = 20,
        n_samples: int = 1,
        clamp_mask: Optional[torch.Tensor] = None,
        clamp_vals: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Ancestral reverse MDLM sampling (supports arbitrary clamped conditioning)."""
        B = H.shape[0]
        D = self.n_industries
        device = H.device
        ctx = self.backbone.encode_history(H)
        if n_samples > 1:
            ctx = ctx.repeat_interleave(n_samples, dim=0)
            if clamp_mask is not None:
                clamp_mask = clamp_mask.repeat_interleave(n_samples, dim=0)
                clamp_vals = clamp_vals.repeat_interleave(n_samples, dim=0)
        BN = ctx.shape[0]
        x = torch.full((BN, D), MASK_ID, dtype=torch.long, device=device)
        if clamp_mask is not None and clamp_vals is not None:
            x = torch.where(clamp_mask, clamp_vals, x)

        for step in range(n_steps, 0, -1):
            t_val = step / n_steps
            s_val = (step - 1) / n_steps
            t_tensor = torch.full((BN,), t_val, device=device, dtype=torch.float32)
            probs = self.subs_log_probs_from_ctx(ctx, x, t_tensor).exp()  # (BN, D, 3)
            p_unmask = (t_val - s_val) / t_val  # = 1/step
            is_masked = x == MASK_ID
            if step == 1:
                unmask_now = is_masked
            else:
                unmask_now = is_masked & (torch.rand(BN, D, device=device, generator=generator) < p_unmask)
            if unmask_now.any():
                # Categorical sample from probs
                cdf = probs.cumsum(dim=-1)
                u = torch.rand(BN, D, 1, device=device, generator=generator)
                drawn = (u > cdf).sum(dim=-1).clamp(0, NUM_STATES - 1)
                x = torch.where(unmask_now, drawn, x)
            if clamp_mask is not None and clamp_vals is not None:
                x = torch.where(clamp_mask, clamp_vals, x)

        if n_samples > 1:
            return x.view(B, n_samples, D)
        return x


# =============================================================================
# 2. Genuine Non-Absorbing D3PM (Austin et al., 2021)
# =============================================================================
class D3PMModel(nn.Module):
    """Real Non-Absorbing Discrete Diffusion (uniform Markov kernel Q_t on {0,1,2}, NO MASK)."""

    def __init__(
        self,
        n_features: int,
        n_industries: int,
        T: int = 20,
        ce_weight: float = 0.01,
        d_model: int = 64,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_industries = n_industries
        self.T = T
        self.ce_weight = ce_weight

        # Cosine schedule for alpha_bar_t (t = 0..T), alpha_bar_0 = 1, alpha_bar_T = 1e-4
        steps = torch.arange(T + 1, dtype=torch.float64)
        s = 0.008
        f = torch.cos(((steps / T) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alpha_bar = (f / f[0]).clamp(min=1e-4, max=1.0)
        alpha_bar[0] = 1.0
        alpha_bar[-1] = 1e-4
        alpha = alpha_bar[1:] / alpha_bar[:-1]  # length T, index t-1 corresponds to step t
        beta = (1.0 - alpha).clamp(min=1e-5, max=0.999)

        K = NUM_STATES
        eye = torch.eye(K, dtype=torch.float64)
        unif = torch.full((K, K), 1.0 / K, dtype=torch.float64)
        Q = (1.0 - beta[:, None, None]) * eye[None] + beta[:, None, None] * unif[None]  # (T, K, K)
        Q_bar = (1.0 - (1.0 - alpha_bar)[:, None, None]) * eye[None] + (1.0 - alpha_bar)[:, None, None] * unif[None]  # (T+1, K, K)

        self.register_buffer("alpha_bar", alpha_bar.float())
        self.register_buffer("beta", beta.float())
        self.register_buffer("Q", Q.float())          # Q[t-1, i, j] = P(x_t=j | x_{t-1}=i)
        self.register_buffer("Q_bar", Q_bar.float())  # Q_bar[t, i, j] = P(x_t=j | x_0=i)

        self.backbone = SharedRiskTransformer(
            n_features=n_features,
            n_industries=n_industries,
            vocab_size=NUM_STATES,  # STRICTLY {0, 1, 2}, NO MASK TOKEN!
            d_model=d_model,
            n_heads=4,
            n_layers=n_layers,
            d_ff=d_model * 2,
            dropout=dropout,
            use_time=True,
            causal_target=False,
        )

    def q_posterior(self, x_t: torch.Tensor, x0_probs: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """Compute sum_{x0} q(x_{t-1} | x_t, x_0) * x0_probs(x_0) for t_idx in {1..T}.

        x_t: (B, D) long in {0,1,2}
        x0_probs: (B, D, K) float probabilities over x_0
        t_idx: (B,) long in {1..T}
        Returns: (B, D, K) distribution over x_{t-1} (exact p_theta(x_{t-1}|x_t) when t>=2, x0_probs when t==1).
        """
        B, D = x_t.shape
        K = NUM_STATES
        # Q_t[:, x_t]: for each (b, d), row Q[t-1, :, x_t] is P(x_t | x_{t-1}=k)
        Q_t = self.Q[t_idx - 1]  # (B, K, K), entry (i, j) = P(x_t=j | x_{t-1}=i)
        # Gather column x_t: (B, D, K) where last dim is x_{t-1}
        x_t_exp = x_t.unsqueeze(1).expand(B, K, D)  # (B, K, D)
        q_xt_given_xtm1 = Q_t.gather(2, x_t_exp).transpose(1, 2)  # (B, D, K)

        # Q_bar_{t-1}: (B, K, K), entry (x0, x_{t-1}) = P(x_{t-1} | x_0)
        Q_bar_prev = self.Q_bar[t_idx - 1]  # (B, K, K)
        # For each possible x0, unnormalized posterior over x_{t-1}:
        # num[b, d, x0, xtm1] = q_xt_given_xtm1[b, d, xtm1] * Q_bar_prev[b, x0, xtm1]
        num = q_xt_given_xtm1.unsqueeze(2) * Q_bar_prev.unsqueeze(1)  # (B, D, K_x0, K_xtm1)
        denom = num.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        post_given_x0 = num / denom  # (B, D, K_x0, K_xtm1)

        # Marginalize over x0_probs: (B, D, K_x0)
        marg = torch.einsum("bdk,bdkj->bdj", x0_probs, post_given_x0)
        # At t == 1, Q_bar_0 = I, so post_given_x0 collapses to one_hot(x0) automatically!
        # Still clamp & renormalize for numerical cleanliness.
        marg = marg.clamp(min=1e-12)
        return marg / marg.sum(dim=-1, keepdim=True)

    def loss(self, H: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """True Austin et al. (2021) hybrid loss: L_VLB + ce_weight * L_CE."""
        B, D = x0.shape
        device = x0.device
        t_idx = torch.randint(1, self.T + 1, (B,), device=device)  # {1..T}
        # Sample x_t ~ q(x_t | x_0) = Q_bar[t, x_0, :]
        q_bar_t = self.Q_bar[t_idx]  # (B, K, K)
        probs_xt = q_bar_t.gather(1, x0.unsqueeze(-1).expand(B, D, NUM_STATES))  # (B, D, K)
        cdf = probs_xt.cumsum(dim=-1)
        u = torch.rand(B, D, 1, device=device)
        x_t = (u > cdf).sum(dim=-1).clamp(0, NUM_STATES - 1)

        t_norm = t_idx.float() / self.T
        logits = self.backbone(H, x_t, t_norm)  # (B, D, K)
        log_p_x0 = F.log_softmax(logits, dim=-1)
        p_x0 = log_p_x0.exp()

        # Auxiliary cross-entropy L_CE
        l_ce = F.nll_loss(log_p_x0.reshape(-1, NUM_STATES), x0.reshape(-1), reduction="none").view(B, D).sum(dim=-1)

        # True VLB term for step t_idx:
        x0_oh = F.one_hot(x0, num_classes=NUM_STATES).float()
        q_true = self.q_posterior(x_t, x0_oh, t_idx)    # (B, D, K)
        p_pred = self.q_posterior(x_t, p_x0, t_idx)     # (B, D, K)
        kl_t = (q_true * (q_true.clamp(min=1e-12).log() - p_pred.clamp(min=1e-12).log())).sum(dim=-1).sum(dim=-1)
        # At t=1, term is -log p_theta(x_0 | x_1) = l_ce
        vlb_step = torch.where(t_idx == 1, l_ce, kl_t) * float(self.T)

        return (vlb_step + self.ce_weight * l_ce).mean()

    @torch.no_grad()
    def sample_reverse(
        self,
        H: torch.Tensor,
        n_samples: int = 1,
        clamp_mask: Optional[torch.Tensor] = None,
        clamp_vals: Optional[torch.Tensor] = None,
        clamp_mode: str = "noised_replace",  # "clean_clamp" or "noised_replace"
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Reverse Markov sampling for D3PM (supports unconditional, clean_clamp, or noised_replace)."""
        B = H.shape[0]
        D = self.n_industries
        device = H.device
        ctx = self.backbone.encode_history(H)
        if n_samples > 1:
            ctx = ctx.repeat_interleave(n_samples, dim=0)
            if clamp_mask is not None:
                clamp_mask = clamp_mask.repeat_interleave(n_samples, dim=0)
                clamp_vals = clamp_vals.repeat_interleave(n_samples, dim=0)
        BN = ctx.shape[0]
        x = torch.randint(0, NUM_STATES, (BN, D), device=device, generator=generator)

        for step in range(self.T, 0, -1):
            if clamp_mask is not None and clamp_vals is not None:
                if clamp_mode == "clean_clamp":
                    x = torch.where(clamp_mask, clamp_vals, x)
                elif clamp_mode == "noised_replace":
                    # Sample x_t^{(A)} ~ q(x_t^{(A)} | x_0^{(A)})
                    q_bar_t = self.Q_bar[step]  # (K, K)
                    p_obs = q_bar_t[clamp_vals]  # (BN, D, K)
                    u = torch.rand(BN, D, 1, device=device, generator=generator)
                    noised_obs = (u > p_obs.cumsum(dim=-1)).sum(dim=-1).clamp(0, NUM_STATES - 1)
                    x = torch.where(clamp_mask, noised_obs, x)
                else:
                    raise ValueError(f"Unknown clamp_mode: {clamp_mode}")

            t_idx = torch.full((BN,), step, dtype=torch.long, device=device)
            t_norm = torch.full((BN,), step / self.T, dtype=torch.float32, device=device)
            p_x0 = F.softmax(self.backbone.forward_from_ctx(ctx, x, t_norm), dim=-1)
            if step == 1:
                p_prev = p_x0
            else:
                p_prev = self.q_posterior(x, p_x0, t_idx)
            u = torch.rand(BN, D, 1, device=device, generator=generator)
            x = (u > p_prev.cumsum(dim=-1)).sum(dim=-1).clamp(0, NUM_STATES - 1)

        if clamp_mask is not None and clamp_vals is not None:
            x = torch.where(clamp_mask, clamp_vals, x)

        if n_samples > 1:
            return x.view(B, n_samples, D)
        return x


# =============================================================================
# 3. Fixed-Order AR Transformer
# =============================================================================
class ARTransformerModel(nn.Module):
    """Fixed canonical industry order causal AR Transformer."""

    def __init__(self, n_features: int, n_industries: int, d_model: int = 64, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.n_industries = n_industries
        self.backbone = SharedRiskTransformer(
            n_features=n_features,
            n_industries=n_industries,
            vocab_size=NUM_STATES + 1,  # 0, 1, 2, BOS=3
            d_model=d_model,
            n_heads=4,
            n_layers=n_layers,
            d_ff=d_model * 2,
            dropout=dropout,
            use_time=False,
            causal_target=True,
        )

    def forward_logits(self, H: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        B = x0.shape[0]
        bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=x0.device)
        x_in = torch.cat([bos, x0[:, :-1]], dim=1)
        return self.backbone(H, x_in)  # (B, D, 3)

    def loss(self, H: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(H, x0)
        nll = F.cross_entropy(logits.reshape(-1, NUM_STATES), x0.reshape(-1), reduction="none").view(x0.shape)
        return nll.sum(dim=-1).mean()

    @torch.no_grad()
    def exact_nll(self, H: torch.Tensor, x0: torch.Tensor) -> np.ndarray:
        logits = self.forward_logits(H, x0)
        nll = F.cross_entropy(logits.reshape(-1, NUM_STATES), x0.reshape(-1), reduction="none").view(x0.shape)
        return nll.sum(dim=-1).cpu().numpy()

    @torch.no_grad()
    def sample(self, H: torch.Tensor, n_samples: int = 1, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        B = H.shape[0]
        D = self.n_industries
        device = H.device
        ctx = self.backbone.encode_history(H)
        if n_samples > 1:
            ctx = ctx.repeat_interleave(n_samples, dim=0)
        BN = ctx.shape[0]
        x_in = torch.full((BN, D), BOS_ID, dtype=torch.long, device=device)
        out = torch.zeros((BN, D), dtype=torch.long, device=device)
        for pos in range(D):
            logits = self.backbone.forward_from_ctx(ctx, x_in)[:, pos, :]
            probs = F.softmax(logits, dim=-1)
            u = torch.rand(BN, 1, device=device, generator=generator)
            tok = (u > probs.cumsum(dim=-1)).sum(dim=-1).clamp(0, NUM_STATES - 1)
            out[:, pos] = tok
            if pos + 1 < D:
                x_in[:, pos + 1] = tok
        if n_samples > 1:
            return out.view(B, n_samples, D)
        return out


# =============================================================================
# 4. Random-Order AR (AO-ARM / ARDM)
# =============================================================================
class RandomOrderARModel(nn.Module):
    """Order-Agnostic Autoregressive Model (uniform random permutation ELBO, no time input)."""

    def __init__(self, n_features: int, n_industries: int, d_model: int = 64, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.n_industries = n_industries
        self.backbone = SharedRiskTransformer(
            n_features=n_features,
            n_industries=n_industries,
            vocab_size=NUM_STATES + 1,  # 0, 1, 2, MASK=3
            d_model=d_model,
            n_heads=4,
            n_layers=n_layers,
            d_ff=d_model * 2,
            dropout=dropout,
            use_time=False,
            causal_target=False,
        )

    def loss(self, H: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """Exact AO-ARM ELBO: sample k ~ Unif{0..D-1} revealed tokens uniformly, weight by D/(D-k)."""
        B, D = x0.shape
        device = x0.device
        k = torch.randint(0, D, (B,), device=device)  # number of revealed positions
        # Random permutation per row via argsort of random noise
        rand_scores = torch.rand(B, D, device=device)
        ranks = rand_scores.argsort(dim=-1).argsort(dim=-1)  # rank in {0..D-1}
        mask = ranks >= k[:, None]  # exactly D - k positions masked
        x_in = torch.where(mask, torch.full_like(x0, MASK_ID), x0)

        logits = self.backbone(H, x_in)  # (B, D, 3)
        nll_tok = F.cross_entropy(logits.reshape(-1, NUM_STATES), x0.reshape(-1), reduction="none").view(B, D)
        elbo = (nll_tok * mask.float()).sum(dim=-1) * (float(D) / (D - k).float())
        return elbo.mean()

    @torch.no_grad()
    def sample_order(
        self,
        H: torch.Tensor,
        order: Optional[Sequence[int]] = None,
        n_samples: int = 1,
        clamp_mask: Optional[torch.Tensor] = None,
        clamp_vals: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sequential unmasking in a specified or uniform random order."""
        B = H.shape[0]
        D = self.n_industries
        device = H.device
        ctx = self.backbone.encode_history(H)
        if n_samples > 1:
            ctx = ctx.repeat_interleave(n_samples, dim=0)
            if clamp_mask is not None:
                clamp_mask = clamp_mask.repeat_interleave(n_samples, dim=0)
                clamp_vals = clamp_vals.repeat_interleave(n_samples, dim=0)
        BN = ctx.shape[0]
        x = torch.full((BN, D), MASK_ID, dtype=torch.long, device=device)
        if clamp_mask is not None and clamp_vals is not None:
            x = torch.where(clamp_mask, clamp_vals, x)

        if order is not None:
            seq_order = list(order)
            for pos in seq_order:
                is_m = x[:, pos] == MASK_ID
                if not is_m.any():
                    continue
                logits = self.backbone.forward_from_ctx(ctx, x)[:, pos, :]
                probs = F.softmax(logits, dim=-1)
                u = torch.rand(BN, 1, device=device, generator=generator)
                tok = (u > probs.cumsum(dim=-1)).sum(dim=-1).clamp(0, NUM_STATES - 1)
                x[:, pos] = torch.where(is_m, tok, x[:, pos])
        else:
            # Independent random reveal order per sample
            rand_perm = torch.rand(BN, D, device=device, generator=generator).argsort(dim=-1)
            for step in range(D):
                pos_idx = rand_perm[:, step]  # (BN,)
                row_idx = torch.arange(BN, device=device)
                is_m = x[row_idx, pos_idx] == MASK_ID
                if not is_m.any():
                    continue
                logits = self.backbone.forward_from_ctx(ctx, x)  # (BN, D, 3)
                pos_logits = logits[row_idx, pos_idx, :]
                probs = F.softmax(pos_logits, dim=-1)
                u = torch.rand(BN, 1, device=device, generator=generator)
                tok = (u > probs.cumsum(dim=-1)).sum(dim=-1).clamp(0, NUM_STATES - 1)
                x[row_idx, pos_idx] = torch.where(is_m, tok, x[row_idx, pos_idx])

        if n_samples > 1:
            return x.view(B, n_samples, D)
        return x


# =============================================================================
# 5. Small-Scale Direct Joint Classifier (D=5, 3^5 = 243 classes)
# =============================================================================
class DirectJointClassifier(nn.Module):
    """Residual MLP directly outputting a coherent 3^D joint categorical distribution."""

    def __init__(self, n_features: int, n_industries: int = 5, hidden_dim: int = 144, dropout: float = 0.15):
        super().__init__()
        self.n_industries = n_industries
        self.n_classes = NUM_STATES ** n_industries
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, self.n_classes)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(H)
        h = self.norm1(h + self.block1(h))
        h = self.norm2(h + self.block2(h))
        return self.head(h)

    @staticmethod
    def encode_joint_index(x0: torch.Tensor) -> torch.Tensor:
        D = x0.shape[-1]
        powers = (NUM_STATES ** torch.arange(D - 1, -1, -1, device=x0.device, dtype=torch.long))
        return (x0 * powers).sum(dim=-1)

    def loss(self, H: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        logits = self.forward(H)
        idx = self.encode_joint_index(x0)
        return F.cross_entropy(logits, idx)

    @torch.no_grad()
    def exact_joint_probs(self, H: torch.Tensor, batch_size: int = 512) -> np.ndarray:
        device = next(self.parameters()).device
        out = []
        for i in range(0, len(H), batch_size):
            logits = self.forward(H[i : i + batch_size].to(device))
            out.append(F.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)


# =============================================================================
# Exact Small-Scale (D=5, 3^5=243) Enumeration & Markov Chain Propagation
# =============================================================================
def all_base_states(D: int, base: int) -> np.ndarray:
    """Return array of shape (base**D, D) enumerating all tuples in {0..base-1}^D in lexicographic order."""
    grid = np.array(list(itertools.product(range(base), repeat=D)), dtype=np.int64)
    return grid


@torch.no_grad()
def exact_joint_ar(model: ARTransformerModel, H_np: np.ndarray, batch_days: int = 64) -> np.ndarray:
    """Exact 243-state joint distribution for Fixed-Order AR Transformer (zero MC error)."""
    device = next(model.parameters()).device
    D = model.n_industries
    states = torch.tensor(all_base_states(D, NUM_STATES), dtype=torch.long, device=device)  # (S, D)
    S = states.shape[0]
    bos = torch.full((S, 1), BOS_ID, dtype=torch.long, device=device)
    x_in_all = torch.cat([bos, states[:, :-1]], dim=1)  # (S, D)

    N = len(H_np)
    out = np.empty((N, S), dtype=np.float64)
    for start in range(0, N, batch_days):
        Hb = torch.tensor(H_np[start : start + batch_days], dtype=torch.float32, device=device)
        B = Hb.shape[0]
        ctx = model.backbone.encode_history(Hb)  # (B, 2, d)
        ctx_exp = ctx.unsqueeze(1).expand(B, S, -1, -1).reshape(B * S, -1, ctx.shape[-1])
        x_in_exp = x_in_all.unsqueeze(0).expand(B, S, D).reshape(B * S, D)
        logits = model.backbone.forward_from_ctx(ctx_exp, x_in_exp).view(B, S, D, NUM_STATES)
        log_p = F.log_softmax(logits, dim=-1)
        tgt = states.unsqueeze(0).expand(B, S, D).unsqueeze(-1)
        log_joint = log_p.gather(-1, tgt).squeeze(-1).sum(dim=-1)  # (B, S)
        probs = log_joint.double().exp()
        probs = probs / probs.sum(dim=-1, keepdim=True)
        out[start : start + B] = probs.cpu().numpy()
    return out


@torch.no_grad()
def exact_joint_d3pm(
    model: D3PMModel,
    H_np: np.ndarray,
    batch_days: int = 32,
    clamp_indices: Optional[Sequence[int]] = None,
    clamp_values: Optional[Sequence[int]] = None,
    clamp_mode: str = "none",  # "none", "clean_clamp", "noised_replace"
) -> np.ndarray:
    """100% EXACT T-step Markov propagation over all 3^D = 243 states for Non-Absorbing D3PM.

    When clamp_mode == 'none', returns unconditional exact joint P_D3PM(x_0 | H), shape (N, 243).
    When clamp_mode == 'clean_clamp', clamps observed coords to clamp_values at every step and
      returns exact conditional distribution over all 243 states (with 0 on inconsistent states), shape (N, 243).
    When clamp_mode == 'noised_replace', replaces observed coords at every step t with exact forward
      distribution q(x_t^{(A)} | x_0^{(A)}) while evolving unobserved coords via p_theta, returning
      exact conditional distribution over all 243 states (clamped to x_0^{(A)} at t=0).
    """
    device = next(model.parameters()).device
    D = model.n_industries
    states = torch.tensor(all_base_states(D, NUM_STATES), dtype=torch.long, device=device)  # (S, D)
    S = states.shape[0]
    N = len(H_np)
    out = np.empty((N, S), dtype=np.float64)

    clamp_set = set(clamp_indices) if clamp_indices is not None else set()
    unobs_indices = [i for i in range(D) if i not in clamp_set]

    # Precompute indicator of states matching exact clamp_values (for clean_clamp or final step)
    if clamp_indices is not None and clamp_values is not None:
        match_mask = torch.ones(S, dtype=torch.bool, device=device)
        for idx, val in zip(clamp_indices, clamp_values):
            match_mask &= states[:, idx] == val
        active_states = states[match_mask] if clamp_mode == "clean_clamp" else states
    else:
        match_mask = None
        active_states = states

    S_act = active_states.shape[0]

    for start in range(0, N, batch_days):
        Hb = torch.tensor(H_np[start : start + batch_days], dtype=torch.float32, device=device)
        B = Hb.shape[0]
        ctx = model.backbone.encode_history(Hb)  # (B, 2, d)
        ctx_exp = ctx.unsqueeze(1).expand(B, S_act, -1, -1).reshape(B * S_act, -1, ctx.shape[-1])
        x_exp = active_states.unsqueeze(0).expand(B, S_act, D).reshape(B * S_act, D)

        # Stationary prior at t = T
        if clamp_mode == "none":
            dist = torch.full((B, S), 1.0 / S, dtype=torch.float32, device=device)
        elif clamp_mode == "clean_clamp":
            dist = torch.full((B, S_act), 1.0 / S_act, dtype=torch.float32, device=device)
        elif clamp_mode == "noised_replace":
            # At t=T, observed coords follow q(x_T | x_0), unobserved follow Uniform(1/3)
            qT = model.Q_bar[model.T].float()  # (K, K)
            p_init = torch.ones(S, dtype=torch.float32, device=device)
            for i in range(D):
                if i in clamp_set:
                    val = clamp_values[list(clamp_indices).index(i)]
                    p_init = p_init * qT[val, states[:, i]]
                else:
                    p_init = p_init * (1.0 / NUM_STATES)
            dist = p_init.unsqueeze(0).expand(B, S).clone()
        else:
            raise ValueError(f"Unknown clamp_mode: {clamp_mode}")

        for step in range(model.T, 0, -1):
            t_norm = torch.full((B * S_act,), step / model.T, dtype=torch.float32, device=device)
            logits = model.backbone.forward_from_ctx(ctx_exp, x_exp, t_norm)  # (B*S_act, D, 3)
            p_x0 = F.softmax(logits, dim=-1)
            if step == 1:
                p_prev = p_x0
            else:
                t_idx = torch.full((B * S_act,), step, dtype=torch.long, device=device)
                p_prev = model.q_posterior(x_exp, p_x0, t_idx)  # (B*S_act, D, 3)
            p_prev = p_prev.view(B, S_act, D, NUM_STATES)

            # Build exact transition kernel M[b, s_from, s_to]
            if clamp_mode == "none":
                M = torch.ones((B, S, S), dtype=torch.float32, device=device)
                for i in range(D):
                    M = M * p_prev[:, :, i, :][:, :, states[:, i]]
                dist = torch.bmm(dist.unsqueeze(1), M).squeeze(1)
            elif clamp_mode == "clean_clamp":
                M = torch.ones((B, S_act, S_act), dtype=torch.float32, device=device)
                for i in unobs_indices:
                    M = M * p_prev[:, :, i, :][:, :, active_states[:, i]]
                dist = torch.bmm(dist.unsqueeze(1), M).squeeze(1)
            elif clamp_mode == "noised_replace":
                # Unobserved coords evolve via p_prev; observed coords replaced by q(x_{t-1}^{(A)} | x_0^{(A)})
                q_prev = model.Q_bar[step - 1].float()  # (K, K); at step==1 this is exact identity!
                M = torch.ones((B, S, S), dtype=torch.float32, device=device)
                for i in range(D):
                    if i in clamp_set:
                        val = clamp_values[list(clamp_indices).index(i)]
                        M = M * q_prev[val, states[:, i]].view(1, 1, S)
                    else:
                        M = M * p_prev[:, :, i, :][:, :, states[:, i]]
                dist = torch.bmm(dist.unsqueeze(1), M).squeeze(1)

            dist = dist / dist.sum(dim=-1, keepdim=True).clamp(min=1e-30)

        dist64 = dist.double()
        dist64 = dist64 / dist64.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        if clamp_mode == "clean_clamp":
            full_dist = torch.zeros((B, S), dtype=torch.float64, device=device)
            full_dist[:, match_mask] = dist64
            out[start : start + B] = full_dist.cpu().numpy()
        else:
            out[start : start + B] = dist64.cpu().numpy()

    return out


@torch.no_grad()
def exact_joint_mdlm_chain(
    model: MDLMModel,
    H_np: np.ndarray,
    n_steps: int = 20,
    batch_days: int = 8,
    clamp_indices: Optional[Sequence[int]] = None,
    clamp_values: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """100% EXACT finite-step MDLM reverse Markov propagation over all 4^D partially-masked states.

    For unconditional (D=5): propagates over 4^5 = 1024 states (exact at T=1, 5, 20!).
    For clamped subset A: propagates only over 4^{D-|A|} states (e.g., 256 states for |A|=1).
    Returns exact terminal distribution over all 3^D = 243 clean states, shape (N, 243).
    """
    device = next(model.parameters()).device
    D = model.n_industries
    clean_states = torch.tensor(all_base_states(D, NUM_STATES), dtype=torch.long, device=device)  # (243, D)
    S_clean = clean_states.shape[0]

    clamp_set = set(clamp_indices) if clamp_indices is not None else set()
    unobs_indices = [i for i in range(D) if i not in clamp_set]
    Du = len(unobs_indices)

    # Enumerate all 4^{Du} partially masked configurations for unobserved coordinates
    sub_states = torch.tensor(all_base_states(Du, NUM_STATES + 1), dtype=torch.long, device=device)  # (4^Du, Du)
    S_sub = sub_states.shape[0]
    full_states = torch.empty((S_sub, D), dtype=torch.long, device=device)
    for k, i in enumerate(unobs_indices):
        full_states[:, i] = sub_states[:, k]
    if clamp_indices is not None and clamp_values is not None:
        for idx, val in zip(clamp_indices, clamp_values):
            full_states[:, idx] = val

    # Identify clean subset of sub_states (no MASK anywhere) and map to 243-state index
    is_clean_sub = (sub_states != MASK_ID).all(dim=-1)  # (S_sub,)
    clean_sub_idx = torch.where(is_clean_sub)[0]
    powers = (NUM_STATES ** torch.arange(D - 1, -1, -1, device=device, dtype=torch.long))
    clean_target_ids = (full_states[clean_sub_idx] * powers).sum(dim=-1)  # maps clean_sub_idx -> [0..242]

    # Starting state index: all unobserved coordinates are MASK_ID (=3)
    start_state_idx = S_sub - 1  # (3, 3, ..., 3) is always the last row in lexicographic order
    assert (sub_states[start_state_idx] == MASK_ID).all()

    # Precompute valid-transition compatibility mask (unmasked coords NEVER change in MDLM!)
    # For each coord k in 0..Du-1: if from == c (c<3), to must == c; if from == 3, to can be 0,1,2,3.
    N = len(H_np)
    out = np.zeros((N, S_clean), dtype=np.float64)

    for start in range(0, N, batch_days):
        Hb = torch.tensor(H_np[start : start + batch_days], dtype=torch.float32, device=device)
        B = Hb.shape[0]
        ctx = model.backbone.encode_history(Hb)  # (B, 2, d)

        dist = torch.zeros((B, S_sub), dtype=torch.float32, device=device)
        dist[:, start_state_idx] = 1.0

        # Pre-expand full_states for steps with multiple active states
        ctx_exp_all = ctx.unsqueeze(1).expand(B, S_sub, -1, -1).reshape(B * S_sub, -1, ctx.shape[-1])
        x_exp_all = full_states.unsqueeze(0).expand(B, S_sub, D).reshape(B * S_sub, D)

        for step in range(n_steps, 0, -1):
            t_val = step / n_steps
            s_val = (step - 1) / n_steps
            p_stay = s_val / t_val
            p_unmask = (t_val - s_val) / t_val

            if step == n_steps:
                # Only 1 active state: start_state_idx! Huge speedup (especially for T=1).
                x_one = full_states[start_state_idx : start_state_idx + 1].expand(B, D)
                t_one = torch.full((B,), t_val, dtype=torch.float32, device=device)
                p_clean = model.subs_log_probs_from_ctx(ctx, x_one, t_one).exp()  # (B, D, 3)
                p_tok4 = torch.cat(
                    [p_clean[:, unobs_indices, :] * p_unmask, torch.full((B, Du, 1), p_stay, dtype=torch.float32, device=device)],
                    dim=-1,
                )  # (B, Du, 4)
                new_dist = torch.ones((B, S_sub), dtype=torch.float32, device=device)
                for k in range(Du):
                    new_dist = new_dist * p_tok4[:, k, sub_states[:, k]]
                dist = new_dist
                continue

            # General step: evaluate network on all S_sub states
            t_all = torch.full((B * S_sub,), t_val, dtype=torch.float32, device=device)
            p_clean = model.subs_log_probs_from_ctx(ctx_exp_all, x_exp_all, t_all).exp().view(B, S_sub, D, NUM_STATES)

            # Build per-coordinate 4-state transition probability P_coord[b, s_from, k, tok_to in {0,1,2,3}]
            p_u = p_clean[:, :, unobs_indices, :]  # (B, S_sub, Du, 3)
            is_m = (sub_states == MASK_ID).unsqueeze(0).unsqueeze(-1)  # (1, S_sub, Du, 1)
            p_masked_4 = torch.cat(
                [p_u * p_unmask, torch.full((B, S_sub, Du, 1), p_stay, dtype=torch.float32, device=device)],
                dim=-1,
            )
            oh_unm = F.one_hot(sub_states.clamp(0, NUM_STATES), num_classes=NUM_STATES + 1).float().unsqueeze(0).expand(B, -1, -1, -1)
            p_tok4 = torch.where(is_m, p_masked_4, oh_unm)  # (B, S_sub, Du, 4)

            if step == 1:
                target_sub = sub_states[clean_sub_idx]  # (3^Du, Du)
                S_t = target_sub.shape[0]
                M = torch.ones((B, S_sub, S_t), dtype=torch.float32, device=device)
                for k in range(Du):
                    M = M * p_tok4[:, :, k, :][:, :, target_sub[:, k]]
                clean_dist = torch.bmm(dist.unsqueeze(1), M).squeeze(1).double()  # (B, 3^Du)
                clean_dist = clean_dist / clean_dist.sum(dim=-1, keepdim=True).clamp(min=1e-30)
                out_block = torch.zeros((B, S_clean), dtype=torch.float64, device=device)
                out_block[:, clean_target_ids] = clean_dist
                out[start : start + B] = out_block.cpu().numpy()
                dist = None
            else:
                M = torch.ones((B, S_sub, S_sub), dtype=torch.float32, device=device)
                for k in range(Du):
                    M = M * p_tok4[:, :, k, :][:, :, sub_states[:, k]]
                dist = torch.bmm(dist.unsqueeze(1), M).squeeze(1)
                dist = dist / dist.sum(dim=-1, keepdim=True).clamp(min=1e-30)

        if dist is not None:
            clean_dist = dist[:, clean_sub_idx].double()
            clean_dist = clean_dist / clean_dist.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            out_block = torch.zeros((B, S_clean), dtype=torch.float64, device=device)
            out_block[:, clean_target_ids] = clean_dist
            out[start : start + B] = out_block.cpu().numpy()

    return out


@torch.no_grad()
def exact_order_pseudojoints(
    model: nn.Module,
    H_np: np.ndarray,
    orders: Sequence[Sequence[int]],
    is_mdlm: bool,
    batch_days: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute EXACT order-induced pseudo-joints Q_theta^pi(x|H) for a list of permutations pi,
    plus the exact uniform mixture over ALL D! permutations (for D=5, evaluates all 781 non-terminal
    masked states ONCE per day!).

    Returns:
      selected_joints: (len(orders), N, 243) exact pseudo-joint for each requested order
      all_perm_mixture: (N, 243) exact uniform mixture over all D! = 120 permutations
    """
    device = next(model.parameters()).device
    D = model.n_industries
    assert D == 5, "Exact 781-state order engine is designed for D=5"

    all_4 = all_base_states(D, NUM_STATES + 1)  # (1024, 5)
    n_masks = (all_4 == MASK_ID).sum(axis=1)
    non_term_mask = n_masks > 0
    non_term_states = all_4[non_term_mask]  # (781, 5)
    S_nt = len(non_term_states)

    # Map base-4 integer index -> row in non_term_states (or -1 if clean)
    pow4 = (NUM_STATES + 1) ** np.arange(D - 1, -1, -1, dtype=np.int64)
    nt_lookup = np.full(len(all_4), -1, dtype=np.int64)
    nt_lookup[non_term_mask] = np.arange(S_nt, dtype=np.int64)

    clean_states = all_base_states(D, NUM_STATES)  # (243, 5)
    S_clean = len(clean_states)

    # Precompute for every permutation pi in S_5 (all 120!) the 5 prefix non-term state indices for each of 243 clean states
    all_perms = list(itertools.permutations(range(D)))
    n_all_perms = len(all_perms)

    def build_perm_tables(perm_list: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        P = len(perm_list)
        state_idx = np.empty((P, S_clean, D), dtype=np.int64)
        pos_idx = np.empty((P, S_clean, D), dtype=np.int64)
        tok_idx = np.empty((P, S_clean, D), dtype=np.int64)
        for pi_i, pi in enumerate(perm_list):
            # Step step_k reveals coordinate pos = pi[step_k], given pi[:step_k] revealed and pi[step_k:] masked
            for step_k in range(D):
                pos = pi[step_k]
                partial = np.full((S_clean, D), MASK_ID, dtype=np.int64)
                for prev in pi[:step_k]:
                    partial[:, prev] = clean_states[:, prev]
                b4 = (partial * pow4).sum(axis=1)
                state_idx[pi_i, :, step_k] = nt_lookup[b4]
                pos_idx[pi_i, :, step_k] = pos
                tok_idx[pi_i, :, step_k] = clean_states[:, pos]
        return (
            torch.tensor(state_idx, dtype=torch.long, device=device),
            torch.tensor(pos_idx, dtype=torch.long, device=device),
            torch.tensor(tok_idx, dtype=torch.long, device=device),
        )

    all_s_idx, all_p_idx, all_t_idx = build_perm_tables(all_perms)
    # Find indices of requested orders inside all_perms
    perm_to_i = {p: i for i, p in enumerate(all_perms)}
    req_perm_ids = [perm_to_i[tuple(o)] for o in orders]

    nt_tensor = torch.tensor(non_term_states, dtype=torch.long, device=device)  # (781, 5)
    nt_times = torch.tensor(n_masks[non_term_mask] / float(D), dtype=torch.float32, device=device)  # (781,)

    N = len(H_np)
    selected_joints = np.empty((len(orders), N, S_clean), dtype=np.float64)
    all_perm_mixture = np.empty((N, S_clean), dtype=np.float64)

    for start in range(0, N, batch_days):
        Hb = torch.tensor(H_np[start : start + batch_days], dtype=torch.float32, device=device)
        B = Hb.shape[0]
        ctx = model.backbone.encode_history(Hb)  # (B, 2, d)
        ctx_exp = ctx.unsqueeze(1).expand(B, S_nt, -1, -1).reshape(B * S_nt, -1, ctx.shape[-1])
        x_exp = nt_tensor.unsqueeze(0).expand(B, S_nt, D).reshape(B * S_nt, D)

        if is_mdlm:
            t_exp = nt_times.unsqueeze(0).expand(B, S_nt).reshape(B * S_nt)
            log_p = model.subs_log_probs_from_ctx(ctx_exp, x_exp, t_exp)  # (B*S_nt, D, 3)
        else:
            logits = model.backbone.forward_from_ctx(ctx_exp, x_exp)
            log_p = F.log_softmax(logits, dim=-1)
        log_p = log_p.view(B, S_nt, D, NUM_STATES).double()

        # Accumulate mixture across all 120 permutations cleanly
        mix = torch.zeros((B, S_clean), dtype=torch.float64, device=device)
        for pi_i in range(n_all_perms):
            # log_p[:, s_idx, p_idx, t_idx] summed over D steps -> (B, 243)
            lp = log_p[:, all_s_idx[pi_i], all_p_idx[pi_i], all_t_idx[pi_i]].sum(dim=-1)  # (B, 243)
            q_pi = lp.exp()
            q_pi = q_pi / q_pi.sum(dim=-1, keepdim=True)
            mix += q_pi
            if pi_i in req_perm_ids:
                for out_k, rid in enumerate(req_perm_ids):
                    if rid == pi_i:
                        selected_joints[out_k, start : start + B] = q_pi.cpu().numpy()

        mix /= float(n_all_perms)
        all_perm_mixture[start : start + B] = mix.cpu().numpy()

    return selected_joints, all_perm_mixture


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
