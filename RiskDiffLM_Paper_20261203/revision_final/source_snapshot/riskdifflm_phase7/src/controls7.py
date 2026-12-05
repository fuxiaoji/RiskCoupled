"""Direct joint and non-diffusion scenario controls for twelve industries."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[1]
PANEL = HERE.parent / "riskdifflm_phase3/data"
OUT = HERE / "results/controls"
MODELS = ("direct91", "factorized", "structured")
SEEDS = (42, 1024, 2026)
STEPS = 600
SIZES = (150, 300, 450, 600)
NIND = 12
KCOUNT = 13
KVOCAB = 7
REGIMES = 3


def blocks(n_in, n_mid, n_out):
    return nn.Sequential(nn.Linear(n_in, n_mid), nn.LayerNorm(n_mid), nn.SiLU(), nn.Dropout(.05),
                         nn.Linear(n_mid, n_out), nn.LayerNorm(n_out), nn.SiLU())


def draw(probability, generator):
    cumulative = probability.cumsum(-1)
    mass = cumulative[..., -1]
    uniform = torch.rand(probability.shape[:-1], device=probability.device, generator=generator)
    # Scale by the accumulated total, and exclude its endpoint even after rounding.
    target = torch.minimum(uniform * mass, torch.nextafter(mass, torch.zeros_like(mass)))
    return (target[..., None] >= cumulative[..., :-1]).sum(-1)


def cardinality_log_law(unary, distress, count):
    """Log weighted Bernoulli subset law conditioned on its exact cardinality."""
    probability = unary.sigmoid()
    law = torch.ones_like(probability[..., :1])
    for j in range(NIND):
        p = probability[..., j:j+1]
        law = F.pad(law * (1-p), (0, 1)) + F.pad(law*p, (1, 0))
    index = count[:, None, None].expand(-1, unary.shape[1], 1)
    observed = (distress[:, None] * F.logsigmoid(unary)
                + (~distress[:, None]) * F.logsigmoid(-unary)).sum(-1)
    return observed - law.gather(-1, index).squeeze(-1).log()


class ConditionalGenerator(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "structured":
            self.history = blocks(99, 160, 128)
            self.joint = nn.Linear(128, KVOCAB * KCOUNT)
            self.market_emb = nn.Embedding(KVOCAB, 12)
            self.count_emb = nn.Embedding(KCOUNT, 12)
            self.condition = nn.Sequential(nn.Linear(128 + 24, 64), nn.SiLU())
            self.regimes = nn.Linear(64, REGIMES)
            self.allocation = nn.Linear(64, REGIMES * NIND)
            self.emissions = nn.Sequential(nn.Linear(64, 24), nn.SiLU(),
                                          nn.Linear(24, REGIMES * 15 * KVOCAB))
            subsets = torch.arange(1 << NIND)
            bits = ((subsets[:, None] >> torch.arange(NIND)) & 1).float()
            self.register_buffer("bits", bits, persistent=False)
            self.register_buffer("sizes", bits.sum(-1).long(), persistent=False)
        else:
            self.history = blocks(99, 208, 160)
            self.joint = nn.Linear(160, KVOCAB * KCOUNT)
            if mode == "factorized":
                self.market = nn.Linear(160, KVOCAB)

    def table_from_hidden(self, h):
        out = self.joint(h).reshape(-1, KVOCAB, KCOUNT)
        if self.mode == "factorized":
            return out.log_softmax(-1) + self.market(h).log_softmax(-1)[..., None]
        return out.flatten(1).log_softmax(-1).reshape_as(out)

    def tables(self, x):
        return self.table_from_hidden(self.history(x)).exp()

    def factors(self, h, market, count):
        phi = self.condition(torch.cat((h, self.market_emb(market), self.count_emb(count)), -1))
        weights = self.regimes(phi).log_softmax(-1)
        allocation = 5. * torch.tanh(self.allocation(phi).reshape(-1, REGIMES, NIND) / 5.)
        emission = self.emissions(phi).reshape(-1, REGIMES, 15, KVOCAB)
        return weights, allocation, emission

    @staticmethod
    def allowed(logits, distress):
        risky_tokens = torch.arange(KVOCAB, device=logits.device) < 2
        target_mask = distress[..., None] == risky_tokens
        sector = logits[..., :NIND, :].masked_fill(~target_mask, -torch.inf)
        return torch.cat((sector, logits[..., NIND:, :]), -2)

    def loss(self, x, tokens):
        h = self.history(x)
        m = tokens[:, NIND]
        is_distress = tokens[:, :NIND] < 2
        c = is_distress.sum(1)
        log_joint = self.table_from_hidden(h)[torch.arange(len(m), device=m.device), m, c]
        if self.mode == "structured":
            regime, unary, logits = self.factors(h, m, c)
            region = cardinality_log_law(unary, is_distress, c)
            target = torch.cat((tokens[:, :NIND], tokens[:, NIND+1:]), 1)
            emitted = self.allowed(logits, is_distress[:, None]).log_softmax(-1)
            emitted = emitted.gather(-1, target[:, None, :, None].expand(-1, REGIMES, -1, -1))
            log_joint = log_joint + torch.logsumexp(regime + region + emitted.sum((-1, -2)), 1)
        return -log_joint.mean()

    def sample_status(self, unary, count, generator):
        result = torch.empty((len(count), NIND), device=unary.device, dtype=torch.bool)
        for size in range(KCOUNT):
            choose = count == size
            if not choose.any():
                continue
            region = self.bits[self.sizes == size]
            probs = (unary[choose] @ region.T).softmax(-1)
            result[choose] = region[draw(probs, generator)].bool()
        return result

    def sample(self, h, n_paths, rng):
        table = self.table_from_hidden(h).exp().flatten(1)
        sampled_cell = draw(table[:, None].expand(-1, n_paths, -1), rng).reshape(-1)
        m, c = sampled_cell // KCOUNT, sampled_cell % KCOUNT
        regime, unary, emission = self.factors(h.repeat_interleave(n_paths, 0), m, c)
        r = draw(regime.exp(), rng)
        rows = torch.arange(len(r), device=r.device)
        distress = self.sample_status(unary[rows, r], c, rng)
        codes = draw(self.allowed(emission[rows, r], distress).softmax(-1), rng)
        out = torch.cat((codes[:, :NIND], m[:, None], codes[:, NIND:]), 1)
        assert torch.equal((out[:, :NIND]<2).sum(1), c)
        return out.reshape(len(h), n_paths, -1)

    def composition(self, h, m, c):
        """Exact discrete subset law on the observed market/count cell."""
        regime, unary, _ = self.factors(h, m, c)
        full = h.new_zeros((len(h), 1 << NIND))
        for size in range(KCOUNT):
            rows = (c==size).nonzero().flatten()
            if not rows.numel():
                continue
            columns = (self.sizes==size).nonzero().flatten()
            law = (unary[rows] @ self.bits[columns].T).softmax(-1)
            full[rows[:, None],columns] = (regime[rows].exp()[..., None] * law).sum(1)
        return full


def panel_train():
    with np.load(PANEL/"panel.npz", allow_pickle=False) as z:
        tr = z["split"] == "train"
        return z["x"][tr], z["y"][tr]


def calendar(part):
    with np.load(PANEL/"forecast_calendar.npz", allow_pickle=False) as z:
        indices = z["split"]==part
        dates = z["dates"][indices]
        features = z["x"][indices]
        observed_dates = z["source_dates"][indices]
        cutoffs = z["cutoff_dates"][indices]
        assert np.all(observed_dates<=cutoffs) and np.all(cutoffs<dates[:,None])
    with np.load(PANEL/"calendar_observations.npz", allow_pickle=False) as z:
        rows = np.searchsorted(z["dates"], dates)
        assert np.array_equal(z["dates"][rows],dates)
        raw = z["raw"][rows, :13]
    with np.load(PANEL/"panel.npz", allow_pickle=False) as z:
        threshold = z["thresholds"]
    assert np.isfinite(raw).all()
    m = np.searchsorted(threshold[12], raw[:, 12], side="left")
    count = (raw[:, :12] <= threshold[:12, 1]).sum(1)
    return dates, features, m, count


def train(device):
    x0, y0 = panel_train()
    x, y = torch.as_tensor(x0, device=device), torch.as_tensor(y0, device=device)
    _, val0, m0, c0 = calendar("val")
    xv = torch.as_tensor(val0, device=device)
    m = torch.as_tensor(m0, device=device)
    c = torch.as_tensor(c0, device=device)
    vi = torch.arange(len(m), device=device)
    out = OUT/"checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    for mode in MODELS:
        for seed in SEEDS:
            path = out/f"{mode}_{seed}.pt"
            if path.exists():
                continue
            torch.manual_seed(seed)
            model = ConditionalGenerator(mode).to(device)
            opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.018)
            indices = np.random.default_rng(seed).choice(len(x),size=(STEPS,96),replace=True)
            tic = time.perf_counter()
            best = None
            reports = []
            for step, idx in enumerate(indices,1):
                model.train()
                opt.zero_grad(set_to_none=True)
                loss = model.loss(x[idx],y[idx])
                if not torch.isfinite(loss):
                    raise ArithmeticError(f"{mode}/{seed}/{step}")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if step in SIZES:
                    model.eval()
                    with torch.no_grad():
                        result = -model.table_from_hidden(model.history(xv))[vi,m,c].mean().item()
                    reports.append(dict(step=step,validation_joint_nll=result,train_loss=loss.item()))
                    if best is None or result < best["validation_joint_nll"]:
                        best = dict(step=step,validation_joint_nll=result,
                                    parameters=sum(p.numel() for p in model.parameters()),
                                    model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
                    print("fit",mode,seed,step,round(result,6),flush=True)
            torch.save(best, path)
            meta = dict(seed=seed,mode=mode,train_rows=len(x),validation_rows=len(m),
                        checkpoint_steps=SIZES,train_budget=dict(updates=STEPS,batch=96),
                        chosen=best["step"],parameters=best["parameters"],
                        validation_trace=reports,wall_seconds=time.perf_counter()-tic,device=str(device))
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


@torch.inference_mode()
def predict(device, part, paths=48):
    dates, x0, m0, c0 = calendar(part)
    x = torch.as_tensor(x0,device=device)
    m = torch.as_tensor(m0,device=device)
    c = torch.as_tensor(c0,device=device)
    folder = OUT/("historical" if part=="test" else part)
    folder.mkdir(parents=True,exist_ok=True)
    for mode in MODELS:
        final = folder/f"{mode}.npz"
        if final.exists():
            continue
        tables, scenarios, composition, timings, parameters = [], [], [], [], []
        for seed in SEEDS:
            ck = torch.load(OUT/"checkpoints"/f"{mode}_{seed}.pt",weights_only=True,map_location=device)
            model = ConditionalGenerator(mode).to(device).eval()
            model.load_state_dict(ck["model"])
            parameters.append(ck["parameters"])
            tic = time.perf_counter()
            h = model.history(x)
            table = model.table_from_hidden(h).exp()
            tables.append(table.cpu().numpy())
            if mode == "structured" and part=="test":
                bank = []
                for j in range(3):
                    gen = torch.Generator(device=device).manual_seed(70403000+seed*100+j)
                    draws = [model.sample(chunk,paths,gen).cpu().numpy().astype(np.uint8) for chunk in h.split(48)]
                    bank.append(np.concatenate(draws))
                scenarios.append(np.stack(bank))
            timings.append(time.perf_counter()-tic)
            if mode == "structured" and part=="test":
                comp = [model.composition(z,m[sl:sl+len(z)],c[sl:sl+len(z)]).cpu().numpy()
                        for sl,z in zip(range(0,len(h),64),h.split(64))]
                composition.append(np.concatenate(comp))
            print(part,mode,seed,round(timings[-1],4),flush=True)
        t = np.stack(tables)
        data = dict(dates=dates, table=t.mean(0), tables=t[:,None], wall_seconds=timings,
                    parameters=parameters,paths_per_date=len(SEEDS)*3*paths if scenarios else 0,
                    observed_market=m0,observed_count=c0)
        if scenarios:
            data["draws"] = np.stack(scenarios)
            save_pooled_composition(folder, dates, m0, c0, t, composition)
        tmp = final.with_suffix(".writing.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(final)


def save_pooled_composition(folder, dates, market, count, joint, subsets):
    """Condition the equally weighted seed mixture using each seed's event mass."""
    masses = joint[:,np.arange(len(dates)),market,count].astype(np.float64)
    pos = masses.sum(0)
    if np.any(pos <= 0):
        raise ValueError("The realized market/count cell lacks seed-mixture support.")
    pool = np.einsum("sd,sdk->dk",masses,np.asarray(subsets,dtype=np.float64))/pos[:,None]
    np.savez_compressed(folder/"structured_composition_pooled.npz",dates=dates,market=market,count=count,
                        subset_prob=pool.astype(np.float32),event_mass_by_seed=masses)


@torch.inference_mode()
def export_composition(device):
    dates,x0,m0,c0=calendar("test")
    x,m,c=[torch.as_tensor(v,device=device) for v in (x0,m0,c0)]
    folder=OUT/"historical"
    with np.load(folder/"structured.npz") as n:
        assert np.array_equal(n["dates"],dates)
        joint=n["tables"][:,0]
    bank=[]
    for seed in SEEDS:
        checkpoint=torch.load(OUT/"checkpoints"/f"structured_{seed}.pt",weights_only=True,map_location=device)
        model=ConditionalGenerator("structured").to(device).eval()
        model.load_state_dict(checkpoint["model"])
        h=model.history(x)
        parts=[model.composition(z,m[sl:sl+len(z)],c[sl:sl+len(z)]).cpu().numpy()
               for sl,z in zip(range(0,len(h),64),h.split(64))]
        bank.append(np.concatenate(parts))
    save_pooled_composition(folder,dates,m0,c0,joint,bank)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","validate","historical","composition","all"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=2)
    opts = p.parse_args()
    torch.set_num_threads(opts.threads)
    d = torch.device(opts.device)
    if opts.action in ("fit","all"):
        train(d)
    if opts.action in ("validate","all"):
        predict(d,"val")
    if opts.action in ("historical","all"):
        predict(d,"test")
    if opts.action == "composition":
        export_composition(d)


if __name__=="__main__":
    main()

