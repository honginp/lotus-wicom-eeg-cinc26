"""0189b heads (rnd 2026-10-31 UTC+8): L2 gated stage-routed MIL and the L3 / L4 AUC-margin + head-EoA trainer.
DESIGN_0189B: L2 gated head only (PRIMARY) + helpers; L3/L4 kept for unit parity but NOT PRIMARY.

Built ONLY on the vendored, md5-pinned 0167 byte copy (arm0167.make_srap / _srap_tensors / all_pairs / present_stages,
head0150.zstats / LR / WD / EPOCHS); nothing vendored is edited. L1 is the vendored arm0167.fit_srap itself (= 0167 P4).

L2  forward = vendored SRAP forward with one extra additive term in the per-stage attention logits:
        a[n,k,e] += sum_l gw[l] * tanh(gV[l] . h_ne) * sigmoid(gU[l] . h_ne)        (Ilse 2018 gated attention)
    gV, gU ~ N(0, 1/dim) from torch.Generator().manual_seed(seed + 1000003) (the global torch RNG, hence the
    vendored SRAP init, is untouched); gw = 0 -> the L2 model starts EXACTLY at the L1 model. Gate params get the F-B
    weight decay (1e-3); shrinkage / Dirichlet terms exactly as 0167 P4. Loss: F-B pairwise softplus (vendored).
L3  = L2 architecture + loss mean over the F-B age-matched pair set (cross-site pairs kept) of
        (m - (sigmoid(s_i+) - sigmoid(s_j-)))^2 ,  m = 1                              (AUC-M square loss, closed form)
L4  = uniform average of ALL L3 head parameters after epochs 101..200 (same trajectory; EoA). No BatchNorm anywhere
    (nothing to recompute); z-score stats are the fit-set stats of L3.
Training on `device`; the trained models are moved to the CPU and every score is computed on the CPU (0167 rule).
"""
from __future__ import annotations

import math
import os

import numpy as np

import core0189b as c
import arm0167 as A          # vendored 0167 (sys.path set by run0189a / selftest)

hd = A.hd
NST = A.NST
VERSION = "0189b head 1.0.0"


def pair_index(y, age, device="cpu"):
    import torch
    pi, pj = A.all_pairs(y, age)
    return (torch.from_numpy(pi.astype(np.int64)).to(device), torch.from_numpy(pj.astype(np.int64)).to(device),
            int(len(pi)))


def loss_pairs(kind, s, pi, pj, n_pairs):
    import torch.nn.functional as F
    import torch
    if not n_pairs:
        return s.sum() * 0.0
    if kind == "fb":
        return F.softplus(-(s[pi] - s[pj])).mean()
    if kind == "aucm":
        d = torch.sigmoid(s[pi]) - torch.sigmoid(s[pj])
        return ((c.AUCM_MARGIN - d) ** 2).mean()
    raise ValueError(kind)


def make_gsrap(seed, dim, tau, gate_l):
    """Vendored SRAP (learned pi) + gated term. gate_l = 0 -> the forward IS the vendored SRAP forward."""
    import torch
    import torch.nn as nn
    base = A.make_srap(seed, dim, tau, True)
    if base.tied:
        c.refuse("0189a gated head needs tau > 0 (untied stage attention)", 2)
    g = torch.Generator().manual_seed(int(seed) + c.GATE_SEED_OFFSET)
    sdv = 1.0 / math.sqrt(dim)

    class GSRAP(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.gate_l = int(gate_l)
            if self.gate_l:
                self.gV = nn.Parameter(torch.randn(self.gate_l, dim, generator=g, dtype=torch.float64) * sdv)
                self.gU = nn.Parameter(torch.randn(self.gate_l, dim, generator=g, dtype=torch.float64) * sdv)
                self.gw = nn.Parameter(torch.zeros(self.gate_l, dtype=torch.float64))

        def gate_params(self):
            return [self.gV, self.gU, self.gw] if self.gate_l else []

        def gate_term(self, H):
            return torch.einsum("nel,l->ne", torch.tanh(torch.einsum("ned,ld->nel", H, self.gV))
                                * torch.sigmoid(torch.einsum("ned,ld->nel", H, self.gU)), self.gw)

        def forward(self, H, M, ST, PR):
            if not self.gate_l:
                return self.base(H, M, ST, PR)
            b = self.base
            U = b.u.weight + b.du
            V = b.v.weight + b.dv
            ks = torch.arange(NST, device=H.device)
            Mk = M[:, None, :] & (ST[:, None, :] == ks[None, :, None]) & PR[:, :, None]
            has = Mk.any(-1)
            a = torch.einsum("ned,kd->nke", H, U) + b.u.bias
            a = a + self.gate_term(H)[:, None, :]
            a = a.masked_fill(~Mk, float("-inf"))
            a = torch.where(has[..., None], a, torch.zeros_like(a))
            w = torch.softmax(a, dim=-1) * has[..., None]
            pooled = torch.einsum("nke,ned->nkd", w, H)
            sk = (pooled * V[None]).sum(-1) + b.v.bias + b.db
            pit = b.pi()[None, :] * has
            pit = pit / pit.sum(1, keepdim=True)
            return (pit * sk).sum(1), w, pit

    return GSRAP()


def _penalty(model, lam, alpha):
    import torch
    b = model.base
    pen = lam * ((b.du ** 2).sum() + (b.dv ** 2).sum() + (b.db ** 2).sum())
    if alpha != 1.0:
        pen = pen - (alpha - 1.0) * torch.log_softmax(b.rho, 0).sum()
    return pen


def _diag(model):
    import torch
    with torch.no_grad():
        b = model.base
        out = {"pi": b.pi().cpu().numpy().tolist(),
               "delta_max_abs": float(max(b.du.abs().max(), b.dv.abs().max(), b.db.abs().max()))}
        if model.gate_l:
            out["gate_w_l2"] = float(torch.linalg.norm(model.gw))
    return out


def fit_ladder(H, M, ST, y, age, site, rung, seed, device="cpu", gate_l=None, epochs=None):
    """rung 'L2' -> {'L2': fit}; rung 'L34' -> {'L3': fit (final weights), 'L4': fit (EoA average)}.
    gate_l / epochs overrides exist for the selftest only (production: c.GATE_L, hd.EPOCHS)."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if rung not in ("L2", "L34"):
        raise ValueError(rung)
    gate_l = c.GATE_L if gate_l is None else int(gate_l)
    epochs = hd.EPOCHS if epochs is None else int(epochs)
    y = np.asarray(y, int)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("fit labels must contain both classes")
    mu, sd = hd.zstats(H, M)
    T, PR = A._srap_tensors(H, M, ST, mu, sd, c.M_MIN, device)
    if not PR.any(1).all():
        c.refuse("a usable fit night has no stage with >= m epochs", 5)
    pi, pj, n_pairs = pair_index(y, age, device)
    kind = "fb" if rung == "L2" else "aucm"
    tau, alpha = float(c.P4_TAU), float(c.P4_ALPHA)
    model = make_gsrap(seed, H.shape[-1], tau, gate_l).to(device)
    groups = [{"params": model.base.global_params() + model.gate_params(), "weight_decay": hd.WD},
              {"params": model.base.local_params(), "weight_decay": 0.0}]
    opt = torch.optim.Adam(groups, lr=hd.LR)
    lam = 1.0 / (2.0 * tau * tau)
    names = [n for n, _ in model.named_parameters()]
    avg, n_avg = None, 0
    eoa = rung == "L34"
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        s, _w, _p = model(*T)
        loss = loss_pairs(kind, s, pi, pj, n_pairs) + _penalty(model, lam, alpha)
        loss.backward()
        opt.step()
        if eoa and ep >= c.EOA_START * epochs // hd.EPOCHS:
            with torch.no_grad():
                cur = [p.detach().clone() for _, p in model.named_parameters()]
                if avg is None:
                    avg, n_avg = cur, 1
                else:
                    n_avg += 1
                    avg = [a_ + (x - a_) / n_avg for a_, x in zip(avg, cur)]
    final_loss = float(loss.detach())
    model = model.cpu()
    model.eval()
    fits = {}
    Tc = A._srap_tensors(H, M, ST, mu, sd, c.M_MIN, "cpu")[0] if str(device) != "cpu" else T
    pic, pjc, _n = pair_index(y, age, "cpu") if str(device) != "cpu" else (pi, pj, n_pairs)
    models = {"L2": model} if rung == "L2" else {"L3": model}
    if eoa:
        m4 = make_gsrap(seed, H.shape[-1], tau, gate_l)
        with torch.no_grad():
            dst = dict(m4.named_parameters())
            for n_, a_ in zip(names, avg):
                dst[n_].copy_(a_.cpu())
        m4.eval()
        models["L4"] = m4
    for k, mdl in models.items():
        with torch.no_grad():
            s, _w, _p = mdl(*Tc)
            fl = float(loss_pairs(kind, s, pic, pjc, n_pairs))
        fits[k] = {"arch": "gsrap", "model": mdl, "mu": mu, "sd": sd, "m": int(c.M_MIN),
                   "fit_score": s.numpy().astype(np.float64), "n_pairs": n_pairs,
                   "final_loss": final_loss if k != "L4" else fl,
                   "diag": {**_diag(mdl), "loss_kind": kind, "fit_pair_loss_cpu": fl,
                            "n_averaged": (n_avg if k == "L4" else 0)}}
    return fits


def predict_gsrap(fit, H, M, ST):
    import torch
    T, _PR = A._srap_tensors(H, M, ST, fit["mu"], fit["sd"], fit["m"])
    with torch.no_grad():
        s, _w, _p = fit["model"](*T)
    return s.numpy().astype(np.float64)


def attention_readout(fit, H, M, ST):
    """Label-free mechanism readout on a block: mean effective number of attended epochs per present stage
    (exp entropy of the within-stage attention) and the mean stage mixing weights pi_tilde. Descriptive only."""
    import torch
    T, PR = A._srap_tensors(H, M, ST, fit["mu"], fit["sd"], fit["m"])
    with torch.no_grad():
        _s, w, pit = fit["model"](*T)
    w = w.numpy()
    pit = pit.numpy()
    ok = PR & np.asarray(M, bool).any(1)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(w > 0, w * np.log(np.where(w > 0, w, 1.0)), 0.0)).sum(-1)
    eff = np.exp(ent)[ok]
    rows = np.asarray(M, bool).any(1)
    return {"eff_epochs_per_stage_mean": float(eff.mean()) if eff.size else None,
            "pi_tilde_mean": dict(zip(c.STAGES, [float(x) for x in np.nanmean(pit[rows], 0)])) if rows.any() else None}
