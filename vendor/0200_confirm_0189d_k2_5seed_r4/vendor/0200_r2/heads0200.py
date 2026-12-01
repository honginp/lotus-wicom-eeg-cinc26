"""0200 heads (rnd 2026-11-05 UTC+8): vendored head code (byte copies of sealed 0189e/0199 vendor) + L2/L3 fits.
fit_l2_eoa = copy of sealed 0189e heads0189e.fit_l2_eoa (same as 0199 heads0199; AST-identical). L3 = vendored
head0189b.fit_ladder(..., "L34")["L3"]. comb_inductive = core0150.branch_rank. Head seed = encoder seed.
Nothing vendored is edited. head0189b imports core0189b for constants only; a constants-only stand-in is registered.
"""
from __future__ import annotations

import os
import sys
import types

import numpy as np

import core0200 as c

V = c.HERE / "vendor"
V167 = V / "0167"
for _p in (V / "0189b", V167, V167 / "vendor" / "0160", V167 / "vendor" / "0160" / "vendor" / "0150",
           V167 / "vendor" / "0165", V167 / "vendor" / "0165" / "vendor" / "ssm0150"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SHIM = dict(c.HEAD_CONST)
if "core0189b" not in sys.modules:
    _m = types.ModuleType("core0189b")
    for _k, _v in SHIM.items():
        setattr(_m, _k, _v)
    _m.STAGES = c.STAGES
    _m.refuse = c.refuse
    sys.modules["core0189b"] = _m

import arm0167 as A  # noqa: E402
import head0189b as HD  # noqa: E402

c50 = A.c50
sc = A.c.sc
r165 = A.c.r165
hd = A.hd
NST = 5
VERSION = "0200 heads 1.0.0"


def check_head_constants():
    bad = [k for k in ("P4_TAU", "P4_ALPHA", "M_MIN", "GATE_L", "GATE_SEED_OFFSET", "EOA_START")
           if getattr(HD.c, k) != SHIM[k]]
    if [SHIM["P4_TAU"], SHIM["P4_ALPHA"]] not in [list(x) for x in A.HP["P4_grid"]] or A.HP["m_min_epochs"] != 5:
        bad.append("P4 grid / m")
    if (hd.LR, hd.WD, hd.EPOCHS) != (1e-2, 1e-3, 200):
        bad.append("head0150 LR/WD/EPOCHS")
    if bad:
        c.refuse(f"head constants drift: {bad}", 7)
    return True


def _flat(params):
    import torch
    return torch.cat([p.detach().reshape(-1).to(torch.float64) for p in params])


def fit_l2_eoa(H, M, ST, y, age, site, seed, device="cpu", kind="fb", record=None):
    """= sealed 0189e heads0189e.fit_l2_eoa (one vendored L2 trajectory -> {"L2": final, "L2E": EoA 100..199})."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if kind not in ("fb", "aucm"):
        raise ValueError(kind)
    gate_l = HD.c.GATE_L
    epochs = hd.EPOCHS
    y = np.asarray(y, int)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("fit labels must contain both classes")
    mu, sd = hd.zstats(H, M)
    T, PR = A._srap_tensors(H, M, ST, mu, sd, HD.c.M_MIN, device)
    if not PR.any(1).all():
        c.refuse("a usable fit night has no stage with >= m epochs", 5)
    pi, pj, n_pairs = HD.pair_index(y, age, device)
    tau, alpha = float(HD.c.P4_TAU), float(HD.c.P4_ALPHA)
    model = HD.make_gsrap(seed, H.shape[-1], tau, gate_l).to(device)
    groups = [{"params": model.base.global_params() + model.gate_params(), "weight_decay": hd.WD},
              {"params": model.base.local_params(), "weight_decay": 0.0}]
    opt = torch.optim.Adam(groups, lr=hd.LR)
    lam = 1.0 / (2.0 * tau * tau)
    names = [n for n, _ in model.named_parameters()]
    avg, n_avg = None, 0
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        s, _w, _p = model(*T)
        loss = HD.loss_pairs(kind, s, pi, pj, n_pairs) + HD._penalty(model, lam, alpha)
        loss.backward()
        opt.step()
        if record is not None:
            with torch.no_grad():
                record.append([p.detach().clone() for _, p in model.named_parameters()])
        if ep >= HD.c.EOA_START * epochs // hd.EPOCHS:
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
    Tc = A._srap_tensors(H, M, ST, mu, sd, HD.c.M_MIN, "cpu")[0] if str(device) != "cpu" else T
    pic, pjc, _n = HD.pair_index(y, age, "cpu") if str(device) != "cpu" else (pi, pj, n_pairs)
    m4 = HD.make_gsrap(seed, H.shape[-1], tau, gate_l)
    with torch.no_grad():
        dst = dict(m4.named_parameters())
        for n_, a_ in zip(names, avg):
            dst[n_].copy_(a_.cpu())
    m4.eval()
    with torch.no_grad():
        th, te = _flat(model.parameters()), _flat(m4.parameters())
        rel = float(torch.linalg.norm(te - th) / torch.linalg.norm(th))
    fits = {}
    for k, mdl in (("L2", model), ("L2E", m4)):
        with torch.no_grad():
            s, _w, _p = mdl(*Tc)
            fl = float(HD.loss_pairs(kind, s, pic, pjc, n_pairs))
        fits[k] = {"arch": "gsrap", "model": mdl, "mu": mu, "sd": sd, "m": int(HD.c.M_MIN),
                   "fit_score": s.numpy().astype(np.float64), "n_pairs": n_pairs,
                   "final_loss": final_loss if k == "L2" else fl,
                   "diag": {**HD._diag(mdl), "loss_kind": kind, "fit_pair_loss_cpu": fl,
                            "n_averaged": (n_avg if k == "L2E" else 0), "rel_param_dist": rel}}
    return fits


def fit_l34(H, M, ST, y, age, seed):
    return HD.fit_ladder(H, M, ST, y, age, None, "L34", seed, device="cpu")


def predict_rows(fit, E, M, ST, rows, n):
    """= 0189c/0189e predict_rows: scores for usable rows, NaN elsewhere."""
    out = np.full(n, np.nan)
    if rows.any():
        with np.errstate(invalid="ignore", divide="ignore"):
            out[rows] = HD.predict_gsrap(fit, E[rows], M[rows], ST[rows])
    return out


def comb_inductive(test_scores, fit_scores):
    """Inductive ensemble (= 0189d): te/fi shaped [n, E] or [n, E, S]; branch_rank mean-over-enc-then-seeds."""
    te = np.asarray(test_scores, np.float64)
    fi = np.asarray(fit_scores, np.float64)
    if te.ndim == 2:
        te = te[:, :, None]
        fi = fi[:, :, None]
    rb, _ = c50.branch_rank(te, fi)
    return rb


def get_spa(score_pool=None):
    if c.selftest_mode():
        return sc.load_age_auc(None, prefer_vendor=True)
    return sc.load_age_auc(score_pool, prefer_vendor=False)


# ------------------------------------------------------------------ A1 read-outs (forward only, no training)
def gsrap_readout(fit, H, M, ST, drop=None):
    """L2/L2E/L3/L4 (gsrap) forward on a block -> dict s, pit (m_k), sk, c_k = pit_k*sk_k, eff (exp entropy of the
    epoch mass pit_k*w_ke), has. drop = stage index removed from PR (stage ablation; pit renormalised)."""
    import torch
    T, PR = A._srap_tensors(H, M, ST, fit["mu"], fit["sd"], fit["m"])
    mdl = fit["model"]
    if drop is not None:
        PR2 = PR.copy()
        PR2[:, int(drop)] = False
        T = (T[0], T[1], T[2], torch.from_numpy(PR2))
    with torch.no_grad():
        with np.errstate(invalid="ignore", divide="ignore"):
            s, w, pit = mdl(*T)
        if drop is not None:
            return {"s": s.numpy().astype(np.float64)}
        Hz, Mt, STt, PRt = T
        b = mdl.base
        V_ = b.v.weight + b.dv
        ks = torch.arange(NST)
        Mk = Mt[:, None, :] & (STt[:, None, :] == ks[None, :, None]) & PRt[:, :, None]
        has = Mk.any(-1)
        pooled = torch.einsum("nke,ned->nkd", w, Hz)
        sk = (pooled * V_[None]).sum(-1) + b.v.bias + b.db
    s = s.numpy().astype(np.float64)
    pit, w, sk, has = pit.numpy(), w.numpy(), sk.numpy(), has.numpy()
    ck = pit * sk
    a = pit[:, :, None] * w
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(a > 0, a * np.log(np.where(a > 0, a, 1.0)), 0.0)).sum((1, 2))
    return {"s": s, "pit": pit, "sk": np.where(has, sk, np.nan), "c": ck, "eff": np.exp(ent), "has": has,
            "dec_err": float(np.nanmax(np.abs(ck.sum(1) - s))) if len(s) else 0.0}


def fb_load(path, dim):
    """0150 F-B ckpt {state, mu, sd, ...} -> fit dict for head0150.predict."""
    import torch
    try:
        st = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        st = torch.load(str(path), map_location="cpu")
    model = hd.make_head(c.SEED, dim)
    model.load_state_dict(st["state"])
    model.eval()
    return {"model": model, "mu": np.asarray(st["mu"], np.float64), "sd": np.asarray(st["sd"], np.float64)}


def fb_readout(fit, H, M, ST, drop=None):
    """0150 AttnHead (one softmax over epochs): s, w, stage mass m_k = sum_{e: ST=k} w_e, c_k = sum_{e in k} w_e z_e.v,
    bias = v.bias, eff = exp entropy(w). drop = stage k epochs masked before the softmax (all masked -> NaN)."""
    M = np.asarray(M, bool)
    ST = np.asarray(ST)
    if drop is not None:
        M = M & (ST != int(drop))
    with np.errstate(invalid="ignore", divide="ignore"):
        s, w = hd.predict(fit, H, M)
    if drop is not None:
        return {"s": s}
    w = np.nan_to_num(w.astype(np.float64))
    Z = hd._apply(H, M, fit["mu"], fit["sd"])
    vw = fit["model"].v.weight.detach().numpy().astype(np.float64)[0]
    bias = float(fit["model"].v.bias.detach().numpy()[0])
    proj = Z @ vw
    m = np.stack([(w * (ST == k)).sum(1) for k in range(NST)], 1)
    ck = np.stack([(w * proj * (ST == k)).sum(1) for k in range(NST)], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(w > 0, w * np.log(np.where(w > 0, w, 1.0)), 0.0)).sum(1)
    other = (w * proj).sum(1) - ck.sum(1)
    return {"s": s, "w": w, "m": m, "c": ck, "bias": bias, "eff": np.exp(ent), "c_other": other,
            "dec_err": float(np.max(np.abs(ck.sum(1) + other + bias - s))) if len(s) else 0.0}


def stage_share(M, ST):
    """q_k: selected-epoch share of stage k (the quota baseline)."""
    M = np.asarray(M, bool)
    n = np.maximum(M.sum(1), 1)
    return np.stack([(M & (np.asarray(ST) == k)).sum(1) / n for k in range(NST)], 1)
