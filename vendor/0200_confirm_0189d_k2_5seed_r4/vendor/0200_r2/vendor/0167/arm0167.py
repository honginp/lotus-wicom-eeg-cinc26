#!/usr/bin/env python3
"""0167 arms (rnd 2026-10-30 UTC+8): F-B head with P1 SIRP loss and / or P4 SRAP stage-routed pooling, on the FROZEN
0150 F-B per-epoch embeddings (0160 CPU re-embed, bit-identical to 0150). DESIGN_0167_FB_P1P4_2026-10-30.rnd.md.

prep     world (split, A1 OOF labels == allow-listed demographics labels, 0150 cache manifest), per-epoch CAISR stage
         matrix from the 0150 cache nights (sel_stage, row-aligned with the 0160 embeddings), md5 of the 54 0160
         embedding files.
refgate  G1: frozen blend_0150 rB__fb -> SSM 0.776075151363835 (1e-12). G2: 54 F-B refits with THIS trainer (F-B mode)
         -> rB == rB__fb (1e-12), SSM (1e-12). rc 7 on failure (arms never run).
arms     phase A: P1, P1-a, SRAP-0 full fits + inner leave-one-training-site-out fits for P4 / P1P4 grid;
         selection on training sites only; phase B: P4 / P1P4 refit with the chosen (tau, alpha).
score    SSM + per-site auroc_age, CI80 hard gate (vendored rescore_0165.contrast_ci80), CI90 / CI95, readings.
reembed  OPT-IN ONLY (--reembed-cpu in LAUNCH): vendored 0160 fb0160.py embed on CPU into $ROOT/reembed; every file
         must be md5-identical to the 0160 pins. Never needed if the 0160 embeddings exist.
Record-level arrays stay under $ROOT/work (server only); results/*.json|md are aggregates (no night ids).
CPU only: CUDA_VISIBLE_DEVICES="" checked before and after torch import; 4 torch threads / worker, <= 3 workers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core0167 as c  # noqa: E402  (first: captures CUDA_VISIBLE_DEVICES, checks vendored md5s)

if str(c.V150) not in sys.path:
    sys.path.insert(0, str(c.V150))
import numpy as np  # noqa: E402

import oofgate as og  # noqa: E402  (vendored 0150 byte copies from here on)
import core0150 as c50  # noqa: E402
import head0150 as hd  # noqa: E402

VERSION = "0167 arm 1.1.0 (device policy A1)"
K = c50.N_SEL
NST = len(c.STAGES)
HP = c.HP


def patch_vendor():
    """0150 module constants == 0167 pins (production) / synthetic sizes (selftest)."""
    if not c.selftest_mode():
        ok = (og.LOCKED_SPLIT_MD5 == c.PINS["split_md5"] and dict(c50.EXPECT_TEST) == c.PINS["expect_test"]
              and dict(c50.EXPECT_POS) == c.PINS["expect_pos"] and dict(c50.EXPECT_VAL) == c.PINS["expect_val"]
              and list(c50.SEEDS) == c.seeds() and [e["name"] for e in c50.ENC_SSL] == c.encs()
              and hd.LR == HP["lr"] and hd.WD == HP["wd"] and hd.EPOCHS == HP["epochs"] and c50.PAIR_GAP == HP["pair_gap"])
        if not ok:
            c.refuse("vendored 0150 constants != 0167 pins / pre-registered hyper-parameters", 3)
        return
    og.LOCKED_SPLIT_MD5 = c.PINS["split_md5"]
    og.EXPECT_TEST = dict(c.PINS["expect_test"])
    c50.EXPECT_TEST = dict(c.PINS["expect_test"])
    c50.EXPECT_POS = dict(c.PINS["expect_pos"])
    c50.EXPECT_VAL = dict(c.PINS["expect_val"])


patch_vendor()


# ================================================================== pairs + losses (DESIGN 3.1)
def all_pairs(y, age):
    """F-B pairs: all (CI+, CI-) with |age gap| <= 2 y in the fit set, cross-site included (core0149.age_pairs)."""
    return c50.cc49.age_pairs(np.asarray(y, int), np.asarray(age, float), HP["pair_gap"])


def within_pairs(y, age, site):
    """{site: (pi, pj)} within-site age-matched pairs (fit-set row indices), sites in SITES order."""
    y, age, site = np.asarray(y, int), np.asarray(age, float), np.asarray(site).astype(str)
    out = {}
    for e in c.SITES:
        m = np.flatnonzero(site == e)
        if m.size == 0:
            continue
        pi, pj = c50.cc49.age_pairs(y[m], age[m], HP["pair_gap"])
        if len(pi):
            out[e] = (m[pi], m[pj])
    return out


def jackknife_sd(l, pos):
    """Leave-one-positive-out jackknife SD of the mean pair loss R = mean(l) (pairs share positives).
    l: per-pair losses (detached), pos: positive row index of each pair. 0 if < 2 positives."""
    l = np.asarray(l, np.float64)
    uq, inv = np.unique(np.asarray(pos), return_inverse=True)
    n = uq.size
    if n < 2:
        return 0.0
    Sq = np.bincount(inv, weights=l, minlength=n)
    nq = np.bincount(inv, minlength=n).astype(np.float64)
    Rm = (l.sum() - Sq) / (l.size - nq)
    return float(math.sqrt((n - 1) / n * float(((Rm - Rm.mean()) ** 2).sum())))


class PairLoss:
    """kind 'fb'  : mean softplus(-(s_i - s_j)) over ALL age-matched pairs (= head0150.loss_fn('pairwise')).
       kind 'sirp': 1/2 (R_1 + R_2) + beta [ |R_1 - R_2| - c sigma_Delta ]_+^2 over WITHIN-site pairs, equal site
                    weights; sigma_e = jackknife SD (stop-gradient, recomputed every call). One site -> R_e."""

    def __init__(self, kind, y, age, site, beta=0.0, c_noise=0.0, device="cpu"):
        import torch
        self.kind, self.beta, self.c = kind, float(beta), float(c_noise)
        if kind == "fb":
            pi, pj = all_pairs(y, age)
            self.pi, self.pj = (torch.from_numpy(pi.astype(np.int64)).to(device),
                                torch.from_numpy(pj.astype(np.int64)).to(device))
            self.n_pairs = int(len(pi))
        elif kind == "sirp":
            wp = within_pairs(y, age, site)
            if len(wp) > 2:
                c.refuse("SIRP closed form is for two training sites (LOSO)", 2)
            self.sites = list(wp)
            self.pairs = [(torch.from_numpy(wp[e][0].astype(np.int64)).to(device),
                           torch.from_numpy(wp[e][1].astype(np.int64)).to(device), wp[e][0]) for e in self.sites]
            self.n_pairs = int(sum(len(p[2]) for p in self.pairs))
        else:
            raise ValueError(kind)
        self.last = {}

    def __call__(self, s):
        import torch
        import torch.nn.functional as F
        if self.kind == "fb":
            return F.softplus(-(s[self.pi] - s[self.pj])).mean() if self.n_pairs else s.sum() * 0.0
        Rs, sig = [], []
        for pi, pj, pos in self.pairs:
            lv = F.softplus(-(s[pi] - s[pj]))
            Rs.append(lv.mean())
            sig.append(jackknife_sd(lv.detach().cpu().numpy(), pos))
        if not Rs:
            return s.sum() * 0.0
        if len(Rs) == 1:
            self.last = {"R": [float(Rs[0].detach())], "gap": None, "sigma_delta": None, "hinge": 0.0}
            return Rs[0]
        mean_r = 0.5 * (Rs[0] + Rs[1])
        gap = torch.abs(Rs[0] - Rs[1])
        sd = math.sqrt(sig[0] ** 2 + sig[1] ** 2)
        h = torch.clamp(gap - self.c * sd, min=0.0)
        self.last = {"R": [float(Rs[0].detach()), float(Rs[1].detach())], "gap": float(gap.detach()),
                     "sigma_delta": sd, "hinge": float(h.detach())}
        return mean_r + self.beta * h ** 2 if self.beta != 0.0 else mean_r


def loss_from_cfg(cfg, y, age, site, device="cpu"):
    if cfg["loss"] == "fb":
        return PairLoss("fb", y, age, site, device=device)
    return PairLoss("sirp", y, age, site, cfg["beta"], cfg["c"], device=device)


# ================================================================== F-B-architecture trainer (P1, P1-a, F-B mode)
def fit_attn(H, M, y, age, site, cfg, seed, device="cpu"):
    """= head0150.fit_head with the loss swapped (cfg {'loss': 'fb'} on CPU reproduces it bit for bit; selftest).
    device 'cuda:0' (arms only, after the free-VRAM check): training on the GPU; the trained model is moved back to
    the CPU and the fit / test scores are computed on the CPU (scoring device-independent beyond the weights)."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    y = np.asarray(y, int)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("fit labels must contain both classes")
    mu, sd = hd.zstats(H, M)
    Hc = torch.from_numpy(hd._apply(H, M, mu, sd))
    Mc = torch.from_numpy(np.asarray(M, bool))
    Ht, Mt = Hc.to(device), Mc.to(device)
    L = loss_from_cfg(cfg, y, age, site, device)
    model = hd.make_head(seed, H.shape[-1]).to(device)       # CPU init (manual_seed) then moved: same init values
    opt = torch.optim.Adam(model.parameters(), lr=hd.LR, weight_decay=hd.WD)
    for _ in range(hd.EPOCHS):
        opt.zero_grad(set_to_none=True)
        s, _w = model(Ht, Mt)
        loss = L(s)
        loss.backward()
        opt.step()
    model = model.cpu()
    model.eval()
    Lc = L if str(device) == "cpu" else loss_from_cfg(cfg, y, age, site, "cpu")
    with torch.no_grad():
        s, _w = model(Hc, Mc)
        Lc(s)
    L = Lc
    return {"arch": "attn", "model": model, "mu": mu, "sd": sd, "fit_score": s.numpy().astype(np.float64),
            "n_pairs": L.n_pairs, "final_loss": float(loss.detach()), "diag": dict(L.last)}


def predict_attn(fit, H, M):
    return hd.predict(fit, H, M)[0]


# ================================================================== SRAP (DESIGN 3.2)
def present_stages(M, ST, m):
    """[N, 5] bool: stage k has >= m selected usable epochs in the night."""
    M = np.asarray(M, bool)
    ST = np.asarray(ST)
    cnt = np.stack([(M & (ST == k)).sum(1) for k in range(NST)], 1)
    return cnt >= int(m)


def make_srap(seed, dim, tau, learn_pi):
    import torch
    import torch.nn as nn
    base = hd.make_head(seed, dim)            # torch.manual_seed(seed) + F-B init of u, v (global head)

    class SRAP(nn.Module):
        def __init__(self):
            super().__init__()
            self.u, self.v = base.u, base.v
            self.tied = not (tau > 0)
            self.learn_pi = bool(learn_pi)
            if not self.tied:
                self.du = nn.Parameter(torch.zeros(NST, dim, dtype=torch.float64))
                self.dv = nn.Parameter(torch.zeros(NST, dim, dtype=torch.float64))
                self.db = nn.Parameter(torch.zeros(NST, dtype=torch.float64))
            if self.learn_pi:
                self.rho = nn.Parameter(torch.zeros(NST, dtype=torch.float64))

        def global_params(self):
            return [self.u.weight, self.u.bias, self.v.weight, self.v.bias]

        def local_params(self):
            out = [] if self.tied else [self.du, self.dv, self.db]
            return out + ([self.rho] if self.learn_pi else [])

        def pi(self):
            if self.learn_pi:
                return torch.softmax(self.rho, 0)
            return torch.full((NST,), 1.0 / NST, dtype=torch.float64, device=self.u.weight.device)

        def forward(self, H, M, ST, PR):
            U = self.u.weight.expand(NST, -1) if self.tied else self.u.weight + self.du
            V = self.v.weight.expand(NST, -1) if self.tied else self.v.weight + self.dv
            ks = torch.arange(NST, device=H.device)
            Mk = M[:, None, :] & (ST[:, None, :] == ks[None, :, None]) & PR[:, :, None]
            has = Mk.any(-1)
            a = torch.einsum("ned,kd->nke", H, U) + self.u.bias
            a = a.masked_fill(~Mk, float("-inf"))
            a = torch.where(has[..., None], a, torch.zeros_like(a))
            w = torch.softmax(a, dim=-1) * has[..., None]
            pooled = torch.einsum("nke,ned->nkd", w, H)
            sk = (pooled * V[None]).sum(-1) + self.v.bias
            if not self.tied:
                sk = sk + self.db
            pit = self.pi()[None, :] * has
            pit = pit / pit.sum(1, keepdim=True)
            return (pit * sk).sum(1), w, pit

    return SRAP()


def _srap_tensors(H, M, ST, mu, sd, m, device="cpu"):
    import torch
    PR = present_stages(M, ST, m)
    T = (torch.from_numpy(hd._apply(H, M, mu, sd)), torch.from_numpy(np.asarray(M, bool)),
         torch.from_numpy(np.asarray(ST, np.int64)), torch.from_numpy(PR))
    return tuple(x.to(device) for x in T), PR


def fit_srap(H, M, ST, y, age, site, cfg, seed, device="cpu"):
    """cfg: loss ('fb'|'sirp', beta, c), tau (0 = tied), alpha, learn_pi, m. device as fit_attn (train on device,
    score on CPU)."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    y = np.asarray(y, int)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("fit labels must contain both classes")
    mu, sd = hd.zstats(H, M)
    T, PR = _srap_tensors(H, M, ST, mu, sd, cfg["m"], device)
    if not PR.any(1).all():
        c.refuse("a usable fit night has no stage with >= m epochs", 5)
    L = loss_from_cfg(cfg, y, age, site, device)
    tau, alpha = float(cfg["tau"]), float(cfg["alpha"])
    model = make_srap(seed, H.shape[-1], tau, cfg["learn_pi"]).to(device)
    groups = [{"params": model.global_params(), "weight_decay": hd.WD}]
    if model.local_params():
        groups.append({"params": model.local_params(), "weight_decay": 0.0})
    opt = torch.optim.Adam(groups, lr=hd.LR)
    lam = 1.0 / (2.0 * tau * tau) if tau > 0 else 0.0
    for _ in range(hd.EPOCHS):
        opt.zero_grad(set_to_none=True)
        s, _w, _p = model(*T)
        loss = L(s)
        if not model.tied:
            loss = loss + lam * ((model.du ** 2).sum() + (model.dv ** 2).sum() + (model.db ** 2).sum())
        if model.learn_pi and alpha != 1.0:
            loss = loss - (alpha - 1.0) * torch.log_softmax(model.rho, 0).sum()
        loss.backward()
        opt.step()
    model = model.cpu()
    model.eval()
    if str(device) != "cpu":
        T, _PR = _srap_tensors(H, M, ST, mu, sd, cfg["m"], "cpu")
        L = loss_from_cfg(cfg, y, age, site, "cpu")
    with torch.no_grad():
        s, _w, _p = model(*T)
        L(s)
        pi = model.pi().numpy().copy()
        dmax = 0.0 if model.tied else float(max(model.du.abs().max(), model.dv.abs().max(), model.db.abs().max()))
    return {"arch": "srap", "model": model, "mu": mu, "sd": sd, "m": int(cfg["m"]),
            "fit_score": s.numpy().astype(np.float64), "n_pairs": L.n_pairs, "final_loss": float(loss.detach()),
            "diag": {**L.last, "pi": pi.tolist(), "delta_max_abs": dmax}}


def predict_srap(fit, H, M, ST):
    import torch
    T, _PR = _srap_tensors(H, M, ST, fit["mu"], fit["sd"], fit["m"])
    with torch.no_grad():
        s, _w, _p = fit["model"](*T)
    return s.numpy().astype(np.float64)


# ================================================================== arm configurations (DESIGN 3.3; locked)
def arm_cfg(arm, tau=None, alpha=None):
    m = HP["m_min_epochs"]
    sirp = {"loss": "sirp", "beta": HP["P1"]["beta"], "c": HP["P1"]["c"]}
    if arm == "FBH":
        return {"arch": "attn", "loss": "fb"}
    if arm == "P1":
        return {"arch": "attn", **sirp}
    if arm == "P1a":
        return {"arch": "attn", "loss": "sirp", "beta": HP["P1a"]["beta"], "c": HP["P1a"]["c"]}
    if arm == "SRAP0":
        return {"arch": "srap", "loss": "fb", "tau": 0.0, "alpha": 1.0, "learn_pi": False, "m": m}
    if arm == "P4":
        return {"arch": "srap", "loss": "fb", "tau": tau, "alpha": alpha, "learn_pi": True, "m": m}
    if arm == "P1P4":
        return {"arch": "srap", **sirp, "tau": tau, "alpha": alpha, "learn_pi": True, "m": m}
    raise ValueError(arm)


def fit_any(cfg, H, M, ST, y, age, site, seed, device="cpu"):
    if cfg["arch"] == "attn":
        return fit_attn(H, M, y, age, site, cfg, seed, device)
    return fit_srap(H, M, ST, y, age, site, cfg, seed, device)


def predict_any(fit, H, M, ST):
    return predict_attn(fit, H, M) if fit["arch"] == "attn" else predict_srap(fit, H, M, ST)


def select_cfg(inner_vals):
    """inner_vals {(tau, alpha): mean inner auroc_age} -> chosen (tau, alpha). Max; ties (<= 1e-12) -> smaller tau,
    then larger alpha (DESIGN 3.4)."""
    best = max(inner_vals.values())
    cands = [k for k, v in inner_vals.items() if v >= best - c.TIE_TOL]
    return sorted(cands, key=lambda k: (k[0], -k[1]))[0]


# ================================================================== world
def emb_path(emb_root, f, e, s):
    return Path(emb_root) / "work" / "emb" / f / e / f"seed{s}.npy"


def load_world(a, need_nights=False):
    c.check_md5(a.split, c.PINS["split_md5"], "split")
    sp = c50.load_split_checked(a.split)
    order = [n for n, _ in c50.all_nights(sp)]
    site = np.asarray([s for _, s in c50.all_nights(sp)])
    c.check_md5(a.a1_oof, c.PINS["a1_oof_md5"], "0148 A1 OOF")
    c.assert_no_banned(c.npz_keys(a.a1_oof), "0148 A1 OOF")
    lab = c50.load_labels(a.a1_oof, c.PINS["a1_oof_md5"], sp)
    y = np.asarray([lab[n][0] for n in order], int)
    age = np.asarray([lab[n][1] for n in order], float)
    if not np.array_equal(np.asarray([lab[n][2] for n in order]), site):
        c.refuse("A1 OOF site column != split", 5)
    c.check_md5(a.score_pool, c.PINS["score_pool_md5"], "score_pool")
    spa = c.sc.load_age_auc(a.score_pool, prefer_vendor=c.selftest_mode())
    spmod, spmeta = c.import_score_pool(a.score_pool)
    c.check_md5(a.demo, c.PINS["demo_md5"], "demographics")
    ids_by_site = {s: list(sp["rounds"][s]["test"]) for s in c.SITES}
    yd, aged, sited, dinfo = c.load_demo_labels(a.demo, spmod, ids_by_site)
    if not np.array_equal(sited, site):
        c.refuse("demographics night order != split order", 5)
    if not np.array_equal(yd, y):
        c.refuse("A1 OOF labels (head training) != demographics labels (scoring)", 5)
    man = Path(a.d150) / "work" / "cache" / "manifest.npz"
    c.check_md5(man, c.PINS["manifest_md5"], "0150 cache manifest")
    z = c.load_npz_checked(man, "0150 cache manifest")
    if str(z["schema"]) != "0150_manifest_v1":
        c.refuse("0150 manifest schema", 5)
    if [str(x) for x in z["night_ids"].tolist()] != order:
        c.refuse("0150 manifest night order != split order", 5)
    W = {"sp": sp, "order": order, "site": site, "y": y, "age": age, "yd": yd, "aged": aged, "spa": spa,
         "spmeta": spmeta, "dinfo": dinfo, "usable": np.asarray(z["usable"], bool), "n_sel": np.asarray(z["n_sel"], int),
         "nmd5": [str(x) for x in z["md5"].tolist()], "pos": {n: i for i, n in enumerate(order)},
         "nights_dir": Path(a.d150) / "work" / "cache" / "nights"}
    return W


def stage_matrix(W):
    """[N, K] int8 CAISR stage of each selected epoch (-1 = pad), row-aligned with the 0160 embeddings."""
    ST = np.full((len(W["order"]), K), -1, np.int8)
    for i, n in enumerate(W["order"]):
        p = W["nights_dir"] / f"{n}.npz"
        if not p.is_file():
            c.refuse("0150 cache night missing", 5)
        if c.md5(p) != W["nmd5"][i]:
            c.refuse("0150 cache night md5 != manifest", 5)
        with c.load_npz_checked(p, "0150 cache night") as z:
            if str(z["schema"]) != "0150_eeg_v1":
                c.refuse("0150 cache night schema", 5)
            ns, un = int(z["n_sel"]), bool(z["usable_night"])
            if ns != int(W["n_sel"][i]) or un != bool(W["usable"][i]):
                c.refuse("cache night n_sel / usable != manifest", 5)
            st = np.asarray(z["sel_stage"], np.int8)
        if st.size != ns or (ns and (st.min() < 0 or st.max() > NST - 1)):
            c.refuse("cache sel_stage malformed", 5)
        ST[i, :ns] = st
    return ST


def load_prep(W):
    j = c.read_json(c.P("results", "prep_0167.json"), "prep_0167.json")
    p = c.P("work", "prep", "stages_0167.npz")
    c.check_md5(p, j["stages_npz_md5"], "stages_0167.npz")
    z = c.load_npz_checked(p, "stages_0167.npz")
    if not (np.array_equal(z["usable"], W["usable"]) and np.array_equal(z["n_sel"], W["n_sel"])):
        c.refuse("prep stages != manifest", 5)
    return np.asarray(z["ST"], np.int8), j


def fold_sets(W, f):
    fit_ids, te_ids = c50.fold_lists(W["sp"], f)
    fit_idx = np.asarray([W["pos"][n] for n in fit_ids if W["usable"][W["pos"][n]]], int)
    te_idx = np.asarray([W["pos"][n] for n in te_ids], int)
    return fit_idx, te_idx


def masks_for(nsel_rows, use_rows):
    M = np.zeros((len(nsel_rows), K), bool)
    for i, (k, u) in enumerate(zip(nsel_rows, use_rows)):
        if u:
            M[i, :int(k)] = True
    return M


# ================================================================== workers (spawn; 4 torch threads each)
_W = {}


def _winit():
    import torch
    _W["torch"] = c.torch_cpu_guard(torch)


def _dev():
    return "cuda:0" if os.environ.get("DEVICE_0167", "cpu") == "cuda" else "cpu"


def _vram_peak():
    if _dev() == "cpu":
        return None
    import torch
    return {"max_allocated_mb": round(torch.cuda.max_memory_allocated(0) / 2 ** 20, 1),
            "max_reserved_mb": round(torch.cuda.max_memory_reserved(0) / 2 ** 20, 1)}


def run_tasks(fn, tasks, workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    if workers == 1 and _dev() == "cpu":
        _winit()
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_winit) as ex:
        return list(ex.map(fn, tasks))


def _load_E(t):
    E = np.load(t["emb"], mmap_mode="r", allow_pickle=False)
    if E.shape[1:] != (K, E.shape[2]) or E.shape[0] != len(t["usable"]):
        c.refuse("embedding file shape != [N, 128, D]", 5)
    return E


def _block(E, idx, t):
    H = np.asarray(E[idx]).astype(np.float64)
    M = masks_for(t["n_sel"][idx], t["usable"][idx])
    return H, M, t["ST"][idx]


def _full_fit(E, t, cfg):
    fi = t["fit_idx"]
    H, M, S = _block(E, fi, t)
    fit = fit_any(cfg, H, M, S, t["y"][fi], t["age"][fi], t["site"][fi], t["seed"], _dev())
    te = t["te_idx"]
    Ht, Mt, St = _block(E, te, t)            # full test block (0150 / 0160 batch composition), unusable masked after
    use = t["usable"][te]
    out = np.full(len(te), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        st_ = predict_any(fit, Ht, Mt, St)
    out[use] = st_[use]
    return {"te": out, "fit": fit["fit_score"], "n_pairs": fit["n_pairs"], "loss": fit["final_loss"], "diag": fit["diag"]}


def _task_refgate(t):
    t0 = time.time()
    E = _load_E(t)
    if _dev() != "cpu":
        c.refuse("refgate must run on the CPU (F-B 1e-12 gate on the frozen embeddings)", 2)
    r = _full_fit(E, t, arm_cfg("FBH"))
    return {"fold": t["fold"], "enc": t["enc"], "seed": t["seed"], **r, "sec": round(time.time() - t0, 2)}


def _task_phaseA(t):
    t0 = time.time()
    E = _load_E(t)
    res = {a: _full_fit(E, t, arm_cfg(a)) for a in ("P1", "P1a", "SRAP0")}
    inner = {}
    for arm in ("P4", "P1P4"):
        for tau, alpha in HP["P4_grid"]:
            cfg = arm_cfg(arm, tau, alpha)
            for (e_tr, e_va), (tr, va) in t["inner"].items():
                H, M, S = _block(E, tr, t)
                fit = fit_any(cfg, H, M, S, t["y"][tr], t["age"][tr], t["site"][tr], t["seed"], _dev())
                Hv, Mv, Sv = _block(E, va, t)
                inner[(arm, tau, alpha, e_tr, e_va)] = {"fit": fit["fit_score"], "va": predict_any(fit, Hv, Mv, Sv)}
    return {"fold": t["fold"], "enc": t["enc"], "seed": t["seed"], "res": res, "inner": inner,
            "sec": round(time.time() - t0, 2), "device": _dev(), "vram_peak": _vram_peak()}


def _task_phaseB(t):
    t0 = time.time()
    E = _load_E(t)
    res = {arm: _full_fit(E, t, arm_cfg(arm, *t["chosen"][arm])) for arm in ("P4", "P1P4")}
    return {"fold": t["fold"], "enc": t["enc"], "seed": t["seed"], "res": res, "sec": round(time.time() - t0, 2),
            "device": _dev(), "vram_peak": _vram_peak()}


def base_task(W, ST, emb_root, f, e, s):
    fit_idx, te_idx = fold_sets(W, f)
    return {"fold": f, "enc": e, "seed": s, "emb": str(emb_path(emb_root, f, e, s)), "fit_idx": fit_idx,
            "te_idx": te_idx, "usable": W["usable"], "n_sel": W["n_sel"], "ST": ST, "y": W["y"], "age": W["age"],
            "site": W["site"]}


def inner_plan(W, f):
    """{(train_site, val_site): (train_idx, val_idx)} within the outer fit set; the held-out site f never appears."""
    fit_idx, _ = fold_sets(W, f)
    tr_sites = [s for s in c.SITES if s != f]
    out = {}
    for a_, b_ in ((tr_sites[0], tr_sites[1]), (tr_sites[1], tr_sites[0])):
        out[(a_, b_)] = (fit_idx[W["site"][fit_idx] == a_], fit_idx[W["site"][fit_idx] == b_])
    for (a_, b_), (tr, va) in out.items():
        if f in (a_, b_) or (W["site"][tr] == f).any() or (W["site"][va] == f).any():
            c.refuse("inner selection would touch the held-out site", 2)
    return out


def collect(res_list, W, f, key, sub=None):
    fit_idx, te_idx = fold_sets(W, f)
    E_, S_ = c.encs(), c.seeds()
    te = np.full((len(te_idx), len(E_), len(S_)), np.nan)
    fi = np.full((len(fit_idx), len(E_), len(S_)), np.nan)
    diags, pairs = [], []
    for r in res_list:
        if r["fold"] != f:
            continue
        x = r if sub is None else r["res"][sub]
        ei, si = E_.index(r["enc"]), S_.index(r["seed"])
        te[:, ei, si], fi[:, ei, si] = x["te"], x["fit"]
        diags.append(x.get("diag", {}))
        pairs.append(x["n_pairs"])
    rB, per = c50.branch_rank(te, fi)
    return rB, per, te, fi, diags, pairs


def full_scores(W, per_fold):
    out = np.full(len(W["order"]), np.nan)
    for f, (rB, te_idx) in per_fold.items():
        out[te_idx] = rB
    return out


def summarize_diags(diags):
    d = {}
    gaps = [x["gap"] for x in diags if x.get("gap") is not None]
    if gaps:
        d["train_gap_mean"] = float(np.mean(gaps))
        d["train_gap_max"] = float(np.max(gaps))
        d["sigma_delta_mean"] = float(np.mean([x["sigma_delta"] for x in diags if x.get("sigma_delta") is not None]))
        d["hinge_active_frac"] = float(np.mean([x["hinge"] > 0 for x in diags]))
        R = np.asarray([x["R"] for x in diags if len(x.get("R", [])) == 2])
        d["train_risk_by_site_mean"] = R.mean(0).tolist() if R.size else None
    pis = [x["pi"] for x in diags if "pi" in x]
    if pis:
        P_ = np.asarray(pis)
        d["pi_mean_by_stage"] = dict(zip(c.STAGES, P_.mean(0).tolist()))
        d["pi_min_by_stage"] = dict(zip(c.STAGES, P_.min(0).tolist()))
        d["pi_max_by_stage"] = dict(zip(c.STAGES, P_.max(0).tolist()))
        d["delta_max_abs_max"] = float(max(x["delta_max_abs"] for x in diags))
    return d


# ================================================================== commands
def _emb_root(a):
    return a.emb_root or a.d160


def cmd_prep(a):
    t0 = time.time()
    c.guards(1)
    out_json = c.P("results", "prep_0167.json")
    c.check_out(out_json)
    c.check_out(c.P("work", "prep", "stages_0167.npz"))
    W = load_world(a)
    ST = stage_matrix(W)
    root = _emb_root(a)
    n_ok = 0
    for f in c.FOLDS:
        for e in c.encs():
            for s in c.seeds():
                p = emb_path(root, f, e, s)
                if not p.is_file():
                    c.refuse(f"0160 embedding missing: work/emb/{f}/{e}/seed{s}.npy (fallback: LAUNCH --reembed-cpu)", 5)
                c.check_md5(p, c.PINS["emb_md5"][f][f"{e}/seed{s}"], f"0160 embedding {f}/{e}/seed{s}")
                n_ok += 1
    m = c.save_npz_once(c.P("work", "prep", "stages_0167.npz"), ST=ST, usable=W["usable"], n_sel=W["n_sel"])
    use = W["usable"]
    usable_by_site = {s: int(use[W["site"] == s].sum()) for s in c.SITES}
    if usable_by_site != {k: int(v) for k, v in c.PINS["expect_usable"].items()}:
        c.refuse(f"usable nights by site {usable_by_site} != 0160 {c.PINS['expect_usable']}", 5)
    M = masks_for(W["n_sel"], use)
    PR = present_stages(M, ST, HP["m_min_epochs"])
    stages = {}
    for s in c.SITES:
        r = (W["site"] == s) & use
        cnt = np.stack([(M[r] & (ST[r] == k)).sum(1) for k in range(NST)], 1)
        npres = PR[r].sum(1)
        stages[s] = {"frac_nights_stage_present_ge_m": dict(zip(c.STAGES, PR[r].mean(0).round(6).tolist())),
                     "mean_selected_epochs_by_stage": dict(zip(c.STAGES, cnt.mean(0).round(4).tolist())),
                     "n_nights_by_n_present_stages": {str(k): int((npres == k).sum()) for k in range(NST + 1)}}
    if not PR[use].any(1).all():
        c.refuse("some usable night has no stage with >= m epochs", 5)
    out = {"exp": c.EXP, "step": "prep", "version": VERSION, "usable_by_site": usable_by_site,
           "labels_a1_equal_demographics": True, "demographics": W["dinfo"], "score_pool": W["spmeta"],
           "stage_codes": list(c.STAGES), "m_min_epochs": HP["m_min_epochs"], "stages_by_site": stages,
           "emb_root_kind": "reembed" if a.emb_root else "0160", "emb_files_md5_ok": n_ok,
           "stages_npz_md5": m, "elapsed_s": round(time.time() - t0, 1), "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    c.log(f"prep ok: {n_ok} embedding files md5 ok, stages written; JSON md5 {j}")
    return 0


def load_blend(W, path):
    c.check_md5(path, c.PINS["blend_md5"], "0150 blend_0150.npz")
    z = c.load_npz_checked(path, "0150 blend_0150.npz")
    ids = [str(x) for x in z["night_ids"].tolist()]
    ix = {n: i for i, n in enumerate(ids)}
    if len(ix) != len(ids) or set(ix) != set(W["order"]):
        c.refuse("blend_0150 night set != split", 5)
    rB = np.asarray(z["rB__fb"], float)[[ix[n] for n in W["order"]]]
    if int((~np.isfinite(rB)).sum()) != int(c.PINS["fb_nan_count"]):
        c.refuse("0150 F-B NaN count != pinned", 5)
    return rB


def score_one(W, rB, draws):
    return c.sc.arm_ssm_boot(W["spa"], W["yd"], np.where(np.isfinite(rB), rB, 0.5), W["aged"], W["site"], draws)


def point_scores(W, rB):
    s = np.where(np.isfinite(rB), rB, 0.5)
    v = {f: float(W["spa"].age_auc(W["yd"][W["site"] == f], s[W["site"] == f], W["aged"][W["site"] == f]))
         for f in c.SITES}
    v["ssm"] = 0.5 * (v["I0006"] + v["I0002"])
    return v


def cmd_refgate(a):
    t0 = time.time()
    w = c.guards(a.workers)
    out_json = c.P("results", "refgate_0167.json")
    c.check_out(out_json)
    W = load_world(a)
    ST, _pj = load_prep(W)
    rB50 = load_blend(W, a.blend)
    exp = c.PINS["fb0150"]
    g1v = point_scores(W, rB50)
    g1 = {k: {"got": g1v[k], "pinned": exp[k], "abs_diff": abs(g1v[k] - exp[k])} for k in ("ssm",) + c.SITES}
    g1_pass = all(v["abs_diff"] <= c.REPRO_TOL for v in g1.values())
    c.log(f"refgate G1 (frozen blend rB__fb): SSM {g1v['ssm']:.15f} vs {exp['ssm']:.15f} -> {'PASS' if g1_pass else 'FAIL'}")
    tasks = [base_task(W, ST, _emb_root(a), f, e, s) for f in c.FOLDS for e in c.encs() for s in c.seeds()]
    for f in c.FOLDS:
        c.check_out(c.P("work", "refgate", f"fbh__{f}.npz"))
    c.log(f"refgate G2: {len(tasks)} F-B refits with the 0167 trainer (F-B mode), workers {w}")
    res = run_tasks(_task_refgate, tasks, w)
    per, folds = {}, {}
    for f in c.FOLDS:
        rB, perseed, te, fi, _d, pairs = collect(res, W, f, None)
        _fi, te_idx = fold_sets(W, f)
        per[f] = (rB, te_idx)
        ref = rB50[te_idx]
        nan_same = bool(np.array_equal(np.isnan(rB), np.isnan(ref)))
        ok = np.isfinite(ref) & np.isfinite(rB)
        mx = float(np.abs(rB[ok] - ref[ok]).max()) if ok.any() else 0.0
        mz = c.save_npz_once(c.P("work", "refgate", f"fbh__{f}.npz"), te_idx=te_idx, rB=rB, rB_per_seed=perseed,
                             test_score=te, fit_score=fi)
        folds[f] = {"rB_max_abs_diff_vs_blend": mx, "rB_bitwise_vs_blend": bool(np.array_equal(rB, ref, equal_nan=True)),
                    "nan_pattern_same": nan_same, "n_pairs_range": [int(min(pairs)), int(max(pairs))], "npz_md5": mz}
    g2v = point_scores(W, full_scores(W, per))
    g2_pass = (all(v["nan_pattern_same"] and v["rB_max_abs_diff_vs_blend"] <= c.REPRO_TOL for v in folds.values())
               and abs(g2v["ssm"] - exp["ssm"]) <= c.REPRO_TOL)
    ok = bool(g1_pass and g2_pass)
    out = {"exp": c.EXP, "step": "refgate", "version": VERSION, "pass": ok, "tol": c.REPRO_TOL,
           "device": "cpu (forced in every --device mode; DESIGN addendum A1)",
           "G1_frozen_blend": {"pass": g1_pass, "values": g1},
           "G2_trainer_fb_mode": {"pass": bool(g2_pass), "folds": folds, "ssm": g2v["ssm"],
                                  "ssm_abs_diff": abs(g2v["ssm"] - exp["ssm"]), "per_site": {s: g2v[s] for s in c.SITES}},
           "workers": w, "task_sec": [r["sec"] for r in res], "elapsed_s": round(time.time() - t0, 1),
           "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    c.log(f"refgate {'PASS' if ok else 'FAIL'}: G1 {g1_pass}, G2 {g2_pass} (SSM {g2v['ssm']:.15f}); JSON md5 {j}")
    if not ok:
        c.refuse("REPRODUCTION GATE FAILED: F-B SSM 0.776075 not reproduced to 1e-12 -> STOP, no arm is fitted", 7)
    return 0


def cmd_arms(a):
    t0 = time.time()
    w = c.guards(a.workers)
    gate = c.read_json(c.P("results", "refgate_0167.json"), "refgate_0167.json")
    if gate.get("pass") is not True:
        c.refuse("reproduction gate did not pass: arms are not fitted", 7)
    out_json = c.P("results", "arms_fit_0167.json")
    c.check_out(out_json)
    W = load_world(a)
    ST, _pj = load_prep(W)
    for f in c.FOLDS:
        for arm in c.ARMS_PRIMARY + c.ARMS_SECONDARY:
            c.check_out(c.P("work", "arms", f"{arm}__{f}.npz"))
    tasks = []
    for f in c.FOLDS:
        plan = inner_plan(W, f)
        for e in c.encs():
            for s in c.seeds():
                t = base_task(W, ST, _emb_root(a), f, e, s)
                t["inner"] = plan
                tasks.append(t)
    devA = c.decide_device(a.device, "arms_phaseA", w)
    c.log(f"arms phase A: {len(tasks)} encoder tasks (P1, P1-a, SRAP-0 + inner grid for P4 / P1P4), workers {w}, "
          f"device {devA['device']}")
    resA = run_tasks(_task_phaseA, tasks, w)
    chosen, inner_rep = {}, {}
    for f in c.FOLDS:
        plan = inner_plan(W, f)
        chosen[f], inner_rep[f] = {}, {}
        for arm in ("P4", "P1P4"):
            vals = {}
            for tau, alpha in HP["P4_grid"]:
                per_dir = {}
                for (e_tr, e_va), (tr, va) in plan.items():
                    E_, S_ = c.encs(), c.seeds()
                    te = np.full((len(va), len(E_), len(S_)), np.nan)
                    fi = np.full((len(tr), len(E_), len(S_)), np.nan)
                    for r in resA:
                        if r["fold"] == f:
                            x = r["inner"][(arm, tau, alpha, e_tr, e_va)]
                            te[:, E_.index(r["enc"]), S_.index(r["seed"])] = x["va"]
                            fi[:, E_.index(r["enc"]), S_.index(r["seed"])] = x["fit"]
                    rb, _ = c50.branch_rank(te, fi)
                    per_dir[f"{e_tr}->{e_va}"] = float(W["spa"].age_auc(W["yd"][va], rb, W["aged"][va]))
                vals[(tau, alpha)] = float(np.mean(list(per_dir.values())))
                inner_rep[f][f"{arm}|tau={tau}|alpha={alpha}"] = {"inner_auroc_age_by_direction": per_dir,
                                                                    "inner_mean": vals[(tau, alpha)]}
            chosen[f][arm] = select_cfg(vals)
        c.log(f"arms inner selection fold {f}: P4 (tau, alpha) = {chosen[f]['P4']}, P1P4 = {chosen[f]['P1P4']}")
    tasksB = []
    for t in tasks:
        tb = {k: v for k, v in t.items() if k != "inner"}
        tb["chosen"] = chosen[t["fold"]]
        tasksB.append(tb)
    devB = c.decide_device(a.device, "arms_phaseB", w)
    c.log(f"arms phase B: {len(tasksB)} encoder tasks (P4, P1P4 refit with the chosen config), workers {w}, "
          f"device {devB['device']}")
    resB = run_tasks(_task_phaseB, tasksB, w)
    c.decide_device("cpu", "arms_phaseB", w)                 # back to CPU for the rest of this process
    rep = {}
    for f in c.FOLDS:
        _fi, te_idx = fold_sets(W, f)
        for arm, src in (("P1", resA), ("P1a", resA), ("SRAP0", resA), ("P4", resB), ("P1P4", resB)):
            rB, perseed, te, fi, diags, pairs = collect(src, W, f, None, sub=arm)
            mz = c.save_npz_once(c.P("work", "arms", f"{arm}__{f}.npz"), te_idx=te_idx, rB=rB, rB_per_seed=perseed,
                                 test_score=te, fit_score=fi)
            rep[f"{arm}__{f}"] = {"n_pairs_range": [int(min(pairs)), int(max(pairs))], "npz_md5": mz,
                                  "readings": summarize_diags(diags),
                                  "chosen_tau_alpha": list(chosen[f][arm]) if arm in chosen[f] else None}
    out = {"exp": c.EXP, "step": "arms", "version": VERSION, "hp_preregistered": HP, "units": rep,
           "inner_selection": inner_rep, "chosen": {f: {k: list(v) for k, v in d.items()} for f, d in chosen.items()},
           "workers": w, "task_sec_phaseA": [r["sec"] for r in resA], "task_sec_phaseB": [r["sec"] for r in resB],
           "device_decisions": {"phaseA": devA, "phaseB": devB},
           "device_by_task": {"phaseA": sorted({r["device"] for r in resA}), "phaseB": sorted({r["device"] for r in resB})},
           "vram_peak_mb_max": {"phaseA": _vmax(resA), "phaseB": _vmax(resB)},
           "elapsed_s": round(time.time() - t0, 1), "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    c.log(f"arms done in {time.time() - t0:.0f} s; JSON md5 {j}")
    return 0


def _vmax(res):
    v = [r["vram_peak"]["max_allocated_mb"] for r in res if r.get("vram_peak")]
    return max(v) if v else None


def _f6(x):
    return "NA" if x is None else f"{x:+.6f}"


def cmd_score(a):
    t0 = time.time()
    c.guards(1)
    gate = c.read_json(c.P("results", "refgate_0167.json"), "refgate_0167.json")
    if gate.get("pass") is not True:
        c.refuse("reproduction gate did not pass", 7)
    fitj = c.read_json(c.P("results", "arms_fit_0167.json"), "arms_fit_0167.json")
    out_json, out_md = c.P("results", "score_0167.json"), c.P("results", "score_0167.md")
    c.check_out(out_json)
    c.check_out(out_md)
    W = load_world(a)
    rB50 = load_blend(W, a.blend)
    draws = c.sc.boot_draws(W["site"], n_boot=c.N_BOOT, seed=c.BOOT_SEED)
    fb = score_one(W, rB50, draws)
    if abs(fb["point_ssm"] - c.PINS["fb0150"]["ssm"]) > c.REPRO_TOL:
        c.refuse("F-B SSM drifted between refgate and score", 7)
    arms = {}
    for arm in c.ARMS_PRIMARY + c.ARMS_SECONDARY:
        per = {}
        for f in c.FOLDS:
            p = c.P("work", "arms", f"{arm}__{f}.npz")
            c.check_md5(p, fitj["units"][f"{arm}__{f}"]["npz_md5"], f"{arm}__{f}.npz")
            z = c.load_npz_checked(p, f"{arm}__{f}.npz")
            per[f] = (np.asarray(z["rB"], float), np.asarray(z["te_idx"], int))
        rB = full_scores(W, per)
        if not np.array_equal(np.isnan(rB), np.isnan(rB50)):
            c.refuse(f"{arm}: unusable-night pattern != F-B", 5)
        arms[arm] = rB
    table = []
    base = {"arm": "F-B (0150, frozen)", "role": "comparator", "ssm": fb["point_ssm"],
            "auroc_age": {s: fb["point_auroc_age"][s] for s in c.SITES}, "pooled_auroc_age": fb["point_auroc_age"]["pooled"],
            "ssm_ci80": [r165.pctl(fb["boot_ssm"], 10), r165.pctl(fb["boot_ssm"], 90)]}
    table.append(base)
    rows = {}
    for arm, rB in arms.items():
        b = score_one(W, rB, draws)
        ct = r165.contrast_ci80(b, fb, arm, "F-B")
        primary = arm in c.ARMS_PRIMARY
        row = {"arm": arm, "role": "primary" if primary else "secondary (descriptive, no gate)",
               "ssm": b["point_ssm"], "auroc_age": {s: b["point_auroc_age"][s] for s in c.SITES},
               "pooled_auroc_age": b["point_auroc_age"]["pooled"],
               "delta_ssm": ct["delta_ssm"], "ci80": ct["ci80"], "ci_low80": ct["ci_low80"], "ci90": ct["ci90"],
               "ci95": ct["ci95"], "p_one_sided": ct["p_one_sided"], "n_boot_used": ct["n_boot_used"],
               "per_site_delta": ct["per_site_delta"],
               "verdict_CI80": ct["verdict_CI80"] if primary else "DESCRIPTIVE",
               "WIN_CI80": bool(ct["WIN_CI80"]) if primary else False}
        rows[arm] = row
        table.append(row)
    readings = {k: v["readings"] for k, v in fitj["units"].items()}
    out = {"exp": c.EXP, "step": "score", "version": VERSION,
           "gate": {"hard": "WIN iff dSSM > 0 AND CI_low80 > 0 (10th pct of paired within-site bootstrap d vs F-B)",
                    "authority": "Hongi t178u (CI80); arms Hongi OK 2026-10-30 12:31", "also_report": ["CI90", "CI95"],
                    "n_boot": c.N_BOOT, "seed": c.BOOT_SEED, "ssm": "0.5*(auroc_age I0006 + auroc_age I0002); S0001 report-only",
                    "multiplicity": "none (each primary arm gated separately; DESIGN open choice 2)"},
           "comparator": {"arm": "0150 F-B", "blend_md5": c.PINS["blend_md5"], "key": "rB__fb", "ssm": fb["point_ssm"],
                          "repro_tol": c.REPRO_TOL},
           "table": r165.clean(table), "chosen_tau_alpha": fitj["chosen"], "readings": r165.clean(readings),
           "wins_CI80": [a_ for a_, r in rows.items() if r["WIN_CI80"]],
           "elapsed_s": round(time.time() - t0, 1), "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    L = [f"# {c.EXP} — F-B + P1 (SIRP) / P4 (SRAP), CI80 hard gate", "",
         "WIN iff ΔSSM > 0 AND CI_low80 > 0 (10th pct, paired within-site bootstrap, n 2000, seed 20261021). "
         "SSM = ½(I0006 + I0002); S0001 report-only. Secondary arms are descriptive. Aggregates only.", "",
         f"Comparator 0150 F-B SSM {fb['point_ssm']:.12f} (reproduced to 1e-12).", "",
         "| arm | role | SSM | I0006 | I0002 | S0001 (r-o) | ΔSSM | CI_low80 | CI90 | CI95 | verdict |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in table:
        au = r["auroc_age"]
        L.append(f"| {r['arm']} | {r['role']} | {r['ssm']:.6f} | {au['I0006']:.6f} | {au['I0002']:.6f} | {au['S0001']:.6f} | "
                 f"{_f6(r.get('delta_ssm'))} | {_f6(r.get('ci_low80'))} | "
                 f"{'[' + _f6(r['ci90'][0]) + ', ' + _f6(r['ci90'][1]) + ']' if r.get('ci90') else 'NA'} | "
                 f"{'[' + _f6(r['ci95'][0]) + ', ' + _f6(r['ci95'][1]) + ']' if r.get('ci95') else 'NA'} | "
                 f"{r.get('verdict_CI80', 'BASELINE')} |")
    L += ["", f"Chosen (tau, alpha) per outer fold (inner selection on training sites only): {json.dumps(fitj['chosen'])}", ""]
    mdm = c.write_text_once(out_md, "\n".join(L) + "\n", W["order"])
    c.log(f"score done; CI80 wins: {out['wins_CI80'] or 'none'}; JSON md5 {j}; MD md5 {mdm}")
    return 0


import rescore_0165 as r165  # noqa: E402  (same module object as core0167.r165)


EMB_POOL_TOL = 1e-3      # DESIGN addendum A1: GPU re-embed night-mean-pooled embeddings vs frozen 0160, max abs diff


def pooled_diff(E_new, E_ref, n_sel, usable):
    """(max abs diff of night-mean-pooled embeddings, max abs diff per epoch) over usable nights; float64."""
    mp, me = 0.0, 0.0
    for i in np.flatnonzero(np.asarray(usable, bool)):
        k = int(n_sel[i])
        a_, b_ = np.asarray(E_new[i, :k], np.float64), np.asarray(E_ref[i, :k], np.float64)
        me = max(me, float(np.abs(a_ - b_).max()) if k else 0.0)
        mp = max(mp, float(np.abs(a_.mean(0) - b_.mean(0)).max()) if k else 0.0)
    return mp, me


def _task_embed_gpu(t):
    """0167 re-embed on the decided device (vendored 0150 ssl0150.load_encoder / embed, batch 512), then the
    pre-registered tolerance check against the frozen 0160 file. The result is NEVER used by the arms."""
    import torch
    import cache_0150 as cch
    import ssl0150 as ssl
    t0 = time.time()
    f, e, s_ = t["fold"], t["enc"], t["seed"]
    st = torch.load(t["ckpt"], map_location="cpu")
    c.assert_no_banned(list(st), "0150 checkpoint keys")
    meta = st.get("meta", {})
    c.assert_no_banned(list(meta), "0150 checkpoint meta keys")
    if not (meta.get("fold") == f and meta.get("family") == "ssl" and (st.get("enc_cfg") or {}).get("name") == e
            and int(st.get("seed", -1)) == int(s_)):
        c.refuse(f"checkpoint identity mismatch {f}/{e}/seed{s_}", 7)
    dev = _dev()
    enc, _st = ssl.load_encoder(t["ckpt"], dev)
    if "eeg" not in _W:
        eeg = {}
        for i, (n, u) in enumerate(zip(t["order"], t["usable"])):
            if u:
                c.assert_no_banned(c.npz_keys(Path(t["nights"]) / f"{n}.npz"), "0150 cache night")
                z = cch.load_night(t["nights"], n)
                if not bool(z["usable_night"]) or int(z["n_sel"]) != int(t["n_sel"][i]):
                    c.refuse("cache night usable / n_sel != manifest", 5)
                eeg[i] = z["eeg"]
        _W["eeg"] = eeg
    E = np.zeros((len(t["order"]), K, ssl.EMB), np.float32)
    for i, x in _W["eeg"].items():
        h = ssl.embed(enc, x, dev)
        E[i, :len(h)] = h
    out = Path(t["out"])
    c.check_out(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as fh:
        np.save(fh, E, allow_pickle=False)
    R = np.load(t["ref"], mmap_mode="r", allow_pickle=False)
    mp, me = pooled_diff(E, R, t["n_sel"], t["usable"])
    return {"fold": f, "enc": e, "seed": s_, "device": dev, "pooled_max_abs_diff": mp, "epoch_max_abs_diff": me,
            "bitwise": bool(np.array_equal(E, np.asarray(R))), "sec": round(time.time() - t0, 2),
            "vram_peak": _vram_peak()}


def cmd_reembed(a):
    """OPT-IN. Frozen 0160 embeddings ABSENT -> CPU re-embed with the vendored 0160 fb0160.py (md5-identical to the 0160
    pins; the arms then read $ROOT/reembed). Frozen embeddings PRESENT -> re-embed on the decided device (auto: GPU if
    free VRAM >= estimate + 2 GB) as an equivalence check only (night-pooled max abs diff <= 1e-3, rc 7 otherwise);
    the arms keep reading the frozen 0160 bytes (the 1e-12 F-B gate needs them)."""
    w = c.guards(a.workers)
    if not a.i_know_this_is_opt_in:
        c.refuse("reembed is opt-in only (LAUNCH --reembed)", 2)
    rroot, rtmp = c.P("reembed"), Path(c.roots()[1]) / "reembed"
    c.check_out(rroot / "work")
    out_json = c.P("results", "reembed_0167.json")
    c.check_out(out_json)
    frozen = [emb_path(a.d160, f, e, s) for f in c.FOLDS for e in c.encs() for s in c.seeds()]
    have = all(p.is_file() for p in frozen)
    if not have:
        dec = {"step": "reembed", "mode": a.device, "device": "cpu",
               "reason": "frozen 0160 embeddings absent -> CPU re-embed (must be md5-identical; no GPU tolerance path)"}
        c.log(f"reembed: {dec['reason']}")
        rtmp.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, ROOT_0160=str(rroot), TMPR_0160=str(rtmp), TMPDIR=str(rtmp), CUDA_VISIBLE_DEVICES="",
                   PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-B", str(c.V160 / "fb0160.py"), "embed", "--split", a.split, "--a1-oof", a.a1_oof,
               "--d150", a.d150, "--workers", str(w), "--folds", ",".join(c.FOLDS)]
        rc = subprocess.run(cmd, env=env).returncode
        if rc != 0:
            c.refuse(f"vendored 0160 embed failed rc {rc}", rc if rc in (2, 3, 4, 5, 7, 8) else 5)
        for f in c.FOLDS:
            for e in c.encs():
                for s in c.seeds():
                    c.check_md5(emb_path(rroot, f, e, s), c.PINS["emb_md5"][f][f"{e}/seed{s}"], f"re-embedded {f}/{e}/seed{s}")
        out = {"exp": c.EXP, "step": "reembed", "version": VERSION, "device_decision": dec, "md5_identical_to_0160": True,
               "used_by_arms": True, "run_info": c.run_info()}
        c.write_json_once(out_json, out)
        c.log("reembed (CPU): all files md5-identical to the 0160 pins")
        return 0
    for p_, (f, e, s) in zip(frozen, [(f, e, s) for f in c.FOLDS for e in c.encs() for s in c.seeds()]):
        c.check_md5(p_, c.PINS["emb_md5"][f][f"{e}/seed{s}"], f"frozen 0160 embedding {f}/{e}/seed{s}")
    W = load_world(a)
    dec = c.decide_device(a.device, "reembed", w)
    ck = lambda f, e, s: Path(a.d150) / "work" / "ckpt" / "ssl" / f / e / f"seed{s}" / "final.pt"
    tasks = []
    for f in c.FOLDS:
        for e in c.encs():
            for s in c.seeds():
                if not ck(f, e, s).is_file():
                    c.refuse(f"0150 encoder checkpoint missing: ssl/{f}/{e}/seed{s}/final.pt", 5)
                tasks.append({"fold": f, "enc": e, "seed": s, "ckpt": str(ck(f, e, s)), "out": str(emb_path(rroot, f, e, s)),
                              "ref": str(emb_path(a.d160, f, e, s)), "order": W["order"], "usable": W["usable"],
                              "n_sel": W["n_sel"], "nights": str(W["nights_dir"])})
    res = run_tasks(_task_embed_gpu, tasks, w)
    c.decide_device("cpu", "reembed", w)
    mp = max(r["pooled_max_abs_diff"] for r in res)
    ok = mp <= EMB_POOL_TOL
    out = {"exp": c.EXP, "step": "reembed", "version": VERSION, "device_decision": dec, "tol_pooled_max_abs": EMB_POOL_TOL,
           "pooled_max_abs_diff": mp, "epoch_max_abs_diff": max(r["epoch_max_abs_diff"] for r in res),
           "n_bitwise": int(sum(r["bitwise"] for r in res)), "n_files": len(res), "pass": bool(ok),
           "used_by_arms": False, "task_sec": [r["sec"] for r in res],
           "vram_peak_mb_max": _vmax(res), "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    c.log(f"reembed on {dec['device']}: night-pooled max abs diff {mp:.3e} (tol {EMB_POOL_TOL}) -> "
          f"{'PASS' if ok else 'FAIL'}; JSON md5 {j}")
    if not ok:
        c.refuse("re-embedded night-pooled embeddings differ from the frozen 0160 ones beyond 1e-3", 7)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prep", "refgate", "arms", "score", "reembed"):
        p = sub.add_parser(name)
        p.add_argument("--split", default=c.SERVER["split"])
        p.add_argument("--a1-oof", default=c.SERVER["a1_oof"])
        p.add_argument("--demo", default=c.SERVER["demo"])
        p.add_argument("--score-pool", default=c.SERVER["score_pool"])
        p.add_argument("--d150", default=c.SERVER["d150"])
        p.add_argument("--d160", default=c.SERVER["d160"])
        p.add_argument("--emb-root", default=None, help="root holding work/emb (default --d160; --reembed-cpu -> $ROOT/reembed)")
        p.add_argument("--blend", default=None)
        p.add_argument("--workers", type=int, default=3)
        if name in ("arms", "reembed"):
            p.add_argument("--device", choices=c.DEVICE_MODES, default="auto")
        if name == "reembed":
            p.add_argument("--i-know-this-is-opt-in", action="store_true")
    a = ap.parse_args(argv)
    if a.blend is None:
        a.blend = str(Path(a.d150) / "work" / "blend" / "blend_0150.npz")
    return {"prep": cmd_prep, "refgate": cmd_refgate, "arms": cmd_arms, "score": cmd_score, "reembed": cmd_reembed}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
