"""0189d SSL wrapper (rnd 2026-11-05 UTC+8): vendored 0189b ssl0189b.pretrain (byte copy) behind a core0189b
stand-in (6 names), per-seed holdout split (= run_0150.py:277: ssl0150.split_holdout(use, fold, seed) INSIDE the seed
loop; rng default_rng([seed, 150, sum(map(ord, fold))])), exact-window SWAD average (explicit epoch list 26..50, rc 5
if any of the 13 is missing; other snapshot files ignored), tensor-level checkpoint parity, 0189b-identical embedding.
No DataLoader, no AMP, no TF32 change: the determinism flags are exactly 0150's device_guard (A1.7)."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

import core0189d as c

V150 = c.HERE / "vendor" / "0167" / "vendor" / "0160" / "vendor" / "0150"
for _p in (c.HERE / "vendor" / "0189b", V150):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SHIM = {"mode": "0189d", "out_root": None}


def _check_out(p):
    root = SHIM["out_root"] or c.roots()["root"]
    if not c.inside(p, root):
        c.refuse(f"checkpoint outside the write root: {p}", 4)
    if Path(p).exists():
        c.refuse(f"checkpoint exists (write-once): {Path(p).name}", 4)


def _grid(epochs):
    """0189d: snapshots exactly at 26, 28, ..., 50 (ckpt_from 26). '0189b' mode exists for the synthetic fake 0189b
    ROOT only (snapshots 20..50, as the real 0189b runs; A1.3)."""
    if SHIM["mode"] == "0189b":
        return [20, 30, 40], int(epochs), 20, 2
    if int(epochs) != c.SWAD_END:
        c.refuse(f"0189d pretrain needs {c.SWAD_END} epochs (window 26..50)", 2)
    return [c.SWAD_T0], c.SWAD_END, c.SWAD_T0, c.SWAD_STRIDE


if "core0189b" not in sys.modules:
    _m = types.ModuleType("core0189b")
    _m.STAGE_BATCH_MAX = 256
    _m.check_out = _check_out
    _m.md5 = c.md5
    _m.refuse = c.refuse
    _m.selftest_epochs = lambda: c.EPOCHS
    _m.swad_t0_grid_for_epochs = _grid
    _m.__doc__ = "0189d stand-in for core0189b (ssl0189b needs these 6 names only)"
    sys.modules["core0189b"] = _m

import ssl0150 as ssl  # noqa: E402
import ssl0189b as s89  # noqa: E402
import cache_0150 as cch  # noqa: E402

ARM_FLAGS = {"B1": {"name": "B1", "stage_ntxent": False, "swad": True},
             "B2": {"name": "B2", "stage_ntxent": True, "swad": True}}   # B2 run = 0189b 'B3' flags (snapshots on)
TENSOR_GROUPS = ("enc", "proj", "aux")
HIST_KEYS = ("epoch", "steps", "train_loss", "holdout_ntxent")


def enc_cfg(name):
    return [e for e in c.ENC_CONFIGS if e["name"] == name][0]


def pool_ids(order, site, usable, fold):
    """0150 pretraining pool: the fold's training-site usable nights, sorted (split_holdout sorts)."""
    return sorted(n for n, s, u in zip(order, site, usable) if s != fold and u)


def split(ids, fold, seed):
    return ssl.split_holdout(ids, fold, int(seed))


def nights_dir():
    return c.D("work", "cache", "nights")


def build_pools(traj, tr, ho, mr):
    nd = nights_dir()
    trn = [cch.load_night(nd, n) for n in tr]
    hon = [cch.load_night(nd, n) for n in ho]
    if traj == "B2":
        return s89.StagePool(trn, max_rounds=mr), (s89.StagePool(hon, max_rounds=mr) if len(hon) >= 2 else None)
    return s89.Pool(trn, max_rounds=mr), (s89.Pool(hon, max_rounds=mr) if len(hon) >= 2 else None)


def train(traj, pools, ecfg, seed, ckpt_dir, meta, device, epochs=c.EPOCHS, log=print):
    pool, hold = pools
    return s89.pretrain(pool, hold, ecfg, int(seed), Path(ckpt_dir), meta, arm=ARM_FLAGS[traj], device=device,
                        epochs=epochs, log=log)


def det_flags():
    import os
    import torch
    return {"use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "torch": torch.__version__,
            "cudnn": (torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)}


# ------------------------------------------------------------------ SWAD exact window
def window_paths(ckpt_dir, epochs=c.SWAD_EPOCHS):
    """Explicit epoch list -> paths; rc 5 if any is missing. Never globs / counts files in the directory."""
    ps = [s89.analysis_ckpt_path(Path(ckpt_dir), e) for e in epochs]
    miss = [p.name for p in ps if not p.is_file()]
    if miss:
        c.refuse(f"SWAD window: {len(miss)} of {len(ps)} snapshots missing ({miss[:3]}) in {Path(ckpt_dir).name}", 5)
    return ps


def average_window(ckpt_dir, seed, enc_name, epochs=c.SWAD_EPOCHS):
    """Uniform average over exactly `epochs` (same running-mean arithmetic as ssl0189b.average_encoder_window)."""
    import torch
    ref = ssl.build_models(0)[0].state_dict()
    acc, n = None, 0
    for ep, p in zip(epochs, window_paths(ckpt_dir, epochs)):
        st = torch.load(p, map_location="cpu")
        if int(st.get("ep", -1)) != int(ep) or int(st.get("seed", -1)) != int(seed) or \
                st.get("enc_cfg", {}).get("name") != enc_name:
            c.refuse(f"snapshot {p.name}: ep / seed / enc mismatch", 7)
        enc = st["enc"]
        if set(enc) != set(ref) or any(tuple(enc[k].shape) != tuple(ref[k].shape) for k in ref):
            c.refuse(f"R6 snapshot {p.name}: state_dict keys / shapes != build_models architecture", 7)
        if acc is None:
            acc, n = {k: v.float().clone() for k, v in enc.items()}, 1
        else:
            n += 1
            for k, v in enc.items():
                acc[k] = acc[k] + (v.float() - acc[k]) / n
    m = ssl.build_models(0)[0]
    m.load_state_dict(acc)
    return m.eval(), {"n_averaged": n, "epochs": list(epochs)}


def load_final(path):
    return ssl.load_encoder(path, device="cpu")[0]


def embed_world(enc, order, usable, k=128):
    """= 0189b cmd_embed loop: float32 [N, 128, 128]; unusable / empty nights stay 0."""
    nd = nights_dir()
    E = np.zeros((len(order), k, 128), np.float32)
    for i, nid in enumerate(order):
        if not usable[i]:
            continue
        eeg = cch.load_night(nd, nid)["eeg"]
        if len(eeg) == 0:
            continue
        emb = ssl.embed(enc, eeg, device="cpu")
        E[i, :len(emb)] = emb
    return E


# ------------------------------------------------------------------ tensor-level parity (A1.2)
def load_ckpt(p):
    import torch
    return torch.load(p, map_location="cpu")


def state_sha256(ck):
    """sha256 over sorted keys of enc/proj/aux: name + dtype + shape + raw bytes (A1.2; file md5 never decides)."""
    import hashlib
    h = hashlib.sha256()
    for g in TENSOR_GROUPS:
        for k in sorted(ck.get(g, {})):
            t = ck[g][k].detach().cpu().contiguous()
            h.update(f"{g}.{k}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def compare_tensors(a, b):
    """a, b = loaded checkpoint dicts. Metadata (meta / arm / version / swad_grid ...) is ignored by design."""
    import torch
    out = {"key_mismatch": [], "exact": True, "max_abs": 0.0, "n_tensors": 0, "diff_keys": [],
           "sha256_a": state_sha256(a), "sha256_b": state_sha256(b)}
    for g in TENSOR_GROUPS:
        da, db = a.get(g, {}), b.get(g, {})
        if set(da) != set(db):
            out["key_mismatch"].append(g)
            out["exact"] = False
            continue
        for k in sorted(da):
            x, y = da[k], db[k]
            out["n_tensors"] += 1
            if tuple(x.shape) != tuple(y.shape) or x.dtype != y.dtype:
                out["key_mismatch"].append(f"{g}.{k}")
                out["exact"] = False
                continue
            if not torch.equal(x, y):
                out["exact"] = False
                d = (x.double() - y.double()).abs().max().item()
                out["max_abs"] = max(out["max_abs"], float(d))
                out["diff_keys"].append([f"{g}.{k}", float(d)])
    out["max_abs"] = None if out["key_mismatch"] else out["max_abs"]
    out["exact"] = bool(out["exact"] and out["sha256_a"] == out["sha256_b"])   # bytes too (-0.0 / NaN payloads)
    return out


def compare_history(ha, hb, keys=HIST_KEYS):
    out = {"same_len": len(ha) == len(hb), "exact": True, "max_abs": 0.0}
    if not out["same_len"]:
        out.update(exact=False, max_abs=None)
        return out
    for ra, rb in zip(ha, hb):
        for k in keys:
            if (k in ra) != (k in rb):
                out.update(exact=False, max_abs=None)
                return out
            if k not in ra:
                continue
            if ra[k] != rb[k]:
                out["exact"] = False
                if k in ("epoch", "steps"):
                    out["max_abs"] = None
                    return out
                out["max_abs"] = max(out["max_abs"], abs(float(ra[k]) - float(rb[k])))
    return out


def verdict(t, h, tol=None):
    """EXACT | PASS_TOL (only if tol given: all tensors and losses within tol, same keys / shapes / epochs) | FAIL."""
    if t["exact"] and h["exact"]:
        return "EXACT"
    if tol is not None and t["max_abs"] is not None and h["max_abs"] is not None and \
            t["max_abs"] <= tol and h["max_abs"] <= tol:
        return "PASS_TOL"
    return "FAIL"
