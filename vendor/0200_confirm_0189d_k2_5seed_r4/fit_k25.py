"""Phase B: 0200-style L2 (K1) and L3 (B3SWADxL3) fits for seeds 59 and 60 only.
CPU only. Writes to the new 0200-ext ROOT. Never writes 0200 confirm r2.
Embeddings for 59/60 come from the new 0189d-ext ROOT. Head seed = encoder seed."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

import core_k25 as c


def _add_0200():
    p = str(c.vendor_0200())
    if p not in sys.path:
        sys.path.insert(0, p)


def load_world():
    """World from the locked 0189d 3-seed ROOT (read-only). Decode site like inputs0200."""
    _add_0200()
    import inputs0200 as I
    zpath = Path(c.roots()["d_0189d"]) / "work" / "world_0189d.npz"
    if not zpath.is_file():
        c.refuse(f"official world missing: {zpath}", 5)
    if c.md5(zpath) != c.WORLD_MD5 and not c.selftest_mode():
        c.refuse(f"world_0189d.md5 {c.md5(zpath)} != {c.WORLD_MD5}", 7)
    z = np.load(zpath, allow_pickle=False)
    site = I.decode_site(z["site"])
    y = np.asarray(z["y"]).astype(int).reshape(-1)
    age = np.asarray(z["age"]).astype(np.float64).reshape(-1)
    usable = np.asarray(z["usable"]).astype(bool).reshape(-1)
    ST = np.asarray(z["ST"])
    M = np.asarray(z["M"]).astype(bool)
    N = int(y.shape[0])
    return {"site": site, "y": y, "age": age, "usable": usable, "ST": ST, "M": M, "N": N}


def load_emb(cell, f, e, s):
    arm, tag = c.EMB_OF[cell]
    p = c.P_a(*c.emb_rel(arm, f, e, s, tag).split("/"))
    if not p.is_file():
        c.refuse(f"embedding missing for {cell} {f} {e} s{s}: {p}", 5)
    E = np.load(p)
    if E.ndim != 3:
        c.refuse(f"embedding rank != 3 for {p}: shape={E.shape}", 7)
    return E, p


def _task(t):
    import torch
    if torch.cuda.is_available() and not c.selftest_mode():
        c.refuse("head worker sees CUDA", 2)
    torch.set_num_threads(c.THREADS_PER_WORKER)
    _add_0200()
    import heads0200 as hz
    t0 = time.time()
    W = load_world()
    site, y, age, use, ST, M = W["site"], W["y"], W["age"], W["usable"], W["ST"], W["M"]
    f, e, s, cell, head = t["fold"], t["enc"], t["seed"], t["cell"], t["head"]
    if int(s) not in c.SEEDS_NEW:
        c.refuse(f"fit_k25 must not fit reuse seed {s}", 2)
    E, ep = load_emb(cell, f, e, s)
    fm = use & (site != f)
    te = site == f
    n_te = int(te.sum())
    if head == "L2":
        fit = hz.fit_l2_eoa(E[fm], M[fm], ST[fm], y[fm], age[fm], None, s)["L2"]
    elif head == "L3":
        fit = hz.fit_l34(E[fm], M[fm], ST[fm], y[fm], age[fm], s)["L3"]
    else:
        c.refuse(f"unknown head {head}", 2)
    sc = hz.predict_rows(fit, E[te], M[te], ST[te], use[te], n_te)
    if sc.shape != (n_te,):
        c.refuse(f"te_score shape {sc.shape} != ({n_te},)", 7)
    if not np.isfinite(sc[use[te]]).all():
        c.refuse(f"non-finite te_score on usable nights: {cell}/{f}/{e}/s{s}", 7)
    out = c.P_b(*c.our_fit_rel(cell, f, e, s).split("/"))
    m5 = c.save_npz_once(out, te_score=np.asarray(sc, np.float64),
                         fit_score=np.asarray(fit["fit_score"], np.float64),
                         emb_md5=np.frombuffer(bytes.fromhex(c.md5(ep)), np.uint8))
    return {**t, "md5": m5, "emb_tag": c.EMB_OF[cell][1], "sec": round(time.time() - t0, 1)}


def run_pool(fn, ts, workers):
    if workers == 1 or not ts:
        return [fn(t) for t in ts]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, ts))


def cmd_fit(workers=1):
    c.require_launch("Phase B fit")
    c.assert_parent_seals()
    if not c.selftest_mode():
        c.check_cpu_env("heads")
    w = c.assert_workers(workers)
    root_b = Path(c.roots()["root_b"])
    c.assert_not_protected(root_b)
    if Path(os.path.abspath(root_b)) == Path(os.path.abspath(c.roots()["r_0200"])):
        c.refuse("ROOT B must not be the locked 0200 confirm r2 ROOT", 4)
    _add_0200()
    import heads0200 as hz
    hz.check_head_constants()
    ts = [t for t in c.fit_tasks()
          if not c.P_b(*c.our_fit_rel(t["cell"], t["fold"], t["enc"], t["seed"]).split("/")).exists()]
    if any(int(t["seed"]) in c.SEEDS_REUSE for t in c.fit_tasks()):
        c.refuse("fit grid leaked reuse seeds", 7)
    if len(c.fit_tasks()) != 72:
        c.refuse(f"fit grid {len(c.fit_tasks())} != 72", 7)
    t0 = time.time()
    res = run_pool(_task, ts, w)
    bad = [r for r in res if r["emb_tag"] != c.SWAD_TAG]
    if bad:
        c.refuse(f"G_window: wrong emb tag {bad[:2]}", 7)
    out = {"run_info": {"exp": c.EXP, "version": c.VERSION},
           "tasks": res, "n_new": len(res), "n_total": len(c.fit_tasks()),
           "elapsed_s": round(time.time() - t0, 1), "pass": True,
           "head_seed": "equals encoder seed", "cells": list(c.FIT_CELLS)}
    c.write_json_once(c.P_b("results", "fit_k25.json"), out)
    c.log(f"fit done: {len(res)} new / {out['n_total']} total")
    return 0
