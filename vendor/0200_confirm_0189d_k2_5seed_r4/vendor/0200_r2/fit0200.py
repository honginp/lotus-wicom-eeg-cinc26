"""0200 head fits (rnd 2026-11-05 UTC+8): L2 on K1/FINALxL2, L3 on B3SWADxL3. Head seed = encoder seed.
Fit mask = usable & site!=F. Write-once work/fit/{cell}__{F}__{enc}__s{s}.npz. CPU only, spawn pool."""
from __future__ import annotations

import time

import numpy as np

import core0200 as c
import heads0200 as hz
import inputs0200 as I

VERSION = "0200 fit 1.0.0"


def tasks():
    out = []
    for cell in I.FIT_CELLS:
        for f in c.FOLDS:
            for e in c.enc_names():
                for s in c.seeds():
                    out.append({"cell": cell, "fold": f, "enc": e, "seed": int(s), "head": I.HEAD_OF[cell]})
    return out


def _task(t):
    import torch
    if torch.cuda.is_available():
        c.refuse("head worker sees CUDA", 2)
    torch.set_num_threads(c.THREADS_PER_WORKER)
    t0 = time.time()
    W = I.world()
    site, y, age, use, ST, M = W["site"], W["y"], W["age"], W["usable"], W["ST"], W["M"]
    f, e, s, cell, head = t["fold"], t["enc"], t["seed"], t["cell"], t["head"]
    E = I.load_emb(cell, f, e, s)
    if E.ndim != 3:
        c.refuse(f"embedding rank != 3 for {cell}/{f}/{e}/s{s}", 7)
    fm = use & (site != f)
    te = site == f
    n_te = int(te.sum())
    c.assert_features(["emb"], "fit")  # emb is the only feature; clinical tokens banned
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
    out = c.P(*I.our_fit_rel(cell, f, e, s).split("/"))
    m5 = c.save_npz_once(out, te_score=np.asarray(sc, np.float64),
                         fit_score=np.asarray(fit["fit_score"], np.float64),
                         emb_md5=np.frombuffer(bytes.fromhex(c.md5(c.checked(I.emb_path_for(cell, f, e, s)))), np.uint8))
    return {**t, "md5": m5, "emb_tag": I.EMB_OF[cell][1], "sec": round(time.time() - t0, 1)}


def run_pool(fn, ts, workers):
    if workers == 1:
        return [fn(t) for t in ts]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, ts))


def cmd_fit(a):
    w = c.guards(a.workers)
    hz.check_head_constants()
    ts = [t for t in tasks() if not c.P(*I.our_fit_rel(t["cell"], t["fold"], t["enc"], t["seed"]).split("/")).exists()]
    t0 = time.time()
    res = run_pool(_task, ts, w)
    bad = [r for r in res if r["emb_tag"] != I.EMB_OF[r["cell"]][1]]
    if bad:
        c.refuse(f"G_window: wrong emb tag {bad[:2]}", 7)
    # pairwise distinct emb md5s across cells at same (f,enc,s)
    md = {}
    for cell in I.FIT_CELLS:
        for f in c.FOLDS:
            for e in c.enc_names():
                for s in c.seeds():
                    md[(cell, f, e, s)] = c.md5(c.checked(I.emb_path_for(cell, f, e, s)))
    clashes = []
    for f in c.FOLDS:
        for e in c.enc_names():
            for s in c.seeds():
                vals = [md[(cell, f, e, s)] for cell in I.FIT_CELLS]
                if len(set(vals)) != len(vals):
                    clashes.append((f, e, s))
    if clashes:
        c.refuse(f"consumed embeddings not pairwise distinct at {clashes[:3]}", 7)
    out = {"run_info": c.run_info(), "tasks": res, "n_new": len(res), "n_total": len(tasks()),
           "emb_distinct": True, "elapsed_s": round(time.time() - t0, 1), "pass": True}
    c.write_json_once(c.P("results", "fit_0200.json"), out)
    c.log(f"fit done: {len(res)} new / {out['n_total']} total")
    return 0
