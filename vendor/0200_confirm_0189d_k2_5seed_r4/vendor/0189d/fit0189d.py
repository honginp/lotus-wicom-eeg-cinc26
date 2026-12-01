"""0189d check_emb + heads steps (DESIGN 5 R5, 8 T1/T2; DESIGN 3). One write-once fit file per
(trajectory, tag, fold, enc, seed): held-out-fold scores + fit-set reference scores. No shared arrays."""
from __future__ import annotations

import itertools
import time

import numpy as np

import core0189d as c
import lineage0189d as L
import steps0189d as S


def consumed(arm, f, e, s):
    traj, tag = c.ARMS[arm]
    return S.emb_path(traj, f, e, s, tag)


def cmd_check_emb(a):
    """T1: consumed embeddings pairwise distinct across A0..A3 per (fold, enc, seed); R5: declared identities."""
    c.guards(1)
    opt = c.read_json(c.P("results", "optin_0189d.json"))["optin"]
    md, dup, r5 = {}, [], []
    for f in c.FOLDS:
        for e in c.enc_names():
            for s in c.SEEDS:
                cur = {arm: c.md5(consumed(arm, f, e, s)) for arm in c.ARMS}
                md.update({f"{arm}/{f}/{e}/s{s}": m for arm, m in cur.items()})
                dup += [f"{x}={y} {f}/{e}/s{s}" for x, y in itertools.combinations(sorted(cur), 2) if cur[x] == cur[y]]
                for traj, arm_b, tag in (("B1", "B1", "final"), ("B2", "B3", "final")):
                    if (traj, s) in L.REUSE and (traj, s) not in L.retrain_set(opt):
                        ref = c.B("work", "emb", arm_b, f, e, f"seed{s}_{tag}.npy")
                        ok = ref.is_file() and np.array_equal(np.load(S.emb_path(traj, f, e, s, tag)), np.load(ref))
                        r5.append({"cell": f"R5 {traj} s{s} {tag} {f}/{e} == 0189b {arm_b}", "equal": bool(ok)})
        e = c.enc_names()[0]
        mine = c.P("work", "emb_r5", f, e, "seed56_swad20.npy")
        if mine.exists():
            ref = c.B("work", "emb", "B1", f, e, "seed56_swad20.npy")
            ok = ref.is_file() and np.array_equal(np.load(mine), np.load(ref))
            r5.append({"cell": f"R5b B1 s56 avg[20,50] {f}/{e} == 0189b seed56_swad20", "equal": bool(ok)})
    ok = not dup and all(r["equal"] for r in r5)
    c.write_json_once(c.P("results", "check_emb_0189d.json"),
                      {"run_info": c.run_info(), "consumed_md5": md, "T1_duplicates": dup, "R5": r5, "pass": ok})
    if not ok:
        c.refuse(f"T1 / R5 FAIL: dup {dup[:3]} R5 {[r['cell'] for r in r5 if not r['equal']][:3]}", 7)
    c.log(f"check_emb PASS ({len(md)} consumed, {len(r5)} R5 identities)")
    return 0


def fit_path(arm, f, e, s):
    return c.P("work", "fit", f"{arm}__{f}__{e}__s{s}.npz")


def _task(t):
    import torch
    if torch.cuda.is_available():
        c.refuse("head worker sees CUDA", 2)
    torch.set_num_threads(c.THREADS_PER_WORKER)
    import heads0189d as hz
    t0 = time.time()
    w = S.world()
    site, y, age, use, ST, M = w["site"], w["y"].astype(int), w["age"], w["usable"].astype(bool), w["ST"], w["M"]
    p = consumed(t["arm"], t["fold"], t["enc"], t["seed"])
    E = np.load(p)
    fit_mask = use & (site != t["fold"])
    te = site == t["fold"]
    fit = hz.fit_l1(E[fit_mask], M[fit_mask], ST[fit_mask], y[fit_mask], age[fit_mask], site[fit_mask], t["seed"])
    sc = np.full(int(te.sum()), np.nan)
    rows = use[te]
    if rows.any():
        sc[rows] = hz.predict_rows(fit, E[te], M[te], ST[te], rows)
    m5 = c.save_npz_once(fit_path(t["arm"], t["fold"], t["enc"], t["seed"]), te_score=sc,
                         fit_score=np.asarray(fit["fit_score"], np.float64))
    return {**t, "consumed_tag": p.name.split("_", 1)[1][:-4], "consumed_md5": c.md5(p), "md5": m5,
            "sec": round(time.time() - t0, 1)}


def cmd_heads(a):
    w = c.guards(a.workers)
    if not c.read_json(c.P("results", "check_emb_0189d.json"))["pass"]:
        c.refuse("check_emb not passed", 7)
    import heads0189d as hz
    hz.check_head_constants()
    tasks = [{"arm": arm, "fold": f, "enc": e, "seed": s} for arm in c.ARMS for f in c.FOLDS for e in c.enc_names()
             for s in c.SEEDS if not fit_path(arm, f, e, s).exists()]
    res = S.run_pool(_task, tasks, w)
    bad = [r for r in res if r["consumed_tag"] != c.ARMS[r["arm"]][1]]
    if bad:
        c.refuse(f"T2: arm read the wrong embedding tag {bad[:2]}", 7)
    k = 0
    while c.P("results", f"heads_0189d_a{k}.json").exists():
        k += 1
    c.write_json_once(c.P("results", f"heads_0189d_a{k}.json"), {"run_info": c.run_info(), "tasks": res})
    c.log(f"heads: {len(res)} new fits")
    return 0
