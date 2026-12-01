"""0200 scoring (rnd 2026-11-05 UTC+8): inductive seed-ensembles, K2 fuse (=0199c MAIN), bootstrap CI80/CI90,
verdicts (i)/(ii)/(iii), TRANSDUCTIVE sensitivity, LOO k*, descriptive vs 0189d A1 (never a verdict)."""
from __future__ import annotations

import time

import numpy as np

import core0200 as c
import heads0200 as hz
import inputs0200 as I
import stats0200 as S

VERSION = "0200 score 1.0.0"
KMAX = {"I0002": 3, "I0006": 2}


def ensemble_from_fits(cell, seeds, f):
    """Load our fit files for `cell` over enc x seeds; return inductive rB [n_site]."""
    te, fi = [], []
    for e in c.enc_names():
        te_e, fi_e = [], []
        for s in seeds:
            p = c.P(*I.our_fit_rel(cell, f, e, s).split("/"))
            with np.load(p, allow_pickle=False) as z:
                te_e.append(z["te_score"])
                fi_e.append(z["fit_score"])
        te.append(np.stack(te_e, 1))
        fi.append(np.stack(fi_e, 1))
    return hz.comb_inductive(np.stack(te, 1), np.stack(fi, 1))


def ensemble_from_0189d(arm, seeds, f):
    te, fi = [], []
    for e in c.enc_names():
        te_e, fi_e = [], []
        for s in seeds:
            with np.load(c.checked(I.d_fit_rel(arm, f, e, s)), allow_pickle=False) as z:
                te_e.append(z["te_score"])
                fi_e.append(z["fit_score"])
        te.append(np.stack(te_e, 1))
        fi.append(np.stack(fi_e, 1))
    return hz.comb_inductive(np.stack(te, 1), np.stack(fi, 1))


def stitch(perfold):
    W = I.world()
    v = np.full(W["N"], np.nan)
    for f in c.FOLDS:
        v[W["site"] == f] = perfold[f]
    return v


def build_series():
    """Return {name: N-vector} for K1, FINALxL2, B3SWADxL3, K2, per-seed K1/B3, F-B, TRANSDUCTIVE K2."""
    W = I.world()
    seeds = list(c.seeds())
    out, pf = {}, {}
    for cell in I.FIT_CELLS:
        per = {f: ensemble_from_fits(cell, seeds, f) for f in c.FOLDS}
        for f in c.FOLDS:
            c.save_npz_once(c.P(*I.our_score_rel(f"{cell}-s3", f).split("/")), rB=per[f],
                            nid_md5=c.nid_md5([i for i, s in zip(W["ids"], W["site"]) if s == f]))
        pf[cell] = per
        out[cell] = stitch(per)
        for s in seeds:
            ps = {f: ensemble_from_fits(cell, (s,), f) for f in c.FOLDS}
            out[f"{cell}-s{s}"] = stitch(ps)
    # K2 after seed-ensemble (Q4 default)
    k2 = {f: S.fuse2(pf["K1"][f], pf["B3SWADxL3"][f]) for f in c.FOLDS}
    for f in c.FOLDS:
        c.save_npz_once(c.P(*I.our_score_rel("K2-s3", f).split("/")), rB=k2[f],
                        nid_md5=c.nid_md5([i for i, s in zip(W["ids"], W["site"]) if s == f]))
    out["K2"] = stitch(k2)
    out["FB"] = I.fb()
    # TRANSDUCTIVE sensitivity on K2
    tr = S.heldout_rank(out["K1"], W["site"])  # will average with B3
    trb = S.heldout_rank(out["B3SWADxL3"], W["site"])
    out["K2_" + c.TRANSDUCTIVE] = 0.5 * tr + 0.5 * trb
    return out


def loo_block(spa, W, x, fref, draws, site_name):
    te = W["site"] == site_name
    xv, fv = S.impute(x)[te], S.impute(fref)[te]
    y, age = W["y"][te], W["age"][te]
    pos, neg, comp, wx, wf = S.pair_mats(y, xv, fv, age)
    D = (wx - wf) * comp
    d0, ip, ineg = S.loo(D, comp)
    fl = S.flips(comp, wx, wf)
    g = {k: S.greedy(D, comp, k) for k in ("any", "pos", "neg")}
    ex = {}
    if site_name in KMAX:
        ex = {k: S.exhaustive(D, comp, KMAX[site_name], k) for k in ("any", "pos", "neg")}
    return {"delta": d0, "net_pairs": fl["net_pairs"], "flips": fl,
            "greedy": {k: {"k": g[k]["k"], "delta_end": g[k]["delta_end"]} for k in g},
            "exhaustive": {k: {"k": ex[k]} for k in ex}}


def cmd_score(a):
    c.guards(1)
    need = c.read_json(c.P("results", "fit_0200.json"))
    if need.get("pass") is not True:
        c.refuse("fit_0200.json not passed", 7)
    t0 = time.time()
    W = I.world()
    spa = hz.get_spa(a.score_pool)
    series = build_series()
    draws = hz.sc.boot_draws(W["site"], n_boot=c.N_BOOT, seed=c.BOOT_SEED)
    boot = {k: hz.sc.arm_ssm_boot(spa, W["y"], S.impute(v), W["age"], W["site"], draws) for k, v in series.items()}
    bref = boot["FB"]
    rows = {}
    for name in ("K1", "K2", "FINALxL2", "B3SWADxL3", "K2_" + c.TRANSDUCTIVE):
        if c.TRANSDUCTIVE in name:
            r = S.row(hz.r165, boot[name], bref, name)
            r["verdict_relayed"] = r["verdict_reference"] = "EXCLUDED (" + c.TRANSDUCTIVE + ")"
            r["label"] = c.TRANSDUCTIVE + " sensitivity: within-fold held-out rank; excluded from every verdict"
            r["kind"] = "sensitivity_" + c.TRANSDUCTIVE
        else:
            r = S.row(hz.r165, boot[name], bref, name)
            r["kind"] = "LOCKED" if name in ("K1", "K2") else "reference" if name == "FINALxL2" else "member"
        r["window_I0006_I0002_S0001"] = I.window_of(name if name != "K2_" + c.TRANSDUCTIVE else "K2")
        r["posthoc"] = True
        # per-seed mean+/-sd of SSM for lockable cells
        if name in I.FIT_CELLS:
            ss = [float(boot[f"{name}-s{s}"]["point_ssm"]) for s in c.seeds()]
            r["per_seed_ssm"] = {str(s): ss[i] for i, s in enumerate(c.seeds())}
            r["per_seed_ssm_mean"] = float(np.mean(ss))
            r["per_seed_ssm_sd"] = float(np.std(ss, ddof=1)) if len(ss) > 1 else 0.0
        rows[name] = r
    # contrasts
    con = {}
    for a_, b_, lab in (("K1", "FB", "K1-F-B"), ("K2", "FB", "K2-F-B"), ("K1", "FINALxL2", "K1-FINALxL2"),
                        ("K2", "K1", "K2-K1")):
        con[lab] = S.keep(hz.r165.contrast_ci80(boot[a_], boot[b_], a_, b_))
    choice = S.choose_k2(con["K2-K1"]["delta_ssm"], con["K2-K1"]["per_site_delta"]["S0001"]["ci80"][0]
                         if con["K2-K1"]["per_site_delta"]["S0001"]["ci80"] else None)
    # LOO on I0002 / S0001 for K1 and K2
    loo = {cell: {s: loo_block(spa, W, series[cell], series["FB"], draws, s) for s in ("I0002", "S0001")}
           for cell in ("K1", "K2")}
    # Q6 descriptive vs 0189d A1 (never a verdict)
    vs_a1 = {"status": "descriptive_only", "enters_verdict": False}
    try:
        src = I.source_0189d()
        a1_ssm = src.get("ssm", {}).get("A1-s3")
        vs_a1["A1_s3_ssm_from_0189d"] = a1_ssm
        vs_a1["K1_minus_A1_point"] = (rows["K1"]["ssm"] - a1_ssm) if a1_ssm is not None else None
        vs_a1["K2_minus_A1_point"] = (rows["K2"]["ssm"] - a1_ssm) if a1_ssm is not None else None
    except SystemExit:
        raise
    except Exception as e:
        vs_a1["error"] = type(e).__name__
    # ENSP N/A (Q2)
    ensp = {"status": "N/A", "reason": "0189d outputs lack per-snapshot embeddings (Q2 default skip)",
            "descriptive_only": True}
    # PhysioNet estimate (Q9)
    phys = dict(c.pins()["physionet_estimate"])
    phys["also_1x_swad_averaged_enc_mb_f32"] = phys.get("enc_mb_f32")
    out = {"run_info": c.run_info(), "disclosure": c.POSTHOC, "rows": rows, "contrasts": con,
           "choice_K2_vs_K1": choice, "chosen_candidate": choice["chosen"],
           "chosen_vs_FB": {k: rows[choice["chosen"]][k] for k in
                           ("ssm", "delta_ssm", "ci80", "verdict_relayed", "verdict_reference", "c1", "c3")},
           "vs_0189d_A1_descriptive": vs_a1, "ENSP": ensp, "physionet_estimate": phys,
           "verdict_rules": {k: v for k, v in c.pins()["gate"].items()
                            if "95" not in k and "noninf" not in k.lower() and "inferior" not in k.lower()}, "ref": {"name": "F-B REF", "ssm": float(bref["point_ssm"]),
                                                      "pinned": c.pins()["ref_fb"]["ssm"]},
           "elapsed_s": round(time.time() - t0, 1), "pass": True}
    c.write_json_once(c.P("results", "candidates_0200.json"), out)
    c.write_json_once(c.P("results", "loo_0200.json"), {"run_info": c.run_info(), "loo": loo, "pass": True})
    import report0200 as RP
    RP.write_summary(out, loo)
    c.log(f"score done: chosen {choice['chosen']}; K1 {rows['K1']['verdict_relayed']}; "
          f"K2 {rows['K2']['verdict_relayed']}")
    return 0
