"""0189d ensemble + score (DESIGN 3-4). Per-(arm, seed-set, fold) inductive rank ensemble -> separate files; series
stitched in memory; impute_half (NaN -> 0.5); paired within-site bootstrap (vendored ssm_core.boot_draws /
arm_ssm_boot + rescore_0165.contrast_ci80, finite-only percentiles); CI80 / CI90 only (every 95 % key stripped)."""
from __future__ import annotations

import os

import numpy as np

import core0189d as c
import fit0189d as FT
import steps0189d as S

VARIANTS = {"s3": (56, 57, 58), "s5758": (57, 58), "s56": (56,), "s57": (57,), "s58": (58,)}
NEED = [("A1", "s3"), ("A0", "s3"), ("A3", "s3"), ("A2", "s3"), ("A1", "s5758"), ("A0", "s5758"),
        ("A1", "s56"), ("A1", "s57"), ("A1", "s58")]
CONTRASTS = {"C1": ("A1", "REF", "PRIMARY gate"), "SEC": ("A3", "REF", "SECONDARY gate, non-confirmatory"),
             "C2": ("A1", "A0", "SWAD effect"), "C3": ("A0", "REF", "head effect"),
             "C4": ("A3", "A2", "SWAD effect on B2"), "C5": ("A2", "A0", "objective effect"),
             "C6": ("A3", "A1", "descriptive")}
WORDING = {"WIN_C2POS": "SWAD confirmed over F-B and over same-run final.",
           "WIN_C2NONPOS": "gain attributable to head, not SWAD.", "NO-WIN": "SWAD lead from 0189c not confirmed."}


def n_boot():
    if c.selftest_mode() and os.environ.get("LOTUS_0189D_NBOOT"):
        return int(os.environ["LOTUS_0189D_NBOOT"])
    return c.N_BOOT


def ensemble(arm, var, f):
    te, fi = [], []
    for e in c.enc_names():
        te_e, fi_e = [], []
        for s in VARIANTS[var]:
            with np.load(FT.fit_path(arm, f, e, s), allow_pickle=False) as z:
                te_e.append(z["te_score"])
                fi_e.append(z["fit_score"])
        te.append(np.stack(te_e, 1))
        fi.append(np.stack(fi_e, 1))
    import heads0189d as hz
    return hz.comb_inductive(np.stack(te, 1), np.stack(fi, 1))


def _keep(ct):
    ps = {s: {"point": v["point"], "ci80": v["ci80"], "ci90": v["ci90"]} for s, v in ct["per_site_delta"].items()}
    return {"delta_ssm": ct["delta_ssm"], "ci80": ct["ci80"], "ci90": ct["ci90"], "ci_low80": ct["ci_low80"],
            "ci_high80": ct["ci_high80"], "n_boot_used": ct["n_boot_used"], "per_site_delta": ps}


def site_class(ps):
    a = ps["I0006"]["point"] is not None and ps["I0006"]["point"] > 0
    b = ps["I0002"]["point"] is not None and ps["I0002"]["point"] > 0
    return "both" if a and b else "I0006-only" if a else "I0002-only" if b else "neither"


def gate_block(ssm, ct, ref_ssm):
    win = ct["delta_ssm"] is not None and ct["ci_low80"] is not None and ct["delta_ssm"] > 0 and ct["ci_low80"] > 0
    sg = None if ct["ci_low80"] is None else float(ssm + ct["ci_low80"] + 0.5 * ct["ci_high80"])
    d1 = ct["per_site_delta"]["S0001"]["point"]
    sgs = None if ct["ci_low80"] is None or d1 is None else float(ct["ci_low80"] + d1)
    return {"verdict": "WIN" if win else "NO-WIN", "softgate": sg, "softgate_above_ref": bool(sg is not None and sg > ref_ssm),
            "softgate_S": sgs, "softgate_S_positive": bool(sgs is not None and sgs > 0),
            "per_site_class": site_class(ct["per_site_delta"])}


def cmd_score(a):
    c.guards(1)
    import heads0189d as hz
    w = S.world()
    site, y, age = w["site"], w["y"].astype(int), w["age"]
    fb = np.load(c.P("work", "fb_0189d.npz"))["rB__fb"]
    series, nan = {"REF": fb}, {"REF": int((~np.isfinite(fb)).sum())}
    for arm, var in NEED:
        v = np.full(len(y), np.nan)
        for f in c.FOLDS:
            rb = ensemble(arm, var, f)
            p = c.P("work", "score", f"{arm}-{var}__{f}.npz")
            if not p.exists():
                c.save_npz_once(p, rB=rb)
            v[site == f] = rb
        series[f"{arm}-{var}"] = v
        nan[f"{arm}-{var}"] = int((~np.isfinite(v)).sum())
    spa = hz.spa(a)
    draws = hz.sc.boot_draws(site, n_boot=n_boot(), seed=c.BOOT_SEED)
    boot = {k: hz.sc.arm_ssm_boot(spa, y, np.where(np.isfinite(v), v, 0.5), age, site, draws) for k, v in series.items()}
    ref_ssm = float(boot["REF"]["point_ssm"])

    def con(x, y_, tag="s3"):
        kx = x if x == "REF" else f"{x}-{tag}"
        ky = y_ if y_ == "REF" else f"{y_}-{tag}"
        return _keep(hz.r165.contrast_ci80(boot[kx], boot[ky], kx, ky))

    res = {}
    for k, (x, y_, role) in CONTRASTS.items():
        ct = con(x, y_)
        res[k] = {"arm": x, "comparator": y_, "role": role, "ssm_arm": float(boot[f"{x}-s3"]["point_ssm"]), **ct}
        if k in ("C1", "SEC"):
            res[k].update(gate_block(res[k]["ssm_arm"], ct, ref_ssm))
    ind = {"C1_new_seeds": con("A1", "REF", "s5758"), "C2_new_seeds": _keep(hz.r165.contrast_ci80(
        boot["A1-s5758"], boot["A0-s5758"], "A1-s5758", "A0-s5758")),
        "per_seed_C1_delta": {s: _keep(hz.r165.contrast_ci80(boot[f"A1-s{s}"], boot["REF"], s, "REF"))["delta_ssm"]
                              for s in (56, 57, 58)}}
    d = ind["C1_new_seeds"]["delta_ssm"]
    ind["wording"] = "replicates on new seeds" if (d is not None and d > 0) else "not replicated on new seeds"
    c1, c2 = res["C1"], res["C2"]
    key = "NO-WIN" if c1["verdict"] != "WIN" else ("WIN_C2POS" if (c2["delta_ssm"] or 0) > 0 else "WIN_C2NONPOS")
    out = {"run_info": c.run_info(), "ref": {"name": "F-B rB__fb (0150)", "ssm": ref_ssm},
           "arms": {k: {"traj": v[0], "consumed_tag": v[1], "role": c.ARM_ROLE[k]} for k, v in c.ARMS.items()},
           "ssm": {k: float(b["point_ssm"]) for k, b in boot.items()},
           "auroc_age": {k: {s: float(b["point_auroc_age"][s]) for s in c.SITES} for k, b in boot.items()},
           "contrasts": res, "independence": ind, "verdict": c1["verdict"], "verdict_text": WORDING[key],
           "nan_imputed_half": nan, "n_boot": n_boot(), "boot_seed": c.BOOT_SEED,
           "multiplicity": "one confirmatory test (C1); SECONDARY + C2-C6 + independence rows descriptive",
           "ensemble": "inductive core0150.branch_rank: mean over 6 encoders then over seeds (fit-set reference)"}
    c.write_json_once(c.P("results", "score_0189d.json"), out)
    txt = summary(out)
    c.write_text_once(c.P("results", "summary_0189d.txt"), txt)
    c.write_text_once(c.P("results", "REPORT_0189d.md"), "# 0189d REPORT\n\n```\n" + txt + "```\n")
    print(txt)
    return 0


def _f(x):
    return "None" if x is None else f"{x:+.6f}" if abs(x) < 0.5 else f"{x:.6f}"


def _ci(v):
    return "[" + ", ".join("None" if x is None else f"{x:+.6f}" for x in v) + "]" if v else "None"


def summary(o):
    L_ = [f"0189d PRIMARY C1 = A1 (B1-SWAD[26,50] x L1) vs F-B {o['ref']['ssm']:.6f}: VERDICT={o['verdict']}",
          f"  -> {o['verdict_text']}"]
    for k, r in o["contrasts"].items():
        L_.append(f"{k} {r['arm']} vs {r['comparator']} ({r['role']}): SSM={_f(r['ssm_arm'])} delta={_f(r['delta_ssm'])} "
                  f"CI80={_ci(r['ci80'])} CI90={_ci(r['ci90'])}")
        for s in c.SITES:
            p = r["per_site_delta"][s]
            L_.append(f"    {s}: delta={_f(p['point'])} CI80={_ci(p['ci80'])} CI90={_ci(p['ci90'])}")
        if "verdict" in r:
            L_.append(f"    gate={r['verdict']} softgate={_f(r['softgate'])} (above F-B: {r['softgate_above_ref']}) "
                      f"softgate-S={_f(r['softgate_S'])} (>0: {r['softgate_S_positive']}) per-site={r['per_site_class']}")
    i = o["independence"]
    L_.append(f"independence (seeds 57+58): C1 delta={_f(i['C1_new_seeds']['delta_ssm'])} CI80={_ci(i['C1_new_seeds']['ci80'])}"
              f" C2 delta={_f(i['C2_new_seeds']['delta_ssm'])} -> {i['wording']}; per-seed C1 delta {i['per_seed_C1_delta']}")
    L_.append(f"NaN -> 0.5 counts: {o['nan_imputed_half']}; n_boot {o['n_boot']}")
    return "\n".join(L_) + "\n"
