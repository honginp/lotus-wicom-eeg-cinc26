"""Official 5-seed K2 scoring.
Per-seed K2 = Q4 on one seed: 6-encoder ensemble of K1_s and B3_s, then 1/2*imp + 1/2*imp.
Official 5-seed number = median of five per-seed SSMs. Site medians labeled as site medians.
Official poin = 1/2*official_SSM + official_S0001. Exploratory mean5 is night-pool then AUROC once.
Fair comparison only against the locked 702 5-seed pole. CI only if all official 702 night vectors exist.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

import core_k25 as c


def _add_0200():
    p = str(c.vendor_0200())
    if p not in sys.path:
        sys.path.insert(0, p)


def load_world():
    import fit_k25 as F
    return F.load_world()


def load_fb():
    p = Path(c.roots()["d_0189d"]) / "work" / "fb_0189d.npz"
    if not p.is_file():
        if c.selftest_mode():
            W = load_world()
            return np.full(W["N"], 0.5, np.float64)
        c.refuse(f"official fb missing: {p}", 5)
    return np.load(p)["rB__fb"].astype(np.float64).reshape(-1)


def fit_path(cell, f, e, s):
    return c.P_b(*c.our_fit_rel(cell, f, e, s).split("/"))


def ensemble_from_fits(cell, seeds, f):
    _add_0200()
    import heads0200 as hz
    te, fi = [], []
    for e in c.ENC_NAMES:
        te_e, fi_e = [], []
        for s in seeds:
            p = fit_path(cell, f, e, s)
            if not p.is_file():
                c.refuse(f"fit missing for ensemble {cell} {f} {e} s{s}: {p}", 5)
            with np.load(p, allow_pickle=False) as z:
                te_e.append(z["te_score"])
                fi_e.append(z["fit_score"])
        te.append(np.stack(te_e, 1))
        fi.append(np.stack(fi_e, 1))
    return hz.comb_inductive(np.stack(te, 1), np.stack(fi, 1))


def stitch(perfold, W):
    v = np.full(W["N"], np.nan)
    for f in c.FOLDS:
        v[W["site"] == f] = perfold[f]
    return v


def fuse2(a, b):
    _add_0200()
    import stats0200 as S
    return S.fuse2(a, b)


def spa():
    _add_0200()
    import heads0200 as hz
    if c.selftest_mode():
        return hz.sc.load_age_auc(None, prefer_vendor=True)
    # Official Phase B: audited 0200 LAUNCH default. Never get_spa(None) (that silently uses vendor lotus).
    return hz.get_spa(c.official_score_pool())


def impute(v):
    _add_0200()
    import stats0200 as S
    return S.impute(v)


def site_auroc(spa_, y, v, age, site, fold):
    te = site == fold
    return float(spa_.age_auc(y[te], impute(v)[te], age[te]))


def metrics_of(spa_, W, v):
    y, age, site = W["y"], W["age"], W["site"]
    i2 = site_auroc(spa_, y, v, age, site, "I0002")
    i6 = site_auroc(spa_, y, v, age, site, "I0006")
    s1 = site_auroc(spa_, y, v, age, site, "S0001")
    ssm = 0.5 * i2 + 0.5 * i6
    return {"I0002": i2, "I0006": i6, "S0001": s1, "SSM": ssm, "poin": c.official_poin(ssm, s1)}


def mean5_pool(vectors):
    """Night-wise nanmean of the five per-seed series (exploratory)."""
    stacked = np.stack([np.asarray(v, np.float64) for v in vectors], 0)
    with np.errstate(all="ignore"):
        return np.nanmean(stacked, axis=0)


def find_702_vectors() -> dict:
    """Return {56..60: path} when all official night vectors exist; else reason."""
    pins = c.load_pins()["702_vector_paths_official"]
    found = {}
    missing = []
    env_root = os.environ.get("LOTUS_K25_702_VECTORS")
    # Prefer explicit attach dir (selftest or Head override), then official server paths.
    candidates = {}
    for s in c.SEEDS_ALL:
        opts = []
        if env_root:
            opts.append(Path(env_root) / f"ENSP_B1_s{s}.npz")
        if s <= 58:
            opts.append(Path(pins[f"s{s}"]))
        else:
            opts.append(Path(pins[f"s{s}_npz_expected"]))
        hit = next((p for p in opts if p.is_file()), None)
        if hit is None:
            missing.append(s)
        else:
            found[s] = str(hit)
    if missing:
        return {"complete": False, "found": found, "missing": missing,
                "reason": f"official 702 night vectors missing for seeds {missing}; "
                          "mean5 702 site scores and official-protocol CI are left UNSET (not invented)"}
    return {"complete": True, "found": found, "missing": []}


def load_702_vector(path, N):
    z = np.load(path, allow_pickle=False)
    key = "rB" if "rB" in z.files else ("score" if "score" in z.files else z.files[0])
    v = np.asarray(z[key], np.float64).reshape(-1)
    if v.shape[0] != N:
        c.refuse(f"702 vector length {v.shape[0]} != N={N} at {path}", 7)
    return v


def official_ci_mean5(spa_, W, v_k2, v_702):
    """Paired within-site bootstrap n_boot=2000 seed=20261021 impute_half, CI80/CI90 only, on night-level mean5."""
    _add_0200()
    import heads0200 as hz
    import stats0200 as S
    draws = hz.sc.boot_draws(W["site"], n_boot=2000, seed=20261021)
    b_k2 = hz.sc.arm_ssm_boot(spa_, W["y"], S.impute(v_k2), W["age"], W["site"], draws)
    b_702 = hz.sc.arm_ssm_boot(spa_, W["y"], S.impute(v_702), W["age"], W["site"], draws)
    # delta K2_mean5 - 702_mean5
    row = S.row(hz.r165, b_k2, b_702, "K2_mean5_vs_702_mean5")
    # keep only CI80/CI90; never invent CI95/NI
    return {
        "protocol": "official paired within-site bootstrap n_boot=2000 seed=20261021 impute_half; CI80/CI90 only",
        "series": "night-level exploratory mean5 (not the official median-of-five-SSMs contrast)",
        "K2_mean5_SSM": float(b_k2["ssm"]) if "ssm" in b_k2 else float(row.get("ssm", np.nan)),
        "row": {k: row[k] for k in row if k != "loocv"} if isinstance(row, dict) else row,
    }


def build_and_score():
    c.require_launch("Phase B score")
    c.assert_parent_seals()
    W = load_world()
    spa_ = spa()
    series = {}
    per_seed = {"K1": {}, "B3SWADxL3": {}, "K2": {}}
    # Per-seed: 6-encoder ensemble, then Q4 fuse on that seed.
    for s in c.SEEDS_ALL:
        k1f = {f: ensemble_from_fits("K1", (s,), f) for f in c.FOLDS}
        b3f = {f: ensemble_from_fits("B3SWADxL3", (s,), f) for f in c.FOLDS}
        k2f = {f: fuse2(k1f[f], b3f[f]) for f in c.FOLDS}
        series[f"K1-s{s}"] = stitch(k1f, W)
        series[f"B3SWADxL3-s{s}"] = stitch(b3f, W)
        series[f"K2-s{s}"] = stitch(k2f, W)
        for name, vec in (("K1", series[f"K1-s{s}"]), ("B3SWADxL3", series[f"B3SWADxL3-s{s}"]),
                          ("K2", series[f"K2-s{s}"])):
            per_seed[name][s] = metrics_of(spa_, W, vec)
            # write official per-seed vector write-once
            c.save_npz_once(c.P_b("work", "score", f"{name}_s{s}.npz"),
                            rB=np.asarray(vec, np.float64),
                            seed=np.int64(s), cell=np.asarray(name))
    official = {name: c.official_median5(per_seed[name]) for name in ("K1", "B3SWADxL3", "K2")}
    # Exploratory mean5: night-pool then AUROC once
    mean5 = {}
    for name in ("K1", "B3SWADxL3", "K2"):
        vecs = [series[f"{name}-s{s}"] for s in c.SEEDS_ALL]
        pooled = mean5_pool(vecs)
        series[f"{name}-mean5"] = pooled
        c.save_npz_once(c.P_b("work", "score", f"{name}_mean5.npz"), rB=np.asarray(pooled, np.float64))
        mean5[name] = metrics_of(spa_, W, pooled)
        mean5[name]["label"] = "exploratory: night-pool then AUROC once per site, plus SSM; not the official 5-seed number"

    # 702 pole (pinned). Site mean5 702 and CI only if vectors complete.
    att = find_702_vectors()
    pole = {
        "opponent": "official 702 5-seed pole only (do not use 702 s56 as the main-table opponent)",
        "median_SSM": c.POLE_702["median_SSM"],
        "median_S0001": c.POLE_702["median_S0001"],
        "poin": c.POLE_702["poin"],
        "mean5_SSM_pin": c.POLE_702["mean5_SSM"],
        "mean5_site_scores": "UNSET",
        "CI_5seed_vs_702_5seed": "UNSET",
        "vectors": att,
    }
    if att["complete"]:
        v702 = [load_702_vector(att["found"][s], W["N"]) for s in c.SEEDS_ALL]
        pooled702 = mean5_pool(v702)
        pole["mean5_site_scores"] = metrics_of(spa_, W, pooled702)
        pole["mean5_site_scores"]["SSM_pin_check"] = c.POLE_702["mean5_SSM"]
        try:
            pole["CI_5seed_vs_702_5seed"] = official_ci_mean5(spa_, W, series["K2-mean5"], pooled702)
        except Exception as ex:
            pole["CI_5seed_vs_702_5seed"] = {
                "UNSET": True,
                "reason": f"official-protocol CI could not be computed ({type(ex).__name__}: {ex}); not invented",
            }
    else:
        pole["mean5_site_scores"] = {"UNSET": True, "reason": att["reason"]}
        pole["CI_5seed_vs_702_5seed"] = {
            "UNSET": True,
            "reason": att["reason"] + " Also: no CI is invented for the official median-of-five-SSMs contrast.",
        }

    delta = {
        "official_K2_median_SSM_minus_702_median_SSM":
            official["K2"]["official_5seed_median_SSM"] - c.POLE_702["median_SSM"],
        "official_K2_median_S0001_minus_702_median_S0001":
            official["K2"]["official_5seed_median_S0001"] - c.POLE_702["median_S0001"],
        "official_K2_poin_minus_702_poin":
            official["K2"]["official_5seed_poin"] - c.POLE_702["poin"],
        "exploratory_K2_mean5_SSM_minus_702_mean5_SSM_pin":
            mean5["K2"]["SSM"] - c.POLE_702["mean5_SSM"],
    }
    out = {
        "exp": c.EXP, "version": c.VERSION,
        "optimistic_0200_naming_caveat_remains": True,
        "K2_per_seed_definition": "analog Q4 on one seed: 6-encoder ensemble for K1_s and B3_s, then K2_s=1/2*imp(K1_s)+1/2*imp(B3_s)",
        "official_5seed_construction": "median of five per-seed SSM values (same construction as the 702 pin)",
        "per_seed": {name: {str(s): per_seed[name][s] for s in c.SEEDS_ALL} for name in per_seed},
        "official_median5": official,
        "exploratory_mean5": mean5,
        "vs_702_5seed_pole": pole,
        "delta_vs_702_pole": delta,
        "out_of_scope": ["K2+702 ensemble", "220++", "other board arms", "official 0219 seed 58"],
    }
    c.write_json_once(c.P_b("results", "score_k25.json"), out)
    return out
