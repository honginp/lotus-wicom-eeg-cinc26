#!/usr/bin/env python3
"""0165 CI80 rescore r1 — cheap CPU RESCORE-ONLY (NO refit) under Hongi t178u CI80 hard SSM gate.
Fixed copy of 0164_ci80_rescore_r1 (DATE_RE false positive on key oob_auroc_age_by_candidate).

Reconstruct night-level scores from existing server artifacts (0150 blend, 0156 fit units, 0157 member
preds), recompute paired within-site bootstrap Δ draws identically to prior packages (vendored
ssm0150 / ci_eval md5 6468699f…, n_boot 2000, seed 20261021), and report CI_low80 = 10th percentile
alongside CI90 (5th) and CI95 (2.5th).

WIN iff Δ>0 AND CI_low80>0; else FAIL (binary). Soft only; no separate CI95 soft-action.
Exploratory relative to original package DESIGN which used CI90/CI95 as hard.
Never deletes; write-once; aggregates only; CUDA_VISIBLE_DEVICES must be "".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR_SSM = HERE / "vendor" / "ssm0150"
sys.path.insert(0, str(VENDOR_SSM))
sys.path.insert(0, str(VENDOR_SSM / "vendor"))
import ssm_core as sc  # noqa: E402
import ci_eval as ce  # noqa: E402

EXP = "0165_ci80_rescore_r1"
VERSION = "1.0.0"
SITES = ("S0001", "I0006", "I0002")
PRIMARY_SITES = ("I0006", "I0002")
AM_VIEWS = ("wake", "rem", "nrem", "allstage", "nonspectral")
KINDS = ("lr", "hgb", "rank")
N_BOOT, BOOT_SEED = 2000, 20261021
W_B, W_A = 0.4, 0.6
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
W_B_POSTHOC = (0.4, 0.6, 0.8)
SUBSAMPLE_FRAC = 0.70
FB_KEY, FBLEND_KEY = "rB__fb", "rF__fb"
FB_EXPECT_NAN = 6
EXPECT_N = {"S0001": 815, "I0006": 189, "I0002": 47}
EXPECT_POS = {"S0001": 53, "I0006": 20, "I0002": 7}
FB_SSM = 0.776075151363835
REPRO_TOL_SSM = 1e-12
REPRO_TOL_CI = 1e-9
CI_EVAL_MD5 = "6468699f321adbff3908b2301317e6f7"
SCORE_POOL_MD5 = "6776db45399664729c1dd06cf77b4568"
LOTUS_MD5 = "92de55dcc4ece51e7b8b64e07dea44c1"
SPLIT_MD5 = "f3e59ce870f1340759bc3ec675f27c40"
DEMO_MD5 = "0a1e37f5d2b59cdc9325e637638df716"
BLEND_MD5 = "0e37828edc233d010bdd56a252eda54e"
GATE_OLD_MD5 = "913ea9979ea29c042e3627b3d3414560"  # history: CI90 hard; do NOT rewrite
UNIT_MD5 = {
    "S0001/wake": "c8905834d5edbce8edd5c698197c7c88",
    "S0001/rem": "a33154d3a5bd233048cfde51846bd661",
    "S0001/nrem": "8434eb01e1f337a201a3af4d52a17d5a",
    "S0001/allstage": "41bea8e07b3d1cb3a691c4dbde5a94dd",
    "S0001/nonspectral": "90f14b071e52c9104a791b9c412414d8",
    "I0006/wake": "357ad227e8e47bf2e7803ddaf00db958",
    "I0006/rem": "d58b04a4323984c04d5df560cf1d8d71",
    "I0006/nrem": "cc4b06f28168ff2c45a6f10371f19915",
    "I0006/allstage": "04c51c6fe325a36374a8f9c2adcb3367",
    "I0006/nonspectral": "5284c5cbe331cec31fc25e29794bcfd9",
    "I0002/wake": "7f2024eceb370009a28c2223d3f12d03",
    "I0002/rem": "837821bebe3ed0812c02d867a9629fdc",
    "I0002/nrem": "013d59ef55cc1c41b2bca1f5c03d4edd",
    "I0002/allstage": "594ff53fce11bf6e7caab18001d44be9",
    "I0002/nonspectral": "8be6004d6c3c1186d46f19d905ce6986",
}
M127A = {
    "S0001": ("matcha_loso_sharedenc/folds/S0001/probs_test.npz", "7aed4a72c36f167a7085c62e1928e737"),
    "I0006": ("matcha_loso_sharedenc/folds/I0006/probs_test.npz", "5eb7940842b18aa319c30d201671f872"),
    "I0002": ("matcha_loso_sharedenc/folds/I0002/probs_test.npz", "7e2b81a3ca7163abddd047e9ecf76d96"),
}
SOFM = {
    "S0001": ("0146m_v3/work/preds/SOF_M/test_S0001.npz", "ab8430629cf8c2d08b01c094e2343913"),
    "I0006": ("0146m_v3/work/preds/SOF_M/test_I0006.npz", "bc30a340f96dd086c82ecba1375c6d78"),
    "I0002": ("0146m_v3/work/preds/SOF_M/test_I0002.npz", "d759cca6c27597f069eae7c7fb0ebe69"),
}
PH_VARIANTS = {
    "A-noREM": (("wake", "nrem", "allstage", "nonspectral"), None),
    "A-noREM-noWake": (("nrem", "allstage", "nonspectral"), None),
    "A-nonspectral": (("nonspectral",), None),
    "A-nonspectral|rank": (("nonspectral",), ("rank",)),
    "A-nrem": (("nrem",), None),
}
LABEL_PH = ("POST-HOC / DESCRIPTIVE - view choice informed by 0158 on test sites, selection bias")
LABEL_CV = ("POST-HOC / DESCRIPTIVE - view drop chosen on fit-institution OOB nights only "
            "(no test-site labels); add-on itself proposed after 0158, so still descriptive")
OUT_OF_SCOPE = (
    "0158_brancha_dissect_r1 (dissection; no SSM Δ-vs-F-B gate arm)",
    "0159_lc_r1 LC slope curves (descriptive LC; not a night-score Δ gate arm)",
    "0160_fb_lc_r1 (F-B learning curve; not a Δ-vs-F-B gate arm)",
    "0161_dslope_r1 (Δslope diagnostic; not a Δ-vs-F-B gate arm)",
    "0162_ci2_shift_r1 / 0163_ci1_density_r1 (diagnostics; do not change)",
)
# Token-aware date/follow-up/visit/days ban (Hongi t146u).
# Separators = start/end and any non-alphanumeric (so "_" / "-" split tokens).
# Bans whole tokens / clear field names: date, creation, follow, followup, time, visit,
# tte, event, year, month, day, days, fullmeta, m126, and days_since / days-since.
# Does NOT match the letters "date" inside another word (esp. candidate → oob_auroc_age_by_candidate).
# 0164 r1 FAILED rc 8 on that false positive; 0165 tightens the guard. See DESIGN.
_DATE_TOKEN = (
    r"date|creation|follow(?:up)?|time|visit|tte|event|year|month|days?|"
    r"fullmeta|m126|days[_-]since"
)
DATE_RE = re.compile(rf"(?i)(?:^|[^a-z0-9])(?:{_DATE_TOKEN})(?:[^a-z0-9]|$)")
NIGHT_RE = re.compile(r"(?i)(sub-|ses-|night_id|bidsfolder)")


def refuse(msg, rc=2):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_md5(path, want, label):
    p = Path(path)
    if not p.is_file():
        refuse(f"{label} not found: {p}", 5)
    got = md5_file(p)
    if got != want:
        refuse(f"{label} md5 {got} != pinned {want}", 3)
    return got


def date_guard(names, where="name"):
    bad = sorted({str(n) for n in names if DATE_RE.search(str(n))})
    if bad:
        refuse(f"DATE/FOLLOW-UP BAN (Hongi t146u): {where} match banned patterns: {bad[:12]}", 8)


def cpu_guard():
    if "CUDA_VISIBLE_DEVICES" not in os.environ or os.environ["CUDA_VISIBLE_DEVICES"] != "":
        refuse('CUDA_VISIBLE_DEVICES must be set to "" (CPU only)', 2)


def write_once(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        refuse(f"output exists (write-once): {path}", 4)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return md5_file(path)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    return o


def assert_no_night_ids(obj, path_hint="json"):
    blob = json.dumps(obj, default=str)
    if NIGHT_RE.search(blob):
        refuse(f"aggregate {path_hint} would contain night-id-like strings", 4)


def pctl(v, q):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if v.size else None


def _nanmean(M, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(M, axis=axis)


def blend(rA, rB, wB=W_B):
    rA = np.asarray(rA, float)
    rB = np.asarray(rB, float)
    rBf = np.where(np.isfinite(rB), rB, rA)
    return (1.0 - wB) * rA + wB * rBf


def pct_rank(x, ref):
    ref = np.sort(np.asarray(ref, float))
    x = np.asarray(x, float)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + 0.5 * (hi - lo)) / ref.size


def avg_rank(x) -> np.ndarray:
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def within_site_mean_rank_blend(a, b, site, w=0.5) -> np.ndarray:
    site = np.asarray(site).astype(str)
    out = np.full(site.size, np.nan)
    for s in SITES:
        m = np.flatnonzero(site == s)
        if m.size == 0:
            continue
        ra = avg_rank(np.asarray(a, float)[m]) / m.size
        rb = avg_rank(np.asarray(b, float)[m]) / m.size
        out[m] = w * ra + (1.0 - w) * rb
    return out


def subsample(fit_idx, site, y, seed, frac=SUBSAMPLE_FRAC):
    """Byte-equivalent to models_0154.subsample (70% stratified; seed+[154])."""
    rng = np.random.default_rng([seed, 154])
    fit_idx = np.asarray(fit_idx, int)
    keep = []
    for s in SITES:
        for lab in (0, 1):
            m = fit_idx[(site[fit_idx] == s) & (y[fit_idx] == lab)]
            if m.size:
                k = max(1, int(round(frac * m.size)))
                keep.append(rng.choice(m, k, replace=False))
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)


def larger_training_site(site_arr, fold):
    c = {s: int((site_arr == s).sum()) for s in SITES if s != fold}
    return max(c, key=lambda s: (c[s], s))


def load_split(path, want_md5):
    check_md5(path, want_md5, "split")
    sp = json.loads(Path(path).read_text())
    order, site, ids_by_site = [], [], {}
    for s in SITES:
        ids = [str(i) for i in sp["rounds"][s]["test"]]
        if len(ids) != EXPECT_N[s]:
            refuse(f"split {s} n={len(ids)} != {EXPECT_N[s]}", 5)
        ids_by_site[s] = ids
        order.extend(ids)
        site.extend([s] * len(ids))
    return {"order": order, "site": np.asarray(site), "ids_by_site": ids_by_site, "raw": sp}


def load_labels(demo, score_pool_path, ids_by_site):
    check_md5(demo, DEMO_MD5, "demographics")
    # import score_pool via ci_eval for parse_bool / age_auc path
    spmod, spmeta = ce.import_score_pool(score_pool_path)
    y, age, site, info = ce.load_labels(demo, spmod, ids_by_site)
    date_guard(list(info.keys()) if isinstance(info, dict) else [], "label meta")
    return y, age, site, info, spmod, spmeta


def load_fb(sp, path, want_md5):
    check_md5(path, want_md5, "0150 blend_0150.npz")
    z = np.load(path, allow_pickle=False)
    date_guard(list(z.files) + [str(path)], "blend keys")
    for k in ("night_ids", FB_KEY, FBLEND_KEY):
        if k not in z.files:
            refuse(f"blend_0150.npz lacks {k}", 5)
    ids = [str(x) for x in z["night_ids"]]
    ix = {n: i for i, n in enumerate(ids)}
    if len(ix) != len(ids) or set(ix) != set(sp["order"]):
        refuse("blend_0150 night set != split", 5)
    o = np.asarray([ix[n] for n in sp["order"]])
    rB = np.asarray(z[FB_KEY], float)[o]
    fblend = np.asarray(z[FBLEND_KEY], float)[o]
    n_nan = int((~np.isfinite(rB)).sum())
    if n_nan != FB_EXPECT_NAN:
        refuse(f"0150 F-B NaN count {n_nan} != documented {FB_EXPECT_NAN}", 5)
    return rB, fblend, n_nan


def load_unit(fits_dir, fold, view):
    p = Path(fits_dir) / fold / f"{view}.npz"
    check_md5(p, UNIT_MD5[f"{fold}/{view}"], f"0156 fit unit {fold}/{view}")
    z = dict(np.load(p, allow_pickle=False))
    date_guard([str(x) for x in z["cols"]], "unit cols")
    z["meta"] = json.loads(str(z["meta"]))
    if tuple(z["meta"]["kinds"]) != KINDS:
        refuse("unit kinds != (lr, hgb, rank)", 5)
    return z


def load_0156_units(sp, fits_dir):
    """Reconstruct A / A-T from existing 0156 fit units (NO refit)."""
    n = len(sp["order"])
    views_i = {v: np.full(n, np.nan) for v in AM_VIEWS}
    views_t = {v: np.full(n, np.nan) for v in AM_VIEWS}
    fit_ref = {}
    U = {}
    for f in SITES:
        fv = {}
        for v in AM_VIEWS:
            u = load_unit(fits_dir, f, v)
            U[(f, v)] = u
            te = u["te_idx"]
            if not np.array_equal(te, np.flatnonzero(sp["site"] == f)):
                refuse("unit test rows != split", 5)
            views_i[v][te] = _nanmean(u["test_pct"], 0)
            views_t[v][te] = _nanmean(u["test_pct_T"], 0)
            r = np.full(n, np.nan)
            r[u["fit_idx"]] = _nanmean(u["fit_pct"], 0)
            fv[v] = r
        fs = _nanmean(np.stack([fv[v] for v in AM_VIEWS], 1), 1)
        fit_ref[f] = fs[np.isfinite(fs)]
    A = _nanmean(np.stack([views_i[v] for v in AM_VIEWS], 1), 1)
    AT = _nanmean(np.stack([views_t[v] for v in AM_VIEWS], 1), 1)
    A = np.where(np.isfinite(A), A, 0.5)
    AT = np.where(np.isfinite(AT), AT, 0.5)
    return A, AT, fit_ref, U


def rerank(A, fit_ref, site):
    out = np.full(A.shape, np.nan)
    for f in SITES:
        m = site == f
        out[m] = pct_rank(A[m], fit_ref[f])
    return out


def wsel_blend(spm, y, age, site, rA, rB):
    out = np.full(rA.shape, np.nan)
    chosen = {}
    for f in SITES:
        others = [s for s in SITES if s != f]
        best = None
        for w in W_GRID:
            s = blend(rA, rB, w)
            v = np.mean([spm.age_auc(y[site == o], s[site == o], age[site == o]) for o in others])
            key = (round(float(v), 12), -abs(w - W_B), -w)
            if best is None or key > best[0]:
                best = (key, w, float(v))
        chosen[f] = {"w": best[1], "other_folds_mean_auroc_age": best[2]}
        m = site == f
        out[m] = blend(rA, rB, best[1])[m]
    return out, chosen


def rows_of(meta, kinds):
    ks, nseed = meta["kinds"], len(meta["seeds"])
    if kinds is None:
        return np.arange(len(ks) * nseed)
    return np.concatenate([np.arange(ks.index(k) * nseed, (ks.index(k) + 1) * nseed) for k in kinds])


def variant_score(U, sp, views, kinds=None, per_fold_views=None):
    n = len(sp["order"])
    out = np.full(n, np.nan)
    for fold in SITES:
        vs = per_fold_views[fold] if per_fold_views else views
        st = np.full((n, len(vs)), np.nan)
        for j, v in enumerate(vs):
            u = U[(fold, v)]
            st[u["te_idx"], j] = _nanmean(u["test_pct"][rows_of(u["meta"], kinds)], 0)
        m = sp["site"] == fold
        out[m] = _nanmean(st[m], 1)
    return np.where(np.isfinite(out), out, 0.5)


def oob_view_scores(U, sp, y, fold):
    site = sp["site"]
    big = larger_training_site(site, fold)
    out, chk = {}, {}
    for v in AM_VIEWS:
        u = U[(fold, v)]
        if u["meta"]["fit_institution"] != big:
            refuse("unit fit institution != larger training site", 5)
        seeds = u["meta"]["seeds"]
        fi = u["fit_idx"]
        oob = np.zeros(u["fit_pct"].shape, bool)
        for k in range(u["fit_pct"].shape[0]):
            sub = subsample(np.flatnonzero(site == big), site, y, seeds[k % len(seeds)])
            oob[k] = ~np.isin(fi, sub)
        chk[v] = {"oob_fraction_mean": float(oob.mean()), "nights_with_no_oob_model": int((~oob.any(0)).sum())}
        s = np.full(len(sp["order"]), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            s[fi] = np.nanmean(np.where(oob, u["fit_pct"], np.nan), 0)
        out[v] = s
    return big, out, chk


def choose_drop(spa, y, age, site, big, oob):
    m = site == big
    cands = [("none", AM_VIEWS)] + [(f"drop {v}", tuple(w for w in AM_VIEWS if w != v)) for v in AM_VIEWS]
    res = {}
    for name, vs in cands:
        s = _nanmean(np.stack([oob[v] for v in vs], 1), 1)
        s = np.where(np.isfinite(s), s, 0.5)
        res[name] = float(spa.age_auc(y[m], s[m], age[m]))
    best = max(cands, key=lambda t: (round(res[t[0]], 12), t[0] == "none"))
    return best[0], best[1], res



def contrast_ci80(ba, bb, na, nb):
    d_point = ba["point_ssm"] - bb["point_ssm"]
    if not (math.isfinite(ba["point_ssm"]) and math.isfinite(bb["point_ssm"])):
        d_point = None
    dd = ba["boot_ssm"] - bb["boot_ssm"]
    fin = dd[np.isfinite(dd)]
    lo80, hi80 = pctl(dd, 10), pctl(dd, 90)
    lo90, hi90 = pctl(dd, 5), pctl(dd, 95)
    lo95, hi95 = pctl(dd, 2.5), pctl(dd, 97.5)
    n_used = int(fin.size)
    n_le0 = int((fin <= 0).sum()) if n_used else 0
    p1 = (1 + n_le0) / (1 + n_used) if n_used else None
    win = bool(d_point is not None and d_point > 0 and lo80 is not None and lo80 > 0)
    verdict = "WIN" if win else "FAIL"
    per_site = {}
    for s in SITES:
        ds = ba["boot_site"][s] - bb["boot_site"][s]
        pa, pb = ba["point_auroc_age"][s], bb["point_auroc_age"][s]
        per_site[s] = {
            "point": float(pa - pb) if math.isfinite(pa) and math.isfinite(pb) else None,
            "ci80": [pctl(ds, 10), pctl(ds, 90)],
            "ci90": [pctl(ds, 5), pctl(ds, 95)],
            "ci95": [pctl(ds, 2.5), pctl(ds, 97.5)],
            "role": "primary_component" if s in PRIMARY_SITES else "report_only",
        }
    return {
        "arm": na,
        "comparator": nb,
        "ssm_arm": float(ba["point_ssm"]) if math.isfinite(ba["point_ssm"]) else None,
        "ssm_comparator": float(bb["point_ssm"]) if math.isfinite(bb["point_ssm"]) else None,
        "delta_ssm": float(d_point) if d_point is not None else None,
        "ci80": [lo80, hi80],
        "ci_low80": lo80,
        "ci_high80": hi80,
        "ci90": [lo90, hi90],
        "ci_low90": lo90,
        "ci_high90": hi90,
        "ci95": [lo95, hi95],
        "ci_low95": lo95,
        "ci_high95": hi95,
        "p_one_sided": p1,
        "n_boot_used": n_used,
        "n_draws_le0": n_le0,
        "verdict_CI80": verdict,
        "WIN_CI80": win,
        "per_site_delta": per_site,
        "rule": "t178u: WIN iff Delta>0 AND CI_low80>0 (10th pct); else FAIL. Soft only; report CI90+CI95.",
    }


def load_expect(path: Path) -> dict:
    obj = json.loads(path.read_text())
    return obj["expect"]


def apply_repro(row, expect, arm):
    """Attach published CI90/Δ reproduction; mark NOT_INTERPRETED on mismatch (rc handled by caller)."""
    e = expect.get(arm)
    out = {"published": e, "ok": None, "status": "no_published_expect"}
    if e is None:
        return out
    if "delta" not in e:
        # baseline F-B: check SSM only elsewhere
        out["status"] = "baseline_no_delta"
        out["ok"] = True
        return out
    ok_d = abs(row["delta_ssm"] - e["delta"]) <= REPRO_TOL_CI
    ok_90 = row["ci_low90"] is not None and abs(row["ci_low90"] - e["ci_low90"]) <= REPRO_TOL_CI
    ok_s = abs(row["ssm_arm"] - e["ssm"]) <= REPRO_TOL_CI
    ok = bool(ok_d and ok_90 and ok_s)
    out.update({"ok": ok, "status": "ok" if ok else "NOT_INTERPRETED",
                "tol": REPRO_TOL_CI,
                "got": {"ssm": row["ssm_arm"], "delta": row["delta_ssm"], "ci_low90": row["ci_low90"]}})
    if not ok:
        row["verdict_CI80"] = "NOT_INTERPRETED"
        row["WIN_CI80"] = False
        row["repro_fail"] = True
    return out


def na_row(arm, reason, section, label=None):
    return {
        "arm": arm,
        "section": section,
        "label": label,
        "status": "N/A",
        "reason": reason,
        "ssm": None,
        "auroc_I0006": None,
        "auroc_I0002": None,
        "auroc_S0001": None,
        "delta_ssm": None,
        "ci_low80": None,
        "ci_high80": None,
        "ci_low90": None,
        "ci_low95": None,
        "verdict_CI80": "N/A",
        "WIN_CI80": False,
    }


def row_from_boot(arm, b, section, label=None):
    return {
        "arm": arm,
        "section": section,
        "label": label,
        "status": "ok",
        "ssm": float(b["point_ssm"]),
        "auroc_I0006": float(b["point_auroc_age"]["I0006"]),
        "auroc_I0002": float(b["point_auroc_age"]["I0002"]),
        "auroc_S0001": float(b["point_auroc_age"]["S0001"]),
        "ssm_ci80": [pctl(b["boot_ssm"], 10), pctl(b["boot_ssm"], 90)],
        "ssm_ci90": [pctl(b["boot_ssm"], 5), pctl(b["boot_ssm"], 95)],
        "ssm_ci95": [pctl(b["boot_ssm"], 2.5), pctl(b["boot_ssm"], 97.5)],
    }


def fits_present(fits_dir: Path) -> bool:
    return all((fits_dir / f / f"{v}.npz").is_file() for f in SITES for v in AM_VIEWS)


def run(args) -> int:
    cpu_guard()
    if os.environ.get("LOTUS_0165_SELFTEST") == "1" and not args.allow_selftest_env:
        refuse("LOTUS_0165_SELFTEST set (refused for launch)", 5)
    t0 = time.time()
    root = Path(args.root)
    out_json = Path(args.out)
    out_md = Path(args.out_md)
    for p in (out_json, out_md):
        if p.exists():
            refuse(f"output exists (write-once): {p}", 4)

    # vendor pin
    got_ci = md5_file(VENDOR_SSM / "vendor" / "ci_eval.py")
    if got_ci != CI_EVAL_MD5:
        refuse(f"vendored ci_eval.md5 {got_ci} != {CI_EVAL_MD5}", 3)
    if sc.N_BOOT != N_BOOT or sc.BOOT_SEED != BOOT_SEED or tuple(sc.SITES) != SITES:
        refuse("vendored ssm_core constants drifted", 3)

    expect = load_expect(Path(args.expect))
    date_guard(list(expect.keys()), "expect arm names")

    sp = load_split(args.split, SPLIT_MD5)
    check_md5(args.score_pool, SCORE_POOL_MD5, "score_pool")
    # lotus checked inside import_score_pool when using server score_pool
    y, age, site, labinfo, spmod, spmeta = load_labels(args.demo, args.score_pool, sp["ids_by_site"])
    if not np.array_equal(np.asarray(site).astype(str), sp["site"].astype(str)):
        refuse("label site order != split order", 5)
    spa = sc.load_age_auc(args.score_pool, prefer_vendor=bool(args.prefer_vendor_metric))

    rB, fblend, n_nan = load_fb(sp, args.blend, BLEND_MD5)
    FB = np.where(np.isfinite(rB), rB, 0.5)

    scores = {"0150 F-B": FB}
    labels = {"0150 F-B": "comparator / baseline (Δ=0 by definition)"}
    sections = {"0150 F-B": "BASELINE"}
    availability = {"0150 F-B": "ok", "0156_fits": "unknown", "0157_members": "unknown", "0159_posthoc": "unknown"}
    notes = []

    # ---- 0156 (+ F-blend from same npz) ----
    fits_dir = Path(args.fits_0156)
    if fits_present(fits_dir):
        availability["0156_fits"] = "ok"
        A, AT, fit_ref, U = load_0156_units(sp, fits_dir)
        scores["0156 A"] = A
        scores["0156 blend(A,B)"] = blend(A, rB)
        scores["0156 A-T (transductive, flagged)"] = AT
        scores["0156 blend(A-T,B) (transductive, flagged)"] = blend(AT, rB)
        scores["0156 blend(A_rerank,B) (descriptive)"] = blend(rerank(A, fit_ref, site), rB)
        scores["0156 blend_wsel(A,B) (descriptive)"], wchosen = wsel_blend(spa, y, age, site, A, rB)
        scores["0150 F-blend"] = fblend
        for k in list(scores):
            if k.startswith("0156"):
                labels[k] = "0156 rescore (from existing fit units; no refit)"
                sections[k] = "0156"
        labels["0150 F-blend"] = "0150 F-blend (same blend npz; Δ vs F-B from 0156 score JSON)"
        sections["0150 F-blend"] = "OPTIONAL_0150"
        notes.append({"w_selected_on_other_folds": wchosen})
        # ---- 0159 posthoc from same units ----
        availability["0159_posthoc"] = "ok"
        for name, (vs, ks) in PH_VARIANTS.items():
            Av = variant_score(U, sp, vs, ks)
            scores[f"0159 PH {name}"] = Av
            labels[f"0159 PH {name}"] = LABEL_PH
            sections[f"0159 PH {name}"] = "0159_POSTHOC"
            for wb in W_B_POSTHOC:
                k = f"0159 PH {name} + F-B (wA/wB {1 - wb:.1f}/{wb:.1f})"
                scores[k] = blend(Av, rB, wb)
                labels[k] = LABEL_PH
                sections[k] = "0159_POSTHOC"
        choice, per_fold_views = {}, {}
        for fold in SITES:
            big, oob, chk = oob_view_scores(U, sp, y, fold)
            nm, vs, res = choose_drop(spa, y, age, site, big, oob)
            per_fold_views[fold] = vs
            choice[fold] = {"chosen_on": f"{big} OOB nights (fit institution of fold {fold})",
                            "chosen": nm, "oob_auroc_age_by_candidate": res, "oob_check": chk}
        Acv = variant_score(U, sp, None, None, per_fold_views)
        scores["0159 PH A-dropCV"] = Acv
        labels["0159 PH A-dropCV"] = LABEL_CV
        sections["0159 PH A-dropCV"] = "0159_POSTHOC"
        for wb in W_B_POSTHOC:
            k = f"0159 PH A-dropCV + F-B (wA/wB {1 - wb:.1f}/{wb:.1f})"
            scores[k] = blend(Acv, rB, wb)
            labels[k] = LABEL_CV if wb == W_B else LABEL_CV + "; weight not the paper's 0.4 -> post-hoc"
            sections[k] = "0159_POSTHOC"
        notes.append({"dropCV_choice": choice})
    else:
        availability["0156_fits"] = "ABSENT"
        availability["0159_posthoc"] = "ABSENT"
        notes.append("0156 fits missing -> 0156 and 0159 PH arms marked N/A (do not invent)")

    # ---- 0157 ----
    def _member(spec, key, id_key, name):
        order = sp["order"]
        pos = {n: i for i, n in enumerate(order)}
        arr = np.full(len(order), np.nan)
        md = {}
        for s in SITES:
            rel, want = spec[s]
            p = Path(rel)
            if not p.is_absolute():
                p = root / rel
            # env overrides
            env_key = f"0165_{name.replace(' ', '_').upper()}_{s}"
            if os.environ.get(env_key):
                p = Path(os.environ[env_key])
            if not p.is_file():
                raise FileNotFoundError(str(p))
            check_md5(p, want, f"{name} {s}")
            z = np.load(p, allow_pickle=False)
            date_guard(list(z.files), f"{name} {s}")
            ids = [str(x) for x in z[id_key].tolist()]
            if sorted(ids) != sorted(sp["ids_by_site"][s]):
                refuse(f"{name} {s}: night set != split", 5)
            vals = np.asarray(z[key], float)
            if not np.isfinite(vals).all():
                refuse(f"{name} {s}: non-finite", 5)
            arr[[pos[i] for i in ids]] = vals
            md[s] = want
        return arr, md

    try:
        m127, _ = _member(M127A, "prob", "night_id", "M127a")
        sof, _ = _member(SOFM, "p_ci", "night_ids", "SOF_M")
        scores["0157 E1"] = within_site_mean_rank_blend(FB, m127, site, 0.5)
        scores["0157 E2"] = within_site_mean_rank_blend(FB, sof, site, 0.5)
        labels["0157 E1"] = "0157 equal-weight within-site mean-rank (F-B + M127a)"
        labels["0157 E2"] = "0157 equal-weight within-site mean-rank (F-B + SOF_M)"
        sections["0157 E1"] = sections["0157 E2"] = "0157"
        availability["0157_members"] = "ok"
    except FileNotFoundError as e:
        availability["0157_members"] = f"ABSENT ({e})"
        notes.append(f"0157 member preds missing ({e}) -> E1/E2 N/A")

    date_guard(list(scores.keys()), "arm names")
    for k, v in scores.items():
        if not np.isfinite(v).all():
            refuse(f"arm {k}: non-finite scores", 5)

    draws = sc.boot_draws(site, n_boot=N_BOOT, seed=BOOT_SEED)
    boots = {k: sc.arm_ssm_boot(spa, y, v, age, site, draws) for k, v in scores.items()}

    # F-B reproduction gate
    fb = boots["0150 F-B"]
    if abs(fb["point_ssm"] - FB_SSM) > REPRO_TOL_SSM:
        refuse(f"F-B SSM {fb['point_ssm']} != pinned {FB_SSM} (tol {REPRO_TOL_SSM})", 7)
    e_fb = expect["0150 F-B"]
    for s, key in (("I0006", "auroc_I0006"), ("I0002", "auroc_I0002"), ("S0001", "auroc_S0001")):
        if abs(fb["point_auroc_age"][s] - e_fb[key]) > REPRO_TOL_SSM:
            refuse(f"F-B {s} auroc mismatch", 7)

    table = []
    contrasts = {}
    repro = {}
    na_arms = []

    # baseline row
    br = row_from_boot("0150 F-B", fb, "BASELINE", labels["0150 F-B"])
    br.update({"delta_ssm": 0.0, "ci_low80": None, "ci_high80": None, "ci_low90": None, "ci_low95": None,
               "verdict_CI80": "BASELINE", "WIN_CI80": False})
    table.append(br)

    # planned arms that may be N/A
    planned_0156 = [
        "0156 A", "0156 blend(A,B)",
        "0156 A-T (transductive, flagged)", "0156 blend(A-T,B) (transductive, flagged)",
        "0156 blend(A_rerank,B) (descriptive)", "0156 blend_wsel(A,B) (descriptive)",
    ]
    planned_0157 = ["0157 E1", "0157 E2"]
    planned_0159 = []
    for name in PH_VARIANTS:
        planned_0159.append(f"0159 PH {name}")
        for wb in W_B_POSTHOC:
            planned_0159.append(f"0159 PH {name} + F-B (wA/wB {1 - wb:.1f}/{wb:.1f})")
    planned_0159 += [
        "0159 PH A-dropCV",
        *(f"0159 PH A-dropCV + F-B (wA/wB {1 - wb:.1f}/{wb:.1f})" for wb in W_B_POSTHOC),
    ]
    planned_opt = ["0150 F-blend"]

    def handle_arm(arm, section, label_default=None):
        if arm not in boots:
            r = na_row(arm, availability.get("0156_fits" if section.startswith("015") else "missing",
                                            "night scores unavailable"), section, label_default)
            table.append(r)
            na_arms.append(arm)
            return
        b = boots[arm]
        r = row_from_boot(arm, b, section, labels.get(arm, label_default))
        ct = contrast_ci80(b, fb, arm, "0150 F-B")
        r.update({
            "delta_ssm": ct["delta_ssm"],
            "ci80": ct["ci80"], "ci_low80": ct["ci_low80"], "ci_high80": ct["ci_high80"],
            "ci90": ct["ci90"], "ci_low90": ct["ci_low90"], "ci_high90": ct["ci_high90"],
            "ci95": ct["ci95"], "ci_low95": ct["ci_low95"], "ci_high95": ct["ci_high95"],
            "p_one_sided": ct["p_one_sided"], "n_boot_used": ct["n_boot_used"],
            "verdict_CI80": ct["verdict_CI80"], "WIN_CI80": ct["WIN_CI80"],
            "per_site_delta": ct["per_site_delta"],
        })
        rr = apply_repro(ct, expect, arm)
        repro[arm] = rr
        if rr.get("status") == "NOT_INTERPRETED":
            r["verdict_CI80"] = "NOT_INTERPRETED"
            r["WIN_CI80"] = False
            r["repro"] = rr
        else:
            r["repro"] = rr
        contrasts[arm] = ct
        table.append(r)

    for arm in planned_0156:
        handle_arm(arm, "0156", "0156 arm")
    for arm in planned_0157:
        if arm not in boots:
            table.append(na_row(arm, str(availability.get("0157_members")), "0157"))
            na_arms.append(arm)
        else:
            handle_arm(arm, "0157")
    for arm in planned_0159:
        if arm not in boots:
            table.append(na_row(arm, "0156 fits / night scores unavailable", "0159_POSTHOC", LABEL_PH))
            na_arms.append(arm)
        else:
            handle_arm(arm, "0159_POSTHOC", LABEL_PH)
    for arm in planned_opt:
        if arm in boots:
            handle_arm(arm, "OPTIONAL_0150")

    # hard fail if any non-N/A arm failed repro
    bad = [a for a, r in repro.items() if r.get("status") == "NOT_INTERPRETED"]
    if bad and not args.allow_repro_fail:
        refuse(f"reproduction gate failed for arms {bad} (published Δ/CI_low90 mismatch)", 7)

    # sort display: by section order then -ssm
    sec_order = {"BASELINE": 0, "0156": 1, "0157": 2, "0159_POSTHOC": 3, "OPTIONAL_0150": 4}
    table_sorted = sorted(
        table,
        key=lambda r: (sec_order.get(r.get("section"), 9),
                       -(r["ssm"] if isinstance(r.get("ssm"), (int, float)) and math.isfinite(r["ssm"]) else -1e9),
                       r["arm"]),
    )

    res = {
        "exp": EXP,
        "version": VERSION,
        "status": "RESCORE under CI80 hard gate (Hongi t178u); exploratory vs original CI90/CI95 DESIGN",
        "gate": {
            "authority": "Hongi t177u then correction t178u (Head relayed 2026-10-30 Discussion)",
            "hard": "WIN iff Delta>0 AND CI_low80>0 (10th pct of paired within-site bootstrap Δ)",
            "also_report": ["CI90 (5th)", "CI95 (2.5th)"],
            "soft_only": True,
            "no_separate_CI95_soft_action": True,
            "old_gate_file_history_md5_CI90": GATE_OLD_MD5,
            "note": "This package owns the CI80 rule for the rescore table; do not silently rewrite the old locked CI90 file.",
            "binary_verdict": "WIN iff Delta>0 and CI_low80>0 else FAIL (N/A / NOT_INTERPRETED reserved)",
        },
        "bootstrap": {
            "n_boot": N_BOOT,
            "seed": BOOT_SEED,
            "scheme": "within-site paired night resampling; SSM recomputed per draw; vendored ssm0150.boot_draws (= ci_eval)",
            "ci_eval_md5": CI_EVAL_MD5,
            "age_gap": "|Δage|≤2 via lotus_metric / score_pool",
        },
        "comparator": {
            "arm": "0150 F-B",
            "ssm": FB_SSM,
            "blend_md5": BLEND_MD5,
            "key": FB_KEY,
            "nan_to_half": n_nan,
            "reproduction_ok": True,
            "tol": REPRO_TOL_SSM,
        },
        "availability": availability,
        "out_of_scope": list(OUT_OF_SCOPE),
        "table": clean(table_sorted),
        "contrasts": clean(contrasts),
        "reproduction": clean(repro),
        "na_arms": na_arms,
        "notes": clean(notes),
        "labels": labinfo if isinstance(labinfo, dict) else {"info": str(labinfo)},
        "score_pool": spmeta,
        "vendor_md5": {
            "vendor/ssm0150/ssm_core.py": md5_file(VENDOR_SSM / "ssm_core.py"),
            "vendor/ssm0150/vendor/ci_eval.py": got_ci,
            "vendor/ssm0150/vendor/score_pool.py": md5_file(VENDOR_SSM / "vendor" / "score_pool.py"),
            "vendor/ssm0150/vendor/lotus_metric.py": md5_file(VENDOR_SSM / "vendor" / "lotus_metric.py"),
        },
        "inputs": {
            "split_md5": SPLIT_MD5,
            "demo_md5": DEMO_MD5,
            "blend_md5": BLEND_MD5,
            "unit_md5": UNIT_MD5 if availability["0156_fits"] == "ok" else "not_loaded",
            "m127a": M127A if availability["0157_members"] == "ok" else "not_loaded",
            "sof_m": SOFM if availability["0157_members"] == "ok" else "not_loaded",
        },
        "no_gpu": True,
        "no_refit": True,
        "no_deletes": True,
        "elapsed_s": round(time.time() - t0, 2),
        "run_info": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "exp": EXP,
            "version": VERSION,
        },
    }
    assert_no_night_ids(res, "0165 json")
    date_guard(list(_walk_keys(res)), "output keys")

    jmd5 = write_once(out_json, json.dumps(clean(res), indent=2, sort_keys=False) + "\n")
    mmd5 = write_once(out_md, render_md(res))
    print(f"DONE json_md5={jmd5} md_md5={mmd5} elapsed_s={res['elapsed_s']}", flush=True)
    wins = [r["arm"] for r in table_sorted if r.get("WIN_CI80")]
    print(f"CI80_WINS={wins if wins else 'none'}", flush=True)
    return 0


def _walk_keys(o, acc=None):
    if acc is None:
        acc = []
    if isinstance(o, dict):
        for k, v in o.items():
            acc.append(k)
            _walk_keys(v, acc)
    elif isinstance(o, list):
        for v in o:
            _walk_keys(v, acc)
    return acc


def f3(x):
    return "NA" if x is None else f"{x:+.6f}" if isinstance(x, float) else str(x)


def render_md(res: dict) -> str:
    L = [
        f"# {EXP} — RESCORE under CI80 hard gate (t178u)",
        "",
        f"**Status:** {res['status']}",
        "",
        "Hard rule: WIN iff Δ>0 AND CI_low80>0 (10th pct). Soft only; CI90/CI95 reported. No refit. Aggregates only.",
        "",
        f"Comparator 0150 F-B SSM = {res['comparator']['ssm']:.12f} (repro ok).",
        "",
        "| section | arm | SSM | I0006 | I0002 | S0001 (r-o) | Δ vs F-B | CI_low80 | CI_low90 | CI_low95 | verdict_CI80 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in res["table"]:
        L.append(
            f"| {r.get('section')} | {r['arm']} | {f3(r.get('ssm')).lstrip('+')} | "
            f"{f3(r.get('auroc_I0006')).lstrip('+')} | {f3(r.get('auroc_I0002')).lstrip('+')} | "
            f"{f3(r.get('auroc_S0001')).lstrip('+')} | {f3(r.get('delta_ssm'))} | "
            f"{f3(r.get('ci_low80'))} | {f3(r.get('ci_low90'))} | {f3(r.get('ci_low95'))} | "
            f"{r.get('verdict_CI80')} |"
        )
    L += ["", "## Out of scope (no Δ-vs-F-B SSM gate claim)", ""]
    for x in res["out_of_scope"]:
        L.append(f"- {x}")
    L += ["", "## Availability", ""]
    for k, v in res["availability"].items():
        L.append(f"- {k}: {v}")
    if res.get("na_arms"):
        L += ["", f"N/A arms: {', '.join(res['na_arms'])}"]
    L += ["", "0159 PH arms remain POST-HOC / selection-biased (view choice informed by 0158).", ""]
    return "\n".join(L)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.environ.get("R", "/media/user/d/HONGYI"))
    ap.add_argument("--split", default=None)
    ap.add_argument("--demo", default=None)
    ap.add_argument("--score-pool", default=None)
    ap.add_argument("--blend", default=None)
    ap.add_argument("--fits-0156", default=None, help="0156 work/fits dir (15 units)")
    ap.add_argument("--expect", default=str(HERE / "inputs_box" / "published_expect.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--prefer-vendor-metric", action="store_true")
    ap.add_argument("--allow-selftest-env", action="store_true")
    ap.add_argument("--allow-repro-fail", action="store_true", help="selftest only")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    R = Path(args.root)
    if args.split is None:
        args.split = os.environ.get("SPLIT_0165", str(R / "splits" / "main_loso_v1.json"))
    if args.demo is None:
        args.demo = os.environ.get("DEMO_0165", str(R / "DATASET" / "cinc_small_training" / "demographics.csv"))
    if args.score_pool is None:
        args.score_pool = os.environ.get("POOL_0165", str(R / "matcha_loso" / "score_pool.py"))
    if args.blend is None:
        args.blend = os.environ.get("BLEND_0165", str(R / "0150_ssl_siren_r2" / "work" / "blend" / "blend_0150.npz"))
    if args.fits_0156 is None:
        args.fits_0156 = os.environ.get(
            "FITS156_0165", str(R / "0156_siren_branchA_r1" / "work" / "fits")
        )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
