"""ci_eval v1.0 (rnd 2026-10-21): night-level CI prediction + age-conditioned AUROC evaluation for B2 and 0132.

IDENTICAL copy in /workspace/rnd/exp/B2 and /workspace/rnd/exp/0132 (same md5).
Metric (PROTOCOL s3.1, Hongi 2026-10-21 11:38 / 12:02, mandatory):
  headline = age-conditioned AUROC, lotus_metric.auroc_age(gap=2) (md5 92de55dc...), called through the audited
  score_pool.age_auc (score_pool.py md5 6776db45..., imported, not modified) on RAW scores of all 3 sites pooled and
  computed ONCE ('cara 1'). Plain AUROC appears only as 'secondary_plain_auroc' (labelled, never a decision input).
Model (locked): sklearn LogisticRegression(default penalty = L2, C=1.0, solver='lbfgs', max_iter=10000), outer folds =
  main_loso_v1 leave-one-site-out; missing feature values filled with the TRAINING-fold column mean; standardisation
  with TRAINING-fold mean/sd only; score = predicted probability (raw, not ranked).
Bootstrap: 2000 reps, seed 20261021, nights resampled with replacement INSIDE each site (site-stratified, as
  score_pool.py / lotus_metric.bootstrap_delta); both arms use the same draw (paired). Per-site values use the same
  draws restricted to that site. Reps where a value is undefined (no age-matched pair) are dropped and counted.
Outcome rules (locked before data, B2 DESIGN.rnd.md; precedence top to bottom):
  win          CI_low(delta pooled) > 0 AND delta point > 0 in S0001 AND in I0006
  lose         CI_high(delta pooled) < 0
  not-worse    CI_low(delta pooled) > -0.02
  inconclusive otherwise.  'helps' is true ONLY for win.
C1 criterion (Hongi): CI_low(pooled auroc_age of an arm) > 0.6295.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import warnings
from pathlib import Path

import numpy as np

VERSION = "ci_eval 1.0"
SCORE_POOL_MD5 = "6776db45399664729c1dd06cf77b4568"
LOTUS_MD5 = "92de55dcc4ece51e7b8b64e07dea44c1"
SITES = ("S0001", "I0006", "I0002")
EXPECT_POS = {"S0001": 53, "I0006": 20, "I0002": 7}       # PROTOCOL s3 (80 CI+ on main_loso_v1)
N_BOOT = 2000
BOOT_SEED = 20261021
C_LR = 1.0
C1_THRESHOLD = 0.6295
NOT_WORSE_MARGIN = -0.02
DIRECTION_SITES = ("S0001", "I0006")
LR_CONFIG = {"C": C_LR, "solver": "lbfgs", "max_iter": 10000}   # penalty left at its default (= L2 in sklearn 1.3-1.9);
LR_PENALTY = "l2 (sklearn default; 'penalty=' not passed, deprecated in sklearn >= 1.8)"   # checked at fit time


def _refuse(msg, rc=2):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def _md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def import_score_pool(path):
    """Import the audited score_pool.py (md5 pinned) and check the lotus_metric it imported (md5 pinned)."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        _refuse("--score-pool score_pool.py not found")
    got = _md5(p)
    if got != SCORE_POOL_MD5:
        _refuse(f"score_pool.py md5 {got[:8]}... != audited {SCORE_POOL_MD5[:8]}...")
    spec = importlib.util.spec_from_file_location("score_pool_audited", p)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001  (message may hold a path)
        _refuse(f"cannot import score_pool.py ({type(e).__name__}); lotus_metric must be importable")
    for name in ("age_auc", "parse_bool", "KEY", "LABELS", "lotus_metric"):
        if not hasattr(mod, name):
            _refuse(f"score_pool.py has no '{name}'")
    lm = _md5(mod.lotus_metric.__file__)
    if lm != LOTUS_MD5:
        _refuse(f"lotus_metric.py md5 {lm[:8]}... != {LOTUS_MD5[:8]}...")
    return mod, {"score_pool_py": got, "lotus_metric_py": lm}


# copied verbatim from 0127 code/matcha_split_views.py (md5 68e8f5f7) lines 129-142
def clean_identifier(v: str) -> str:
    v = (v or "").strip()
    try:
        f = float(v)
        if math.isfinite(f) and f.is_integer() and v.replace(".", "", 1).lstrip("-").isdigit():
            return str(int(f))
    except ValueError:
        pass
    return v


def norm_session(v: str) -> str:
    s = clean_identifier(v)
    return s[4:] if s.lower().startswith("ses-") else s


def load_labels(demo_csv, sp, ids_by_site):
    """night id = f'{BidsFolder}_ses-{SessionID}' (Matcha source_rows rule). Returns y, age, site arrays in the
    concatenated npz night order (SITES order). Counts-only messages."""
    import pandas as pd
    p = Path(demo_csv)
    if not p.is_file():
        _refuse("demographics csv not found")
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    need = {"SiteID", "BidsFolder", "SessionID", "Age", "Cognitive_Impairment"}
    if not need <= set(df.columns):
        _refuse(f"demographics csv lacks columns {sorted(need - set(df.columns))}")
    rid = [f"{clean_identifier(b)}_ses-{norm_session(s)}" for b, s in zip(df["BidsFolder"], df["SessionID"])]
    df = df.assign(_rid=rid)
    ids_all = [i for s in SITES for i in ids_by_site[s]]
    sub = df[df["_rid"].isin(set(ids_all))]
    if sub["_rid"].duplicated().any():
        _refuse(f"demographics: {int(sub['_rid'].duplicated().sum())} split nights appear more than once")
    sub = sub.set_index("_rid")
    miss = [i for i in ids_all if i not in sub.index]
    if miss:
        _refuse(f"demographics: {len(miss)} split nights have no row")
    sub = sub.loc[ids_all]
    y = sp.parse_bool(sub["Cognitive_Impairment"])
    age = pd.to_numeric(sub["Age"], errors="coerce").to_numpy(float)
    if not np.isfinite(age).all():
        _refuse(f"demographics: {int((~np.isfinite(age)).sum())} split nights have non-finite Age")
    site = np.array([s for s in SITES for _ in ids_by_site[s]])
    if (sub["SiteID"].map(clean_identifier).to_numpy() != site).any():
        _refuse("demographics SiteID != npz site for some nights")
    pos = {s: int(y[site == s].sum()) for s in SITES}
    if pos != EXPECT_POS:
        _refuse(f"CI+ per site {pos} != locked split {EXPECT_POS}")
    return np.asarray(y, int), age, site, {"demographics_md5": _md5(p), "n": int(y.size), "n_pos": int(y.sum()),
                                          "pos_by_site": pos}


# ------------------------------------------------------------------ model
def loso_scores(X, site, y, sites=SITES):
    """L2 logistic regression C=1.0, leave-one-site-out. Imputation + scaling fit on TRAINING sites only."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, np.float64)
    s_out = np.full(y.size, np.nan)
    stats = {}
    for s in sites:
        tr, te = site != s, site == s
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN column -> refused just below
            mu_imp = np.nanmean(np.where(np.isfinite(X[tr]), X[tr], np.nan), axis=0)
        if not np.isfinite(mu_imp).all():
            _refuse(f"fold {s}: a feature is missing on every training night")
        Xtr = np.where(np.isfinite(X[tr]), X[tr], mu_imp)
        Xte = np.where(np.isfinite(X[te]), X[te], mu_imp)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        clf = LogisticRegression(**LR_CONFIG)
        if getattr(clf, "penalty", "l2") not in ("l2", "deprecated") or getattr(clf, "l1_ratio", None) not in (None, 0, 0.0):
            _refuse("sklearn LogisticRegression default is not L2 in this version")
        clf.fit((Xtr - mu) / sd, y[tr])
        s_out[te] = clf.predict_proba((Xte - mu) / sd)[:, 1]
        stats[s] = {"impute_mean": mu_imp, "scale_mean": mu, "scale_sd": sd, "coef": clf.coef_[0],
                    "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_iter": int(clf.n_iter_[0])}
    return s_out, stats


# ------------------------------------------------------------------ evaluation
def _ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [None, None], 0
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], int(v.size)


def paired_eval(sp, y, score_a, score_b, age, site, n_boot=N_BOOT, seed=BOOT_SEED, names=("A", "B")):
    from sklearn.metrics import roc_auc_score
    aa = lambda yy, ss, ag: float(sp.age_auc(yy, ss, ag))  # noqa: E731  (lotus_metric.auroc_age gap=2)
    na, nb = names
    pt = {"pooled": {na: aa(y, score_a, age), nb: aa(y, score_b, age)}}
    for s in SITES:
        m = site == s
        pt[s] = {na: aa(y[m], score_a[m], age[m]), nb: aa(y[m], score_b[m], age[m])}
    rng = np.random.default_rng(seed)
    idx = {s: np.flatnonzero(site == s) for s in SITES}
    keys = ["pooled", *SITES]
    bo = {k: {na: np.full(n_boot, np.nan), nb: np.full(n_boot, np.nan)} for k in keys}
    for b in range(n_boot):
        pick = {s: rng.choice(idx[s], size=idx[s].size, replace=True) for s in SITES}
        allp = np.concatenate([pick[s] for s in SITES])
        bo["pooled"][na][b] = aa(y[allp], score_a[allp], age[allp])
        bo["pooled"][nb][b] = aa(y[allp], score_b[allp], age[allp])
        for s in SITES:
            q = pick[s]
            if y[q].min() == y[q].max():
                continue
            bo[s][na][b] = aa(y[q], score_a[q], age[q])
            bo[s][nb][b] = aa(y[q], score_b[q], age[q])
    out = {}
    for k in keys:
        ca, nA = _ci(bo[k][na]); cb, nB = _ci(bo[k][nb]); cd, nD = _ci(bo[k][na] - bo[k][nb])
        d = pt[k][na] - pt[k][nb] if np.isfinite(pt[k][na]) and np.isfinite(pt[k][nb]) else None
        out[k] = {na: {"auroc_age": pt[k][na], "ci95": ca, "n_boot_used": nA},
                  nb: {"auroc_age": pt[k][nb], "ci95": cb, "n_boot_used": nB},
                  "delta": {"point": d, "ci95": cd, "n_boot_used": nD}}
        if k == "I0002":
            out[k]["note"] = "descriptive only (7 CI+)"
    sec = {}
    for nm, sc in ((na, score_a), (nb, score_b)):
        sec[nm] = {"pooled": float(roc_auc_score(y, sc)),
                   **{s: float(roc_auc_score(y[site == s], sc[site == s])) for s in SITES}}
    out["secondary_plain_auroc"] = {"label": "SECONDARY / supporting only (plain AUROC, not age-conditioned); "
                                             "never a headline or decision input (PROTOCOL s3.1)", **sec}
    out["bootstrap"] = {"n_boot": n_boot, "seed": seed, "scheme": "nights resampled within site (site-stratified), "
                        "same draw for both arms; per-site values from the same draws"}
    return out


def outcome(ev, arm_with="A", arm_without="B"):
    d = ev["pooled"]["delta"]
    lo, hi = d["ci95"]
    dirs = {s: ev[s]["delta"]["point"] for s in DIRECTION_SITES}
    same_dir = all(v is not None and v > 0 for v in dirs.values())
    if lo is None:
        cat = "inconclusive"
    elif lo > 0 and same_dir:
        cat = "win"
    elif hi < 0:
        cat = "lose"
    elif lo > NOT_WORSE_MARGIN:
        cat = "not-worse"
    else:
        cat = "inconclusive"
    return {"category": cat, "helps": cat == "win", "delta_pooled_ci95": [lo, hi],
            "delta_point_by_site": dirs, "same_positive_direction_S0001_I0006": same_dir,
            "rule": "win: CI_low(delta)>0 AND delta>0 in S0001 and I0006; lose: CI_high<0; not-worse: CI_low>-0.02; "
                    "else inconclusive (never reported as 'helps'); precedence win>lose>not-worse>inconclusive",
            "delta_definition": f"auroc_age({arm_with}) - auroc_age({arm_without}), pooled raw scores, gap 2"}


def c1(ev, arm):
    lo = ev["pooled"][arm]["ci95"][0]
    return {"arm": arm, "ci_low": lo, "threshold": C1_THRESHOLD, "pass": bool(lo is not None and lo > C1_THRESHOLD)}
