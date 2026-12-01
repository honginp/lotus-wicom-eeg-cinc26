"""0149 core 1.0.0 (rnd 2026-10-27 UTC+8): Lotus v2 (C1-C5) + controlled MoE gate — algorithms only.

DESIGN.rnd.md (LOCKED, md5 be479d68...). This module holds the fold-level algorithms; I/O and guards live in run_0149.py.
Reuse (DESIGN 7.1): the 0148 wrapper is imported by md5 check (core0148.py byte copy, vendor/lotus_e3d1ad0 31/31 pins);
the Lotus estimators, TREE_POLICY, build_feature_variants, select_convex_weights and FALLBACK weights are called unchanged.

Switches (DESIGN 2):
  C1 P-enc  : SleepFM BAS block only (first 128 of each 512-d token)            -> representation choice
  C2 P-pool : whole night, per-stage mean over 5-s tokens (W,N1,N2,N3,REM; <10 epochs -> NaN block) -> representation
  C3 P-head : XGB head on the SleepFM representation with L = (1-lam)*wBCE + lam*pairwise, lam = 0.2, pairs = all
              (CI+, CI-) in the fit set with |age gap| <= 2 y (cross-site included); analytic grad, diagonal hess
  C4 P-mix  : equal-four weights 0.25 (Lotus FALLBACK_WEIGHTS), no inner search
  C5 P-tab  : missingness flags dropped (V2 -> V0, V3 -> V1) for the LightGBM / ExtraTrees policy members
Seeds 56/57/58; headline = seed-mean of probabilities (as A1). Test-site labels never enter any fit or selection.
No record-level I/O here except checkpoint writers that receive an explicit server-side directory.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core0148 as c48  # noqa: E402  (byte copy of 0148 core, md5 pinned below)

c48.ensure_vendor_on_path()   # vendored Lotus tree on sys.path at import (package-relative; cwd-independent)

VERSION = "0149 core 1.0.0"
EXP = "0149"
DESIGN_MD5 = "be479d68f8565cbc2ce384b9d5ccab55"
CORE0148_MD5 = "86163993eba218befa2ad513c848a426"
SEEDS = (56, 57, 58)
EXPERT_ORDER = ("xgboost", "pooled_sleepfm", "lightgbm", "extratrees")
SITES = ("S0001", "I0006", "I0002")            # main_loso_v1 / ci_eval order
DIRECTION_SITES = ("S0001", "I0006")
POLICY_SITE_ORDER = ("I0002", "I0006", "S0001")
SPLIT_MD5 = "f3e59ce870f1340759bc3ec675f27c40"
TABULAR_WIDTH = 186
STAGES = ("W", "N1", "N2", "N3", "REM")         # block order of every stage-pooled representation
BAS_W = 128
TOKEN_W = 512                                   # 4 modalities x 128 (BAS, RESP, EKG, EMG; forward_window order)
LAMBDA_PAIR = 0.2                               # DESIGN 2 C3 (fixed; no grid)
PAIR_GAP = 2.0                                  # years, <= (same as the metric gap)
STAGE_MIN_EPOCHS = 10
BOOT_SEED = 20261021
N_BOOT = 2000
HOLM_ALPHA = 0.025                              # one-sided (Head 1)
HOLM_K = 5
HOLM_THRESHOLDS = tuple(HOLM_ALPHA / (HOLM_K - r) for r in range(HOLM_K))   # 0.005 .. 0.025
IUT_ALPHA = 0.025
NOT_WORSE_MARGIN = -0.02

# representation name -> width (all built by extract_0149.py assemble; lotus1536 = 0148 cache rows)
REP_WIDTH = {
    "lotus1536": 1536,           # A1: 4 modalities, first 89 x 300 s windows, token mean/std/max (Lotus)
    "bas89_384": 384,            # C1 alone / v2-C2: BAS only, first 89 windows, mean/std/max
    "stage4_caisr": 2560,        # C2 alone / v2-C1: 4 modalities, whole night, per-stage mean, CAISR stages
    "basstage_caisr": 640,       # v2: BAS, whole night, per-stage mean, CAISR stages (= UPV K8 'caisr stage (640-dim)')
    "basstage_human": 640,       # v2-EXP sensitivity: expert stages at train and test
    "basstage_ms_caisr": 1280,   # descriptive only (Head 3): per-stage mean+std, BAS, CAISR
}

# fit units (one subcommand each in run_0149.py) -> outputs (arm names used in the statistics)
UNITS: dict[str, dict[str, Any]] = {
    "a1r":   {"rep": "lotus1536", "head": "bce", "drop_flags": False, "mixes": {"convex": "A1R", "equal4": "A1+C4"}},
    "a1c1":  {"rep": "bas89_384", "head": "bce", "drop_flags": False, "mixes": {"convex": "A1+C1"}},
    "a1c2":  {"rep": "stage4_caisr", "head": "bce", "drop_flags": False, "mixes": {"convex": "A1+C2"}},
    "a1c3":  {"rep": "lotus1536", "head": "pairwise", "drop_flags": False, "mixes": {"convex": "A1+C3"}},
    "a1c5":  {"rep": "lotus1536", "head": "bce", "drop_flags": True, "mixes": {"convex": "A1+C5"}},
    "v2":    {"rep": "basstage_caisr", "head": "pairwise", "drop_flags": True,
              "mixes": {"equal4": "v2", "convex": "v2-C4", "kavg": "KAVG", "lag0": "LA-G0", "moeg": "MOE-G"}},
    "v2c1":  {"rep": "stage4_caisr", "head": "pairwise", "drop_flags": True, "mixes": {"equal4": "v2-C1"}},
    "v2c2":  {"rep": "bas89_384", "head": "pairwise", "drop_flags": True, "mixes": {"equal4": "v2-C2"}},
    "v2c3":  {"rep": "basstage_caisr", "head": "bce", "drop_flags": True, "mixes": {"equal4": "v2-C3"}},
    "v2c5":  {"rep": "basstage_caisr", "head": "pairwise", "drop_flags": False, "mixes": {"equal4": "v2-C5"}},
    "v2exp": {"rep": "basstage_human", "head": "pairwise", "drop_flags": True, "mixes": {"equal4": "v2-EXP"}},
    "v2ms":  {"rep": "basstage_ms_caisr", "head": "pairwise", "drop_flags": True, "mixes": {"equal4": "v2-MS"}},
    "upvk8": {"rep": None, "head": "mlp", "drop_flags": None, "mixes": {"mlp": "UPV-K8"}},
}
F_ADD = (("C1", "A1+C1"), ("C2", "A1+C2"), ("C3", "A1+C3"), ("C4", "A1+C4"), ("C5", "A1+C5"))
F_LOCO = (("C1", "v2-C1"), ("C2", "v2-C2"), ("C3", "v2-C3"), ("C4", "v2-C4"), ("C5", "v2-C5"))
REQUIRED_ARMS = ("v2", "UPV-K8", "KAVG", "LA-G0", "MOE-G") + tuple(a for _, a in F_ADD) + tuple(a for _, a in F_LOCO)
DESCRIPTIVE_ARMS = ("A1R", "v2-EXP", "v2-MS")


# ------------------------------------------------------------------ integrity of the reused 0148 wrapper
def check_reuse_integrity() -> dict[str, Any]:
    got = c48.md5_file(HERE / "core0148.py")
    if got != CORE0148_MD5:
        raise RuntimeError(f"core0148.py md5 {got[:8]}... != pinned {CORE0148_MD5[:8]}... (0148 byte copy)")
    pins = json.loads((HERE / "vendor" / "SOURCE_PINS.json").read_text())
    if not (pins.get("n_vendor_match") == 31 and pins.get("n_listed") == 31):
        raise RuntimeError("vendor SOURCE_PINS not 31/31")
    return {"core0148_md5": got, "vendor_pins": "31/31"}


def import_lotus():
    return c48.import_lotus()


# ------------------------------------------------------------------ C5: flags dropped
def variant_for(candidate_id: str, drop_flags: bool) -> str:
    """TREE_POLICY candidate -> feature variant id. C5: V2_zero_flags -> V0_zero, V3_native_nan_flags -> V1_native_nan.
    Estimator hyperparameters always come from the ORIGINAL candidate id (config part unchanged)."""
    variant = candidate_id.split("__", maxsplit=1)[0]
    if drop_flags:
        variant = {"V2_zero_flags": "V0_zero", "V3_native_nan_flags": "V1_native_nan"}.get(variant, variant)
    return variant


# ------------------------------------------------------------------ C3: pairwise objective
_LIBM = None


def _libm():
    global _LIBM
    if _LIBM is None:
        name = ctypes.util.find_library("m") or "libm.so.6"
        lib = ctypes.CDLL(name)
        lib.expf.restype = ctypes.c_float
        lib.expf.argtypes = [ctypes.c_float]
        _LIBM = lib
    return _LIBM


def xgb_sigmoid32(margin) -> np.ndarray:
    """float32 sigmoid exactly as XGBoost's common::Sigmoid (x=min(-x,88.7f); 1/(expf(x)+1+1e-16)), using libm expf.
    Used so that lam = 0 reproduces the built-in binary:logistic gradient bit-for-bit (DESIGN 7.2)."""
    f32 = np.float32
    x = np.minimum(-np.asarray(margin, dtype=f32), f32(88.7))
    expf = _libm().expf
    e = np.fromiter((expf(float(v)) for v in x.ravel()), dtype=f32, count=x.size).reshape(x.shape)
    denom = (e + f32(1.0)) + f32(1e-16)
    return (f32(1.0) / denom).astype(f32)


def age_pairs(y: np.ndarray, age: np.ndarray, gap: float = PAIR_GAP) -> tuple[np.ndarray, np.ndarray]:
    """All (CI+ i, CI- j) with |age_i - age_j| <= gap in the fit set (cross-site pairs included)."""
    y = np.asarray(y, int)
    age = np.asarray(age, float)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if pos.size == 0 or neg.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    ok = np.abs(age[pos][:, None] - age[neg][None, :]) <= gap
    ii, jj = np.nonzero(ok)
    return pos[ii].astype(int), neg[jj].astype(int)


def normalized_class_weights(y: np.ndarray) -> np.ndarray:
    """Lotus pooled_sleepfm weighting (positives x n_neg/n_pos, i.e. scale_pos_weight) normalised to mean weight 1."""
    y = np.asarray(y, int)
    pos = max(int((y == 1).sum()), 1)
    neg = max(int((y == 0).sum()), 1)
    w = np.where(y == 1, neg / pos, 1.0).astype(np.float64)
    return w / w.mean()


def pairwise_grad_hess(margin, y, w, pi, pj, lam: float = LAMBDA_PAIR, exact64: bool = False):
    """Per-sample grad/hess of N * L_mean, L_mean = (1-lam)*(1/N)*sum_i w_i*BCE_i + lam*(1/P)*sum_pairs log(1+exp(-(f_i-f_j))).
    Multiplying by N keeps XGBoost's sum-form scale, so lam = 0 equals the built-in weighted binary:logistic.
    BCE part in float32 exactly as XGBoost (unless exact64). Pairwise part float64; hess = exact diagonal
    sigma(d)(1-sigma(d)) (off-diagonal terms ignored). No pairs -> BCE only (counted by caller)."""
    f32 = np.float32
    if exact64:
        m = np.asarray(margin, np.float64)
        p = 1.0 / (1.0 + np.exp(-m))
        yy = np.asarray(y, np.float64)
        ww = np.asarray(w, np.float64)
        gb = (p - yy) * ww
        hb = np.maximum(p * (1.0 - p), 1e-16) * ww
    else:
        p = xgb_sigmoid32(margin)
        yy = np.asarray(y, f32)
        ww = np.asarray(w, f32)
        gb = ((p - yy) * ww).astype(f32)
        hb = (np.fmax(p * (f32(1.0) - p), f32(1e-16)) * ww).astype(f32)
    if lam == 0.0 or len(pi) == 0:
        return gb, hb
    m = np.asarray(margin, np.float64)
    n = m.size
    d = m[pi] - m[pj]
    sd = 1.0 / (1.0 + np.exp(-d))
    s_neg = 1.0 - sd                                  # sigma(-d) = -dl/dd
    gp = np.zeros(n)
    np.add.at(gp, pi, -s_neg)
    np.add.at(gp, pj, s_neg)
    hv = sd * (1.0 - sd)
    hp = np.zeros(n)
    np.add.at(hp, pi, hv)
    np.add.at(hp, pj, hv)
    scale = n / float(len(pi))
    g = (1.0 - lam) * np.asarray(gb, np.float64) + lam * scale * gp
    h = (1.0 - lam) * np.asarray(hb, np.float64) + lam * scale * hp
    if exact64:
        return g, h
    return g.astype(f32), h.astype(f32)


def pairwise_loss_scaled(margin, y, w, pi, pj, lam: float = LAMBDA_PAIR) -> float:
    """N * L_mean in float64 (for the finite-difference check)."""
    m = np.asarray(margin, np.float64)
    yy = np.asarray(y, np.float64)
    ww = np.asarray(w, np.float64)
    bce = ww * (np.logaddexp(0.0, m) - yy * m)
    total = (1.0 - lam) * bce.sum()
    if lam and len(pi):
        total += lam * (m.size / len(pi)) * np.logaddexp(0.0, -(m[pi] - m[pj])).sum()
    return float(total)


def lotus_head_booster_params(seed: int, labels: np.ndarray) -> tuple[dict[str, Any], int]:
    """Translate Lotus estimator_parameters('pooled_sleepfm') to xgb.train params (same trees/hyperparameters)."""
    c48.ensure_vendor_on_path()
    from scripts.r8_v4_estimators import estimator_parameters  # vendored, unchanged
    p = estimator_parameters("pooled_sleepfm", seed=int(seed), labels=np.asarray(labels, int))
    params = {
        "tree_method": p["tree_method"],
        "max_depth": p["max_depth"],
        "learning_rate": p["learning_rate"],
        "subsample": p["subsample"],
        "colsample_bytree": p["colsample_bytree"],
        "reg_lambda": p["reg_lambda"],
        "min_child_weight": p["min_child_weight"],
        "seed": p["random_state"],
        "nthread": p["n_jobs"],
        "base_score": 0.0,          # custom objective: margin starts at 0 (= probability 0.5)
        "disable_default_eval_metric": 1,
    }
    return params, int(p["n_estimators"])


class PairwiseXGBHead:
    """C3 head: Lotus pooled_sleepfm XGB hyperparameters + 120 trees, custom objective (DESIGN 2 C3). No early stopping."""

    def __init__(self, seed: int, lam: float = LAMBDA_PAIR, gap: float = PAIR_GAP):
        self.seed = int(seed)
        self.lam = float(lam)
        self.gap = float(gap)
        self.classes_ = np.asarray([0, 1], dtype=int)
        self.booster = None
        self.n_pairs = None

    def fit(self, X, y, age):
        import xgboost as xgb
        X = np.asarray(X, np.float32)
        y = np.asarray(y, int)
        params, n_rounds = lotus_head_booster_params(self.seed, y)
        w = normalized_class_weights(y)
        pi, pj = age_pairs(y, age, self.gap)
        self.n_pairs = int(len(pi))
        dtrain = xgb.DMatrix(X, label=y.astype(np.float32), weight=w.astype(np.float32), missing=np.nan)
        wd = dtrain.get_weight()
        yd = dtrain.get_label()
        lam = self.lam

        def obj(pred, _d):
            return pairwise_grad_hess(pred, yd, wd, pi, pj, lam=lam)

        self.booster = xgb.train(params, dtrain, num_boost_round=n_rounds, obj=obj)
        return self

    def predict_margin(self, X):
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(np.asarray(X, np.float32), missing=np.nan), output_margin=True)

    def predict_proba(self, X):
        m = np.asarray(self.predict_margin(X), np.float64)
        p = 1.0 / (1.0 + np.exp(-m))
        return np.column_stack([1.0 - p, p])

    def save(self, path: Path):
        self.booster.save_model(str(path))


def reference_bce_booster(X, y, seed: int):
    """Selftest reference: built-in binary:logistic with the SAME normalised weights, params and margin start."""
    import xgboost as xgb
    params, n_rounds = lotus_head_booster_params(seed, y)
    params = {**params, "objective": "binary:logistic", "base_score": 0.5}
    d = xgb.DMatrix(np.asarray(X, np.float32), label=np.asarray(y, np.float32),
                    weight=normalized_class_weights(y).astype(np.float32), missing=np.nan)
    return xgb.train(params, d, num_boost_round=n_rounds)


class StubPairwiseHead:
    """Deterministic stub for box selftests that run with LOTUS_0149_STUB_ESTIMATORS=1."""

    def __init__(self, seed: int, lam: float = LAMBDA_PAIR, gap: float = PAIR_GAP):
        self.seed, self.lam, self.gap = int(seed), lam, gap
        self.classes_ = np.asarray([0, 1], dtype=int)
        self._m = c48._StubProbModel(seed=seed, kind="pairwise")
        self.n_pairs = None

    def fit(self, X, y, age):
        self.n_pairs = int(len(age_pairs(y, age, self.gap)[0]))
        self._m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self._m.predict_proba(X)

    def save(self, path: Path):
        import joblib
        joblib.dump(self._m, path)


# ------------------------------------------------------------------ mixing
FALLBACK_WEIGHTS = (0.25, 0.25, 0.25, 0.25)


def mix_rows(expert_matrix: np.ndarray, weight_rows: np.ndarray) -> np.ndarray:
    """p_i = sum_k w_ik * p_ik. One code path for equal-four, KAVG, LA-G0 and MOE-G (bit-identity of v2 and KAVG)."""
    E = np.asarray(expert_matrix, np.float64)
    W = np.broadcast_to(np.asarray(weight_rows, np.float64), E.shape)
    return np.sum(E * W, axis=1)


# ------------------------------------------------------------------ fold fit
def _validate(tab, rep, rep_name, y=None, age=None, site=None, ids=None, train=True):
    tab = np.asarray(tab, np.float32)
    rep = np.asarray(rep, np.float32)
    n = len(tab)
    if tab.shape != (n, TABULAR_WIDTH):
        raise ValueError(f"tabular must be [N,{TABULAR_WIDTH}], got {tab.shape}")
    width = REP_WIDTH[rep_name]
    if rep.shape != (n, width):
        raise ValueError(f"representation {rep_name} must be [N,{width}], got {rep.shape}")
    if np.isinf(rep).any():
        raise ValueError("representation has inf (NaN allowed: XGB native missing)")
    if rep_name == "lotus1536" and not np.isfinite(rep).all():
        raise ValueError("lotus1536 must be finite (as A1)")
    if not train:
        return tab, rep
    y = np.asarray(y, int)
    age = np.asarray(age, float)
    site = np.asarray(site).astype(str)
    if not (len(y) == len(age) == len(site) == n):
        raise ValueError("train arrays not row-aligned")
    if ids is not None and len(set(map(str, ids))) != n:
        raise ValueError("train identities not unique")
    if len(set(site.tolist())) != 2 or not set(site.tolist()) <= set(SITES):
        raise ValueError("train requires exactly 2 of the 3 sites")
    if set(y.tolist()) != {0, 1} or not np.isfinite(age).all():
        raise ValueError("labels must be binary and ages finite")
    return tab, rep, y, age, site


def _sleep_head(head: str, factory, seed, X, y, age, stub: bool):
    L = import_lotus()
    if head == "bce":
        model, _ = L["_fit_predict"](factory, "pooled_sleepfm", seed=seed, train_features=X, train_labels=y,
                                     test_features=X[:1])
        return model
    if head == "pairwise":
        cls = StubPairwiseHead if stub else PairwiseXGBHead
        return cls(seed=seed).fit(X, y, age)
    raise ValueError(head)


def _save_model(model, path: Path, kind: str) -> str:
    """Native checkpoint writers (DESIGN 7.3(2)); write-once (refuse if the file exists). Returns md5."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"checkpoint exists: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, (PairwiseXGBHead, StubPairwiseHead)):
        model.save(path)
    elif kind in ("xgboost", "pooled_sleepfm") and hasattr(model, "get_booster"):
        model.get_booster().save_model(str(path))
    elif kind == "lightgbm" and hasattr(model, "booster_"):
        model.booster_.save_model(str(path))
    else:  # ExtraTrees (joblib ships with sklearn) and stubs
        import joblib
        with open(path, "xb") as fh:
            joblib.dump(model, fh)
    return c48.md5_file(path)


def _ckpt_name(kind: str, member: str | None, model) -> str:
    if isinstance(model, PairwiseXGBHead) or (kind in ("xgboost", "pooled_sleepfm") and hasattr(model, "get_booster")):
        ext = "ubj"
    elif kind == "lightgbm" and hasattr(model, "booster_"):
        ext = "lgb.txt"
    else:
        ext = "joblib"
    return f"{kind}{'_member_' + member if member else ''}.{ext}"


def fit_predict_unit_fold(
    unit: str,
    tab_tr, rep_tr, y_tr, age_tr, site_tr, ids_tr,
    tab_te, rep_te, age_te,
    *,
    factory=None,
    scorer=None,
    seeds: Sequence[int] = SEEDS,
    need_inner: bool | None = None,
    ckpt_dir: Path | None = None,
    stub: bool = False,
    call_log: list | None = None,
    only_mixes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """One outer fold of a Lotus-style 4-expert unit with C1-C5 switches.

    Inner LOSO over the 2 training sites (only if a convex/gate mix needs it) -> OOF [N_tr,4] per seed;
    full-data refit on the training rows -> expert test probabilities [N_te,4] per seed; mixes per seed; seed mean.
    Gate fitting itself (KAVG / LA-G0 / MOE-G) is done by gate0149 from the returned OOF + ages."""
    spec = UNITS[unit]
    if spec["head"] == "mlp":
        raise ValueError("use upvk8_0149 for UPV-K8")
    L = import_lotus()
    factory = factory or (c48.make_stub_estimator if stub else L["make_estimator"])
    scorer = scorer or L["official_age_auroc"]
    TREE_POLICY = L["TREE_POLICY"]
    rep_name, head, drop = spec["rep"], spec["head"], spec["drop_flags"]
    mixes = dict(spec["mixes"])
    if only_mixes is not None:                     # e.g. the downstream choice (v2 equal-four on `train` only)
        mixes = {k: v for k, v in mixes.items() if k in set(only_mixes)}
        if not mixes:
            raise ValueError("only_mixes selects nothing")
    if need_inner is None:
        need_inner = any(m in mixes for m in ("convex", "kavg", "lag0", "moeg"))
    tab, rep, y, age, site = _validate(tab_tr, rep_tr, rep_name, y_tr, age_tr, site_tr, ids_tr)
    tab_t, rep_t = _validate(tab_te, rep_te, rep_name, train=False)
    age_t = np.asarray(age_te, float)
    if len(age_t) != len(tab_t) or not np.isfinite(age_t).all():
        raise ValueError("test ages must be finite and row-aligned (age is a gate input, not a label)")
    train_sites = tuple(sorted(set(site.tolist())))
    vtr = L["build_feature_variants"](tab)
    vte = L["build_feature_variants"](tab_t)
    log = call_log if call_log is not None else []
    out: dict[str, Any] = {"seeds": list(seeds), "train_sites": list(train_sites), "n_train": int(len(y)),
                           "n_test": int(len(tab_t)), "per_seed": {}, "ckpt_md5": {}, "n_pairs": {}}
    for seed in seeds:
        rec: dict[str, Any] = {}
        if need_inner:
            oof = np.full((len(y), 4), np.nan)
            for held in train_sites:
                trm, tem = site != held, site == held
                log.append({"seed": int(seed), "inner_heldout": held, "n_fit": int(trm.sum())})
                _, oof[tem, 0] = L["_fit_predict"](factory, "xgboost", seed=seed, train_features=vtr["V0_zero"][trm],
                                                   train_labels=y[trm], test_features=vtr["V0_zero"][tem])
                h = _sleep_head(head, factory, seed, rep[trm], y[trm], age[trm], stub)
                oof[tem, 1] = L["positive_probability"](h, rep[tem])
                for col, alg in ((2, "lightgbm"), (3, "extratrees")):
                    cid = TREE_POLICY[alg][held]
                    var = variant_for(cid, drop)
                    _, oof[tem, col] = L["_fit_predict"](factory, alg, seed=seed, train_features=vtr[var][trm],
                                                         train_labels=y[trm], test_features=vtr[var][tem],
                                                         candidate_id=cid)
            if not np.isfinite(oof).all():
                raise ValueError(f"seed {seed} inner OOF incomplete/nonfinite")
            rec["oof"] = oof
            if "convex" in mixes:
                sel = L["select_convex_weights"](y, oof, age, site, scorer=scorer)
                rec["convex_weights"] = [float(v) for v in sel["weights"]]
        # full-data refit on all training rows
        xgb_m, _ = L["_fit_predict"](factory, "xgboost", seed=seed, train_features=vtr["V0_zero"], train_labels=y,
                                     test_features=vtr["V0_zero"][:1])
        sh = _sleep_head(head, factory, seed, rep, y, age, stub)
        out["n_pairs"][str(seed)] = getattr(sh, "n_pairs", None)
        members: dict[str, list] = {"lightgbm": [], "extratrees": []}
        for alg in ("lightgbm", "extratrees"):
            for ps in POLICY_SITE_ORDER:
                cid = TREE_POLICY[alg][ps]
                var = variant_for(cid, drop)
                m, _ = L["_fit_predict"](factory, alg, seed=seed, train_features=vtr[var], train_labels=y,
                                         test_features=vtr[var][:1], candidate_id=cid)
                members[alg].append((ps, cid, var, m))
        cols = [L["positive_probability"](xgb_m, vte["V0_zero"]), L["positive_probability"](sh, rep_t)]
        for alg in ("lightgbm", "extratrees"):
            cols.append(np.mean(np.stack([L["positive_probability"](m, vte[var]) for _, _, var, m in members[alg]]),
                                axis=0))
        E = np.column_stack(cols)
        rec["experts_test"] = E
        rec["variants_used"] = {alg: [var for _, _, var, _ in members[alg]] for alg in members}
        probs: dict[str, np.ndarray] = {}
        if "convex" in mixes:
            w = np.asarray(rec["convex_weights"], float)
            probs["convex"] = np.clip(E @ w, 0.0, 1.0)            # same expression as core0148 / Lotus
        if "equal4" in mixes:
            probs["equal4"] = np.clip(mix_rows(E, FALLBACK_WEIGHTS), 0.0, 1.0)
        rec["probs"] = probs
        if ckpt_dir is not None:
            sd = Path(ckpt_dir) / f"seed{seed}"
            md5s = {}
            for kind, mem, model in [("xgboost", None, xgb_m), ("pooled_sleepfm", None, sh)] + [
                    (alg, ps, m) for alg in ("lightgbm", "extratrees") for ps, _, _, m in members[alg]]:
                nm = _ckpt_name(kind, mem, model)
                md5s[nm] = _save_model(model, sd / nm, kind)
            out["ckpt_md5"][str(seed)] = md5s
        out["per_seed"][str(seed)] = rec
    return out


def seed_mean(per_seed: dict[str, dict], key: str) -> np.ndarray:
    arr = np.stack([per_seed[str(s)]["probs"][key] for s in SEEDS if str(s) in per_seed])
    p = np.mean(arr, axis=0)
    if not np.isfinite(p).all():
        raise ValueError(f"nonfinite seed-mean probability for {key}")
    return np.clip(p, 0.0, 1.0)


# ------------------------------------------------------------------ bootstrap statistics (ci_eval-identical draws)
def boot_draws(site: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Exactly ci_eval.paired_eval's draw sequence (default_rng(seed); per b, per site in SITES order, rng.choice)."""
    site = np.asarray(site).astype(str)
    rng = np.random.default_rng(seed)
    idx = {s: np.flatnonzero(site == s) for s in SITES}
    draws = []
    for _ in range(n_boot):
        draws.append({s: rng.choice(idx[s], size=idx[s].size, replace=True) for s in SITES})
    return draws


def arm_boot(sp, y, score, age, site, draws) -> dict[str, Any]:
    aa = lambda yy, ss, ag: float(sp.age_auc(yy, ss, ag))  # noqa: E731
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    age = np.asarray(age, float)
    site = np.asarray(site).astype(str)
    pt = {"pooled": aa(y, score, age)}
    for s in SITES:
        m = site == s
        pt[s] = aa(y[m], score[m], age[m])
    B = len(draws)
    bo = {k: np.full(B, np.nan) for k in ("pooled", *SITES)}
    for b, pick in enumerate(draws):
        allp = np.concatenate([pick[s] for s in SITES])
        bo["pooled"][b] = aa(y[allp], score[allp], age[allp])
        for s in SITES:
            q = pick[s]
            if y[q].min() == y[q].max():
                continue
            bo[s][b] = aa(y[q], score[q], age[q])
    return {"point": pt, "boot": bo}


def one_sided_p(delta_draws: np.ndarray) -> tuple[float | None, int]:
    """DESIGN 5.1: p = (1 + #{b: delta*_b <= 0}) / (1 + B_used); undefined draws dropped and counted."""
    d = np.asarray(delta_draws, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None, 0
    return float((1 + int((d <= 0).sum())) / (1 + d.size)), int(d.size)


def paired_from_boot(ba: dict, bb: dict, na: str, nb: str, y, sa, sb, site) -> dict[str, Any]:
    """Same output schema/numbers as ci_eval.paired_eval, from cached per-arm draws (+ one-sided p per key)."""
    import ci_eval as ce
    from sklearn.metrics import roc_auc_score
    out: dict[str, Any] = {}
    for k in ("pooled", *SITES):
        a_, b_ = ba["point"][k], bb["point"][k]
        ca, nA = ce._ci(ba["boot"][k])
        cb, nB = ce._ci(bb["boot"][k])
        dd = ba["boot"][k] - bb["boot"][k]
        cd, nD = ce._ci(dd)
        d = a_ - b_ if np.isfinite(a_) and np.isfinite(b_) else None
        p, nP = one_sided_p(dd)
        out[k] = {na: {"auroc_age": a_, "ci95": ca, "n_boot_used": nA},
                  nb: {"auroc_age": b_, "ci95": cb, "n_boot_used": nB},
                  "delta": {"point": d, "ci95": cd, "n_boot_used": nD, "p_one_sided": p}}
        if k == "I0002":
            out[k]["note"] = "descriptive only (7 CI+)"
    y = np.asarray(y, int)
    site = np.asarray(site).astype(str)
    sec = {}
    for nm, sc in ((na, sa), (nb, sb)):
        sc = np.asarray(sc, float)
        sec[nm] = {"pooled": float(roc_auc_score(y, sc)),
                   **{s: float(roc_auc_score(y[site == s], sc[site == s])) for s in SITES}}
    out["secondary_plain_auroc"] = {"label": "SECONDARY / supporting only (plain AUROC, not age-conditioned)", **sec}
    out["bootstrap"] = {"n_boot": len(ba["boot"]["pooled"]), "seed": BOOT_SEED,
                        "scheme": "nights resampled within site (site-stratified), same draws for every arm and delta"}
    return out


def holm(pvals: dict[str, float | None], alpha: float = HOLM_ALPHA) -> dict[str, Any]:
    """Holm step-down (k = len(pvals)); thresholds alpha/(k-r); stop at the first non-rejection. None p -> not rejected."""
    k = len(pvals)
    items = sorted(pvals.items(), key=lambda kv: (np.inf if kv[1] is None else kv[1], kv[0]))
    rejected = {name: False for name in pvals}
    steps = []
    stop = False
    for r, (name, p) in enumerate(items):
        thr = alpha / (k - r)
        rej = (not stop) and p is not None and p <= thr
        if not rej:
            stop = True
        rejected[name] = bool(rej)
        steps.append({"rank": r + 1, "change": name, "p": p, "threshold": thr, "rejected": bool(rej)})
    return {"k": k, "alpha_one_sided": alpha, "steps": steps, "rejected": rejected}


def iut_moe(boot: dict[str, dict], arm: str = "MOE-G", controls=("KAVG", "LA-G0"), alpha: float = IUT_ALPHA):
    """DESIGN 3.5 keep rule: 4 tests (pooled + worst site, vs each control); all must have p <= alpha; no Holm.
    Worst site = whichever of S0001/I0006 has the LOWER per-site auroc_age of the control; also needs delta > 0 at the other."""
    tests = []
    for c in controls:
        dpool = boot[arm]["boot"]["pooled"] - boot[c]["boot"]["pooled"]
        p_pool, n_pool = one_sided_p(dpool)
        tests.append({"control": c, "test": "pooled", "delta_point": boot[arm]["point"]["pooled"] - boot[c]["point"]["pooled"],
                      "p_one_sided": p_pool, "n_boot_used": n_pool,
                      "pass": bool(p_pool is not None and p_pool <= alpha)})
        cs = {s: boot[c]["point"][s] for s in DIRECTION_SITES}
        worst = min(DIRECTION_SITES, key=lambda s: (cs[s], s))
        other = [s for s in DIRECTION_SITES if s != worst][0]
        dsite = boot[arm]["boot"][worst] - boot[c]["boot"][worst]
        p_site, n_site = one_sided_p(dsite)
        d_other = boot[arm]["point"][other] - boot[c]["point"][other]
        tests.append({"control": c, "test": "worst_site", "worst_site": worst, "other_site": other,
                      "control_site_auroc_age": cs,
                      "delta_point_worst": boot[arm]["point"][worst] - boot[c]["point"][worst],
                      "delta_point_other": d_other, "p_one_sided": p_site, "n_boot_used": n_site,
                      "pass": bool(p_site is not None and p_site <= alpha and d_other > 0)})
    keep = all(t["pass"] for t in tests)
    return {"rule": "keep MOE-G only if all 4 tests pass (IUT; each one-sided p <= 0.025; no Holm); I0002 descriptive only",
            "alpha_each": alpha, "tests": tests, "keep": bool(keep)}


def ci_outcome(ev: dict, a: str, b: str) -> dict:
    import ci_eval as ce
    return ce.outcome(ev, arm_with=a, arm_without=b)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path) -> str:
    return c48.md5_file(Path(path))


def refuse_ids_in_obj(obj, extra=()):
    return c48.refuse_ids_in_obj(obj, extra)


def env_flag(name: str) -> bool:
    return os.environ.get(name) == "1"
