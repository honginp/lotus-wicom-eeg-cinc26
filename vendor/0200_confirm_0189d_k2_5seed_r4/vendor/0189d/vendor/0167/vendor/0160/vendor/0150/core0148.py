"""0148 core 1.0.0 (rnd 2026-10-27 UTC+8): Lotus e3d1ad0 A1 fold adapter — algorithms only.
DESIGN.rnd.md (building A1; A0 DEFERRED). Vendored Lotus under vendor/lotus_e3d1ad0 is NOT edited.
A1: same experts/hyperparams/convex weights as fit_frozen_candidate_from_matrices, but outer folds =
main_loso_v1; train = train∪val (2 sites); score with our ci_eval bootstrap (caller). Seeds 56/57/58;
headline = seed-mean probability. No I/O of record-level data on the box; no night IDs in aggregate JSON.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

VERSION = "0148 core 1.0.0"
EXP = "0148"
COMMIT = "e3d1ad0667e255b69d758973add94b67f0129483"
SEEDS = (56, 57, 58)
EXPERT_ORDER = ("xgboost", "pooled_sleepfm", "lightgbm", "extratrees")
VISIBLE_SITES = ("S0001", "I0002", "I0006")
POLICY_SITE_ORDER = ("I0002", "I0006", "S0001")
SITES_OURS = ("S0001", "I0006", "I0002")  # ci_eval / main_loso_v1 order
TABULAR_WIDTH = 186
SLEEPFM_WIDTH = 1536
SPLIT_MD5 = "f3e59ce870f1340759bc3ec675f27c40"
BEST_PT_SHA256 = "ffc9fc10233ebc4d0aae71abce87070db51b8bac6e4b16a5c1b4401a5f73f799"
CHANNEL_GROUPS_SHA256 = "03faba1ed1fd296ba345f98484f1677d856497ae4abc9812035296ed5de8ba43"
SLEEPFM_CACHE_MD5 = "ff2e35ba6bd7ca17dabd933a722de519"
SLEEPFM_CACHE_SHAPE = (1103, 1536)
SLEEPFM_MAX_WINDOWS = 89
BOOT_SEED = 20261021
N_BOOT = 2000
C1_THRESHOLD = 0.6295
# Recommended server interpreter (probe 2026-10-27); lightgbm MISSING until Hongi exception.
RECOMMENDED_PY = (
    "/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python"
)
ID_LIKE = re.compile(
    r"(?:sub-[A-Z0-9]+\d{6,}_ses-\d+|BDSPPatient|"
    r"[A-Z]\d{4}\|[A-Za-z0-9_-]+\|\d+)",
    re.IGNORECASE,
)

EstimatorFactory = Callable[..., Any]
Scorer = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def vendor_root() -> Path:
    return Path(__file__).resolve().parent / "vendor" / "lotus_e3d1ad0"


def ensure_vendor_on_path() -> Path:
    root = vendor_root()
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root


def import_lotus():
    """Import frozen Lotus modules from the vendored e3d1ad0 tree (adapter; archive untouched)."""
    ensure_vendor_on_path()
    from scripts.r8_v4_contract import (  # noqa: WPS433
        EXPERT_ORDER as EO,
        SEEDS as SD,
        TREE_POLICY,
        VISIBLE_SITES as VS,
        build_feature_variants,
        select_convex_weights,
    )
    from scripts.r8_v4_estimators import make_estimator, positive_probability  # noqa: WPS433
    from scripts.r8_v4_submission import (  # noqa: WPS433
        _fit_predict,
        fit_frozen_candidate_from_matrices,
        predict_frozen_candidates_from_matrices,
        load_frozen_candidate,
    )
    from evaluate_model import compute_auroc_age  # noqa: WPS433

    assert tuple(EO) == EXPERT_ORDER
    assert tuple(SD) == SEEDS
    assert set(VS) == set(VISIBLE_SITES)
    return {
        "TREE_POLICY": TREE_POLICY,
        "build_feature_variants": build_feature_variants,
        "select_convex_weights": select_convex_weights,
        "make_estimator": make_estimator,
        "positive_probability": positive_probability,
        "_fit_predict": _fit_predict,
        "fit_frozen_candidate_from_matrices": fit_frozen_candidate_from_matrices,
        "predict_frozen_candidates_from_matrices": predict_frozen_candidates_from_matrices,
        "load_frozen_candidate": load_frozen_candidate,
        "compute_auroc_age": compute_auroc_age,
        "official_age_auroc": lambda y, p, a: float(compute_auroc_age(y, p, a, gap=2)),
    }


# ------------------------------------------------------------------ ID mapping
def lotus_identity_to_ours(identity: str) -> str:
    """Lotus `SiteID|BidsFolder|SessionID` -> Matcha `BidsFolder_ses-SessionID` (session normalised)."""
    import ci_eval as ce

    parts = str(identity).strip().split("|")
    if len(parts) != 3:
        raise ValueError(f"lotus identity must be SiteID|BidsFolder|SessionID, got {identity!r}")
    _site, bids, sess = parts
    bids = ce.clean_identifier(bids)
    sess = ce.norm_session(sess)
    # Lotus two-digit session fallback: "1" and "01" both -> ses-1 via clean_identifier then keep digit form
    if sess.isdigit():
        sess = str(int(sess))
    return f"{bids}_ses-{sess}"


def ours_to_lotus_parts(night_id: str, site: str) -> tuple[str, str, str]:
    import ci_eval as ce

    if "_ses-" not in night_id:
        raise ValueError(f"our night id must contain _ses-: {night_id!r}")
    bids, sess = night_id.rsplit("_ses-", 1)
    return str(site).strip(), ce.clean_identifier(bids), ce.norm_session(sess)


def map_identities(lotus_ids: Sequence[str], our_ids: Sequence[str]) -> list[str]:
    """Map each our_id through the Lotus identity table; refuse on unmatched/duplicate."""
    lotus_to_ours = [lotus_identity_to_ours(x) for x in lotus_ids]
    if len(set(lotus_to_ours)) != len(lotus_to_ours):
        raise ValueError("duplicate Lotus->ours mapping")
    if len(set(our_ids)) != len(our_ids):
        raise ValueError("duplicate our night ids")
    index = {k: i for i, k in enumerate(lotus_to_ours)}
    miss = [x for x in our_ids if x not in index]
    if miss:
        raise ValueError(f"{len(miss)} our nights unmatched in Lotus identities")
    return [lotus_to_ours[index[x]] for x in our_ids]


def map_indices(lotus_ids: Sequence[str], our_ids: Sequence[str]) -> np.ndarray:
    lotus_to_ours = [lotus_identity_to_ours(x) for x in lotus_ids]
    if len(set(lotus_to_ours)) != len(lotus_to_ours):
        raise ValueError("duplicate Lotus->ours mapping")
    index = {k: i for i, k in enumerate(lotus_to_ours)}
    miss = [x for x in our_ids if x not in index]
    if miss:
        raise ValueError(f"{len(miss)} our nights unmatched in Lotus identities")
    return np.asarray([index[x] for x in our_ids], dtype=int)


# ------------------------------------------------------------------ env probe
def env_probe_dict() -> dict[str, Any]:
    """Import/version probe of the current interpreter. Never installs. Never imputes NaN for ET."""
    out: dict[str, Any] = {
        "executable": sys.executable,
        "version": sys.version.split()[0],
        "recommended_py": RECOMMENDED_PY,
        "packages": {},
        "blockers": [],
        "status": "UNKNOWN",
    }
    specs = {
        "sklearn": ("sklearn", "1.6.0", True),
        "numpy": ("numpy", None, True),
        "scipy": ("scipy", None, True),
        "xgboost": ("xgboost", None, True),
        "lightgbm": ("lightgbm", None, True),
        "torch": ("torch", None, False),
        "edfio": ("edfio", None, False),
        "einops": ("einops", None, False),
        "loguru": ("loguru", None, False),
        "tqdm": ("tqdm", None, False),
        "joblib": ("joblib", None, False),
        "pandas": ("pandas", None, False),
    }
    import importlib

    for key, (modname, min_v, required) in specs.items():
        try:
            mod = importlib.import_module(modname)
            ver = getattr(mod, "__version__", "?")
            out["packages"][key] = ver
            if min_v is not None and key == "sklearn":
                parts = str(ver).split(".")
                try:
                    maj, minor = int(parts[0]), int(parts[1])
                    if (maj, minor) < (1, 6):
                        out["blockers"].append(f"sklearn {ver} < 1.6 (ExtraTrees-NaN)")
                except Exception:
                    out["blockers"].append(f"sklearn version unparseable: {ver}")
        except Exception as e:  # noqa: BLE001
            out["packages"][key] = None
            if required:
                out["blockers"].append(f"{key} MISSING ({type(e).__name__})")
            else:
                out["blockers"].append(f"{key} MISSING optional ({type(e).__name__})")

    # ExtraTrees-NaN behavioural check when sklearn present
    sk = out["packages"].get("sklearn")
    if sk:
        try:
            from sklearn.ensemble import ExtraTreesClassifier

            X = np.array([[0.0, 1.0], [np.nan, 0.0], [1.0, 1.0], [0.0, 0.0]], dtype=float)
            y = np.array([0, 1, 0, 1])
            ExtraTreesClassifier(n_estimators=4, random_state=0).fit(X, y)
            out["extratrees_nan"] = "OK"
        except Exception as e:  # noqa: BLE001
            out["extratrees_nan"] = f"FAIL:{type(e).__name__}"
            out["blockers"].append("ExtraTrees rejects NaN (need sklearn>=1.6)")

    # Hard A1 requirements: sklearn>=1.6 (ET-NaN), xgboost, lightgbm
    hard = []
    if out["packages"].get("lightgbm") is None:
        hard.append("lightgbm MISSING")
    if out["packages"].get("xgboost") is None:
        hard.append("xgboost MISSING")
    if any("sklearn" in b and ("<" in b or "ExtraTrees" in b) for b in out["blockers"]):
        hard.append("sklearn/ET-NaN")
    out["a1_hard_blockers"] = hard
    if hard:
        out["status"] = "BLOCKED"
        out["blocker_text"] = (
            "A1 BLOCKED: no complete env. Closest pin is "
            f"{RECOMMENDED_PY} (sklearn 1.6.1 + xgboost + SleepFM OK per HEAD_0148_SERVER_PROBE.md) "
            "but lightgbm is MISSING. hongyi has lightgbm but sklearn 1.3.2 blocks ExtraTrees-NaN. "
            "Expected after Hongi exception: lightgbm==4.6.0 in r8-sklearn161-compat. "
            "Hard blockers: " + ", ".join(hard)
        )
    else:
        out["status"] = "OK"
        out["blocker_text"] = ""
    return out


def env_probe_refuse_if_blocked() -> dict[str, Any]:
    info = env_probe_dict()
    if info["status"] == "BLOCKED":
        print(f"REFUSED: {info['blocker_text']}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    return info


# ------------------------------------------------------------------ stub estimators (box selftest)
class _StubProbModel:
    def __init__(self, seed: int, kind: str, width_hint: int = 0):
        self.seed = int(seed)
        self.kind = kind
        self.width_hint = width_hint
        self.classes_ = np.asarray([0, 1], dtype=int)
        self._coef = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed + 17 * (hash(self.kind) % 997))
        # column means of positives vs negatives -> linear score; NaN -> 0
        Xz = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if y.min() == y.max():
            self._coef = rng.normal(0, 0.01, Xz.shape[1])
            self._bias = 0.0
            return self
        mu_p = Xz[y == 1].mean(0)
        mu_n = Xz[y == 0].mean(0)
        self._coef = mu_p - mu_n
        self._bias = float(0.5 * (mu_p + mu_n) @ self._coef)
        return self

    def predict_proba(self, X):
        Xz = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        s = Xz @ self._coef - self._bias
        # squash
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -20, 20)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.column_stack([1 - p, p])


def make_stub_estimator(algorithm: str, *, seed: int, labels=None, candidate_id=None):
    """Deterministic stub factory for box selftests (no xgboost/lightgbm required)."""
    return _StubProbModel(seed=seed, kind=f"{algorithm}:{candidate_id or ''}")


# ------------------------------------------------------------------ A1 fold fit
def _validate_train_two_sites(tabular, sleepfm, y, age, site, identities):
    tabular = np.asarray(tabular, dtype=np.float32)
    sleepfm = np.asarray(sleepfm, dtype=np.float32)
    y = np.asarray(y, dtype=int)
    age = np.asarray(age, dtype=float)
    site = np.asarray(site).astype(str)
    identities = [str(v) for v in identities]
    n = len(y)
    if tabular.shape != (n, TABULAR_WIDTH):
        raise ValueError(f"tabular must be [N,{TABULAR_WIDTH}], got {tabular.shape}")
    if sleepfm.shape != (n, SLEEPFM_WIDTH):
        raise ValueError(f"sleepfm must be [N,{SLEEPFM_WIDTH}], got {sleepfm.shape}")
    if not (len(age) == len(site) == len(identities) == n):
        raise ValueError("train matrices not row-aligned")
    if len(set(identities)) != n:
        raise ValueError("train identities not unique")
    sites = set(site.tolist())
    if len(sites) != 2 or not sites.issubset(set(VISIBLE_SITES)):
        raise ValueError(f"A1 train requires exactly 2 of {VISIBLE_SITES}, got {sites}")
    if set(y.tolist()) != {0, 1} or not np.isfinite(age).all():
        raise ValueError("labels must be binary and ages finite")
    if not np.isfinite(sleepfm).all():
        raise ValueError("SleepFM embeddings must be finite")
    return tabular, sleepfm, y, age, site, identities


def fit_predict_a1_fold(
    tabular_train: np.ndarray,
    sleepfm_train: np.ndarray,
    labels_train: np.ndarray,
    ages_train: np.ndarray,
    sites_train: np.ndarray,
    record_identities_train: Sequence[str],
    tabular_test: np.ndarray,
    sleepfm_test: np.ndarray,
    *,
    scorer: Scorer | None = None,
    estimator_factory: EstimatorFactory | None = None,
    seeds: Sequence[int] = SEEDS,
    call_log: list | None = None,
) -> dict[str, Any]:
    """A1 one outer fold: inner LOSO on the 2 training sites -> convex weights -> full-data refit -> test probs.

    Uses the same Lotus helpers (build_feature_variants, make_estimator, positive_probability,
    select_convex_weights, TREE_POLICY, SEEDS). Does NOT call _validate_matrix_inputs (that requires 3 sites).
    Test-site rows never enter any fit or weight scorer call.
    """
    L = import_lotus()
    factory = estimator_factory or L["make_estimator"]
    scorer = scorer or L["official_age_auroc"]
    _fit_predict = L["_fit_predict"]
    build_feature_variants = L["build_feature_variants"]
    select_convex_weights = L["select_convex_weights"]
    positive_probability = L["positive_probability"]
    TREE_POLICY = L["TREE_POLICY"]

    tabular, sleepfm, y, age, site, identities = _validate_train_two_sites(
        tabular_train, sleepfm_train, labels_train, ages_train, sites_train, record_identities_train
    )
    tabular_te = np.asarray(tabular_test, dtype=np.float32)
    sleepfm_te = np.asarray(sleepfm_test, dtype=np.float32)
    if tabular_te.ndim != 2 or tabular_te.shape[1] != TABULAR_WIDTH:
        raise ValueError("test tabular must be [N,186]")
    if sleepfm_te.shape != (len(tabular_te), SLEEPFM_WIDTH):
        raise ValueError("test sleepfm must be [N,1536]")
    if not np.isfinite(sleepfm_te).all():
        raise ValueError("test SleepFM must be finite")

    train_sites = tuple(sorted(set(site.tolist())))
    variants_tr = build_feature_variants(tabular)
    variants_te = build_feature_variants(tabular_te)

    primary_by_seed: list[np.ndarray] = []
    weights_by_seed: dict[str, dict[str, float]] = {}
    log = call_log if call_log is not None else []

    for seed in seeds:
        oof = np.full((len(y), len(EXPERT_ORDER)), np.nan, dtype=float)
        for heldout_site in train_sites:
            train_mask = site != heldout_site
            test_mask = site == heldout_site
            if not train_mask.any() or not test_mask.any():
                raise ValueError(f"empty inner LOSO for {heldout_site}")
            log.append({"seed": int(seed), "inner_heldout": heldout_site, "n_fit": int(train_mask.sum())})
            _, oof[test_mask, 0] = _fit_predict(
                factory, "xgboost", seed=seed,
                train_features=variants_tr["V0_zero"][train_mask],
                train_labels=y[train_mask],
                test_features=variants_tr["V0_zero"][test_mask],
            )
            _, oof[test_mask, 1] = _fit_predict(
                factory, "pooled_sleepfm", seed=seed,
                train_features=sleepfm[train_mask],
                train_labels=y[train_mask],
                test_features=sleepfm[test_mask],
            )
            for column, algorithm in ((2, "lightgbm"), (3, "extratrees")):
                candidate_id = TREE_POLICY[algorithm][heldout_site]
                variant_id = candidate_id.split("__", maxsplit=1)[0]
                _, oof[test_mask, column] = _fit_predict(
                    factory, algorithm, seed=seed,
                    train_features=variants_tr[variant_id][train_mask],
                    train_labels=y[train_mask],
                    test_features=variants_tr[variant_id][test_mask],
                    candidate_id=candidate_id,
                )
        if not np.isfinite(oof).all():
            raise ValueError(f"seed {seed} inner OOF incomplete/nonfinite")
        # weight selection uses TRAINING labels/ages/sites ONLY
        selection = select_convex_weights(y, oof, age, site, scorer=scorer)
        weights = {
            expert: float(value)
            for expert, value in zip(EXPERT_ORDER, selection["weights"], strict=True)
        }
        weights_by_seed[str(seed)] = weights

        # full-data refit on train∪val (2 sites)
        xgb, _ = _fit_predict(
            factory, "xgboost", seed=seed,
            train_features=variants_tr["V0_zero"], train_labels=y,
            test_features=variants_tr["V0_zero"][:1],
        )
        sleep_head, _ = _fit_predict(
            factory, "pooled_sleepfm", seed=seed,
            train_features=sleepfm, train_labels=y,
            test_features=sleepfm[:1],
        )
        tree_members: dict[str, list] = {"lightgbm": [], "extratrees": []}
        for algorithm in ("lightgbm", "extratrees"):
            for policy_site in POLICY_SITE_ORDER:
                candidate_id = TREE_POLICY[algorithm][policy_site]
                variant_id = candidate_id.split("__", maxsplit=1)[0]
                model, _ = _fit_predict(
                    factory, algorithm, seed=seed,
                    train_features=variants_tr[variant_id], train_labels=y,
                    test_features=variants_tr[variant_id][:1],
                    candidate_id=candidate_id,
                )
                tree_members[algorithm].append((candidate_id, model))

        expert_probability = [
            positive_probability(xgb, variants_te["V0_zero"]),
            positive_probability(sleep_head, sleepfm_te),
        ]
        for algorithm in ("lightgbm", "extratrees"):
            member_ps = []
            for candidate_id, model in tree_members[algorithm]:
                variant_id = candidate_id.split("__", maxsplit=1)[0]
                member_ps.append(positive_probability(model, variants_te[variant_id]))
            expert_probability.append(np.mean(np.stack(member_ps), axis=0))
        expert_matrix = np.column_stack(expert_probability)
        w = np.asarray([weights[e] for e in EXPERT_ORDER], dtype=float)
        primary_by_seed.append(np.clip(expert_matrix @ w, 0.0, 1.0))

    primary = np.mean(np.stack(primary_by_seed), axis=0)
    if not np.isfinite(primary).all():
        raise ValueError("A1 fold produced nonfinite seed-mean probability")
    primary = np.clip(primary, 0.0, 1.0)
    return {
        "primary": primary,
        "primary_by_seed": primary_by_seed,
        "weights_by_seed": weights_by_seed,
        "train_sites": list(train_sites),
        "n_train": int(len(y)),
        "n_test": int(len(tabular_te)),
        "seeds": list(seeds),
        "call_log": log,
    }


def fit_three_site_parity_weights(
    tabular, sleepfm, labels, ages, sites, identities, *,
    estimator_factory=None, scorer=None, model_root: Path | None = None,
) -> dict[str, Any]:
    """Call Lotus fit_frozen_candidate_from_matrices (3-site) for wrapper parity selftests."""
    L = import_lotus()
    root = Path(model_root) if model_root is not None else Path(
        os.environ.get("TMPDIR", "/tmp")
    ) / f"0148_parity_{os.getpid()}"
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        # use a fresh subdir (never delete)
        root = root / f"run_{len(list(root.iterdir()))}"
        root.mkdir(parents=True, exist_ok=False)
    return L["fit_frozen_candidate_from_matrices"](
        tabular, sleepfm, labels, ages, sites, identities,
        model_root=root,
        scorer=scorer or L["official_age_auroc"],
        estimator_factory=estimator_factory or L["make_estimator"],
    )


# ------------------------------------------------------------------ scoring (single arm; does not edit ci_eval)
def single_arm_eval(sp, y, score, age, site, n_boot=N_BOOT, seed=BOOT_SEED, name="A1"):
    """Pooled + per-site auroc_age with within-site bootstrap CI (same scheme as ci_eval.paired_eval)."""
    from sklearn.metrics import roc_auc_score

    import ci_eval as ce

    aa = lambda yy, ss, ag: float(sp.age_auc(yy, ss, ag))  # noqa: E731
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    age = np.asarray(age, float)
    site = np.asarray(site).astype(str)
    pt = {"pooled": {name: aa(y, score, age)}}
    for s in ce.SITES:
        m = site == s
        pt[s] = {name: aa(y[m], score[m], age[m])}
    rng = np.random.default_rng(seed)
    idx = {s: np.flatnonzero(site == s) for s in ce.SITES}
    keys = ["pooled", *ce.SITES]
    bo = {k: {name: np.full(n_boot, np.nan)} for k in keys}
    for b in range(n_boot):
        pick = {s: rng.choice(idx[s], size=idx[s].size, replace=True) for s in ce.SITES}
        allp = np.concatenate([pick[s] for s in ce.SITES])
        bo["pooled"][name][b] = aa(y[allp], score[allp], age[allp])
        for s in ce.SITES:
            q = pick[s]
            if y[q].min() == y[q].max():
                continue
            bo[s][name][b] = aa(y[q], score[q], age[q])
    out = {}
    for k in keys:
        ci, nU = ce._ci(bo[k][name])
        out[k] = {name: {"auroc_age": pt[k][name], "ci95": ci, "n_boot_used": nU}}
        if k == "I0002":
            out[k]["note"] = "descriptive only (7 CI+)"
    out["site_mean"] = float(np.mean([pt[s][name] for s in ce.SITES]))
    out["secondary_plain_auroc"] = {
        "label": "SECONDARY / supporting only (plain AUROC, not age-conditioned)",
        "pooled": float(roc_auc_score(y, score)),
        **{s: float(roc_auc_score(y[site == s], score[site == s])) for s in ce.SITES},
    }
    out["bootstrap"] = {
        "n_boot": n_boot,
        "seed": seed,
        "scheme": "nights resampled within site (site-stratified); single arm",
    }
    out["c1"] = {
        "arm": name,
        "ci_low": out["pooled"][name]["ci95"][0],
        "threshold": C1_THRESHOLD,
        "pass": bool(
            out["pooled"][name]["ci95"][0] is not None
            and out["pooled"][name]["ci95"][0] > C1_THRESHOLD
        ),
    }
    return out


# ------------------------------------------------------------------ SleepFM cache parity gate
def sleepfm_cache_parity_check(
    cache_features: np.ndarray,
    cache_ids: Sequence[str],
    reextracted_features: np.ndarray,
    reextracted_ids: Sequence[str],
    *,
    n_min: int = 3,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> dict[str, Any]:
    """Refuse reuse of a pre-existing SleepFM cache unless ≥n_min nights match re-extraction.

    Head must re-extract ≥3 nights with the same checkpoint/window rule and pass both matrices here.
    Aggregate-only: this function never writes IDs into returned summary strings beyond counts.
    """
    cache_features = np.asarray(cache_features, dtype=np.float32)
    reextracted_features = np.asarray(reextracted_features, dtype=np.float32)
    if cache_features.ndim != 2 or cache_features.shape[1] != SLEEPFM_WIDTH:
        raise ValueError(f"cache features must be [N,{SLEEPFM_WIDTH}]")
    if reextracted_features.shape != (len(reextracted_ids), SLEEPFM_WIDTH):
        raise ValueError("reextracted shape mismatch")
    if len(reextracted_ids) < n_min:
        raise ValueError(f"parity requires >= {n_min} re-extracted nights, got {len(reextracted_ids)}")
    index = {str(i): k for k, i in enumerate(cache_ids)}
    diffs = []
    matched = 0
    for rid, row in zip(reextracted_ids, reextracted_features, strict=True):
        if str(rid) not in index:
            raise ValueError("re-extracted id not present in cache (counts-only refuse)")
        ref = cache_features[index[str(rid)]]
        if not np.isfinite(row).all() or not np.isfinite(ref).all():
            raise ValueError("nonfinite embedding in parity check")
        ok = np.allclose(row, ref, atol=atol, rtol=rtol)
        diffs.append(float(np.max(np.abs(row - ref))))
        matched += int(ok)
    if matched < n_min or matched != len(reextracted_ids):
        return {
            "ok": False,
            "n_checked": len(reextracted_ids),
            "n_matched": matched,
            "max_abs_diff": float(max(diffs) if diffs else float("nan")),
            "message": "SleepFM cache parity FAILED — do not reuse cache; run full extraction",
        }
    return {
        "ok": True,
        "n_checked": len(reextracted_ids),
        "n_matched": matched,
        "max_abs_diff": float(max(diffs)),
        "message": "SleepFM cache parity OK — reuse permitted",
    }


def refuse_ids_in_obj(obj: Any, extra_forbidden: Sequence[str] = ()) -> None:
    """Refuse aggregate payloads that embed night/patient-like strings."""
    blob = json.dumps(obj, sort_keys=True, default=str)
    if ID_LIKE.search(blob):
        raise ValueError("aggregate JSON appears to contain night/patient-like identifiers")
    for s in extra_forbidden:
        if s and s in blob:
            raise ValueError("aggregate JSON contains a forbidden identity string")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
