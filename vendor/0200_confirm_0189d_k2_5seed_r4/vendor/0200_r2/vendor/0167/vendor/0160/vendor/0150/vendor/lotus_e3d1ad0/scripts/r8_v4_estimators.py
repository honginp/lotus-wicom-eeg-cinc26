"""Exact estimator constructors for the frozen four-expert R8 V4 card."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from scripts.r8_v4_contract import TREE_POLICY, VARIANT_IDS


LGBM_SHARED_PARAMS = {
    "objective": "binary",
    "n_estimators": 200,
    "learning_rate": 0.03,
    "min_child_samples": 20,
    "reg_lambda": 10.0,
    "max_bin": 63,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "device_type": "cpu",
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "n_jobs": 4,
}
LGBM_CONFIGS = {
    "LGB01_leaves15_spw2": {"num_leaves": 15, "scale_pos_weight": 2.0},
    "LGB02_leaves31_spw2": {"num_leaves": 31, "scale_pos_weight": 2.0},
}
ET_SHARED_PARAMS = {
    "n_estimators": 300,
    "criterion": "gini",
    "bootstrap": False,
    "class_weight": {0: 1, 1: 2},
    "n_jobs": 4,
}
ET_CONFIGS = {
    "ET01_sqrt_leaf5": {"max_features": "sqrt", "min_samples_leaf": 5},
    "ET02_half_leaf10": {"max_features": 0.5, "min_samples_leaf": 10},
}
BOUND_TREE_CANDIDATES = {
    algorithm: frozenset(by_site.values()) for algorithm, by_site in TREE_POLICY.items()
}


def parse_tree_candidate(algorithm: str, candidate_id: str) -> tuple[str, str]:
    if algorithm not in BOUND_TREE_CANDIDATES:
        raise ValueError(f"unknown algorithm: {algorithm}")
    if candidate_id not in BOUND_TREE_CANDIDATES[algorithm]:
        raise ValueError(f"unknown {algorithm} candidate: {candidate_id}")
    try:
        variant_id, config_id = candidate_id.split("__", maxsplit=1)
    except ValueError as error:
        raise ValueError(f"invalid {algorithm} candidate: {candidate_id}") from error
    configs = LGBM_CONFIGS if algorithm == "lightgbm" else ET_CONFIGS
    if variant_id not in VARIANT_IDS or config_id not in configs:
        raise ValueError(f"unknown {algorithm} candidate: {candidate_id}")
    return variant_id, config_id


def estimator_parameters(
    algorithm: str,
    *,
    seed: int,
    labels: np.ndarray | None = None,
    candidate_id: str | None = None,
) -> dict[str, Any]:
    if int(seed) not in {56, 57, 58}:
        raise ValueError(f"seed is outside frozen card: {seed}")
    if algorithm == "xgboost":
        if labels is not None or candidate_id is not None:
            raise ValueError("xgboost does not accept dynamic labels or a candidate ID")
        return {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.05,
            "scale_pos_weight": 2.0,
            "random_state": int(seed),
            "n_jobs": 4,
        }
    if algorithm == "pooled_sleepfm":
        if labels is None or candidate_id is not None:
            raise ValueError("pooled_sleepfm requires fit-local labels and no candidate ID")
        labels = np.asarray(labels, dtype=int)
        positives = max(int(np.count_nonzero(labels == 1)), 1)
        negatives = max(int(np.count_nonzero(labels == 0)), 1)
        return {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "n_estimators": 120,
            "max_depth": 2,
            "learning_rate": 0.04,
            "subsample": 0.85,
            "colsample_bytree": 0.65,
            "reg_lambda": 8.0,
            "min_child_weight": 2.0,
            "scale_pos_weight": float(negatives / positives),
            "random_state": int(seed),
            "n_jobs": 4,
        }
    if algorithm in {"lightgbm", "extratrees"}:
        if candidate_id is None or labels is not None:
            raise ValueError(f"{algorithm} requires one bound candidate ID and no labels")
        _, config_id = parse_tree_candidate(algorithm, candidate_id)
        if algorithm == "lightgbm":
            params = {**LGBM_SHARED_PARAMS, **LGBM_CONFIGS[config_id]}
        else:
            params = {**ET_SHARED_PARAMS, **ET_CONFIGS[config_id]}
        params["random_state"] = int(seed)
        return params
    raise ValueError(f"unknown algorithm: {algorithm}")


def make_estimator(
    algorithm: str,
    *,
    seed: int,
    labels: np.ndarray | None = None,
    candidate_id: str | None = None,
) -> Any:
    params = estimator_parameters(
        algorithm, seed=seed, labels=labels, candidate_id=candidate_id
    )
    if algorithm in {"xgboost", "pooled_sleepfm"}:
        from xgboost import XGBClassifier

        return XGBClassifier(**params)
    if algorithm == "lightgbm":
        if os.environ.get("LOTUS_R8_LIGHTGBM_PYTHON"):
            from scripts.r8_v4_lightgbm_bridge import ExternalLightGBMClassifier

            return ExternalLightGBMClassifier(
                seed=seed,
                num_leaves=int(params["num_leaves"]),
            )
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**params)
    if algorithm == "extratrees":
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(**params)
    raise ValueError(f"unknown algorithm: {algorithm}")


def positive_probability(model: Any, features: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = getattr(model.named_steps.get("classifier"), "classes_", None)
    if classes is None:
        raise ValueError("probabilistic classifier has no classes_ binding")
    class_list = list(np.asarray(classes).tolist())
    if 1 not in class_list:
        return np.zeros(len(features), dtype=float)
    result = probabilities[:, class_list.index(1)]
    if result.shape != (len(features),) or not np.isfinite(result).all():
        raise ValueError("classifier produced invalid positive probabilities")
    return np.clip(result, 0.0, 1.0)
