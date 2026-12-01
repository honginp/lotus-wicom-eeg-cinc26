"""Source-only training core for the frozen R8 V4 primary and fallback."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from scripts.r8_v4_contract import (
    EXPERT_ORDER,
    FALLBACK_ID,
    FALLBACK_WEIGHTS,
    FINAL_TREE_POLICY,
    PRIMARY_ID,
    SEEDS,
    TREE_POLICY,
    VISIBLE_SITES,
    build_feature_variants,
    expected_semantic_roles,
    resolve_model_artifact,
    select_convex_weights,
)
from scripts.r8_v4_estimators import make_estimator, positive_probability


EstimatorFactory = Callable[..., Any]
Scorer = Callable[[np.ndarray, np.ndarray, np.ndarray], float]
POLICY_SITE_ORDER = ("I0002", "I0006", "S0001")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _fit_predict(
    factory: EstimatorFactory,
    algorithm: str,
    *,
    seed: int,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    candidate_id: str | None = None,
) -> tuple[Any, np.ndarray]:
    kwargs: dict[str, Any] = {"seed": int(seed)}
    if algorithm == "pooled_sleepfm":
        kwargs["labels"] = np.asarray(train_labels, dtype=int)
    if candidate_id is not None:
        kwargs["candidate_id"] = candidate_id
    model = factory(algorithm, **kwargs)
    model.fit(train_features, train_labels)
    return model, positive_probability(model, test_features)


def _validate_matrix_inputs(
    tabular_features: np.ndarray,
    sleepfm_features: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
    sites: np.ndarray,
    record_identities: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    tabular = np.asarray(tabular_features, dtype=np.float32)
    sleepfm = np.asarray(sleepfm_features, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    age = np.asarray(ages, dtype=float)
    site = np.asarray(sites).astype(str)
    identities = [str(value) for value in record_identities]
    n_rows = len(y)
    if tabular.shape != (n_rows, 186):
        raise ValueError(f"tabular feature matrix must be [N,186], got {tabular.shape}")
    if sleepfm.ndim != 2 or sleepfm.shape[0] != n_rows or sleepfm.shape[1] != 1536:
        raise ValueError(f"SleepFM feature matrix must be [N,1536], got {sleepfm.shape}")
    if not (len(age) == len(site) == len(identities) == n_rows):
        raise ValueError("training matrices and identities are not row-aligned")
    if len(set(identities)) != n_rows:
        raise ValueError("training record identities are not unique")
    if set(site.tolist()) != set(VISIBLE_SITES):
        raise ValueError("training matrices require exactly the three visible sites")
    if set(y.tolist()) != {0, 1} or not np.isfinite(age).all():
        raise ValueError("labels must be binary and ages finite")
    if not np.isfinite(sleepfm).all():
        raise ValueError("SleepFM embeddings must be finite")
    return tabular, sleepfm, y, age, site, identities


def _semantic_record(model_root: Path, role: str) -> dict[str, Any]:
    path = resolve_model_artifact(model_root, role)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "logical_role": role,
        "relative_path": role,
        "bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
    }


def _aggregate_records(records: list[dict[str, Any]]) -> str:
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def fit_frozen_candidate_from_matrices(
    tabular_features: np.ndarray,
    sleepfm_features: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
    sites: np.ndarray,
    record_identities: Sequence[str],
    *,
    model_root: Path,
    scorer: Scorer,
    estimator_factory: EstimatorFactory = make_estimator,
) -> dict[str, Any]:
    """Fit all OOF weights and full-data artifacts from supplied matrices only."""

    tabular, sleepfm, y, age, site, identities = _validate_matrix_inputs(
        tabular_features,
        sleepfm_features,
        labels,
        ages,
        sites,
        record_identities,
    )
    root = Path(model_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"model root must be empty: {root}")
    variants = build_feature_variants(tabular)
    primary_weights_by_seed: dict[str, dict[str, float]] = {}
    semantic_roles = expected_semantic_roles()

    for seed in SEEDS:
        oof = np.full((len(y), len(EXPERT_ORDER)), np.nan, dtype=float)
        for heldout_site in VISIBLE_SITES:
            train_mask = site != heldout_site
            test_mask = site == heldout_site
            if not train_mask.any() or not test_mask.any():
                raise ValueError(f"empty LOSO split for {heldout_site}")
            _, oof[test_mask, 0] = _fit_predict(
                estimator_factory,
                "xgboost",
                seed=seed,
                train_features=variants["V0_zero"][train_mask],
                train_labels=y[train_mask],
                test_features=variants["V0_zero"][test_mask],
            )
            _, oof[test_mask, 1] = _fit_predict(
                estimator_factory,
                "pooled_sleepfm",
                seed=seed,
                train_features=sleepfm[train_mask],
                train_labels=y[train_mask],
                test_features=sleepfm[test_mask],
            )
            for column, algorithm in ((2, "lightgbm"), (3, "extratrees")):
                candidate_id = TREE_POLICY[algorithm][heldout_site]
                variant_id = candidate_id.split("__", maxsplit=1)[0]
                _, oof[test_mask, column] = _fit_predict(
                    estimator_factory,
                    algorithm,
                    seed=seed,
                    train_features=variants[variant_id][train_mask],
                    train_labels=y[train_mask],
                    test_features=variants[variant_id][test_mask],
                    candidate_id=candidate_id,
                )
        if not np.isfinite(oof).all():
            raise ValueError(f"seed {seed} LOSO OOF coverage is incomplete or nonfinite")
        selection = select_convex_weights(y, oof, age, site, scorer=scorer)
        weights = {
            expert: float(value)
            for expert, value in zip(EXPERT_ORDER, selection["weights"], strict=True)
        }
        primary_weights_by_seed[str(seed)] = weights
        weight_role = f"seed{seed}/primary_convex_weights.json"
        _write_new_json(
            resolve_model_artifact(root, weight_role),
            {
                "schema_version": "cinc2026-r8-v4-primary-weights-v1",
                "candidate": PRIMARY_ID,
                "seed": seed,
                "experts": list(EXPERT_ORDER),
                "weights": weights,
                "selection": selection,
                "derived_from_supplied_training_data": True,
            },
        )

        xgb, _ = _fit_predict(
            estimator_factory,
            "xgboost",
            seed=seed,
            train_features=variants["V0_zero"],
            train_labels=y,
            test_features=variants["V0_zero"][:1],
        )
        xgb_path = resolve_model_artifact(root, f"seed{seed}/xgboost/model")
        xgb_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(xgb, xgb_path)

        sleep_head, _ = _fit_predict(
            estimator_factory,
            "pooled_sleepfm",
            seed=seed,
            train_features=sleepfm,
            train_labels=y,
            test_features=sleepfm[:1],
        )
        sleep_path = resolve_model_artifact(root, f"seed{seed}/pooled_sleepfm/head")
        sleep_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(sleep_head, sleep_path)

        for algorithm in ("lightgbm", "extratrees"):
            for policy_site in POLICY_SITE_ORDER:
                candidate_id = TREE_POLICY[algorithm][policy_site]
                variant_id = candidate_id.split("__", maxsplit=1)[0]
                model, _ = _fit_predict(
                    estimator_factory,
                    algorithm,
                    seed=seed,
                    train_features=variants[variant_id],
                    train_labels=y,
                    test_features=variants[variant_id][:1],
                    candidate_id=candidate_id,
                )
                role = f"seed{seed}/{algorithm}/policy_member_{policy_site}"
                path = resolve_model_artifact(root, role)
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, path)

    records = [_semantic_record(root, role) for role in semantic_roles]
    semantic_manifest = {
        "schema_version": "cinc2026-r8-v4-semantic-manifest-v1",
        "roles": semantic_roles,
        "artifact_count": len(records),
        "artifacts": records,
        "aggregate_sha256": _aggregate_records(records),
        "pretrained_encoder_excluded": True,
        "logs_timestamps_and_generic_metadata_excluded": True,
    }
    coverage = {
        "schema_version": "cinc2026-r8-v4-training-coverage-v1",
        "record_count": len(identities),
        "record_identities": identities,
        "failed_record_count": 0,
        "failed_records": [],
    }
    metadata = {
        "schema_version": "cinc2026-r8-v4-model-bundle-v1",
        "primary": PRIMARY_ID,
        "fallback": FALLBACK_ID,
        "active_public_candidate": PRIMARY_ID,
        "experts": list(EXPERT_ORDER),
        "seeds": list(SEEDS),
        "primary_weights_by_seed": primary_weights_by_seed,
        "fallback_weights": {
            expert: value for expert, value in zip(EXPERT_ORDER, FALLBACK_WEIGHTS, strict=True)
        },
        "tree_policy": TREE_POLICY,
        "final_tree_policy": FINAL_TREE_POLICY,
        "coverage_file": "coverage.json",
        "semantic_manifest_file": "semantic_manifest.json",
        "challenge_embedding_persisted": False,
        "oof_prediction_persisted": False,
        "training_label_persisted": False,
    }
    _write_new_json(root / "coverage.json", coverage)
    _write_new_json(root / "semantic_manifest.json", semantic_manifest)
    _write_new_json(root / "model_metadata.json", metadata)
    return {
        "coverage": coverage,
        "semantic_manifest": semantic_manifest,
        "primary_weights_by_seed": primary_weights_by_seed,
        "metadata": metadata,
    }


def load_frozen_candidate(model_root: Path) -> dict[str, Any]:
    root = Path(model_root).resolve()
    metadata = json.loads((root / "model_metadata.json").read_text(encoding="utf-8"))
    semantic = json.loads((root / "semantic_manifest.json").read_text(encoding="utf-8"))
    if semantic["roles"] != expected_semantic_roles():
        raise ValueError("model semantic role schema drifted")
    models: dict[str, dict[str, Any]] = {}
    for seed in SEEDS:
        seed_models: dict[str, Any] = {
            "xgboost": joblib.load(resolve_model_artifact(root, f"seed{seed}/xgboost/model")),
            "pooled_sleepfm": joblib.load(
                resolve_model_artifact(root, f"seed{seed}/pooled_sleepfm/head")
            ),
        }
        for algorithm in ("lightgbm", "extratrees"):
            seed_models[algorithm] = [
                {
                    "site": site,
                    "candidate_id": TREE_POLICY[algorithm][site],
                    "model": joblib.load(
                        resolve_model_artifact(
                            root, f"seed{seed}/{algorithm}/policy_member_{site}"
                        )
                    ),
                }
                for site in POLICY_SITE_ORDER
            ]
        models[str(seed)] = seed_models
    return {"root": root, "metadata": metadata, "semantic_manifest": semantic, "models": models}


def predict_frozen_candidates_from_matrices(
    bundle: dict[str, Any], tabular_features: np.ndarray, sleepfm_features: np.ndarray
) -> dict[str, Any]:
    tabular = np.asarray(tabular_features, dtype=np.float32)
    sleepfm = np.asarray(sleepfm_features, dtype=np.float32)
    if tabular.ndim != 2 or tabular.shape[1] != 186:
        raise ValueError("inference tabular features must be [N,186]")
    if sleepfm.shape != (len(tabular), 1536):
        raise ValueError("inference SleepFM features must be [N,1536]")
    variants = build_feature_variants(tabular)
    primary_by_seed: list[np.ndarray] = []
    fallback_by_seed: list[np.ndarray] = []
    for seed in SEEDS:
        models = bundle["models"][str(seed)]
        expert_probability = [
            positive_probability(models["xgboost"], variants["V0_zero"]),
            positive_probability(models["pooled_sleepfm"], sleepfm),
        ]
        for algorithm in ("lightgbm", "extratrees"):
            member_probabilities = []
            for member in models[algorithm]:
                variant_id = member["candidate_id"].split("__", maxsplit=1)[0]
                member_probabilities.append(
                    positive_probability(member["model"], variants[variant_id])
                )
            expert_probability.append(np.mean(np.stack(member_probabilities), axis=0))
        expert_matrix = np.column_stack(expert_probability)
        primary_weights = np.asarray(
            [bundle["metadata"]["primary_weights_by_seed"][str(seed)][expert] for expert in EXPERT_ORDER]
        )
        fallback_weights = np.asarray(FALLBACK_WEIGHTS)
        primary_by_seed.append(expert_matrix @ primary_weights)
        fallback_by_seed.append(expert_matrix @ fallback_weights)
    primary = np.mean(np.stack(primary_by_seed), axis=0)
    fallback = np.mean(np.stack(fallback_by_seed), axis=0)
    if not np.isfinite(primary).all() or not np.isfinite(fallback).all():
        raise ValueError("candidate inference produced nonfinite probability")
    primary = np.clip(primary, 0.0, 1.0)
    fallback = np.clip(fallback, 0.0, 1.0)
    if len(tabular) == 1:
        return {
            "primary": float(primary[0]),
            "fallback": float(fallback[0]),
            "primary_by_seed": [float(values[0]) for values in primary_by_seed],
            "fallback_by_seed": [float(values[0]) for values in fallback_by_seed],
        }
    return {
        "primary": primary,
        "fallback": fallback,
        "primary_by_seed": primary_by_seed,
        "fallback_by_seed": fallback_by_seed,
    }
