"""P1 frozen SleepFM train/load/run path for the Challenge wrappers."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import hashlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from scripts.extract_official_encoder_cache import (
    DEFAULT_CHANNEL_GROUPS,
    DEFAULT_MODEL_DIR,
    DEFAULT_SOURCE_ROOT,
    build_record_paths,
    current_git_commit,
    forward_window,
    load_channel_groups,
    load_sleepfm_model,
    modality_window_inputs,
    normalize_label,
)


DEMOGRAPHICS_FILE = "demographics.csv"
HEADERS = {
    "site_id": "SiteID",
    "bids_folder": "BidsFolder",
    "session_id": "SessionID",
    "label": "Cognitive_Impairment",
}
MODEL_FILENAME = "model.sav"
METADATA_FILENAME = "p1_model_metadata.json"
ALLOWED_TRAINING_SITES = {"S0001", "I0002", "I0006"}
HIDDEN_SITES = {"I0004", "I0007"}
DEFAULT_MAX_WINDOWS_PER_RECORD = int(os.environ.get("LOTUS_P1_MAX_WINDOWS_PER_RECORD", "89"))
DEFAULT_DEVICE = os.environ.get("LOTUS_P1_DEVICE", "auto")
RANDOM_STATE = 58
DEFAULT_THRESHOLD = 0.5


class ConstantProbabilityClassifier:
    """Small fallback for smoke subsets with only one observed class."""

    def __init__(self, label: int):
        self.label = int(label)
        self.classes_ = np.asarray([self.label], dtype=int)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ConstantProbabilityClassifier":
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full((len(x),), self.label, dtype=int)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.label == 1:
            return np.column_stack([np.zeros(len(x)), np.ones(len(x))])
        return np.column_stack([np.ones(len(x)), np.zeros(len(x))])


def pool_stagefree_patient_vector(window_embeddings: list[np.ndarray]) -> tuple[np.ndarray, list[str]]:
    if not window_embeddings:
        raise ValueError("at least one window embedding is required")
    tokens = np.vstack([np.asarray(window, dtype=np.float32) for window in window_embeddings])
    means = np.mean(tokens, axis=0)
    stds = np.std(tokens, axis=0)
    maxes = np.max(tokens, axis=0)
    names = (
        [f"all_tokens_mean_{idx}" for idx in range(tokens.shape[1])]
        + [f"all_tokens_std_{idx}" for idx in range(tokens.shape[1])]
        + [f"all_tokens_max_{idx}" for idx in range(tokens.shape[1])]
    )
    return np.concatenate([means, stds, maxes]).astype(np.float32), names


def record_id(record: dict[str, Any]) -> str:
    return f"{record[HEADERS['site_id']]}|{record[HEADERS['bids_folder']]}|{record[HEADERS['session_id']]}"


def _to_records(data_folder: str | Path) -> list[dict[str, Any]]:
    path = Path(data_folder) / DEMOGRAPHICS_FILE
    df = pd.read_csv(path)
    return [row.to_dict() for _, row in df.iterrows()]


def load_sleepfm_runtime(*, device_name: str = DEFAULT_DEVICE, verbose: bool = False) -> dict[str, Any]:
    channel_groups = load_channel_groups(DEFAULT_CHANNEL_GROUPS)
    started = time.perf_counter()
    model, device, param_count, load_result, config = load_sleepfm_model(
        DEFAULT_SOURCE_ROOT,
        DEFAULT_MODEL_DIR,
        device_name,
    )
    runtime = {
        "model": model,
        "device": device,
        "channel_groups": channel_groups,
        "param_count": int(param_count),
        "missing_keys": list(load_result.missing_keys),
        "unexpected_keys": list(load_result.unexpected_keys),
        "config": config,
        "source_root": str(DEFAULT_SOURCE_ROOT),
        "model_dir": str(DEFAULT_MODEL_DIR),
        "model_checkpoint_sha256": _sha256_file(DEFAULT_MODEL_DIR / "best.pt"),
        "model_config_sha256": _sha256_file(DEFAULT_MODEL_DIR / "config.json"),
        "source_commit": _sleepfm_source_commit(),
        "load_seconds": round(time.perf_counter() - started, 3),
    }
    if verbose:
        print(
            f"Loaded SleepFM base on {device}; parameters={param_count}; "
            f"missing={len(runtime['missing_keys'])}; unexpected={len(runtime['unexpected_keys'])}",
            flush=True,
        )
    return runtime


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sleepfm_source_commit() -> str:
    if (DEFAULT_SOURCE_ROOT / ".git").exists():
        try:
            import subprocess

            return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=DEFAULT_SOURCE_ROOT, text=True).strip()
        except Exception:
            return "unavailable"
    return "unavailable"


def compute_stagefree_embedding_for_record(
    record: dict[str, Any],
    data_folder: str | Path,
    runtime: dict[str, Any],
    *,
    max_windows_per_record: int,
    verbose: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    if max_windows_per_record < 1:
        raise ValueError("max_windows_per_record must be >= 1")

    paths = build_record_paths(Path(data_folder), record)
    if not paths["phys_edf"].exists():
        raise FileNotFoundError(paths["phys_edf"])

    from helper_code import load_signal_data

    started = time.perf_counter()
    signals, rates = load_signal_data(str(paths["phys_edf"]))
    window_embeddings: list[np.ndarray] = []
    tokens_per_window: list[int] = []
    for window_idx in range(max_windows_per_record):
        inputs = modality_window_inputs(
            signals,
            rates,
            start_seconds=float(window_idx * 300),
            channel_groups=runtime["channel_groups"],
        )
        token_embeddings = forward_window(runtime["model"], runtime["device"], inputs)
        window_embeddings.append(token_embeddings)
        tokens_per_window.append(int(token_embeddings.shape[0]))

    feature, _ = pool_stagefree_patient_vector(window_embeddings)
    metadata = {
        "id": record_id(record),
        "site": str(record[HEADERS["site_id"]]),
        "bids_folder": str(record[HEADERS["bids_folder"]]),
        "session_id": str(record[HEADERS["session_id"]]),
        "phys_edf": str(paths["phys_edf"]),
        "windows": int(len(window_embeddings)),
        "token_count": int(sum(tokens_per_window)),
        "tokens_per_window": tokens_per_window,
        "aggregation_unit": "5s_token",
        "feature_width": int(feature.shape[0]),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    if verbose:
        print(f"P1 embedded {metadata['id']} width={metadata['feature_width']} seconds={metadata['elapsed_seconds']}", flush=True)
    return feature.astype(np.float32), metadata


def _make_classifier(labels: np.ndarray, random_state: int = RANDOM_STATE) -> Any:
    if len(set(labels.tolist())) < 2:
        return ConstantProbabilityClassifier(int(labels[0]))

    try:
        from xgboost import XGBClassifier

        positives = max(int(np.sum(labels == 1)), 1)
        negatives = max(int(np.sum(labels == 0)), 1)
        classifier = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=120,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.65,
            reg_lambda=8.0,
            min_child_weight=2.0,
            scale_pos_weight=negatives / positives,
            random_state=int(random_state),
            n_jobs=4,
        )
    except Exception:
        classifier = GradientBoostingClassifier(random_state=int(random_state))

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier),
        ]
    )


def _head_name(classifier: Any) -> str:
    if hasattr(classifier, "named_steps") and "classifier" in classifier.named_steps:
        return classifier.named_steps["classifier"].__class__.__name__
    return classifier.__class__.__name__


def _predict_probability(classifier: Any, features: np.ndarray) -> float:
    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(features)
        classes = getattr(classifier, "classes_", None)
        if classes is None and hasattr(classifier, "named_steps"):
            classes = getattr(classifier.named_steps.get("classifier"), "classes_", None)
        if classes is not None and 1 in list(classes):
            index = list(classes).index(1)
            return float(probabilities[0, index])
        return float(probabilities[0, -1])
    decision = float(classifier.decision_function(features)[0])
    return float(1.0 / (1.0 + np.exp(-decision)))


def train_submission_model(
    data_folder: str,
    model_folder: str,
    verbose: bool = False,
    *,
    max_windows_per_record: int = DEFAULT_MAX_WINDOWS_PER_RECORD,
    device_name: str = DEFAULT_DEVICE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    started = time.perf_counter()
    rows = _to_records(data_folder)
    runtime = load_sleepfm_runtime(device_name=device_name, verbose=verbose)

    features: list[np.ndarray] = []
    labels: list[int] = []
    per_record: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    hidden_seen: list[str] = []

    for record in rows:
        site = str(record[HEADERS["site_id"]])
        if site in HIDDEN_SITES:
            hidden_seen.append(record_id(record))
            skipped.append({"id": record_id(record), "reason": "hidden_site", "site": site})
            continue
        try:
            label = normalize_label(record[HEADERS["label"]])
            feature, metadata = compute_stagefree_embedding_for_record(
                record,
                data_folder,
                runtime,
                max_windows_per_record=max_windows_per_record,
                verbose=verbose,
            )
        except Exception as exc:
            skipped.append({"id": record_id(record), "reason": type(exc).__name__, "message": str(exc)})
            if verbose:
                print(f"Skipping {record_id(record)}: {type(exc).__name__}: {exc}", flush=True)
            continue
        features.append(feature)
        labels.append(label)
        metadata["label"] = label
        per_record.append(metadata)

    if not features:
        raise RuntimeError("P1 training produced no usable records")
    if hidden_seen:
        raise RuntimeError(f"Hidden-site records were present in training input: {hidden_seen[:5]}")
    if skipped:
        raise RuntimeError(f"P1 training requires complete coverage; skipped records: {skipped[:5]}")

    x = np.vstack(features).astype(np.float32)
    y = np.asarray(labels, dtype=int)
    classifier = _make_classifier(y, random_state=random_state)
    classifier.fit(x, y)

    metadata = {
        "model_type": "p1_sleepfm_stagefree_frozen_embedding",
        "head_type": _head_name(classifier),
        "records_seen": len(rows),
        "records_processed": int(x.shape[0]),
        "records_skipped": int(len(skipped)),
        "skipped": skipped,
        "feature_shape": [int(x.shape[0]), int(x.shape[1])],
        "label_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "allowed_training_sites": sorted(ALLOWED_TRAINING_SITES),
        "hidden_sites": sorted(HIDDEN_SITES),
        "max_windows_per_record": int(max_windows_per_record),
        "random_state": int(random_state),
        "threshold": DEFAULT_THRESHOLD,
        "feature_schema": {
            "name": "sleepfm_stagefree_mean_std_max",
            "width": int(x.shape[1]),
            "token_embedding_width": int(x.shape[1] // 3),
            "aggregation_unit": "5s_token",
            "pooling": ["mean", "std", "max"],
            "modalities": ["BAS", "RESP", "EKG", "EMG"],
        },
        "used_precomputed_cache": False,
        "runtime": {
            "device": str(runtime.get("device", "unknown")),
            "param_count": int(runtime.get("param_count", 0)),
            "source_root": runtime.get("source_root", "unknown"),
            "source_commit": runtime.get("source_commit", "unknown"),
            "model_dir": runtime.get("model_dir", "unknown"),
            "model_checkpoint_sha256": runtime.get("model_checkpoint_sha256", "unknown"),
            "model_config_sha256": runtime.get("model_config_sha256", "unknown"),
            "sleepfm_load_seconds": runtime.get("load_seconds"),
        },
        "per_record": per_record,
        "provenance": {
            "repo_commit": current_git_commit(),
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }

    out_dir = Path(model_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": classifier, "metadata": metadata}, out_dir / MODEL_FILENAME)
    (out_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(metadata, indent=2), flush=True)
    return metadata


def load_submission_model(model_folder: str, verbose: bool = False) -> dict[str, Any]:
    bundle = joblib.load(Path(model_folder) / MODEL_FILENAME)
    metadata = bundle.get("metadata", {})
    runtime = load_sleepfm_runtime(device_name=DEFAULT_DEVICE, verbose=verbose)
    return {"model": bundle["model"], "metadata": metadata, "runtime": runtime}


def run_submission_model(
    model_bundle: dict[str, Any],
    record: dict[str, Any],
    data_folder: str,
    verbose: bool = False,
) -> tuple[bool, float]:
    metadata = model_bundle.get("metadata", {})
    feature, _ = compute_stagefree_embedding_for_record(
        record,
        data_folder,
        model_bundle["runtime"],
        max_windows_per_record=int(metadata.get("max_windows_per_record", DEFAULT_MAX_WINDOWS_PER_RECORD)),
        verbose=verbose,
    )

    x = feature.reshape(1, -1).astype(np.float32)
    classifier = model_bundle["model"]
    probability = _predict_probability(classifier, x)
    threshold = float(metadata.get("threshold", DEFAULT_THRESHOLD))
    binary = bool(probability >= threshold)
    return binary, probability
