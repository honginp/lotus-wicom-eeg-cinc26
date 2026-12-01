"""Challenge-facing source-only adapters for the frozen R8 V4 candidate."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluate_model import compute_auroc_age
from helper_code import load_signal_data
from scripts.p1_sleepfm_submission import (
    compute_stagefree_embedding_for_record,
    load_sleepfm_runtime,
    normalize_label,
)
from scripts.r8_v4_contract import record_identity, validate_training_frame
from scripts.r8_v4_submission import (
    fit_frozen_candidate_from_matrices,
    load_frozen_candidate,
    predict_frozen_candidates_from_matrices,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = REPO_ROOT / "channel_table.csv"
DEFAULT_IDENTITY_CARD = REPO_ROOT / "config" / "r8_v4_canonical_training_identities.json"
DEFAULT_MAX_WINDOWS = 89


def _load_feature_api() -> Any:
    from scripts import r8_v4_tabular_reference

    return r8_v4_tabular_reference


def _record_paths(record: dict[str, Any], data_folder: str | Path) -> tuple[Path, Path]:
    site = str(record["SiteID"])
    bids = str(record["BidsFolder"])
    session = str(record["SessionID"])
    stem = f"{bids}_ses-{session}"
    root = Path(data_folder)
    return (
        root / "physiological_data" / site / f"{stem}.edf",
        root / "algorithmic_annotations" / site / f"{stem}_caisr_annotations.edf",
    )


def extract_tabular_record(
    record: dict[str, Any],
    data_folder: str | Path,
    *,
    feature_api: Any | None = None,
    signal_loader: Callable[[str], tuple[dict[str, np.ndarray], dict[str, float]]] = load_signal_data,
    path_exists: Callable[[Path], bool] = Path.is_file,
    csv_path: str | Path = DEFAULT_CSV_PATH,
) -> np.ndarray:
    """Extract the exact 186-source feature row without opening human annotations."""

    api = feature_api or _load_feature_api()
    phys_path, algorithm_path = _record_paths(record, data_folder)
    if not path_exists(phys_path):
        raise FileNotFoundError(phys_path)
    physiological, physiological_rates = signal_loader(str(phys_path))
    demographic = np.asarray(api.extract_demographic_features(record), dtype=np.float32)
    phys = np.asarray(
        api.extract_physiological_features(
            physiological, physiological_rates, csv_path=str(csv_path)
        ),
        dtype=np.float32,
    )
    if path_exists(algorithm_path):
        algorithmic, _ = signal_loader(str(algorithm_path))
        algorithm = np.asarray(
            api.extract_algorithmic_annotations_features(algorithmic), dtype=np.float32
        )
    else:
        algorithm = np.zeros(39, dtype=np.float32)
    if demographic.shape != (10,) or phys.shape != (137,) or algorithm.shape != (39,):
        raise ValueError(
            "frozen source feature widths must be demographic=10, physiological=137, algorithmic=39"
        )
    return np.nan_to_num(
        np.concatenate((demographic, phys, algorithm)).astype(np.float32, copy=False),
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def extract_sleepfm_record(
    record: dict[str, Any], data_folder: str | Path, runtime: dict[str, Any]
) -> np.ndarray:
    feature, metadata = compute_stagefree_embedding_for_record(
        record,
        data_folder,
        runtime,
        max_windows_per_record=DEFAULT_MAX_WINDOWS,
        verbose=False,
    )
    value = np.asarray(feature, dtype=np.float32)
    if value.shape != (1536,) or int(metadata.get("windows", -1)) != DEFAULT_MAX_WINDOWS:
        raise ValueError("SleepFM source extraction must yield 89-window width-1536 embedding")
    if not np.isfinite(value).all():
        raise ValueError("SleepFM source extraction produced nonfinite values")
    return value


def load_training_frame(data_folder: str | Path) -> pd.DataFrame:
    path = Path(data_folder) / "demographics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype={"SiteID": str, "BidsFolder": str, "SessionID": str})


def validate_canonical_identities(
    frame: pd.DataFrame, identity_path: str | Path, *, scope: str
) -> dict[str, Any]:
    result = validate_training_frame(frame, scope=scope)
    import json

    card = json.loads(Path(identity_path).read_text(encoding="utf-8"))
    expected = [str(value) for value in card["record_identities"]]
    if result["record_identities"] != expected:
        raise ValueError("canonical record identity order or set mismatch")
    return result


def official_age_auroc(
    labels: np.ndarray, probabilities: np.ndarray, ages: np.ndarray
) -> float:
    return float(compute_auroc_age(labels, probabilities, ages, gap=2))


def train_challenge_model(
    data_folder: str | Path,
    model_folder: str | Path,
    verbose: bool,
    *,
    scope: str = "official_small_1103",
    frame_loader: Callable[[str | Path], pd.DataFrame] = load_training_frame,
    runtime_loader: Callable[..., dict[str, Any]] = load_sleepfm_runtime,
    tabular_extractor: Callable[..., np.ndarray] = extract_tabular_record,
    sleepfm_extractor: Callable[..., np.ndarray] = extract_sleepfm_record,
    fit_fn: Callable[..., dict[str, Any]] = fit_frozen_candidate_from_matrices,
    canonical_identity_path: str | Path | None = DEFAULT_IDENTITY_CARD,
) -> dict[str, Any]:
    frame = frame_loader(data_folder)
    coverage = validate_training_frame(frame, scope=scope)
    if canonical_identity_path is not None:
        coverage = validate_canonical_identities(
            frame, canonical_identity_path, scope=scope
        )
    runtime = runtime_loader(
        device_name=os.environ.get("LOTUS_P1_DEVICE", "auto"), verbose=verbose
    )
    tabular_rows: list[np.ndarray] = []
    sleepfm_rows: list[np.ndarray] = []
    for _, row in frame.iterrows():
        record = row.to_dict()
        tabular_rows.append(np.asarray(tabular_extractor(record, data_folder), dtype=np.float32))
        sleepfm_rows.append(
            np.asarray(sleepfm_extractor(record, data_folder, runtime), dtype=np.float32)
        )
    labels = np.asarray(
        [normalize_label(value) for value in frame["Cognitive_Impairment"]], dtype=int
    )
    ages = np.asarray(frame["Age"], dtype=float)
    sites = frame["SiteID"].astype(str).to_numpy()
    result = fit_fn(
        np.stack(tabular_rows),
        np.stack(sleepfm_rows),
        labels,
        ages,
        sites,
        coverage["record_identities"],
        model_root=Path(model_folder),
        scorer=official_age_auroc,
    )
    if verbose:
        print(
            f"Trained frozen R8 V4 source-only candidate on {len(frame)} records.",
            flush=True,
        )
    return result


def load_challenge_model(model_folder: str | Path, verbose: bool) -> dict[str, Any]:
    return {
        "candidate": load_frozen_candidate(Path(model_folder)),
        "runtime": load_sleepfm_runtime(
            device_name=os.environ.get("LOTUS_P1_DEVICE", "auto"), verbose=verbose
        ),
    }


def run_challenge_model(
    model: dict[str, Any], record: dict[str, Any], data_folder: str | Path, verbose: bool
) -> tuple[bool, float]:
    tabular = extract_tabular_record(record, data_folder).reshape(1, -1)
    sleepfm = extract_sleepfm_record(record, data_folder, model["runtime"]).reshape(1, -1)
    probabilities = predict_frozen_candidates_from_matrices(
        model["candidate"], tabular, sleepfm
    )
    probability = float(probabilities["primary"])
    return bool(probability >= 0.5), probability
