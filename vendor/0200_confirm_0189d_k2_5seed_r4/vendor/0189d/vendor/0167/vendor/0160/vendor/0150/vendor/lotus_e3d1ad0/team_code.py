#!/usr/bin/env python
"""PhysioNet Challenge entry points for the frozen R8 V4 candidate."""

from __future__ import annotations

import os
from pathlib import Path

from scripts.r8_v4_public import (
    DEFAULT_CSV_PATH,
    extract_sleepfm_record as _extract_sleepfm_record,
    extract_tabular_record as _extract_tabular_record,
    load_challenge_model as _load_challenge_model,
    predict_frozen_candidates_from_matrices as _predict_frozen,
    train_challenge_model as _train_challenge_model,
)


def train_model(data_folder, model_folder, verbose, csv_path=DEFAULT_CSV_PATH):
    """Derive every Challenge-specific model artifact from supplied training data."""

    training_scope = os.environ.get("LOTUS_R8_TRAINING_SCOPE")
    if training_scope not in (None, ""):
        if training_scope != "synthetic_fixture":
            raise ValueError(
                "LOTUS_R8_TRAINING_SCOPE must be unset or exactly 'synthetic_fixture'"
            )
        return _train_challenge_model(
            data_folder,
            model_folder,
            verbose,
            scope="synthetic_fixture",
            canonical_identity_path=None,
        )
    return _train_challenge_model(data_folder, model_folder, verbose)


def load_model(model_folder, verbose):
    """Load the source-trained frozen primary/fallback model bundle."""

    return _load_challenge_model(model_folder, verbose)


def _resolve_run_record(record, data_folder):
    """Preserve the supplied session spelling, with a numeric two-digit fallback."""

    normalized = dict(record)
    session = str(record["SessionID"]).strip()
    candidates = [session]
    try:
        numeric = float(session)
    except (TypeError, ValueError):
        numeric = None
    if numeric is not None and numeric.is_integer() and numeric >= 0:
        padded = f"{int(numeric):02d}"
        if padded not in candidates:
            candidates.append(padded)

    site = str(record["SiteID"])
    bids = str(record["BidsFolder"])
    physiological_root = Path(data_folder) / "physiological_data" / site
    for candidate in candidates:
        path = physiological_root / f"{bids}_ses-{candidate}.edf"
        if path.is_file():
            normalized["SessionID"] = candidate
            return normalized

    normalized["SessionID"] = candidates[-1]
    return normalized


def run_model(model, record, data_folder, verbose):
    """Return the frozen primary candidate's boolean and raw probability."""

    resolved_record = _resolve_run_record(record, data_folder)
    tabular = _extract_tabular_record(resolved_record, data_folder).reshape(1, -1)
    sleepfm = _extract_sleepfm_record(
        resolved_record, data_folder, model["runtime"]
    ).reshape(1, -1)
    result = _predict_frozen(model["candidate"], tabular, sleepfm)
    probability = float(result["primary"])
    return bool(probability >= 0.5), probability
