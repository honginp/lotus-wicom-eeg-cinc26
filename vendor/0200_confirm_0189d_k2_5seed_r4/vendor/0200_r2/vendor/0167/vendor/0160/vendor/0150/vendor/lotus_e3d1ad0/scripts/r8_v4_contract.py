"""Frozen, outcome-independent R8 V4 candidate and artifact contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


PRIMARY_ID = "R6B_INNER_SELECTED_CONVEX_FOUR"
FALLBACK_ID = "EQUAL_FOUR_RAW_PROBABILITY_ENSEMBLE"
EXPERT_ORDER = ("xgboost", "pooled_sleepfm", "lightgbm", "extratrees")
SEEDS = (56, 57, 58)
FALLBACK_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
VISIBLE_SITES = ("S0001", "I0002", "I0006")
OFFICIAL_SITE_COUNTS = {"I0002": 54, "I0006": 192, "S0001": 857}
TREE_POLICY = {
    "lightgbm": {
        "I0002": "V1_native_nan__LGB01_leaves15_spw2",
        "I0006": "V0_zero__LGB02_leaves31_spw2",
        "S0001": "V1_native_nan__LGB01_leaves15_spw2",
    },
    "extratrees": {
        "I0002": "V3_native_nan_flags__ET02_half_leaf10",
        "I0006": "V3_native_nan_flags__ET01_sqrt_leaf5",
        "S0001": "V0_zero__ET01_sqrt_leaf5",
    },
}
FINAL_TREE_POLICY = "mean_of_three_outer_site_selected_policy_members"
VARIANT_IDS = ("V0_zero", "V1_native_nan", "V2_zero_flags", "V3_native_nan_flags")
MASK_NAMES = (
    "age_zero",
    "bmi_zero",
    "phys_all_zero",
    "algo_all_zero",
    "eeg_lead_all_zero",
    "eog_lead_all_zero",
    "chin_lead_all_zero",
    "leg_lead_all_zero",
    "ecg_lead_all_zero",
    "resp_lead_all_zero",
    "spo2_lead_all_zero",
    "hrv_all_zero",
)
LEAD_SLICES = (
    slice(10, 29),
    slice(29, 48),
    slice(48, 67),
    slice(67, 86),
    slice(86, 105),
    slice(105, 124),
    slice(124, 143),
)


def _session_text(value: object) -> str:
    if value is None:
        raise ValueError("SessionID is missing")
    text = str(value).strip()
    if not text or text.casefold() == "nan":
        raise ValueError("SessionID is missing")
    return text


def record_identity(row: Mapping[str, object]) -> str:
    """Return the non-lossy record key used by coverage and sensitivity gates."""

    return "|".join(
        (
            str(row["SiteID"]).strip(),
            str(row["BidsFolder"]).strip(),
            _session_text(row["SessionID"]),
        )
    )


def _binary_label(value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1"}:
            return 1
        if normalized in {"false", "0"}:
            return 0
        raise ValueError(f"label must be binary, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"label must be binary, got {value!r}") from error
    if not np.isfinite(number) or number not in {0.0, 1.0}:
        raise ValueError(f"label must be binary, got {value!r}")
    return int(number)


def validate_training_frame(frame: Any, *, scope: str) -> dict[str, Any]:
    """Fail closed on record, label, site, and fixture identity drift."""

    required = {
        "SiteID",
        "BDSPPatientID",
        "BidsFolder",
        "SessionID",
        "Age",
        "Cognitive_Impairment",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"demographics missing required columns: {sorted(missing)}")
    identities = [record_identity(row) for _, row in frame.iterrows()]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate record identity")
    labels = np.asarray([_binary_label(value) for value in frame["Cognitive_Impairment"]])
    sites = frame["SiteID"].astype(str).str.strip().to_numpy()
    site_counts = {site: int(np.count_nonzero(sites == site)) for site in sorted(set(sites))}
    if scope == "official_small_1103":
        if len(frame) != 1103 or site_counts != OFFICIAL_SITE_COUNTS:
            raise ValueError(
                f"official small-set coverage mismatch: count={len(frame)}, sites={site_counts}"
            )
    elif scope == "synthetic_fixture":
        if len(frame) not in {9, 12, 13}:
            raise ValueError("synthetic fixture must be canonical, subset, or duplicate size")
        if set(site_counts) != set(VISIBLE_SITES):
            raise ValueError("synthetic fixture requires exactly the three visible sites")
        for site in VISIBLE_SITES:
            site_labels = set(labels[sites == site].tolist())
            if site_labels != {0, 1}:
                raise ValueError(f"synthetic fixture site {site} must retain both classes")
    else:
        raise ValueError(f"unknown training scope: {scope}")
    ages = np.asarray(frame["Age"], dtype=float)
    if not np.isfinite(ages).all():
        raise ValueError("Age must be finite for the official scorer")
    return {
        "record_count": int(len(frame)),
        "record_identities": identities,
        "site_counts": site_counts,
        "label_counts": {
            str(value): int(count)
            for value, count in zip(*np.unique(labels, return_counts=True), strict=True)
        },
    }


def infer_missing_masks(features: np.ndarray) -> dict[str, np.ndarray]:
    base = np.asarray(features)
    if base.ndim != 2 or base.shape[1] != 186:
        raise ValueError(f"expected feature matrix [N,186], got {base.shape}")
    masks: dict[str, np.ndarray] = {
        "age_zero": base[:, 0] == 0.0,
        "bmi_zero": base[:, 9] == 0.0,
        "phys_all_zero": np.all(base[:, 10:147] == 0.0, axis=1),
        "algo_all_zero": np.all(base[:, 147:186] == 0.0, axis=1),
    }
    for name, source_slice in zip(MASK_NAMES[4:11], LEAD_SLICES, strict=True):
        masks[name] = np.all(base[:, source_slice] == 0.0, axis=1)
    masks["hrv_all_zero"] = np.all(base[:, 143:147] == 0.0, axis=1)
    return {name: np.asarray(masks[name], dtype=bool) for name in MASK_NAMES}


def build_feature_variants(features: np.ndarray) -> dict[str, np.ndarray]:
    """Recreate the frozen R5 V0-V3 representations without learned statistics."""

    zero = np.nan_to_num(
        np.asarray(features, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if zero.ndim != 2 or zero.shape[1] != 186:
        raise ValueError(f"expected feature matrix [N,186], got {zero.shape}")
    masks = infer_missing_masks(zero)
    flags = np.column_stack([masks[name].astype(np.float32) for name in MASK_NAMES])
    native_nan = zero.copy()
    native_nan[masks["age_zero"], 0] = np.nan
    native_nan[masks["bmi_zero"], 9] = np.nan
    native_nan[masks["phys_all_zero"], 10:147] = np.nan
    native_nan[masks["algo_all_zero"], 147:186] = np.nan
    for name, source_slice in zip(MASK_NAMES[4:11], LEAD_SLICES, strict=True):
        native_nan[masks[name], source_slice] = np.nan
    native_nan[masks["hrv_all_zero"], 143:147] = np.nan
    return {
        "V0_zero": zero.copy(),
        "V1_native_nan": native_nan,
        "V2_zero_flags": np.column_stack((zero, flags)).astype(np.float32, copy=False),
        "V3_native_nan_flags": np.column_stack((native_nan, flags)).astype(
            np.float32, copy=False
        ),
    }


def enumerate_simplex(*, width: int, ticks: int = 10) -> np.ndarray:
    if width < 2 or width > 4:
        raise ValueError("simplex width must be between two and four")
    if ticks != 10:
        raise ValueError("the frozen R8 grid uses exactly ten 0.1 ticks")
    rows: list[tuple[int, ...]] = []

    def visit(prefix: tuple[int, ...], remaining: int, slots: int) -> None:
        if slots == 1:
            rows.append((*prefix, remaining))
            return
        for value in range(remaining + 1):
            visit((*prefix, value), remaining - value, slots - 1)

    visit((), ticks, width)
    return np.asarray(rows, dtype=np.float64) / float(ticks)


def select_convex_weights(
    labels: np.ndarray,
    predictions: np.ndarray,
    ages: np.ndarray,
    sites: np.ndarray,
    *,
    scorer: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
) -> dict[str, Any]:
    """Apply the predeclared full-data LOSO OOF weight rule and tie breakers."""

    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=float)
    ages = np.asarray(ages, dtype=float)
    sites = np.asarray(sites).astype(str)
    if predictions.shape != (len(labels), len(EXPERT_ORDER)):
        raise ValueError("convex prediction matrix must be [N,4] in frozen expert order")
    if not (len(labels) == len(ages) == len(sites)):
        raise ValueError("convex selector inputs are not row-aligned")
    if not np.isfinite(predictions).all():
        raise ValueError("convex selector predictions must be finite")
    ledger: list[dict[str, Any]] = []
    for weights in enumerate_simplex(width=4):
        probabilities = predictions @ weights
        pooled = float(scorer(labels, probabilities, ages))
        site_scores = [
            float(scorer(labels[sites == site], probabilities[sites == site], ages[sites == site]))
            for site in sorted(set(sites))
        ]
        ledger.append(
            {
                "weights": [float(value) for value in weights],
                "pooled": pooled,
                "minimum_site": float(min(site_scores)),
                "nonzero": int(np.count_nonzero(weights)),
            }
        )
    tolerance = 1e-15
    best_pooled = max(row["pooled"] for row in ledger)
    tied = [row for row in ledger if abs(row["pooled"] - best_pooled) <= tolerance]
    best_minimum = max(row["minimum_site"] for row in tied)
    tied = [row for row in tied if abs(row["minimum_site"] - best_minimum) <= tolerance]
    selected = min(tied, key=lambda row: (row["nonzero"], tuple(row["weights"])))
    return {
        **selected,
        "grid_size": len(ledger),
        "tie_tolerance": tolerance,
        "expert_order": list(EXPERT_ORDER),
        "selection_rule": (
            "max pooled official age-AUROC; max minimum site age-AUROC; "
            "fewest nonzero experts; ascending lexicographic weights"
        ),
    }


def expected_semantic_roles() -> list[str]:
    roles: list[str] = []
    for seed in SEEDS:
        roles.extend(
            (
                f"seed{seed}/primary_convex_weights.json",
                f"seed{seed}/xgboost/model",
                f"seed{seed}/pooled_sleepfm/head",
            )
        )
        for algorithm in ("lightgbm", "extratrees"):
            roles.extend(
                f"seed{seed}/{algorithm}/policy_member_{site}" for site in ("I0002", "I0006", "S0001")
            )
    return roles


def resolve_model_artifact(model_root: Path, relative_path: str) -> Path:
    root = Path(model_root).resolve()
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError("model artifact path must be relative")
    resolved = (root / candidate).resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError("model artifact must resolve beneath nonempty model root")
    return resolved
