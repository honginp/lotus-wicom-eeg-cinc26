"""Source helpers for official-data frozen SleepFM extraction.

This module is intentionally public-data-only: it builds paths under the
Challenge training data root, loads the vendored SleepFM base checkpoint
offline, and prepares bounded physiological windows for frozen forward passes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "artifacts" / "external" / "sleepfm-clinical"
DEFAULT_MODEL_DIR = REPO_ROOT / "artifacts" / "encoder_assets" / "sleepfm" / "checkpoints" / "model_base"
DEFAULT_CHANNEL_GROUPS = DEFAULT_SOURCE_ROOT / "sleepfm" / "configs" / "channel_groups.json"

PHYSIOLOGICAL_DATA_SUBFOLDER = "physiological_data"
ALGORITHMIC_ANNOTATIONS_SUBFOLDER = "algorithmic_annotations"
HUMAN_ANNOTATIONS_SUBFOLDER = "human_annotations"

MODEL_MODALITIES = ("BAS", "RESP", "EKG", "EMG")
TARGET_RATE_HZ = 128.0
WINDOW_SECONDS = 300.0

FALLBACK_ALIASES = {
    "BAS": (
        "c3-m2",
        "c4-m1",
        "f3-m2",
        "f4-m1",
        "o1-m2",
        "o2-m1",
        "e1-m2",
        "e2-m1",
        "c3",
        "c4",
        "f3",
        "f4",
        "o1",
        "o2",
        "e1",
        "e2",
    ),
    "RESP": ("airflow", "ptaf", "nasal pressure", "nasal", "abd", "abdomen", "chest", "thorax", "spo2", "sao2"),
    "EKG": ("ecg", "ekg", "ecg ii"),
    "EMG": ("chin1-chin2", "chin 1-chin 2", "chin", "chin1", "chin2", "lat", "rat", "left leg", "right leg"),
}


def current_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unavailable"


def build_record_paths(data_root: Path, row: dict[str, Any]) -> dict[str, Path]:
    site = str(row["SiteID"])
    bids = str(row["BidsFolder"])
    session = str(row["SessionID"])
    stem = f"{bids}_ses-{session}"
    root = Path(data_root)
    return {
        "phys_edf": root / PHYSIOLOGICAL_DATA_SUBFOLDER / site / f"{stem}.edf",
        "algorithmic_edf": root / ALGORITHMIC_ANNOTATIONS_SUBFOLDER / site / f"{stem}_caisr_annotations.edf",
        "human_edf": root / HUMAN_ANNOTATIONS_SUBFOLDER / site / f"{stem}_expert_annotations.edf",
    }


def normalize_label(value: Any) -> int:
    if value is None:
        raise ValueError("missing label")
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes", "y"}:
            return 1
        if normalized in {"false", "0", "no", "n"}:
            return 0
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if np.isfinite(float(value)):
        return int(float(value) != 0.0)
    raise ValueError(f"cannot normalize label {value!r}")


def load_channel_groups(path: Path) -> dict[str, tuple[str, ...]]:
    groups = dict(FALLBACK_ALIASES)
    if Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for modality in MODEL_MODALITIES:
            values = data.get(modality, [])
            if values:
                groups[modality] = tuple(
                    dict.fromkeys([*groups.get(modality, ()), *map(str, values)])
                )
    return groups


def _canonical_channel(name: str) -> str:
    return str(name).strip().lower().replace("_", " ")


def _find_signal(
    signals: dict[str, np.ndarray],
    sample_rates: dict[str, float],
    aliases: tuple[str, ...],
    used: set[str] | None = None,
) -> tuple[np.ndarray, float, str] | None:
    canonical_to_key = {_canonical_channel(key): key for key in signals}
    for alias in aliases:
        key = canonical_to_key.get(_canonical_channel(alias))
        if key is None or (used is not None and key in used):
            continue
        rate = float(sample_rates.get(key, sample_rates.get(_canonical_channel(key), 0.0)))
        if rate <= 0:
            continue
        if used is not None:
            used.add(key)
        return np.asarray(signals[key], dtype=float), rate, key
    return None


def _slice_and_resample(
    signal: np.ndarray,
    original_rate: float,
    start_seconds: float,
    duration_seconds: float,
    target_rate: float,
) -> np.ndarray:
    target_n = int(round(duration_seconds * target_rate))
    if target_n <= 0:
        raise ValueError("target duration must produce at least one sample")

    original_rate = float(original_rate)
    start = max(0, int(round(start_seconds * original_rate)))
    stop = max(start, int(round((start_seconds + duration_seconds) * original_rate)))
    segment = np.asarray(signal)[start:stop]
    if segment.size == 0:
        return np.zeros(target_n, dtype=np.float32)

    if segment.size == target_n:
        result = segment.astype(np.float32, copy=False)
    else:
        old_x = np.linspace(0.0, 1.0, num=segment.size, endpoint=False)
        new_x = np.linspace(0.0, 1.0, num=target_n, endpoint=False)
        result = np.interp(new_x, old_x, segment).astype(np.float32)
    return _robust_standardize(result)


def _robust_standardize(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros_like(values, dtype=np.float32)
    clean = np.where(finite, values, np.nanmedian(values[finite]))
    std = float(np.std(clean))
    if std <= 1e-8:
        return (clean - float(np.mean(clean))).astype(np.float32)
    return ((clean - float(np.mean(clean))) / std).astype(np.float32)


def modality_window_inputs(
    signals: dict[str, np.ndarray],
    sample_rates: dict[str, float],
    *,
    start_seconds: float,
    channel_groups: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    groups = channel_groups or load_channel_groups(DEFAULT_CHANNEL_GROUPS)
    inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for modality in MODEL_MODALITIES:
        channels: list[np.ndarray] = []
        masks: list[bool] = []
        for alias in groups.get(modality, FALLBACK_ALIASES[modality]):
            found = _find_signal(signals, sample_rates, (alias,))
            if found is None:
                continue
            signal, rate, _ = found
            channels.append(_slice_and_resample(signal, rate, start_seconds, WINDOW_SECONDS, TARGET_RATE_HZ))
            masks.append(False)

        if not channels:
            channels = [np.zeros(int(WINDOW_SECONDS * TARGET_RATE_HZ), dtype=np.float32)]
            masks = [True]
        x = np.stack(channels, axis=0).astype(np.float32)
        mask = np.asarray(masks, dtype=bool)
        inputs[modality] = (x, mask)

    return inputs


def load_sleepfm_model(source_root: Path, model_dir: Path, device_name: str):
    import torch

    source_root = Path(source_root)
    model_dir = Path(model_dir)
    sleepfm_root = source_root / "sleepfm"
    if str(sleepfm_root) not in sys.path:
        sys.path.insert(0, str(sleepfm_root))

    from models.models import SetTransformer

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model = SetTransformer(
        config["in_channels"],
        config["patch_size"],
        config["embed_dim"],
        config["num_heads"],
        config["num_layers"],
        pooling_head=config["pooling_head"],
        dropout=0.0,
    )

    checkpoint = torch.load(model_dir / "best.pt", map_location="cpu")
    state_dict = checkpoint["state_dict"]
    cleaned = {key.removeprefix("module."): value for key, value in state_dict.items()}
    load_result = model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    param_count = sum(param.numel() for param in model.parameters())
    return model, device, param_count, load_result, config


def forward_window(model: Any, device: Any, inputs: dict[str, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    import torch

    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for modality in MODEL_MODALITIES:
            x_np, mask_np = inputs[modality]
            x = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.float32)
            mask = torch.from_numpy(mask_np).unsqueeze(0).to(device=device, dtype=torch.bool)
            _, token_embeddings = model(x, mask)
            embeddings.append(token_embeddings.squeeze(0).detach().cpu().numpy())
    return np.concatenate(embeddings, axis=1).astype(np.float32)
