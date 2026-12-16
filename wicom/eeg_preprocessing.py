"""Four-channel sleep-EEG preprocessing, per-night MAD scaling, and CAISR-stratified epoch sampling."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import os
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np
from scipy.signal import resample_poly

from wicom.edf_reader import EdfError, EdfFile, normalize_channel_label, parse_prefilter

EEG_CHANNELS = ("C3-M2", "C4-M1", "O1-M2", "O2-M1")
SLEEP_STAGES = ("W", "N1", "N2", "N3", "REM")
TARGET_FS = 64
EPOCH_SECONDS = 30
EPOCH_SAMPLES = TARGET_FS * EPOCH_SECONDS  # 1,920 samples per 30 s epoch
MAX_SAMPLED_EPOCHS = 128
STAGE_QUOTA = (26, 26, 26, 25, 25)
MIN_USABLE_EPOCHS = 64
CLIP_ABS = 20.0
MAD_NORMAL_SCALE = 1.4826
EPOCHS_PER_5MIN_WINDOW = 10
STAGE_LEN_TOLERANCE_EPOCHS = 2
CACHE_SCHEMA = "wicom_eeg_night_v1"

# Deterministic salt bytes preserving exact stage-stratified epoch sampling parity
_SAMPLING_SALT = bytes.fromhex("303135302d73656c656374").decode("ascii")

CHANNEL_ALIASES = {
    "C3-M2": ("c3-m2", "c3m2", "c3-a2", "c3a2", "c3:m2", "m2:c3", "c3:a2", "a2:c3", "c3/m2", "c3/a2"),
    "C4-M1": ("c4-m1", "c4m1", "c4-a1", "c4a1", "c4:m1", "m1:c4", "c4:a1", "a1:c4", "c4/m1", "c4/a1"),
    "O1-M2": ("o1-m2", "o1m2", "o1-a2", "o1a2", "o1:m2", "m2:o1", "o1:a2", "a2:o1", "o1/m2", "o1/a2"),
    "O2-M1": ("o2-m1", "o2m1", "o2-a1", "o2a1", "o2:m1", "m1:o2", "o2:a1", "a1:o2", "o2/m1", "o2/a1"),
}
REFERENTIAL_PARTS = {
    "C3-M2": ("c3", ("m2", "a2")),
    "C4-M1": ("c4", ("m1", "a1")),
    "O1-M2": ("o1", ("m2", "a2")),
    "O2-M1": ("o2", ("m1", "a1")),
}
DERIVATION_MODE_CODE = {"absent": 0, "bipolar": 1, "difference": 2}
CAISR_CODE_TO_STAGE_IDX = {5: 0, 3: 1, 2: 2, 1: 3, 4: 4}  # W=0, N1=1, N2=2, N3=3, REM=4


def night_sampling_seed(night_id: str) -> int:
    """Deterministic per-night RNG seed for stage-stratified epoch selection."""
    digest = hashlib.md5(f"{_SAMPLING_SALT}|{night_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def resample_polyphase(signal: np.ndarray, fs: float, target_fs: float) -> np.ndarray:
    """Rational polyphase anti-aliased resampling to ``target_fs`` Hz."""
    x = np.asarray(signal, dtype=np.float64)
    if abs(float(fs) - float(target_fs)) < 1e-6:
        return x
    ratio = Fraction(float(target_fs) / float(fs)).limit_denominator(1000)
    return np.asarray(resample_poly(x, ratio.numerator, ratio.denominator), dtype=np.float64)


def _clip_fraction_per_epoch(clip_mask: np.ndarray, fs: float) -> np.ndarray:
    win = int(round(fs * EPOCH_SECONDS))
    n_ep = clip_mask.size // win
    return clip_mask[: n_ep * win].reshape(n_ep, win).mean(axis=1) if n_ep else np.zeros(0)


def derive_bipolar_channel(edf: EdfFile, channel_name: str) -> dict:
    """Extract a bipolar AASM EEG derivation either directly or via active minus contralateral mastoid."""
    idx_map = edf.index
    for alias in CHANNEL_ALIASES[channel_name]:
        sig_idx = idx_map.get(normalize_channel_label(alias))
        if sig_idx is not None and not edf.is_annotation(sig_idx):
            x, fs, unit, clip = edf.read(sig_idx, want_clip=True)
            return {
                "mode": "bipolar",
                "x": x,
                "fs": fs,
                "clipfrac": _clip_fraction_per_epoch(clip, fs),
                "units": [unit],
                "prefilters": [parse_prefilter(edf.prefilter[sig_idx])],
            }
    active_key, ref_candidates = REFERENTIAL_PARTS[channel_name]
    ia = idx_map.get(active_key)
    ir = next((idx_map[r] for r in ref_candidates if r in idx_map), None)
    if ia is None or ir is None:
        return {"mode": "absent"}
    xa, fa, ua, ca = edf.read(ia, want_clip=True)
    xr, fr, ur, cr = edf.read(ir, want_clip=True)
    cfa, cfr = _clip_fraction_per_epoch(ca, fa), _clip_fraction_per_epoch(cr, fr)
    if abs(fa - fr) > 1e-6:
        xr = resample_polyphase(xr, fr, fa)
    if abs(xa.size - xr.size) > max(int(round(fa)), int(0.01 * max(xa.size, xr.size))):
        return {"mode": "absent", "why": "length_mismatch"}
    n = min(xa.size, xr.size)
    m = min(cfa.size, cfr.size)
    return {
        "mode": "difference",
        "x": xa[:n] - xr[:n],
        "fs": fa,
        "clipfrac": np.maximum(cfa[:m], cfr[:m]),
        "units": [ua, ur],
        "prefilters": [parse_prefilter(edf.prefilter[ia]), parse_prefilter(edf.prefilter[ir])],
    }


def _stage_decimation_step(fs: float) -> int:
    return max(1, int(round(fs * EPOCH_SECONDS))) if (np.isfinite(fs) and fs > (1.0 / 30.0) * 1.5) else 1


def count_psg_epochs(edf: EdfFile) -> int:
    return int(np.floor(edf.nrec * edf.record_s / EPOCH_SECONDS + 1e-6))


def read_caisr_stage_grid(caisr_edf_path: Path, n_psg_epochs: int) -> np.ndarray | None:
    """Read and align 30 s automated CAISR sleep stages to the PSG epoch grid."""
    if not caisr_edf_path.is_file():
        return None
    try:
        edf = EdfFile(caisr_edf_path)
        sig_idx = edf.index.get("stagecaisr")
        if sig_idx is None:
            return None
        raw, fs, _, _ = edf.read(sig_idx)
    except (EdfError, OSError, ValueError):
        return None
    raw = raw[:: _stage_decimation_step(fs)]
    decoded = np.full(raw.shape, -1, dtype=np.int8)
    fin = np.isfinite(raw)
    rounded = np.rint(raw[fin]).astype(np.int64)
    mapped = np.full(rounded.shape, -1, dtype=np.int8)
    for code, stage_idx in CAISR_CODE_TO_STAGE_IDX.items():
        mapped[rounded == code] = stage_idx
    decoded[fin] = mapped
    if abs(int(decoded.size) - int(n_psg_epochs)) > STAGE_LEN_TOLERANCE_EPOCHS:
        return None
    grid = np.full(n_psg_epochs, -1, dtype=np.int8)
    m = min(int(n_psg_epochs), int(decoded.size))
    grid[:m] = decoded[:m]
    return grid


def robust_mad_standardize(signal: np.ndarray) -> tuple[np.ndarray, bool]:
    """Per-night channel median centering and 1.4826 * MAD scaling with +-20 clipping."""
    x = np.asarray(signal, np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        return np.zeros(x.size, np.float32), False
    med = float(np.median(x))
    robust_sd = MAD_NORMAL_SCALE * float(np.median(np.abs(x - med)))
    if not np.isfinite(robust_sd) or robust_sd <= 1e-9:
        return np.zeros(x.size, np.float32), False
    scaled = np.clip((x - med) / robust_sd, -CLIP_ABS, CLIP_ABS).astype(np.float32)
    return scaled, True


def allocate_stage_quotas(avail_counts: np.ndarray, quota=STAGE_QUOTA, total: int = MAX_SAMPLED_EPOCHS) -> np.ndarray:
    """Allocate up to 128 epochs evenly across available stages with largest-remainder deficit refill."""
    c = np.asarray(avail_counts, int)
    q = np.minimum(c, np.asarray(quota, int))
    target = min(int(total), int(c.sum()))
    while q.sum() < target:
        rem = target - int(q.sum())
        spare = c - q
        share = rem * spare / spare.sum()
        add = np.minimum(np.floor(share).astype(int), spare)
        left = rem - int(add.sum())
        if left > 0:
            frac = share - np.floor(share)
            order = sorted(range(len(c)), key=lambda k: (-frac[k], k))
            for k in order:
                if left == 0:
                    break
                if add[k] < spare[k]:
                    add[k] += 1
                    left -= 1
        q = q + add
    return q


def select_stratified_epochs(stage_of_usable: np.ndarray, usable_idx: np.ndarray, seed: int) -> np.ndarray:
    """Sample up to 128 non-overlapping usable 30 s epochs stratified by CAISR sleep stage."""
    st = np.asarray(stage_of_usable, int)
    ui = np.asarray(usable_idx, int)
    avail = np.asarray([(st == k).sum() for k in range(len(SLEEP_STAGES))])
    quotas = allocate_stage_quotas(avail)
    rng = np.random.default_rng(seed)
    picked = []
    for k in range(len(SLEEP_STAGES)):
        if quotas[k]:
            picked.append(rng.choice(ui[st == k], size=int(quotas[k]), replace=False))
    return np.sort(np.concatenate(picked)) if picked else np.zeros(0, int)


def build_night_record(
    signals_64hz: list[np.ndarray | None],
    modes: list[int],
    stage_grid: np.ndarray | None,
    n_psg_epochs: int,
    n_full_windows: int,
    night_id: str,
) -> dict:
    """Assemble standardized 4-channel EEG epochs and CAISR stage labels for one recording."""
    present_list, chans = [], []
    for sig in signals_64hz:
        if sig is None:
            present_list.append(False)
            chans.append(None)
            continue
        scaled, ok = robust_mad_standardize(sig)
        present_list.append(ok)
        chans.append(scaled if ok else None)
    present = np.asarray(present_list, bool)
    lens = [c.size // EPOCH_SAMPLES for c in chans if c is not None]
    total_epochs = min([int(n_psg_epochs), int(n_full_windows) * EPOCHS_PER_5MIN_WINDOW] + lens) if lens else 0

    why = "ok"
    if not present.any():
        why = "no_channel"
    elif stage_grid is None:
        why = "no_caisr_stage"

    usable_mask = np.zeros(max(total_epochs, 0), bool)
    if why == "ok" and total_epochs > 0:
        g = np.asarray(stage_grid[:total_epochs], int)
        if g.size < total_epochs:
            g = np.concatenate([g, -np.ones(total_epochs - g.size, int)])
        usable_mask = (g >= 0) & (g <= 4)
        flat = np.ones(total_epochs, bool)
        for c in chans:
            if c is None:
                continue
            ep = c[: total_epochs * EPOCH_SAMPLES].reshape(total_epochs, EPOCH_SAMPLES)
            flat &= ~(ep.std(axis=1) > 1e-6)
        usable_mask &= ~flat

    usable_idx = np.flatnonzero(usable_mask)
    if why == "ok" and usable_idx.size:
        sel = select_stratified_epochs(np.asarray(stage_grid)[usable_idx], usable_idx, night_sampling_seed(night_id))
        sel_stage = np.asarray(stage_grid)[sel].astype(np.int8)
    else:
        sel, sel_stage = np.zeros(0, int), np.zeros(0, np.int8)

    eeg = np.zeros((sel.size, len(EEG_CHANNELS), EPOCH_SAMPLES), np.float16)
    for ci, c in enumerate(chans):
        if c is not None and sel.size:
            ep = c[: total_epochs * EPOCH_SAMPLES].reshape(total_epochs, EPOCH_SAMPLES)
            eeg[:, ci, :] = ep[sel].astype(np.float16)

    usable_night = bool(present.any() and usable_idx.size >= MIN_USABLE_EPOCHS)
    if why == "ok" and not usable_night:
        why = "lt_64_usable"

    return {
        "eeg": eeg,
        "sel_epoch": sel.astype(np.int32),
        "sel_stage": sel_stage,
        "ch_present": present,
        "ch_mode": np.asarray(modes, np.int8),
        "n_usable": np.int64(usable_idx.size),
        "n_sel": np.int64(sel.size),
        "n_full_windows": np.int64(n_full_windows),
        "n_psg_epochs": np.int64(n_psg_epochs),
        "usable_night": np.bool_(usable_night),
        "why": np.asarray(why),
        "schema": np.asarray(CACHE_SCHEMA),
    }


def extract_night_from_edf(data_root: str | Path, site: str, night_id: str) -> tuple[str, dict | None]:
    """Read PSG + CAISR EDF files for one night and return ``(status, night_dict)``."""
    root = Path(data_root)
    psg_path = root / "physiological_data" / site / f"{night_id}.edf"
    caisr_path = root / "algorithmic_annotations" / site / f"{night_id}_caisr_annotations.edf"
    if not psg_path.is_file():
        return "psg_missing", None
    try:
        psg_edf = EdfFile(psg_path)
    except (EdfError, OSError, ValueError):
        return "psg_header_unreadable", None
    n_psg = count_psg_epochs(psg_edf)
    n_full = int(np.floor(psg_edf.nrec * psg_edf.record_s / 300.0 + 1e-6))
    stage_grid = read_caisr_stage_grid(caisr_path, n_psg)
    sigs, modes = [], []
    for ch_name in EEG_CHANNELS:
        try:
            derived = derive_bipolar_channel(psg_edf, ch_name)
        except (EdfError, OSError, ValueError):
            derived = {"mode": "absent"}
        if derived["mode"] == "absent":
            sigs.append(None)
            modes.append(DERIVATION_MODE_CODE["absent"])
            continue
        sigs.append(resample_polyphase(derived["x"], derived["fs"], TARGET_FS))
        modes.append(DERIVATION_MODE_CODE[derived["mode"]])
    return "ok", build_night_record(sigs, modes, stage_grid, n_psg, n_full, night_id)


def load_cached_night(nights_dir: str | Path, night_id: str) -> dict:
    """Load a cached preprocessed night ``.npz`` dictionary."""
    path = Path(nights_dir) / f"{night_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Cached EEG night missing: {path}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
