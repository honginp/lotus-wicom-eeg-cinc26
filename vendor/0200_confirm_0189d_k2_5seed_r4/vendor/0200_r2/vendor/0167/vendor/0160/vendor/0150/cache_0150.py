"""0150 EEG cache 1.0.0 (rnd 2026-10-27 UTC+8): 64-Hz, 128 stage-stratified 30-s epochs per night (DESIGN 3.5).

Per night (server only, write-once <workdir>/nights/<night>.npz):
  * derivations C3-M2, C4-M1, O1-M2, O2-M1 via the locked 0146_v4 reader (bipolar label, else active - contralateral
    mastoid; byte copy in vendor_0146v4/, md5 pinned), resample_poly to 64 Hz (no other filter: UNSPECIFIED by 480);
  * robust per-channel scaling over the whole night: (x - median) / (1.4826 MAD), clipped to +-20; a missing or flat
    (MAD = 0) derivation is zeros and flagged absent;
  * CAISR stages aligned by the 0146_v4 rule (index 0 = PSG start, |len diff| <= 2 epochs else unavailable);
  * usable epoch = inside the full 300-s windows (j < 10 n_full, so B-SFM shares the same epochs), CAISR-scored, finite,
    non-flat on >= 1 present derivation;
  * selection: equal quota W/N1/N2/N3/REM = 26/26/26/25/25, deficits refilled proportionally to the remaining
    availability (largest remainder), deterministic per-night seed (md5 of the night id); <= 128 if fewer are usable;
  * usable night = >= 64 usable epochs and >= 1 present derivation (else rB := rA downstream).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core0150 as c50  # noqa: E402
import oofgate as og  # noqa: E402

VERSION = "0150 cache 1.0.0"
SCHEMA = "0150_eeg_v1"
VENDOR0146 = HERE / "vendor_0146v4"
PATTERNS = {"psg": "physiological_data/{site}/{night}.edf",
            "caisr": "algorithmic_annotations/{site}/{night}_caisr_annotations.edf"}
NIGHT_KEYS = ("eeg", "sel_epoch", "sel_stage", "ch_present", "ch_mode", "n_usable", "n_sel", "n_full_windows",
              "n_psg_epochs", "usable_night", "why", "schema")


def import_0146():
    for f, m in c50.BYTE_COPIES.items():
        if f.startswith("vendor_0146v4/") and og.md5_file(HERE / f) != m:
            og.refuse(f"{f} md5 changed")
    if str(VENDOR0146) not in sys.path:
        sys.path.append(str(VENDOR0146))
    import edf0146  # noqa: F401
    import extract_0146 as x46
    assert x46.LEN_TOL_EP == 2 and tuple(x46.CODE_TO_IDX.values()) == (0, 1, 2, 3, 4)
    return x46


def night_paths(data_root, site, night):
    return {k: Path(data_root) / v.format(site=site, night=night) for k, v in PATTERNS.items()}


# ------------------------------------------------------------------ signal processing
def robust_scale(x):
    """-> (float32 scaled signal, present). 1.4826 MAD over the whole night; clip +-20."""
    x = np.asarray(x, np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        return np.zeros(x.size, np.float32), False
    med = float(np.median(x))
    sd = c50.MAD_K * float(np.median(np.abs(x - med)))
    if not np.isfinite(sd) or sd <= 1e-9:
        return np.zeros(x.size, np.float32), False
    return np.clip((x - med) / sd, -c50.CLIP, c50.CLIP).astype(np.float32), True


def allocate(avail, quota=c50.STAGE_QUOTA, total=c50.N_SEL):
    """Equal quota, deficits refilled proportionally to the remaining availability (largest remainder; ties -> lower
    stage index). Returns per-stage counts (sum = min(total, sum(avail)))."""
    c = np.asarray(avail, int)
    q = np.minimum(c, np.asarray(quota, int))
    target = min(int(total), int(c.sum()))
    while q.sum() < target:
        R = target - int(q.sum())
        spare = c - q
        share = R * spare / spare.sum()
        add = np.minimum(np.floor(share).astype(int), spare)
        left = R - int(add.sum())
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


def select_epochs(stage_of_usable: np.ndarray, usable_idx: np.ndarray, seed: int) -> np.ndarray:
    """Stage-stratified selection over the usable epochs -> sorted epoch indices."""
    st = np.asarray(stage_of_usable, int)
    ui = np.asarray(usable_idx, int)
    avail = np.asarray([(st == k).sum() for k in range(5)])
    q = allocate(avail)
    rng = np.random.default_rng(seed)
    pick = []
    for k in range(5):
        if q[k]:
            pick.append(rng.choice(ui[st == k], size=int(q[k]), replace=False))
    return np.sort(np.concatenate(pick)) if pick else np.zeros(0, int)


def build_night(sigs64, modes, grid, n_psg: int, n_full: int, night_id: str) -> dict:
    """sigs64: list of 4 arrays (64 Hz, physical units) or None; grid: stage index per PSG epoch (-1 none) or None."""
    present, chans = [], []
    for x in sigs64:
        if x is None:
            present.append(False)
            chans.append(None)
            continue
        xs, ok = robust_scale(x)
        present.append(ok)
        chans.append(xs if ok else None)
    present = np.asarray(present, bool)
    lens = [c.size // c50.EPOCH_LEN for c in chans if c is not None]
    T = min([int(n_psg), int(n_full) * c50.EPOCHS_PER_WINDOW] + lens) if lens else 0
    why = "ok"
    if not present.any():
        why = "no_channel"
    elif grid is None:
        why = "no_caisr_stage"
    usable = np.zeros(max(T, 0), bool)
    if why == "ok" and T > 0:
        g = np.asarray(grid[:T], int)
        if g.size < T:
            g = np.concatenate([g, -np.ones(T - g.size, int)])
        usable = (g >= 0) & (g <= 4)
        flat = np.ones(T, bool)
        for c in chans:
            if c is None:
                continue
            ep = c[: T * c50.EPOCH_LEN].reshape(T, c50.EPOCH_LEN)
            flat &= ~(ep.std(axis=1) > 1e-6)
        usable &= ~flat
    ui = np.flatnonzero(usable)
    if why == "ok" and ui.size:
        sel = select_epochs(np.asarray(grid)[ui], ui, c50.night_seed(night_id))
        stg = np.asarray(grid)[sel].astype(np.int8)
    else:
        sel, stg = np.zeros(0, int), np.zeros(0, np.int8)
    eeg = np.zeros((sel.size, len(c50.CHANNELS), c50.EPOCH_LEN), np.float16)
    for ci, c in enumerate(chans):
        if c is not None and sel.size:
            ep = c[: T * c50.EPOCH_LEN].reshape(T, c50.EPOCH_LEN)
            eeg[:, ci, :] = ep[sel].astype(np.float16)
    usable_night = bool(present.any() and ui.size >= c50.MIN_USABLE)
    if why == "ok" and not usable_night:
        why = "lt_64_usable"
    return {"eeg": eeg, "sel_epoch": sel.astype(np.int32), "sel_stage": stg, "ch_present": present,
            "ch_mode": np.asarray(modes, np.int8), "n_usable": np.int64(ui.size), "n_sel": np.int64(sel.size),
            "n_full_windows": np.int64(n_full), "n_psg_epochs": np.int64(n_psg), "usable_night": np.bool_(usable_night),
            "why": np.asarray(why), "schema": np.asarray(SCHEMA)}


def caisr_grid(x46, path, n_psg):
    trk, why = x46.read_stage_track(path, "caisr")
    if trk is None:
        return None, str(why)
    d = int(trk.size) - int(n_psg)
    if abs(d) > x46.LEN_TOL_EP:
        return None, x46.len_class(d)
    return x46.align_to_grid(trk, n_psg), x46.len_class(d)


def process_night(x46, data_root, site, night):
    import edf0146 as E
    p = night_paths(data_root, site, night)
    if not p["psg"].is_file():
        return "psg_missing", None
    try:
        f = E.EdfFile(p["psg"])
    except (E.EdfError, OSError, ValueError):
        return "psg_header_unreadable", None
    n_psg = x46.n_psg_epochs(f)
    n_full = int(np.floor(f.nrec * f.record_s / 300.0 + 1e-6))
    grid, _ = caisr_grid(x46, p["caisr"], n_psg)
    sigs, modes = [], []
    for name in c50.CHANNELS:
        try:
            d = x46.derive(f, name)
        except (E.EdfError, OSError, ValueError):
            d = {"mode": "absent"}
        if d["mode"] == "absent":
            sigs.append(None)
            modes.append(x46.MODE_CODE["absent"])
            continue
        sigs.append(x46.resample_to(d["x"], d["fs"], c50.FS))
        modes.append(x46.MODE_CODE[d["mode"]])
    return "ok", build_night(sigs, modes, grid, n_psg, n_full, night)


def night_file_ok(p: Path) -> bool:
    try:
        with np.load(p, allow_pickle=False) as z:
            return set(NIGHT_KEYS) <= set(z.files) and str(z["schema"]) == SCHEMA
    except Exception:  # noqa: BLE001
        return False


def load_night(nights_dir, night) -> dict:
    p = Path(nights_dir) / f"{night}.npz"
    if not p.is_file():
        og.refuse("EEG cache night missing (run `cache` for every split night first)", 6)
    with np.load(p, allow_pickle=False) as z:
        if str(z["schema"]) != SCHEMA:
            og.refuse("EEG cache schema mismatch")
        return {k: z[k] for k in z.files}
