"""0150 synthetic world 1.0.0 (rnd 2026-10-27 UTC+8): SYNTHETIC EEG nights only (box selftest). DESIGN 8.

4 derivations at 64 Hz with a stage-dependent spectrum (W alpha 10 Hz, N2 spindles 13 Hz, N3 delta 1 Hz, REM theta 6 Hz),
a planted CI signal (CI+ : weaker spindles, stronger delta-band slowing) and a planted site offset (per-site gain and a
site-specific 25 Hz component). Special nights per site: k = 0 all derivations missing (unusable), k = 1 no CAISR stages
(unusable), k = 2 O2-M1 missing, k = 3 only ~70 scored epochs (usable, < 128 selected). Night ids / labels / ages / sites come
from the synthetic 0149 world so B-SFM and O1 line up with the same synthetic nights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_0150 as cch  # noqa: E402
import core0150 as c50  # noqa: E402

FS = c50.FS
STAGE_RHYTHM = {0: (10.0, 1.2), 1: (7.0, 0.6), 2: (13.0, 1.0), 3: (1.0, 2.5), 4: (6.0, 0.9)}
SITE_GAIN = {"S0001": 1.0, "I0006": 1.6, "I0002": 0.7}
SITE_LINE = {"S0001": 0.0, "I0006": 0.8, "I0002": 0.3}


def hypnogram(rng, n_ep):
    g = np.empty(n_ep, np.int8)
    k = 0
    while k < n_ep:
        st = rng.choice(5, p=[0.2, 0.1, 0.4, 0.15, 0.15])
        L = int(rng.integers(4, 20))
        g[k:k + L] = st
        k += L
    g[rng.random(n_ep) < 0.02] = -1
    return g


def eeg_signals(rng, grid, y, site, noise=False):
    n_ep = len(grid)
    L = c50.EPOCH_LEN
    t = np.arange(L) / FS
    out = []
    for ch in range(4):
        x = rng.normal(0, 4.0, n_ep * L)
        if not noise:
            for j, st in enumerate(grid):
                f0, a = STAGE_RHYTHM[int(st) if st >= 0 else 0]
                if st == 2:
                    a *= 0.35 if y else 1.0
                if st == 3 and y:
                    a *= 1.6
                seg = 25.0 * a * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 6.3)) * (1.0 + 0.2 * ch)
                seg += 15.0 * SITE_LINE[site] * np.sin(2 * np.pi * 25.0 * t)
                x[j * L:(j + 1) * L] += seg
            x *= SITE_GAIN[site]
        out.append(x)
    return out


def build_cache(world, cache_dir, seed=0, noise_site=None, n_epochs_long=150, n_epochs_short=80):
    """Write <cache_dir>/nights/<id>.npz for every night of the synthetic 0149 world via cache_0150.build_night."""
    nd = Path(cache_dir) / "nights"
    nd.mkdir(parents=True, exist_ok=False)
    site = np.asarray(world["site"])
    for i, nid in enumerate(world["ids"]):
        s = str(site[i])
        k = i - int(np.flatnonzero(site == s)[0])
        rng = np.random.default_rng([seed, i])
        with np.load(Path(world["nights_dir"]) / f"{nid}.npz", allow_pickle=False) as z:
            n_full = int(z["n_full_windows"])
            n_psg = int(z["n_psg_epochs"])
        n_ep = n_epochs_long if k % 4 == 0 else n_epochs_short
        grid = hypnogram(rng, n_ep)
        if k == 3:
            grid[70:] = -1
        sigs = eeg_signals(rng, grid, int(world["y_true"][i]), s, noise=(noise_site == s))
        modes = [1, 1, 1, 1]
        if k == 0:
            sigs, modes = [None] * 4, [0] * 4
        if k == 2:
            sigs[3], modes[3] = None, 0
        g = None if k == 1 else grid
        arr = cch.build_night(sigs, modes, g, n_psg, n_full, nid)
        with open(nd / f"{nid}.npz", "xb") as fh:
            np.savez_compressed(fh, **arr)
    return nd


def write_edf_tiny(root: Path, site: str, night: str, *, mode: str, minutes: float = 40.0, caisr=True, seed=0):
    """Tiny EDF night for the cache end-to-end test. mode 'bipolar' (4 bipolar labels, 128 Hz) or 'referential'
    (C3 C4 O1 + M1 M2 at 256 Hz; O2 absent)."""
    from edfio import Edf, EdfSignal
    rng = np.random.default_rng(seed)
    dur = int(minutes * 60)
    n_ep = dur // 30
    grid = hypnogram(rng, n_ep)
    grid[grid < 0] = 0
    sigs = []
    if mode == "bipolar":
        fs = 128
        t = np.arange(dur * fs) / fs
        for lab in ("C3-M2", "C4-M1", "O1-M2", "O2-M1"):
            x = 40 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6)) + rng.normal(0, 8, t.size)
            sigs.append(EdfSignal(x, sampling_frequency=fs, label=lab, physical_range=(-500, 500)))
    else:
        fs = 256
        t = np.arange(dur * fs) / fs
        for lab in ("C3", "C4", "O1", "M1", "M2"):
            x = 30 * np.sin(2 * np.pi * (2 + len(lab)) * t + rng.uniform(0, 6)) + rng.normal(0, 6, t.size)
            sigs.append(EdfSignal(x, sampling_frequency=fs, label=lab, physical_range=(-500, 500)))
    sigs.append(EdfSignal(rng.normal(0, 5, dur * 32), sampling_frequency=32, label="ECG", physical_range=(-500, 500)))
    p = root / "physiological_data" / site
    p.mkdir(parents=True, exist_ok=True)
    Edf(sigs, data_record_duration=30).write(p / f"{night}.edf")
    if caisr:
        codes = np.asarray([5, 3, 2, 1, 4])
        v = np.repeat(codes[grid], 30).astype(float)
        d = root / "algorithmic_annotations" / site
        d.mkdir(parents=True, exist_ok=True)
        Edf([EdfSignal(v, sampling_frequency=1, label="stage_caisr", physical_range=(0, 9))],
            data_record_duration=30).write(d / f"{night}_caisr_annotations.edf")
    return n_ep
