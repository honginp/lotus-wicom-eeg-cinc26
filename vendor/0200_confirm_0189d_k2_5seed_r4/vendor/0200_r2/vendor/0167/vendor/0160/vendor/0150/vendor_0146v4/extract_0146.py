#!/usr/bin/env python3
"""0146 v4 EXTRACT 1.0.3 (rnd 2026-10-27 UTC+8; = 1.0.2 + locked stage alignment rule ALIGNMENT_RULE.rnd.md + new server
roots; Hongi OK (version 4) 2026-10-27 16:27 UTC+8) — SOF-lite per-stage EEG band-power features, one file per night.

Design: DESIGN.rnd.md (written before this code). CPU only. Reads, per night of the locked split main_loso_v1:
  PSG EDF, human stage EDF (stage_expert), CAISR stage EDF (stage_caisr)  — paths from --*-pattern (team layout).
Reads NO labels / demographics / CI file; the train/val/test role of a night is not used (per-night, no fitting).
Commands:
  probe    header-only inventory (+ optional edfio cross-check) -> one aggregate JSON (counts only)
  extract  per-night features -> <out>/nights/<night>.npz (SERVER ONLY) + <out>/aggregates_0146.json (counts/means)
Guards (rc 2): --out must be a NEW dir inside ALLOWED_OUT_ROOT (never /home/user/Hongyi); TMPDIR must be an existing
dir inside ALLOWED_TMP_ROOT and outside the package and --out; split md5 == locked main_loso_v1 (oofgate); per-site
night counts 815/189/47. Logs and aggregates never contain night ids (checked before writing; refused otherwise).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process (worker count = --workers)

import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt, welch  # noqa: E402

import edf0146 as E  # noqa: E402
import oofgate as og  # noqa: E402

VERSION = "0146 extract 1.0.3"
SCHEMA = "0146_features_v1"
EXP = "0146"
ALLOWED_OUT_ROOT = "/media/user/d/HONGYI/0146_v4"          # NEW server folder (LAUNCH Step -2)
ALLOWED_TMP_ROOT = "/media/user/d/HONGYI/tmp/0146_v4"
FORBIDDEN_ROOTS = ("/home/user/Hongyi",)
SITES = og.SITES
EXPECT_NIGHTS = dict(og.EXPECT_TEST)                        # 815 / 189 / 47 = 1051

# montage = team A6, strict: bipolar label, else active minus contralateral mastoid; no AVG, no substitution
# (lit/pdfs/src/uji5_siren.py:43-66 ALIASES / PARTS, :95-125 derivation_modes / read_montage)
CHANNELS = ("F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1")
CENTRAL = ("C3-M2", "C4-M1")                               # SOF faithful channels (DESIGN §2)
ALIASES = {
    "F3-M2": ("f3-m2", "f3m2", "f3-a2", "f3a2", "f3:m2", "m2:f3", "f3:a2", "a2:f3", "f3/m2", "f3/a2"),
    "F4-M1": ("f4-m1", "f4m1", "f4-a1", "f4a1", "f4:m1", "m1:f4", "f4:a1", "a1:f4", "f4/m1", "f4/a1"),
    "C3-M2": ("c3-m2", "c3m2", "c3-a2", "c3a2", "c3:m2", "m2:c3", "c3:a2", "a2:c3", "c3/m2", "c3/a2"),
    "C4-M1": ("c4-m1", "c4m1", "c4-a1", "c4a1", "c4:m1", "m1:c4", "c4:a1", "a1:c4", "c4/m1", "c4/a1"),
    "O1-M2": ("o1-m2", "o1m2", "o1-a2", "o1a2", "o1:m2", "m2:o1", "o1:a2", "a2:o1", "o1/m2", "o1/a2"),
    "O2-M1": ("o2-m1", "o2m1", "o2-a1", "o2a1", "o2:m1", "m1:o2", "o2:a1", "a1:o2", "o2/m1", "o2/a1"),
}
PARTS = {"F3-M2": ("f3", ("m2", "a2")), "F4-M1": ("f4", ("m1", "a1")), "C3-M2": ("c3", ("m2", "a2")),
         "C4-M1": ("c4", ("m1", "a1")), "O1-M2": ("o1", ("m2", "a2")), "O2-M1": ("o2", ("m1", "a1"))}
MODE_CODE = {"absent": 0, "bipolar": 1, "difference": 2}

STAGES = ("W", "N1", "N2", "N3", "REM")
CODE_TO_IDX = {5: 0, 3: 1, 2: 2, 1: 3, 4: 4}               # uji5_stage.py:49-50 (CAISR / expert codes)
SOURCES = ("human", "caisr")
STAGE_SIGNAL = {"human": "stageexpert", "caisr": "stagecaisr"}   # norm_label of stage_expert / stage_caisr

FS = 128.0                                                 # SOF EEG rate (Haghayegh 2025, Polysomnography)
EPOCH_S = 30
EP = int(FS * EPOCH_S)                                     # 3840 samples
NPERSEG, NOVERLAP, WINDOW = 256, 128, "hamming"            # Welch, Hamming 2 s, 50 % overlap (SOF)
BP_LO, BP_HI, BP_ORDER, NOTCH_Q = 0.5, 60.0, 4, 30.0       # SOF band-pass 0.5-60 Hz + notch
BANDS = (("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0), ("sigma", 12.0, 16.0), ("beta", 16.0, 30.0),
         ("beta_sof", 12.0, 30.0), ("gamma_l", 30.0, 40.0), ("gamma_h", 40.0, 60.0),
         ("total30", 0.5, 30.0), ("total60", 0.5, 60.0))
BI = {b[0]: k for k, b in enumerate(BANDS)}
REL_K5 = ("delta", "theta", "alpha", "sigma", "beta")        # / total30 (team 5-band set, DATA_FORMAT_NOTES)
REL_SOF6 = ("delta", "theta", "alpha", "beta_sof", "gamma_l", "gamma_h")   # / total60 (SOF faithful)
REL_NAMES = tuple("k5_" + b for b in REL_K5) + tuple("sof_" + b for b in REL_SOF6)
PSD_LO, PSD_HI = 0.5, 60.0
# epoch-channel rejection (DESIGN §4; fixed, no fitting)
FLAT_UV, CLIP_FRAC, AMP_UV, OUTLIER_RZ, OUTLIER_MIN_N = 0.5, 0.01, 500.0, 5.0, 10
# stage alignment (ALIGNMENT_RULE.rnd.md, locked before code): stage epoch k = PSG epoch k from the PSG record start;
# annotation-EDF header start date/time ignored; truncate to the shorter; |n_src - n_psg| > LEN_TOL_EP -> source unused.
LEN_TOL_EP = 2
GATE_MAX_FRAC_OUT = 0.05          # probe STOP if > 5 % of readable tracks (site x source) have |delta| > LEN_TOL_EP
GATE_MIN_READABLE = 0.90          # probe STOP if readable stage tracks < 90 % of the site's nights
ALIGN_TOL_S = 1.0                 # diagnostic only (header clock differs > 1 s); never used for alignment
DEFAULT_PATTERNS = {"psg": "physiological_data/{site}/{night}.edf",
                    "human": "human_annotations/{site}/{night}_expert_annotations.edf",
                    "caisr": "algorithmic_annotations/{site}/{night}_caisr_annotations.edf"}


# ------------------------------------------------------------------ guards
def _real(p) -> Path:
    return Path(os.path.realpath(str(p)))


def _inside(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def check_out(out, root=None) -> Path:
    """--out: NEW dir strictly inside ALLOWED_OUT_ROOT (resolved), never under a forbidden root, must not exist."""
    if out is None:
        og.refuse("--out is required")
    root = _real(root or ALLOWED_OUT_ROOT)
    o = Path(out)
    if os.path.lexists(o):
        og.refuse("--out already exists (a NEW output dir is required; nothing is overwritten)")
    ro = _real(o)
    for fr in FORBIDDEN_ROOTS:
        if _inside(ro, _real(fr)):
            og.refuse(f"--out is under {fr} (never written)")
    if ro == root or not _inside(ro, root):
        og.refuse(f"--out must be a new dir inside {root} (refusing any other location)")
    if not ro.parent.is_dir():
        og.refuse("--out parent dir does not exist")
    return ro


def check_tmp(out: Path | None, root=None) -> Path:
    t = os.environ.get("TMPDIR")
    if not t:
        og.refuse("TMPDIR is not set (must be a dir inside ALLOWED_TMP_ROOT)")
    rt, root = _real(t), _real(root or ALLOWED_TMP_ROOT)
    if not rt.is_dir():
        og.refuse("TMPDIR does not exist")
    if not _inside(rt, root):
        og.refuse(f"TMPDIR must be inside {root}")
    if _inside(rt, HERE) or (out is not None and _inside(rt, out)):
        og.refuse("TMPDIR is inside the package or the output dir")
    if _real(tempfile.gettempdir()) != rt:
        og.refuse("TMPDIR is set but python would use another temp dir (not writable?)")
    return rt


def load_nights(split_path) -> list[tuple[str, str]]:
    sp = og.load_split(split_path)                     # locked md5 + schema + person overlap (oofgate 1.2)
    nights = []
    for s in SITES:
        ids = sp["rounds"][s]["test"]
        bad = [i for i in ids if not (i.startswith("sub-") and i[4:9] == s)]
        if bad:
            og.refuse(f"{len(bad)} test ids of round {s} do not carry site {s} (ids withheld)")
        if len(ids) != EXPECT_NIGHTS[s]:
            og.refuse(f"site {s}: {len(ids)} nights != locked {EXPECT_NIGHTS[s]}")
        nights += [(i, s) for i in ids]
    if len({n for n, _ in nights}) != sum(EXPECT_NIGHTS.values()):
        og.refuse("test sets overlap across rounds")
    return sp["md5"], nights


def assert_no_ids(text: str, ids) -> None:
    if og.ID_PATTERN.search(text) or any(i in text for i in ids):
        og.refuse("an aggregate output would contain a night id; not written", 3)


# ------------------------------------------------------------------ signal helpers
def resample_to(x, fs, target):
    """Rational polyphase resampling (anti-aliased FIR) — as neuroai.features.resample_to (lines 339-348)."""
    x = np.asarray(x, dtype=np.float64)
    if abs(float(fs) - float(target)) < 1e-6:
        return x
    r = Fraction(float(target) / float(fs)).limit_denominator(1000)
    return np.asarray(resample_poly(x, r.numerator, r.denominator), dtype=np.float64)


def clip_frac_epochs(clip, fs, offset_samples=0):
    w = int(round(fs * EPOCH_S))
    c = clip[offset_samples:]
    n = c.size // w
    return c[: n * w].reshape(n, w).mean(axis=1) if n else np.zeros(0)


def derive(edf: E.EdfFile, name: str):
    """-> dict(x=µV at native fs, fs, clipfrac per native epoch, mode, units, prefilters) or {'mode': 'absent'}."""
    idx = edf.index
    for a in ALIASES[name]:
        i = idx.get(E.norm_label(a))
        if i is not None and not edf.is_annotation(i):
            x, fs, unit, clip = edf.read(i, want_clip=True)
            return {"mode": "bipolar", "x": x, "fs": fs, "clipfrac": clip_frac_epochs(clip, fs), "units": [unit],
                    "prefilters": [E.parse_prefilter(edf.prefilter[i])]}
    act, refs = PARTS[name]
    ia = idx.get(act)
    ir = next((idx[r] for r in refs if r in idx), None)
    if ia is None or ir is None:
        return {"mode": "absent"}
    xa, fa, ua, ca = edf.read(ia, want_clip=True)
    xr, fr, ur, cr = edf.read(ir, want_clip=True)
    cfa, cfr = clip_frac_epochs(ca, fa), clip_frac_epochs(cr, fr)
    if abs(fa - fr) > 1e-6:
        xr = resample_to(xr, fr, fa)
    if abs(xa.size - xr.size) > max(int(round(fa)), int(0.01 * max(xa.size, xr.size))):   # features._subtract rule
        return {"mode": "absent", "why": "length_mismatch"}
    n = min(xa.size, xr.size)
    m = min(cfa.size, cfr.size)
    return {"mode": "difference", "x": xa[:n] - xr[:n], "fs": fa, "clipfrac": np.maximum(cfa[:m], cfr[:m]),
            "units": [ua, ur], "prefilters": [E.parse_prefilter(edf.prefilter[ia]), E.parse_prefilter(edf.prefilter[ir])]}


def filt128(x, fs, line_freq):
    y = resample_to(x, fs, FS)
    if line_freq and 0 < line_freq < FS / 2:
        b, a = iirnotch(line_freq, NOTCH_Q, fs=FS)
        y = filtfilt(b, a, y)
    sos = butter(BP_ORDER, [BP_LO, BP_HI], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, y)


_F = np.fft.rfftfreq(NPERSEG, 1.0 / FS)
_DF = float(_F[1] - _F[0])
BAND_MASK = np.stack([(_F >= lo) & (_F < hi) for _, lo, hi in BANDS])     # [lo, hi)
PSD_MASK = (_F >= PSD_LO) & (_F < PSD_HI)
PSD_FREQS = _F[PSD_MASK]


def epoch_psd(X):
    """X (n_ep, EP) -> PSD density (n_ep, n_freq) µV²/Hz; Welch Hamming 2 s 50 %."""
    return welch(X, fs=FS, window=WINDOW, nperseg=NPERSEG, noverlap=NOVERLAP, axis=-1)[1]


def band_powers(psd):
    return np.einsum("ef,bf->eb", psd, BAND_MASK.astype(np.float64)) * _DF


# ------------------------------------------------------------------ stages
def stage_step(fs) -> int:
    """decoder decimation step (= neuroai.features.decode_stages): fs > 1/20 Hz -> every round(fs*30)-th sample."""
    return max(1, int(round(fs * 30.0))) if (np.isfinite(fs) and fs > (1.0 / 30.0) * 1.5) else 1


def n_psg_epochs(f) -> int:
    """ALIGNMENT_RULE 2.3: n_psg = floor(nrec x record_duration / 30) of the PSG header."""
    return int(np.floor(f.nrec * f.record_s / EPOCH_S + 1e-6))


def n_stage_epochs(f, i: int) -> int:
    """ALIGNMENT_RULE 2.3: n_src = ceil(n_samples / step) (= length of the decoded track)."""
    n = int(f.nrec) * int(f.nsamp[i])
    return -(-n // stage_step(f.fs[i]))


def len_class(d: int) -> str:
    """ALIGNMENT_RULE 2.6: delta = n_src - n_psg (epochs) -> fixed class."""
    a = abs(int(d))
    if a <= 2:
        return ("eq", "pm1", "pm2")[a]
    side = "short" if d < 0 else "long"
    return f"{side}_3_20" if a <= 20 else (f"{side}_21_120" if a <= 120 else f"{side}_gt120")


def read_stage_track(path: Path, source: str):
    """-> (stage index per 30-s epoch (-1 = not scored), reason). The annotation header start date/time is NOT read
    for alignment (ALIGNMENT_RULE 2.2)."""
    if not path.is_file():
        return None, "missing_file"
    try:
        f = E.EdfFile(path)
        i = f.index.get(STAGE_SIGNAL[source])
        if i is None:
            return None, "no_stage_signal"
        v, fs, _, _ = f.read(i)
    except (E.EdfError, OSError, ValueError):
        return None, "unreadable"
    v = v[:: stage_step(fs)]
    out = np.full(v.shape, -1, dtype=np.int8)
    fin = np.isfinite(v)
    r = np.rint(v[fin]).astype(np.int64)
    dec = np.full(r.shape, -1, dtype=np.int8)
    for code, k in CODE_TO_IDX.items():
        dec[r == code] = k
    out[fin] = dec
    return out, "ok"


def align_to_grid(stage, n_ep):
    """ALIGNMENT_RULE 2.1/2.4: grid epoch j <- stage epoch j (index 0 = PSG record start); truncate to the shorter;
    grid epochs without a stage = -1."""
    g = np.full(n_ep, -1, dtype=np.int8)
    m = min(int(n_ep), int(stage.size))
    g[:m] = stage[:m]
    return g


# ------------------------------------------------------------------ one night
def _robust_keep(v):
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    if not np.isfinite(mad) or mad <= 0:
        return np.ones(v.shape, bool)
    return np.abs(v - med) <= OUTLIER_RZ * mad


def night_features(paths: dict, line_freq: float):
    """Compute everything for one night. Returns (status, reason, arrays dict or None, stats dict)."""
    st = {"chan_mode": {}, "chan_fs": {}, "units": [], "prefilter_limited": {}, "align": {}, "used": {}}
    try:
        psg = E.EdfFile(paths["psg"])
    except FileNotFoundError:
        return "skipped", "psg_missing", None, st
    except (E.EdfError, OSError, ValueError):
        return "skipped", "psg_unreadable", None, st
    if psg.discontinuous:
        return "skipped", "psg_edf_plus_d", None, st
    n_ch = len(CHANNELS)
    NB = len(BANDS)
    per = {}                                           # channel -> (bp, psd, ok) per its own epochs; native x freed
    fs_nat = {}
    rej = collections.Counter()
    for c in CHANNELS:                                 # one channel at a time (peak memory ~1 channel)
        try:
            d = derive(psg, c)
        except (E.EdfError, OSError, ValueError, MemoryError):
            d = {"mode": "absent", "why": "unreadable"}
        st["chan_mode"][c] = d["mode"]
        if d["mode"] == "absent":
            continue
        fs_nat[c] = float(d["fs"])
        st["chan_fs"][c] = float(d["fs"])
        st["units"] += d["units"]
        st["prefilter_limited"][c] = any((p["hp"] is not None and p["hp"] >= 1.0) or (p["lp"] is not None and p["lp"] < 35.0)
                                         for p in d["prefilters"])
        v = filt128(d["x"], d["fs"], line_freq)
        cfn = d["clipfrac"]
        del d
        m = v.size // EP
        if m < 1:
            continue
        X = v[: m * EP].reshape(m, EP)
        fin = np.isfinite(X).all(axis=1)
        Xs = np.where(fin[:, None], X, 0.0)
        del v, X
        p = epoch_psd(Xs)
        b = band_powers(p)
        sd = Xs.std(axis=1)
        amp = np.abs(Xs).max(axis=1)
        del Xs
        cf = np.ones(m)                                # no native samples behind an epoch -> rejected
        k = min(m, cfn.size)
        cf[:k] = cfn[:k]
        ok = fin & (sd >= FLAT_UV) & (cf < CLIP_FRAC) & (amp <= AMP_UV) & (b[:, BI["total60"]] > 0) & np.isfinite(b).all(axis=1)
        rej["nonfinite"] += int((~fin).sum()); rej["flat"] += int((fin & (sd < FLAT_UV)).sum())
        rej["clipped"] += int((cf >= CLIP_FRAC).sum()); rej["amplitude"] += int((amp > AMP_UV).sum())
        per[c] = (b.astype(np.float32), p[:, PSD_MASK].astype(np.float32), ok)
    if not fs_nat:
        return "skipped", "no_eeg_channel", None, st
    if not per:
        return "skipped", "shorter_than_one_epoch", None, st
    n_ep = max(v[0].shape[0] for v in per.values())
    bp = np.full((n_ep, n_ch, NB), np.nan, np.float32)
    psd_all = np.full((n_ep, n_ch, int(PSD_MASK.sum())), np.nan, np.float32)
    valid = np.zeros((n_ep, n_ch), bool)
    for ci, c in enumerate(CHANNELS):
        if c in per:
            b, p, ok = per[c]
            bp[: b.shape[0], ci], psd_all[: b.shape[0], ci], valid[: b.shape[0], ci] = b, p, ok
    del per
    st["rejected_basic"] = dict(rej)
    stages, offs = {}, {}
    n_psg = n_psg_epochs(psg)
    for s in SOURCES:
        trk, why = read_stage_track(paths[s], s)
        st["used"][s] = False
        if trk is None:
            st["align"][s] = why
            stages[s] = None
            continue
        d = int(trk.size) - n_psg
        st["align"][s] = len_class(d)
        if abs(d) > LEN_TOL_EP:                       # ALIGNMENT_RULE 2.4: source unused for this night (counted)
            stages[s] = None
            continue
        stages[s] = align_to_grid(trk, n_ep)
        offs[s] = 0.0                                  # rule offset (index 0 = PSG start)
        st["used"][s] = True
    NS, NR = len(STAGES), len(REL_NAMES)
    shp = (len(SOURCES), NS, n_ch)
    n_valid = np.zeros(shp, np.int32)
    n_scored = np.zeros((len(SOURCES), NS), np.int32)
    rel_mean = np.full(shp + (NR,), np.nan, np.float32)
    rel_sd = np.full(shp + (NR,), np.nan, np.float32)
    logabs_mean = np.full(shp + (NB,), np.nan, np.float32)
    psd_logmean = np.full(shp + (int(PSD_MASK.sum()),), np.nan, np.float32)
    nrem_ta = np.full((len(SOURCES), n_ch), np.nan, np.float32)
    keep = np.zeros((len(SOURCES), n_ep, n_ch), bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.concatenate([bp[..., [BI[b] for b in REL_K5]] / bp[..., [BI["total30"]]],
                              bp[..., [BI[b] for b in REL_SOF6]] / bp[..., [BI["total60"]]]], axis=-1).astype(np.float64)
        logbp = np.log10(bp.astype(np.float64))
    for si, s in enumerate(SOURCES):
        g = stages[s]
        if g is None:
            continue
        for ti in range(NS):
            n_scored[si, ti] = int((g == ti).sum())
            for ci in range(n_ch):
                sel = np.flatnonzero(valid[:, ci] & (g == ti))
                if sel.size >= OUTLIER_MIN_N:
                    sel = sel[_robust_keep(logbp[sel, ci, BI["total60"]])]
                keep[si, sel, ci] = True
                n_valid[si, ti, ci] = sel.size
                if sel.size == 0:
                    continue
                r_ = rel[sel, ci]
                rel_mean[si, ti, ci] = r_.mean(axis=0)
                if sel.size >= 2:
                    rel_sd[si, ti, ci] = r_.std(axis=0, ddof=1)
                logabs_mean[si, ti, ci] = logbp[sel, ci].mean(axis=0)
                psd_logmean[si, ti, ci] = np.log10(psd_all[sel, ci].astype(np.float64).mean(axis=0))
        for ci in range(n_ch):
            nm = keep[si, :, ci] & np.isin(g, (1, 2, 3))
            if nm.any():
                th, al = bp[nm, ci, BI["theta"]].astype(np.float64).mean(), bp[nm, ci, BI["alpha"]].astype(np.float64).mean()
                if th > 0 and al > 0:
                    nrem_ta[si, ci] = np.log10(th / al)
    meta_fs = np.array([fs_nat.get(c, np.nan) for c in CHANNELS], np.float64)
    meta_mode = np.array([MODE_CODE[st["chan_mode"][c]] for c in CHANNELS], np.int8)
    arrays = dict(
        schema=np.array(SCHEMA), version=np.array(VERSION), channels=np.array(CHANNELS), stages=np.array(STAGES),
        sources=np.array(SOURCES), bands=np.array([b[0] for b in BANDS]), band_edges=np.array([[b[1], b[2]] for b in BANDS]),
        rel_names=np.array(REL_NAMES), psd_freqs=PSD_FREQS.astype(np.float32), fs_resampled=np.array(FS),
        line_freq=np.array(float(line_freq or 0.0)),
        bp_abs_epoch=bp, valid_basic=valid, keep=keep,
        stage_human=(stages["human"] if stages["human"] is not None else np.full(n_ep, -2, np.int8)),
        stage_caisr=(stages["caisr"] if stages["caisr"] is not None else np.full(n_ep, -2, np.int8)),
        n_valid=n_valid, n_scored=n_scored, rel_mean=rel_mean, rel_sd=rel_sd, logabs_mean=logabs_mean,
        psd_logmean=psd_logmean, nrem_theta_alpha_log10=nrem_ta, fs_native=meta_fs, derivation_mode=meta_mode,
        prefilter_limited=np.array([bool(st["prefilter_limited"].get(c, False)) for c in CHANNELS]),
        offset_s=np.array([offs.get(s, np.nan) for s in SOURCES], np.float64), n_epochs=np.array(n_ep))
    st["n_ep"] = n_ep
    st["n_valid"] = n_valid
    st["n_scored"] = n_scored
    st["valid_frac_ch"] = valid.mean(axis=0)
    st["rel_mean"] = rel_mean
    st["nrem_ta"] = nrem_ta
    st["nan_counts"] = {k: int(np.isnan(arrays[k]).sum()) for k in ("rel_mean", "rel_sd", "logabs_mean", "psd_logmean",
                                                                   "nrem_theta_alpha_log10")}
    st["sizes"] = {k: int(arrays[k].size) for k in st["nan_counts"]}
    return "written", "ok", arrays, st


def _job(args):
    night, site, paths, line_freq, nights_dir = args
    t0 = time.time()
    try:
        status, reason, arrays, st = night_features(paths, line_freq)
    except MemoryError:
        status, reason, arrays, st = "failed", "MemoryError", None, {}
    except Exception as e:  # noqa: BLE001 — one bad night must not stop the run; type name only (no ids, no paths)
        status, reason, arrays, st = "failed", type(e).__name__, None, {}
    if arrays is not None:
        arrays["night_id"] = np.array(night)
        arrays["site"] = np.array(site)
        final = Path(nights_dir) / f"{night}.npz"
        part = Path(nights_dir) / f"{night}.partial.npz"
        with open(part, "xb") as fh:
            np.savez_compressed(fh, **arrays)
        if final.exists():
            raise SystemExit("per-night file already exists (refusing overwrite)")
        os.replace(part, final)
    return night, site, status, reason, st, time.time() - t0


# ------------------------------------------------------------------ aggregation (no ids, no per-night values)
def _site_block():
    return {"n_nights": 0, "status": collections.Counter(), "reason": collections.Counter(),
            "channel_mode": {c: collections.Counter() for c in CHANNELS}, "fs_native": collections.Counter(),
            "units": collections.Counter(), "prefilter_limited_nights": {c: 0 for c in CHANNELS},
            "stage_align": {s: collections.Counter() for s in SOURCES}, "stage_used": {s: 0 for s in SOURCES},
            "rejected_basic": collections.Counter(),
            "epochs_total": 0, "scored_epochs": {s: [0] * len(STAGES) for s in SOURCES},
            "nights_missing_stage": {s: [0] * len(STAGES) for s in SOURCES},
            "nan_counts": collections.Counter(), "array_sizes": collections.Counter(),
            "_rel": {s: [] for s in SOURCES}, "_ta": {s: [] for s in SOURCES}, "_vf": [], "_sec": []}


def aggregate(results, line_freq):
    S = {s: _site_block() for s in SITES}
    for night, site, status, reason, st, sec in results:
        b = S[site]
        b["n_nights"] += 1
        b["status"][status] += 1
        b["reason"][reason] += 1
        b["_sec"].append(sec)
        for c, m in st.get("chan_mode", {}).items():
            b["channel_mode"][c][m] += 1
        for c, f in st.get("chan_fs", {}).items():
            b["fs_native"][f"{f:g}"] += 1
        for u in st.get("units", []):
            b["units"][u] += 1
        for c, lim in st.get("prefilter_limited", {}).items():
            b["prefilter_limited_nights"][c] += int(lim)
        for s, o in st.get("align", {}).items():
            b["stage_align"][s][o] += 1
        for s, u in st.get("used", {}).items():
            b["stage_used"][s] += int(bool(u))
        b["rejected_basic"].update(st.get("rejected_basic", {}))
        b["nan_counts"].update(st.get("nan_counts", {}))
        b["array_sizes"].update(st.get("sizes", {}))
        if status == "written":
            b["epochs_total"] += int(st["n_ep"])
            b["_vf"].append(st["valid_frac_ch"])
            for si, s in enumerate(SOURCES):
                for ti in range(len(STAGES)):
                    b["scored_epochs"][s][ti] += int(st["n_scored"][si, ti])
                    b["nights_missing_stage"][s][ti] += int(st["n_scored"][si, ti] == 0)
                b["_rel"][s].append(st["rel_mean"][si][:, [CHANNELS.index(c) for c in CENTRAL], :])
                b["_ta"][s].append(st["nrem_ta"][si][[CHANNELS.index(c) for c in CENTRAL]])
    out = {}
    for s, b in S.items():
        o = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in b.items() if not k.startswith("_")}
        o["channel_mode"] = {c: dict(v) for c, v in b["channel_mode"].items()}
        o["stage_align"] = {k: dict(v) for k, v in b["stage_align"].items()}
        o["valid_epoch_fraction_by_channel_mean"] = (dict(zip(CHANNELS, np.nanmean(np.stack(b["_vf"]), axis=0).round(4).tolist()))
                                                    if b["_vf"] else None)
        means = {}
        for src in SOURCES:
            if not b["_rel"][src]:
                continue
            R = np.stack(b["_rel"][src])                        # nights x stages x 2 central x rel
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m = np.nanmean(R, axis=(0, 2))
                    ta = np.nanmean(np.stack(b["_ta"][src]))
            means[src] = {"rel_power_mean_central_by_stage": {STAGES[t]: dict(zip(REL_NAMES, np.round(m[t], 4).tolist()))
                                                              for t in range(len(STAGES))},
                          "nrem_theta_alpha_log10_mean_central": None if not np.isfinite(ta) else round(float(ta), 4),
                          "n_nights": int(R.shape[0])}
        o["site_means"] = means
        o["seconds_per_night_median"] = round(float(np.median(b["_sec"])), 2) if b["_sec"] else None
        out[s] = o
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ------------------------------------------------------------------ commands
def _paths(a, night, site):
    root = Path(a.data_root)
    return {k: root / getattr(a, f"{k}_pattern").format(site=site, night=night) for k in ("psg", "human", "caisr")}


def _run_info():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": __import__("scipy").__version__,
            "code_md5": {f: og.md5_file(HERE / f) for f in ("extract_0146.py", "edf0146.py", "oofgate.py")}}


def cmd_extract(a):
    out = check_out(a.out)
    check_tmp(out)
    if a.workers < 1 or a.workers > 16:
        og.refuse("--workers must be 1..16")
    if not Path(a.data_root).is_dir():
        og.refuse("--data-root not found")
    split_md5, nights = load_nights(a.split)
    ids = [n for n, _ in nights]
    out.mkdir(parents=False, exist_ok=False)
    nd = out / "nights"
    nd.mkdir()
    jobs = [(n, s, _paths(a, n, s), a.line_freq, str(nd)) for n, s in nights]
    print(f"0146 EXTRACT start: {len(jobs)} nights (S0001 {EXPECT_NIGHTS['S0001']}, I0006 {EXPECT_NIGHTS['I0006']}, "
          f"I0002 {EXPECT_NIGHTS['I0002']}), workers {a.workers}, line {a.line_freq} Hz, split {split_md5[:8]}", flush=True)
    t0 = time.time()
    results = []
    if a.workers == 1:
        it = map(_job, jobs)
    else:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(a.workers, maxtasksperchild=25)
        it = pool.imap_unordered(_job, jobs, chunksize=1)
    n_w = n_f = 0
    for k, r in enumerate(it, 1):
        results.append(r)
        n_w += r[2] == "written"
        n_f += r[2] != "written"
        if k == 1 or k % 25 == 0 or k == len(jobs):
            print(f"progress {k}/{len(jobs)} written {n_w} not_written {n_f} elapsed_min {(time.time() - t0) / 60:.1f}", flush=True)
    if a.workers > 1:
        pool.close()
        pool.join()
    agg = {"exp": EXP, "version": VERSION, "schema": SCHEMA, "kind": "aggregates only (counts, NaN counts, per-site means)",
           "split_md5": split_md5, "n_nights": len(jobs), "workers": a.workers, "line_freq": a.line_freq,
           "params": {"fs": FS, "epoch_s": EPOCH_S, "welch": [WINDOW, NPERSEG, NOVERLAP], "bandpass": [BP_LO, BP_HI, BP_ORDER],
                      "notch_q": NOTCH_Q, "bands": BANDS, "rel_names": REL_NAMES, "channels": CHANNELS,
                      "reject": {"flat_uv": FLAT_UV, "clip_frac": CLIP_FRAC, "amp_uv": AMP_UV, "outlier_rz": OUTLIER_RZ,
                                 "outlier_min_n": OUTLIER_MIN_N}, "patterns": {k: getattr(a, f"{k}_pattern") for k in ("psg", "human", "caisr")}},
           "by_site": aggregate(results, a.line_freq), "minutes": round((time.time() - t0) / 60, 2), "run": _run_info()}
    txt = json.dumps(_clean(agg), indent=1)
    assert_no_ids(txt, ids)
    with open(out / "aggregates_0146.json", "x") as fh:
        fh.write(txt)
    with open(out / "index_SERVER_ONLY.csv", "x", newline="") as fh:     # record-level: stays on the server
        w = csv.writer(fh)
        w.writerow(["night_id", "site", "status", "reason"])
        for n, s, status, reason, _, _ in sorted(results):
            w.writerow([n, s, status, reason])
    tot = {s: agg["by_site"][s]["status"] for s in SITES}
    print("0146 EXTRACT done: " + "; ".join(f"{s} {dict(v)}" for s, v in tot.items())
          + f" | minutes {agg['minutes']} | aggregates_0146.json md5 {og.md5_file(out / 'aggregates_0146.json')} (aggregates only)", flush=True)
    n_bad = sum(r[2] != "written" for r in results)
    if n_bad > a.max_not_written:
        print(f"0146 EXTRACT WARNING: {n_bad} nights not written > --max-not-written {a.max_not_written} -> rc 4", flush=True)
        return 4
    return 0


def cmd_probe(a):
    """Header-only inventory: file presence, EDF+D, derivation modes, native fs, units, prefilters, stage length delta
    classes + the ALIGNMENT_RULE 2.5 gate (rc 5 = STOP, JSON still written)."""
    outj = Path(a.out_json)
    if os.path.lexists(outj):
        og.refuse("--out-json already exists")
    ro = _real(outj)
    root = _real(ALLOWED_OUT_ROOT)
    if not _inside(ro, root) or ro == root or any(_inside(ro, _real(f)) for f in FORBIDDEN_ROOTS):
        og.refuse(f"--out-json must be inside {root}")
    check_tmp(None)
    split_md5, nights = load_nights(a.split)
    ids = [n for n, _ in nights]
    S = {s: {"n": 0, "psg_missing": 0, "human_missing": 0, "caisr_missing": 0, "psg_unreadable": 0, "edf_plus_d": 0,
             "no_eeg_channel": 0, "channel_mode": {c: collections.Counter() for c in CHANNELS}, "fs_native": collections.Counter(),
             "units": collections.Counter(), "prefilter": collections.Counter(), "notch": collections.Counter(),
             "stage_len_class": {k: collections.Counter() for k in SOURCES}, "start_header_diag_not_used": {k: collections.Counter() for k in SOURCES},
             "duration_h": [], "_absd": {k: [] for k in SOURCES}} for s in SITES}
    for n, s in nights:
        b = S[s]
        b["n"] += 1
        p = _paths(a, n, s)
        b["human_missing"] += not p["human"].is_file()
        b["caisr_missing"] += not p["caisr"].is_file()
        if not p["psg"].is_file():
            b["psg_missing"] += 1
            continue
        try:
            f = E.EdfFile(p["psg"])
        except (E.EdfError, OSError, ValueError):
            b["psg_unreadable"] += 1
            continue
        b["edf_plus_d"] += f.discontinuous
        b["duration_h"].append(f.nrec * f.record_s / 3600)
        anyc = False
        for c in CHANNELS:
            mode, used = "absent", []
            for al in ALIASES[c]:
                i = f.index.get(E.norm_label(al))
                if i is not None:
                    mode, used = "bipolar", [i]
                    break
            if mode == "absent":
                act, refs = PARTS[c]
                ia, ir = f.index.get(act), next((f.index[r] for r in refs if r in f.index), None)
                if ia is not None and ir is not None:
                    mode, used = "difference", [ia, ir]
            b["channel_mode"][c][mode] += 1
            anyc |= mode != "absent"
            for i in used:
                b["fs_native"][f"{f.fs[i]:g}"] += 1
                b["units"][E.to_microvolt(np.zeros(1), f.physdim[i])[1]] += 1
                pf = E.parse_prefilter(f.prefilter[i])
                lim = (pf["hp"] is not None and pf["hp"] >= 1.0) or (pf["lp"] is not None and pf["lp"] < 35.0)
                b["prefilter"]["limited(hp>=1 or lp<35)" if lim else "ok_or_unknown"] += 1
                b["notch"][f"{pf['notch']:g}" if pf["notch"] is not None else "none"] += 1
        b["no_eeg_channel"] += not anyc
        n_psg = n_psg_epochs(f)
        for src in SOURCES:
            if not p[src].is_file():
                b["stage_len_class"][src]["missing_file"] += 1
                continue
            try:
                g = E.EdfFile(p[src])
                i = g.index.get(STAGE_SIGNAL[src])
                if i is None:
                    b["stage_len_class"][src]["no_stage_signal"] += 1
                    continue
                d = n_stage_epochs(g, i) - n_psg
                b["stage_len_class"][src][len_class(d)] += 1
                b["_absd"][src].append(abs(d))
                hd = ("unknown" if f.start is None or g.start is None else
                      "clock_within_1s" if abs((g.start - f.start).total_seconds()) <= ALIGN_TOL_S else "clock_differs_gt1s")
                b["start_header_diag_not_used"][src][hd] += 1
            except (E.EdfError, OSError, ValueError):
                b["stage_len_class"][src]["unreadable"] += 1
    cross = {"status": "not_requested"}
    if a.crosscheck_n > 0:
        try:
            import edfio  # noqa: F401
        except ImportError:
            cross = {"status": "skipped_edfio_not_importable"}
        else:
            cross = crosscheck_edfio(a, [x for x in nights if _paths(a, *x)["psg"].is_file()][: a.crosscheck_n])
    res = {"exp": EXP, "version": VERSION, "kind": "probe aggregates only (header counts)", "split_md5": split_md5,
           "by_site": {}, "edfio_crosscheck": cross, "run": _run_info()}
    gate = []
    for s, b in S.items():
        d = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in b.items() if k not in ("duration_h", "_absd")}
        d["channel_mode"] = {c: dict(v) for c, v in b["channel_mode"].items()}
        d["stage_len_class"] = {k: dict(v) for k, v in b["stage_len_class"].items()}
        d["start_header_diag_not_used"] = {k: dict(v) for k, v in b["start_header_diag_not_used"].items()}
        d["stage_len_summary"] = {}
        for src in SOURCES:
            ad = np.asarray(b["_absd"][src], dtype=np.float64)
            nr = int(ad.size)
            fo = float((ad > LEN_TOL_EP).mean()) if nr else None
            med = float(np.median(ad)) if nr else None
            d["stage_len_summary"][src] = {"n_readable": nr, "frac_readable": round(nr / b["n"], 4) if b["n"] else None,
                                           "n_outside_tol": int((ad > LEN_TOL_EP).sum()),
                                           "frac_outside_tol": None if fo is None else round(fo, 4),
                                           "median_abs_delta_ep": med}
            if not b["n"] or nr / b["n"] < GATE_MIN_READABLE:
                gate.append(f"{s}/{src}: readable stage tracks {nr}/{b['n']} < {GATE_MIN_READABLE:.0%}")
            if nr and fo > GATE_MAX_FRAC_OUT:
                gate.append(f"{s}/{src}: {fo:.1%} of tracks have |delta| > {LEN_TOL_EP} epochs (> {GATE_MAX_FRAC_OUT:.0%})")
            if nr and med > LEN_TOL_EP:
                gate.append(f"{s}/{src}: median |delta| {med:g} > {LEN_TOL_EP} epochs")
        d["duration_h_median"] = round(float(np.median(b["duration_h"])), 2) if b["duration_h"] else None
        res["by_site"][s] = d
    res["align_gate"] = {"rule": "ALIGNMENT_RULE.rnd.md 2.5", "len_tol_ep": LEN_TOL_EP, "max_frac_outside_tol": GATE_MAX_FRAC_OUT,
                         "min_frac_readable": GATE_MIN_READABLE, "status": "STOP" if gate else "PASS", "reasons": gate}
    txt = json.dumps(_clean(res), indent=1)
    assert_no_ids(txt, ids)
    with open(outj, "x") as fh:
        fh.write(txt)
    for s in SITES:
        d = res["by_site"][s]
        print(f"0146 PROBE {s}: n {d['n']} psg_missing {d['psg_missing']} human_missing {d['human_missing']} caisr_missing "
              f"{d['caisr_missing']} unreadable {d['psg_unreadable']} edf+D {d['edf_plus_d']} no_eeg {d['no_eeg_channel']} "
              f"fs {d['fs_native']} notch {d['notch']} prefilter {d['prefilter']} len_classes {d['stage_len_class']} "
              f"len_summary {d['stage_len_summary']} start_header_diag_not_used {d['start_header_diag_not_used']}", flush=True)
    print(f"0146 PROBE edfio cross-check: {cross} | probe JSON md5 {og.md5_file(outj)} (aggregates only)", flush=True)
    print(f"0146 PROBE ALIGN GATE {res['align_gate']['status']}: {gate if gate else 'all site x source within ALIGNMENT_RULE 2.5'}", flush=True)
    return 5 if gate else 0


def crosscheck_edfio(a, sample):
    """Our reader vs edfio on the raw physical values of every A6 constituent signal (first N readable nights)."""
    import edfio
    worst, n_sig = 0.0, 0
    for n, s in sample:
        p = _paths(a, n, s)["psg"]
        f = E.EdfFile(p)
        ed = edfio.read_edf(str(p))
        byl = {E.norm_label(str(sg.label)): sg for sg in ed.signals}
        for c in CHANNELS:
            names = [E.norm_label(x) for x in ALIASES[c]] + [PARTS[c][0], *PARTS[c][1]]
            for nm in names:
                if nm in f.index and nm in byl:
                    ours = f.read(f.index[nm])[0]
                    theirs, _ = E.to_microvolt(np.asarray(byl[nm].data, np.float64), f.physdim[f.index[nm]])
                    m = min(ours.size, theirs.size)
                    worst = max(worst, float(np.max(np.abs(ours[:m] - theirs[:m]))) if m else 0.0)
                    n_sig += 1
    return {"status": "done", "n_nights": len(sample), "n_signals": n_sig, "max_abs_diff_uv": worst,
            "agree": bool(worst < 1e-6 and n_sig > 0)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="extract_0146.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "extract"):
        p = sub.add_parser(name)
        p.add_argument("--data-root", required=True)
        p.add_argument("--split", required=True)
        for k, v in DEFAULT_PATTERNS.items():
            p.add_argument(f"--{k}-pattern", default=v)
        if name == "probe":
            p.add_argument("--out-json", required=True)
            p.add_argument("--crosscheck-n", type=int, default=3)
        else:
            p.add_argument("--out", required=True)
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--line-freq", type=float, required=True)
            p.add_argument("--max-not-written", type=int, default=60)
    a = ap.parse_args(argv)
    for k in ("psg", "human", "caisr"):
        pat = getattr(a, f"{k}_pattern")
        if "{night}" not in pat or ".." in pat or pat.startswith("/"):
            og.refuse(f"--{k}-pattern must be relative, contain {{night}} and no '..'")
    return cmd_probe(a) if a.cmd == "probe" else cmd_extract(a)


if __name__ == "__main__":
    raise SystemExit(main())
