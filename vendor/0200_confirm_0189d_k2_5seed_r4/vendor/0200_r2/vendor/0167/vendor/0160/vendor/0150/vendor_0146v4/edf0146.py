"""edf0146 1.0.0 (rnd 2026-10-23 UTC+8): minimal pure-numpy EDF / EDF+C reader for 0146 (no edfio / pyedflib needed).

Format: EDF spec (Kemp et al. 1992) + EDF+ (Kemp & Olivan 2003): 256-byte main header, ns x 256-byte signal headers,
data records of little-endian int16; physical = pmin + (digital - dmin) * (pmax - pmin) / (dmax - dmin).
Field offsets follow the spec and the team's earlier readers (code/paperC_scan/rnd_scan.py hdr();
exp/0135_reliability_killtest/code/derive_ahi.py read_edf_builtin, lines 67-94).
Additions: start datetime, prefilter parsing, EDF+D (discontinuous) detection, memory-mapped per-signal reads, the
digital clip mask per sample, unit -> µV (same rule as papers/repro/neuroai/features.py to_microvolt, lines 305-313).
Nothing here prints file names or ids.
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import numpy as np

VERSION = "edf0146 1.0.0"


class EdfError(Exception):
    pass


def norm_label(name: str) -> str:
    """= uji5_stage.norm_label (external/code_mirror/uji5_stage.py:80-85)."""
    text = str(name).strip().lower().replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("_", "").replace(" ", "")
    if text.startswith("eeg"):
        text = text[3:]
    return text.lstrip("-:/")


def to_microvolt(values: np.ndarray, unit: str) -> tuple[np.ndarray, str]:
    """= neuroai.features.to_microvolt; returns (values, unit_class) with unit_class in uv/mv/v/assumed_uv."""
    t = str(unit or "").strip().lower().replace("\u00b5", "u").replace("\u03bc", "u").replace(" ", "")
    if t in {"mv", "millivolt", "millivolts"}:
        return values * 1e3, "mv"
    if t in {"v", "volt", "volts"}:
        return values * 1e6, "v"
    if t in {"uv", "microvolt", "microvolts"}:
        return values, "uv"
    return values, "assumed_uv"


_NUM = r"([0-9]*\.?[0-9]+)"


def parse_prefilter(text: str) -> dict:
    """'HP:0.3Hz LP:70Hz N:60Hz' -> {'hp': 0.3, 'lp': 70.0, 'notch': 60.0}; missing -> None."""
    t = str(text or "").upper().replace(",", ".")
    out = {}
    for key, pat in (("hp", r"HP\s*:?\s*" + _NUM), ("lp", r"LP\s*:?\s*" + _NUM), ("notch", r"(?:N|NOTCH)\s*:?\s*" + _NUM)):
        m = re.search(pat, t)
        out[key] = float(m.group(1)) if m else None
    return out


def _parse_start(date: str, time: str):
    try:
        d, mo, y = (int(x) for x in date.strip().split("."))
        h, mi, s = (int(x) for x in time.strip().split("."))
        y += 1900 if y >= 85 else 2000
        return _dt.datetime(y, mo, d, h, mi, s)
    except (ValueError, TypeError):
        return None


class EdfFile:
    """Header parsed at init; signal bodies read on demand through a read-only memmap."""

    def __init__(self, path):
        self.path = Path(path)
        size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            h = f.read(256)
            if len(h) < 256:
                raise EdfError("short header")
            try:
                self.header_bytes = int(h[184:192])
                nrec = int(h[236:244])
                self.record_s = float(h[244:252])
                ns = int(h[252:256])
            except ValueError as e:
                raise EdfError(f"bad main header ({type(e).__name__})") from None
            self.reserved = h[192:236].decode("latin1").strip()
            self.start = _parse_start(h[168:176].decode("latin1"), h[176:184].decode("latin1"))
            s = f.read(ns * 256)
        if ns < 1 or len(s) < ns * 256 or self.header_bytes != 256 + ns * 256 or self.record_s <= 0:
            raise EdfError("bad signal header block")
        g = lambda off, w, i: s[ns * off + i * w: ns * off + (i + 1) * w].decode("latin1").strip()  # noqa: E731
        self.ns = ns
        self.labels = [s[i * 16:(i + 1) * 16].decode("latin1").strip() for i in range(ns)]
        try:
            self.physdim = [g(96, 8, i) for i in range(ns)]
            self.pmin = np.array([float(g(104, 8, i)) for i in range(ns)])
            self.pmax = np.array([float(g(112, 8, i)) for i in range(ns)])
            self.dmin = np.array([float(g(120, 8, i)) for i in range(ns)])
            self.dmax = np.array([float(g(128, 8, i)) for i in range(ns)])
            self.prefilter = [g(136, 80, i) for i in range(ns)]
            self.nsamp = [int(g(216, 8, i)) for i in range(ns)]
        except ValueError as e:
            raise EdfError(f"bad signal header field ({type(e).__name__})") from None
        self.rec_len = int(sum(self.nsamp))
        n_full = (size - self.header_bytes) // (2 * self.rec_len)
        self.nrec = n_full if (nrec < 0 or nrec > n_full) else nrec
        self.truncated = nrec > n_full
        if self.nrec < 1:
            raise EdfError("no complete data record")
        self.discontinuous = self.reserved.upper().startswith("EDF+D")
        self.fs = [n / self.record_s for n in self.nsamp]
        self.index = {}
        for i, lb in enumerate(self.labels):
            self.index.setdefault(norm_label(lb), i)

    def is_annotation(self, i: int) -> bool:
        return self.labels[i].lower().startswith("edf annotations")

    def read(self, i: int, want_clip: bool = False):
        """Physical values (float64) of signal i, its fs, unit class, and optionally the digital clip mask."""
        if self.discontinuous:
            raise EdfError("EDF+D (discontinuous) not supported")
        mm = np.memmap(self.path, dtype="<i2", mode="r", offset=self.header_bytes, shape=(self.nrec, self.rec_len))
        off = int(sum(self.nsamp[:i]))
        dig = np.array(mm[:, off: off + self.nsamp[i]]).reshape(-1)
        del mm
        dd = self.dmax[i] - self.dmin[i]
        sc = (self.pmax[i] - self.pmin[i]) / dd if dd != 0 else 1.0
        phys = self.pmin[i] + (dig.astype(np.float64) - self.dmin[i]) * sc
        phys, unit = to_microvolt(phys, self.physdim[i])
        clip = ((dig <= self.dmin[i]) | (dig >= self.dmax[i])) if want_clip else None
        return phys, self.fs[i], unit, clip
