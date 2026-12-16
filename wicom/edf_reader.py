"""Minimal pure-NumPy 16-bit EDF / EDF+C signal reader (Kemp et al., 1992; Kemp & Olivan, 2003)."""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import numpy as np


class EdfError(Exception):
    """Raised when an EDF header or signal record cannot be parsed."""


def normalize_channel_label(name: str) -> str:
    """Normalize an EDF channel label for case- and separator-insensitive matching."""
    text = str(name).strip().lower().replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("_", "").replace(" ", "")
    if text.startswith("eeg"):
        text = text[3:]
    return text.lstrip("-:/")


def to_microvolt(values: np.ndarray, unit: str) -> tuple[np.ndarray, str]:
    """Convert physical signal amplitudes to microvolts."""
    t = str(unit or "").strip().lower().replace("\u00b5", "u").replace("\u03bc", "u").replace(" ", "")
    if t in {"mv", "millivolt", "millivolts"}:
        return values * 1e3, "mv"
    if t in {"v", "volt", "volts"}:
        return values * 1e6, "v"
    if t in {"uv", "microvolt", "microvolts"}:
        return values, "uv"
    return values, "assumed_uv"


_NUM_RE = r"([0-9]*\.?[0-9]+)"


def parse_prefilter(text: str) -> dict[str, float | None]:
    """Extract high-pass, low-pass, and notch filter metadata from an EDF prefilter field."""
    t = str(text or "").upper().replace(",", ".")
    out: dict[str, float | None] = {}
    for key, pat in (
        ("hp", r"HP\s*:?\s*" + _NUM_RE),
        ("lp", r"LP\s*:?\s*" + _NUM_RE),
        ("notch", r"(?:N|NOTCH)\s*:?\s*" + _NUM_RE),
    ):
        m = re.search(pat, t)
        out[key] = float(m.group(1)) if m else None
    return out


def _parse_start_datetime(date_str: str, time_str: str) -> _dt.datetime | None:
    try:
        d, mo, y = (int(x) for x in date_str.strip().split("."))
        h, mi, s = (int(x) for x in time_str.strip().split("."))
        y += 1900 if y >= 85 else 2000
        return _dt.datetime(y, mo, d, h, mi, s)
    except (ValueError, TypeError):
        return None


class EdfFile:
    """Memory-mapped EDF / EDF+C reader parsing header metadata on initialization."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        size = self.path.stat().st_size
        with open(self.path, "rb") as fh:
            header = fh.read(256)
            if len(header) < 256:
                raise EdfError("short main EDF header")
            try:
                self.header_bytes = int(header[184:192])
                nrec = int(header[236:244])
                self.record_s = float(header[244:252])
                ns = int(header[252:256])
            except ValueError as exc:
                raise EdfError(f"malformed main EDF header ({type(exc).__name__})") from None
            self.reserved = header[192:236].decode("latin1").strip()
            self.start = _parse_start_datetime(
                header[168:176].decode("latin1"),
                header[176:184].decode("latin1"),
            )
            sig_hdr = fh.read(ns * 256)
        if ns < 1 or len(sig_hdr) < ns * 256 or self.header_bytes != 256 + ns * 256 or self.record_s <= 0:
            raise EdfError("malformed EDF signal header block")

        def _field(offset: int, width: int, idx: int) -> str:
            start = ns * offset + idx * width
            return sig_hdr[start : start + width].decode("latin1").strip()

        self.ns = ns
        self.labels = [sig_hdr[i * 16 : (i + 1) * 16].decode("latin1").strip() for i in range(ns)]
        try:
            self.physdim = [_field(96, 8, i) for i in range(ns)]
            self.pmin = np.array([float(_field(104, 8, i)) for i in range(ns)])
            self.pmax = np.array([float(_field(112, 8, i)) for i in range(ns)])
            self.dmin = np.array([float(_field(120, 8, i)) for i in range(ns)])
            self.dmax = np.array([float(_field(128, 8, i)) for i in range(ns)])
            self.prefilter = [_field(136, 80, i) for i in range(ns)]
            self.nsamp = [int(_field(216, 8, i)) for i in range(ns)]
        except ValueError as exc:
            raise EdfError(f"malformed EDF signal header numeric field ({type(exc).__name__})") from None

        self.rec_len = int(sum(self.nsamp))
        n_full = (size - self.header_bytes) // (2 * self.rec_len)
        self.nrec = n_full if (nrec < 0 or nrec > n_full) else nrec
        self.truncated = nrec > n_full
        if self.nrec < 1:
            raise EdfError("no complete data record in EDF file")
        self.discontinuous = self.reserved.upper().startswith("EDF+D")
        self.fs = [n / self.record_s for n in self.nsamp]
        self.index: dict[str, int] = {}
        for i, lb in enumerate(self.labels):
            self.index.setdefault(normalize_channel_label(lb), i)

    def is_annotation(self, idx: int) -> bool:
        return self.labels[idx].lower().startswith("edf annotations")

    def read(self, idx: int, want_clip: bool = False):
        """Read physical microvolt values (float64) for signal ``idx``."""
        if self.discontinuous:
            raise EdfError("discontinuous EDF+D recordings are not supported")
        mm = np.memmap(
            self.path,
            dtype="<i2",
            mode="r",
            offset=self.header_bytes,
            shape=(self.nrec, self.rec_len),
        )
        off = int(sum(self.nsamp[:idx]))
        dig = np.array(mm[:, off : off + self.nsamp[idx]]).reshape(-1)
        del mm
        dd = self.dmax[idx] - self.dmin[idx]
        scale = (self.pmax[idx] - self.pmin[idx]) / dd if dd != 0 else 1.0
        phys = self.pmin[idx] + (dig.astype(np.float64) - self.dmin[idx]) * scale
        phys, unit = to_microvolt(phys, self.physdim[idx])
        clip = ((dig <= self.dmin[idx]) | (dig >= self.dmax[idx])) if want_clip else None
        return phys, self.fs[idx], unit, clip
