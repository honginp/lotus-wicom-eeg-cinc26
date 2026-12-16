#!/usr/bin/env python
"""Generate a lightweight synthetic 6-record Challenge fixture for container smoke testing.

This fixture is strictly for verifying Docker build and train/inference CLI wiring.
It contains synthetic sine-wave plus noise signals, not patient recordings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "mini_public"
MARKER = OUT / "SYNTHETIC_FIXTURE"

NIGHTS = [
    ("S0001", "sub-syn001", "01", 1, 68.0, "bipolar", 1),
    ("S0001", "sub-syn002", "01", 0, 69.0, "referential", 2),
    ("I0002", "sub-syn003", "01", 1, 71.0, "bipolar", 3),
    ("I0002", "sub-syn004", "01", 0, 72.0, "referential", 4),
    ("I0006", "sub-syn005", "01", 1, 74.0, "bipolar", 5),
    ("I0006", "sub-syn006", "01", 0, 75.0, "referential", 6),
]


def _write_edf(path: Path, signals: list[tuple[str, float, np.ndarray, tuple[float, float]]], record_s: int = 30):
    path.parent.mkdir(parents=True, exist_ok=True)
    ns = len(signals)
    dur_s = int(len(signals[0][2]) / signals[0][1])
    nrec = dur_s // record_s
    header_bytes = 256 + ns * 256
    pad = lambda s, w: str(s)[:w].ljust(w).encode("latin1")

    hdr = bytearray()
    hdr += pad("0", 8)
    hdr += pad("X X X X", 80)
    hdr += pad("Startdate 01-JAN-2026 X X X", 80)
    hdr += pad("01.01.26", 8)
    hdr += pad("00.00.00", 8)
    hdr += pad(header_bytes, 8)
    hdr += pad("", 44)
    hdr += pad(nrec, 8)
    hdr += pad(record_s, 8)
    hdr += pad(ns, 4)

    labels = [s[0] for s in signals]
    fs_list = [float(s[1]) for s in signals]
    pmins = [float(s[3][0]) for s in signals]
    pmaxs = [float(s[3][1]) for s in signals]
    nsamps = [int(round(fs * record_s)) for fs in fs_list]

    for lb in labels:
        hdr += pad(lb, 16)
    for _ in signals:
        hdr += pad("", 80)
    for lb in labels:
        hdr += pad("uV" if lb != "stage_caisr" else "", 8)
    for v in pmins:
        hdr += pad(f"{v:.1f}", 8)
    for v in pmaxs:
        hdr += pad(f"{v:.1f}", 8)
    for _ in signals:
        hdr += pad("-32768", 8)
    for _ in signals:
        hdr += pad("32767", 8)
    for _ in signals:
        hdr += pad("HP:0.3Hz LP:70Hz", 80)
    for n in nsamps:
        hdr += pad(n, 8)
    for _ in signals:
        hdr += pad("", 32)

    blocks = []
    for (_lb, _fs, arr, (pmin, pmax)), nsamp in zip(signals, nsamps):
        x = np.clip(np.asarray(arr[: nrec * nsamp], np.float64), pmin, pmax)
        dig = np.rint(-32768.0 + (x - pmin) * 65535.0 / (pmax - pmin)).astype("<i2")
        blocks.append(dig.reshape(nrec, nsamp))
    body = np.concatenate(blocks, axis=1).astype("<i2").tobytes()
    path.write_bytes(bytes(hdr) + body)


def write_synthetic_night(root: Path, site: str, night: str, *, mode: str, minutes: float = 40.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    dur = int(minutes * 60)
    n_ep = dur // 30
    grid = rng.choice(5, size=n_ep, p=[0.20, 0.15, 0.35, 0.15, 0.15]).astype(np.int8)
    for k in range(5):
        grid[k * 6 : (k + 1) * 6] = k
    sigs = []
    if mode == "bipolar":
        fs = 128.0
        t = np.arange(int(dur * fs)) / fs
        for lab in ("C3-M2", "C4-M1", "O1-M2", "O2-M1"):
            x = 40.0 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 6)) + rng.normal(0, 8.0, t.size)
            sigs.append((lab, fs, x, (-500.0, 500.0)))
    else:
        fs = 256.0
        t = np.arange(int(dur * fs)) / fs
        for lab in ("C3", "C4", "O1", "M1", "M2"):
            x = 30.0 * np.sin(2 * np.pi * (2 + len(lab)) * t + rng.uniform(0, 6)) + rng.normal(0, 6.0, t.size)
            sigs.append((lab, fs, x, (-500.0, 500.0)))
    _write_edf(root / "physiological_data" / site / f"{night}.edf", sigs, record_s=30)
    caisr_codes = np.asarray([5, 3, 2, 1, 4])
    stage_track = np.repeat(caisr_codes[grid], 30).astype(np.float64)
    _write_edf(
        root / "algorithmic_annotations" / site / f"{night}_caisr_annotations.edf",
        [("stage_caisr", 1.0, stage_track, (0.0, 9.0))],
        record_s=30,
    )


def main() -> int:
    if OUT.exists() and any(OUT.rglob("*.edf")):
        raise SystemExit(f"Refusing to overwrite existing fixture under {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for site, bids, session, y, age, mode, seed in NIGHTS:
        night = f"{bids}_ses-{session}"
        write_synthetic_night(OUT, site, night, mode=mode, minutes=40.0, seed=seed)
        rows.append(
            {
                "SiteID": site,
                "BDSPPatientID": bids,
                "CreationTime": "2026-11-30 00:00:00",
                "BidsFolder": bids,
                "SessionID": session,
                "Age": age,
                "Sex": "F" if y else "M",
                "Race": "Unknown",
                "Ethnicity": "Unknown",
                "BMI": 25.0,
                "Time_to_Event": 365,
                "Cognitive_Impairment": int(y),
                "Last_Known_Visit_Date": "2026-11-30",
                "Time_to_Last_Visit": 365,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "demographics.csv", index=False)
    MARKER.write_text(
        "SYNTHETIC_FIXTURE\n"
        "Synthetic 6-record fixture for local Docker packaging smoke tests only.\n",
        encoding="utf-8",
    )
    (OUT / "README.md").write_text(
        "Synthetic 6-record Challenge-layout fixture generated by `scripts/make_synthetic_fixture.py`\n"
        "for local container packaging verification via `scripts/docker_smoke.sh`.\n",
        encoding="utf-8",
    )
    print(f"Wrote synthetic fixture to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
