#!/usr/bin/env python3
"""0200 confirm_0189d CLI. Steps: preflight -> gate -> fit -> score -> seal.
rc 0 ok | 2 guard | 4 ROOT/write-once/output guard | 5 missing input (incl. B2 swad) | 7 pins_run / gate FAIL."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "gate", "fit", "score", "seal"])
    ap.add_argument("--score-pool", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args(argv)
    import steps0200 as ST
    if a.cmd == "preflight":
        return ST.cmd_preflight(a)
    if a.cmd == "gate":
        return ST.cmd_gate(a)
    if a.cmd == "fit":
        import fit0200 as F
        return F.cmd_fit(a)
    if a.cmd == "score":
        import score0200 as SC
        return SC.cmd_score(a)
    return ST.cmd_seal(a)


if __name__ == "__main__":
    sys.exit(main())
