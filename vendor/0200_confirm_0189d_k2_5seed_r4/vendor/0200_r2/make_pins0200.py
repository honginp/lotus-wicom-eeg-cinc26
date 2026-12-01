#!/usr/bin/env python3
"""0200 make_pins (server operator, run ONCE after 0189d DONE, before LAUNCH.sh; rnd 2026-11-05 UTC+8).

    env CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 ionice -c3 nice -n19 $PY -B make_pins0200.py

Hashes every input 0200 reads (inputs0200.manifest()). All package pins are server-pin (filled here).
If any B2 swad26_50 embedding is missing -> rc 5 STOP (no silent fallback / no weight-average).
Writes $TMPR/pins_run.json write-once (rc 4 if exists). TMPR must exist. Nothing deleted or moved."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core0200 as c  # noqa: E402
import inputs0200 as I  # noqa: E402


def main():
    c.check_bytecode()
    c.check_cpu_env()
    r = c.roots()
    out = c.pins_run_path()
    if not Path(r["tmp"]).is_dir():
        c.refuse(f"TMPR missing: {r['tmp']}", 2)
    if out.exists():
        c.refuse(f"{out} exists (write-once)", 4)
    man = I.manifest()
    b2 = I.b2_swad_rels()
    missing_b2 = [rel for rel in b2 if not c.R(rel).is_file()]
    if missing_b2:
        c.refuse(f"B2 {c.SWAD_TAG} missing ({len(missing_b2)}/{len(b2)}); e.g. {missing_b2[:3]} "
                 f"(STOP: no refit / no weight-average in 0200)", 5)
    missing = [rel for rel in man if not c.R(rel).is_file()]
    if missing:
        c.refuse(f"{len(missing)} inputs missing, e.g. {missing[:3]}", 5)
    files = {}
    for i, rel in enumerate(man):
        files[rel] = c.md5(c.R(rel))
        if i % 50 == 0:
            c.log(f"{i}/{len(man)} hashed")
    obj = {"exp": c.EXP, "complete": True, "pins_md5": c.pins_md5(), "roots": {k: r[k] for k in c.ROOT_KEYS},
           "n_files": len(files), "n_known_asserted": 0, "n_server_pin_recorded": len(files), "files": files}
    with open(out, "x") as f:
        f.write(json.dumps(obj, indent=0, sort_keys=True) + "\n")
    c.log(f"pins_run.json written: {len(files)} files (all server-pin) md5 {c.md5(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
