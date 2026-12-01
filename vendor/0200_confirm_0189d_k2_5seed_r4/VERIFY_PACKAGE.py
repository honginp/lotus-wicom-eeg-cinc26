"""Verify the sealed package: MD5SUMS, vendor parent seals, LAUNCH_AUTHORIZED=false, no bytecode."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import core_k25 as c


def main():
    here = c.pkg_dir()
    c.assert_parent_seals()
    if c.launch_authorized_file():
        print("FAIL: LAUNCH_AUTHORIZED is true")
        return 2
    md = here / "MD5SUMS"
    if not md.is_file():
        print("FAIL: MD5SUMS missing")
        return 3
    bad = []
    listed = []
    for line in md.read_text().splitlines():
        h, fn = line.split("  ", 1)
        listed.append(fn)
        p = here / fn
        if not p.is_file() or c.md5(p) != h:
            bad.append(fn)
    files = sorted(str(p.relative_to(here)).replace("\\", "/") for p in here.rglob("*")
                   if p.is_file() and p.name != "MD5SUMS" and "__pycache__" not in p.parts and p.suffix != ".pyc")
    extra = [f for f in files if f not in listed]
    missing = [f for f in listed if f not in files]
    pyc = [str(p) for p in here.rglob("*") if p.suffix == ".pyc" or p.name == "__pycache__" or p.name.endswith(".pyc")]
    if bad or extra or missing or pyc:
        print("FAIL", {"bad": bad[:5], "extra": extra[:5], "missing": missing[:5], "pyc": pyc[:5]})
        return 3
    print(f"VERIFY_OK files={len(listed)} LAUNCH_AUTHORIZED=false "
          f"0189d={c.SEAL_0189D} 0200_r2={c.SEAL_0200_R2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
