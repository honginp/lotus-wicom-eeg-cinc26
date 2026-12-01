"""Copy official 0200 r2 K1/B3SWADxL3 fits for seeds 56/57/58 write-once into the new 0200-ext ROOT.
Read-only on the r2 ROOT. Missing any required fit => rc 5 (no silent refit)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import core_k25 as c


def required_reuse_fits(r_0200: Path):
    out = []
    for cell in c.FIT_CELLS:
        for f in c.FOLDS:
            for e in c.ENC_NAMES:
                for s in c.SEEDS_REUSE:
                    out.append((cell, f, e, s, c.official_reuse_fit(r_0200, cell, f, e, s)))
    return out


def inventory(r_0200: Path) -> dict:
    rows = []
    missing = []
    for cell, f, e, s, src in required_reuse_fits(r_0200):
        ok = src.is_file()
        rec = {"cell": cell, "fold": f, "enc": e, "seed": int(s), "path": str(src),
               "present": ok, "md5": (c.md5(src) if ok else None)}
        rows.append(rec)
        if not ok:
            missing.append(str(src))
    return {"n_required": len(rows), "n_present": len(rows) - len(missing),
            "n_missing": len(missing), "missing": missing[:12], "rows": rows}


def assert_complete(r_0200: Path) -> dict:
    inv = inventory(r_0200)
    if inv["n_missing"]:
        c.refuse(f"official 56/57/58 fits missing ({inv['n_missing']}/{inv['n_required']}); "
                 f"no silent refit (rc 5). e.g. {inv['missing'][:3]}", 5)
    if inv["n_required"] != 108:
        # 2 cells × 3 folds × 6 enc × 3 seeds = 108
        c.refuse(f"reuse inventory size {inv['n_required']} != 108", 7)
    return inv


def copy_reuse_into_root_b() -> dict:
    """Write-once copy into the new ROOT B. Never writes back to 0200 r2."""
    r_0200 = Path(c.roots()["r_0200"])
    root_b = Path(c.roots()["root_b"])
    c.assert_not_protected(root_b)
    if Path(os.path.abspath(root_b)) == Path(os.path.abspath(r_0200)):
        c.refuse("ROOT B must not be the locked 0200 confirm r2 ROOT", 4)
    inv = assert_complete(r_0200)
    copied, skipped = [], []
    for rec in inv["rows"]:
        src = Path(rec["path"])
        dst = c.P_b(*c.our_fit_rel(rec["cell"], rec["fold"], rec["enc"], rec["seed"]).split("/"))
        if dst.exists():
            if c.md5(dst) != rec["md5"]:
                c.refuse(f"reuse copy md5 mismatch at {dst}", 7)
            skipped.append(rec["path"])
            continue
        c.assert_not_protected(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        if tmp.exists():
            c.refuse(f"write-once stale tmp: {tmp}", 4)
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        if c.md5(dst) != rec["md5"]:
            c.refuse(f"copy md5 changed: {dst}", 7)
        # source must still be untouched
        if c.md5(src) != rec["md5"]:
            c.refuse(f"source 0200 r2 fit changed during copy: {src}", 7)
        copied.append({"dst": str(dst), "md5": rec["md5"], **{k: rec[k] for k in ("cell", "fold", "enc", "seed")}})
    return {"n_copied": len(copied), "n_already": len(skipped), "n_total": inv["n_required"],
            "copied": copied, "inventory_md5s": {r["path"]: r["md5"] for r in inv["rows"]}}
