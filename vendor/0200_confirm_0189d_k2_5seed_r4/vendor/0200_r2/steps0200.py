"""0200 steps (rnd 2026-11-05 UTC+8): preflight / gate (G0, G-ref, G_window, G_repro, G_head) / fit / score / seal.
rc 7 on gate failure; rc 5 if B2 swad26_50 missing at make_pins/preflight."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import core0200 as c
import heads0200 as hz
import inputs0200 as I
import stats0200 as S

VERSION = "0200 steps 1.0.1"


def need(name):
    j = c.read_json(c.P("results", name))
    if j.get("pass") is not True:
        c.refuse(f"{name} not passed", 7)
    return j


def cmd_preflight(a):
    c.guards(a.workers, need_root=False)
    hz.check_head_constants()
    pr = c.pins_run()
    man = I.manifest()
    miss = [k for k in man if k not in pr["files"]]
    if miss:
        c.refuse(f"pins_run.json lacks {len(miss)} inputs (e.g. {miss[0]})", 7)
    absent = [k for k in pr["files"] if not c.R(k).is_file()]
    if absent:
        # highlight B2 swad
        b2 = [k for k in absent if "B2/" in k and c.SWAD_TAG in k]
        c.refuse(f"{len(absent)} pinned inputs absent (B2 swad missing={len(b2)}; e.g. {(b2 or absent)[0]})", 5)
    if Path(c.roots()["root"]).exists() and not a.probe:
        c.refuse("ROOT exists", 4)
    c.log(f"preflight OK: {len(pr['files'])} pinned inputs; ROOT absent={not Path(c.roots()['root']).exists()}")
    return 0


def _point(spa, v, W):
    s = S.impute(v)
    out = {f: float(spa.age_auc(W["y"][W["site"] == f], s[W["site"] == f], W["age"][W["site"] == f])) for f in c.SITES}
    out["ssm"] = 0.5 * (out["I0006"] + out["I0002"])
    return out


def cmd_gate(a):
    c.guards(1)
    t0 = time.time()
    pr = c.pins_run()
    for rel in pr["files"]:
        if not rel.endswith(".npy"):
            c.checked(rel)
    # G_window: every B1/B2 swad path tag
    for cell in I.FIT_CELLS:
        traj, tag = I.EMB_OF[cell]
        if "SWAD" in cell.upper() or tag == c.SWAD_TAG:
            if tag != c.SWAD_TAG:
                c.refuse(f"G_window: {cell} tag {tag} != {c.SWAD_TAG}", 7)
    W = I.world()
    if W["site"].ndim != 1:
        c.refuse(f"gate: W[site] ndim={W['site'].ndim} (decode bug)", 5)
    spa = hz.get_spa(a.score_pool)
    fb = I.fb()
    if fb.shape != (W["N"],):
        c.refuse(f"gate: fb shape {fb.shape} != (N,)={W['N']}", 5)
    # md5-check emb files used (G0 for .npy at load time deferred; check a sample + all B2 swad)
    for rel in I.b2_swad_rels():
        c.checked(rel)
    for cell in ("K1", "FINALxL2"):
        for f in c.FOLDS:
            for e in c.enc_names():
                for s in c.seeds():
                    c.checked(I.emb_path_for(cell, f, e, s))
    pf = _point(spa, fb, W)
    ref = c.pins()["ref_fb"]
    nan_fb = int((~np.isfinite(fb)).sum())
    gref = {"fb_point": pf, "pinned": {k: ref[k] for k in ("ssm", *c.SITES)}, "fb_nan": nan_fb,
            "fb_nan_pinned": int(ref["fb_nan_count"]),
            "fb_nan_all_unusable": bool(np.isfinite(fb[W["usable"]]).all())}
    gref["pass"] = (all(abs(pf[k] - ref[k]) <= c.REFGATE_TOL for k in ("ssm", *c.SITES))
                    and nan_fb == gref["fb_nan_pinned"] and gref["fb_nan_all_unusable"])
    # G_repro: re-ensemble from 0189d fits
    import score0200 as SC
    src = I.source_0189d()
    grepro, bad = {}, []
    for tag, (arm, seeds) in I.REPRO_ARMS.items():
        per = {f: SC.ensemble_from_0189d(arm, seeds, f) for f in c.FOLDS}
        # bitwise vs score files
        eq = {}
        for f in c.FOLDS:
            with np.load(c.checked(I.d_score_rel(tag, f)), allow_pickle=False) as z:
                eq[f] = bool(np.array_equal(per[f], z["rB"], equal_nan=True))
        v = SC.stitch(per)
        pt = _point(spa, v, W)
        want_ssm = src.get("ssm", {}).get(tag)
        want_aa = src.get("auroc_age", {}).get(tag, {})
        ssm_ok = want_ssm is not None and abs(pt["ssm"] - want_ssm) <= 1e-12
        aa_ok = all(abs(pt[s] - want_aa[s]) <= 1e-12 for s in c.SITES) if want_aa else False
        row = {"bitwise_score_files": eq, "point": pt, "json_ssm_ok": ssm_ok, "json_auroc_ok": aa_ok,
               "pass": all(eq.values()) and ssm_ok and aa_ok}
        if not row["pass"]:
            bad.append(tag)
        grepro[tag] = row
    gwin = {"tag": c.SWAD_TAG, "print": c.window_print(), "pass": True}
    ghead = {"constants": hz.check_head_constants(), "pass": True}
    ok = gref["pass"] and not bad and gwin["pass"] and ghead["pass"]
    out = {"run_info": c.run_info(), "G0": {"n_files": len(pr["files"]), "pass": True}, "G_ref": gref,
           "G_window": gwin, "G_repro": {"rows": grepro, "failed": bad, "pass": not bad}, "G_head": ghead,
           "pass": ok, "elapsed_s": round(time.time() - t0, 1)}
    c.write_json_once(c.P("results", "gates_0200.json"), out)
    if not ok:
        c.refuse(f"gate FAIL: G-ref {gref['pass']}, G_repro failed {bad}", 7)
    c.log(f"gate PASS: G0 {len(pr['files'])}, G-ref {pf['ssm']}, G_repro {len(grepro)}")
    return 0


def cmd_seal(a):
    c.guards(1)
    root = Path(c.roots()["root"])
    skip = ("MD5SUMS_0200", "launch_0200.log")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name not in skip)
    txt = "".join(f"{c.md5(p)}  {p.relative_to(root)}\n" for p in files)
    m = c.write_text_once(root / "MD5SUMS_0200", txt)
    c.log(f"sealed {len(files)} result files; MD5SUMS_0200 {m}")
    return 0
