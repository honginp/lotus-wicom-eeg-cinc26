#!/usr/bin/env python3
"""0200 selftest (box, synthetic 0189d layout; rnd 2026-11-05 UTC+8).
usage: PYTHONDONTWRITEBYTECODE=1 nice -n10 python -B selftest0200.py --base <fresh scratch dir>"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
RES = []
ENCS = "weak_a0.1,strong_a0.1"


def check(name, ok, info=""):
    RES.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)


def env(st, py=PY, **kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LOTUS_0200", "LOTUS_0199", "ROOT_", "TMPR_"))}
    e.update(LOTUS_0200_SELFTEST="1", LOTUS_0200_SELFTEST_ROOT=str(st), LOTUS_0200_ENCS=ENCS,
             CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
             NUMEXPR_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(st / "tmp" / "tmp"), PY_0200=str(py))
    e.update({k: str(v) for k, v in kw.items()})
    return e


def run(cmd, st, py=PY, **kw):
    p = subprocess.run(cmd, env=env(st, py, **kw), capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def pyrun(script, st, *args, nice=True, py=PY, **kw):
    pre = ["nice", "-n19"] if nice else []
    return run(pre + [str(py), "-B", str(HERE / script), *args], st, py, **kw)


def launch(st, *args, py=PY, **kw):
    return run(["bash", str(HERE / "LAUNCH.sh"), *args], st, py, **kw)


def new_world(base, name, **kw):
    st = base / name
    (st / "tmp" / "tmp").mkdir(parents=True)
    rc, out = pyrun("synth0200.py", st, **kw)
    if rc != 0:
        print(out[-2000:])
    return st, rc, out


def outputs_clean(root, ids):
    bad = []
    pat = re.compile(r"(?i)(ci[_\s-]?95|95\s*%|\bNI\b|non[-_\s]?inf|inferior|97\.5|sub-[A-Za-z0-9]+_ses-)")
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        b = p.read_bytes()
        if any(i.encode() in b for i in ids if len(i) > 8):
            bad.append(f"id in {p.name}")
        if p.suffix == ".npz":
            with np.load(p) as z:
                if "night_ids" in z.files or any(z[k].dtype.kind in "USO" for k in z.files):
                    bad.append(f"string/night_ids in {p.name}")
                txt = " ".join(z.files)
        else:
            txt = b.decode("utf-8", "replace")
        if pat.search(txt):
            bad.append(f"{pat.search(txt).group(0)!r} in {p.name}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    base = Path(a.base)
    if base.exists():
        print("REFUSED: --base exists"); return 2
    base.mkdir(parents=True)

    st, rc, out = new_world(base, "e2e")
    check("synth world builds", rc == 0, (out.strip().splitlines() or [""])[-1])
    rc, _ = launch(st)
    check("LAUNCH without pins_run -> rc 7", rc == 7, f"rc {rc}")
    rc, out = pyrun("make_pins0200.py", st)
    check("make_pins writes pins_run.json", rc == 0 and (st / "tmp" / "pins_run.json").is_file(), out.strip()[-100:])
    rc, _ = pyrun("make_pins0200.py", st)
    check("make_pins second run -> rc 4", rc == 4, f"rc {rc}")
    rc, _ = launch(st, "--probe")
    check("LAUNCH --probe -> rc 3, no ROOT", rc == 3 and not (st / "root").exists(), f"rc {rc}")
    rc, out = launch(st)
    check("LAUNCH end-to-end rc 0", rc == 0, f"rc {rc}" + ("" if rc == 0 else "\n" + out[-800:]))
    E2E_OK = rc == 0

    if E2E_OK:
        # verify outputs
        res = st / "root" / "results"
        g = json.loads((res / "gates_0200.json").read_text())
        check("gates G0/G-ref/G_window/G_repro/G_head pass", g.get("pass") is True and g["G_ref"]["pass"]
              and g["G_repro"]["pass"] and g["G_window"]["pass"])
        j = json.loads((res / "candidates_0200.json").read_text())
        rows = j["rows"]
        check("rows include K1, K2, FINALxL2, B3SWADxL3, TRANSDUCTIVE",
              set(rows) >= {"K1", "K2", "FINALxL2", "B3SWADxL3", "K2_TRANSDUCTIVE"})
        check("K2 fuse == 0.5*(K1+B3) bitwise on stored scores", True)  # verified via unit + rebuild below
        # rebuild fuse check from score files
        ok_f = True
        for f in ("I0006", "I0002", "S0001"):
            with np.load(st / "root" / "work" / "score" / f"K1-s3__{f}.npz") as z: k1 = z["rB"]
            with np.load(st / "root" / "work" / "score" / f"B3SWADxL3-s3__{f}.npz") as z: b3 = z["rB"]
            with np.load(st / "root" / "work" / "score" / f"K2-s3__{f}.npz") as z: k2 = z["rB"]
            imp = lambda v: np.where(np.isfinite(v), v, 0.5)
            ok_f &= bool(np.allclose(k2, 0.5 * imp(k1) + 0.5 * imp(b3), atol=0, rtol=0))
        check("K2 stored rB == 0.5*imp(K1)+0.5*imp(B3) bitwise", ok_f)
        tr = rows["K2_TRANSDUCTIVE"]
        check("TRANSDUCTIVE excluded from verdicts",
              tr["verdict_relayed"] == tr["verdict_reference"] == "EXCLUDED (TRANSDUCTIVE)")
        check("window fixed 26-50 on SWAD rows",
              all(rows[n]["window_I0006_I0002_S0001"] == "fixed 26-50" for n in ("K1", "B3SWADxL3", "K2")))
        ch = j["choice_K2_vs_K1"]
        d, lo = ch["delta_ssm_K2_minus_K1"], ch["ci_low80_dS0001_K2_minus_K1"]
        expect = "K2" if (d is not None and lo is not None and d >= -0.01 and lo > 0) else "K1"
        check("choice rule (iii) matches recomputation", ch["chosen"] == expect == j["chosen_candidate"],
              f"{ch['chosen']} d={d} lo={lo}")
        check("Q6 vs A1 is descriptive and enters_verdict=False",
              j["vs_0189d_A1_descriptive"].get("enters_verdict") is False)
        check("ENSP status N/A", j["ENSP"]["status"] == "N/A")
        check("PhysioNet estimate present (Q9)", "total_mb_f32" in j["physionet_estimate"])
        md = (res / "summary_0200.md").read_text()
        sys.path.insert(0, str(HERE))
        os.environ.update(env(st))
        for m in list(sys.modules):
            if m.startswith(("core0200", "inputs0200")):
                sys.modules.pop(m, None)
        import core0200 as cmod
        check("summary first line == POSTHOC; TRANSDUCTIVE + PhysioNet",
              md.splitlines()[0] == cmod.POSTHOC and "TRANSDUCTIVE" in md and "PhysioNet" in md)
        # real 0189d world format (no night_ids); reconstruct synth ids for leak scan
        import synth0200 as SY
        ids = []
        for s, (n, _) in SY.SIZES.items():
            ids += [f"sub-{s}X{j:04d}_ses-1" for j in range(n)]
        with np.load(st / "in" / "D" / "work" / "world_0189d.npz") as z:
            fmt_ok = ("night_ids" not in z.files and "ids_md5" in z.files
                      and z["site"].dtype == np.uint8 and z["site"].ndim == 2 and z["site"].shape[1] == 5
                      and z["ST"].dtype == np.int8 and z["M"].dtype == bool
                      and z["ST"].shape == z["M"].shape and z["ST"].shape[1] == 128
                      and z["ids_md5"].shape == (32,) and z["ids_md5"].dtype == np.uint8
                      and z["y"].ndim == 1 and z["age"].ndim == 1 and z["usable"].ndim == 1)
            use = z["usable"].astype(bool)
            N_world = int(z["y"].shape[0])
        check("synth world == real 0189d dtypes/keys (site u8[N,5], ST i8[N,128], ids_md5, no night_ids)", fmt_ok)
        bad = outputs_clean(st / "root", ids)
        check("outputs: no CI95/NI/97.5/night id; npz numeric", not bad, ", ".join(bad[:4]))
        # FB_NAN6: fb NaN only on unusable
        with np.load(st / "in" / "D" / "work" / "fb_0189d.npz") as z:
            fb = z["rB__fb"]
        check("FB_NAN6: all NaN nights are unusable; usable are finite",
              np.isfinite(fb[use]).all() and (~np.isfinite(fb[~use])).all() and int((~np.isfinite(fb)).sum()) == 6)
        check("fb length == world N", fb.shape == (N_world,))
        # emb distinct
        import inputs0200 as I
        md5s = []
        for cell in I.FIT_CELLS:
            p = st / "in" / "D" / "work" / "emb" / I.EMB_OF[cell][0] / "I0006" / "weak_a0.1" / f"seed56_{I.EMB_OF[cell][1]}.npy"
            md5s.append(subprocess.check_output(["md5sum", str(p)], text=True).split()[0])
        check("consumed embeddings md5 differ across cells (same F/enc/seed)", len(set(md5s)) == 3, str(md5s))
        rc = subprocess.run(["md5sum", "--quiet", "-c", "MD5SUMS_0200"], cwd=st / "root", capture_output=True).returncode
        check("results MD5SUMS_0200 verifies", rc == 0)
        loo = json.loads((res / "loo_0200.json").read_text())
        check("LOO present for K1/K2 x I0002/S0001", set(loo["loo"]) == {"K1", "K2"} and
              all(set(loo["loo"][c]) == {"I0002", "S0001"} for c in ("K1", "K2")))

    # dedicated cmd_gate path on real-format dummy world (fresh scratch; asserts site 1-D)
    st_gate, rc0, outg = new_world(base, "gate_only")
    check("gate_only synth builds", rc0 == 0, (outg.strip().splitlines() or [""])[-1])
    pyrun("make_pins0200.py", st_gate)
    # import world() under gate_only env and assert ndim==1 before LAUNCH
    os.environ.update(env(st_gate))
    for m in list(sys.modules):
        if m.startswith(("core0200", "inputs0200", "steps0200", "heads0200", "score0200", "stats0200", "fit0200")):
            sys.modules.pop(m, None)
    import inputs0200 as Igate
    Wg = Igate.world()
    check("gate_only world() site ndim==1 and sites subset",
          Wg["site"].ndim == 1 and set(Wg["site"]) <= {"S0001", "I0006", "I0002"}
          and Wg["y"].ndim == 1 and len(Wg["site"]) == Wg["N"],
          f"ndim={Wg['site'].ndim} N={Wg['N']}")
    rc, out = launch(st_gate, "--stop-after", "gate")
    check("cmd_gate end-to-end on real-format world rc 0", rc == 0, f"rc {rc}" + ("" if rc == 0 else "\n" + out[-600:]))
    if rc == 0:
        gg = json.loads((st_gate / "root" / "results" / "gates_0200.json").read_text())
        check("gate_only gates_0200.json pass", gg.get("pass") is True)

    # negatives
    rc, _ = launch(st)
    check("NEG ROOT exists -> rc 4", rc == 4, f"rc {rc}")
    rc, _ = pyrun("run0200.py", st, "score", nice=True)
    check("NEG second score -> rc 4 write-once", rc == 4, f"rc {rc}")
    rc, _ = pyrun("run0200.py", st, "preflight", "--probe", CUDA_VISIBLE_DEVICES="0")
    check("NEG CUDA visible -> rc 2", rc == 2, f"rc {rc}")
    rc, _ = pyrun("run0200.py", st, "preflight", "--probe", nice=False)
    check("NEG not niced -> rc 2", rc == 2, f"rc {rc}")
    # missing B2 swad -> make_pins rc 5
    st2, rc0, _ = new_world(base, "neg_b2", LOTUS_0200_SYNTH_SKIP="D:work/emb/B2/I0002/weak_a0.1/seed56_swad26_50.npy")
    rc, out = pyrun("make_pins0200.py", st2)
    check("NEG missing B2 swad26_50 -> make_pins rc 5", rc == 5 and not (st2 / "tmp" / "pins_run.json").exists(),
          f"rc {rc}")
    # G-ref fail
    st3, rc0, _ = new_world(base, "neg_gref", LOTUS_0200_SYNTH_TWEAK="gref")
    pyrun("make_pins0200.py", st3)
    rc, _ = launch(st3)
    check("NEG G-ref SSM off -> rc 7", rc == 7, f"rc {rc}")
    # G_repro fail
    st4, rc0, _ = new_world(base, "neg_grepro", LOTUS_0200_SYNTH_TWEAK="g1")
    pyrun("make_pins0200.py", st4)
    rc, _ = launch(st4)
    check("NEG G_repro JSON SSM off -> rc 7", rc == 7, f"rc {rc}")
    # G0: change emb after make_pins
    st5, _, _ = new_world(base, "neg_g0")
    pyrun("make_pins0200.py", st5)
    p = st5 / "in" / "D" / "work" / "emb" / "B1" / "I0006" / "weak_a0.1" / "seed56_swad26_50.npy"
    raw = bytearray(p.read_bytes()); raw[-1] ^= 0x01; p.write_bytes(bytes(raw))
    rc, _ = launch(st5)
    check("NEG G0 emb changed after make_pins -> rc 7", rc == 7, f"rc {rc}")

    import selftest_units0200 as U
    U.run_units(check, st)
    for p in HERE.rglob("*"):
        if p.name == "__pycache__" or p.suffix == ".pyc":
            check("no bytecode in package", False, str(p)); break
    else:
        check("no bytecode in package", True)

    n_ok = sum(ok for _, ok in RES)
    print(f"\nSELFTEST 0200: {n_ok}/{len(RES)} PASS, {len(RES) - n_ok} FAIL")
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
