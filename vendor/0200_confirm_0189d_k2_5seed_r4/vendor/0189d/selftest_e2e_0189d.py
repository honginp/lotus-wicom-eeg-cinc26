"""0189d end-to-end selftest through LAUNCH.sh (box, CPU, synthetic; rnd 2026-11-05 UTC+8).
usage: python -B selftest_e2e_0189d.py <scratch dir (must not exist)> [--ext <existing synth ext>]
Scenarios: MAIN full run rc 0 (+ T1-T11 output checks, resume safety, rc 4 rerun, opt-in misuse rc 2, leak test);
TOL (0150 B1 s58 +1e-7 -> rc 10, B2 not started; --accept-pass-tol -> continues); FAIL (+1e-3 -> rc 7);
Q10 (B3 s56 != B2 s56 -> rc 9 PARITY_B2S56=FAIL, no GPU step; --retrain B2S56 -> continues);
SCHED (mock nvidia-smi + fake jobs: VRAM guard below / above 4096 MiB, concurrency cap 2, serial = 1, disjoint paths).
Writes only under the scratch dir; never deletes anything."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = []
PY = sys.executable
ENCS = "weak_a0.1,strong_a1.0"


def check(name, ok, det=""):
    RES.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name} {det}", flush=True)


def env_for(st, ext, **extra):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LOTUS_0189D", "NVSMI_0189D"))}
    (Path(st) / "tmp" / "t").mkdir(parents=True, exist_ok=True)
    th = {k: "4" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    e.update(LOTUS_0189D_SELFTEST="1", LOTUS_0189D_SELFTEST_ROOT=str(st), LOTUS_0189D_EXT=str(ext), LOTUS_0189D_ENCS=ENCS,
             LOTUS_0189D_MAX_ROUNDS="1", LOTUS_0189D_NBOOT="60", PYTHONDONTWRITEBYTECODE="1", PY_0189D=PY,
             TMPDIR=str(Path(st) / "tmp" / "t"), **th, **extra)
    return e


def launch(st, ext, *args, tag="", **extra):
    out = Path(st).parent / f"launch_{Path(st).name}{tag}.out"
    with open(out, "x") as fh:
        p = subprocess.run(["bash", str(HERE / "LAUNCH.sh"), "--device", "cpu", "--allow-cpu-b1", "--poll-s", "0.5",
                            "--start-gap-s", "0", *args], env=env_for(st, ext, **extra), stdout=fh, stderr=subprocess.STDOUT)
    return p.returncode, out.read_text()


def step(st, ext, *args, **extra):
    e = env_for(st, ext, **extra)
    e.setdefault("CUDA_VISIBLE_DEVICES", "")
    p = subprocess.run([PY, "-B", str(HERE / "run0189d.py"), *args], env=e, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def py_in(st, ext, code):
    e = env_for(st, ext, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([PY, "-B", "-c", f"import sys; sys.path.insert(0, {str(HERE)!r})\n" + code], env=e,
                       capture_output=True, text=True)
    if p.returncode:
        print(p.stdout + p.stderr)
    return p.returncode, p.stdout


def mk_st(scr, name, ext):
    st = scr / name
    rc, out = py_in(st, ext, f"import synth0189d as S; S.write_st({str(st)!r}, {str(ext)!r})")
    assert rc == 0, out
    return st


def files_md5(root):
    import hashlib
    return {str(p.relative_to(root)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(Path(root).rglob("*"))
            if p.is_file()}


def J(p):
    return json.loads(Path(p).read_text())


def main_checks(st, ext, scr):
    R = st / "root" / "results"
    rc, out = launch(st, ext)
    check("MAIN LAUNCH rc 0", rc == 0, f"rc {rc}")
    if rc:
        print(out[-3000:])
        return
    flags = (R / "PARITY_FLAGS_reuse.txt").read_text() + (R / "PARITY_FLAGS_b1.txt").read_text()
    check("MAIN R1/R3 PASS, B1 s58 EXACT", "B1S56=PASS" in flags and "B1S57=PASS" in flags and "B2S56=PASS" in flags
          and "B1_RETRAIN=EXACT" in flags)
    pr = J(R / "parity_reuse_0189d.json")
    n1 = 3 * 2 * 2
    check("MAIN preflight sanity line", "sanity B1 s56" in out and "EXACT" in out)
    check("MAIN R1 rows 12 tensor-exact", sum(1 for r in pr["rows"] if r["cell"].startswith("R1") and r["verdict"] == "EXACT") == n1,
          str(len(pr["rows"])))
    jobs = sorted((R / "pretrain").glob("*.json"))
    check("MAIN pretrain jobs = 6 B1 s58 + 12 B2 s57/s58", len(jobs) == 18 and sum(p.name.startswith("B1_") for p in jobs) == 6)
    jj = [J(p) for p in jobs]
    check("MAIN every job: 13 window snapshots, env logged", all(j["window_snapshots"] == 13 and
          j["env"]["use_deterministic_algorithms"] and j["env"]["cudnn_deterministic"] and not j["env"]["amp"]
          and j["env"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" for j in jj))
    sk = {(j["traj"], j["fold"], j["enc"]): {} for j in jj}
    for j in jj:
        sk[(j["traj"], j["fold"], j["enc"])][j["seed"]] = j["holdout_md5"]
    check("MAIN T4 per-seed split (B2 s57 != s58 holdout)", all(v[57] != v[58] for k, v in sk.items() if k[0] == "B2"))
    check("MAIN sched logs + TMPDIRs disjoint per job", len(list((R / "logs").glob("*.log"))) == 18
          and len({J(p)["tmpdir"] for p in (R / "sched").glob("*.json")}) == 18)
    pb2 = J(R / "parity_b2_0189d.json")
    check("MAIN parity_b2 split ok", pb2.get("verdict", pb2.get("pass")) in ("PASS", True, "EXACT"), str(pb2.get("verdict")))
    ce = J(R / "check_emb_0189d.json")
    check("MAIN T1 no duplicate consumed embeddings + R5 identities", ce["pass"] and len(ce["R5"]) == 21 and not ce["T1_duplicates"])
    hd = J(sorted(R.glob("heads_0189d_a*.json"))[0])
    check("MAIN T2 heads consumed tags", "swad26_50" in json.dumps(hd) and hd.get("n_new", 72) >= 72)
    sc = J(R / "score_0189d.json")
    cs = sc["contrasts"]
    check("MAIN contrasts C1..C6 + SEC", sorted(cs) == sorted(["C1", "SEC", "C2", "C3", "C4", "C5", "C6"]))
    c1 = cs["C1"]
    win = (c1["delta_ssm"] > 0) and (c1["ci80"][0] > 0)
    check("MAIN gate rule WIN iff delta>0 & CI80_low>0", c1["verdict"] == ("WIN" if win else "NO-WIN"))
    want = {"NO-WIN": "SWAD lead from 0189c not confirmed."}
    check("MAIN verdict wording pre-registered", sc["verdict"] != "NO-WIN" or sc["verdict_text"] == want["NO-WIN"])
    sg = c1["ssm_arm"] + c1["ci80"][0] + 0.5 * c1["ci80"][1]
    check("MAIN softgate formula", abs(sg - c1["softgate"]) < 1e-12)
    num = [x for k in cs for x in cs[k]["ci80"] + cs[k]["ci90"]]
    check("MAIN T5 CIs finite", all(x is not None and x == x for x in num))
    txt = ""
    for p in R.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".txt", ".md", ".log"):
            txt += p.read_text()
    check("MAIN T6 no 95 % / NI strings in outputs", not re.search(r"CI95|ci95|ci_low95|\bNI\b|non-inf|97\.5", txt))
    check("MAIN T9 no night ids in results", not re.search(r"sub-[A-Za-z]\d{4}\d+|_ses-\d", txt))
    import numpy as np
    bad = []
    for p in (st / "root").rglob("*.np[yz]"):
        z = np.load(p, allow_pickle=False)
        arrs = [z] if p.suffix == ".npy" else [z[k] for k in z.files]
        bad += [p.name for a in arrs if a.dtype.kind in "US"]
    check("MAIN T9 no string arrays in work/", not bad, str(bad[:3]))
    fits = list((st / "root" / "work" / "fit").glob("*.npz"))
    check("MAIN T10 one fit file per (arm, fold, enc, seed)", len(fits) == 4 * 3 * 2 * 3)
    # resume safety
    before = files_md5(st / "root")
    rc, _o = launch(st, ext, tag="_rerun")
    check("MAIN rerun without --resume -> rc 4", rc == 4, f"rc {rc}")
    rc, _o = launch(st, ext, "--resume", tag="_resume")
    after = files_md5(st / "root")
    check("MAIN --resume rc 0, no existing file changed", rc == 0 and all(after.get(k) == v for k, v in before.items()), f"rc {rc}")
    rc, o = step(st, ext, "parity_reuse", "--retrain", "B2S56")
    check("MAIN --retrain for a passed cell -> rc 2", rc == 2, f"rc {rc}")
    # leak test: permute I0002 labels in a clone world; I0002 test scores must be identical
    lk = scr / "st_leak"
    code = f"""
import numpy as np, json, os, shutil
from pathlib import Path
import core0189d as c
src = Path({str(st)!r}) / "root"; dst = c.P()
(dst / "work").mkdir(parents=True); (dst / "results").mkdir()
z = dict(np.load(src / "work" / "world_0189d.npz"))
site = np.asarray([bytes(r).decode() for r in z["site"]]); ix = np.flatnonzero(site == "I0002")
z["y"] = z["y"].copy(); z["y"][ix] = z["y"][ix][c.rng(3, 1).permutation(len(ix))]
assert (z["y"] != np.load(src / "work" / "world_0189d.npz")["y"]).any()
np.savez(dst / "work" / "world_0189d.npz", **z)
os.symlink(src / "work" / "emb", dst / "work" / "emb")
for n in ("optin_0189d.json", "check_emb_0189d.json"): shutil.copyfile(src / "results" / n, dst / "results" / n)
"""
    shutil_ok, _ = py_in(lk, ext, code)
    (lk / "pins_run.json").write_text((st / "pins_run.json").read_text())
    rc, o = step(lk, ext, "heads", "--workers", "2")
    same = True
    for p in sorted((st / "root" / "work" / "fit").glob("*__I0002__*.npz")):
        a, b = np.load(p), np.load(lk / "root" / "work" / "fit" / p.name)
        same &= bool(np.array_equal(a["te_score"], b["te_score"]))
    check("MAIN T7 leak test (test-fold labels permuted -> identical test scores)", shutil_ok == 0 and rc == 0 and same, f"rc {rc}")


def gate_scenarios(scr, ext):
    # TOL
    ev = scr / "ext_tol"
    py_in(scr / "st_tmpv", ext, f"import synth0189d as S; S.variant({str(ext)!r}, {str(ev)!r}, 'tol')")
    st = mk_st(scr, "st_tol", ev)
    rc, o = launch(st, ev)
    R = st / "root" / "results"
    check("TOL B1 s58 within 1e-5 -> rc 10", rc == 10, f"rc {rc}")
    check("TOL PARITY_B1_RETRAIN=PASS_TOL + report", "PASS_TOL" in (R / "PARITY_FLAGS_b1.txt").read_text()
          and J(R / "parity_b1_0189d.json")["verdict"] == "PASS_TOL")
    check("TOL no B2 job started", not list((R / "pretrain").glob("B2_*")))
    rc, o = launch(st, ev, "--resume", tag="_again")
    check("TOL relaunch without --accept-pass-tol -> rc 10 again", rc == 10, f"rc {rc}")
    rc, o = launch(st, ev, "--resume", "--accept-pass-tol", "--stop-after", "pretrain_b2", tag="_accept")
    check("TOL --accept-pass-tol continues to B2", rc == 0 and len(list((R / "pretrain").glob("B2_*"))) == 12, f"rc {rc}")
    # FAIL
    ev = scr / "ext_fail"
    py_in(scr / "st_tmpv", ext, f"import synth0189d as S; S.variant({str(ext)!r}, {str(ev)!r}, 'fail')")
    st = mk_st(scr, "st_fail", ev)
    rc, o = launch(st, ev, "--accept-pass-tol")
    R = st / "root" / "results"
    check("FAIL B1 s58 off by 1e-3 -> rc 7 (even with --accept-pass-tol)", rc == 7 and
          "FAIL" in (R / "PARITY_FLAGS_b1.txt").read_text(), f"rc {rc}")
    check("FAIL no B2 job started", not list((R / "pretrain").glob("B2_*")))
    # Q10
    ev = scr / "ext_q10"
    py_in(scr / "st_tmpv", ext, f"import synth0189d as S; S.variant({str(ext)!r}, {str(ev)!r}, 'q10')")
    st = mk_st(scr, "st_q10", ev)
    rc, o = launch(st, ev)
    R = st / "root" / "results"
    check("Q10 R3 FAIL -> rc 9 + PARITY_B2S56=FAIL", rc == 9 and "PARITY_B2S56=FAIL" in (R / "PARITY_FLAGS_reuse.txt").read_text(),
          f"rc {rc}")
    check("Q10 no GPU step started", not (R / "pretrain").exists())
    rc, o = launch(st, ev, "--resume", "--retrain", "B1S56", tag="_wrong")
    check("Q10 --retrain of a passed cell -> rc 2", rc == 2, f"rc {rc}")
    rc, o = launch(st, ev, "--resume", "--retrain", "B2S56", "--stop-after", "pretrain_b2", tag="_optin")
    n = len(list((R / "pretrain").glob("B2_*_s56.json")))
    check("Q10 --retrain B2S56 continues (B2 s56 retrained)", rc == 0 and n == 6, f"rc {rc} n {n}")


def sched_scenarios(scr, ext):
    mock = scr / "nvsmi_mock.sh"
    free = scr / "nvsmi_free.txt"
    mock.write_text('#!/bin/bash\ncase "$*" in *query-gpu=index*) echo "0, $(cat %s), 24576";; '
                    '*query-compute-apps*) echo "4242, 20000";; *query-gpu=driver*) echo "535.00, Default";; esac\n' % free)
    mock.chmod(0o755)

    def run_sched(name, fv, *args, flip=None):
        st = mk_st(scr, name, ext)
        rc, _ = py_in(st, ext, "import core0189d as c; c.P('results').mkdir(parents=True); "
                               "c.write_json_once(c.P('results','optin_0189d.json'), {'optin': [], 'r1_all_exact': True})")
        free.write_text(str(fv))
        e = env_for(st, ext, NVSMI_0189D=str(mock), LOTUS_0189D_FAKEJOB="1.5", CUDA_VISIBLE_DEVICES="0")
        p = subprocess.Popen([PY, "-B", str(HERE / "run0189d.py"), "sched", "--group", "b2", "--device", "cuda",
                              "--poll-s", "0.3", "--start-gap-s", "0", *args], env=e, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        early = None
        if flip is not None:
            time.sleep(3)
            early = len(list((st / "root" / "results" / "pretrain").glob("*.json"))) if (st / "root" / "results" / "pretrain").exists() else 0
            free.write_text(str(flip))
        out, _ = p.communicate(timeout=600)
        R = st / "root" / "results"
        jj = [J(x) for x in sorted((R / "pretrain").glob("*.json"))] if (R / "pretrain").exists() else []
        ss = [J(x) for x in sorted((R / "sched").glob("*.json"))] if (R / "sched").exists() else []
        ev = sorted([(j["t_start"], 1) for j in jj] + [(j["t_end"], -1) for j in jj])
        cur = mx = 0
        for _t, d in ev:
            cur += d
            mx = max(mx, cur)
        return p.returncode, out, jj, ss, mx, early

    rc, out, jj, ss, mx, _ = run_sched("st_sched_a", 8000)
    check("SCHED free 8000: 12 jobs, rc 0", rc == 0 and len(jj) == 12, f"rc {rc}")
    check("SCHED concurrency cap 2 respected and used", mx == 2, f"max overlap {mx}")
    check("SCHED disjoint TMPDIR / log / job JSON per job", len({j["tmpdir"] for j in jj}) == 12 and
          len({s["log"] for s in ss}) == 12 and all(s["free_mb_at_start"] >= 4096 for s in ss)
          and all(s["other_gpu_procs"] for s in ss))
    rc, out, jj, ss, mx, early = run_sched("st_sched_b", 3000, flip=8000)
    check("SCHED free 3000 < 4096: waits, no job started", early == 0 and "sched wait: free 3000" in out, f"early {early}")
    check("SCHED re-check after VRAM frees -> all jobs done", rc == 0 and len(jj) == 12 and
          all(s["free_mb_at_start"] >= 4096 for s in ss), f"rc {rc}")
    rc, out, jj, ss, mx, _ = run_sched("st_sched_c", 8000, "--queue-mode", "serial")
    check("SCHED --queue-mode serial with a foreign GPU process -> refused rc 6 by the job", rc == 6, f"rc {rc}")
    rc, out, jj, ss, mx, _ = run_sched("st_sched_d", 8000, "--max-concurrent", "1")
    check("SCHED --max-concurrent 1 -> max overlap 1", rc == 0 and mx == 1 and len(jj) == 12, f"rc {rc} mx {mx}")
    rc, out, jj, ss, mx, _ = run_sched("st_sched_e", 8000, "--max-concurrent", "3")
    check("SCHED --max-concurrent 3 -> rc 2", rc == 2, f"rc {rc}")


def main():
    scr = Path(sys.argv[1]).resolve()
    scr.mkdir(parents=True)
    ext = Path(sys.argv[sys.argv.index("--ext") + 1]).resolve() if "--ext" in sys.argv else scr / "ext"
    t0 = time.time()
    if not ext.exists():
        rc, out = py_in(scr / "st_build", ext, f"import synth0189d as S; S.build({str(ext)!r})")
        check("synthetic ext world built", rc == 0, f"{time.time() - t0:.0f}s")
    st = mk_st(scr, "st_main", ext)
    rc, out = py_in(scr / "st_unit", ext, "import selftest_0189d as U; raise SystemExit(U.main())")
    (scr / "unit.out").write_text(out)
    m = re.search(r"UNIT (\d+)/(\d+) PASS", out)
    check("UNIT selftest_0189d", rc == 0, m.group(0) if m else out[-500:])
    main_checks(st, ext, scr)
    gate_scenarios(scr, ext)
    sched_scenarios(scr, ext)
    n_ok = sum(ok for _n, ok in RES)
    unit = f" + {m.group(0)}" if m else ""
    print(f"E2E {n_ok}/{len(RES)} PASS{unit} ({time.time() - t0:.0f}s)", flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
