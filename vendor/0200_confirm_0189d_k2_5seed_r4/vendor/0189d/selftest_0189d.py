"""0189d unit selftest (box, CPU, synthetic; rnd 2026-11-05 UTC+8). usage (env from selftest_e2e_0189d.py or manual):
LOTUS_0189D_SELFTEST=1 LOTUS_0189D_SELFTEST_ROOT=<st> LOTUS_0189D_EXT=<ext built by synth0189d> python -B selftest_0189d.py
U-cases: split per seed, exact SWAD window (+extras ignored, missing -> rc 5), average == vendored arithmetic, tensor
parity (metadata-only diff EXACT, 1-ulp FAIL / PASS_TOL with tol, 1e-3 FAIL, key mismatch), aggregate rules,
history, output guards (rc 4), VRAM start gate + device decision, inductive ensemble, static hygiene, package pins."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core0189d as c  # noqa: E402

RES = []


def check(name, ok, det=""):
    RES.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name} {det}", flush=True)


def rc_of(fn, *a, **k):
    try:
        fn(*a, **k)
        return 0
    except SystemExit as e:
        return e.code


def main():
    import torch
    import lineage0189d as L
    import sched0189d as SD
    import sslw0189d as W
    ext = Path(os.environ[c.SELFTEST_EXT_ENV])
    # U1 per-seed split (run_0150.py:277): rng [seed, 150, sum(ord(fold))], different holdouts per seed
    z = np.load(ext / "syn" / "world_syn.npz")
    order, site, use = [str(x) for x in z["night_ids"]], z["site"].astype(str), z["usable"].astype(bool)
    for f in c.FOLDS:
        ids = W.pool_ids(order, site, use, f)
        hos = []
        for s in c.SEEDS:
            r = np.random.default_rng([s, 150, sum(map(ord, f))])
            srt = sorted(ids)
            k = max(1, int(round(0.10 * len(srt))))
            ho = sorted(np.asarray(srt)[r.choice(len(srt), k, replace=False)].tolist())
            tr_, ho_ = W.split(ids, f, s)
            hos.append(tuple(ho_))
            check(f"U1 split {f} s{s} == run_0150 recipe", ho_ == ho and len(tr_) + len(ho_) == len(ids))
        check(f"U1 split {f} holdouts differ across seeds", len(set(hos)) == 3)
    # U2/U3 exact window: real snapshot dir with extras 20/22/24 (fake 0189b B1 s56)
    e0 = c.enc_names()[0]
    d = ext / "root_b" / "work" / "ckpt" / "B1" / "I0006" / e0 / "seed56"
    ps = W.window_paths(d)
    check("U2 window = explicit 26..50 (13), extras ignored", [p.name for p in ps] ==
          [f"analysis_ep{e:03d}.pt" for e in range(26, 51, 2)] and (d / "analysis_ep020.pt").exists())
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as td:
        for e in list(range(20, 51, 2)):
            if e != 38:
                os.symlink(d / f"analysis_ep{e:03d}.pt", Path(td) / f"analysis_ep{e:03d}.pt")
        check("U2 missing ep038 -> rc 5", rc_of(W.window_paths, td) == 5)
        os.symlink(d / "analysis_ep038.pt", Path(td) / "analysis_ep038.pt")
        os.symlink(d / "analysis_ep030.pt", Path(td) / "analysis_ep027.pt")    # odd stray file: must be ignored
        m1, info = W.average_window(td, 56, e0)
        m2 = W.average_window(d, 56, e0)[0]
        check("U3 stray ep027 ignored (same average)", all(torch.equal(m1.state_dict()[k], m2.state_dict()[k]) for k in m1.state_dict())
              and info["n_averaged"] == 13)
    m3 = W.s89.average_encoder_window(d, 26, 50)[0]
    check("U3 average == vendored ssl0189b arithmetic on [26,50]",
          all(torch.equal(m2.state_dict()[k], m3.state_dict()[k]) for k in m3.state_dict()))
    m4 = W.s89.average_encoder_window(d, 20, 50)[0]
    check("U3 [20,50] differs from [26,50]", not all(torch.equal(m2.state_dict()[k], m4.state_dict()[k]) for k in m4.state_dict()))
    check("U3 seed / enc mismatch -> rc 7", rc_of(W.average_window, d, 57, e0) == 7)
    # U4 tensor parity
    a = W.load_ckpt(d / "final.pt")
    b = W.load_ckpt(ext / "d150" / "work" / "ckpt" / "ssl" / "I0006" / e0 / "seed56" / "final.pt")
    r = L.pair_row("x", a, b)
    check("U4 metadata differs, tensors identical -> EXACT", r["verdict"] == "EXACT" and a["meta"] != b["meta"]
          and r["sha256_a"] == r["sha256_b"])
    k0 = sorted(a["enc"])[0]
    a2 = {**a, "enc": dict(a["enc"])}
    t = a["enc"][k0].clone()
    t.view(-1)[0] = torch.nextafter(t.view(-1)[0], t.view(-1)[0] + 1)
    a2["enc"][k0] = t
    r1, r2 = L.pair_row("x", a2, b), L.pair_row("x", a2, b, tol=c.PASS_TOL)
    check("U4 1-ulp off -> FAIL (no tol)", r1["verdict"] == "FAIL" and r1["sha256_a"] != r1["sha256_b"])
    check("U4 1-ulp off -> PASS_TOL (tol 1e-5)", r2["verdict"] == "PASS_TOL" and 0 < r2["tensor_max_abs"] <= 1e-5)
    a3 = {**a, "enc": dict(a["enc"])}
    a3["enc"][k0] = a["enc"][k0] + 1e-3
    check("U4 1e-3 off -> FAIL even with tol", L.pair_row("x", a3, b, tol=c.PASS_TOL)["verdict"] == "FAIL")
    a4 = {**a, "enc": {k: v for k, v in a["enc"].items() if k != k0}}
    check("U4 key missing -> FAIL", L.pair_row("x", a4, b, tol=c.PASS_TOL)["verdict"] == "FAIL")
    a5 = {**a, "history": [dict(h) for h in a["history"]]}
    a5["history"][-1]["train_loss"] += 1e-3
    check("U4 history off -> FAIL", L.pair_row("x", a5, b, tol=c.PASS_TOL)["verdict"] == "FAIL")
    # U5 aggregate (B1 s58 gate)
    E_, T_, F_ = ({"verdict": v, "split_ok": True} for v in ("EXACT", "PASS_TOL", "FAIL"))
    check("U5 all EXACT -> EXACT", L.aggregate([E_, E_], True) == "EXACT")
    check("U5 tol cell + R1 exact -> PASS_TOL", L.aggregate([E_, T_], True) == "PASS_TOL")
    check("U5 tol cell + R1 inexact -> FAIL", L.aggregate([E_, T_], False) == "FAIL")
    check("U5 any FAIL -> FAIL", L.aggregate([T_, F_], True) == "FAIL")
    check("U5 split mismatch -> FAIL", L.aggregate([{"verdict": "EXACT", "split_ok": False}], True) == "FAIL")
    # U6 output guards (rc 4)
    root = c.P()
    root.mkdir(parents=True, exist_ok=True)
    q = c.P("u6")
    q.mkdir(exist_ok=True)
    check("U6 ci95 key -> rc 4", rc_of(c.write_json_once, q / "a.json", {"ci95": [0, 1]}) == 4)
    check("U6 NI text -> rc 4", rc_of(c.write_json_once, q / "b.json", {"x": "NI margin"}) == 4)
    check("U6 night id -> rc 4", rc_of(c.write_json_once, q / "c.json", {"x": order[0]}) == 4)
    check("U6 ids key -> rc 4", rc_of(c.write_json_once, q / "d.json", {"night_ids": [1]}) == 4)
    check("U6 npz string array -> rc 4", rc_of(c.save_npz_once, q / "e.npz", s=np.asarray(["a"])) == 4)
    c.write_json_once(q / "f.json", {"ok": 1})
    check("U6 write-once -> rc 4", rc_of(c.write_json_once, q / "f.json", {"ok": 2}) == 4)
    check("U6 write outside ROOT -> rc 4", rc_of(c.write_json_once, ext / "x.json", {"ok": 1}) == 4)
    # U7 GPU start gate (STEER #5) + device decision
    check("U7 free 4095 < 4096 -> wait", SD.can_start(0, 2, 4095.0)[0] is False)
    check("U7 free 4096 -> start", SD.can_start(0, 2, 4096.0)[0] is True)
    check("U7 cap reached -> wait", SD.can_start(2, 2, 20000.0)[0] is False)
    check("U7 cpu job (no guard) -> start", SD.can_start(0, 1, None)[0] is True)
    check("U7 need_mb(1) == 4096", c.need_mb(1) == SD.START_FREE_MB == 4096)
    check("U7 devcheck free 4000 -> cpu fallback", c.decide_device("auto", [(0, 4000.0, 24576.0)], "ok")["device"] == "cpu")
    check("U7 devcheck free 5000 -> cuda 0", c.decide_device("auto", [(0, 5000.0, 24576.0)], "ok")["device"] == "cuda")
    check("U7 --device cuda w/o VRAM -> rc 6", rc_of(c.decide_device, "cuda", [(0, 100.0, 24576.0)], "ok") == 6)
    # U8 inductive ensemble: a test row's score does not depend on the other test rows
    import heads0189d as hz
    g = c.rng(5, 1)
    te, fi = g.normal(size=(12, 2, 3)), g.normal(size=(30, 2, 3))
    full = hz.comb_inductive(te, fi)
    perm = g.permutation(12)
    check("U8 inductive (subset / permutation invariant)", np.allclose(hz.comb_inductive(te[perm], fi), full[perm], 0, 0)
          and np.allclose(hz.comb_inductive(te[:3], fi), full[:3], 0, 0))
    # U8b T5 finite-only bootstrap: degenerate (one-class) draws give NaN; CI80/CI90 must stay finite, no 95 % fields
    import score0189d as SC
    yy = np.zeros(60, int)
    yy[[0, 25, 45]] = 1                                         # one positive per site -> many one-class draws
    st_ = np.repeat(np.asarray(c.SITES), 20)
    sp = hz.sc.load_age_auc(None, prefer_vendor=True)
    dr = hz.sc.boot_draws(st_, n_boot=200, seed=c.BOOT_SEED)
    sa, sb = c.rng(9, 1).uniform(size=60), c.rng(9, 2).uniform(size=60)
    ba, bb = (hz.sc.arm_ssm_boot(sp, yy, x, np.full(60, 60.0), st_, dr) for x in (sa, sb))
    n_nan = int((~np.isfinite(ba["boot_ssm"])).sum())
    ct = SC._keep(hz.r165.contrast_ci80(ba, bb, "a", "b"))
    fin = all(x is not None and np.isfinite(x) for x in ct["ci80"] + ct["ci90"])
    check("U8b T5 degenerate draws -> finite CI80/CI90, 95 % fields stripped", n_nan > 0 and fin and
          "ci95" not in json.dumps(ct) and "97.5" not in json.dumps(ct), f"NaN draws {n_nan}/200")
    # U9 static hygiene over the package code
    code = {p.name: p.read_text() for p in sorted(HERE.glob("*.py")) if p.name != "selftest_0189d.py"}
    code["LAUNCH.sh"] = (HERE / "LAUNCH.sh").read_text()
    bad = [n for n, s in code.items() if re.search(r"(?<![\w.])hash\(", s)]
    check("U9 no builtin hash()", not bad, str(bad))
    bad = [n for n, s in code.items() if re.search(r"\brm\s+-|\bos\.remove\b|\bunlink\(|rmtree|\bos\.rmdir\b|\bmv\s", s)]
    check("U9 no rm / unlink / rmtree / mv", not bad, str(bad))
    bad = [n for n, s in code.items() if re.search(r"np\.random\.seed|random\.seed\(|RandomState", s)]
    check("U9 no global seeding (default_rng only)", not bad, str(bad))
    bad = [n for n, s in code.items() if re.search(r"CUBLAS_WORKSPACE_CONFIG=|environ\[\"CUBLAS", s)]
    check("U9 CUBLAS never force-exported (0150 setdefault kept)", not bad, str(bad))
    # U10 package pins
    vb = [k for k, v in c.PINS_A1["vendor_md5"].items() if c.md5(HERE / k) != v]
    check("U10 vendor md5 == pins_A1", not vb, str(vb[:3]))
    mb = [k for k, v in c.PINS_A1["manifest_parts"].items() if c.md5(HERE / "manifest" / k) != v]
    check("U10 manifest parts md5 == pins_A1", not mb)
    check("U10 DESIGN / pins locked md5", c.md5(HERE / "DESIGN.md") == c.PINS_A1["design_locked"]["DESIGN.md"]
          and c.md5(HERE / "pins.json") == c.PINS_A1["design_locked"]["pins.json"])
    big = sorted(p.name for p in HERE.glob("*") if p.is_file() and p.stat().st_size > 20480)
    check("U10 package top-level files <= 20 KB", not big, str(big))
    n_ok = sum(ok for _n, ok in RES)
    print(f"UNIT {n_ok}/{len(RES)} PASS", flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
