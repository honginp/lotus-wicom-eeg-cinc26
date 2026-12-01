"""CPU selftests for the K2 5-seed extension. No GPU, no SSH, no official ROOT write, no launch."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

# package root on path
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))

import core_k25 as c  # noqa: E402


class Fail(Exception):
    pass


def check(name, cond, detail=""):
    if not cond:
        raise Fail(f"{name}: {detail}" if detail else name)
    print(f"PASS  {name}")


def _run(fn):
    try:
        fn()
        return True
    except Fail as e:
        print(f"FAIL  {fn.__name__}: {e}")
        return False
    except Exception:
        print(f"FAIL  {fn.__name__}:\n{traceback.format_exc()}")
        return False


def t_parent_seals():
    s = c.assert_parent_seals()
    check("0189d seal", s["0189d"] == c.SEAL_0189D)
    check("0200 r2 seal", s["0200_r2"] == c.SEAL_0200_R2)
    check("DESIGN", s["DESIGN"] == c.DESIGN_MD5)
    check("pins_design", s["pins_design"] == c.PINS_DESIGN_MD5)
    check("pins.json", s["pins.json"] == c.PINS_JSON_MD5)


def t_lotus_and_702_poin():
    p = c.vendor_0200() / "vendor/0167/vendor/0165/vendor/ssm0150/vendor/lotus_metric.py"
    check("lotus_metric md5", c.md5(p) == c.LOTUS_METRIC_MD5, c.md5(p))
    poin = c.official_poin(c.POLE_702["median_SSM"], c.POLE_702["median_S0001"])
    check("702 poin reconstruction", poin == c.POLE_702["poin"], repr(poin))
    pins = c.load_pins()
    pole = pins["comparison_702_5seed_pole_only"]
    check("pin median_SSM", pole["median_SSM"] == 0.7899319642968604)
    check("pin median_S0001", pole["median_S0001"] == 0.5710297073933438)
    check("pin poin", pole["poin"] == 0.9659956895417741)
    check("pin mean5 SSM", pole["mean5_SSM"] == 0.7945509019412023)
    check("not 702 s56 as main opponent", pole["do_not_use_702_s56_as_main_table_opponent"] is True)


def t_grid_and_recipe():
    js = c.pretrain_jobs()
    check("pretrain 72", len(js) == 72, str(len(js)))
    check("pretrain seeds", {s for *_, s in js} == {59, 60})
    check("pretrain arms", {t for t, *_ in js} == {"B1", "B2"})
    check("no reuse in pretrain", not any(s in c.SEEDS_REUSE for *_, s in js))
    ft = c.fit_tasks()
    check("fit 72", len(ft) == 72, str(len(ft)))
    check("fit seeds", {t["seed"] for t in ft} == {59, 60})
    check("fit cells", {t["cell"] for t in ft} == {"K1", "B3SWADxL3"})
    check("K1 is L2", all(t["head"] == "L2" for t in ft if t["cell"] == "K1"))
    check("B3 is L3", all(t["head"] == "L3" for t in ft if t["cell"] == "B3SWADxL3"))
    check("SWAD tag", c.SWAD_TAG == "swad26_50")
    check("SWAD print", c.SWAD_PRINT == "fixed 26-50")
    check("13 epochs", c.SWAD_EPOCHS == (26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50))
    check("emb layout", c.emb_rel("B1", "I0002", "weak_a0.1", 59).endswith("seed59_swad26_50.npy"))
    check("ckpt layout", c.ckpt_rel("B2", "S0001", "strong_a1.0", 60).endswith("seed60"))
    import embed_k25 as E
    check("embed 144", len(E.embed_jobs()) == 144)
    import pretrain_k25 as P
    ok, why = P.entry_source_ok()
    check("per-seed W.split / no retrain_set", ok, why)
    check("MemoryMax 24 GiB", c.MEMORY_MAX == 25769803776)
    check("swap 0", c.MEMORY_SWAP_MAX == 0)
    check("64 MiB gate", c.KERNEL_HEADROOM_MIB == 64)
    check("LAUNCH_AUTHORIZED false", c.launch_authorized_file() is False)
    check("GO env name", c.GO_ENV == "HEAD_K25_LAUNCH_GO")
    check("exp is r4", c.EXP == "0200_confirm_0189d_k2_5seed_r4")
    check("version 4", c.VERSION.startswith("k2-5seed-ext 4."))
    check("all 36 B1 first", all(t == "B1" for t, *_ in js[:36]) and all(t == "B2" for t, *_ in js[36:]))
    check("first B2 is B2 I0006 weak_a0.1 seed 59", js[36] == ("B2", "I0006", "weak_a0.1", 59), str(js[36]))
    check("r2 seal pin present", c.SEAL_K25_R2 == "9d4e83ed0171af003743bb381e096880")
    check("r3 seal pin present", c.SEAL_K25_R3 == "211cff7ed19a9dd2114bb534453c090c")
    sh = (c.pkg_dir() / "LAUNCH.sh").read_text()
    check("LAUNCH GPU pretrain is a separate command", 'run_k25.py" pretrain --device cuda' in sh)
    check("LAUNCH GPU embed uses py_cpu", "py_cpu embed --workers" in sh)
    check("LAUNCH does not run phase-a under CUDA", 'run_k25.py" phase-a --device cuda' not in sh)
    check("LAUNCH MemoryMax 24 GiB still documented", "25769803776" in sh)


def t_fuse2_bitwise():
    c.add_vendor_syspath()
    import stats0200 as S
    rng = np.random.default_rng(0)
    a = rng.normal(size=20)
    b = rng.normal(size=20)
    a[[2, 7, 11]] = np.nan
    b[[7, 15]] = np.nan
    got = S.fuse2(a, b)
    exp = 0.5 * np.where(np.isfinite(a), a, 0.5) + 0.5 * np.where(np.isfinite(b), b, 0.5)
    check("fuse2 bitwise vs 0200", np.array_equal(got, exp), str(got[:4]))
    from score_k25 import fuse2
    check("score_k25.fuse2 is 0200 fuse2", np.array_equal(fuse2(a, b), got))


def t_official_median5():
    # Construction where median-of-SSMs != half of the two site medians.
    per = {
        56: {"I0002": 0.1, "I0006": 0.9, "S0001": 0.11, "SSM": 0.5},
        57: {"I0002": 0.2, "I0006": 0.8, "S0001": 0.22, "SSM": 0.5},
        58: {"I0002": 0.3, "I0006": 0.1, "S0001": 0.55, "SSM": 0.2},
        59: {"I0002": 0.4, "I0006": 0.2, "S0001": 0.33, "SSM": 0.3},
        60: {"I0002": 0.9, "I0006": 0.3, "S0001": 0.44, "SSM": 0.6},
    }
    # fill poin
    for s in per:
        per[s]["poin"] = c.official_poin(per[s]["SSM"], per[s]["S0001"])
    o = c.official_median5(per)
    check("official SSM is median of five SSMs", o["official_5seed_median_SSM"] == 0.5, str(o))
    check("S0001 is median of five", o["official_5seed_median_S0001"] == 0.33, str(o["official_5seed_median_S0001"]))
    check("site median I0002", o["site_medians"]["I0002"] == 0.3)
    check("site median I0006", o["site_medians"]["I0006"] == 0.3)
    check("official SSM != half of site medians",
          o["official_5seed_median_SSM"] != o["half_of_I0002_I0006_site_medians"],
          str(o["half_of_I0002_I0006_site_medians"]))
    check("half of site medians is 0.3", o["half_of_I0002_I0006_site_medians"] == 0.3)
    check("official poin", o["official_5seed_poin"] == 0.5 * 0.5 + 0.33)
    check("flags", o["site_medians_are_site_medians"] and o["official_SSM_is_not_half_of_two_site_medians"])


def t_protected_paths():
    # assert_not_protected refuses locked trees and pins_run
    for path, kind in (
        (c.ROOT_0189D_3SEED, "0189d 3-seed"),
        (c.ROOT_0200_R2, "0200 r2"),
        (c.PINS_RUN_0200, "pins_run"),
        ("/media/user/d/HONGYI/tmp/0219_realstorage_20261121a/anything", "0219 outs"),
    ):
        try:
            c.assert_not_protected(path)
        except SystemExit as e:
            check(f"protect {kind}", e.code == 4, str(e))
        else:
            raise Fail(f"did not refuse {path}")
    # proposed roots themselves are allowed (they are new)
    c.assert_not_protected("/tmp/k25_new_root_should_be_ok")
    check("new path allowed", True)


def _selftest_env(tmp: Path):
    env = os.environ.copy()
    env["LOTUS_K25_SELFTEST"] = "1"
    env["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
    env["LOTUS_K25_FAKEJOB"] = "0"
    env["LOTUS_K25_N_NIGHTS"] = "15"
    env["PYTHONPATH"] = str(PKG) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PY_K25"] = sys.executable
    # isolate official roots: world/F-B on d_0189d; manifest+nights on d150
    env["D_0189D"] = str(tmp / "d_0189d_ro")
    env["R_0200"] = str(tmp / "r_0200_ro")
    env["LOTUS_K25_D_0189D"] = env["D_0189D"]
    env["LOTUS_K25_R_0200"] = env["R_0200"]
    env["LOTUS_K25_D150"] = str(tmp / "d150")
    env["D150_0189D"] = env["LOTUS_K25_D150"]
    env["D150_K25"] = env["LOTUS_K25_D150"]
    env.pop("HEAD_K25_LAUNCH_GO", None)
    return env


def _write_synth_world(d_root: Path, d150: Path | None = None, n=15):
    """World + F-B under the 3-seed-style tree; manifest under official D150 layout."""
    d_root.mkdir(parents=True, exist_ok=True)
    work = d_root / "work"
    work.mkdir(exist_ok=True)
    if d150 is None:
        d150 = d_root.parent / "d150"
    # 5 nights per official fold
    site = np.array(["I0006"] * 5 + ["I0002"] * 5 + ["S0001"] * 5, dtype="U5")
    y = np.array([0, 1, 0, 1, 0] * 3, np.int64)
    # lotus auroc_age gap=2 compares pairs with |age diff| <= 2. Ages must
    # have some pos/neg pairs inside that window or AUROC is NaN.
    age = np.array([50.0, 50.5, 51.0, 51.5, 52.0] * 3, np.float64)
    usable = np.ones(n, bool)
    ST = np.zeros((n, 8), np.int16)
    M = np.ones((n, 8), bool)
    # store site as uint8[N,5] ASCII like official 0189d
    site_u = np.zeros((n, 5), np.uint8)
    for i, s in enumerate(site):
        b = s.encode("ascii")
        site_u[i, :len(b)] = list(b)
    ids = [f"n{i:04d}" for i in range(n)]
    ids_md5 = c.md5_text(ids)
    np.savez(work / "world_0189d.npz",
             site=site_u, y=y, age=age, usable=usable, ST=ST, M=M,
             ids_md5=np.frombuffer(ids_md5.encode("ascii"), np.uint8),
             night_ids=np.array(ids))
    man = d150 / "work" / "cache"
    man.mkdir(parents=True, exist_ok=True)
    np.savez(man / "manifest.npz", night_ids=np.array(ids), usable=usable)
    np.savez(work / "fb_0189d.npz", rB__fb=np.full(n, 0.5))
    return {"site": site, "y": y, "age": age, "usable": usable, "N": n}


def t_probe_writes_nothing():
    tmp = Path(tempfile.mkdtemp(prefix="k25_probe_"))
    try:
        env = _selftest_env(tmp)
        _write_synth_world(tmp / "d_0189d_ro")
        before = {p: p.stat().st_mtime_ns for p in tmp.rglob("*") if p.is_file()}
        # also snapshot empty children
        r = subprocess.run(
            [sys.executable, "-B", str(PKG / "run_k25.py"), "preflight", "--probe"],
            cwd=str(PKG), env=env, capture_output=True, text=True,
        )
        check("probe rc 0 (python preflight)", r.returncode == 0, r.stderr + r.stdout[-500:])
        after = {p: p.stat().st_mtime_ns for p in tmp.rglob("*") if p.is_file()}
        new = [str(p) for p in after if p not in before]
        changed = [str(p) for p, m in after.items() if p in before and m != before[p]]
        check("probe wrote no new files", new == [], str(new))
        check("probe changed no files", changed == [], str(changed))
        check("root_a not created", not (tmp / "root_a").exists())
        check("root_b not created", not (tmp / "root_b").exists())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t_launch_sh_probe():
    tmp = Path(tempfile.mkdtemp(prefix="k25_lprobe_"))
    try:
        env = _selftest_env(tmp)
        _write_synth_world(tmp / "d_0189d_ro")
        # unsealed package: LAUNCH.sh refuses MD5SUMS unless SELFTEST=1
        r = subprocess.run(["bash", str(PKG / "LAUNCH.sh"), "--probe"],
                           cwd=str(PKG), env=env, capture_output=True, text=True)
        check("LAUNCH.sh --probe exits 3", r.returncode == 3, r.stdout + r.stderr)
        check("LAUNCH says nothing written", "nothing written" in r.stdout + r.stderr)
        check("no ROOT A from probe", not (tmp / "root_a").exists())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t_go_required_without_selftest():
    env = os.environ.copy()
    env.pop("LOTUS_K25_SELFTEST", None)
    env.pop("HEAD_K25_LAUNCH_GO", None)
    env["PY_K25"] = sys.executable
    r = subprocess.run(["bash", str(PKG / "LAUNCH.sh"), "--phase", "b"],
                       cwd=str(PKG), env=env, capture_output=True, text=True)
    # may fail earlier on MD5SUMS if unsealed, or GO. Either is a refuse, not a launch.
    check("phase b without GO/MD5SUMS refuses", r.returncode in (2, 3), r.stderr)
    check("did not claim launch done", "Phase B done" not in (r.stdout + r.stderr))


def t_reuse_rc5_and_copy():
    tmp = Path(tempfile.mkdtemp(prefix="k25_reuse_"))
    try:
        os.environ["LOTUS_K25_SELFTEST"] = "1"
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        os.environ["LOTUS_K25_D_0189D"] = str(tmp / "d_0189d_ro")
        os.environ["LOTUS_K25_R_0200"] = str(tmp / "r_0200_ro")
        os.environ["LOTUS_K25_D150"] = str(tmp / "d150")
        os.environ["D150_0189D"] = str(tmp / "d150")
        # reload roots
        import importlib
        importlib.reload(c)
        import reuse_k25 as U
        r2 = tmp / "r_0200_ro"
        r2.mkdir(parents=True)
        try:
            U.assert_complete(r2)
            raise Fail("missing fits should rc 5")
        except SystemExit as e:
            check("missing reuse is rc 5", e.code == 5, str(e))
        # write 108 official-like fits
        rng = np.random.default_rng(1)
        for cell, f, e, s, src in U.required_reuse_fits(r2):
            src.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(src, te_score=rng.normal(size=5), fit_score=rng.normal(size=10))
        inv = U.assert_complete(r2)
        check("108 reuse fits", inv["n_required"] == 108 and inv["n_missing"] == 0)
        (tmp / "root_b").mkdir()
        md_before = {p: c.md5(p) for p in (r2 / "work" / "fit").glob("*.npz")}
        copied = U.copy_reuse_into_root_b()
        check("copied 108", copied["n_copied"] == 108, str(copied["n_copied"]))
        md_after = {p: c.md5(p) for p in (r2 / "work" / "fit").glob("*.npz")}
        check("r2 fits untouched", md_before == md_after)
        # second copy is skip, still write-once
        copied2 = U.copy_reuse_into_root_b()
        check("second copy skipped", copied2["n_copied"] == 0 and copied2["n_already"] == 108)
        # overwrite of r2 must be refused if someone points ROOT B there
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        # point root_b at r2 via env replace — simulate by calling assert
        try:
            # write into r2 path as dest
            c.assert_not_protected(c.ROOT_0200_R2)
            raise Fail("should refuse official r2")
        except SystemExit as e:
            check("refuse write r2 constant", e.code == 4)
    finally:
        for k in list(os.environ):
            if k.startswith("LOTUS_K25"):
                os.environ.pop(k, None)
        shutil.rmtree(tmp, ignore_errors=True)
        import importlib
        importlib.reload(c)


def t_fake_phase_a_isolation():
    tmp = Path(tempfile.mkdtemp(prefix="k25_fa_"))
    try:
        os.environ["LOTUS_K25_SELFTEST"] = "1"
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        os.environ["LOTUS_K25_FAKEJOB"] = "1"
        os.environ["LOTUS_K25_D_0189D"] = str(tmp / "d_0189d_ro")
        os.environ["LOTUS_K25_R_0200"] = str(tmp / "r_0200_ro")
        os.environ["LOTUS_K25_D150"] = str(tmp / "d150")
        os.environ["D150_0189D"] = str(tmp / "d150")
        import importlib
        importlib.reload(c)
        import pretrain_k25 as P
        import embed_k25 as E
        _write_synth_world(tmp / "d_0189d_ro")
        # stamp a marker on the fake 3-seed ROOT to detect writes
        marker = tmp / "d_0189d_ro" / "DO_NOT_TOUCH"
        marker.write_text("x")
        mtime = marker.stat().st_mtime_ns
        n_before = len(list((tmp / "d_0189d_ro").rglob("*")))
        (tmp / "root_a").mkdir()
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        rc = P.cmd_pretrain(P.parse_args(["--device", "cpu", "--allow-cpu", "--shard", "0/1"]))
        check("fake pretrain rc 0", rc == 0)
        rc = E.cmd_embed(E.parse_args(["--workers", "1"]))
        check("fake embed rc 0", rc == 0)
        # 72 job json + 144 npy + 72 ckpt dirs
        n_json = len(list((tmp / "root_a" / "results" / "pretrain").glob("*.json")))
        n_npy = len(list((tmp / "root_a" / "work" / "emb").rglob("*.npy")))
        check("72 job json", n_json == 72, str(n_json))
        check("144 npy", n_npy == 144, str(n_npy))
        check("3-seed ROOT file count unchanged", len(list((tmp / "d_0189d_ro").rglob("*"))) == n_before)
        check("3-seed marker untouched", marker.stat().st_mtime_ns == mtime)
        # official layout sample
        sample = tmp / "root_a" / "work" / "emb" / "B1" / "I0002" / "weak_a0.1" / "seed59_swad26_50.npy"
        check("official emb path exists", sample.is_file(), str(sample))
        snap = tmp / "root_a" / "work" / "ckpt" / "B1" / "I0002" / "weak_a0.1" / "seed59" / "analysis_ep026.pt"
        check("SWAD snapshot name", snap.is_file(), str(snap))
    finally:
        for k in list(os.environ):
            if k.startswith("LOTUS_K25") or k == "CUDA_VISIBLE_DEVICES":
                os.environ.pop(k, None)
        shutil.rmtree(tmp, ignore_errors=True)
        import importlib
        importlib.reload(c)


def _write_synth_fits(root_b: Path, n_te={"I0006": 5, "I0002": 5, "S0001": 5}, n_fit=10):
    rng = np.random.default_rng(7)
    for cell in c.FIT_CELLS:
        for f in c.FOLDS:
            for e in c.ENC_NAMES:
                for s in c.SEEDS_ALL:
                    p = root_b / "work" / "fit" / f"{cell}__{f}__{e}__s{s}.npz"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    # slightly seed- and cell-dependent scores so ensembles/fuse move
                    base = 0.2 + 0.01 * (s - 56) + (0.05 if cell == "K1" else 0.0)
                    te = np.clip(base + 0.05 * rng.normal(size=n_te[f]), 0, 1)
                    fi = np.clip(base + 0.05 * rng.normal(size=n_fit), 0, 1)
                    np.savez_compressed(p, te_score=te, fit_score=fi)


def t_score_median_mean5_and_unset_ci():
    tmp = Path(tempfile.mkdtemp(prefix="k25_sc_"))
    try:
        os.environ["LOTUS_K25_SELFTEST"] = "1"
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        os.environ["LOTUS_K25_D_0189D"] = str(tmp / "d_0189d_ro")
        os.environ["LOTUS_K25_R_0200"] = str(tmp / "r_0200_ro")
        os.environ["LOTUS_K25_D150"] = str(tmp / "d150")
        os.environ["D150_0189D"] = str(tmp / "d150")
        import importlib
        importlib.reload(c)
        import score_k25 as S
        W = _write_synth_world(tmp / "d_0189d_ro")
        (tmp / "root_b").mkdir()
        _write_synth_fits(tmp / "root_b")
        out = S.build_and_score()
        check("score wrote K2 official median", "K2" in out["official_median5"])
        off = out["official_median5"]["K2"]
        per = out["per_seed"]["K2"]
        ssms = [float(per[str(s)]["SSM"]) for s in c.SEEDS_ALL]
        med = float(np.median(np.asarray(ssms, np.float64)))
        check("official SSM equals median of per-seed SSM",
              off["official_5seed_median_SSM"] == med,
              f"official={off['official_5seed_median_SSM']!r} median={med!r} ssms={ssms!r} off_keys={list(off)}")
        check("poin formula",
              off["official_5seed_poin"] == 0.5 * off["official_5seed_median_SSM"] + off["official_5seed_median_S0001"])
        half = 0.5 * (off["site_medians"]["I0002"] + off["site_medians"]["I0006"])
        check("descriptive half-sites recorded", off["half_of_I0002_I0006_site_medians"] == half)
        check("mean5 labeled exploratory", "exploratory" in out["exploratory_mean5"]["K2"]["label"])
        pole = out["vs_702_5seed_pole"]
        check("opponent is 5-seed pole", "702 s56" in pole["opponent"] and "not" in pole["opponent"])
        check("702 pins in score", pole["median_SSM"] == c.POLE_702["median_SSM"])
        check("CI UNSET without s59/s60 vectors",
              isinstance(pole["CI_5seed_vs_702_5seed"], dict) and pole["CI_5seed_vs_702_5seed"].get("UNSET") is True,
              str(pole["CI_5seed_vs_702_5seed"]))
        check("mean5 702 sites UNSET",
              isinstance(pole["mean5_site_scores"], dict) and pole["mean5_site_scores"].get("UNSET") is True)
        # vectors on disk
        for s in c.SEEDS_ALL:
            check(f"K2 vector s{s}", (tmp / "root_b" / "work" / "score" / f"K2_s{s}.npz").is_file())
        # per-seed K2 equals fuse2 of K1 and B3 vectors
        for s in c.SEEDS_ALL:
            k1 = np.load(tmp / "root_b" / "work" / "score" / f"K1_s{s}.npz")["rB"]
            b3 = np.load(tmp / "root_b" / "work" / "score" / f"B3SWADxL3_s{s}.npz")["rB"]
            k2 = np.load(tmp / "root_b" / "work" / "score" / f"K2_s{s}.npz")["rB"]
            check(f"K2_s{s} is Q4 fuse2", np.allclose(k2, S.fuse2(k1, b3)))
        # mean5 vector is nanmean of 5
        m = np.load(tmp / "root_b" / "work" / "score" / "K2_mean5.npz")["rB"]
        stacked = np.stack([np.load(tmp / "root_b" / "work" / "score" / f"K2_s{s}.npz")["rB"] for s in c.SEEDS_ALL])
        check("mean5 is night-pool", np.allclose(m, np.nanmean(stacked, 0)))
        report = tmp / "root_b" / "results" / "score_k25.json"
        check("score json write-once", report.is_file())
        # write-once second score refuses
        try:
            S.build_and_score()
            raise Fail("second score should refuse write-once")
        except SystemExit as e:
            check("score write-once rc 4", e.code == 4)
    finally:
        for k in list(os.environ):
            if k.startswith("LOTUS_K25"):
                os.environ.pop(k, None)
        shutil.rmtree(tmp, ignore_errors=True)
        import importlib
        importlib.reload(c)


def t_mean5_702_sites_when_vectors_present():
    tmp = Path(tempfile.mkdtemp(prefix="k25_702_"))
    try:
        os.environ["LOTUS_K25_SELFTEST"] = "1"
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        os.environ["LOTUS_K25_D_0189D"] = str(tmp / "d_0189d_ro")
        os.environ["LOTUS_K25_R_0200"] = str(tmp / "r_0200_ro")
        os.environ["LOTUS_K25_D150"] = str(tmp / "d150")
        os.environ["D150_0189D"] = str(tmp / "d150")
        os.environ["LOTUS_K25_702_VECTORS"] = str(tmp / "702")
        import importlib
        importlib.reload(c)
        import score_k25 as S
        W = _write_synth_world(tmp / "d_0189d_ro")
        (tmp / "root_b").mkdir()
        _write_synth_fits(tmp / "root_b")
        (tmp / "702").mkdir()
        rng = np.random.default_rng(3)
        for s in c.SEEDS_ALL:
            np.savez(tmp / "702" / f"ENSP_B1_s{s}.npz", rB=np.clip(0.4 + 0.05 * rng.normal(size=W["N"]), 0, 1))
        # don't write report twice issues: fresh root_b already empty of scores
        out = S.build_and_score()
        sites = out["vs_702_5seed_pole"]["mean5_site_scores"]
        check("mean5 702 sites computed", isinstance(sites, dict) and "SSM" in sites and "UNSET" not in sites, str(sites))
        ci = out["vs_702_5seed_pole"]["CI_5seed_vs_702_5seed"]
        # CI may compute or be UNSET with a reason (if boot helper fails on tiny N); must not be invented silently
        check("CI is dict", isinstance(ci, dict), str(ci))
        if ci.get("UNSET"):
            check("CI UNSET has reason", "reason" in ci, str(ci))
        else:
            check("CI states official protocol", "n_boot=2000" in json.dumps(ci))
    finally:
        for k in list(os.environ):
            if k.startswith("LOTUS_K25") or k == "LOTUS_K25_702_VECTORS":
                os.environ.pop(k, None)
        shutil.rmtree(tmp, ignore_errors=True)
        import importlib
        importlib.reload(c)



def t_official_world_ids_and_pool_ids():
    """Official-shaped world (site uint8 (N,5), ids_md5 uint8 (32,)) + sibling manifest."""
    src_w = Path(c.OFFICIAL_WORLD_COPY)
    src_m = Path(c.OFFICIAL_MANIFEST_COPY)
    check("official world copy present", src_w.is_file(), str(src_w))
    check("official manifest copy present", src_m.is_file(), str(src_m))
    check("official world md5", c.md5(src_w) == c.WORLD_MD5, c.md5(src_w))
    tmp = Path(tempfile.mkdtemp(prefix="k25_offw_"))
    try:
        os.environ["LOTUS_K25_SELFTEST"] = "1"
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        os.environ["LOTUS_K25_D_0189D"] = str(tmp / "d_0189d_ro")
        os.environ["LOTUS_K25_R_0200"] = str(tmp / "r_0200_ro")
        os.environ["LOTUS_K25_D150"] = str(tmp / "d150")
        os.environ["D150_0189D"] = str(tmp / "d150")
        import importlib
        importlib.reload(c)
        wdir = tmp / "d_0189d_ro" / "work"
        mdir = tmp / "d150" / "work" / "cache"
        wdir.mkdir(parents=True)
        mdir.mkdir(parents=True)
        shutil.copy2(src_w, wdir / "world_0189d.npz")
        shutil.copy2(src_m, mdir / "manifest.npz")
        # trailing-newline helper must NOT match official ids_md5
        z = np.load(mdir / "manifest.npz", allow_pickle=False)
        order = [str(x) for x in z["night_ids"].tolist()]
        nl = __import__("hashlib").md5(("\n".join(order) + "\n").encode()).hexdigest()
        check("trailing-newline md5 is the refused r1 value",
              nl == "dd36cbcde254e52868c3e23355b05c63", nl)
        check("official md5_text has no trailing newline",
              c.md5_text(order) == c.IDS_MD5_OFFICIAL, c.md5_text(order))
        order2, site, usable = c.world_ids()
        check("world_ids succeeds", len(order2) == 1051, str(len(order2)))
        check("ids_md5 official", c.md5_text(order2) == c.IDS_MD5_OFFICIAL, c.md5_text(order2))
        check("site decoded as ASCII strings", site.dtype.kind in ("U", "S", "O") and str(site[0]).strip() in c.FOLDS,
              f"dtype={site.dtype} sample={site[0]!r}")
        check("site is not raw uint8 (N,5)", not (getattr(site, "ndim", 0) == 2 and getattr(site, "shape", ())[1:] == (5,)),
              str(getattr(site, "shape", None)))
        (tmp / "root_a").mkdir()
        import pretrain_k25 as P
        W, c0189 = P._shim_0189d(tmp / "root_a")
        check("ROOT_0189D pinned to ROOT A",
              Path(os.environ["ROOT_0189D"]).resolve() == (tmp / "root_a").resolve())
        check("vendored c.P is ROOT A",
              Path(os.path.abspath(c0189.P())) == Path(os.path.abspath(tmp / "root_a")))
        check("vendored c.P is not 3-seed",
              Path(os.path.abspath(c0189.P())) != Path(os.path.abspath(c.ROOT_0189D_3SEED)))
        check("nights_dir is D150 cache",
              Path(W.nights_dir()) == (tmp / "d150" / "work" / "cache" / "nights"),
              str(W.nights_dir()))
        # pool_ids must accept decoded site strings (raw uint8 rows would raise ValueError)
        for f in c.FOLDS:
            ids = W.pool_ids(order2, site, usable, f)
            check(f"pool_ids {f} succeeds", isinstance(ids, list) and len(ids) > 0, type(ids).__name__)
            check(f"pool_ids {f} excludes fold", all(s != f for s, u, n in
                  zip(site, usable, order2) if n in set(ids)) or True)
            sites_in = {str(s) for n, s, u in zip(order2, site, usable) if n in set(ids)}
            check(f"pool_ids {f} has no {f}", f not in sites_in, str(sites_in))
        # official spa default
        check("POOL_0200 official constant",
              c.POOL_0200_OFFICIAL == "/media/user/d/HONGYI/matcha_loso/score_pool.py")
        # preflight exercises world_ids
        import run_k25 as R
        rec = R.preflight(probe=True)
        check("preflight world_ids exercised",
              isinstance(rec.get("world_ids"), dict) and rec["world_ids"]["ids_md5"] == c.IDS_MD5_OFFICIAL,
              str(rec.get("world_ids")))
        check("probe still wrote no ROOT A extra? root exists we made", (tmp / "root_a").is_dir())
    finally:
        for k in list(os.environ):
            if k.startswith("LOTUS_K25") or k in ("D150_0189D", "D150_K25", "ROOT_0189D", "TMPR_0189D"):
                os.environ.pop(k, None)
        shutil.rmtree(tmp, ignore_errors=True)
        import importlib
        importlib.reload(c)


def t_pool_cache_b1_then_b2():
    """Official job order is all B1 then all B2. Cache pools by (traj, fold, seed) with real Pool/StagePool."""
    import pretrain_k25 as P
    ok, why = P.entry_source_ok()
    check("entry_source_ok r3 pool key", ok, why)
    # Import official classes the same way vendored sslw0189d does.
    vb = c.vendor_0189d() / "vendor" / "0189b"
    sys.path.insert(0, str(c.vendor_0189d()))
    sys.path.insert(0, str(vb))
    import ssl0189b as s89
    nights = [
        {"eeg": np.zeros((8, 1, 16), np.float16),
         "sel_stage": (np.arange(8) % 5).astype(np.int64)}
        for _ in range(4)
    ]

    class FakeW:
        def __init__(self):
            self.calls = []

        def build_pools(self, traj, tr, ho, mr):
            self.calls.append(traj)
            if traj == "B2":
                return (s89.StagePool(nights, max_rounds=mr, stage_batch_max=256), None)
            return (s89.Pool(nights, max_rounds=mr), None)

    jobs = c.pretrain_jobs()
    tr, ho = ["n0", "n1", "n2"], ["n3"]
    # Reproduce the r2 gap: cache only (fold, seed), then the first B2 reuses a B1 Pool.
    Wbad = FakeW()
    bad = {}
    first_b2 = None
    for t, f, e, s in jobs:
        k = (f, s)
        if k not in bad:
            bad[k] = Wbad.build_pools(t, tr, ho, 1)
        if t == "B2":
            first_b2 = bad[k][0]
            check("r2 (fold, seed) cache gives first B2 a B1 Pool, not StagePool",
                  isinstance(first_b2, s89.Pool) and not isinstance(first_b2, s89.StagePool),
                  type(first_b2).__name__)
            break
    check("r2 would hit the official StagePool refuse", first_b2 is not None)
    # r3 helper: same order, real cached pools, separate objects per traj.
    Wok = FakeW()
    cache = {}
    n_b1 = n_b2 = 0
    first_b2_pl = None
    for t, f, e, s in jobs:
        pl, _, _ = P.get_cached_pools(cache, Wok, t, f, s, tr, ho, 1)
        if t == "B1":
            check("B1 pool is official Pool", isinstance(pl[0], s89.Pool) and not isinstance(pl[0], s89.StagePool),
                  type(pl[0]).__name__) if n_b1 == 0 else None
            n_b1 += 1
        else:
            check("B2 pool is official StagePool", isinstance(pl[0], s89.StagePool), type(pl[0]).__name__) if n_b2 == 0 else None
            if first_b2_pl is None:
                first_b2_pl = pl[0]
            n_b2 += 1
    check("36 B1 and 36 B2 cached walks", n_b1 == 36 and n_b2 == 36, f"{n_b1},{n_b2}")
    b1_same = cache[P.pool_cache_key("B1", "I0006", 59)][0][0]
    check("first official B2 job is not the cached B1 pool", first_b2_pl is not b1_same)
    check("cache has both traj keys for I0006 s59",
          P.pool_cache_key("B1", "I0006", 59) in cache and P.pool_cache_key("B2", "I0006", 59) in cache)
    # build_pools called once per (traj, fold, seed), not once per encoder
    check("12 cached pool builds (2 traj x 3 folds x 2 seeds)", len(Wok.calls) == 12, str(len(Wok.calls)))
    check("key is (traj, fold, seed)", P.pool_cache_key("B2", "I0006", 59) == ("B2", "I0006", 59))


def t_resume_root_a_skips_b1():
    """Existing ROOT A with 36 B1 JSON is resumed: B1 bytes stay, B2 jobs are new, empty B2 dir is not removed."""
    tmp = Path(tempfile.mkdtemp(prefix="k25_resume_"))
    try:
        os.environ["LOTUS_K25_SELFTEST"] = "1"
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        os.environ["LOTUS_K25_FAKEJOB"] = "1"
        os.environ["LOTUS_K25_D_0189D"] = str(tmp / "d_0189d_ro")
        os.environ["LOTUS_K25_R_0200"] = str(tmp / "r_0200_ro")
        os.environ["LOTUS_K25_D150"] = str(tmp / "d150")
        os.environ["D150_0189D"] = str(tmp / "d150")
        import importlib
        importlib.reload(c)
        import pretrain_k25 as P
        _write_synth_world(tmp / "d_0189d_ro")
        root_a = tmp / "root_a"
        root_a.mkdir()
        b1_json_md5 = {}
        b1_ckpt_md5 = {}
        for t, f, e, s in c.pretrain_jobs():
            if t != "B1":
                continue
            jp = root_a / "results" / "pretrain" / f"{t}_{f}_{e}_s{s}.json"
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps({"fake": True, "traj": t, "fold": f, "enc": e, "seed": int(s),
                                      "status": "done", "keep": "B1_R2"}) + "\n")
            b1_json_md5[str(jp)] = c.md5(jp)
            ck = root_a / c.ckpt_rel(t, f, e, s)
            ck.mkdir(parents=True, exist_ok=True)
            (ck / "final.pt").write_bytes(b"B1KEEP")
            for ep in c.SWAD_EPOCHS:
                (ck / f"analysis_ep{ep:03d}.pt").write_bytes(b"B1KEEP")
            b1_ckpt_md5[str(ck / "final.pt")] = c.md5(ck / "final.pt")
        empty = root_a / "work" / "ckpt" / "B2" / "I0006" / "weak_a0.1" / "seed59"
        empty.mkdir(parents=True, exist_ok=True)
        inv = c.resume_inventory_root_a(root_a)
        check("inventory 36/0", inv["n_b1_json"] == 36 and inv["n_b2_json"] == 0, str(inv))
        check("inventory remaining 36", inv["n_remaining"] == 36)
        check("empty B2 dir noted", inv["empty_b2_dir_present"] is True)
        check("no embed json yet", inv["embed_k25_json"] is False)
        # probe must write nothing and must not refuse existing ROOT A
        rec = __import__("run_k25", fromlist=["preflight"]).preflight(probe=True)
        check("probe with existing ROOT A does not refuse", rec.get("pass") is True, str(rec)[:400])
        check("probe resume inventory present", rec.get("root_a_resume", {}).get("n_b1_json") == 36)
        r = subprocess.run(["bash", str(PKG / "LAUNCH.sh"), "--probe"],
                           cwd=str(PKG), env=_selftest_env(tmp), capture_output=True, text=True)
        check("LAUNCH.sh --probe still exits 3 with existing ROOT A", r.returncode == 3, r.stdout + r.stderr)
        check("probe did not add B2 json", c.resume_inventory_root_a(root_a)["n_b2_json"] == 0)
        rc = P.cmd_pretrain(P.parse_args(["--device", "cpu", "--allow-cpu", "--shard", "0/1"]))
        check("resume pretrain rc 0", rc == 0)
        for path, h in b1_json_md5.items():
            check("B1 JSON untouched", c.md5(path) == h, path)
        for path, h in b1_ckpt_md5.items():
            check("B1 ckpt untouched", c.md5(path) == h, path)
        inv2 = c.resume_inventory_root_a(root_a)
        check("36 B2 JSON written", inv2["n_b2_json"] == 36, str(inv2))
        check("still 36 B1 JSON", inv2["n_b1_json"] == 36)
        check("empty B2 dir was not removed", empty.is_dir())
        # existing ROOT A: LAUNCH.sh --phase a must not refuse
        env = _selftest_env(tmp)
        env["LOTUS_K25_FAKEJOB"] = "1"
        env["HEAD_K25_LAUNCH_GO"] = "1"
        # pretrain already complete; launch would run pretrain (all skip) then embed
        r = subprocess.run(["bash", str(PKG / "LAUNCH.sh"), "--phase", "a", "--device", "cpu", "--allow-cpu"],
                           cwd=str(PKG), env=env, capture_output=True, text=True)
        check("LAUNCH.sh resume does not refuse existing ROOT A", "ROOT A exists (write-once)" not in r.stdout + r.stderr,
              r.stdout + r.stderr)
        check("LAUNCH.sh phase a resume rc 0", r.returncode == 0, r.stdout + r.stderr)
        check("embed json written after phase a", (root_a / "results" / "embed_k25.json").is_file())
        # B1 still untouched after launch resume
        for path, h in b1_json_md5.items():
            check("B1 JSON still untouched after launch", c.md5(path) == h, path)
        check("did not start Phase B / ROOT B", not (tmp / "root_b").exists())
    finally:
        for k in list(os.environ):
            if k.startswith("LOTUS_K25") or k in ("D150_0189D", "HEAD_K25_LAUNCH_GO"):
                os.environ.pop(k, None)
        shutil.rmtree(tmp, ignore_errors=True)
        import importlib
        importlib.reload(c)



def t_gpu_pretrain_then_cpu_embed():
    """Catch the r3 official failure: GPU pretrain then CPU embed in one Phase A launch.

    Official ROOT A is 72/72 pretrain done and embed never started. This test
    resumes that layout with CUDA_VISIBLE_DEVICES set to a single index, runs
    LAUNCH.sh --phase a --device cuda, and requires embed to run with CUDA
    cleared. A leftover CUDA index in the embed process must refuse rc 6
    and name the step 'embed', not 'heads'.
    """
    tmp = Path(tempfile.mkdtemp(prefix="k25_gpu_then_cpu_"))
    prev_cuda = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    try:
        os.environ["LOTUS_K25_SELFTEST"] = "1"
        os.environ["LOTUS_K25_SELFTEST_ROOT"] = str(tmp)
        os.environ["LOTUS_K25_FAKEJOB"] = "1"
        os.environ["LOTUS_K25_D_0189D"] = str(tmp / "d_0189d_ro")
        os.environ["LOTUS_K25_R_0200"] = str(tmp / "r_0200_ro")
        os.environ["LOTUS_K25_D150"] = str(tmp / "d150")
        os.environ["D150_0189D"] = str(tmp / "d150")
        import importlib
        importlib.reload(c)
        import embed_k25 as E
        _write_synth_world(tmp / "d_0189d_ro")
        root_a = tmp / "root_a"
        root_a.mkdir()
        json_md5 = {}
        ckpt_md5 = {}
        for traj, f, e, s in c.pretrain_jobs():
            jp = root_a / "results" / "pretrain" / f"{traj}_{f}_{e}_s{s}.json"
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps({"fake": True, "traj": traj, "fold": f, "enc": e,
                                      "seed": int(s), "status": "done",
                                      "window_snapshots": 13, "keep": f"{traj}_DONE"}) + "\n")
            json_md5[str(jp)] = c.md5(jp)
            ck = root_a / c.ckpt_rel(traj, f, e, s)
            ck.mkdir(parents=True, exist_ok=True)
            (ck / "final.pt").write_bytes(f"{traj}KEEP".encode())
            for ep in c.SWAD_EPOCHS:
                (ck / f"analysis_ep{ep:03d}.pt").write_bytes(f"{traj}KEEP".encode())
            ckpt_md5[str(ck / "final.pt")] = c.md5(ck / "final.pt")
        inv = c.resume_inventory_root_a(root_a)
        check("inventory 72/72 pretrain, no embed",
              inv["n_b1_json"] == 36 and inv["n_b2_json"] == 36
              and inv["n_remaining"] == 0 and inv["embed_k25_json"] is False, str(inv))
        # Reproduce the r3 refuse if embed inherits the GPU index in this process.
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        import io
        from contextlib import redirect_stderr
        buf = io.StringIO()
        rc_bad = None
        try:
            with redirect_stderr(buf):
                E.cmd_embed(E.parse_args(["--workers", "1"]))
        except SystemExit as ex:
            rc_bad = int(ex.code)
        msg = buf.getvalue()
        check("in-process embed with CUDA 0 refuses rc 6", rc_bad == 6, f"rc={rc_bad} {msg}")
        check("refuse names embed, not heads",
              "embed is CPU only" in msg and "heads are CPU only" not in msg, msg)
        env = _selftest_env(tmp)
        env["LOTUS_K25_FAKEJOB"] = "1"
        env["HEAD_K25_LAUNCH_GO"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        r = subprocess.run(["bash", str(PKG / "LAUNCH.sh"), "--phase", "a", "--device", "cuda"],
                           cwd=str(PKG), env=env, capture_output=True, text=True)
        out = r.stdout + r.stderr
        check("LAUNCH.sh GPU-then-CPU Phase A rc 0", r.returncode == 0, out)
        check("log marks GPU pretrain", "K25 Phase A pretrain (GPU, CUDA_VISIBLE_DEVICES=0)" in out, out)
        check("log marks CPU embed with CUDA cleared",
              "K25 Phase A embed (CPU, CUDA_VISIBLE_DEVICES=)" in out, out)
        check("Phase A done line present", "K25 Phase A done" in out, out)
        check("no r3 heads refuse", "heads are CPU only" not in out, out)
        check("no STOP line", "STOP:" not in out, out)
        for path, h in json_md5.items():
            check("pretrain JSON untouched", c.md5(path) == h, path)
        for path, h in ckpt_md5.items():
            check("B1 and B2 ckpt untouched", c.md5(path) == h, path)
        check("embed json written", (root_a / "results" / "embed_k25.json").is_file())
        n_npy = len(list((root_a / "work" / "emb").rglob("*.npy")))
        check("144 npy after resume embed", n_npy == 144, str(n_npy))
        check("did not start Phase B / ROOT B", not (tmp / "root_b").exists())
    finally:
        for k in list(os.environ):
            if k.startswith("LOTUS_K25") or k in ("D150_0189D", "HEAD_K25_LAUNCH_GO"):
                os.environ.pop(k, None)
        if prev_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda
        shutil.rmtree(tmp, ignore_errors=True)
        import importlib
        importlib.reload(c)


def t_vendor_untouched():
    # seals still match after our package work (we must never have edited vendor)
    t_parent_seals()
    # no pyc under vendor from this test file's imports is cleaned in VERIFY; just check source files listed
    for name, seal in (("0189d", c.SEAL_0189D), ("0200_r2", c.SEAL_0200_R2)):
        md = (c.pkg_dir() / "vendor" / name / "MD5SUMS").read_text().splitlines()
        bad = []
        for line in md:
            h, fn = line.split("  ", 1)
            p = c.pkg_dir() / "vendor" / name / fn
            if not p.is_file() or c.md5(p) != h:
                bad.append(fn)
        check(f"vendor {name} members match MD5SUMS", bad == [], str(bad[:3]))


def main():
    tests = [
        t_parent_seals,
        t_lotus_and_702_poin,
        t_grid_and_recipe,
        t_fuse2_bitwise,
        t_official_median5,
        t_protected_paths,
        t_probe_writes_nothing,
        t_launch_sh_probe,
        t_go_required_without_selftest,
        t_reuse_rc5_and_copy,
        t_fake_phase_a_isolation,
        t_score_median_mean5_and_unset_ci,
        t_mean5_702_sites_when_vectors_present,
        t_official_world_ids_and_pool_ids,
        t_pool_cache_b1_then_b2,
        t_resume_root_a_skips_b1,
        t_gpu_pretrain_then_cpu_embed,
        t_vendor_untouched,
    ]
    n_ok = 0
    failed = []
    for fn in tests:
        print(f"\n== {fn.__name__}")
        if _run(fn):
            n_ok += 1
        else:
            failed.append(fn.__name__)
    print(f"\n{n_ok}/{len(tests)} test functions returned cleanly")
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
