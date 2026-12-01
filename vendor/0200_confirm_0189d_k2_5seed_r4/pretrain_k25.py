"""Phase A: 0189d-style pretrain for B1 and B2, seeds 59 and 60 only.
Writes to the new 0189d-ext ROOT. Never writes the locked 0189d 3-seed ROOT.
Per-seed W.split is kept at the job-loop call site (same as 0189d / 0211 wrap)."""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import core_k25 as c

# Vendored 0189d modules are imported only after sys.path is extended, and only inside commands.


def assert_not_forbidden_entry() -> None:
    ok, why = entry_source_ok()
    if not ok:
        c.refuse(f"pretrain_k25 entry check failed: {why}", 7)


def entry_source_ok():
    import ast
    src = Path(__file__).read_text(encoding="utf-8")
    need = "tr, ho = W.split(W.pool_ids(order, site, usable, f), f, s)"
    if need not in src:
        return False, "missing per-seed W.split call site"
    tree = ast.parse(src)
    forbidden = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            parts = []
            cur = fn
            name = ""
            if isinstance(fn, ast.Attribute):
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                name = ".".join(reversed(parts))
            elif isinstance(fn, ast.Name):
                name = fn.id
            if name in ("retrain_set", "lineage0189d.retrain_set", "L.retrain_set",
                        "run_0150", "run0189b"):
                forbidden.add(name)
    if forbidden:
        return False, "forbidden calls: " + ",".join(sorted(forbidden))
    js = c.pretrain_jobs()
    if len(js) != 72:
        return False, f"grid size {len(js)} != 72"
    seeds = {s for *_, s in js}
    if seeds != set(c.SEEDS_NEW):
        return False, f"grid seeds {seeds}"
    arms = {t for t, *_ in js}
    if arms != set(c.ARMS):
        return False, f"grid arms {arms}"
    if any(s in c.SEEDS_REUSE for *_, s in js):
        return False, "reuse seeds leaked into pretrain grid"
    legacy = "pools[" + "(f, s)]"
    legacy2 = "pools[" + "(f,s)]"
    if legacy in src or legacy2 in src:
        return False, "r2 pool cache key (fold, seed) must not remain; cache by (traj, fold, seed)"
    if "W.build_pools(t," not in src:
        return False, "build_pools must be called with traj t"
    if "pools[(t, f, s)]" not in src and "pool_cache_key(" not in src:
        return False, "pool cache must be keyed by (traj, fold, seed)"
    return True, need


def _shim_0189d(out_root: Path):
    """Redirect 0189d writes to the new ROOT A. Pin ROOT_0189D so vendored c.P cannot hit the 3-seed ROOT.
    Nights and manifest stay on official D150 via D150_0189D (W.nights_dir = c.D(...))."""
    c.pin_0189d_write_root(out_root)
    sys.path.insert(0, str(c.vendor_0189d()))
    import sslw0189d as W
    import core0189d as c0189
    c.assert_0189d_write_pin(c0189, out_root)
    W.SHIM["out_root"] = str(out_root)
    W.SHIM["mode"] = "0189d"
    # Do not override nights_dir: official helper reads D150 after the pin above.
    return W, c0189


def world_ids():
    """Official 0189d world decode + md5_text on explicit paths (shared with embed and preflight)."""
    return c.world_ids()


def job_json(t, f, e, s):
    return c.P_a("results", "pretrain", f"{t}_{f}_{e}_s{s}.json")


def pool_cache_key(t, f, s):
    """Pools depend on traj: sslw0189d.build_pools returns StagePool only when traj=='B2'."""
    return (t, f, int(s))


def get_cached_pools(cache, W, t, f, s, tr, ho, max_r):
    k = pool_cache_key(t, f, s)
    if k not in cache:
        cache[k] = (W.build_pools(t, tr, ho, max_r), tr, ho)
    return cache[k]


def cmd_pretrain(a):
    assert_not_forbidden_entry()
    c.require_launch("Phase A pretrain")
    c.assert_parent_seals()
    js = c.pretrain_jobs()
    if a.job:
        js = [j for j in js if c.job_tag(*j) == a.job]
        if len(js) != 1:
            c.refuse(f"--job {a.job}: not a Phase A B1/B2 s59/s60 job", 2)
    k, n = (int(x) for x in a.shard.split("/"))
    js = js[k::n]
    root = Path(c.roots()["root_a"])
    c.assert_not_protected(root)
    if not root.is_dir():
        c.refuse(f"Phase A ROOT does not exist yet (LAUNCH.sh creates it write-once): {root}", 2)
    # never the 3-seed ROOT
    if Path(os.path.abspath(root)) == Path(os.path.abspath(c.roots()["d_0189d"])):
        c.refuse("Phase A ROOT must not be the locked 0189d 3-seed ROOT", 4)
    if a.device == "cpu" and not a.allow_cpu:
        c.refuse("pretrain on CPU cannot be bit-exact vs GPU (use --allow-cpu to force, selftest only)", 6)
    if c.selftest_mode() and os.environ.get("LOTUS_K25_FAKEJOB"):
        return _fake_jobs(js, a)
    if a.device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        c.refuse("GPU step: CUDA_VISIBLE_DEVICES must be the one index chosen by devcheck", 2)
    W, c0189 = _shim_0189d(root)
    import torch
    torch.set_num_threads(c.THREADS_PER_WORKER)
    # Official pretrain0189d.cmd_pretrain: 0150 A1.7 device_guard before the job loop.
    guard = W.ssl.device_guard("cuda" if a.device == "cuda" else "cpu", c0189.VRAM_EST_MB, c0189.VRAM_CAP_MB)
    order, site, usable = world_ids()
    splits = {}
    pools = {}
    done = 0
    skipped = 0
    for t, f, e, s in js:
        jp = job_json(t, f, e, s)
        if jp.exists():
            skipped += 1
            continue
        # Call site preserved: per-seed split inside the job loop.
        if (f, s) not in splits:
            tr, ho = W.split(W.pool_ids(order, site, usable, f), f, s)
            splits[(f, s)] = (tr, ho)
        tr, ho = splits[(f, s)]
        max_r = 1 if c.selftest_mode() else 4
        try:
            max_r = 1 if c.selftest_mode() else W.c.max_rounds()
        except Exception:
            max_r = 1 if c.selftest_mode() else 4
        pl, tr, ho = get_cached_pools(pools, W, t, f, s, tr, ho, max_r)
        ck = c.P_a(c.ckpt_rel(t, f, e, s))
        meta = {
            "exp": c.EXP, "fold": f, "arm": t, "seed": int(s),
            "n_pool": len(tr), "n_holdout": len(ho),
            "holdout_md5": c.md5_text(ho),
            "split": "ssl0150.split_holdout(use, fold, seed) per seed",
            "head_seed_not_used_in_pretrain": True,
        }
        t0 = time.time()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            r = W.train(t, pl, W.enc_cfg(e), s, ck, meta, a.device, log=c.log)
        snaps = W.window_paths(ck, c.SWAD_EPOCHS)
        if r.get("status") not in ("done", "already_done") or len(snaps) != len(c.SWAD_EPOCHS):
            c.refuse(f"pretrain {t} {f} {e} s{s}: status {r.get('status')} / snapshots {len(snaps)}", 7)
        c.write_json_once(jp, {
            "run_info": {"exp": c.EXP, "version": c.VERSION},
            "traj": t, "fold": f, "enc": e, "seed": int(s),
            "status": r["status"], "elapsed_s": round(time.time() - t0, 1),
            "device": a.device, "n_pool": len(tr), "n_holdout": len(ho),
            "holdout_md5": meta["holdout_md5"], "window_snapshots": len(snaps),
            "swad_tag": c.SWAD_TAG, "swad_print": c.SWAD_PRINT,
            "phase": "A", "grid": "B1+B2 x {59,60}",
        })
        done += 1
    dg = c.P_a("results", f"device_guard_k25_shard_{a.shard.replace('/', '-')}.json")
    rec = {
        "device": a.device,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_guard": guard,
        "vram_est_mb": c0189.VRAM_EST_MB,
        "vram_cap_mb": c0189.VRAM_CAP_MB,
        "nights_dir": str(W.nights_dir()),
        "ROOT_0189D": os.environ.get("ROOT_0189D"),
        "D150_0189D": os.environ.get("D150_0189D"),
    }
    if dg.exists():
        c.log(f"resume: leave existing write-once {dg.name}")
    else:
        c.write_json_once(dg, rec)
    c.log(f"pretrain Phase A shard {a.shard}: {done} new jobs, {skipped} skipped (existing JSON) on {a.device}")
    return 0


def _fake_jobs(js, a):
    """Selftest only: write job JSON + empty snapshot placeholders; no GPU."""
    import numpy as np
    from pathlib import Path
    done = 0
    sleep_s = float(os.environ.get("LOTUS_K25_FAKEJOB", "0"))
    for t, f, e, s in js:
        jp = job_json(t, f, e, s)
        if jp.exists():
            continue
        if sleep_s:
            time.sleep(sleep_s)
        ck = c.P_a(c.ckpt_rel(t, f, e, s))
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "final.pt").write_bytes(b"FAKEJOB")
        for ep in c.SWAD_EPOCHS:
            # placeholder names only (analysis_ep026.pt .. analysis_ep050.pt); not real weights
            (ck / f"analysis_ep{ep:03d}.pt").write_bytes(b"FAKEJOB")
        c.write_json_once(jp, {
            "fake": True, "traj": t, "fold": f, "enc": e, "seed": int(s),
            "status": "done", "window_snapshots": len(c.SWAD_EPOCHS),
            "device": a.device, "phase": "A", "grid": "B1+B2 x {59,60}",
            "swad_tag": c.SWAD_TAG, "swad_print": c.SWAD_PRINT,
        })
        done += 1
    c.log(f"FAKEJOB pretrain: {done} jobs")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="pretrain_k25.py",
                                description="Phase A B1+B2 x {59,60} only")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu", "auto"))
    p.add_argument("--job", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--allow-cpu", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    return cmd_pretrain(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
