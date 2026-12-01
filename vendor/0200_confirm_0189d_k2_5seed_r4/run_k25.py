"""CLI: preflight / probe / phase A (pretrain+embed) / phase B (reuse copy + fit + score).
LAUNCH_AUTHORIZED stays false. Official launch needs HEAD_K25_LAUNCH_GO=1 after Head ACCEPT.
Probe writes nothing."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import core_k25 as c


def preflight(probe=False) -> dict:
    seals = c.assert_parent_seals()
    if (c.pkg_dir() / "LAUNCH_AUTHORIZED").is_file() and c.launch_authorized_file():
        c.refuse("LAUNCH_AUTHORIZED must stay false in the sealed package", 2)
    if c.MEMORY_MAX != 25769803776:
        c.refuse("MemoryMax must stay 25769803776 (24 GiB); do not raise it", 7)
    if c.MEMORY_SWAP_MAX != 0:
        c.refuse("MemorySwapMax must stay 0", 7)
    if c.KERNEL_HEADROOM_MIB != 64:
        c.refuse("64 MiB kernel headroom gate must not be lowered", 7)
    if c.THREADS_PER_WORKER != 4 or c.MAX_WORKERS != 2:
        c.refuse("heads stay <=2 workers x 4 threads", 7)
    # grid contracts
    if len(c.pretrain_jobs()) != 72 or len(c.fit_tasks()) != 72:
        c.refuse("job grid contract failed", 7)
    if any(s in c.SEEDS_REUSE for *_, s in c.pretrain_jobs()):
        c.refuse("pretrain grid leaked reuse seeds", 7)
    pins = c.load_pins()
    if pins["comparison_702_5seed_pole_only"]["median_SSM"] != c.POLE_702["median_SSM"]:
        c.refuse("702 pole pin mismatch", 7)
    if pins["scientific_recipe_unchanged"]["world_0189d_md5"] != c.WORLD_MD5:
        c.refuse("world pin mismatch", 7)
    R = c.roots()
    # must never point new roots at locked trees
    for key in ("root_a", "root_b", "tmpr"):
        c.assert_not_protected(R[key], kind=key)
    if Path(os.path.abspath(R["root_a"])) == Path(os.path.abspath(R["d_0189d"])):
        c.refuse("ROOT A equals locked 0189d 3-seed ROOT", 4)
    if Path(os.path.abspath(R["root_b"])) == Path(os.path.abspath(R["r_0200"])):
        c.refuse("ROOT B equals locked 0200 r2 ROOT", 4)
    # official pins_run must not be the destination
    if Path(os.path.abspath(R["tmpr"])) / "pins_run.json" == Path(os.path.abspath(c.PINS_RUN_0200)):
        c.refuse("new TMPR pins_run would overwrite locked pins_run", 4)
    out = {
        "pass": True, "probe": bool(probe), "seals": seals,
        "roots": R, "memory_max": c.MEMORY_MAX, "kernel_headroom_mib": c.KERNEL_HEADROOM_MIB,
        "n_pretrain": len(c.pretrain_jobs()), "n_fit_new": len(c.fit_tasks()),
        "writes": [], "LAUNCH_AUTHORIZED": False, "go_env": c.GO_ENV,
    }
    # optional presence checks (do not write)
    wp = c.world_paths()
    out["d150"] = R["d150"]
    out["nights_dir"] = str(wp["nights_dir"])
    out["manifest"] = str(wp["manifest"])
    out["score_pool_default"] = c.POOL_0200_OFFICIAL
    pool = os.environ.get("SCORE_POOL_K25") or os.environ.get("POOL_0200") or (None if c.selftest_mode() else c.POOL_0200_OFFICIAL)
    out["score_pool"] = pool
    out["score_pool_present"] = bool(pool and Path(pool).is_file())
    w = wp["world"]
    if w.is_file():
        h = c.md5(w)
        out["world_md5"] = h
        if h != c.WORLD_MD5 and not c.selftest_mode():
            c.refuse(f"world md5 {h} != {c.WORLD_MD5}", 7)
    else:
        out["world_md5"] = "ABSENT (will be required at launch)"
    # Exercise the Phase A world/nights path when both files exist (probe must catch a bad decode).
    if wp["world"].is_file() and wp["manifest"].is_file():
        order, site, usable = c.world_ids()
        out["world_ids"] = {
            "n": len(order),
            "ids_md5": c.md5_text(order),
            "site_kind": "decoded-ascii",
            "site_sample": [str(s) for s in site[:3]],
            "n_usable": int(usable.sum()),
        }
        if not c.selftest_mode() and out["world_ids"]["ids_md5"] != c.IDS_MD5_OFFICIAL:
            c.refuse(f"ids_md5 {out['world_ids']['ids_md5']} != official {c.IDS_MD5_OFFICIAL}", 7)
    else:
        out["world_ids"] = "ABSENT (world and 0150 manifest both required at Phase A)"
    r2 = Path(R["r_0200"])
    if r2.is_dir():
        import reuse_k25 as U
        inv = U.inventory(r2)
        out["reuse_inventory"] = {"n_present": inv["n_present"], "n_required": inv["n_required"],
                                  "n_missing": inv["n_missing"], "missing": inv["missing"]}
        if not probe and inv["n_missing"] and not c.selftest_mode():
            c.refuse(f"reuse fits missing: {inv['n_missing']}", 5)
    else:
        out["reuse_inventory"] = "0200 r2 ROOT absent (required at Phase B, rc 5 if fits missing)"
    # ROOT A may already exist (official resume of 0189d_swad_s59s60_r1). Probe must not refuse that.
    # ROOT B stays write-once and must not exist until Phase A is complete; Phase B is not auto-started.
    exist = {k: str(Path(R[k])) for k in ("root_a", "root_b") if Path(R[k]).exists()}
    out["new_roots_exist"] = exist
    if Path(R["root_a"]).is_dir():
        out["root_a_resume"] = c.resume_inventory_root_a(R["root_a"])
    else:
        out["root_a_resume"] = {"exists": False, "resume": False}
    if probe and Path(R["root_b"]).exists() and not c.selftest_mode():
        c.refuse(f"probe: ROOT B already exists (Phase B is write-once and starts only after Phase A is complete): {R['root_b']}", 4)
    # do not touch official 0219 outs: just assert constants / protected list
    out["protected_checked"] = True
    return out


def cmd_preflight(a):
    r = preflight(probe=bool(a.probe))
    # probe writes nothing: print only
    sys.stdout.write(json.dumps(r, indent=2, sort_keys=True) + "\n")
    return 0


def cmd_pretrain_only(a):
    c.require_launch("Phase A")
    preflight(probe=False)
    import pretrain_k25 as P
    return P.cmd_pretrain(P.parse_args(["--device", a.device, "--shard", a.shard]
                                     + (["--allow-cpu"] if a.allow_cpu else [])
                                     + (["--job", a.job] if a.job else [])))


def cmd_embed_only(a):
    c.require_launch("Phase A embed")
    preflight(probe=False)
    import embed_k25 as E
    return E.cmd_embed(E.parse_args(["--workers", str(a.workers)]))


def run_embed_cpu_isolated(workers=1) -> int:
    """Official Phase A embed is CPU-only. Workers must not see CUDA.

    Official Phase A is GPU pretrain then CPU embed. A same-process call, or
    a same-process env mutation after import, would leave CUDA visible (r3
    rc 6). Spawn a new process with CUDA_VISIBLE_DEVICES exactly empty.
    """
    import subprocess
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    c.log('Phase A embed starts in a separate process with CUDA_VISIBLE_DEVICES=""')
    r = subprocess.run(
        [sys.executable, "-B", str(c.pkg_dir() / "run_k25.py"), "embed",
         "--workers", str(int(workers))],
        env=env,
    )
    return int(r.returncode)


def cmd_phase_a(a):
    rc = cmd_pretrain_only(a)
    if rc:
        return rc
    # Always isolate embed, including after a GPU pretrain in this process.
    return run_embed_cpu_isolated(a.workers)


def cmd_phase_b(a):
    c.require_launch("Phase B")
    preflight(probe=False)
    import reuse_k25 as U
    import fit_k25 as F
    import score_k25 as S
    import report_k25 as R
    copied = U.copy_reuse_into_root_b()
    c.write_json_once(c.P_b("results", "reuse_k25.json"), copied)
    rc = F.cmd_fit(workers=a.workers)
    if rc:
        return rc
    out = S.build_and_score()
    R.write_report(out)
    return 0


def cmd_devcheck(a):
    """Official-style 0189d/0150 device decision. Writes nothing unless ROOT A already exists and --write-result."""
    c.assert_parent_seals()
    sys.path.insert(0, str(c.vendor_0189d()))
    import core0189d as c0189
    rows, note = c0189.query_gpus() if a.device != "cpu" else ([], "cpu requested")
    rec = c0189.decide_device(a.device, rows, note, procs=a.parallel)
    rec.update(group=getattr(a, "group", "k25"), parallel=a.parallel, writes=[])
    print(f"DEVICE {rec['device']} {rec.get('gpu_index', '')}".strip(), flush=True)
    sys.stdout.write(__import__("json").dumps({"run_info": {"exp": c.EXP}, **{k: rec[k] for k in rec if k != "writes"}}, indent=2, default=str) + "\n")
    if a.write_result:
        root = Path(c.roots()["root_a"])
        if not root.is_dir():
            c.refuse(f"devcheck --write-result needs ROOT A to exist: {root}", 2)
        c.pin_0189d_write_root(root)
        c.assert_0189d_write_pin(c0189, root)
        k = 0
        while c.P_a("results", f"devcheck_k25_a{k}.json").exists():
            k += 1
        c.write_json_once(c.P_a("results", f"devcheck_k25_a{k}.json"), {"run_info": {"exp": c.EXP, "version": c.VERSION}, **rec})
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="run_k25.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--probe", action="store_true")
    pf.add_argument("--workers", type=int, default=2)
    dc = sub.add_parser("devcheck")
    dc.add_argument("--device", default="cuda", choices=("cuda", "cpu", "auto"))
    dc.add_argument("--parallel", type=int, default=1)
    dc.add_argument("--write-result", action="store_true")
    pt = sub.add_parser("pretrain")
    pt.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    pt.add_argument("--shard", default="0/1")
    pt.add_argument("--job", default="")
    pt.add_argument("--allow-cpu", action="store_true")
    em = sub.add_parser("embed")
    em.add_argument("--workers", type=int, default=1)
    pa = sub.add_parser("phase-a")
    pa.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    pa.add_argument("--shard", default="0/1")
    pa.add_argument("--job", default="")
    pa.add_argument("--allow-cpu", action="store_true")
    pa.add_argument("--workers", type=int, default=1)
    pb = sub.add_parser("phase-b")
    pb.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    if a.cmd == "preflight":
        return cmd_preflight(a)
    if a.cmd == "devcheck":
        return cmd_devcheck(a)
    if a.cmd == "pretrain":
        return cmd_pretrain_only(a)
    if a.cmd == "embed":
        return cmd_embed_only(a)
    if a.cmd == "phase-a":
        return cmd_phase_a(a)
    if a.cmd == "phase-b":
        return cmd_phase_b(a)
    c.refuse(f"unknown cmd {a.cmd}", 2)


if __name__ == "__main__":
    raise SystemExit(main())
