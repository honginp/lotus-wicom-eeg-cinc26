"""0189d GPU step (A1.5): pretrain groups b1 (B1 s58 [+ opt-in B1 s56/s57]) and b2 (B2 s57/s58 [+ opt-in B2 s56]).
Vendored ssl0189b.pretrain unchanged; per-seed split; snapshots exactly ep 26..50; device chosen by `devcheck`
(read-only nvidia-smi; free >= procs x (1536 + 512) + 2048 MiB) and passed in; determinism flags = 0150 device_guard
(deterministic algorithms warn_only=True, cudnn.deterministic, benchmark off); CUBLAS_WORKSPACE_CONFIG = 0150's
setdefault(":4096:8") behaviour (never force-exported; the active value is logged per job). Never signals a process."""
from __future__ import annotations

import os
import subprocess
import time
import warnings

import numpy as np

import core0189d as c
import lineage0189d as L
import sslw0189d as W

NONDET = "does not have a deterministic implementation"


def jobs(group, optin):
    traj = {"b1": "B1", "b2": "B2"}[group]
    out = []
    for t, s in L.retrain_set(optin):
        if t == traj:
            out += [(t, f, e, s) for f in c.FOLDS for e in c.enc_names()]
    return out


def tag(t, f, e, s):
    return f"{t}_{f}_{e}_s{s}"


def _fake_job(a, optin):
    """Selftest only (scheduler tests): sleep, then write the job JSON with timing + own TMPDIR; touches no GPU."""
    mine = [j for j in jobs(a.group, optin) if tag(*j) == a.job]
    if len(mine) != 1:
        c.refuse(f"--job {a.job}: unknown", 2)
    t0 = time.time()
    time.sleep(float(os.environ["LOTUS_0189D_FAKEJOB"]))
    c.write_json_once(job_json(*mine[0]), {"fake": True, "t_start": t0, "t_end": time.time(),
                                           "tmpdir": os.path.basename(os.environ.get("TMPDIR", "")), "pid": os.getpid()})
    return 0


def job_json(t, f, e, s):
    return c.P("results", "pretrain", f"{t}_{f}_{e}_s{s}.json")


def world_ids():
    """Night order from the 0150 cache manifest (never written); == prep world (ids md5) and usable."""
    z = np.load(c.D("work", "cache", "manifest.npz"), allow_pickle=False)
    order = [str(x) for x in z["night_ids"].tolist()]
    import steps0189d as S
    w = S.world()
    if c.md5_text(order) != w["ids_md5"] or not np.array_equal(np.asarray(z["usable"], bool), w["usable"].astype(bool)):
        c.refuse("0150 manifest order / usable != prep world", 7)
    return order, w["site"], w["usable"].astype(bool)


def gpu_env(device):
    import torch
    e = W.det_flags()
    e.update(amp=False, dataloader_workers=0, torch_cuda=getattr(torch.version, "cuda", None),
             CUDA_MODULE_LOADING=os.environ.get("CUDA_MODULE_LOADING"))
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        e.update(gpu_name=p.name, sm_count=p.multi_processor_count)
        rows, _n = c._nvsmi(["--query-gpu=driver_version,compute_mode"])
        e.update(driver=(rows[0][0] if rows else None), compute_mode=(rows[0][1] if rows else None))
    try:
        ps = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True, timeout=30).stdout
        e["mps_daemon_running"] = "nvidia-cuda-mps" in ps
    except OSError:
        e["mps_daemon_running"] = None
    return e


def vram(device):
    if device != "cuda":
        return {}
    import torch
    return {"max_allocated_mb": round(torch.cuda.max_memory_allocated(0) / 2 ** 20, 1),
            "max_reserved_mb": round(torch.cuda.max_memory_reserved(0) / 2 ** 20, 1)}


def cmd_pretrain(a):
    c.guards(1, gpu=True)
    optin = c.read_json(c.P("results", "optin_0189d.json"))["optin"]
    dev = a.device
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if dev == "cuda" and not cvd.isdigit():
        c.refuse("GPU step: CUDA_VISIBLE_DEVICES must be the one index chosen by devcheck", 2)
    if dev == "cpu":
        c.check_cpu_env()
        if a.group == "b1" and not a.allow_cpu_b1:
            c.refuse("B1 retrain on CPU cannot be bit-exact vs the GPU-trained 0150 (use --allow-cpu-b1 to force)", 6)
    if a.queue_mode == "serial" and dev == "cuda":
        apps, note = c.gpu_apps()
        if apps:
            c.refuse(f"--queue-mode serial: GPU not exclusive ({len(apps)} other compute process(es))", 6)
    if c.selftest_mode() and os.environ.get("LOTUS_0189D_FAKEJOB"):
        return _fake_job(a, optin)
    import torch
    torch.set_num_threads(c.THREADS_PER_WORKER)
    guard = W.ssl.device_guard("cuda" if dev == "cuda" else "cpu", c.VRAM_EST_MB, c.VRAM_CAP_MB)
    order, site, usable = world_ids()
    mine = jobs(a.group, optin)
    if a.job:
        mine = [j for j in mine if tag(*j) == a.job]
        if len(mine) != 1:
            c.refuse(f"--job {a.job}: not a pending job of group {a.group}", 2)
    k, n = (int(x) for x in a.shard.split("/"))
    mine = mine[k::n]
    pools = {}
    done = 0
    for t, f, e, s in mine:
        jp = job_json(t, f, e, s)
        if jp.exists():
            continue
        if (f, s) not in pools:
            tr, ho = W.split(W.pool_ids(order, site, usable, f), f, s)
            pools = {(f, s): (W.build_pools(t, tr, ho, c.max_rounds()), tr, ho)}
        pl, tr, ho = pools[(f, s)]
        meta = {"exp": c.EXP, "fold": f, "arm": t, "seed": int(s), "n_pool": len(tr), "n_holdout": len(ho),
                "holdout_md5": c.md5_text(ho), "split": "ssl0150.split_holdout(use, fold, seed) per seed"}
        apps, _note = c.gpu_apps() if dev == "cuda" else ([], "cpu")
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats(0)
        env = gpu_env(dev)
        t0 = time.time()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            r = W.train(t, pl, W.enc_cfg(e), s, c.P(L.ckpt_rel(t, f, e, s)), meta, dev, log=c.log)
        nd = sum(NONDET in str(w.message) for w in wl)
        snaps = [x["n_window"] for x in L.snapshot_rows([("x", c.P(L.ckpt_rel(t, f, e, s)))])]
        if r.get("status") not in ("done", "already_done") or snaps != [len(c.SWAD_EPOCHS)]:
            c.refuse(f"pretrain {t} {f} {e} s{s}: status {r.get('status')} / window snapshots {snaps}", 7)
        c.write_json_once(jp, {"run_info": c.run_info(), "traj": t, "fold": f, "enc": e, "seed": int(s),
                               "status": r["status"], "final_md5": r.get("final_md5"), "elapsed_s": round(time.time() - t0, 1),
                               "device": dev, "queue_mode": a.queue_mode, "vram_peak": vram(dev), "guard": guard,
                               "other_gpu_procs_at_start": apps, "env": env, "nondeterministic_warnings": nd,
                               "n_pool": len(tr), "n_holdout": len(ho), "holdout_md5": meta["holdout_md5"],
                               "window_snapshots": snaps[0], "analysis_written": len(r.get("analysis_written", []))})
        done += 1
    c.log(f"pretrain {a.group} shard {a.shard}: {done} new jobs on {dev}")
    return 0


def cmd_devcheck(a):
    """Read-only device decision for one pretrain group; prints 'DEVICE <cuda|cpu> <index>' for LAUNCH."""
    c.guards(1, gpu=True)
    rows, note = c.query_gpus() if a.device != "cpu" else ([], "cpu requested")
    rec = c.decide_device(a.device, rows, note, procs=a.parallel)
    apps, anote = c.gpu_apps()
    rec.update(other_gpu_procs=apps, queue_mode=a.queue_mode, group=a.group)
    if rec["device"] == "cpu" and a.no_cpu_fallback:
        c.refuse(f"devcheck: {rec['reason']} and --no-cpu-fallback", 6)
    k = 0
    while c.P("results", f"devcheck_{a.group}_a{k}.json").exists():
        k += 1
    c.write_json_once(c.P("results", f"devcheck_{a.group}_a{k}.json"), {"run_info": c.run_info(), **rec})
    print(f"DEVICE {rec['device']} {rec.get('gpu_index', '')}".strip(), flush=True)
    return 0
