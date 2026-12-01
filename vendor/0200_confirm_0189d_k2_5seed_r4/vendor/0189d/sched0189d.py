"""0189d GPU job scheduler (A1.5b, STEER #5; rnd 2026-11-05 UTC+8). One subprocess per pretrain job
(`run0189d.py pretrain --job TAG`), each with its own log (results/logs/TAG_aK.log), own TMPDIR (TMPR/jobs/TAG_aK),
own checkpoint dir and job JSON (disjoint paths; no shared arrays; seeds default_rng([seed, ...]) inside the vendored
code). Concurrency cap --max-concurrent (b2 default 2; b1 always 1; --queue-mode serial = 1). GPU free-VRAM guard:
a job starts only if nvidia-smi free VRAM on the chosen GPU >= 4096 MiB; otherwise wait --poll-s and re-check before
each start (never preempts, never signals any process). Free VRAM at start is logged per job (results/sched/);
peak VRAM per job is in the job JSON. A failing job stops new starts; running jobs finish; rc = first failure rc."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import core0189d as c

START_FREE_MB = 4096


def free_mb(idx):
    rows, note = c.query_gpus()
    for i, f, _t in rows:
        if i == int(idx):
            return f, note
    return None, note


def can_start(n_running, cap, free, need=START_FREE_MB):
    """Pure gate: below the cap AND (CPU job, free=None meaning no GPU guard) or free >= need."""
    if n_running >= cap:
        return False, f"cap {cap} reached"
    if free is not None and free < need:
        return False, f"free {free:.0f} MiB < {need} MiB"
    return True, "ok"


def _attempt(base, stem, suffix):
    k = 0
    while (base / f"{stem}_a{k}{suffix}").exists():
        k += 1
    return base / f"{stem}_a{k}{suffix}"


def cmd_sched(a):
    import pretrain0189d as PT
    c.guards(1, gpu=True)
    optin = c.read_json(c.P("results", "optin_0189d.json"))["optin"]
    cap = 1 if (a.group == "b1" or a.queue_mode == "serial") else int(a.max_concurrent)
    if cap < 1 or cap > 2:
        c.refuse("--max-concurrent 1..2 (x4 CPU threads <= 8)", 2)
    dev, idx = a.device, os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if dev == "cuda" and not idx.isdigit():
        c.refuse("sched: CUDA_VISIBLE_DEVICES must be the devcheck index", 2)
    pend = [j for j in PT.jobs(a.group, optin) if not PT.job_json(*j).exists()]
    for d in ("logs", "sched"):
        c.P("results", d).mkdir(parents=True, exist_ok=True)
    tmpr = Path(c.roots()["tmp"]) / "jobs"
    tmpr.mkdir(parents=True, exist_ok=True)
    run, rc_first, waits = [], 0, 0
    c.log(f"sched {a.group}: {len(pend)} pending jobs, cap {cap}, device {dev}, guard free >= {START_FREE_MB} MiB")
    while pend or run:
        for r in list(run):
            rc = r["p"].poll()
            if rc is not None:
                r["fh"].close()
                run.remove(r)
                c.log(f"sched job {r['tag']} rc {rc} ({time.time() - r['t0']:.0f}s)")
                if rc != 0 and not rc_first:
                    rc_first = rc
        if rc_first:
            pend = []
        if pend:
            free, note = free_mb(idx) if dev == "cuda" else (None, "cpu")
            if dev == "cuda" and free is None:
                c.log(f"sched: nvidia-smi gave no row for GPU {idx} ({note}); waiting")
                ok, why = False, note
            else:
                ok, why = can_start(len(run), cap, free)
            if ok:
                t, f, e, s = pend.pop(0)
                tag = f"{t}_{f}_{e}_s{s}"
                logp = _attempt(c.P("results", "logs"), tag, ".log")
                jt = tmpr / logp.stem
                jt.mkdir()
                apps, _n = c.gpu_apps() if dev == "cuda" else ([], "cpu")
                c.write_json_once(_attempt(c.P("results", "sched"), tag, ".json"),
                                  {"tag": tag, "free_mb_at_start": free, "running_0189d": [r["tag"] for r in run],
                                   "other_gpu_procs": apps, "cap": cap, "device": dev, "queue_mode": a.queue_mode,
                                   "tmpdir": jt.name, "log": logp.name, "start": time.strftime("%Y-%m-%d %H:%M:%S %z")})
                env = dict(os.environ, TMPDIR=str(jt))
                cmd = [sys.executable, "-B", str(c.HERE / "run0189d.py"), "pretrain", "--group", a.group, "--device", dev,
                       "--queue-mode", a.queue_mode, "--job", tag] + (["--allow-cpu-b1"] if a.allow_cpu_b1 else [])
                fh = open(logp, "x")
                run.append({"tag": tag, "p": subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env),
                            "fh": fh, "t0": time.time()})
                c.log(f"sched start {tag} (free {free} MiB, running {len(run)}/{cap})")
                if pend and a.start_gap_s:
                    time.sleep(a.start_gap_s)                     # let the new job allocate before the next re-check
                continue
            if len(run) < cap:
                waits += 1
                c.log(f"sched wait: {why}; re-check in {a.poll_s}s")
        time.sleep(a.poll_s if (pend and len(run) < cap) else 1)
    c.log(f"sched {a.group} done rc {rc_first} (guard waits {waits})")
    return rc_first
