"""Phase A (CPU): embed B1/B2 seeds 59 and 60 into the new 0189d-ext ROOT.
Writes final + swad26_50 (same as 0189d). Official scoring uses swad26_50 only.
Never writes the locked 0189d 3-seed ROOT. Nights come from official D150, same nights_dir as pretrain."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

import core_k25 as c


def emb_path(arm, f, e, s, tag):
    return c.P_a(*c.emb_rel(arm, f, e, s, tag).split("/"))


def embed_jobs():
    out = []
    for t, f, e, s in c.pretrain_jobs():
        for tag in ("final", c.SWAD_TAG):
            out.append((t, f, e, s, tag))
    return out


def _amd5(E):
    import hashlib
    return hashlib.md5(np.ascontiguousarray(E).tobytes()).hexdigest()


def _shim():
    root_a = Path(c.roots()["root_a"])
    c.pin_0189d_write_root(root_a)
    p = str(c.vendor_0189d())
    if p not in sys.path:
        sys.path.insert(0, p)
    import sslw0189d as W
    import core0189d as c0189
    c.assert_0189d_write_pin(c0189, root_a)
    W.SHIM["out_root"] = str(root_a)
    W.SHIM["mode"] = "0189d"
    # Official nights_dir = D150/work/cache/nights (pinned D150_0189D). Do not point at the 3-seed cache.
    return W


def world_order_usable():
    order, site, usable = c.world_ids()
    return order, usable


def _wtask(t):
    import torch
    if torch.cuda.is_available() and not c.selftest_mode():
        c.refuse("embed worker sees CUDA", 2)
    torch.set_num_threads(c.THREADS_PER_WORKER)
    W = _shim()
    order, usable = world_order_usable()
    d = Path(t["dir"])
    t0 = time.time()
    if t["tag"] == "final":
        enc = W.load_final(d / "final.pt")
        info = {"n_averaged": 0}
    elif t["tag"] == c.SWAD_TAG:
        enc, info = W.average_window(d, t["seed"], t["enc"], c.SWAD_EPOCHS)
    else:
        c.refuse(f"unknown embed tag {t['tag']}", 2)
    E = W.embed_world(enc, order, np.asarray(usable, bool))
    out = Path(t["out"])
    m5 = c.save_npz_once  # noqa: keep name visible
    # official 0189d writes .npy write-once
    if out.exists():
        c.refuse(f"write-once embed exists: {out}", 4)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    if tmp.exists():
        c.refuse(f"write-once stale tmp: {tmp}", 4)
    with tmp.open("wb") as fh:
        np.save(fh, E)
    os.replace(tmp, out)
    return {**{k: t[k] for k in ("traj", "fold", "enc", "seed", "tag")},
            "md5": c.md5(out), "array_md5": _amd5(E),
            "n_averaged": info["n_averaged"], "sec": round(time.time() - t0, 1)}


def run_pool(fn, tasks, workers):
    if workers == 1 or not tasks:
        return [fn(t) for t in tasks]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks))


def cmd_embed(a):
    c.require_launch("Phase A embed")
    c.assert_parent_seals()
    # Official embed is CPU-only, including under selftest, so a GPU Phase A
    # launch that forgets to clear CUDA is caught here (r3 missed this).
    c.check_cpu_env("embed")
    w = c.assert_workers(a.workers)
    root = Path(c.roots()["root_a"])
    c.assert_not_protected(root)
    if Path(os.path.abspath(root)) == Path(os.path.abspath(c.roots()["d_0189d"])):
        c.refuse("embed ROOT must not be the locked 0189d 3-seed ROOT", 4)
    js = embed_jobs()
    if len(js) != 144:
        c.refuse(f"embed grid {len(js)} != 144", 7)
    if c.selftest_mode() and os.environ.get("LOTUS_K25_FAKEJOB"):
        return _fake_embed(js)
    tasks = []
    for t, f, e, s, tag in js:
        out = emb_path(t, f, e, s, tag)
        if out.exists():
            continue
        ck = c.P_a(*c.ckpt_rel(t, f, e, s).split("/"))
        if tag == c.SWAD_TAG:
            W = _shim()
            snaps = W.window_paths(ck, c.SWAD_EPOCHS)
            if len(snaps) != len(c.SWAD_EPOCHS):
                c.refuse(f"missing SWAD window for {t} {f} {e} s{s}", 5)
        if tag == "final" and not (ck / "final.pt").is_file():
            c.refuse(f"missing final.pt for {t} {f} {e} s{s}", 5)
        tasks.append({"traj": t, "fold": f, "enc": e, "seed": int(s), "tag": tag,
                      "dir": str(ck), "out": str(out)})
    t0 = time.time()
    res = run_pool(_wtask, tasks, w)
    c.write_json_once(c.P_a("results", "embed_k25.json"), {
        "run_info": {"exp": c.EXP, "version": c.VERSION},
        "tasks": res, "n_new": len(res), "n_total": len(js),
        "elapsed_s": round(time.time() - t0, 1),
        "swad_tag": c.SWAD_TAG, "swad_print": c.SWAD_PRINT,
    })
    c.log(f"embed: {len(res)} new / {len(js)} total")
    return 0


def _fake_embed(js):
    n_nights = int(os.environ.get("LOTUS_K25_N_NIGHTS", "24"))
    dim = int(os.environ.get("LOTUS_K25_DIM", "8"))
    k_ep = 5
    done = 0
    for t, f, e, s, tag in js:
        out = emb_path(t, f, e, s, tag)
        if out.exists():
            continue
        rng = np.random.default_rng(1000 + (abs(hash((t, f, e, int(s), tag))) % (2**30)))
        arr = rng.normal(size=(n_nights, k_ep, dim)).astype(np.float32)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with tmp.open("wb") as fh:
            np.save(fh, arr)
        os.replace(tmp, out)
        done += 1
    c.write_json_once(c.P_a("results", "embed_k25.json"), {
        "fake": True, "n_new": done, "n_total": len(js),
        "swad_tag": c.SWAD_TAG, "swad_print": c.SWAD_PRINT,
    })
    c.log(f"FAKEJOB embed: {done} new / {len(js)} total")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="embed_k25.py")
    p.add_argument("--workers", type=int, default=1)
    return p.parse_args(argv)


def main(argv=None):
    return cmd_embed(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
