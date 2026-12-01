"""0189d synthetic external world (rnd 2026-11-05 UTC+8), mirroring the real server layout:
ext/syn/{world_syn,blend_syn}.npz (6 rB__fb NaN nights = FB_NAN6 analogue: 3 I0006 + 3 S0001, all unusable);
ext/d150/work/cache/{nights/<id>.npz (0150_eeg_v1 schema, all NIGHT_KEYS), manifest.npz}; ext/d150/work/ckpt/ssl/...
made by the vendored ssl0150.pretrain (run_0150.py:277 recipe, per-seed split) + results/0150_pretrain_ssl_F_sS.json;
ext/root_b = fake 0189b ROOT made by the vendored ssl0189b.pretrain (snapshots ep 20..50 like the real runs: B1 s56/s57,
B2 s56 no snapshots, B3 s56), world_index.npz, emb/ (finals + seed56_swad20 by an independent replica loop).
Variants (copy d150 / symlink-tree root_b, one perturbed tensor) for the PASS_TOL, FAIL and Q10 paths.
All randomness np.random.default_rng([seed, j]). Selftest only (needs LOTUS_0189D_SELFTEST=1)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

import core0189d as c

SIZES = {"S0001": 24, "I0006": 20, "I0002": 16}
KEP, CH, T = 14, 4, 1920
NAN_AT = {"S0001": (1, 9, 17), "I0006": (2, 11, 19)}


def world(seed=7):
    r = c.rng(seed, 1)
    ids, site = [], []
    for s in c.SITES:
        for i in range(SIZES[s]):
            ids.append(f"sub-{s}{i:04d}_ses-1")
            site.append(s)
    site = np.asarray(site)
    N = len(ids)
    y = np.zeros(N, int)
    for s in c.SITES:
        ix = np.flatnonzero(site == s)
        y[ix[r.permutation(len(ix))[: max(5, len(ix) // 3)]]] = 1
    age = np.round(r.uniform(55, 85, N), 1)
    usable = np.ones(N, bool)
    for s, ks in NAN_AT.items():
        usable[np.flatnonzero(site == s)[list(ks)]] = False
    return {"ids": ids, "site": site, "y": y, "age": age, "usable": usable}


def night(Wd, i, seed):
    r = c.rng(seed, 1000 + i)
    if not Wd["usable"][i]:
        eeg, st = np.zeros((0, CH, T), np.float16), np.zeros(0, np.int8)
    else:
        st = np.asarray([2] * 6 + [3] * 6 + list(r.integers(0, 5, KEP - 12)), np.int8)
        t = np.arange(T) / 128.0
        x = r.normal(0, 1, (KEP, CH, T))
        if Wd["y"][i]:
            x[st == 2] += 1.5 * np.sin(2 * np.pi * 13.0 * t)[None, None, :]
        eeg = x.astype(np.float16)
    k = len(st)
    return {"eeg": eeg, "sel_epoch": np.arange(k), "sel_stage": st, "ch_present": np.ones(CH, bool),
            "ch_mode": np.zeros(CH, np.int8), "n_usable": np.asarray(k), "n_sel": np.asarray(k),
            "n_full_windows": np.asarray(k), "n_psg_epochs": np.asarray(k + 10),
            "usable_night": np.asarray(bool(Wd["usable"][i])), "why": np.asarray("ok" if k else "unusable"),
            "schema": np.asarray("0150_eeg_v1")}


def build(ext, seed=7):
    import sslw0189d as W
    ext = Path(ext)
    syn, d150, rb = ext / "syn", ext / "d150", ext / "root_b"
    for d in (syn, d150 / "work" / "cache" / "nights", d150 / "results", rb / "work", rb / "results"):
        d.mkdir(parents=True, exist_ok=True)
    Wd = world(seed)
    ids = np.asarray(Wd["ids"])
    np.savez(syn / "world_syn.npz", night_ids=ids, site=Wd["site"], y=Wd["y"], age=Wd["age"], usable=Wd["usable"])
    fb = np.where(Wd["usable"], 0.5 * Wd["y"] + c.rng(seed, 2).uniform(0, 1, len(ids)), np.nan)
    np.savez(syn / "blend_syn.npz", night_ids=ids, rB__fb=fb)
    for i, n in enumerate(Wd["ids"]):
        np.savez(d150 / "work" / "cache" / "nights" / f"{n}.npz", **night(Wd, i, seed))
    np.savez(d150 / "work" / "cache" / "manifest.npz", night_ids=ids, usable=Wd["usable"])
    np.savez(rb / "work" / "world_index.npz", night_ids=ids, usable=Wd["usable"], y=Wd["y"], age=Wd["age"], site=Wd["site"])
    order, site, use = list(Wd["ids"]), Wd["site"], Wd["usable"]
    W.ssl.device_guard("cpu", 0, 0)
    mr = c.max_rounds()
    # ---- fake 0150 (vendored ssl0150.pretrain, run_0150.py recipe)
    for f in c.FOLDS:
        for s in c.SEEDS:
            tr, ho = W.split(W.pool_ids(order, site, use, f), f, s)
            nd = W.nights_dir()
            pool = W.ssl.Pool([W.cch.load_night(nd, n) for n in tr], max_rounds=mr)
            hold = W.ssl.Pool([W.cch.load_night(nd, n) for n in ho], max_rounds=mr) if len(ho) >= 2 else None
            jobs = []
            for e in c.enc_names():
                meta = {"exp": "0150", "fold": f, "family": "ssl", "n_pool_nights": len(tr), "n_holdout_nights": len(ho),
                        "epochs": c.EPOCHS, "max_rounds": mr, "version": W.ssl.VERSION}
                r = W.ssl.pretrain(pool, hold, W.enc_cfg(e), s, d150 / "work" / "ckpt" / "ssl" / f / e / f"seed{s}", meta,
                                   device="cpu", epochs=c.EPOCHS, ckpt_every=50, log=lambda m: None)
                jobs.append({"enc": e, "seed": s, "status": r["status"], "final_md5": r.get("final_md5"),
                             "history": r.get("history"), "elapsed_s": r.get("elapsed_s")})
            (d150 / "results" / f"0150_pretrain_ssl_{f}_s{s}.json").write_text(
                json.dumps({"exp": "0150", "fold": f, "family": "ssl", "jobs": jobs, "vram_peak": {}, "device_guard": {}}))
    # ---- fake 0189b ROOT (snapshots 20..50 as the real 0189b runs)
    W.SHIM.update(mode="0189b", out_root=str(rb))
    runs = [("B1", 56, W.ARM_FLAGS["B1"]), ("B1", 57, W.ARM_FLAGS["B1"]),
            ("B2", 56, {"name": "B2", "stage_ntxent": True, "swad": False}), ("B3", 56, {"name": "B3", "stage_ntxent": True, "swad": True})]
    for f in c.FOLDS:
        for arm, s, flags in runs:
            tr, ho = W.split(W.pool_ids(order, site, use, f), f, s)
            pl = W.build_pools("B1" if arm == "B1" else "B2", tr, ho, mr)
            for e in c.enc_names():
                meta = {"exp": "0189b_synthetic", "fold": f, "arm": arm, "n_pool": len(tr)}
                W.s89.pretrain(pl[0], pl[1], W.enc_cfg(e), s, rb / "work" / "ckpt" / arm / f / e / f"seed{s}", meta,
                               arm=flags, device="cpu", epochs=c.EPOCHS, log=lambda m: None)
    W.SHIM.update(mode="0189d", out_root=None)
    # ---- 0189b embeddings (independent replica: vendored load_encoder / average_encoder_window + own loop)
    for f in c.FOLDS:
        for e in c.enc_names():
            for arm, s, tag in (("B1", 56, "final"), ("B1", 57, "final"), ("B3", 56, "final"), ("B1", 56, "swad20")):
                d = rb / "work" / "ckpt" / arm / f / e / f"seed{s}"
                enc = W.ssl.load_encoder(d / "final.pt")[0] if tag == "final" else W.s89.average_encoder_window(d, 20, 50)[0]
                E = np.zeros((len(order), 128, 128), np.float32)
                for i, n in enumerate(order):
                    if use[i]:
                        x = W.ssl.embed(enc, W.cch.load_night(W.nights_dir(), n)["eeg"], device="cpu")
                        E[i, :len(x)] = x
                o = rb / "work" / "emb" / arm / f / e
                o.mkdir(parents=True, exist_ok=True)
                np.save(o / f"seed{s}_{tag}.npy", E)
    return Wd, fb


def fb_ssm(Wd, fb):
    import heads0189d as hz
    spa = hz.sc.load_age_auc(None, prefer_vendor=True)
    s = np.where(np.isfinite(fb), fb, 0.5)
    v = {f: float(spa.age_auc(Wd["y"][Wd["site"] == f], s[Wd["site"] == f], Wd["age"][Wd["site"] == f])) for f in c.SITES}
    return 0.5 * (v["I0006"] + v["I0002"])


def write_st(st, ext, seed=7, torch_version=None):
    """Per-scenario selftest root: pins_run.json + reuse_manifest.md5 (computed from the ext files, md5sum format)."""
    import torch
    import lineage0189d as L
    st, ext = Path(st), Path(ext)
    st.mkdir(parents=True, exist_ok=True)
    (st / "tmp").mkdir(exist_ok=True)
    Wd = world(seed)
    z = np.load(ext / "syn" / "blend_syn.npz")
    fb = np.asarray(z["rB__fb"], float)
    nan6 = sorted(np.asarray(Wd["ids"])[~np.isfinite(fb)].tolist())
    pr = {"torch_version_0150": torch_version or torch.__version__, "fb_ssm_selftest": fb_ssm(Wd, fb),
          "fb_nan6_selftest": nan6}
    (st / "pins_run.json").write_text(json.dumps(pr, indent=1, sort_keys=True))
    old = os.environ.get(c.SELFTEST_EXT_ENV)
    os.environ[c.SELFTEST_EXT_ENV] = str(ext)
    keys = sorted({k for f in c.FOLDS for e in c.enc_names() for k in L.reuse_keys(f, e)})
    lines = [f"{c.md5(L._abs(k))}  {k}" for k in keys]
    if old is not None:
        os.environ[c.SELFTEST_EXT_ENV] = old
    (st / "reuse_manifest.md5").write_text("\n".join(lines) + "\n")
    return pr


# ------------------------------------------------------------------ variants
def _symtree(src, dst, skip):
    for dp, _dn, fn in os.walk(src):
        rel = Path(dp).relative_to(src)
        (Path(dst) / rel).mkdir(parents=True, exist_ok=True)
        for f in fn:
            if (rel / f) not in skip:
                os.symlink(Path(dp) / f, Path(dst) / rel / f)


def _perturb(src, dst, delta, key=None):
    import torch
    ck = torch.load(src, map_location="cpu")
    k = key or sorted(ck["enc"])[0]
    t = ck["enc"][k].clone()
    flat = t.view(-1)
    flat[0] = flat[0] + delta if delta else torch.nextafter(flat[0], flat[0] + 1)
    ck["enc"][k] = t
    torch.save(ck, dst)


def variant(ext, out, kind, fold="I0002"):
    """kind: 'tol' (0150 B1 s58 one tensor element +1e-7), 'fail' (+1e-3), 'q10' (0189b B3 s56 final +1e-3 -> R3 FAIL)."""
    ext, out = Path(ext), Path(out)
    out.mkdir(parents=True)
    os.symlink(ext / "syn", out / "syn")
    e = c.enc_names()[0]
    if kind in ("tol", "fail"):
        rel = Path("work/ckpt/ssl") / fold / e / "seed58" / "final.pt"
        shutil.copytree(ext / "d150", out / "d150", ignore=lambda d, names: ["final.pt"] if Path(d) == ext / "d150" / rel.parent else [])
        _perturb(ext / "d150" / rel, out / "d150" / rel, 1e-7 if kind == "tol" else 1e-3)
        os.symlink(ext / "root_b", out / "root_b")
    elif kind == "q10":
        rel = Path("work/ckpt/B3") / fold / e / "seed56" / "final.pt"
        _symtree(ext / "root_b", out / "root_b", {rel})
        _perturb(ext / "root_b" / rel, out / "root_b" / rel, 1e-3)
        os.symlink(ext / "d150", out / "d150")
    else:
        raise ValueError(kind)
    return out
