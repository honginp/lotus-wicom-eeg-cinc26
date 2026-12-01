#!/usr/bin/env python3
"""0160 F-B side (0150 world; vendored 0150 code, byte copies): CPU re-embedding + F-B head refits.

embed  frozen 0150 SSL encoders (fold F in I0006 / I0002 / S0001; 6 configs x 3 seeds = 18 per fold) -> per-epoch
       embeddings of every usable night from the 0150 EEG cache (ssl0150.embed per night, as 0150 cmd_head).
       Checks: checkpoint meta (fold / family / split / cache manifest), md5 vs 0150 head JSON when present,
       fp16 fit-night mean embeddings vs 0150 heads.npz fit_nightmean (bitwise flag + max diff), usable pattern.
ref    reference refit = 0150 F-B heads (pairwise loss) on the 0150 head training set (train u val of the round,
       0150 order) per fold; per-encoder scores vs 0150 heads.npz; rB via core0150.branch_rank.
lc     F-B heads refit on the 0159 S0001 subsamples (prep_0160.npz) for target T in I0006 / I0002 with the fold-T
       encoders; predicts T (same batch composition as 0150) and the S0001 nights left out (report-only).
Record-level arrays stay under $ROOT/work (server only); results/*.json are aggregates (no night ids).
CPU only: CUDA_VISIBLE_DEVICES="" checked before and after torch import; 4 torch threads per worker, <= 3 workers.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core0160 as c  # noqa: E402  (first: captures CUDA_VISIBLE_DEVICES before anything else)

if str(c.V150) not in sys.path:
    sys.path.insert(0, str(c.V150))
import numpy as np  # noqa: E402

import oofgate as og  # noqa: E402  (vendored 0150 byte copies from here on)
import core0150 as c50  # noqa: E402
import cache_0150 as cch  # noqa: E402
import head0150 as hd  # noqa: E402
import ssl0150 as ssl  # noqa: E402

VERSION = "0160 fb 1.0.0"
K = c50.N_SEL
ENCS = [e["name"] for e in c50.ENC_SSL]
SEEDS = list(c50.SEEDS)


def patch_vendor():
    """0150 module constants = 0160 pins (identical in production; synthetic sizes in the selftest)."""
    if not c.selftest_mode():
        ok = (og.LOCKED_SPLIT_MD5 == c.PINS["split_md5"] and dict(c50.EXPECT_TEST) == c.PINS["expect_test"]
              and dict(c50.EXPECT_POS) == c.PINS["expect_pos"] and dict(c50.EXPECT_VAL) == c.PINS["expect_val"])
        if not ok:
            c.refuse("vendored 0150 constants != 0160 pins", 3)
        return
    og.LOCKED_SPLIT_MD5 = c.PINS["split_md5"]
    og.EXPECT_TEST = dict(c.PINS["expect_test"])
    c50.EXPECT_TEST = dict(c.PINS["expect_test"])
    c50.EXPECT_POS = dict(c.PINS["expect_pos"])
    c50.EXPECT_VAL = dict(c.PINS["expect_val"])


patch_vendor()


def paths150(d150):
    d = Path(d150)
    return {"manifest": d / "work" / "cache" / "manifest.npz", "nights": d / "work" / "cache" / "nights",
            "ckpt": lambda f, e, s: d / "work" / "ckpt" / "ssl" / f / e / f"seed{s}" / "final.pt",
            "heads": lambda f: d / "work" / "heads" / f / "ssl" / "heads.npz",
            "head_json": lambda f: sorted(glob.glob(str(d / "results" / f"0150_head_{f}_ssl*.json")))}


def emb_path(f, e, s):
    return c.P("work", "emb", f, e, f"seed{s}.npy")


# ------------------------------------------------------------------ shared loading
def load_world(a, need_nights_md5=False):
    sp = c50.load_split_checked(a.split)
    order = [n for n, _ in c50.all_nights(sp)]
    site = np.asarray([s for _, s in c50.all_nights(sp)])
    c.check_md5(a.a1_oof, c.PINS["a1_oof_md5"], "0148 A1 OOF")
    c.assert_no_banned(c.npz_keys(a.a1_oof), "0148 A1 OOF")
    lab = c50.load_labels(a.a1_oof, c.PINS["a1_oof_md5"], sp)          # 0150's own label source (y, age, site)
    y = np.asarray([lab[n][0] for n in order], int)
    age = np.asarray([lab[n][1] for n in order], float)
    if not np.array_equal(np.asarray([lab[n][2] for n in order]), site):
        c.refuse("A1 OOF site column != split", 5)
    P150 = paths150(a.d150)
    c.check_md5(P150["manifest"], c.PINS["manifest_md5"], "0150 cache manifest")
    z = c.load_npz_checked(P150["manifest"], "0150 cache manifest")
    if str(z["schema"]) != "0150_manifest_v1":
        c.refuse("0150 manifest schema", 5)
    mid = [str(x) for x in z["night_ids"].tolist()]
    if mid != order:
        c.refuse("0150 manifest night order != split order", 5)
    usable = np.asarray(z["usable"], bool)
    n_sel = np.asarray(z["n_sel"], int)
    nmd5 = [str(x) for x in z["md5"].tolist()]
    if need_nights_md5:
        for n, m in zip(order, nmd5):
            p = P150["nights"] / f"{n}.npz"
            if not p.is_file():
                c.refuse("0150 cache night missing", 5)
            if c.md5(p) != m:
                c.refuse("0150 cache night md5 != manifest (cache changed after assemble)", 5)
            c.assert_no_banned(c.npz_keys(p), "0150 cache night")
    return {"sp": sp, "order": order, "site": site, "y": y, "age": age, "usable": usable, "n_sel": n_sel,
            "P150": P150, "pos": {n: i for i, n in enumerate(order)}}


def fold_sets(W, f):
    """0150 cmd_head: fit = usable nights of train u val (0150 order); test = the round's test list (all nights)."""
    fit_ids, te_ids = c50.fold_lists(W["sp"], f)
    fit_idx = np.asarray([W["pos"][n] for n in fit_ids if W["usable"][W["pos"][n]]], int)
    te_idx = np.asarray([W["pos"][n] for n in te_ids], int)
    return fit_idx, te_idx


def masks_for(nsel_rows, use_rows):
    M = np.zeros((len(nsel_rows), K), bool)
    for i, (k, u) in enumerate(zip(nsel_rows, use_rows)):
        if u:
            M[i, :int(k)] = True
    return M


# ------------------------------------------------------------------ workers (spawn; 4 torch threads each)
_W = {}


def _winit(cache_dir, order, usable, n_sel):
    import torch
    ssl.device_guard("cpu", 0.0, 0.0)            # 0150 cmd_head order: device_guard, then set_num_threads
    _W["torch"] = c.torch_cpu_guard(torch)
    _W.update(cache_dir=cache_dir, order=order, usable=usable, n_sel=n_sel)


def _nights():
    if "eeg" not in _W:
        nd = Path(_W["cache_dir"])
        eeg = {}
        for i, (n, u) in enumerate(zip(_W["order"], _W["usable"])):
            if not u:
                continue
            z = cch.load_night(nd, n)
            if not bool(z["usable_night"]) or int(z["n_sel"]) != int(_W["n_sel"][i]):
                c.refuse("cache night usable / n_sel != manifest", 5)
            eeg[i] = z["eeg"]
        _W["eeg"] = eeg
    return _W["eeg"]


def _embed_task(t):
    f, e, s, ckpt, out = t
    t0 = time.time()
    import torch
    st = torch.load(ckpt, map_location="cpu")
    c.assert_no_banned(list(st), "0150 checkpoint keys")
    c.assert_no_banned(list(st.get("meta", {})), "0150 checkpoint meta keys")
    meta = st.get("meta", {})
    chk = {"fold": meta.get("fold") == f, "family": meta.get("family") == "ssl",
           "enc_cfg": (st.get("enc_cfg") or {}).get("name") == e, "seed": int(st.get("seed", -1)) == int(s),
           "split_md5": meta.get("split_md5") == c.PINS["split_md5"],
           "cache_manifest_md5": meta.get("cache_manifest_md5") == c.PINS["manifest_md5"]}
    if not (chk["fold"] and chk["family"] and chk["enc_cfg"] and chk["seed"]):
        c.refuse(f"checkpoint identity mismatch {f}/{e}/seed{s}: {chk}", 7)
    enc, _st = ssl.load_encoder(ckpt, "cpu")
    nights = _nights()
    E = np.zeros((len(_W["order"]), K, ssl.EMB), np.float32)
    for i, x in nights.items():
        h = ssl.embed(enc, x, "cpu")              # one call per night, as 0150 cmd_head
        E[i, :len(h)] = h
    m = c.save_npy_once(out, E)
    return {"fold": f, "enc": e, "seed": s, "ckpt_md5": c.md5(ckpt), "emb_md5": m, "meta_checks": chk,
            "n_embedded": len(nights), "sec": round(time.time() - t0, 2), "torch": _W["torch"]}


def _fit_one(H, M, y, age, seed):
    return hd.fit_head(H, M, y, age, "pairwise", seed=seed)


def _ref_task(t):
    f, e, s, fit_idx, te_idx, use, n_sel, y, age = t
    t0 = time.time()
    E = np.load(emb_path(f, e, s), allow_pickle=False)
    Hf = E[fit_idx].astype(np.float64)
    Mf = masks_for(n_sel[fit_idx], use[fit_idx])
    Ht = E[te_idx].astype(np.float64)
    te_use = use[te_idx]
    Mt = masks_for(n_sel[te_idx], te_use)
    fit = _fit_one(Hf, Mf, y[fit_idx], age[fit_idx], s)
    st_, _w = hd.predict(fit, Ht, Mt)
    te = np.full(len(te_idx), np.nan)
    te[te_use] = st_[te_use]
    return {"fold": f, "enc": e, "seed": s, "fit": fit["fit_score"], "te": te, "n_pairs": fit["n_pairs"],
            "loss": fit["final_loss"], "sec": round(time.time() - t0, 2)}


def _lc_task(t):
    T, e, s, sets, te_idx, lo_sets, use, n_sel, y, age = t
    t0 = time.time()
    E = np.load(emb_path(T, e, s), allow_pickle=False)
    Ht = E[te_idx].astype(np.float64)
    te_use = use[te_idx]
    Mt = masks_for(n_sel[te_idx], te_use)
    out = {}
    for tag, fit_idx in sets:
        fit = _fit_one(E[fit_idx].astype(np.float64), masks_for(n_sel[fit_idx], use[fit_idx]), y[fit_idx],
                       age[fit_idx], s)
        st_, _w = hd.predict(fit, Ht, Mt)
        te = np.full(len(te_idx), np.nan)
        te[te_use] = st_[te_use]
        lo_idx = lo_sets[tag]
        lo = np.full(len(lo_idx), np.nan)
        if len(lo_idx):
            lu = use[lo_idx]
            sl, _w2 = hd.predict(fit, E[lo_idx].astype(np.float64), masks_for(n_sel[lo_idx], lu))
            lo[lu] = sl[lu]
        out[tag] = {"fit": fit["fit_score"], "te": te, "lo": lo, "n_pairs": fit["n_pairs"], "loss": fit["final_loss"]}
    return {"T": T, "enc": e, "seed": s, "res": out, "sec": round(time.time() - t0, 2)}


def run_tasks(fn, tasks, workers, init=None):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ia = init or ("", [], [], [])
    if workers == 1:
        _winit(*ia)
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_winit,
                             initargs=ia) as ex:
        return list(ex.map(fn, tasks))


# ------------------------------------------------------------------ commands
def cmd_embed(a):
    t0 = time.time()
    w = c.guards(a.workers)
    folds = [f for f in a.folds.split(",") if f]
    if not folds or any(f not in c.REF_FOLDS for f in folds) or not set(c.TARGETS) <= set(folds):
        c.refuse("--folds must include I0006 and I0002 (S0001 optional, report-only)", 2)
    out_json = c.P("results", "embed_0160.json")
    c.check_out(out_json)
    W = load_world(a, need_nights_md5=True)
    P150 = W["P150"]
    tasks = []
    for f in folds:
        for e in ENCS:
            for s in SEEDS:
                ck = P150["ckpt"](f, e, s)
                if not ck.is_file():
                    c.refuse(f"0150 encoder checkpoint missing: ssl/{f}/{e}/seed{s}/final.pt", 5)
                c.check_out(emb_path(f, e, s))
                tasks.append((f, e, s, str(ck), str(emb_path(f, e, s))))
    c.log(f"embed: {len(tasks)} encoders ({','.join(folds)}), {int(W['usable'].sum())} usable nights each, workers {w} "
          f"x {c.THREADS_PER_WORKER} threads, CPU only")
    res = run_tasks(_embed_task, tasks, w, (str(P150["nights"]), W["order"], W["usable"], W["n_sel"]))
    checks = {}
    for f in folds:
        hp = P150["heads"](f)
        c.check_md5(hp, c.PINS["heads_md5"][f], f"0150 heads.npz {f}/ssl")
        z = c.load_npz_checked(hp, f"0150 heads.npz {f}")
        fit_idx, te_idx = fold_sets(W, f)
        same_ids = ([str(x) for x in z["fit_ids"].tolist()] == [W["order"][i] for i in fit_idx]
                    and [str(x) for x in z["test_ids"].tolist()] == [W["order"][i] for i in te_idx])
        same_use = bool(np.array_equal(np.asarray(z["test_usable"], bool), W["usable"][te_idx]))
        same_enc = ([str(x) for x in z["enc_names"].tolist()] == ENCS and [int(x) for x in z["seeds"].tolist()] == SEEDS)
        stored = np.asarray(z["fit_nightmean"])
        bit, mx, smax = True, 0.0, float(np.abs(stored.astype(np.float64)).max()) if stored.size else 0.0
        for ei, e in enumerate(ENCS):
            for si, s in enumerate(SEEDS):
                E = np.load(emb_path(f, e, s), mmap_mode="r", allow_pickle=False)
                nm = np.asarray([np.asarray(E[i, :W["n_sel"][i]]).mean(0) for i in fit_idx]).astype(np.float16)
                d = np.abs(nm.astype(np.float64) - stored[:, ei, si].astype(np.float64))
                bit &= bool(np.array_equal(nm, stored[:, ei, si]))
                mx = max(mx, float(d.max()) if d.size else 0.0)
        hj = [p for p in P150["head_json"](f) if json.loads(Path(p).read_text()).get("heads_npz_md5") == c.PINS["heads_md5"][f]]
        ck_ours = {f"{r['enc']}/seed{r['seed']}": r["ckpt_md5"] for r in res if r["fold"] == f}
        if hj:
            j = json.loads(Path(hj[0]).read_text())
            ck_match = j.get("encoder_ckpt_md5") == ck_ours
            dev = j.get("device_guard")
            hj_md5 = c.md5(hj[0])
        else:
            ck_match, dev, hj_md5 = None, None, None
        meta_ok = all(all(r["meta_checks"].values()) for r in res if r["fold"] == f)
        gross_ok = bool(same_ids and same_use and same_enc and mx <= c.TOL_EMB_REL * max(smax, 1e-12)
                        and ck_match is not False and meta_ok)
        checks[f] = {"fit_test_ids_match_0150": bool(same_ids), "usable_pattern_match_0150": same_use,
                     "enc_seed_layout_match_0150": bool(same_enc), "nightmean_fp16_bitwise": bit,
                     "nightmean_max_abs_diff": mx, "nightmean_max_abs_stored": smax,
                     "gross_rel_tol": c.TOL_EMB_REL, "ckpt_meta_checks_all_ok": meta_ok,
                     "ckpt_md5_vs_0150_head_json": ck_match, "head_json_md5": hj_md5, "head_json_device_guard": dev,
                     "gross_guard_pass": gross_ok, "n_fit_usable": int(len(fit_idx)), "n_test": int(len(te_idx)),
                     "n_test_unusable": int((~W["usable"][te_idx]).sum())}
        c.log(f"embed check {f}: nightmean bitwise {bit}, max|d| {mx:.3g}, ckpt md5 vs 0150 JSON {ck_match}, "
              f"gross guard {'PASS' if gross_ok else 'FAIL'}")
    out = {"exp": c.EXP, "step": "embed", "label": c.LABEL, "version": VERSION, "folds": folds,
           "encoders": [{k: r[k] for k in ("fold", "enc", "seed", "ckpt_md5", "emb_md5", "meta_checks", "n_embedded", "sec")}
                        for r in res],
           "torch": res[0]["torch"] if res else None, "checks_vs_0150": checks,
           "usable_by_site": {s: int(W["usable"][W["site"] == s].sum()) for s in c.SITES},
           "workers": w, "threads_per_worker": c.THREADS_PER_WORKER, "elapsed_s": round(time.time() - t0, 1),
           "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    c.log(f"embed done in {time.time() - t0:.0f} s; JSON md5 {j}")
    return 0


def cmd_ref(a):
    t0 = time.time()
    w = c.guards(a.workers)
    out_json = c.P("results", "ref_fit_0160.json")
    c.check_out(out_json)
    emb = c.read_json(c.P("results", "embed_0160.json"), "embed_0160.json")
    folds = emb["folds"]
    W = load_world(a)
    tasks, sets = [], {}
    for f in folds:
        fit_idx, te_idx = fold_sets(W, f)
        sets[f] = (fit_idx, te_idx)
        c.check_out(c.P("work", "ref", f"ref_{f}.npz"))
        for e in ENCS:
            for s in SEEDS:
                tasks.append((f, e, s, fit_idx, te_idx, W["usable"], W["n_sel"], W["y"], W["age"]))
    c.log(f"ref: {len(tasks)} F-B head refits on the 0150 head training sets, workers {w}")
    res = run_tasks(_ref_task, tasks, w)
    rep = {}
    for f in folds:
        fit_idx, te_idx = sets[f]
        te = np.full((len(te_idx), len(ENCS), len(SEEDS)), np.nan)
        fi = np.full((len(fit_idx), len(ENCS), len(SEEDS)), np.nan)
        pairs = []
        for r in res:
            if r["fold"] == f:
                ei, si = ENCS.index(r["enc"]), SEEDS.index(r["seed"])
                te[:, ei, si], fi[:, ei, si] = r["te"], r["fit"]
                pairs.append(r["n_pairs"])
        rB, per = c50.branch_rank(te, fi)
        z = c.load_npz_checked(W["P150"]["heads"](f), f"0150 heads.npz {f}")
        t50, f50 = np.asarray(z["test_score__fb"], float), np.asarray(z["fit_score__fb"], float)
        rB50, _ = c50.branch_rank(t50, f50)
        dte = np.abs(np.nan_to_num(te - t50, nan=0.0))
        nan_same = bool(np.array_equal(np.isnan(te), np.isnan(t50)))
        m = c.save_npz_once(c.P("work", "ref", f"ref_{f}.npz"), te_idx=te_idx, fit_idx=fit_idx, rB=rB,
                            rB_per_seed=per, test_score=te, fit_score=fi, rB_0150_heads=rB50)
        rep[f] = {"test_score_bitwise_vs_0150": bool(np.array_equal(te, t50, equal_nan=True)),
                  "fit_score_bitwise_vs_0150": bool(np.array_equal(fi, f50, equal_nan=True)),
                  "test_score_max_abs_diff": float(dte.max()), "nan_pattern_same": nan_same,
                  "fit_score_max_abs_diff": float(np.abs(fi - f50).max()),
                  "rB_max_abs_diff_vs_0150_heads": float(np.nanmax(np.abs(rB - rB50))) if np.isfinite(rB).any() else None,
                  "n_pairs_range": [int(min(pairs)), int(max(pairs))], "n_fit_usable": int(len(fit_idx)),
                  "ref_npz_md5": m}
        c.log(f"ref {f}: test scores bitwise vs 0150 {rep[f]['test_score_bitwise_vs_0150']} "
              f"(max|d| {rep[f]['test_score_max_abs_diff']:.3g})")
    out = {"exp": c.EXP, "step": "ref", "version": VERSION, "label": "reference refit (0150 head training set)",
           "folds": rep, "head": {"loss": "pairwise", "lr": hd.LR, "wd": hd.WD, "epochs": hd.EPOCHS},
           "workers": w, "elapsed_s": round(time.time() - t0, 1), "task_sec": [r["sec"] for r in res],
           "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    c.log(f"ref done in {time.time() - t0:.0f} s; JSON md5 {j}")
    return 0


def load_prep(W):
    p = c.P("work", "prep", "prep_0160.npz")
    if not p.is_file():
        c.refuse("prep_0160.npz missing: run lc0160.py prep first", 5)
    z = c.load_npz_checked(p, "prep_0160.npz")
    if [str(x) for x in z["order"].tolist()] != W["order"]:
        c.refuse("prep order != split order", 5)
    if not np.array_equal(np.asarray(z["y"], int), W["y"]):
        c.refuse("prep (demographics) labels != A1 OOF labels used for the heads", 5)
    tags = [str(x) for x in z["tags"].tolist()]
    if tags != [t for t, _, _ in c.fitset_tags()]:
        c.refuse("prep fit-set tags != 0159 order", 5)
    return tags, np.asarray(z["masks"], bool)


def cmd_lc(a):
    t0 = time.time()
    w = c.guards(a.workers)
    gate = c.read_json(c.P("results", "refgate_0160.json"), "refgate_0160.json")
    if gate.get("pass") is not True:
        c.refuse("reference gate did not pass (rc 7 earlier): LC heads are not fitted", 7)
    out_json = c.P("results", "lc_fit_0160.json")
    c.check_out(out_json)
    W = load_world(a)
    tags, masks = load_prep(W)
    s1 = W["site"] == "S0001"
    sets, lo_sets, info = [], {}, {}
    for k, tg in enumerate(tags):
        m = masks[k]
        if (m & ~s1).any():
            c.refuse("subsample contains a non-S0001 night", 5)
        sets.append((tg, np.flatnonzero(m & W["usable"])))
        lo_sets[tg] = np.flatnonzero(s1 & ~m)
        info[tg] = {"n_subsample": int(m.sum()), "n_pos_subsample": int(W["y"][m].sum()),
                    "n_fit_usable": int((m & W["usable"]).sum()), "n_pos_fit_usable": int(W["y"][m & W["usable"]].sum()),
                    "n_S0001_left_out": int(lo_sets[tg].size)}
    tasks = []
    for T in c.TARGETS:
        _f, te_idx = fold_sets(W, T)
        for tg in tags:
            c.check_out(c.P("work", "lc", f"{tg}__{T}.npz"))
        for e in ENCS:
            for s in SEEDS:
                tasks.append((T, e, s, sets, te_idx, lo_sets, W["usable"], W["n_sel"], W["y"], W["age"]))
    c.log(f"lc: {len(tasks)} encoder tasks x {len(tags)} fit sets = {len(tasks) * len(tags)} F-B head fits, workers {w}")
    res = run_tasks(_lc_task, tasks, w)
    rep = {}
    for T in c.TARGETS:
        _f, te_idx = fold_sets(W, T)
        for tg, fit_idx in sets:
            lo_idx = lo_sets[tg]
            te = np.full((len(te_idx), len(ENCS), len(SEEDS)), np.nan)
            fi = np.full((len(fit_idx), len(ENCS), len(SEEDS)), np.nan)
            lo = np.full((len(lo_idx), len(ENCS), len(SEEDS)), np.nan)
            pairs, losses = [], []
            for r in res:
                if r["T"] == T:
                    ei, si = ENCS.index(r["enc"]), SEEDS.index(r["seed"])
                    x = r["res"][tg]
                    te[:, ei, si], fi[:, ei, si], lo[:, ei, si] = x["te"], x["fit"], x["lo"]
                    pairs.append(x["n_pairs"])
                    losses.append(x["loss"])
            rB, per = c50.branch_rank(te, fi)
            rlo, _ = c50.branch_rank(lo, fi) if len(lo_idx) else (np.zeros(0), None)
            m = c.save_npz_once(c.P("work", "lc", f"{tg}__{T}.npz"), te_idx=te_idx, fit_idx=fit_idx, lo_idx=lo_idx,
                                rB=rB, rB_per_seed=per, rB_lo=rlo, test_score=te, fit_score=fi)
            rep[f"{tg}__{T}"] = {**info[tg], "n_pairs_range": [int(min(pairs)), int(max(pairs))],
                                 "final_loss_mean": float(np.mean(losses)), "npz_md5": m}
    out = {"exp": c.EXP, "step": "lc", "version": VERSION, "label": c.LABEL, "caveat": c.CAVEAT, "units": rep,
           "fit_sets": info, "workers": w, "elapsed_s": round(time.time() - t0, 1),
           "task_sec": [r["sec"] for r in res], "run_info": c.run_info()}
    j = c.write_json_once(out_json, out, W["order"])
    c.log(f"lc done in {time.time() - t0:.0f} s; JSON md5 {j}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("embed", "ref", "lc"):
        p = sub.add_parser(name)
        p.add_argument("--split", default=c.SERVER["split"])
        p.add_argument("--a1-oof", default=c.SERVER["a1_oof"])
        p.add_argument("--d150", default=c.SERVER["d150"])
        p.add_argument("--workers", type=int, default=3)
        if name == "embed":
            p.add_argument("--folds", default="I0006,I0002,S0001")
    a = ap.parse_args(argv)
    return {"embed": cmd_embed, "ref": cmd_ref, "lc": cmd_lc}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
