#!/usr/bin/env python3
"""0150 runner 1.0.0 (rnd 2026-10-27 UTC+8). DESIGN.rnd.md (LOCKED, md5 c685e45b...). Head runs it on the server; rnd never launches.

Subcommands (record-level files only under ALLOWED_ROOT; every aggregate JSON is night-ID free; write-once everywhere)
  env-probe       packages, torch ops (Conv1d / GroupNorm / AdamW / fft), CUDA + free VRAM (read only), vendor imports
  cache           64-Hz 128-epoch EEG cache per night (CPU; --shard k/n; --resume skips finished nights)
  cache-assemble  all split nights present -> manifest (per-night md5) + aggregate md5 (Head item 5)
  pretrain        one SSL encoder (--family ssl|noaux --fold --enc --seed; 'all' loops) on the fold's training-site nights;
                  resumable; free-VRAM guard + per-process VRAM cap
  o1-fitscores    O1 = 0149 winner (select JSON + unit OOF, md5 pinned; STOP if missing): reload 0149 checkpoints -> fit-set
                  scores; reproduction gate <= 1e-9 on the 0149 test OOF
  head            frozen embeddings (ssl | noaux | rand | sfm) -> 258-param attention heads (B-ours + F-B on ssl)
  blend           inductive ranks rA (O1) / rB (branch), rF = 0.6 rA + 0.4 rB (rB := rA for unusable nights)
  score           primary K - A1, novelty K - F-blend, Holm k = 4 (a1..a4), descriptive arms, seed spread
  attention-analysis / site-probe   pre-registered descriptive aggregates (DESIGN 5 / 8 (3))
The transductive arm T is DEFERRED (Head 6): there is no --transductive option.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import core0150 as c50  # noqa: E402  (imports core0149 -> vendored Lotus tree on sys.path, cwd-independent)
import oofgate as og  # noqa: E402

c50.cc49.c48.ensure_vendor_on_path()

import cache_0150 as cch  # noqa: E402
import head0150 as hd  # noqa: E402
import o1_0150 as o1  # noqa: E402
import ssl0150 as ssl  # noqa: E402

VERSION = "0150 1.0.0"
CODE_FILES = [Path(__file__).resolve()] + [HERE / f for f in (
    "core0150.py", "cache_0150.py", "ssl0150.py", "head0150.py", "o1_0150.py", "core0149.py", "core0148.py",
    "upvk8_0149.py", "ci_eval.py", "oofgate.py")]
CONTAMINATION = "SleepFM pretraining may overlap part of our data; extent unknown."


def selftest_override(name, default, cast=int):
    v = os.environ.get(name)
    if v is None:
        return default
    if not c50.selftest_mode():
        og.refuse(f"{name} is a selftest-only override")
    return cast(v)


def run_info():
    return og.run_info(CODE_FILES)


def common_checks():
    c50.check_bytecode()
    c50.check_integrity()


def jdump(obj):
    print(json.dumps(og.clean(obj), sort_keys=True))


# ------------------------------------------------------------------ env-probe
def cmd_env_probe(args):
    info = {"exp": "0150", "version": VERSION, "executable": sys.executable, "packages": {}, "hard_blockers": [],
            "gpu": {}, "notes": []}
    for mod in ("numpy", "scipy", "sklearn", "torch", "xgboost", "lightgbm", "joblib"):
        try:
            m = __import__(mod)
            info["packages"][mod] = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            info["packages"][mod] = None
            info["hard_blockers"].append(f"{mod} MISSING ({type(e).__name__})")
    try:
        from scipy.signal import resample_poly  # noqa: F401
        import torch
        enc, proj, aux = ssl.build_models(56)
        x = torch.zeros(2, 4, c50.EPOCH_LEN)
        g = torch.Generator()
        g.manual_seed(1)
        loss = ssl.nt_xent(proj(enc(ssl.augment(x + 1.0, ssl.AUG["strong"], g))), proj(enc(x + 1.0)))
        loss.backward()
        torch.optim.AdamW(enc.parameters(), lr=1e-3).step()
        info["torch_ops"] = {"conv1d_groupnorm_fft_adamw": "OK", "encoder_plus_projector_params": ssl.n_params(enc, proj),
                             "batchnorm_present": ssl.has_batchnorm(enc, proj, aux),
                             "head_params": ssl.n_params(hd.make_head(56))}
        info["gpu"]["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            idx = ssl.cuda_index("cuda")
            free, total = torch.cuda.mem_get_info(idx)
            info["gpu"].update({"device": torch.cuda.get_device_name(idx), "cuda_index": idx,
                                "free_mb": round(free / 2 ** 20), "total_mb": round(total / 2 ** 20)})
    except Exception as e:  # noqa: BLE001
        info["hard_blockers"].append(f"torch ops check failed ({type(e).__name__})")
    try:
        info["torch_origin"] = c50.torch_origin()
        print(f"TORCH-ORIGIN {info['torch_origin']['torch_version']} {info['torch_origin']['torch_file']} "
              f"check={info['torch_origin']['check']}", file=sys.stderr, flush=True)
        if info["torch_origin"]["check"] == "mismatch":
            info["hard_blockers"].append("torch does not resolve to the documented encoder-sleepfm site-packages via "
                                         "lotus_shared_encoder_readonly.pth (see torch_origin)")
    except Exception as e:  # noqa: BLE001
        info["hard_blockers"].append(f"torch origin check failed ({type(e).__name__})")
    try:
        L = c50.cc49.import_lotus()
        from scripts.r8_v4_estimators import estimator_parameters  # noqa: F401,WPS433
        info["vendor_import"] = "OK" if callable(L["positive_probability"]) else "FAIL"
    except Exception as e:  # noqa: BLE001
        info["vendor_import"] = f"FAIL:{type(e).__name__}"
        info["hard_blockers"].append("vendored Lotus import failed")
    try:
        cch.import_0146()
        info["reuse_integrity"] = c50.check_integrity()
    except SystemExit:
        info["hard_blockers"].append("byte-copy integrity failed")
    if args.require_cuda and not info["gpu"].get("cuda_available"):
        info["hard_blockers"].append("CUDA not available (GPU steps blocked)")
    if not args.require_cuda and not info["gpu"].get("cuda_available"):
        info["notes"].append("no CUDA here: GPU steps (pretrain / embedding on cuda) cannot run in this interpreter")
    info["status"] = "BLOCKED" if info["hard_blockers"] else "OK"
    jdump(info)
    return 3 if info["hard_blockers"] else 0


# ------------------------------------------------------------------ cache
def cmd_cache(args):
    common_checks()
    c50.check_tmp()
    c50.check_out(args.out)
    c50.check_in_root(args.cache_dir, "--cache-dir")
    sp = c50.load_split_checked(args.split)
    x46 = cch.import_0146()
    k, n = (int(v) for v in args.shard.split("/"))
    nights = [(nid, s) for i, (nid, s) in enumerate(c50.all_nights(sp)) if i % n == k]
    nd = Path(args.cache_dir) / "nights"
    nd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    agg = {s: {"n": 0, "written": 0, "skipped_existing": 0, "why": {}, "usable_nights": 0, "ch_present": [0, 0, 0, 0]}
           for s in c50.SITES}
    for nid, site in nights:
        a = agg[site]
        a["n"] += 1
        p = nd / f"{nid}.npz"
        if p.exists():
            if args.resume and cch.night_file_ok(p):
                a["skipped_existing"] += 1
                continue
            og.refuse("a cache night file exists (use --resume to skip finished nights; corrupt files must be "
                      "moved aside by Head)", 4)
        why, arr = cch.process_night(x46, args.data_root, site, nid)
        if arr is None:
            og.refuse(f"EEG cache: a night failed ({why}); nothing else changed", 6)
        c50.save_new_npz(p, **arr)
        a["written"] += 1
        w = str(arr["why"])
        a["why"][w] = a["why"].get(w, 0) + 1
        a["usable_nights"] += int(bool(arr["usable_night"]))
        a["ch_present"] = [x + int(b) for x, b in zip(a["ch_present"], arr["ch_present"].tolist())]
    out = {"exp": "0150", "version": VERSION, "kind": "EEG cache shard (aggregates only)", "shard": args.shard,
           "split_md5": sp["md5"], "by_site": agg, "channels": list(c50.CHANNELS), "fs": c50.FS,
           "elapsed_s": round(time.time() - t0, 1), "run_info": run_info()}
    c50.write_json_new(args.out, out, [x for x, _ in nights])
    jdump({"status": "OK", "written": sum(a["written"] for a in agg.values())})
    return 0


def cmd_cache_assemble(args):
    common_checks()
    c50.check_out(args.out)
    c50.check_out(args.manifest)
    sp = c50.load_split_checked(args.split)
    nd = Path(args.cache_dir) / "nights"
    ids, sites, md5s, usable, nsel, nfull, why = [], [], [], [], [], [], []
    for nid, s in c50.all_nights(sp):
        p = nd / f"{nid}.npz"
        if not cch.night_file_ok(p):
            og.refuse("EEG cache incomplete: a split night has no valid cache file", 6)
        z = cch.load_night(nd, nid)
        ids.append(nid)
        sites.append(s)
        md5s.append(og.md5_file(p))
        usable.append(bool(z["usable_night"]))
        nsel.append(int(z["n_sel"]))
        nfull.append(int(z["n_full_windows"]))
        why.append(str(z["why"]))
    agg_md5 = __import__("hashlib").md5("\n".join(md5s).encode()).hexdigest()
    man_md5 = c50.save_new_npz(args.manifest, night_ids=np.asarray(ids), site=np.asarray(sites), md5=np.asarray(md5s),
                               usable=np.asarray(usable), n_sel=np.asarray(nsel), n_full=np.asarray(nfull),
                               aggregate_md5=np.asarray(agg_md5), schema=np.asarray("0150_manifest_v1"))
    site = np.asarray(sites)
    by = {}
    for s in c50.SITES:
        m = site == s
        w = {}
        for x in np.asarray(why)[m].tolist():
            w[x] = w.get(x, 0) + 1
        by[s] = {"n": int(m.sum()), "usable_nights": int(np.asarray(usable)[m].sum()),
                 "rB_replaced_by_rA": int((~np.asarray(usable)[m]).sum()), "why": w,
                 "n_sel_mean": float(np.mean(np.asarray(nsel)[m]))}
    out = {"exp": "0150", "version": VERSION, "kind": "EEG cache manifest (aggregates only)", "split_md5": sp["md5"],
           "eeg_cache_aggregate_md5": agg_md5, "manifest_md5": man_md5, "n_nights": len(ids), "by_site": by,
           "rule": "aggregate md5 = md5 of the per-night file md5s joined by newline in split test-list order",
           "run_info": run_info()}
    c50.write_json_new(args.out, out, ids)
    jdump({"status": "OK", "eeg_cache_aggregate_md5": agg_md5, "manifest_md5": man_md5})
    return 0


def load_manifest(path, md5):
    if not Path(path).is_file() or og.md5_file(path) != md5:
        og.refuse("--cache-manifest missing or md5 != --cache-manifest-md5")
    z = np.load(path, allow_pickle=False)
    if str(z["schema"]) != "0150_manifest_v1":
        og.refuse("manifest schema")
    return {str(n): str(m) for n, m in zip(z["night_ids"].tolist(), z["md5"].tolist())}


def load_nights(cache_dir, manifest, ids):
    nd = Path(cache_dir) / "nights"
    out = {}
    for n in ids:
        if n not in manifest:
            og.refuse("night not in the cache manifest")
        if og.md5_file(nd / f"{n}.npz") != manifest[n]:
            og.refuse("cache night md5 != manifest (cache changed after assemble)", 5)
        out[n] = cch.load_night(nd, n)
    return out


# ------------------------------------------------------------------ pretrain
def _pick(values, sel, what):
    if sel == "all":
        return list(values)
    hit = [v for v in values if str(v.get("name") if isinstance(v, dict) else v) == str(sel)]
    if not hit:
        og.refuse(f"unknown {what} {sel!r}")
    return hit


def cmd_pretrain(args):
    common_checks()
    c50.check_tmp()
    c50.check_out(args.out)
    c50.check_in_root(args.ckpt_root, "--ckpt-root")
    if args.family not in ("ssl", "noaux"):
        og.refuse("--family must be ssl or noaux (B-RAND is never trained; T is deferred)")
    if args.fold not in c50.SITES:
        og.refuse("--fold must be a site code")
    sp = c50.load_split_checked(args.split)
    man = load_manifest(args.cache_manifest, args.cache_manifest_md5)
    fit_ids, _te = c50.fold_lists(sp, args.fold)
    N = load_nights(args.cache_dir, man, fit_ids)
    use = [n for n in fit_ids if bool(N[n]["usable_night"])]
    if len(use) < 4:
        og.refuse("fewer than 4 usable training-site nights for pretraining")
    encs = _pick(c50.ENCODERS[args.family], args.enc, "--enc")
    seeds = [int(s) for s in (c50.SEEDS if args.seed == "all" else [args.seed])]
    if any(s not in c50.SEEDS for s in seeds):
        og.refuse("--seed must be 56 / 57 / 58 / all")
    epochs = selftest_override("LOTUS_0150_EPOCHS", ssl.EPOCHS)
    max_rounds = selftest_override("LOTUS_0150_MAX_ROUNDS", None)
    stop_after = selftest_override("LOTUS_0150_STOP_AFTER", None)
    guard = ssl.device_guard(args.device, args.min_free_gpu_mb, args.max_vram_mb)
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    jobs = []
    t0 = time.time()
    for s in seeds:
        tr, ho = ssl.split_holdout(use, args.fold, s)
        pool = ssl.Pool([N[n] for n in tr], max_rounds=max_rounds)
        hold = ssl.Pool([N[n] for n in ho], max_rounds=max_rounds) if len(ho) >= 2 else None
        for e in encs:
            meta = {"exp": "0150", "fold": args.fold, "family": args.family, "n_pool_nights": len(tr),
                    "n_holdout_nights": len(ho), "cache_manifest_md5": args.cache_manifest_md5, "split_md5": sp["md5"],
                    "epochs": int(epochs), "max_rounds": max_rounds, "version": ssl.VERSION}
            d = Path(args.ckpt_root) / args.family / args.fold / e["name"] / f"seed{s}"
            r = ssl.pretrain(pool, hold, e, s, d, meta, device=args.device, epochs=epochs, ckpt_every=args.ckpt_every,
                             resume=not args.no_resume, stop_after_epoch=stop_after,
                             log=lambda m: print(m, file=sys.stderr, flush=True))
            jobs.append({"enc": e["name"], "seed": s, "status": r["status"], "final_md5": r.get("final_md5"),
                         "resumed_from": r.get("resumed_from"), "steps_per_epoch": r.get("steps_per_epoch"),
                         "history": r.get("history"), "elapsed_s": r.get("elapsed_s")})
    out = {"exp": "0150", "version": VERSION, "kind": "pretrain (aggregates only)", "fold": args.fold,
           "family": args.family, "n_usable_fit_nights": len(use), "jobs": jobs, "device_guard": guard,
           "vram_peak": ssl.vram_peak(args.device), "elapsed_s": round(time.time() - t0, 1), "run_info": run_info()}
    c50.write_json_new(args.out, out, fit_ids)
    jdump({"status": "OK", "jobs": len(jobs), "done": sum(j["status"] in ("done", "already_done") for j in jobs)})
    return 0


# ------------------------------------------------------------------ O1
def cmd_o1_fitscores(args):
    common_checks()
    c50.check_tmp()
    c50.check_out(args.out)
    c50.check_out(args.workdir, "--workdir")
    sp = c50.load_split_checked(args.split)
    winner, unit, key, sel, z = o1.read_winner(args.o1_select_json, args.o1_select_md5, args.o1_unit_oof,
                                               args.o1_unit_oof_md5)
    F = o1.load_features(args.features_0149, args.features_0149_md5)
    res = o1.fit_scores(unit, key, z, F, sp, Path(args.o1_ckpt_root))
    arrays = {"winner": np.asarray(winner), "unit": np.asarray(unit), "key": np.asarray(key)}
    for f, r in res.items():
        for k in ("fit_ids", "fit_score", "test_ids", "test_score"):
            arrays[f"{k}__{f}"] = np.asarray(r[k])
    md5 = c50.save_new_npz(Path(args.workdir) / "o1_fitscores.npz", **arrays)
    out = {"exp": "0150", "version": VERSION, "kind": "O1 fit-set scores (aggregates only)", "winner": winner,
           "unit": unit, "o1_select_md5": args.o1_select_md5, "o1_unit_oof_md5": args.o1_unit_oof_md5,
           "features_0149_md5": args.features_0149_md5, "o1_fitscores_md5": md5,
           "fit_set": "train u val" if unit == "v2" else "train (K8 training rows)",
           "by_fold": {f: {"n_fit": r["n_fit"], "n_test": r["n_test"], "repro_max_abs_diff": r["repro_max_abs_diff"]}
                       for f, r in res.items()}, "repro_tol": o1.REPRO_TOL, "run_info": run_info()}
    c50.write_json_new(args.out, out, [n for n, _ in c50.all_nights(sp)])
    jdump({"status": "OK", "winner": winner, "o1_fitscores_md5": md5})
    return 0


# ------------------------------------------------------------------ head
def _pad(H, n):
    out = np.zeros((n, H.shape[1]), np.float64)
    out[: len(H)] = H
    return out


def _sfm_embed(sfm_dir, nid, night):
    p = Path(sfm_dir) / f"{nid}.npz"
    if not p.is_file():
        og.refuse("0149 SleepFM night file missing for B-SFM", 6)
    with np.load(p, allow_pickle=False) as z:
        nf = int(z["n_full_windows"])
        if nf != int(night["n_full_windows"]):
            og.refuse("0149 SleepFM n_full_windows != EEG cache n_full_windows (different PSG?)", 5)
        emb = z["epoch_emb"]
        idx = np.asarray(night["sel_epoch"], int)
        if idx.size and idx.max() >= emb.shape[0]:
            og.refuse("selected epoch outside the SleepFM full windows", 5)
        return np.asarray(emb[idx, : c50.cc49.BAS_W], np.float32), og.md5_file(p)


def cmd_head(args):
    common_checks()
    c50.check_tmp()
    c50.check_out(args.out)
    hdir = Path(args.workdir) / args.fold / args.branch
    c50.check_out(hdir, "--workdir/<fold>/<branch>")
    c50.check_in_root(args.ckpt_root, "--ckpt-root")
    if args.branch not in c50.BRANCH_HEADS:
        og.refuse("--branch must be ssl / noaux / rand / sfm")
    sp = c50.load_split_checked(args.split)
    lab = c50.load_labels(args.a1_oof, args.a1_oof_md5, sp)
    man = load_manifest(args.cache_manifest, args.cache_manifest_md5)
    fit_ids, te_ids = c50.fold_lists(sp, args.fold)
    N = load_nights(args.cache_dir, man, fit_ids + te_ids)
    fit_use = [n for n in fit_ids if bool(N[n]["usable_night"])]
    te_use = np.asarray([bool(N[n]["usable_night"]) for n in te_ids])
    y = np.asarray([lab[n][0] for n in fit_use], int)
    age = np.asarray([lab[n][1] for n in fit_use], float)
    seeds = list(c50.SEEDS) if args.seeds == "all" else [int(s) for s in args.seeds.split(",")]
    if args.branch != "noaux" and seeds != list(c50.SEEDS):
        og.refuse("--seeds subset is allowed only for B-noaux (Head 6)")
    encs = [{"name": "sfm"}] if args.branch == "sfm" else list(c50.ENCODERS[args.branch])
    hks = c50.BRANCH_HEADS[args.branch]
    E, S, K = len(encs), len(seeds), c50.N_SEL
    nfit, nte = len(fit_use), len(te_ids)
    guard = ssl.device_guard(args.device, args.min_free_gpu_mb, args.max_vram_mb) if args.branch != "sfm" else {}
    Mf = np.zeros((nfit, K), bool)
    Mt = np.zeros((nte, K), bool)
    for i, n in enumerate(fit_use):
        Mf[i, : int(N[n]["n_sel"])] = True
    for i, n in enumerate(te_ids):
        if te_use[i]:
            Mt[i, : int(N[n]["n_sel"])] = True
    res = {hk: {"te": np.full((nte, E, S), np.nan), "fit": np.full((nfit, E, S), np.nan),
                "attn": np.zeros((nte, E, S, K), np.float16), "loss": [], "n_pairs": None} for hk in hks}
    nightmean = np.zeros((nfit, E, S, ssl.EMB), np.float16)
    ck = {}
    sfm_md5 = {}
    t0 = time.time()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    sfm_cache = None
    for ei, e in enumerate(encs):
        for si, s in enumerate(seeds):
            if args.branch == "sfm":
                if sfm_cache is None:
                    def emb_fn(n):
                        v, m = _sfm_embed(args.sfm_nights_dir, n, N[n])
                        sfm_md5[n] = m
                        return v
                    sfm_cache = {n: emb_fn(n) for n in fit_use + [t for t, u in zip(te_ids, te_use) if u]}
                embs = sfm_cache
            else:
                if args.branch == "rand":
                    enc = ssl.random_encoder(s, e["init_offset"], args.device)
                    rp = Path(args.ckpt_root) / "rand" / args.fold / e["name"] / f"seed{s}" / "final.pt"
                    if rp.exists():
                        old, _ = ssl.load_encoder(rp, args.device)
                        if any(not torch.equal(a, b) for a, b in zip(old.state_dict().values(),
                                                                     enc.state_dict().values())):
                            og.refuse("stored B-RAND init differs from the regenerated one", 5)
                    else:
                        c50.write_once_torch(rp, {"enc": enc.state_dict(), "seed": s, "init_seed":
                                                  ssl.init_seed_for(s, e["init_offset"]), "note": "B-RAND frozen init"})
                    ck[f"{e['name']}/seed{s}"] = og.md5_file(rp)
                else:
                    fp = Path(args.ckpt_root) / args.branch / args.fold / e["name"] / f"seed{s}" / "final.pt"
                    if not fp.is_file():
                        og.refuse(f"encoder checkpoint missing ({args.branch}/{args.fold}/{e['name']}/seed{s}); run "
                                  "pretrain first", 6)
                    enc, st = ssl.load_encoder(fp, args.device)
                    if st["meta"]["fold"] != args.fold or st["meta"]["family"] != args.branch:
                        og.refuse("encoder checkpoint fold/family mismatch")
                    ck[f"{e['name']}/seed{s}"] = og.md5_file(fp)
                need = fit_use + [t for t, u in zip(te_ids, te_use) if u]
                embs = {n: ssl.embed(enc, N[n]["eeg"], args.device) for n in need}
            Hf = np.stack([_pad(embs[n], K) for n in fit_use])
            Ht = np.stack([_pad(embs[n], K) if u else np.zeros((K, ssl.EMB)) for n, u in zip(te_ids, te_use)])
            nightmean[:, ei, si] = (np.asarray([embs[n].mean(0) for n in fit_use])).astype(np.float16)
            for hk in hks:
                fit = hd.fit_head(Hf, Mf, y, age, c50.HEAD_LOSS[hk], seed=s)
                st_, w_ = hd.predict(fit, Ht, Mt)
                r = res[hk]
                r["fit"][:, ei, si] = fit["fit_score"]
                r["te"][te_use, ei, si] = st_[te_use]
                r["attn"][te_use, ei, si] = np.nan_to_num(w_[te_use], nan=0.0).astype(np.float16)
                r["loss"].append(fit["final_loss"])
                r["n_pairs"] = fit["n_pairs"]
                c50.write_once_torch(hdir / "ckpt" / hk / e["name"] / f"seed{s}.pt",
                                     {"state": fit["model"].state_dict(), "mu": fit["mu"], "sd": fit["sd"],
                                      "loss": c50.HEAD_LOSS[hk], "seed": s, "fold": args.fold})
    stage = np.full((nte, K), -1, np.int8)
    for i, n in enumerate(te_ids):
        k = int(N[n]["n_sel"])
        stage[i, :k] = N[n]["sel_stage"]
    arrays = {"test_ids": np.asarray(te_ids), "fit_ids": np.asarray(fit_use), "test_usable": te_use,
              "test_sel_stage": stage, "enc_names": np.asarray([e["name"] for e in encs]),
              "seeds": np.asarray(seeds), "w_A": np.float64(c50.W_A), "w_B": np.float64(c50.W_B),
              "fit_site": np.asarray([lab[n][2] for n in fit_use]), "fit_nightmean": nightmean,
              "branch": np.asarray(args.branch), "fold": np.asarray(args.fold)}
    for hk, r in res.items():
        arrays[f"test_score__{hk}"] = r["te"]
        arrays[f"fit_score__{hk}"] = r["fit"]
        arrays[f"attn__{hk}"] = r["attn"]
    md5 = c50.save_new_npz(hdir / "heads.npz", **arrays)
    sfm_agg = (__import__("hashlib").md5("\n".join(sfm_md5[n] for n in sorted(sfm_md5)).encode()).hexdigest()
               if sfm_md5 else None)
    out = {"exp": "0150", "version": VERSION, "kind": "heads (aggregates only)", "fold": args.fold,
           "branch": args.branch, "heads": list(hks), "n_fit_usable": nfit, "n_fit_unusable": len(fit_ids) - nfit,
           "n_test": nte, "n_test_unusable_rB_replaced": int((~te_use).sum()), "pos_fit": int(y.sum()),
           "n_pairs": {hk: res[hk]["n_pairs"] for hk in hks},
           "final_loss_mean": {hk: float(np.mean(res[hk]["loss"])) for hk in hks}, "heads_npz_md5": md5,
           "encoder_ckpt_md5": ck, "sleepfm_nights_aggregate_md5": sfm_agg, "seeds": seeds, "device_guard": guard,
           "vram_peak": ssl.vram_peak(args.device) if guard else {}, "elapsed_s": round(time.time() - t0, 1),
           "caveat": CONTAMINATION if args.branch == "sfm" else None, "run_info": run_info()}
    c50.write_json_new(args.out, out, fit_ids + te_ids)
    jdump({"status": "OK", "heads_npz_md5": md5})
    return 0


# ------------------------------------------------------------------ blend
ALL_HK = ("bours", "fb", "brand", "bsfm", "bnoaux")
HK_BRANCH = {"bours": "ssl", "fb": "ssl", "brand": "rand", "bsfm": "sfm", "bnoaux": "noaux"}


def cmd_blend(args):
    common_checks()
    c50.check_out(args.out)
    c50.check_out(args.workdir, "--workdir")
    sp = c50.load_split_checked(args.split)
    if og.md5_file(args.o1_fitscores) != args.o1_fitscores_md5:
        og.refuse("--o1-fitscores md5 mismatch")
    zo = np.load(args.o1_fitscores, allow_pickle=False)
    arrays = {"night_ids": [], "site": [], "rA": [], "O1": []}
    for hk in ALL_HK:
        for k in ("rB", "rBseed", "rF", "replaced"):
            arrays[f"{k}__{hk}"] = []
    md5s, seeds_by = {}, {}
    for f in c50.SITES:
        te = list(sp["rounds"][f]["test"])
        if [str(x) for x in zo[f"test_ids__{f}"].tolist()] != te:
            og.refuse("O1 fit-scores test order != split")
        o1_te = np.asarray(zo[f"test_score__{f}"], float)
        rA = c50.pct_rank(o1_te, np.asarray(zo[f"fit_score__{f}"], float))
        arrays["night_ids"] += te
        arrays["site"] += [f] * len(te)
        arrays["rA"].append(rA)
        arrays["O1"].append(o1_te)
        for hk in ALL_HK:
            p = Path(args.heads_root) / f / HK_BRANCH[hk] / "heads.npz"
            if not p.is_file():
                og.refuse(f"heads missing for {f}/{HK_BRANCH[hk]}; run `head` first", 6)
            md5s[f"{f}/{HK_BRANCH[hk]}"] = og.md5_file(p)
            z = np.load(p, allow_pickle=False)
            if [str(x) for x in z["test_ids"].tolist()] != te:
                og.refuse("heads test order != split")
            rB, per = c50.branch_rank(z[f"test_score__{hk}"], z[f"fit_score__{hk}"])
            rF, rep = c50.blend(rA, rB)
            if not np.array_equal(rep, ~z["test_usable"]):
                og.refuse("replaced nights != unusable nights")
            arrays[f"rB__{hk}"].append(rB)
            arrays[f"rBseed__{hk}"].append(per)
            arrays[f"rF__{hk}"].append(rF)
            arrays[f"replaced__{hk}"].append(rep)
            seeds_by[hk] = [int(s) for s in z["seeds"].tolist()]
    fin = {"night_ids": np.asarray(arrays["night_ids"]), "site": np.asarray(arrays["site"]),
           "rA": np.concatenate(arrays["rA"]), "O1": np.concatenate(arrays["O1"]),
           "w_A": np.float64(c50.W_A), "w_B": np.float64(c50.W_B), "winner": zo["winner"]}
    for hk in ALL_HK:
        fin[f"rB__{hk}"] = np.concatenate(arrays[f"rB__{hk}"])
        fin[f"rBseed__{hk}"] = np.concatenate(arrays[f"rBseed__{hk}"], axis=1)
        fin[f"rF__{hk}"] = np.concatenate(arrays[f"rF__{hk}"])
        fin[f"replaced__{hk}"] = np.concatenate(arrays[f"replaced__{hk}"])
        fin[f"seeds__{hk}"] = np.asarray(seeds_by[hk])
    md5 = c50.save_new_npz(Path(args.workdir) / "blend_0150.npz", **fin)
    site = fin["site"]
    out = {"exp": "0150", "version": VERSION, "kind": "blend (aggregates only)", "blend_md5": md5,
           "weights": {"w_A_O1": c50.W_A, "w_B": c50.W_B, "locked": "Head 8"}, "winner": str(zo["winner"]),
           "heads_md5": md5s, "o1_fitscores_md5": args.o1_fitscores_md5, "seeds": seeds_by,
           "rB_replaced_by_rA": {hk: {s: int(fin[f"replaced__{hk}"][site == s].sum()) for s in c50.SITES}
                                 for hk in ALL_HK},
           "rank": "inductive: percentile within the fit-set (training) distribution; no test-batch dependence",
           "run_info": run_info()}
    c50.write_json_new(args.out, out, fin["night_ids"].tolist())
    jdump({"status": "OK", "blend_md5": md5})
    return 0


# ------------------------------------------------------------------ score
def cmd_score(args):
    import ci_eval as ce
    common_checks()
    c50.check_out(args.out)
    sp = c50.load_split_checked(args.split)
    spmod, sp_meta = ce.import_score_pool(args.score_pool)
    lab = c50.load_labels(args.a1_oof, args.a1_oof_md5, sp)
    if og.md5_file(args.blend) != args.blend_md5:
        og.refuse("--blend md5 mismatch")
    zb = np.load(args.blend, allow_pickle=False)
    za = np.load(args.a1_oof, allow_pickle=False)
    order = [n for n, _ in c50.all_nights(sp)]
    if [str(x) for x in zb["night_ids"].tolist()] != order:
        og.refuse("blend night order != split")
    ia = {str(n): i for i, n in enumerate(za["night_ids"].tolist())}
    y = np.asarray([lab[n][0] for n in order], int)
    age = np.asarray([lab[n][1] for n in order], float)
    site = np.asarray([lab[n][2] for n in order])
    if not np.array_equal(site, np.asarray(zb["site"]).astype(str)):
        og.refuse("blend site column != labels")
    scores = {"A1": np.asarray(za["p_ci"], float)[[ia[n] for n in order]], "O1": np.asarray(zb["O1"], float)}
    seeds = {}
    for hk in ALL_HK:
        scores[c50.BLEND_ARM[hk]] = np.asarray(zb[f"rF__{hk}"], float)
        rb = np.asarray(zb[f"rB__{hk}"], float)
        scores[c50.BRANCH_ARM[hk]] = np.where(np.isfinite(rb), rb, 0.5)
        seeds[hk] = [int(s) for s in zb[f"seeds__{hk}"].tolist()]
    for a, v in scores.items():
        if not np.isfinite(v).all():
            og.refuse(f"arm {a}: nonfinite scores")
    t0 = time.time()
    draws = c50.cc49.boot_draws(site, n_boot=args.n_boot, seed=c50.BOOT_SEED)
    boot = {a: c50.cc49.arm_boot(spmod, y, s, age, site, draws) for a, s in scores.items()}

    def paired(a, b):
        ev = c50.cc49.paired_from_boot(boot[a], boot[b], a, b, y, scores[a], scores[b], site)
        ev["outcome"] = c50.cc49.ci_outcome(ev, a, b)
        return ev
    primary = paired("K", "A1")
    novelty = paired("K", "F-blend")
    comps, pv = {}, {}
    for k, arm, what in c50.HOLM_FAMILY:
        comps[k] = {"delta": f"K - {arm}", "question": what, **paired("K", arm)}
        pv[k] = comps[k]["pooled"]["delta"]["p_one_sided"]
    holm = c50.cc49.holm(pv, alpha=c50.HOLM_ALPHA)
    claims = {k: {"holm_rejected": holm["rejected"][k], "ci_eval_win": comps[k]["outcome"]["category"] == "win",
                  "component_claim": bool(holm["rejected"][k] and comps[k]["outcome"]["category"] == "win")}
              for k, _, _ in c50.HOLM_FAMILY}
    alone = {c50.BRANCH_ARM[hk]: paired(c50.BRANCH_ARM[hk], "A1") for hk in ALL_HK}
    spread = {}
    for hk in ALL_HK:
        rA = np.asarray(zb["rA"], float)
        per = {}
        for si, s in enumerate(seeds[hk]):
            rf, _ = c50.blend(rA, np.asarray(zb[f"rBseed__{hk}"], float)[si])
            per[str(s)] = float(spmod.age_auc(y, rf, age))
        spread[c50.BLEND_ARM[hk]] = {"per_seed": per, "range": max(per.values()) - min(per.values())}
    payload = {"exp": "0150", "version": VERSION, "kind": "score (aggregates only)", "split_md5": sp["md5"],
               "score_pool": sp_meta, "ci_eval_md5": og.md5_file(HERE / "ci_eval.py"), "a1_oof_md5": args.a1_oof_md5,
               "blend_md5": args.blend_md5, "o1_winner": str(zb["winner"]), "n_nights": int(y.size),
               "pos_by_site": {s: int(y[site == s].sum()) for s in c50.SITES},
               "bootstrap": {"n_boot": args.n_boot, "seed": c50.BOOT_SEED, "scheme": "within-site paired, same draws"},
               "point_auroc_age": {a: b["point"] for a, b in boot.items()},
               "primary_K_minus_A1": primary, "novelty_K_minus_Fblend": novelty,
               "novelty_rule": "K counts as 'ours' only if K - F-blend is a ci_eval 'win'",
               "holm_family": {"k": c50.HOLM_K, "thresholds": list(c50.HOLM_THRESHOLDS), "comparisons": comps,
                               "holm": holm}, "component_claims": claims,
               "descriptive": {"branch_alone_vs_A1": alone, "branch_alone_rule":
                               "rank rB; nights with unusable EEG get 0.5 (neutral) in the branch-alone arms only"},
               "seed_spread": spread,
               "notes": {"B-noaux_seeds": seeds["bnoaux"],
                         "B-noaux_precision": ("lower precision: 1 seed (Head 6)" if len(seeds["bnoaux"]) == 1 else
                                               "3 seeds"),
                         "transductive_T": "DEFERRED (Head 6); not run", "contamination": CONTAMINATION,
                         "contamination_applies_to": ["a2", "B-SFM", "blend(O1,B-SFM)", "O1 (SleepFM components)"]},
               "run_info": run_info(), "elapsed_s": round(time.time() - t0, 2)}
    c50.write_json_new(args.out, payload, order)
    jdump({"status": "OK", "primary": primary["outcome"]["category"], "K": boot["K"]["point"]["pooled"],
           "A1": boot["A1"]["point"]["pooled"]})
    return 0


# ------------------------------------------------------------------ descriptive analyses
def cmd_attention(args):
    common_checks()
    c50.check_out(args.out)
    sp = c50.load_split_checked(args.split)
    out = {"exp": "0150", "version": VERSION, "kind": "attention analysis (aggregates only; DESIGN 8 (3))",
           "thresholds": {"collapse_mean_max_w_gt": c50.COLLAPSE_MAX_W, "entropy_max_nats": c50.LN128},
           "degradation": "N/A (0150 has no MoE / multi-task expert structure)",
           "underfitting": "N/A (0150 has no MoE / multi-task expert structure)", "tables": {}, "heads_md5": {}}
    for f in c50.SITES:
        for br, hks in c50.BRANCH_HEADS.items():
            p = Path(args.heads_root) / f / br / "heads.npz"
            if not p.is_file():
                og.refuse(f"heads missing for {f}/{br}", 6)
            out["heads_md5"][f"{f}/{br}"] = og.md5_file(p)
            z = np.load(p, allow_pickle=False)
            use = z["test_usable"]
            stg = z["test_sel_stage"][use]
            for hk in hks:
                A = np.asarray(z[f"attn__{hk}"], np.float64)[use]          # [n, E, S, 128]
                mx = A.max(axis=-1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ent = -np.nansum(np.where(A > 0, A * np.log(A), 0.0), axis=-1)
                mass = {}
                for k, nm in enumerate(c50.STAGES):
                    mk = (stg == k)[:, None, None, :]
                    mass[nm] = float(np.mean((A * mk).sum(-1))) if A.size else None
                out["tables"].setdefault(c50.BRANCH_ARM[hk], {})[f] = {
                    "n_nights": int(use.sum()), "mean_max_weight": float(mx.mean()) if A.size else None,
                    "collapse": bool(mx.mean() > c50.COLLAPSE_MAX_W) if A.size else None,
                    "entropy_mean_nats": float(ent.mean()) if A.size else None, "mass_by_stage": mass,
                    "share_rB_replaced": float((~use).mean())}
    c50.write_json_new(args.out, out, [n for n, _ in c50.all_nights(sp)])
    jdump({"status": "OK"})
    return 0


def site_probe_auc(X, site, seed=c50.BOOT_SEED):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    import upvk8_0149 as k8
    X = np.asarray(X, float)
    s = np.asarray(site).astype(str)
    lab = (s == sorted(set(s.tolist()))[0]).astype(int)
    pred = np.zeros(len(lab))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, lab):
        pre = k8.Preproc().fit(X[tr])
        m = LogisticRegression(max_iter=10000).fit(pre.transform(X[tr]), lab[tr])
        pred[te] = m.predict_proba(pre.transform(X[te]))[:, 1]
    return float(roc_auc_score(lab, pred))


def cmd_site_probe(args):
    common_checks()
    c50.check_out(args.out)
    sp = c50.load_split_checked(args.split)
    out = {"exp": "0150", "version": VERSION, "kind": "site probe (aggregates only; DESIGN 5 descriptive)",
           "method": "LR on night-mean embeddings, 5-fold within the fold's two training sites, AUC of decoding the site",
           "by_fold": {}, "caveat_B-SFM": CONTAMINATION}
    for f in c50.SITES:
        out["by_fold"][f] = {}
        for br in ("ssl", "rand", "sfm", "noaux"):
            z = np.load(Path(args.heads_root) / f / br / "heads.npz", allow_pickle=False)
            X = np.asarray(z["fit_nightmean"], float)
            aucs = [site_probe_auc(X[:, e, s], z["fit_site"]) for e in range(X.shape[1]) for s in range(X.shape[2])]
            if br == "sfm":
                aucs = aucs[:1]                                  # identical embedding for every head seed
            nm = {"ssl": "B-ours (= F-B encoders)", "rand": "B-RAND", "sfm": "B-SFM", "noaux": "B-noaux"}[br]
            out["by_fold"][f][nm] = {"auc_mean": float(np.mean(aucs)), "auc_min": float(np.min(aucs)),
                                     "auc_max": float(np.max(aucs)), "n_encoder_seed": len(aucs)}
    c50.write_json_new(args.out, out, [n for n, _ in c50.all_nights(sp)])
    jdump({"status": "OK"})
    return 0


# ------------------------------------------------------------------ CLI
def build_parser():
    ap = argparse.ArgumentParser(prog="run_0150.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("env-probe")
    p.add_argument("--require-cuda", action="store_true")

    def gpu(p):
        p.add_argument("--device", default="cuda")
        p.add_argument("--min-free-gpu-mb", type=float, default=2200.0)
        p.add_argument("--max-vram-mb", type=float, default=1100.0)

    def cache_in(p):
        p.add_argument("--cache-dir", required=True)
        p.add_argument("--cache-manifest", required=True)
        p.add_argument("--cache-manifest-md5", required=True)

    p = sub.add_parser("cache")
    for a in ("--split", "--data-root", "--cache-dir", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("cache-assemble")
    for a in ("--split", "--cache-dir", "--manifest", "--out"):
        p.add_argument(a, required=True)
    p = sub.add_parser("pretrain")
    for a in ("--split", "--fold", "--family", "--ckpt-root", "--out"):
        p.add_argument(a, required=True)
    cache_in(p)
    p.add_argument("--enc", default="all")
    p.add_argument("--seed", default="all")
    p.add_argument("--ckpt-every", type=int, default=5)
    p.add_argument("--no-resume", action="store_true")
    gpu(p)
    p = sub.add_parser("o1-fitscores")
    for a in ("--split", "--o1-select-json", "--o1-select-md5", "--o1-unit-oof", "--o1-unit-oof-md5", "--o1-ckpt-root",
              "--features-0149", "--features-0149-md5", "--workdir", "--out"):
        p.add_argument(a, required=a not in ("--o1-select-json", "--o1-unit-oof"))
    p = sub.add_parser("head")
    for a in ("--split", "--a1-oof", "--a1-oof-md5", "--fold", "--branch", "--ckpt-root", "--workdir", "--out"):
        p.add_argument(a, required=True)
    cache_in(p)
    p.add_argument("--sfm-nights-dir")
    p.add_argument("--seeds", default="all")
    gpu(p)
    p = sub.add_parser("blend")
    for a in ("--split", "--heads-root", "--o1-fitscores", "--o1-fitscores-md5", "--workdir", "--out"):
        p.add_argument(a, required=True)
    p = sub.add_parser("score")
    for a in ("--split", "--score-pool", "--a1-oof", "--a1-oof-md5", "--blend", "--blend-md5", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--n-boot", type=int, default=c50.N_BOOT)
    for nm in ("attention-analysis", "site-probe"):
        p = sub.add_parser(nm)
        for a in ("--split", "--heads-root", "--out"):
            p.add_argument(a, required=True)
    return ap


CMDS = {"env-probe": cmd_env_probe, "cache": cmd_cache, "cache-assemble": cmd_cache_assemble, "pretrain": cmd_pretrain,
        "o1-fitscores": cmd_o1_fitscores, "head": cmd_head, "blend": cmd_blend, "score": cmd_score,
        "attention-analysis": cmd_attention, "site-probe": cmd_site_probe}


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "score" and args.n_boot != c50.N_BOOT and not c50.selftest_mode():
        og.refuse("--n-boot != 2000 is selftest-only")
    return CMDS[args.cmd](args)


if __name__ == "__main__":
    og.cli(lambda: sys.exit(main()))
