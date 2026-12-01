#!/usr/bin/env python
"""Challenge adapter for the Lotus Sleep Analysts PhysioNet Challenge 2026 entry.

This module is entry-packaging code. It does not edit the vendored sealed 0189d/0200
sources. It does not ship already-trained Challenge-data weights. Official
train_model / load_model / run_model signatures stay in team_code.py.

Training path (non-fixture):
  * Read the organizers' data_folder in official Challenge layout.
  * Build a 0150-style night cache with the vendored cache_0150 / 0146 reader.
  * Retrain the locked 0189d encoder recipe (B1 and B2, six encoders, 50 epochs,
    SWAD 26..50, official max_rounds=None) on a 3-site-complete split:
    every usable night in data_folder, plus the locked 10% SSL holdout
    (split_holdout with fold label COMPLETE, not a LOSO site).
  * Fit locked 0200 heads: L2 on B1 swad26_50 (K1) and L3 on B2 swad26_50
    (B3SWADxL3), head seed = encoder seed.
  * Write inference assets only under model_folder.

Inference:
  * Extract the held-out record, embed with the SWAD-averaged encoders, apply
    the heads, inductive 6-encoder branch_rank, then Q4:
    1/2*imp(K1)+1/2*imp(B3SWADxL3).
  * If more than one seed was trained, night-level scores are the mean of the
    per-seed Q4 values. That aggregation is a Challenge inference choice, not
    the official paper metric (median of five per-seed SSMs).

Seed count is a placeholder (see pins/challenge_seed_budget.json).

A data_folder that contains the file SYNTHETIC_FIXTURE takes a clearly marked
smoke path. The resulting model_folder is written with SYNTHETIC_SMOKE_MODEL
and cannot be used as the scored model unless the synthetic-smoke environment
flag is set (see pins/challenge_seed_budget.json and the smoke script).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

from helper_code import (
    DEMOGRAPHICS_FILE,
    HEADERS,
    find_patients,
    load_age,
    load_demographics,
    load_label,
    load_site_id,
)

PACKAGE_ROOT = Path(__file__).resolve().parent
VENDOR_K25 = PACKAGE_ROOT / "vendor" / "0200_confirm_0189d_k2_5seed_r4"
VENDOR_0189D = VENDOR_K25 / "vendor" / "0189d"
VENDOR_0200 = VENDOR_K25 / "vendor" / "0200_r2"
PINS_DIR = PACKAGE_ROOT / "pins"
SEED_BUDGET_PATH = PINS_DIR / "challenge_seed_budget.json"

SYNTHETIC_MARKER = "SYNTHETIC_FIXTURE"
SMOKE_FLAG = "SYNTHETIC_SMOKE_MODEL"
MANIFEST_NAME = "lotus_cinc_manifest.json"
SPLIT_LABEL = "COMPLETE"
SWAD_TAG = "swad26_50"
SWAD_EPOCHS = tuple(range(26, 51, 2))
EPOCHS = 50
ENC_NAMES = (
    "weak_a0.1",
    "weak_a0.3",
    "weak_a1.0",
    "strong_a0.1",
    "strong_a0.3",
    "strong_a1.0",
)
TRAJ = ("B1", "B2")
CELLS = (
    ("K1", "B1", "L2"),
    ("B3SWADxL3", "B2", "L3"),
)
EMBED_DIM = 128
HEAD_CONST = {
    "P4_TAU": 0.1,
    "P4_ALPHA": 5.0,
    "M_MIN": 5,
    "GATE_L": 8,
    "GATE_SEED_OFFSET": 1000003,
    "AUCM_MARGIN": 1.0,
    "EOA_START": 100,
}
STAGES = ("W", "N1", "N2", "N3", "REM")


def _log(verbose, *parts):
    if verbose:
        print("[lotus_cinc]", *parts, flush=True)


def _is_truthy(val):
    return str(val or "").strip().lower() in {"1", "true", "yes", "on"}


def is_synthetic_fixture(data_folder):
    return (Path(data_folder) / SYNTHETIC_MARKER).is_file()


def smoke_allowed():
    return _is_truthy(os.environ.get("K2_CINC_ALLOW_SYNTHETIC_SMOKE"))


def load_seed_budget():
    if not SEED_BUDGET_PATH.is_file():
        raise FileNotFoundError(f"missing seed-budget placeholder: {SEED_BUDGET_PATH}")
    return json.loads(SEED_BUDGET_PATH.read_text(encoding="utf-8"))


def resolve_seeds():
    """Placeholder seed list. Never silently expands to 10."""
    env = os.environ.get("K2_CINC_SEEDS", "").strip()
    if env:
        seeds = tuple(int(x.strip()) for x in env.split(",") if x.strip())
        if not seeds:
            raise ValueError("K2_CINC_SEEDS is set but empty")
    else:
        budget = load_seed_budget()
        seeds = tuple(int(x) for x in budget["default_entry_seeds"])
    if len(seeds) == 10 or set(seeds) == set(range(56, 66)):
        raise ValueError(
            "this Challenge entry must not silently use 10 seeds; the official "
            "paper 10-seed raise is a separate GPU track. Set a documented 1/3/5 "
            "budget in pins/challenge_seed_budget.json (or K2_CINC_SEEDS) first."
        )
    return seeds


def session_candidates(session):
    raw = str(session).strip()
    out = [raw]
    try:
        numeric = float(raw)
    except (TypeError, ValueError):
        numeric = None
    if numeric is not None and numeric.is_integer() and numeric >= 0:
        padded = f"{int(numeric):02d}"
        if padded not in out:
            out.append(padded)
        bare = str(int(numeric))
        if bare not in out:
            out.append(bare)
    return out


def night_id_and_edf(data_folder, record):
    site = str(record[HEADERS["site_id"]])
    bids = str(record[HEADERS["bids_folder"]])
    session = record[HEADERS["session_id"]]
    root = Path(data_folder) / "physiological_data" / site
    for cand in session_candidates(session):
        nid = f"{bids}_ses-{cand}"
        path = root / f"{nid}.edf"
        if path.is_file():
            return nid, site, path
    # last resort: bids already includes _ses-
    if "_ses-" in bids:
        path = root / f"{bids}.edf"
        if path.is_file():
            return bids, site, path
    return None, site, None


def _work_paths(model_folder):
    mf = Path(model_folder)
    return {
        "model": mf,
        "root_a": mf / "root_a",
        "d150": mf / "d150",
        "tmp": mf / "tmp",
        "root_b": mf / "tmp" / "root_b",
        "nights": mf / "d150" / "work" / "cache" / "nights",
        "manifest_cache": mf / "d150" / "work" / "cache" / "manifest.npz",
        "world": mf / "root_a" / "work" / "world_train.npz",
        "ckpts": mf / "root_a" / "work" / "ckpt",
        "emb": mf / "root_a" / "work" / "emb",
        "heads": mf / "heads",
        "results": mf / "root_a" / "results",
        "entry_manifest": mf / MANIFEST_NAME,
        "smoke_flag": mf / SMOKE_FLAG,
    }


def _vendor_env(paths, extra=None):
    env = os.environ.copy()
    env["ROOT_0189D"] = str(paths["root_a"])
    env["D150_0189D"] = str(paths["d150"])
    env["TMPR_0189D"] = str(paths["tmp"])
    env["ROOT_B_0189D"] = str(paths["root_b"])
    # Official production max_rounds is None. Do not set LOTUS_0189D_MAX_ROUNDS.
    for k in (
        "LOTUS_0189D_SELFTEST",
        "LOTUS_0189D_SELFTEST_ROOT",
        "LOTUS_0189D_EXT",
        "LOTUS_0189D_ENCS",
        "LOTUS_0189D_NBOOT",
        "LOTUS_0189D_MAX_ROUNDS",
        "LOTUS_0189D_FAKEJOB",
        "NVSMI_0189D",
    ):
        env.pop(k, None)
    if extra:
        env.update(extra)
    return env


def _add_vendor_paths():
    for p in (VENDOR_0189D, VENDOR_0200):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def _install_core0189b_standin():
    """Union stand-in so sslw0189d and heads0200 can be imported in one process."""
    _add_vendor_paths()
    import core0189d as c0189

    def _check_out(p):
        import sslw0189d as W

        root = W.SHIM.get("out_root") or c0189.roots()["root"]
        if not c0189.inside(p, root):
            c0189.refuse(f"checkpoint outside the write root: {p}", 4)
        if Path(p).exists():
            c0189.refuse(f"checkpoint exists (write-once): {Path(p).name}", 4)

    def _grid(epochs):
        import sslw0189d as W

        if W.SHIM.get("mode") == "0189b":
            return [20, 30, 40], int(epochs), 20, 2
        if int(epochs) != c0189.SWAD_END:
            c0189.refuse(f"0189d pretrain needs {c0189.SWAD_END} epochs (window 26..50)", 2)
        return [c0189.SWAD_T0], c0189.SWAD_END, c0189.SWAD_T0, c0189.SWAD_STRIDE

    m = sys.modules.get("core0189b")
    if m is None:
        m = types.ModuleType("core0189b")
        sys.modules["core0189b"] = m
    m.STAGE_BATCH_MAX = 256
    m.check_out = _check_out
    m.md5 = c0189.md5
    m.refuse = c0189.refuse
    m.selftest_epochs = lambda: c0189.EPOCHS
    m.swad_t0_grid_for_epochs = _grid
    for k, v in HEAD_CONST.items():
        setattr(m, k, v)
    m.STAGES = STAGES
    m.__doc__ = "lotus_cinc_adapter union stand-in for core0189b (ssl + heads)"
    return m


def _import_ssl():
    _install_core0189b_standin()
    import core0189d as c0189
    import sslw0189d as W

    W.SHIM["out_root"] = c0189.roots()["root"]
    W.SHIM["mode"] = "0189d"
    return W, c0189


def _import_heads():
    _install_core0189b_standin()
    import heads0200 as hz
    import stats0200 as S

    return hz, S


def extract_one_night(data_folder, site, night_id):
    _add_vendor_paths()
    v150 = VENDOR_0189D / "vendor" / "0167" / "vendor" / "0160" / "vendor" / "0150"
    if str(v150) not in sys.path:
        sys.path.insert(0, str(v150))
    import cache_0150 as cch

    x46 = cch.import_0146()
    why, night = cch.process_night(x46, data_folder, site, night_id)
    return why, night


def _write_night(nights_dir, night_id, night):
    nights_dir = Path(nights_dir)
    nights_dir.mkdir(parents=True, exist_ok=True)
    out = nights_dir / f"{night_id}.npz"
    if out.exists():
        return
    # numpy savez_compressed appends .npz unless the path already ends with it,
    # so a ".npz.tmp" suffix would write "*.npz.tmp.npz" and break os.replace.
    tmp = out.with_name(out.name + ".tmp.npz")
    if tmp.exists():
        tmp.unlink()
    np.savez_compressed(tmp, **night)
    os.replace(tmp, out)


def collect_records(data_folder, verbose=False):
    demo = Path(data_folder) / DEMOGRAPHICS_FILE
    if not demo.is_file():
        raise FileNotFoundError(f"missing {DEMOGRAPHICS_FILE} in {data_folder}")
    rows = []
    for rec in find_patients(str(demo)):
        nid, site, edf = night_id_and_edf(data_folder, rec)
        bids = str(rec[HEADERS["bids_folder"]])
        session = rec[HEADERS["session_id"]]
        data = load_demographics(str(demo), bids, session)
        if not data:
            # try padded session for the CSV as well
            data = {}
            for cand in session_candidates(session):
                data = load_demographics(str(demo), bids, cand)
                if data:
                    break
        age = load_age(data) if data else float("nan")
        try:
            y = load_label(data) if data else None
        except ValueError:
            y = None
        site_from_demo = load_site_id(data) if data else site
        rows.append({
            "record": rec,
            "night_id": nid,
            "site": str(site_from_demo),
            "edf": None if edf is None else str(edf),
            "age": age,
            "y": y,
            "bids": bids,
        })
        if nid is None:
            _log(verbose, "no EDF for", bids, "site", site, "session", session)
    return rows


def build_train_world(data_folder, model_folder, verbose=False):
    paths = _work_paths(model_folder)
    paths["nights"].mkdir(parents=True, exist_ok=True)
    rows = collect_records(data_folder, verbose=verbose)
    order, site, y, age, usable, why = [], [], [], [], [], []
    for row in rows:
        if row["night_id"] is None:
            continue
        st, night = extract_one_night(data_folder, row["site"], row["night_id"])
        if night is None:
            _log(verbose, "extract failed", row["night_id"], st)
            continue
        _write_night(paths["nights"], row["night_id"], night)
        ok = bool(night["usable_night"]) and row["y"] in (0, 1) and np.isfinite(row["age"])
        order.append(row["night_id"])
        site.append(row["site"])
        y.append(-1 if row["y"] is None else int(row["y"]))
        age.append(float(row["age"]))
        usable.append(ok)
        why.append(st if st != "ok" else str(night["why"]))
        _log(verbose, "night", row["night_id"], "usable=" + str(ok), "why", why[-1])
    if not order:
        raise RuntimeError("no extractable nights in data_folder")
    order_a = np.asarray(order)
    site_a = np.asarray(site)
    y_a = np.asarray(y, np.int64)
    age_a = np.asarray(age, np.float64)
    usable_a = np.asarray(usable, bool)
    ST = np.full((len(order), EMBED_DIM), -1, np.int8)
    M = np.zeros((len(order), EMBED_DIM), bool)
    _add_vendor_paths()
    v150 = VENDOR_0189D / "vendor" / "0167" / "vendor" / "0160" / "vendor" / "0150"
    if str(v150) not in sys.path:
        sys.path.insert(0, str(v150))
    import cache_0150 as cch

    for i, nid in enumerate(order):
        if not usable_a[i]:
            continue
        st = np.asarray(cch.load_night(paths["nights"], nid)["sel_stage"], np.int8)
        k = min(len(st), EMBED_DIM)
        ST[i, :k], M[i, :k] = st[:k], True
    paths["world"].parent.mkdir(parents=True, exist_ok=True)
    paths["manifest_cache"].parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        paths["world"],
        night_ids=order_a.astype("U"),
        site=site_a.astype("U"),
        y=y_a,
        age=age_a,
        usable=usable_a,
        ST=ST,
        M=M,
        extract_why=np.asarray(why).astype("U"),
        split=np.asarray(SPLIT_LABEL),
        note=np.asarray(
            "Challenge-train world built from data_folder; NOT official world_0189d.npz"
        ),
    )
    np.savez_compressed(
        paths["manifest_cache"],
        night_ids=order_a.astype("U"),
        site=site_a.astype("U"),
        usable=usable_a,
    )
    n_use = int(usable_a.sum())
    classes = sorted(set(int(v) for v in y_a[usable_a].tolist())) if n_use else []
    if n_use < 2 or set(classes) != {0, 1}:
        raise RuntimeError(
            f"usable train nights must include both labels; got n_usable={n_use} classes={classes}"
        )
    _log(verbose, f"world n={len(order)} usable={n_use} sites={sorted(set(site))}")
    return paths


def load_world_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {
            "ids": [str(x) for x in z["night_ids"].tolist()],
            "site": np.asarray([str(x) for x in z["site"].tolist()]),
            "y": np.asarray(z["y"], np.int64),
            "age": np.asarray(z["age"], np.float64),
            "usable": np.asarray(z["usable"], bool),
            "ST": np.asarray(z["ST"]),
            "M": np.asarray(z["M"], bool),
        }


def ckpt_dir(paths, traj, enc, seed):
    return paths["ckpts"] / traj / enc / f"s{int(seed)}"


def emb_path(paths, traj, enc, seed):
    return paths["emb"] / traj / enc / f"seed{int(seed)}_{SWAD_TAG}.npy"


def averaged_enc_path(paths, traj, enc, seed):
    return paths["emb"] / traj / enc / f"seed{int(seed)}_{SWAD_TAG}_encoder.pt"


def head_path(paths, cell, enc, seed):
    return paths["heads"] / cell / enc / f"s{int(seed)}.pt"


def choose_device():
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def cmd_pretrain(args):
    paths = _work_paths(args.model_folder)
    W, c0189 = _import_ssl()
    world = load_world_npz(paths["world"])
    order, site, usable = world["ids"], world["site"], world["usable"]
    # 3-site-complete pool: every usable night, no public site held out.
    pool_ids = sorted(n for n, u in zip(order, usable) if u)
    tr, ho = W.split(pool_ids, SPLIT_LABEL, int(args.seed))
    # Official production max_rounds is None (not the selftest fallback 4).
    pools = W.build_pools(args.traj, tr, ho, c0189.max_rounds())
    d = ckpt_dir(paths, args.traj, args.enc, args.seed)
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "exp": "lotus-wicom-eeg-cinc26",
        "fold": SPLIT_LABEL,
        "arm": args.traj,
        "seed": int(args.seed),
        "n_pool": len(tr),
        "n_holdout": len(ho),
        "split": f"3-site-complete + ssl0150.split_holdout(use, {SPLIT_LABEL!r}, seed)",
        "locked": False,
    }
    t0 = time.time()
    r = W.train(args.traj, pools, W.enc_cfg(args.enc), int(args.seed), d, meta, args.device, epochs=EPOCHS, log=print)
    out = {
        "status": r.get("status"),
        "elapsed_s": round(time.time() - t0, 1),
        "device": args.device,
        "n_pool": len(tr),
        "n_holdout": len(ho),
        "epochs": EPOCHS,
        "swad": list(SWAD_EPOCHS),
    }
    paths["results"].mkdir(parents=True, exist_ok=True)
    jp = paths["results"] / f"pretrain_{args.traj}_{args.enc}_s{int(args.seed)}.json"
    jp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if r.get("status") not in ("done", "already_done"):
        raise RuntimeError(f"pretrain failed: {out}")
    return 0


def cmd_embed(args):
    # CPU step. Caller should set CUDA_VISIBLE_DEVICES="".
    paths = _work_paths(args.model_folder)
    W, c0189 = _import_ssl()
    import torch

    world = load_world_npz(paths["world"])
    d = ckpt_dir(paths, args.traj, args.enc, args.seed)
    enc, info = W.average_window(d, int(args.seed), args.enc, c0189.SWAD_EPOCHS)
    E = W.embed_world(enc, world["ids"], world["usable"])
    out = emb_path(paths, args.traj, args.enc, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise RuntimeError(f"write-once embed exists: {out}")
    np.save(out, E)
    enc_path = averaged_enc_path(paths, args.traj, args.enc, args.seed)
    torch.save({"enc": enc.state_dict(), "seed": int(args.seed), "enc_name": args.enc,
                "tag": SWAD_TAG, "n_averaged": info.get("n_averaged"),
                "epochs": list(SWAD_EPOCHS)}, enc_path)
    return 0


def _serialize_head(fit, path, *, cell, enc, seed, dim):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cell": cell,
        "enc": enc,
        "seed": int(seed),
        "arch": fit.get("arch", "gsrap"),
        "dim": int(dim),
        "m": int(fit["m"]),
        "mu": np.asarray(fit["mu"], np.float64),
        "sd": np.asarray(fit["sd"], np.float64),
        "fit_score": np.asarray(fit["fit_score"], np.float64),
        "state_dict": {k: v.detach().cpu() for k, v in fit["model"].state_dict().items()},
        "p4_tau": HEAD_CONST["P4_TAU"],
        "gate_l": HEAD_CONST["GATE_L"],
        "recipe": "locked 0200 L2/L3; serialized by lotus_cinc_adapter (not a Challenge-data shortcut weight)",
    }
    torch.save(payload, path)


def _load_head(path, hz):
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    HD = hz.HD
    model = HD.make_gsrap(int(payload["seed"]), int(payload["dim"]),
                          float(payload["p4_tau"]), int(payload["gate_l"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return {
        "arch": payload.get("arch", "gsrap"),
        "model": model,
        "mu": np.asarray(payload["mu"], np.float64),
        "sd": np.asarray(payload["sd"], np.float64),
        "m": int(payload["m"]),
        "fit_score": np.asarray(payload["fit_score"], np.float64),
        "enc": payload["enc"],
        "seed": int(payload["seed"]),
        "cell": payload["cell"],
    }


def cmd_fit(args):
    paths = _work_paths(args.model_folder)
    hz, _S = _import_heads()
    hz.check_head_constants()
    world = load_world_npz(paths["world"])
    use = world["usable"]
    E = np.load(emb_path(paths, args.traj, args.enc, args.seed))
    if E.ndim != 3:
        raise RuntimeError(f"embedding rank != 3: {E.shape}")
    y, age, M, ST = world["y"], world["age"], world["M"], world["ST"]
    if set(y[use].tolist()) != {0, 1}:
        raise RuntimeError("fit labels must contain both classes on usable nights")
    if args.head == "L2":
        fit = hz.fit_l2_eoa(E[use], M[use], ST[use], y[use], age[use], None, int(args.seed))["L2"]
    elif args.head == "L3":
        fit = hz.fit_l34(E[use], M[use], ST[use], y[use], age[use], int(args.seed))["L3"]
    else:
        raise ValueError(args.head)
    _serialize_head(fit, head_path(paths, args.cell, args.enc, args.seed),
                    cell=args.cell, enc=args.enc, seed=args.seed, dim=E.shape[-1])
    return 0


def _adapter_cmd(sub, model_folder, env, extra_args, verbose=False):
    cmd = [sys.executable, "-B", str(PACKAGE_ROOT / "lotus_cinc_adapter.py"), sub,
           "--model_folder", str(model_folder), *extra_args]
    _log(verbose, "run", " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(PACKAGE_ROOT), env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{sub} failed with rc {r.returncode}: {cmd}")


def write_manifest(paths, *, kind, seeds, data_folder, extra=None):
    doc = {
        "schema": "lotus-cinc-model-manifest-v1",
        "locked": False,
        "kind": kind,
        "recipe": "0189d encoder + 0200 L2/L3, Q4 after 6-encoder inductive ensemble",
        "split": "3-site-complete (not LOSO); SSL holdout fold label COMPLETE",
        "seeds": list(seeds),
        "encoders": list(ENC_NAMES),
        "trajectories": list(TRAJ),
        "epochs": EPOCHS if kind == "locked_k2_retrain" else extra.get("epochs") if extra else None,
        "swad": list(SWAD_EPOCHS) if kind == "locked_k2_retrain" else None,
        "max_rounds": None,
        "data_folder": str(data_folder),
        "challenge_data_weights_shipped": False,
        "official_world_0189d_copied": False,
        "seed_budget_note": "placeholder; not automatically 10; see pins/challenge_seed_budget.json",
        "night_level_multiseed": "mean of per-seed Q4 probabilities; not the official median-of-SSMs paper metric",
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        doc.update(extra)
    paths["entry_manifest"].write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def train_locked_k2(data_folder, model_folder, verbose=False):
    seeds = resolve_seeds()
    paths = _work_paths(model_folder)
    for key in ("root_a", "d150", "tmp", "root_b", "nights", "ckpts", "emb", "heads", "results"):
        paths[key].mkdir(parents=True, exist_ok=True)
    _log(verbose, "building train world from data_folder (not official world_0189d.npz)")
    build_train_world(data_folder, model_folder, verbose=verbose)
    device = choose_device()
    _log(verbose, "pretrain device", device, "seeds", seeds)
    env_gpu = _vendor_env(paths)
    if device == "cuda" and not env_gpu.get("CUDA_VISIBLE_DEVICES"):
        env_gpu["CUDA_VISIBLE_DEVICES"] = "0"
    env_cpu = _vendor_env(paths, extra={"CUDA_VISIBLE_DEVICES": ""})
    for seed in seeds:
        for traj in TRAJ:
            for enc in ENC_NAMES:
                d = ckpt_dir(paths, traj, enc, seed)
                marker = paths["results"] / f"pretrain_{traj}_{enc}_s{int(seed)}.json"
                if not marker.is_file():
                    _adapter_cmd(
                        "pretrain",
                        model_folder,
                        env_gpu,
                        ["--traj", traj, "--enc", enc, "--seed", str(seed), "--device", device],
                        verbose=verbose,
                    )
                if not emb_path(paths, traj, enc, seed).is_file():
                    _adapter_cmd(
                        "embed",
                        model_folder,
                        env_cpu,
                        ["--traj", traj, "--enc", enc, "--seed", str(seed)],
                        verbose=verbose,
                    )
        for cell, traj, head in CELLS:
            for enc in ENC_NAMES:
                if not head_path(paths, cell, enc, seed).is_file():
                    _adapter_cmd(
                        "fit",
                        model_folder,
                        env_cpu,
                        ["--cell", cell, "--traj", traj, "--head", head, "--enc", enc, "--seed", str(seed)],
                        verbose=verbose,
                    )
    write_manifest(paths, kind="locked_k2_retrain", seeds=seeds, data_folder=data_folder,
                   extra={"device": device})
    _log(verbose, "locked recipe retrain finished; artifacts in", model_folder)
    return paths["entry_manifest"]


def _smoke_random_embed(n, usable, seed, enc_name):
    """Obviously synthetic embeddings. Not the locked encoder and not a scored model."""
    rng = np.random.default_rng([int(seed), sum(map(ord, enc_name)), 20261130])
    E = np.zeros((n, EMBED_DIM, EMBED_DIM), np.float32)
    for i, ok in enumerate(usable):
        if ok:
            E[i] = rng.normal(0, 1, (EMBED_DIM, EMBED_DIM)).astype(np.float32)
    return E


def train_synthetic_smoke(data_folder, model_folder, verbose=False):
    """Packaging-only path. Writes SYNTHETIC_SMOKE_MODEL. Cannot be the scored model."""
    if not is_synthetic_fixture(data_folder):
        raise RuntimeError("synthetic smoke path requires data_folder/SYNTHETIC_FIXTURE")
    seeds = (56,)
    paths = _work_paths(model_folder)
    for key in ("root_a", "d150", "tmp", "heads", "emb", "results"):
        paths[key].mkdir(parents=True, exist_ok=True)
    build_train_world(data_folder, model_folder, verbose=verbose)
    world = load_world_npz(paths["world"])
    use = world["usable"]
    env_cpu = _vendor_env(paths, extra={"CUDA_VISIBLE_DEVICES": ""})
    # Write obviously fake embeddings, then fit the real head code on them so
    # train->run wiring can be smoke-tested without a 50-epoch SSL run.
    for traj in TRAJ:
        for enc in ENC_NAMES:
            out = emb_path(paths, traj, enc, seeds[0])
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, _smoke_random_embed(len(world["ids"]), use, seeds[0], f"{traj}:{enc}"))
    for cell, traj, head in CELLS:
        for enc in ENC_NAMES:
            _adapter_cmd(
                "fit",
                model_folder,
                env_cpu,
                ["--cell", cell, "--traj", traj, "--head", head, "--enc", enc, "--seed", str(seeds[0])],
                verbose=verbose,
            )
    paths["smoke_flag"].write_text(
        "SYNTHETIC SMOKE MODEL — packaging evidence only. "
        "This is a synthetic smoke model, not a Challenge-data pretrained weight, and must not be scored.\n",
        encoding="utf-8",
    )
    write_manifest(
        paths,
        kind="synthetic_smoke",
        seeds=seeds,
        data_folder=data_folder,
        extra={
            "epochs": 0,
            "encoder": "numpy RandomGenerator normal embeddings, seed salt 20261130",
            "scored_model": False,
            "requires_env_to_load": "K2_CINC_ALLOW_SYNTHETIC_SMOKE=1",
        },
    )
    _log(verbose, "synthetic smoke model written; not a scored model")
    return paths["entry_manifest"]


def train_challenge_model(data_folder, model_folder, verbose, csv_path=None):
    Path(model_folder).mkdir(parents=True, exist_ok=True)
    if is_synthetic_fixture(data_folder):
        _log(verbose, "SYNTHETIC_FIXTURE detected; taking packaging smoke path")
        return train_synthetic_smoke(data_folder, model_folder, verbose=verbose)
    return train_locked_k2(data_folder, model_folder, verbose=verbose)


def _require_real_or_allowed_smoke(paths):
    man_path = paths["entry_manifest"]
    if not man_path.is_file():
        raise FileNotFoundError(f"missing {MANIFEST_NAME} in model_folder")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("kind") == "synthetic_smoke" or paths["smoke_flag"].is_file():
        if not smoke_allowed():
            raise RuntimeError(
                "model_folder is a SYNTHETIC_SMOKE_MODEL and cannot be used as the "
                "scored model. Set K2_CINC_ALLOW_SYNTHETIC_SMOKE=1 only for a local "
                "packaging smoke."
            )
    return man


def _embed_one(enc, eeg):
    _add_vendor_paths()
    v150 = VENDOR_0189D / "vendor" / "0167" / "vendor" / "0160" / "vendor" / "0150"
    if str(v150) not in sys.path:
        sys.path.insert(0, str(v150))
    import ssl0150 as ssl

    if eeg is None or len(eeg) == 0:
        return np.zeros((0, EMBED_DIM), np.float32)
    return ssl.embed(enc, eeg, device="cpu")


def _load_averaged_encoder(path, enc_name):
    import torch

    _add_vendor_paths()
    v150 = VENDOR_0189D / "vendor" / "0167" / "vendor" / "0160" / "vendor" / "0150"
    if str(v150) not in sys.path:
        sys.path.insert(0, str(v150))
    import ssl0150 as ssl

    try:
        st = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        st = torch.load(path, map_location="cpu")
    enc = ssl.build_models(0)[0]
    enc.load_state_dict(st["enc"])
    enc.eval()
    return enc


def load_challenge_model(model_folder, verbose=False):
    paths = _work_paths(model_folder)
    man = _require_real_or_allowed_smoke(paths)
    hz, S = _import_heads()
    world = load_world_npz(paths["world"])
    seeds = tuple(int(s) for s in man["seeds"])
    bundle = {
        "manifest": man,
        "paths": paths,
        "seeds": seeds,
        "world": world,
        "hz": hz,
        "S": S,
        "kind": man.get("kind"),
        "heads": {},
        "encoders": {},
    }
    for seed in seeds:
        for cell, traj, _head in CELLS:
            for enc in ENC_NAMES:
                bundle["heads"][(cell, enc, seed)] = _load_head(head_path(paths, cell, enc, seed), hz)
        if man.get("kind") == "locked_k2_retrain":
            for traj in TRAJ:
                for enc in ENC_NAMES:
                    p = averaged_enc_path(paths, traj, enc, seed)
                    bundle["encoders"][(traj, enc, seed)] = _load_averaged_encoder(p, enc)
    _log(verbose, "loaded challenge model kind=", man.get("kind"), "seeds=", seeds)
    return bundle


def _one_night_features(night):
    if night is None or not bool(night["usable_night"]):
        return None
    eeg = night["eeg"]
    st = np.asarray(night["sel_stage"], np.int8)
    E = np.zeros((1, EMBED_DIM, EMBED_DIM), np.float32)
    M = np.zeros((1, EMBED_DIM), bool)
    ST = np.full((1, EMBED_DIM), -1, np.int8)
    k = min(len(st), EMBED_DIM)
    ST[0, :k] = st[:k]
    M[0, :k] = True
    return eeg, E, M, ST, k


def _score_cell(bundle, cell, traj, eeg, E_template, M, ST, k, seed):
    hz = bundle["hz"]
    te = []
    fi = []
    kind = bundle["kind"]
    for enc in ENC_NAMES:
        fit = bundle["heads"][(cell, enc, seed)]
        if kind == "synthetic_smoke":
            # Smoke embeddings were random at train time; reuse a deterministic
            # synthetic draw so run_model can return a number. Not the scored recipe.
            rng = np.random.default_rng([int(seed), sum(map(ord, f"{traj}:{enc}:infer")), 20261130])
            E = E_template.copy()
            E[0, :k] = rng.normal(0, 1, (k, EMBED_DIM)).astype(np.float32)
        else:
            emb = _embed_one(bundle["encoders"][(traj, enc, seed)], eeg)
            E = E_template.copy()
            n = min(len(emb), k, EMBED_DIM)
            if n:
                E[0, :n] = emb[:n]
        s = hz.predict_rows(fit, E, M, ST, np.array([True]), 1)
        te.append(s.reshape(1))
        fi.append(np.asarray(fit["fit_score"], np.float64))
    te = np.stack(te, 1)[:, :, None]
    # fit_score lengths must match across encoders
    fi = np.stack(fi, 1)[:, :, None]
    rB = hz.comb_inductive(te, fi)
    return float(rB[0])


def run_challenge_model(model, record, data_folder, verbose=False):
    nid, site, edf = night_id_and_edf(data_folder, record)
    if nid is None:
        _log(verbose, "record EDF missing; imputing 0.5")
        return False, 0.5
    why, night = extract_one_night(data_folder, site, nid)
    feats = _one_night_features(night)
    if feats is None:
        _log(verbose, "unusable night", nid, why, "; imputing 0.5")
        return False, 0.5
    eeg, E0, M, ST, k = feats
    per_seed = []
    for seed in model["seeds"]:
        k1 = _score_cell(model, "K1", "B1", eeg, E0, M, ST, k, seed)
        b3 = _score_cell(model, "B3SWADxL3", "B2", eeg, E0, M, ST, k, seed)
        q4 = float(model["S"].fuse2(np.array([k1]), np.array([b3]))[0])
        per_seed.append(q4)
        _log(verbose, nid, "seed", seed, "K1", k1, "B3", b3, "Q4", q4)
    # One seed: that seed's Q4 score. Several seeds: mean of per-seed Q4
    # (Challenge inference aggregation, not official median-of-SSMs).
    prob = float(np.mean(per_seed))
    if not np.isfinite(prob):
        prob = 0.5
    prob = float(min(1.0, max(0.0, prob)))
    return bool(prob >= 0.5), prob


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="lotus_cinc_adapter.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    def add_model(sp):
        sp.add_argument("--model_folder", required=True)

    sp = sub.add_parser("pretrain")
    add_model(sp)
    sp.add_argument("--traj", required=True, choices=TRAJ)
    sp.add_argument("--enc", required=True, choices=ENC_NAMES)
    sp.add_argument("--seed", type=int, required=True)
    sp.add_argument("--device", default="cpu", choices=("cpu", "cuda"))

    sp = sub.add_parser("embed")
    add_model(sp)
    sp.add_argument("--traj", required=True, choices=TRAJ)
    sp.add_argument("--enc", required=True, choices=ENC_NAMES)
    sp.add_argument("--seed", type=int, required=True)

    sp = sub.add_parser("fit")
    add_model(sp)
    sp.add_argument("--cell", required=True, choices=("K1", "B3SWADxL3"))
    sp.add_argument("--traj", required=True, choices=TRAJ)
    sp.add_argument("--head", required=True, choices=("L2", "L3"))
    sp.add_argument("--enc", required=True, choices=ENC_NAMES)
    sp.add_argument("--seed", type=int, required=True)

    args = p.parse_args(argv)
    if args.cmd == "pretrain":
        return cmd_pretrain(args)
    if args.cmd == "embed":
        return cmd_embed(args)
    if args.cmd == "fit":
        return cmd_fit(args)
    raise SystemExit(2)


if __name__ == "__main__":
    sys.exit(main())
