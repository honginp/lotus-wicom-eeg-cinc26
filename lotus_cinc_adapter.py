#!/usr/bin/env python
"""End-to-end training and inference orchestrator for the physiologically conditioned sleep-EEG framework.

This module connects the official PhysioNet Challenge 2026 entry hooks in ``team_code.py``
to the self-contained scientific implementation in ``wicom/``:
  - ``wicom.eeg_preprocessing``: 4-channel bipolar EEG extraction, 64 Hz resampling,
    per-night median/MAD standardization, and CAISR stage-stratified 128-epoch sampling.
  - ``wicom.contrastive_encoder``: 5-block group-normalized 1D-CNN contrastive pretraining
    (Branch B within-stage negatives; Branch A all-stage negatives) and 13-snapshot
    second-half weight averaging (Epochs 26..50).
  - ``wicom.stage_mil_ranking``: Stage-aware gated MIL pooling, age-matched case-control
    pairwise ranking (|age_i - age_j| <= 2 years), inductive training-fold empirical
    percentile ranking, and 50/50 dual-branch rank fusion (WICOM).

No pretrained weights are shipped in the repository; all encoders, standardization
statistics, and MIL ranking heads are fit strictly from scratch on ``data_folder``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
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
from wicom.contrastive_encoder import (
    EMBED_DIM,
    ENCODER_GRID,
    PRETRAIN_EPOCHS,
    SNAPSHOT_EPOCHS,
    average_encoder_snapshots,
    build_encoder_and_heads,
    build_pretrain_pools,
    embed_epochs,
    embed_nights_collection,
    get_encoder_config,
    pretrain_contrastive_encoder,
    split_ssl_holdout,
)
from wicom.eeg_preprocessing import (
    MAX_SAMPLED_EPOCHS,
    extract_night_from_edf,
    load_cached_night,
)
from wicom.stage_mil_ranking import (
    GATE_RANK,
    SHRINKAGE_TAU,
    build_stage_gated_mil_head,
    fit_stage_gated_mil,
    fuse_dual_branch_ranks,
    inductive_branch_percentile_rank,
    predict_night_logits,
)

PACKAGE_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PACKAGE_ROOT / "config" / "training_config.json"

SYNTHETIC_MARKER = "SYNTHETIC_FIXTURE"
SMOKE_FLAG = "SYNTHETIC_SMOKE_MODEL"
MANIFEST_NAME = "wicom_model_manifest.json"
SPLIT_LABEL = "COMPLETE"
SNAPSHOT_TAG = "avg_ep26_50"

ENCODER_NAMES = tuple(cfg["name"] for cfg in ENCODER_GRID)
BRANCHES = ("branch_a", "branch_b")
MIL_BRANCH_SPECS = (
    ("branch_a_softplus", "branch_a", "softplus"),
    ("branch_b_margin", "branch_b", "margin_square"),
)


def _log(verbose: bool, *parts) -> None:
    if verbose:
        print("[wicom]", *parts, flush=True)


def _is_truthy(val) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes", "on"}


def is_synthetic_fixture(data_folder: str | Path) -> bool:
    return (Path(data_folder) / SYNTHETIC_MARKER).is_file()


def smoke_allowed() -> bool:
    return _is_truthy(os.environ.get("WICOM_ALLOW_SYNTHETIC_SMOKE"))


def load_training_config() -> dict:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Missing training configuration file: {CONFIG_PATH}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve_seeds() -> tuple[int, ...]:
    env = os.environ.get("WICOM_SEEDS", "").strip()
    if env:
        seeds = tuple(int(x.strip()) for x in env.split(",") if x.strip())
        if not seeds:
            raise ValueError("WICOM_SEEDS is set but empty")
    else:
        cfg = load_training_config()
        seeds = tuple(int(x) for x in cfg["default_seeds"])
    return seeds


def session_candidates(session) -> list[str]:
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


def night_id_and_edf(data_folder: str | Path, record: dict):
    site = str(record[HEADERS["site_id"]])
    bids = str(record[HEADERS["bids_folder"]])
    session = record[HEADERS["session_id"]]
    root = Path(data_folder) / "physiological_data" / site
    for cand in session_candidates(session):
        nid = f"{bids}_ses-{cand}"
        path = root / f"{nid}.edf"
        if path.is_file():
            return nid, site, path
    if "_ses-" in bids:
        path = root / f"{bids}.edf"
        if path.is_file():
            return bids, site, path
    return None, site, None


def _work_paths(model_folder: str | Path) -> dict[str, Path]:
    mf = Path(model_folder)
    return {
        "model": mf,
        "nights": mf / "cache" / "nights",
        "cohort": mf / "cache" / "train_cohort.npz",
        "ckpts": mf / "encoders" / "checkpoints",
        "emb": mf / "encoders" / "embeddings",
        "heads": mf / "mil_heads",
        "results": mf / "logs",
        "entry_manifest": mf / MANIFEST_NAME,
        "smoke_flag": mf / SMOKE_FLAG,
    }


def _write_night_atomic(nights_dir: Path, night_id: str, night: dict) -> None:
    nights_dir.mkdir(parents=True, exist_ok=True)
    out = nights_dir / f"{night_id}.npz"
    if out.exists():
        return
    tmp = out.with_name(out.name + ".tmp.npz")
    if tmp.exists():
        tmp.unlink()
    np.savez_compressed(tmp, **night)
    os.replace(tmp, out)


def collect_records(data_folder: str | Path, verbose: bool = False) -> list[dict]:
    demo = Path(data_folder) / DEMOGRAPHICS_FILE
    if not demo.is_file():
        raise FileNotFoundError(f"Missing {DEMOGRAPHICS_FILE} in {data_folder}")
    rows = []
    for rec in find_patients(str(demo)):
        nid, site, edf = night_id_and_edf(data_folder, rec)
        bids = str(rec[HEADERS["bids_folder"]])
        session = rec[HEADERS["session_id"]]
        data = load_demographics(str(demo), bids, session)
        if not data:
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
        rows.append(
            {
                "record": rec,
                "night_id": nid,
                "site": str(site_from_demo),
                "edf": None if edf is None else str(edf),
                "age": age,
                "y": y,
                "bids": bids,
            }
        )
        if nid is None:
            _log(verbose, "missing EDF for", bids, "site", site, "session", session)
    return rows


def build_training_cohort(data_folder: str | Path, model_folder: str | Path, verbose: bool = False) -> dict[str, Path]:
    paths = _work_paths(model_folder)
    paths["nights"].mkdir(parents=True, exist_ok=True)
    rows = collect_records(data_folder, verbose=verbose)
    order, site, y, age, usable, why = [], [], [], [], [], []
    for row in rows:
        if row["night_id"] is None:
            continue
        status, night = extract_night_from_edf(data_folder, row["site"], row["night_id"])
        if night is None:
            _log(verbose, "extraction skipped", row["night_id"], status)
            continue
        _write_night_atomic(paths["nights"], row["night_id"], night)
        ok = bool(night["usable_night"]) and row["y"] in (0, 1) and np.isfinite(row["age"])
        order.append(row["night_id"])
        site.append(row["site"])
        y.append(-1 if row["y"] is None else int(row["y"]))
        age.append(float(row["age"]))
        usable.append(ok)
        why.append(status if status != "ok" else str(night["why"]))
        _log(verbose, "night", row["night_id"], "usable=" + str(ok), "status=" + why[-1])

    if not order:
        raise RuntimeError("No extractable sleep-EEG recordings found in data_folder")

    order_a = np.asarray(order)
    site_a = np.asarray(site)
    y_a = np.asarray(y, np.int64)
    age_a = np.asarray(age, np.float64)
    usable_a = np.asarray(usable, bool)
    ST = np.full((len(order), MAX_SAMPLED_EPOCHS), -1, np.int8)
    M = np.zeros((len(order), MAX_SAMPLED_EPOCHS), bool)

    for i, nid in enumerate(order):
        if not usable_a[i]:
            continue
        st = np.asarray(load_cached_night(paths["nights"], nid)["sel_stage"], np.int8)
        k = min(len(st), MAX_SAMPLED_EPOCHS)
        ST[i, :k], M[i, :k] = st[:k], True

    paths["cohort"].parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        paths["cohort"],
        night_ids=order_a.astype("U"),
        site=site_a.astype("U"),
        y=y_a,
        age=age_a,
        usable=usable_a,
        ST=ST,
        M=M,
        extract_why=np.asarray(why).astype("U"),
        split=np.asarray(SPLIT_LABEL),
    )

    n_use = int(usable_a.sum())
    classes = sorted(set(int(v) for v in y_a[usable_a].tolist())) if n_use else []
    if n_use < 2 or set(classes) != {0, 1}:
        raise RuntimeError(
            f"Usable training recordings must include both CI+ and CI- labels; got n_usable={n_use}, classes={classes}"
        )
    _log(verbose, f"cohort total={len(order)} usable={n_use} sites={sorted(set(site))}")
    return paths


def load_cohort_npz(path: Path) -> dict:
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


def ckpt_dir(paths: dict[str, Path], branch: str, enc_name: str, seed: int) -> Path:
    return paths["ckpts"] / branch / enc_name / f"seed_{int(seed)}"


def emb_path(paths: dict[str, Path], branch: str, enc_name: str, seed: int) -> Path:
    return paths["emb"] / branch / enc_name / f"seed_{int(seed)}_{SNAPSHOT_TAG}.npy"


def averaged_encoder_path(paths: dict[str, Path], branch: str, enc_name: str, seed: int) -> Path:
    return paths["emb"] / branch / enc_name / f"seed_{int(seed)}_{SNAPSHOT_TAG}_encoder.pt"


def head_path(paths: dict[str, Path], head_id: str, enc_name: str, seed: int) -> Path:
    return paths["heads"] / head_id / enc_name / f"seed_{int(seed)}.pt"


def choose_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def cmd_pretrain(args) -> int:
    paths = _work_paths(args.model_folder)
    cohort = load_cohort_npz(paths["cohort"])
    pool_ids = sorted(nid for nid, ok in zip(cohort["ids"], cohort["usable"]) if ok)
    train_ids, holdout_ids = split_ssl_holdout(pool_ids, SPLIT_LABEL, int(args.seed))
    pool, holdout_pool = build_pretrain_pools(paths["nights"], args.branch, train_ids, holdout_ids, max_rounds=None)
    out_ckpt_dir = ckpt_dir(paths, args.branch, args.enc, args.seed)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "framework": "wicom-sleep-eeg",
        "fold": SPLIT_LABEL,
        "branch": args.branch,
        "seed": int(args.seed),
        "n_train_pool": len(train_ids),
        "n_holdout": len(holdout_ids),
    }
    t0 = time.time()
    res = pretrain_contrastive_encoder(
        pool,
        holdout_pool,
        get_encoder_config(args.enc),
        int(args.seed),
        out_ckpt_dir,
        meta,
        within_stage_negatives=(args.branch == "branch_b"),
        device=args.device,
        epochs=PRETRAIN_EPOCHS,
        log=print,
    )
    summary = {
        "status": res.get("status"),
        "elapsed_s": round(time.time() - t0, 1),
        "device": args.device,
        "n_train_pool": len(train_ids),
        "n_holdout": len(holdout_ids),
        "epochs": PRETRAIN_EPOCHS,
        "averaged_snapshots": list(SNAPSHOT_EPOCHS),
    }
    paths["results"].mkdir(parents=True, exist_ok=True)
    log_json = paths["results"] / f"pretrain_{args.branch}_{args.enc}_seed{int(args.seed)}.json"
    log_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if res.get("status") not in ("done", "already_done"):
        raise RuntimeError(f"Contrastive pretraining failed: {summary}")
    return 0


def cmd_embed(args) -> int:
    import torch

    paths = _work_paths(args.model_folder)
    cohort = load_cohort_npz(paths["cohort"])
    in_ckpt_dir = ckpt_dir(paths, args.branch, args.enc, args.seed)
    avg_enc, info = average_encoder_snapshots(in_ckpt_dir, int(args.seed), args.enc, SNAPSHOT_EPOCHS)
    embeddings = embed_nights_collection(avg_enc, paths["nights"], cohort["ids"], cohort["usable"])
    out_npy = emb_path(paths, args.branch, args.enc, args.seed)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, embeddings)
    enc_out = averaged_encoder_path(paths, args.branch, args.enc, args.seed)
    torch.save(
        {
            "enc": avg_enc.state_dict(),
            "seed": int(args.seed),
            "enc_name": args.enc,
            "tag": SNAPSHOT_TAG,
            "n_averaged": info.get("n_averaged"),
            "epochs": list(SNAPSHOT_EPOCHS),
        },
        enc_out,
    )
    return 0


def _serialize_mil_head(fit_bundle: dict, path: Path, *, head_id: str, enc_name: str, seed: int, dim: int) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "head_id": head_id,
        "enc": enc_name,
        "seed": int(seed),
        "arch": fit_bundle.get("arch", "stage_gated_mil"),
        "loss_type": fit_bundle.get("loss_type"),
        "dim": int(dim),
        "m": int(fit_bundle["m"]),
        "mu": np.asarray(fit_bundle["mu"], np.float64),
        "sd": np.asarray(fit_bundle["sd"], np.float64),
        "fit_score": np.asarray(fit_bundle["fit_score"], np.float64),
        "state_dict": {k: v.detach().cpu() for k, v in fit_bundle["model"].state_dict().items()},
        "shrinkage_tau": SHRINKAGE_TAU,
        "gate_rank": GATE_RANK,
    }
    torch.save(payload, path)


def _load_mil_head(path: Path) -> dict:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    model = build_stage_gated_mil_head(
        int(payload["seed"]),
        int(payload["dim"]),
        float(payload["shrinkage_tau"]),
        int(payload["gate_rank"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return {
        "arch": payload.get("arch", "stage_gated_mil"),
        "loss_type": payload.get("loss_type"),
        "model": model,
        "mu": np.asarray(payload["mu"], np.float64),
        "sd": np.asarray(payload["sd"], np.float64),
        "m": int(payload["m"]),
        "fit_score": np.asarray(payload["fit_score"], np.float64),
        "enc": payload["enc"],
        "seed": int(payload["seed"]),
        "head_id": payload["head_id"],
    }


def cmd_fit_mil(args) -> int:
    paths = _work_paths(args.model_folder)
    cohort = load_cohort_npz(paths["cohort"])
    use = cohort["usable"]
    E = np.load(emb_path(paths, args.branch, args.enc, args.seed))
    if E.ndim != 3:
        raise RuntimeError(f"Expected 3D night embedding tensor, got shape {E.shape}")
    y, age, M, ST = cohort["y"], cohort["age"], cohort["M"], cohort["ST"]
    if set(y[use].tolist()) != {0, 1}:
        raise RuntimeError("Usable training nights must contain both CI+ and CI- classes")
    fit_bundle = fit_stage_gated_mil(
        E[use],
        M[use],
        ST[use],
        y[use],
        age[use],
        int(args.seed),
        loss_type=args.loss,
        device="cpu",
    )
    _serialize_mil_head(
        fit_bundle,
        head_path(paths, args.head_id, args.enc, args.seed),
        head_id=args.head_id,
        enc_name=args.enc,
        seed=int(args.seed),
        dim=E.shape[-1],
    )
    return 0


def _run_subcommand(subcmd: str, model_folder: str | Path, env: dict, extra_args: list[str], verbose: bool = False):
    cmd = [
        sys.executable,
        "-B",
        str(PACKAGE_ROOT / "lotus_cinc_adapter.py"),
        subcmd,
        "--model_folder",
        str(model_folder),
        *extra_args,
    ]
    _log(verbose, "exec", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(PACKAGE_ROOT), env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Subcommand {subcmd} failed with exit code {res.returncode}: {cmd}")


def write_manifest(paths: dict[str, Path], *, kind: str, seeds: tuple[int, ...], data_folder, extra: dict | None = None):
    doc = {
        "schema": "wicom-challenge-manifest-v1",
        "kind": kind,
        "framework": "Two-level physiologically conditioned sleep-EEG framework (Branch B core + WICOM rank fusion)",
        "seeds": list(seeds),
        "encoder_variants": list(ENCODER_NAMES),
        "branches": list(BRANCHES),
        "pretrain_epochs": PRETRAIN_EPOCHS if kind == "full_training" else (extra.get("epochs") if extra else None),
        "averaged_snapshots": list(SNAPSHOT_EPOCHS) if kind == "full_training" else None,
        "data_folder": str(data_folder),
        "pretrained_weights_shipped": False,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        doc.update(extra)
    paths["entry_manifest"].write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def train_full_pipeline(data_folder: str | Path, model_folder: str | Path, verbose: bool = False) -> Path:
    seeds = resolve_seeds()
    paths = _work_paths(model_folder)
    for key in ("nights", "ckpts", "emb", "heads", "results"):
        paths[key].mkdir(parents=True, exist_ok=True)

    _log(verbose, "extracting sleep-EEG nights from data_folder")
    build_training_cohort(data_folder, model_folder, verbose=verbose)
    device = choose_device()
    _log(verbose, "pretraining device=", device, "seeds=", seeds)

    env_gpu = os.environ.copy()
    if device == "cuda" and not env_gpu.get("CUDA_VISIBLE_DEVICES"):
        env_gpu["CUDA_VISIBLE_DEVICES"] = "0"
    env_cpu = os.environ.copy()
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""

    for seed in seeds:
        for branch in BRANCHES:
            for enc_name in ENCODER_NAMES:
                marker = paths["results"] / f"pretrain_{branch}_{enc_name}_seed{int(seed)}.json"
                if not marker.is_file():
                    _run_subcommand(
                        "pretrain",
                        model_folder,
                        env_gpu,
                        ["--branch", branch, "--enc", enc_name, "--seed", str(seed), "--device", device],
                        verbose=verbose,
                    )
                if not emb_path(paths, branch, enc_name, seed).is_file():
                    _run_subcommand(
                        "embed",
                        model_folder,
                        env_cpu,
                        ["--branch", branch, "--enc", enc_name, "--seed", str(seed)],
                        verbose=verbose,
                    )
        for head_id, branch, loss_type in MIL_BRANCH_SPECS:
            for enc_name in ENCODER_NAMES:
                if not head_path(paths, head_id, enc_name, seed).is_file():
                    _run_subcommand(
                        "fit_mil",
                        model_folder,
                        env_cpu,
                        [
                            "--head_id",
                            head_id,
                            "--branch",
                            branch,
                            "--loss",
                            loss_type,
                            "--enc",
                            enc_name,
                            "--seed",
                            str(seed),
                        ],
                        verbose=verbose,
                    )

    write_manifest(paths, kind="full_training", seeds=seeds, data_folder=data_folder, extra={"device": device})
    _log(verbose, "training complete; model artifacts saved in", model_folder)
    return paths["entry_manifest"]


def _smoke_random_embeddings(n_nights: int, usable_mask: np.ndarray, seed: int, tag: str) -> np.ndarray:
    rng = np.random.default_rng([int(seed), sum(map(ord, tag)), 20261130])
    E = np.zeros((n_nights, MAX_SAMPLED_EPOCHS, EMBED_DIM), np.float32)
    for i, ok in enumerate(usable_mask):
        if ok:
            E[i] = rng.normal(0, 1, (MAX_SAMPLED_EPOCHS, EMBED_DIM)).astype(np.float32)
    return E


def train_synthetic_smoke(data_folder: str | Path, model_folder: str | Path, verbose: bool = False) -> Path:
    """Fast Docker packaging smoke-test path (requires SYNTHETIC_FIXTURE marker; never used for scoring)."""
    if not is_synthetic_fixture(data_folder):
        raise RuntimeError("Synthetic smoke path requires data_folder/SYNTHETIC_FIXTURE")
    seeds = (56,)
    paths = _work_paths(model_folder)
    for key in ("nights", "heads", "emb", "results"):
        paths[key].mkdir(parents=True, exist_ok=True)
    build_training_cohort(data_folder, model_folder, verbose=verbose)
    cohort = load_cohort_npz(paths["cohort"])
    use = cohort["usable"]
    env_cpu = os.environ.copy()
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""

    for branch in BRANCHES:
        for enc_name in ENCODER_NAMES:
            out_npy = emb_path(paths, branch, enc_name, seeds[0])
            out_npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_npy, _smoke_random_embeddings(len(cohort["ids"]), use, seeds[0], f"{branch}:{enc_name}"))

    for head_id, branch, loss_type in MIL_BRANCH_SPECS:
        for enc_name in ENCODER_NAMES:
            _run_subcommand(
                "fit_mil",
                model_folder,
                env_cpu,
                [
                    "--head_id",
                    head_id,
                    "--branch",
                    branch,
                    "--loss",
                    loss_type,
                    "--enc",
                    enc_name,
                    "--seed",
                    str(seeds[0]),
                ],
                verbose=verbose,
            )

    paths["smoke_flag"].write_text(
        "SYNTHETIC SMOKE MODEL — container packaging verification only; not a scored model.\n",
        encoding="utf-8",
    )
    write_manifest(
        paths,
        kind="synthetic_smoke",
        seeds=seeds,
        data_folder=data_folder,
        extra={
            "epochs": 0,
            "scored_model": False,
            "requires_env_to_load": "WICOM_ALLOW_SYNTHETIC_SMOKE=1",
        },
    )
    _log(verbose, "synthetic smoke model written")
    return paths["entry_manifest"]


def train_challenge_model(data_folder, model_folder, verbose, csv_path=None):
    Path(model_folder).mkdir(parents=True, exist_ok=True)
    if is_synthetic_fixture(data_folder):
        _log(verbose, "SYNTHETIC_FIXTURE detected; running fast packaging smoke test")
        return train_synthetic_smoke(data_folder, model_folder, verbose=verbose)
    return train_full_pipeline(data_folder, model_folder, verbose=verbose)


def _verify_model_manifest(paths: dict[str, Path]) -> dict:
    man_path = paths["entry_manifest"]
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing {MANIFEST_NAME} in model_folder")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("kind") == "synthetic_smoke" or paths["smoke_flag"].is_file():
        if not smoke_allowed():
            raise RuntimeError(
                "model_folder contains a SYNTHETIC_SMOKE_MODEL and cannot be loaded for scoring. "
                "Set WICOM_ALLOW_SYNTHETIC_SMOKE=1 only during local packaging smoke tests."
            )
    return man


def _load_averaged_encoder(path: Path):
    import torch

    try:
        st = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        st = torch.load(path, map_location="cpu")
    encoder = build_encoder_and_heads(0)[0]
    encoder.load_state_dict(st["enc"])
    encoder.eval()
    return encoder


def load_challenge_model(model_folder, verbose=False):
    paths = _work_paths(model_folder)
    manifest = _verify_model_manifest(paths)
    cohort = load_cohort_npz(paths["cohort"])
    seeds = tuple(int(s) for s in manifest["seeds"])
    cfg = load_training_config()
    bundle = {
        "manifest": manifest,
        "paths": paths,
        "seeds": seeds,
        "cohort": cohort,
        "kind": manifest.get("kind"),
        "inference_mode": cfg.get("inference_mode", "wicom_fusion"),
        "binary_cutoff": float(cfg.get("binary_cutoff", 0.50)),
        "imputation_value": float(cfg.get("missing_eeg_imputation", 0.50)),
        "heads": {},
        "encoders": {},
    }
    for seed in seeds:
        for head_id, _branch, _loss in MIL_BRANCH_SPECS:
            for enc_name in ENCODER_NAMES:
                bundle["heads"][(head_id, enc_name, seed)] = _load_mil_head(head_path(paths, head_id, enc_name, seed))
        if manifest.get("kind") == "full_training":
            for branch in BRANCHES:
                for enc_name in ENCODER_NAMES:
                    bundle["encoders"][(branch, enc_name, seed)] = _load_averaged_encoder(
                        averaged_encoder_path(paths, branch, enc_name, seed)
                    )
    _log(verbose, "loaded model kind=", manifest.get("kind"), "seeds=", seeds)
    return bundle


def _prepare_single_night_inputs(night: dict | None):
    if night is None or not bool(night["usable_night"]):
        return None
    eeg = night["eeg"]
    st = np.asarray(night["sel_stage"], np.int8)
    E = np.zeros((1, MAX_SAMPLED_EPOCHS, EMBED_DIM), np.float32)
    M = np.zeros((1, MAX_SAMPLED_EPOCHS), bool)
    ST = np.full((1, MAX_SAMPLED_EPOCHS), -1, np.int8)
    k = min(len(st), MAX_SAMPLED_EPOCHS)
    ST[0, :k] = st[:k]
    M[0, :k] = True
    return eeg, E, M, ST, k


def _score_branch(bundle: dict, head_id: str, branch: str, eeg, E_template, M, ST, k: int, seed: int) -> float:
    test_logits = []
    fit_logits = []
    kind = bundle["kind"]
    for enc_name in ENCODER_NAMES:
        fit_bundle = bundle["heads"][(head_id, enc_name, seed)]
        if kind == "synthetic_smoke":
            rng = np.random.default_rng([int(seed), sum(map(ord, f"{branch}:{enc_name}:infer")), 20261130])
            E = E_template.copy()
            E[0, :k] = rng.normal(0, 1, (k, EMBED_DIM)).astype(np.float32)
        else:
            emb = embed_epochs(bundle["encoders"][(branch, enc_name, seed)], eeg, device="cpu")
            E = E_template.copy()
            n = min(len(emb), k, MAX_SAMPLED_EPOCHS)
            if n:
                E[0, :n] = emb[:n]
        logit = predict_night_logits(fit_bundle, E, M, ST, np.array([True]), 1)
        test_logits.append(logit.reshape(1))
        fit_logits.append(np.asarray(fit_bundle["fit_score"], np.float64))
    te = np.stack(test_logits, axis=1)[:, :, None]
    fi = np.stack(fit_logits, axis=1)[:, :, None]
    branch_rank = inductive_branch_percentile_rank(te, fi)
    return float(branch_rank[0])


def run_challenge_model(model, record, data_folder, verbose=False):
    imp_val = float(model.get("imputation_value", 0.50))
    cutoff = float(model.get("binary_cutoff", 0.50))
    nid, site, _edf = night_id_and_edf(data_folder, record)
    if nid is None:
        _log(verbose, "record EDF missing; imputing", imp_val)
        return False, imp_val
    why, night = extract_night_from_edf(data_folder, site, nid)
    feats = _prepare_single_night_inputs(night)
    if feats is None:
        _log(verbose, "unusable night", nid, why, "; imputing", imp_val)
        return False, imp_val
    eeg, E0, M, ST, k = feats
    per_seed_scores = []
    mode = model.get("inference_mode", "wicom_fusion")
    for seed in model["seeds"]:
        rank_b = _score_branch(model, "branch_b_margin", "branch_b", eeg, E0, M, ST, k, seed)
        if mode == "branch_b_core":
            score = rank_b if np.isfinite(rank_b) else imp_val
        else:
            rank_a = _score_branch(model, "branch_a_softplus", "branch_a", eeg, E0, M, ST, k, seed)
            score = float(fuse_dual_branch_ranks(np.array([rank_a]), np.array([rank_b]))[0])
        per_seed_scores.append(score)
        _log(verbose, nid, "seed=", seed, "branch_b=", rank_b, "score=", score)
    prob = float(np.mean(per_seed_scores))
    if not np.isfinite(prob):
        prob = imp_val
    prob = float(min(1.0, max(0.0, prob)))
    return bool(prob >= cutoff), prob


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="lotus_cinc_adapter.py")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_model_arg(sp):
        sp.add_argument("--model_folder", required=True)

    sp_pre = sub.add_parser("pretrain")
    _add_model_arg(sp_pre)
    sp_pre.add_argument("--branch", required=True, choices=BRANCHES)
    sp_pre.add_argument("--enc", required=True, choices=ENCODER_NAMES)
    sp_pre.add_argument("--seed", type=int, required=True)
    sp_pre.add_argument("--device", default="cpu", choices=("cpu", "cuda"))

    sp_emb = sub.add_parser("embed")
    _add_model_arg(sp_emb)
    sp_emb.add_argument("--branch", required=True, choices=BRANCHES)
    sp_emb.add_argument("--enc", required=True, choices=ENCODER_NAMES)
    sp_emb.add_argument("--seed", type=int, required=True)

    sp_fit = sub.add_parser("fit_mil")
    _add_model_arg(sp_fit)
    sp_fit.add_argument("--head_id", required=True, choices=("branch_a_softplus", "branch_b_margin"))
    sp_fit.add_argument("--branch", required=True, choices=BRANCHES)
    sp_fit.add_argument("--loss", required=True, choices=("softplus", "margin_square"))
    sp_fit.add_argument("--enc", required=True, choices=ENCODER_NAMES)
    sp_fit.add_argument("--seed", type=int, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "pretrain":
        return cmd_pretrain(args)
    if args.cmd == "embed":
        return cmd_embed(args)
    if args.cmd == "fit_mil":
        return cmd_fit_mil(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
