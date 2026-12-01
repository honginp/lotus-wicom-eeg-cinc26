"""0189b SSL (rnd 2026-11-01 UTC+8): 0150 F-B SSL + B1 SWAD analysis checkpoints / window average + B2 stage-
conditional NT-Xent. Vendored ssl0150 (augment, nt_xent, Pool, device_guard, build_models) is imported unchanged;
this file only adds the 0189b arm behaviour on top.

B1  Same loss as 0150; analysis ckpt of encoder weights every SWAD_CKPT_EVERY epochs from SWAD_CKPT_FROM; after
    training, uniform-average encoder over [t0, end] for t0 in grid; pick t0 by caller (inner proxy).
B2  NT-Xent negatives restricted to the same CAISR stage (per-stage sub-batches, STAGE_BATCH_MAX=256, one stage
    at a time so VRAM <= 0150's 1.1-1.7 GB); stage aux CE kept.
B3  B2 loss + B1 analysis ckpts / SWAD average.
No BatchNorm (GroupNorm only). No builtin-hash seeds. Write-once checkpoints.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
V150 = HERE / "vendor" / "0167" / "vendor" / "0160" / "vendor" / "0150"
for p in (str(V150), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ssl0150 as ssl  # noqa: E402  (vendored, md5-pinned)
import core0189b as c  # noqa: E402

VERSION = "0189b ssl 1.0.0"
EPOCHS = ssl.EPOCHS
Pool = ssl.Pool
augment = ssl.augment
nt_xent = ssl.nt_xent
split_holdout = ssl.split_holdout
step_seed = ssl.step_seed
init_seed_for = ssl.init_seed_for
build_models = ssl.build_models
AUG = ssl.AUG
device_guard = ssl.device_guard
vram_peak = ssl.vram_peak
embed = ssl.embed
load_encoder = ssl.load_encoder
holdout_loss = ssl.holdout_loss


def _torch():
    import torch
    return torch


def write_once_torch(path, obj) -> str:
    torch = _torch()
    path = Path(path)
    c.check_out(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    return c.md5(path)


def _resume_files(d: Path):
    return ssl._resume_files(d)


class StagePool:
    """Like ssl.Pool but epoch_batches yields per-stage sub-batches (same-stage negatives only).

    Each sub-batch contains epochs of one CAISR stage from distinct nights when possible. Cap =
    STAGE_BATCH_MAX (256). One stage processed at a time => peak activation VRAM <= 0150 night-batch 256.
    """

    def __init__(self, nights: list[dict], max_rounds: int | None = None, stage_batch_max: int | None = None):
        if not nights:
            raise ValueError("empty pretraining pool")
        self.X = np.concatenate([n["eeg"] for n in nights]).astype(np.float16)
        self.y = np.concatenate([n["sel_stage"] for n in nights]).astype(np.int64)
        lens = np.asarray([len(n["eeg"]) for n in nights], int)
        if (lens < 1).any():
            raise ValueError("pool night without epochs")
        self.len = lens
        self.off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(int)
        self.n = len(nights)
        self.batch = int(stage_batch_max or c.STAGE_BATCH_MAX)
        self.rounds = int(lens.max()) if max_rounds is None else min(int(lens.max()), int(max_rounds))
        # per-night epoch indices grouped by stage
        self._by_stage = {k: [] for k in range(5)}
        for ni in range(self.n):
            st = self.y[self.off[ni]: self.off[ni] + self.len[ni]]
            for e, sk in enumerate(st):
                self._by_stage[int(sk)].append((ni, e))

    def epoch_batches(self, seed, init_offset, ep) -> list[np.ndarray]:
        rng = np.random.default_rng([int(seed), int(init_offset), int(ep), 18902])
        out = []
        for sk in range(5):
            pairs = list(self._by_stage[sk])
            if len(pairs) < 2:
                continue
            rng.shuffle(pairs)
            # prefer one epoch per night when possible
            by_night = {}
            for ni, e in pairs:
                by_night.setdefault(ni, []).append(e)
            nights = list(by_night.keys())
            rng.shuffle(nights)
            # build rounds of night-disjoint picks
            for r in range(self.rounds):
                chosen = []
                for ni in nights:
                    elist = by_night[ni]
                    chosen.append(self.off[ni] + elist[r % len(elist)])
                rng.shuffle(chosen)
                for a in range(0, len(chosen), self.batch):
                    ch = chosen[a:a + self.batch]
                    # Need >=2 for NT-Xent; allow < MIN_BATCH when the stage pool is small (selftest / tiny sites)
                    min_need = 2 if len(chosen) < ssl.MIN_BATCH else min(ssl.MIN_BATCH, self.batch)
                    if len(ch) < min_need:
                        continue
                    out.append(np.asarray(ch, int))
        rng.shuffle(out)
        return out

    def steps_per_epoch(self) -> int:
        # approximate: evaluate once
        return max(1, len(self.epoch_batches(0, 0, 0)))


def analysis_ckpt_path(ckpt_dir: Path, ep: int) -> Path:
    return Path(ckpt_dir) / f"analysis_ep{int(ep):03d}.pt"


def should_write_analysis(ep1: int, ckpt_from: int, ckpt_every: int, end: int) -> bool:
    """ep1 is 1-based epoch index just completed."""
    if ep1 < int(ckpt_from):
        return False
    if ep1 == int(end):
        return True
    return ((ep1 - int(ckpt_from)) % int(ckpt_every)) == 0


def average_encoder_window(ckpt_dir: Path, t0: int, tend: int, device="cpu"):
    """Uniform average of analysis encoder state_dicts over epochs t0..tend inclusive (2-stride files)."""
    torch = _torch()
    ckpt_dir = Path(ckpt_dir)
    paths = []
    for ep in range(int(t0), int(tend) + 1):
        p = analysis_ckpt_path(ckpt_dir, ep)
        if p.is_file():
            paths.append(p)
    if not paths:
        c.refuse(f"SWAD window [{t0},{tend}]: no analysis checkpoints in {ckpt_dir}", 5)
    acc, n = None, 0
    meta = None
    for p in paths:
        st = torch.load(p, map_location="cpu")
        enc = st["enc"]
        if acc is None:
            acc = {k: v.float().clone() for k, v in enc.items()}
            n = 1
            meta = {k: st.get(k) for k in ("enc_cfg", "seed", "meta", "version")}
        else:
            n += 1
            for k, v in enc.items():
                acc[k] = acc[k] + (v.float() - acc[k]) / n
    enc_avg, proj, aux = build_models(0)
    enc_avg.load_state_dict(acc)
    return enc_avg.to(device).eval(), {"n_averaged": n, "t0": int(t0), "tend": int(tend),
                                       "files": [x.name for x in paths], **(meta or {})}


def pretrain(pool, holdout, enc_cfg: dict, seed: int, ckpt_dir: Path, meta: dict, *, arm: dict,
             device: str = "cpu", epochs: int | None = None, resume: bool = True,
             stop_after_epoch: int | None = None, max_rounds: int | None = None, log=print) -> dict[str, Any]:
    """Train one encoder for arm B1/B2/B3. Writes final.pt + analysis_epXXX.pt (SWAD arms)."""
    torch = _torch()
    import torch.nn.functional as F
    ckpt_dir = Path(ckpt_dir)
    final = ckpt_dir / "final.pt"
    if final.exists():
        return {"status": "already_done", "final_md5": c.md5(final)}
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(epochs if epochs is not None else c.selftest_epochs())
    t0s, swad_end, ckpt_from, ckpt_every = c.swad_t0_grid_for_epochs(epochs)
    do_swad = bool(arm.get("swad"))
    do_stage = bool(arm.get("stage_ntxent"))
    # Rebuild pool as StagePool when needed (caller may pass ssl.Pool of nights list via meta)
    if do_stage and not isinstance(pool, StagePool):
        c.refuse("B2/B3 pretrain requires StagePool", 2)
    cfg = AUG[enc_cfg["strength"]]
    alpha = float(enc_cfg["alpha"])
    init_seed = init_seed_for(seed, enc_cfg["init_offset"])
    enc, proj, aux = build_models(init_seed)
    if ssl.has_batchnorm(enc, proj, aux):
        c.refuse("BatchNorm present in encoder (forbidden; GroupNorm only)", 2)
    dev = torch.device(device)
    enc.to(dev), proj.to(dev), aux.to(dev)
    params = list(enc.parameters()) + list(proj.parameters()) + (list(aux.parameters()) if alpha > 0 else [])
    opt = torch.optim.AdamW(params, lr=ssl.LR, weight_decay=ssl.WD)
    spe = pool.steps_per_epoch()
    total = max(1, spe * int(epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.5 * (1.0 + math.cos(math.pi * min(st, total) / total)))
    start_ep, history = 0, []
    resumed_from = None
    if resume:
        for ep_done, _at, p in _resume_files(ckpt_dir):
            try:
                st = torch.load(p, map_location=dev)
            except Exception:  # noqa: BLE001
                continue
            if st.get("meta") != meta or st.get("enc_cfg") != enc_cfg or int(st.get("seed")) != int(seed):
                c.refuse("resume checkpoint does not match this run (meta / encoder / seed)", 3)
            enc.load_state_dict(st["enc"])
            proj.load_state_dict(st["proj"])
            aux.load_state_dict(st["aux"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            start_ep, history = int(st["epochs_done"]), list(st["history"])
            resumed_from = p.name
            break
    t_wall = time.time()
    analysis_written = []
    try:
        for ep in range(start_ep, int(epochs)):
            enc.train(), proj.train(), aux.train()
            tot, n = 0.0, 0
            for step, idx in enumerate(pool.epoch_batches(seed, enc_cfg["init_offset"], ep)):
                xb = torch.from_numpy(pool.X[idx].astype(np.float32)).to(dev)
                g = torch.Generator(device=dev)
                g.manual_seed(step_seed(seed, enc_cfg["init_offset"], ep, step))
                v1, v2 = augment(xb, cfg, g), augment(xb, cfg, g)
                h1, h2 = enc(v1), enc(v2)
                loss = nt_xent(proj(h1), proj(h2))
                if alpha > 0:
                    yb = torch.from_numpy(pool.y[idx]).to(dev)
                    loss = loss + alpha * F.cross_entropy(aux(h1), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss.detach())
                n += 1
            rec = {"epoch": ep + 1, "train_loss": tot / max(n, 1), "steps": n,
                   "stage_ntxent": do_stage, "swad": do_swad}
            if holdout is not None and not do_stage:
                rec["holdout_ntxent"] = holdout_loss(enc, proj, holdout, cfg, dev)
            history.append(rec)
            log(f"0189b pretrain {meta.get('fold')} {arm.get('name')} {enc_cfg['name']} seed {seed} "
                f"epoch {ep + 1}/{epochs} loss {rec['train_loss']:.4f} "
                f"elapsed_min {(time.time() - t_wall) / 60:.1f}")
            # operational resume every 5 epochs (0150 style)
            if (ep + 1) % 5 == 0 or ep + 1 == int(epochs):
                k = 0
                while (ckpt_dir / f"resume_ep{ep + 1:03d}_a{k}.pt").exists():
                    k += 1
                write_once_torch(ckpt_dir / f"resume_ep{ep + 1:03d}_a{k}.pt",
                                 {"enc": enc.state_dict(), "proj": proj.state_dict(), "aux": aux.state_dict(),
                                  "opt": opt.state_dict(), "sched": sched.state_dict(), "epochs_done": ep + 1,
                                  "history": history, "meta": meta, "enc_cfg": enc_cfg, "seed": int(seed),
                                  "arm": arm.get("name"),
                                  "note": "operational resume; not an analysis artefact"})
            # B1/B3 analysis checkpoints for SWAD
            if do_swad and should_write_analysis(ep + 1, ckpt_from, ckpt_every, swad_end):
                ap = analysis_ckpt_path(ckpt_dir, ep + 1)
                if not ap.exists():
                    write_once_torch(ap, {"enc": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
                                          "ep": ep + 1, "enc_cfg": enc_cfg, "seed": int(seed),
                                          "meta": meta, "version": VERSION,
                                          "note": "SWAD analysis encoder snapshot"})
                    analysis_written.append(ap.name)
            if stop_after_epoch is not None and ep + 1 >= int(stop_after_epoch) and ep + 1 < int(epochs):
                return {"status": "stopped_for_test", "epochs_done": ep + 1, "history": history,
                        "analysis_written": analysis_written}
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            c.refuse("CUDA OOM under the VRAM cap; resume later with the same command (resume files kept)", 6)
        raise
    md5 = write_once_torch(final, {"enc": enc.state_dict(), "proj": proj.state_dict(), "aux": aux.state_dict(),
                                   "meta": meta, "enc_cfg": enc_cfg, "seed": int(seed), "init_seed": init_seed,
                                   "history": history, "version": VERSION, "arm": arm.get("name"),
                                   "swad_grid": t0s, "swad_end": swad_end})
    return {"status": "done", "final_md5": md5, "history": history, "resumed_from": resumed_from,
            "steps_per_epoch": spe, "elapsed_s": round(time.time() - t_wall, 2),
            "analysis_written": analysis_written, "swad_grid": t0s, "swad_end": swad_end,
            "stage_batch_max": (c.STAGE_BATCH_MAX if do_stage else None)}
