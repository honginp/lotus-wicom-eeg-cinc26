"""Group-normalized 1D-CNN encoder, contrastive pretraining (within-stage vs. all-stage), and weight averaging."""
from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from wicom.eeg_preprocessing import EEG_CHANNELS, TARGET_FS, load_cached_night

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ENCODER_WIDTHS = (32, 48, 64, 96, 128)
CONV_KERNEL = 7
GROUPNORM_GROUPS = 8
EMBED_DIM = 128
PROJECTOR_DIMS = (128, 64)
NTXENT_TAU = 0.1
BATCH_MAX = 256
MIN_BATCH = 16
PRETRAIN_LR = 1e-3
PRETRAIN_WD = 1e-4
PRETRAIN_EPOCHS = 50
SNAPSHOT_EPOCHS = tuple(range(26, 51, 2))  # 13 even-numbered second-half snapshots: 26, 28, ..., 50
HOLDOUT_FRAC = 0.10

AUGMENT_PRESETS = {
    "strong": {"amp": (0.5, 2.0), "drop": 0.20, "pol": 0.5, "noise": 0.10, "shift_s": 2.0},
    "weak": {"amp": (0.75, 1.33), "drop": 0.10, "pol": 0.5, "noise": 0.05, "shift_s": 1.0},
}

ENCODER_GRID = tuple(
    {"name": f"{strength}_a{alpha}", "strength": strength, "alpha": alpha, "init_offset": 0}
    for strength in ("weak", "strong")
    for alpha in (0.1, 0.3, 1.0)
)


def get_encoder_config(name: str) -> dict[str, Any]:
    for cfg in ENCODER_GRID:
        if cfg["name"] == name:
            return dict(cfg)
    raise KeyError(f"Unknown encoder variant configuration: {name}")


def init_seed_for(seed: int, init_offset: int = 0) -> int:
    return int(seed) + 1000 * int(init_offset)


def step_seed(seed: int, init_offset: int, epoch_idx: int, step_idx: int) -> int:
    return (
        int(seed) * 10_000_019
        + int(init_offset) * 1_000_003
        + int(epoch_idx) * 100_003
        + int(step_idx)
    ) % (2**62)


def build_encoder_and_heads(init_seed: int):
    """Construct the 163,280-parameter group-normalized 1D-CNN encoder + SSL projection/stage heads."""
    import torch
    import torch.nn as nn

    class GroupNorm1DEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            in_ch = len(EEG_CHANNELS)
            for width in ENCODER_WIDTHS:
                layers += [
                    nn.Conv1d(in_ch, width, CONV_KERNEL, stride=2, padding=CONV_KERNEL // 2),
                    nn.GroupNorm(GROUPNORM_GROUPS, width),
                    nn.GELU(),
                ]
                in_ch = width
            self.body = nn.Sequential(*layers)

        def forward(self, x):
            return self.body(x).mean(dim=-1)

    torch.manual_seed(int(init_seed))
    encoder = GroupNorm1DEncoder()
    projector = nn.Sequential(
        nn.Linear(EMBED_DIM, PROJECTOR_DIMS[0]),
        nn.GELU(),
        nn.Linear(PROJECTOR_DIMS[0], PROJECTOR_DIMS[1]),
    )
    stage_aux_head = nn.Linear(EMBED_DIM, 5)
    return encoder, projector, stage_aux_head


def has_batch_normalization(*modules) -> bool:
    import torch.nn as nn

    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for mod in modules for m in mod.modules())


def augment_eeg_batch(x, cfg: dict, generator):
    """Apply stochastic gain, polarity flip, pink noise, circular time shift, and channel dropout."""
    import torch

    bsz, n_ch, seq_len = x.shape
    dev = x.device
    present = (x.abs().amax(dim=-1, keepdim=True) > 0).to(x.dtype)
    lo, hi = math.log(cfg["amp"][0]), math.log(cfg["amp"][1])
    amp = torch.exp(lo + (hi - lo) * torch.rand((bsz, n_ch, 1), generator=generator, device=dev))
    pol = torch.where(torch.rand((bsz, n_ch, 1), generator=generator, device=dev) < cfg["pol"], -1.0, 1.0)
    keep = (torch.rand((bsz, n_ch, 1), generator=generator, device=dev) >= cfg["drop"]).to(x.dtype)

    white = torch.randn((bsz, n_ch, seq_len), generator=generator, device=dev)
    spec = torch.fft.rfft(white, dim=-1)
    freqs = torch.arange(spec.shape[-1], device=dev, dtype=x.dtype)
    scale = torch.where(freqs > 0, 1.0 / torch.sqrt(torch.clamp(freqs, min=1.0)), torch.zeros_like(freqs))
    pink = torch.fft.irfft(spec * scale, n=seq_len, dim=-1)
    pink = pink / (pink.std(dim=-1, keepdim=True) + 1e-8)

    shift_max = int(round(cfg["shift_s"] * TARGET_FS))
    shifts = torch.randint(-shift_max, shift_max + 1, (bsz,), generator=generator, device=dev)
    y = x * amp * pol + cfg["noise"] * pink * present
    idx = (torch.arange(seq_len, device=dev)[None, :] - shifts[:, None]) % seq_len
    y = torch.gather(y, 2, idx[:, None, :].expand(bsz, n_ch, seq_len))
    return y * keep


def nt_xent_loss(z1, z2, tau: float = NTXENT_TAU):
    """Normalized temperature-scaled cross-entropy contrastive loss."""
    import torch
    import torch.nn.functional as F

    n = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    sim = (z @ z.t()) / tau
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


def split_ssl_holdout(night_ids: list[str], split_label: str, seed: int) -> tuple[list[str], list[str]]:
    """Hold out 10% of pretraining nights for diagnostic loss logging (never used for early stopping)."""
    rng = np.random.default_rng([int(seed), 150, sum(map(ord, split_label))])
    sorted_ids = sorted(night_ids)
    k = max(1, int(round(HOLDOUT_FRAC * len(sorted_ids))))
    holdout_set = set(np.asarray(sorted_ids)[rng.choice(len(sorted_ids), k, replace=False)].tolist())
    train_ids = [nid for nid in sorted_ids if nid not in holdout_set]
    holdout_ids = [nid for nid in sorted_ids if nid in holdout_set]
    return train_ids, holdout_ids


class AllStageEpochPool:
    """Epoch batch sampler drawing negatives across all sleep stages (Branch A reference)."""

    def __init__(self, nights: list[dict], max_rounds: int | None = None):
        if not nights:
            raise ValueError("Empty pretraining pool")
        self.X = np.concatenate([n["eeg"] for n in nights]).astype(np.float16)
        self.y = np.concatenate([n["sel_stage"] for n in nights]).astype(np.int64)
        lens = np.asarray([len(n["eeg"]) for n in nights], int)
        if (lens < 1).any():
            raise ValueError("Pretraining night contains zero epochs")
        self.len = lens
        self.off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(int)
        self.n = len(nights)
        self.batch = min(BATCH_MAX, self.n)
        self.rounds = int(lens.max()) if max_rounds is None else min(int(lens.max()), int(max_rounds))

    def epoch_batches(self, seed: int, init_offset: int, ep: int) -> list[np.ndarray]:
        rng = np.random.default_rng([int(seed), int(init_offset), int(ep), 150])
        perms = [rng.permutation(int(length)) for length in self.len]
        batches = []
        for r in range(self.rounds):
            order = rng.permutation(self.n)
            for start in range(0, self.n, self.batch):
                chunk = order[start : start + self.batch]
                if len(chunk) < min(MIN_BATCH, self.batch):
                    continue
                batches.append(np.asarray([self.off[k] + perms[k][r % self.len[k]] for k in chunk], int))
        return batches

    def steps_per_epoch(self) -> int:
        full, rem = divmod(self.n, self.batch)
        return self.rounds * (full + (1 if rem >= min(MIN_BATCH, self.batch) else 0))


class WithinStageEpochPool:
    """Epoch batch sampler restricting contrastive negatives to the same CAISR sleep stage (Branch B core)."""

    def __init__(self, nights: list[dict], max_rounds: int | None = None, stage_batch_max: int = BATCH_MAX):
        if not nights:
            raise ValueError("Empty pretraining pool")
        self.X = np.concatenate([n["eeg"] for n in nights]).astype(np.float16)
        self.y = np.concatenate([n["sel_stage"] for n in nights]).astype(np.int64)
        lens = np.asarray([len(n["eeg"]) for n in nights], int)
        if (lens < 1).any():
            raise ValueError("Pretraining night contains zero epochs")
        self.len = lens
        self.off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(int)
        self.n = len(nights)
        self.batch = int(stage_batch_max)
        self.rounds = int(lens.max()) if max_rounds is None else min(int(lens.max()), int(max_rounds))
        self._by_stage: dict[int, list[tuple[int, int]]] = {k: [] for k in range(5)}
        for ni in range(self.n):
            stages = self.y[self.off[ni] : self.off[ni] + self.len[ni]]
            for e_idx, sk in enumerate(stages):
                self._by_stage[int(sk)].append((ni, e_idx))

    def epoch_batches(self, seed: int, init_offset: int, ep: int) -> list[np.ndarray]:
        rng = np.random.default_rng([int(seed), int(init_offset), int(ep), 18902])
        batches = []
        for sk in range(5):
            pairs = list(self._by_stage[sk])
            if len(pairs) < 2:
                continue
            rng.shuffle(pairs)
            by_night: dict[int, list[int]] = {}
            for ni, e_idx in pairs:
                by_night.setdefault(ni, []).append(e_idx)
            night_keys = list(by_night.keys())
            rng.shuffle(night_keys)
            for r in range(self.rounds):
                chosen = []
                for ni in night_keys:
                    elist = by_night[ni]
                    chosen.append(self.off[ni] + elist[r % len(elist)])
                rng.shuffle(chosen)
                for start in range(0, len(chosen), self.batch):
                    chunk = chosen[start : start + self.batch]
                    min_need = 2 if len(chosen) < MIN_BATCH else min(MIN_BATCH, self.batch)
                    if len(chunk) < min_need:
                        continue
                    batches.append(np.asarray(chunk, int))
        rng.shuffle(batches)
        return batches

    def steps_per_epoch(self) -> int:
        return max(1, len(self.epoch_batches(0, 0, 0)))


def build_pretrain_pools(
    nights_dir: str | Path,
    branch: str,
    train_ids: list[str],
    holdout_ids: list[str],
    max_rounds: int | None = None,
):
    """Build training and diagnostic holdout pools for ``branch_a`` or ``branch_b``."""
    train_nights = [load_cached_night(nights_dir, nid) for nid in train_ids]
    holdout_nights = [load_cached_night(nights_dir, nid) for nid in holdout_ids]
    if branch == "branch_b":
        hold_pool = WithinStageEpochPool(holdout_nights, max_rounds=max_rounds) if len(holdout_nights) >= 2 else None
        return WithinStageEpochPool(train_nights, max_rounds=max_rounds), hold_pool
    if branch == "branch_a":
        hold_pool = AllStageEpochPool(holdout_nights, max_rounds=max_rounds) if len(holdout_nights) >= 2 else None
        return AllStageEpochPool(train_nights, max_rounds=max_rounds), hold_pool
    raise ValueError(f"Unknown pretraining branch: {branch}")


def _holdout_diagnostic_loss(encoder, projector, holdout_pool: AllStageEpochPool, aug_cfg: dict, dev, rounds: int = 4) -> float:
    import torch

    encoder.eval(), projector.eval()
    vals = []
    with torch.no_grad():
        for r in range(min(rounds, holdout_pool.rounds)):
            idx = np.asarray([holdout_pool.off[k] + (r % holdout_pool.len[k]) for k in range(holdout_pool.n)], int)
            if len(idx) < 2:
                continue
            xb = torch.from_numpy(holdout_pool.X[idx].astype(np.float32)).to(dev)
            gen = torch.Generator(device=dev)
            gen.manual_seed(987_654 + r)
            z1 = projector(encoder(augment_eeg_batch(xb, aug_cfg, gen)))
            z2 = projector(encoder(augment_eeg_batch(xb, aug_cfg, gen)))
            vals.append(float(nt_xent_loss(z1, z2)))
    return float(np.mean(vals)) if vals else float("nan")


def snapshot_ckpt_path(ckpt_dir: Path, epoch_1based: int) -> Path:
    return Path(ckpt_dir) / f"snapshot_ep{int(epoch_1based):03d}.pt"


def _should_save_snapshot(epoch_1based: int, ckpt_from: int, ckpt_every: int, end_epoch: int) -> bool:
    if epoch_1based < int(ckpt_from):
        return False
    if epoch_1based == int(end_epoch):
        return True
    return ((epoch_1based - int(ckpt_from)) % int(ckpt_every)) == 0


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resume_checkpoints(ckpt_dir: Path):
    found = []
    for p in ckpt_dir.glob("resume_ep*_a*.pt"):
        try:
            ep = int(p.name.split("_ep")[1].split("_")[0])
            attempt = int(p.name.split("_a")[-1].split(".")[0])
        except (IndexError, ValueError):
            continue
        found.append((ep, attempt, p))
    return sorted(found, reverse=True)


def pretrain_contrastive_encoder(
    pool,
    holdout_pool,
    enc_cfg: dict,
    seed: int,
    ckpt_dir: str | Path,
    meta: dict,
    *,
    within_stage_negatives: bool,
    device: str = "cpu",
    epochs: int = PRETRAIN_EPOCHS,
    snapshot_from: int = 26,
    snapshot_every: int = 2,
    resume: bool = True,
    log=print,
) -> dict[str, Any]:
    """Run cosine-scheduled AdamW contrastive pretraining and save second-half encoder snapshots."""
    import torch
    import torch.nn.functional as F

    ckpt_dir = Path(ckpt_dir)
    final_path = ckpt_dir / "final.pt"
    if final_path.exists():
        return {"status": "already_done", "final_md5": _md5_file(final_path)}
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if within_stage_negatives and not isinstance(pool, WithinStageEpochPool):
        raise ValueError("Within-stage contrastive pretraining requires WithinStageEpochPool")

    aug_cfg = AUGMENT_PRESETS[enc_cfg["strength"]]
    alpha = float(enc_cfg["alpha"])
    init_seed = init_seed_for(seed, enc_cfg["init_offset"])
    encoder, projector, stage_aux = build_encoder_and_heads(init_seed)
    if has_batch_normalization(encoder, projector, stage_aux):
        raise RuntimeError("Batch normalization is forbidden in the cross-site encoder")

    dev = torch.device(device)
    encoder.to(dev), projector.to(dev), stage_aux.to(dev)
    params = list(encoder.parameters()) + list(projector.parameters()) + (list(stage_aux.parameters()) if alpha > 0 else [])
    optimizer = torch.optim.AdamW(params, lr=PRETRAIN_LR, weight_decay=PRETRAIN_WD)
    steps_per_ep = pool.steps_per_epoch()
    total_steps = max(1, steps_per_ep * int(epochs))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: 0.5 * (1.0 + math.cos(math.pi * min(st, total_steps) / total_steps)),
    )

    start_ep, history = 0, []
    resumed_from = None
    if resume:
        for _ep_done, _att, rpath in _resume_checkpoints(ckpt_dir):
            try:
                st = torch.load(rpath, map_location=dev, weights_only=False)
            except TypeError:
                st = torch.load(rpath, map_location=dev)
            except Exception:
                continue
            if st.get("meta") != meta or st.get("enc_cfg") != enc_cfg or int(st.get("seed")) != int(seed):
                raise RuntimeError("Resume checkpoint metadata does not match active configuration")
            encoder.load_state_dict(st["enc"])
            projector.load_state_dict(st["proj"])
            stage_aux.load_state_dict(st["aux"])
            optimizer.load_state_dict(st["opt"])
            scheduler.load_state_dict(st["sched"])
            start_ep, history = int(st["epochs_done"]), list(st["history"])
            resumed_from = rpath.name
            break

    t_start = time.time()
    snapshots_written = []
    branch_label = "branch_b" if within_stage_negatives else "branch_a"
    for ep in range(start_ep, int(epochs)):
        encoder.train(), projector.train(), stage_aux.train()
        total_loss, n_steps = 0.0, 0
        for step_idx, batch_indices in enumerate(pool.epoch_batches(seed, enc_cfg["init_offset"], ep)):
            xb = torch.from_numpy(pool.X[batch_indices].astype(np.float32)).to(dev)
            gen = torch.Generator(device=dev)
            gen.manual_seed(step_seed(seed, enc_cfg["init_offset"], ep, step_idx))
            view1 = augment_eeg_batch(xb, aug_cfg, gen)
            view2 = augment_eeg_batch(xb, aug_cfg, gen)
            h1, h2 = encoder(view1), encoder(view2)
            loss = nt_xent_loss(projector(h1), projector(h2))
            if alpha > 0:
                yb = torch.from_numpy(pool.y[batch_indices]).to(dev)
                loss = loss + alpha * F.cross_entropy(stage_aux(h1), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach())
            n_steps += 1

        rec: dict[str, Any] = {
            "epoch": ep + 1,
            "train_loss": total_loss / max(n_steps, 1),
            "steps": n_steps,
            "within_stage_negatives": bool(within_stage_negatives),
        }
        if holdout_pool is not None and not within_stage_negatives:
            rec["holdout_ntxent"] = _holdout_diagnostic_loss(encoder, projector, holdout_pool, aug_cfg, dev)
        history.append(rec)
        log(
            f"[wicom-ssl] {meta.get('fold', 'COMPLETE')} {branch_label} {enc_cfg['name']} "
            f"seed={seed} epoch={ep + 1}/{epochs} loss={rec['train_loss']:.4f} "
            f"elapsed_min={(time.time() - t_start) / 60:.1f}"
        )

        if (ep + 1) % 5 == 0 or (ep + 1) == int(epochs):
            attempt = 0
            while (ckpt_dir / f"resume_ep{ep + 1:03d}_a{attempt}.pt").exists():
                attempt += 1
            torch.save(
                {
                    "enc": encoder.state_dict(),
                    "proj": projector.state_dict(),
                    "aux": stage_aux.state_dict(),
                    "opt": optimizer.state_dict(),
                    "sched": scheduler.state_dict(),
                    "epochs_done": ep + 1,
                    "history": history,
                    "meta": meta,
                    "enc_cfg": enc_cfg,
                    "seed": int(seed),
                },
                ckpt_dir / f"resume_ep{ep + 1:03d}_a{attempt}.pt",
            )

        if _should_save_snapshot(ep + 1, snapshot_from, snapshot_every, int(epochs)):
            snap_path = snapshot_ckpt_path(ckpt_dir, ep + 1)
            if not snap_path.exists():
                torch.save(
                    {
                        "enc": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                        "ep": ep + 1,
                        "enc_cfg": enc_cfg,
                        "seed": int(seed),
                        "meta": meta,
                    },
                    snap_path,
                )
                snapshots_written.append(snap_path.name)

    torch.save(
        {
            "enc": encoder.state_dict(),
            "proj": projector.state_dict(),
            "aux": stage_aux.state_dict(),
            "meta": meta,
            "enc_cfg": enc_cfg,
            "seed": int(seed),
            "init_seed": init_seed,
            "history": history,
        },
        final_path,
    )
    return {
        "status": "done",
        "final_md5": _md5_file(final_path),
        "history": history,
        "resumed_from": resumed_from,
        "steps_per_epoch": steps_per_ep,
        "elapsed_s": round(time.time() - t_start, 2),
        "snapshots_written": snapshots_written,
    }


def average_encoder_snapshots(
    ckpt_dir: str | Path,
    seed: int,
    enc_name: str,
    snapshot_epochs=SNAPSHOT_EPOCHS,
):
    """Average encoder weights uniformly across the specified second-half training snapshots."""
    import torch

    ckpt_dir = Path(ckpt_dir)
    ref_state = build_encoder_and_heads(0)[0].state_dict()
    acc = None
    n_snaps = 0
    for ep in snapshot_epochs:
        p = snapshot_ckpt_path(ckpt_dir, int(ep))
        if not p.is_file():
            raise FileNotFoundError(f"Missing encoder snapshot {p.name} in {ckpt_dir}")
        try:
            st = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            st = torch.load(p, map_location="cpu")
        if int(st.get("ep", -1)) != int(ep) or int(st.get("seed", -1)) != int(seed):
            raise RuntimeError(f"Snapshot metadata mismatch in {p.name}")
        if st.get("enc_cfg", {}).get("name") != enc_name:
            raise RuntimeError(f"Snapshot encoder variant mismatch in {p.name}")
        enc_state = st["enc"]
        if set(enc_state) != set(ref_state):
            raise RuntimeError(f"Snapshot parameter keys mismatch in {p.name}")
        if acc is None:
            acc = {k: v.float().clone() for k, v in enc_state.items()}
            n_snaps = 1
        else:
            n_snaps += 1
            for k, v in enc_state.items():
                acc[k] = acc[k] + (v.float() - acc[k]) / n_snaps

    avg_encoder = build_encoder_and_heads(0)[0]
    avg_encoder.load_state_dict(acc)
    avg_encoder.eval()
    return avg_encoder, {"n_averaged": n_snaps, "epochs": [int(e) for e in snapshot_epochs]}


def embed_epochs(encoder, eeg_epochs: np.ndarray, device: str = "cpu", batch_size: int = 512) -> np.ndarray:
    """Encode ``[n_epochs, 4, 1920]`` sleep-EEG tensors into 128-d representations."""
    import torch

    if eeg_epochs is None or len(eeg_epochs) == 0:
        return np.zeros((0, EMBED_DIM), np.float32)
    out = np.zeros((len(eeg_epochs), EMBED_DIM), np.float32)
    with torch.no_grad():
        for start in range(0, len(eeg_epochs), batch_size):
            xb = torch.from_numpy(np.asarray(eeg_epochs[start : start + batch_size], np.float32)).to(device)
            out[start : start + batch_size] = encoder(xb).float().cpu().numpy()
    return out


def embed_nights_collection(
    encoder,
    nights_dir: str | Path,
    night_ids: list[str],
    usable_mask: np.ndarray,
    max_epochs: int = 128,
) -> np.ndarray:
    """Embed all usable nights in ``night_ids`` into ``[N, 128, 128]`` float32 array."""
    embeddings = np.zeros((len(night_ids), max_epochs, EMBED_DIM), np.float32)
    for i, nid in enumerate(night_ids):
        if not usable_mask[i]:
            continue
        eeg = load_cached_night(nights_dir, nid)["eeg"]
        if len(eeg) == 0:
            continue
        emb = embed_epochs(encoder, eeg, device="cpu")
        embeddings[i, : len(emb)] = emb
    return embeddings
