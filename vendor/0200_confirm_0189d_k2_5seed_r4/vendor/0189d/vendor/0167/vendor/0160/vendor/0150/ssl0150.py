"""0150 SSL 1.0.0 (rnd 2026-10-27 UTC+8): SIREN-Branch-B style EEG encoder (DESIGN 3.2 / 3.5), resumable pretraining.

Encoder  5 x [Conv1d(k 7, stride 2, pad 3) + GroupNorm(8) + GELU], widths 32-48-64-96-128, global average pool -> 128-d.
         Projector 128 -> 128 -> 64 (GELU). Encoder + projector = 188,048 params (192 k +- 5%). No BatchNorm anywhere.
Views    two augmentations of the same 30-s epoch; strong = amplitude 0.5-2x (log-uniform, per channel), 20% channel
         dropout, polarity p 0.5, pink noise 10% of the channel's robust SD (= 1 after cache scaling; present channels
         only), circular shift +-2 s; weak = 0.75-1.33x, 10%, polarity p 0.5, 5%, +-1 s.
Loss     in-batch NT-Xent (tau 0.1; batch = one epoch from each of min(256, n_nights) distinct recordings) + alpha x CE of a
         linear 128 -> 5 aux head on the anchor view's CAISR stage.
Optim    AdamW lr 1e-3, wd 1e-4, per-step cosine to 0 over 50 epochs (one epoch = every selected epoch of every pretraining
         night once); no early stopping; a 10% training-site holdout NT-Xent is logged only.
Resume   write-once resume files every --ckpt-every epochs (model + optimiser + scheduler: operational only, never used
         for analysis); every random draw comes from generators seeded by (seed, init offset, epoch, step), so a resumed
         run repeats the uninterrupted one. final.pt = encoder + projector + aux head (no optimiser state; DESIGN 8 (2)).
VRAM     guard before CUDA work: free >= --min-free-gpu-mb else refuse rc 6; per-process cap --max-vram-mb via
         torch.cuda.set_per_process_memory_fraction; OOM under the cap -> rc 6 (resume later). Data stay on the host
         (fp16) and move per batch (256 x 4 x 1920).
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core0150 as c50  # noqa: E402
import oofgate as og  # noqa: E402

VERSION = "0150 ssl 1.0.0"
WIDTHS = (32, 48, 64, 96, 128)
KERNEL = 7
GROUPS = 8
EMB = 128
PROJ = (128, 64)
TAU = 0.1
BATCH_MAX = 256
MIN_BATCH = 16
LR, WD = 1e-3, 1e-4
EPOCHS = 50
HOLDOUT_FRAC = 0.10
PARAM_TARGET = 192_000
PARAM_TOL = 0.05
AUG = {"strong": {"amp": (0.5, 2.0), "drop": 0.20, "pol": 0.5, "noise": 0.10, "shift_s": 2.0},
       "weak": {"amp": (0.75, 1.33), "drop": 0.10, "pol": 0.5, "noise": 0.05, "shift_s": 1.0}}


def _torch():
    import torch
    return torch


def build_models(init_seed: int):
    torch = _torch()
    import torch.nn as nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            layers, prev = [], len(c50.CHANNELS)
            for w in WIDTHS:
                layers += [nn.Conv1d(prev, w, KERNEL, stride=2, padding=KERNEL // 2), nn.GroupNorm(GROUPS, w), nn.GELU()]
                prev = w
            self.body = nn.Sequential(*layers)

        def forward(self, x):
            return self.body(x).mean(dim=-1)

    torch.manual_seed(int(init_seed))
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB, PROJ[0]), nn.GELU(), nn.Linear(PROJ[0], PROJ[1]))
    aux = nn.Linear(EMB, 5)
    return enc, proj, aux


def init_seed_for(seed: int, init_offset: int) -> int:
    return int(seed) + 1000 * int(init_offset)


def n_params(*mods) -> int:
    return int(sum(p.numel() for m in mods for p in m.parameters()))


def has_batchnorm(*mods) -> bool:
    import torch.nn as nn
    return any(isinstance(x, nn.modules.batchnorm._BatchNorm) for m in mods for x in m.modules())


# ------------------------------------------------------------------ augmentation / loss
def augment(x, cfg: dict, g):
    """x [B, C, L] float32 on device; g = torch.Generator on the same device."""
    torch = _torch()
    B, C, L = x.shape
    dev = x.device
    present = (x.abs().amax(dim=-1, keepdim=True) > 0).to(x.dtype)
    lo, hi = math.log(cfg["amp"][0]), math.log(cfg["amp"][1])
    amp = torch.exp(lo + (hi - lo) * torch.rand((B, C, 1), generator=g, device=dev))
    pol = torch.where(torch.rand((B, C, 1), generator=g, device=dev) < cfg["pol"], -1.0, 1.0)
    keep = (torch.rand((B, C, 1), generator=g, device=dev) >= cfg["drop"]).to(x.dtype)
    white = torch.randn((B, C, L), generator=g, device=dev)
    spec = torch.fft.rfft(white, dim=-1)
    f = torch.arange(spec.shape[-1], device=dev, dtype=x.dtype)
    scale = torch.where(f > 0, 1.0 / torch.sqrt(torch.clamp(f, min=1.0)), torch.zeros_like(f))
    pink = torch.fft.irfft(spec * scale, n=L, dim=-1)
    pink = pink / (pink.std(dim=-1, keepdim=True) + 1e-8)
    smax = int(round(cfg["shift_s"] * c50.FS))
    s = torch.randint(-smax, smax + 1, (B,), generator=g, device=dev)
    y = (x * amp * pol + cfg["noise"] * pink * present)
    idx = (torch.arange(L, device=dev)[None, :] - s[:, None]) % L
    y = torch.gather(y, 2, idx[:, None, :].expand(B, C, L))
    return y * keep


def nt_xent(z1, z2, tau: float = TAU):
    torch = _torch()
    import torch.nn.functional as F
    n = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    sim = z @ z.t() / tau
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, tgt)


def nt_xent_reference(z1, z2, tau: float = TAU) -> float:
    """Loop reference (float64 numpy), SimCLR definition."""
    z = np.concatenate([np.asarray(z1, np.float64), np.asarray(z2, np.float64)])
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    n2 = len(z)
    n = n2 // 2
    tot = 0.0
    for i in range(n2):
        j = i + n if i < n else i - n
        s = np.array([z[i] @ z[k] / tau for k in range(n2)])
        den = sum(math.exp(s[k]) for k in range(n2) if k != i)
        tot += -math.log(math.exp(s[j]) / den)
    return tot / n2


# ------------------------------------------------------------------ data pool + batches
class Pool:
    """Concatenated selected epochs of the pretraining nights (host memory, fp16)."""

    def __init__(self, nights: list[dict], max_rounds: int | None = None):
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
        self.batch = min(BATCH_MAX, self.n)
        self.rounds = int(lens.max()) if max_rounds is None else min(int(lens.max()), int(max_rounds))

    def epoch_batches(self, seed, init_offset, ep) -> list[np.ndarray]:
        rng = np.random.default_rng([int(seed), int(init_offset), int(ep), 150])
        perms = [rng.permutation(int(L)) for L in self.len]
        out = []
        for r in range(self.rounds):
            order = rng.permutation(self.n)
            for a in range(0, self.n, self.batch):
                ch = order[a:a + self.batch]
                if len(ch) < min(MIN_BATCH, self.batch):
                    continue
                out.append(np.asarray([self.off[k] + perms[k][r % self.len[k]] for k in ch], int))
        return out

    def steps_per_epoch(self) -> int:
        full, rem = divmod(self.n, self.batch)
        return self.rounds * (full + (1 if rem >= min(MIN_BATCH, self.batch) else 0))


def split_holdout(ids: list[str], fold: str, seed: int) -> tuple[list[str], list[str]]:
    """10% of the pretraining nights held out for the logged NT-Xent sanity loss (never used to stop)."""
    rng = np.random.default_rng([int(seed), 150, sum(map(ord, fold))])
    ids = sorted(ids)
    k = max(1, int(round(HOLDOUT_FRAC * len(ids))))
    ho = set(np.asarray(ids)[rng.choice(len(ids), k, replace=False)].tolist())
    return [i for i in ids if i not in ho], [i for i in ids if i in ho]


def step_seed(seed, init_offset, ep, step) -> int:
    return (int(seed) * 10_000_019 + int(init_offset) * 1_000_003 + int(ep) * 100_003 + int(step)) % (2 ** 62)


# ------------------------------------------------------------------ device / VRAM guard
def cuda_index(device) -> int:
    """'cuda' / 'cuda:N' / torch.device / int -> an explicit integer index. torch 2.0.1 (server) raises ValueError when
    torch.cuda.mem_get_info / set_per_process_memory_fraction get an un-indexed 'cuda'; every torch.cuda.* call in this
    package therefore receives this integer (valid on torch 1.13-2.x)."""
    torch = _torch()
    if isinstance(device, int):
        idx = device
    else:
        s = str(device)
        if s == "cuda":
            idx = int(torch.cuda.current_device())
        elif s.startswith("cuda:") and s[5:].isdigit():
            idx = int(s[5:])
        else:
            og.refuse("--device must be cpu, cuda or cuda:N")
    n = int(torch.cuda.device_count())
    if not 0 <= idx < n:
        og.refuse(f"CUDA device index {idx} not visible (device_count {n})", 6)
    return idx


def device_guard(device: str, min_free_mb: float, max_vram_mb: float) -> dict[str, Any]:
    torch = _torch()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device == "cpu":
        return {"device": "cpu"}
    if not (device == "cuda" or (device.startswith("cuda:") and device[5:].isdigit())):
        og.refuse("--device must be cpu, cuda or cuda:N")
    if not torch.cuda.is_available():
        og.refuse("CUDA not available in this interpreter (blocker; no installs)", 6)
    dev = cuda_index(device)
    free, total = torch.cuda.mem_get_info(dev)
    free_mb, total_mb = free / 2 ** 20, total / 2 ** 20
    if free_mb < float(min_free_mb):
        og.refuse(f"free VRAM {free_mb:.0f} MB < --min-free-gpu-mb {min_free_mb:.0f} (another job holds the GPU); "
                  "nothing started", 6)
    frac = min(1.0, float(max_vram_mb) / total_mb)
    torch.cuda.set_per_process_memory_fraction(frac, dev)
    torch.cuda.reset_peak_memory_stats(dev)
    return {"device": device, "cuda_index": dev, "free_mb_at_start": round(free_mb), "total_mb": round(total_mb),
            "cap_mb": round(frac * total_mb), "min_free_mb": float(min_free_mb),
            "torch": {"version": getattr(torch, "__version__", None), "file": getattr(torch, "__file__", None)}}


def vram_peak(device: str) -> dict[str, Any]:
    if device == "cpu":
        return {}
    torch = _torch()
    idx = cuda_index(device)
    return {"max_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / 2 ** 20, 1),
            "max_reserved_mb": round(torch.cuda.max_memory_reserved(idx) / 2 ** 20, 1),
            "note": "excludes the CUDA context (~300-500 MB per process)"}


# ------------------------------------------------------------------ pretraining
def _resume_files(d: Path):
    out = []
    for p in d.glob("resume_ep*_a*.pt"):
        try:
            ep = int(p.name.split("_ep")[1].split("_")[0])
            at = int(p.name.split("_a")[-1].split(".")[0])
        except (IndexError, ValueError):
            continue
        out.append((ep, at, p))
    return sorted(out, reverse=True)


def pretrain(pool: Pool, holdout: Pool | None, enc_cfg: dict, seed: int, ckpt_dir: Path, meta: dict, *,
             device: str = "cpu", epochs: int = EPOCHS, ckpt_every: int = 5, resume: bool = True,
             stop_after_epoch: int | None = None, log=print) -> dict[str, Any]:
    """Train one encoder; returns {'status', 'final_md5', 'history', ...}. Write-once files in ckpt_dir."""
    torch = _torch()
    import torch.nn.functional as F
    ckpt_dir = Path(ckpt_dir)
    final = ckpt_dir / "final.pt"
    if final.exists():
        return {"status": "already_done", "final_md5": c50.md5_file(final)}
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = AUG[enc_cfg["strength"]]
    alpha = float(enc_cfg["alpha"])
    init_seed = init_seed_for(seed, enc_cfg["init_offset"])
    enc, proj, aux = build_models(init_seed)
    dev = torch.device(device)
    enc.to(dev), proj.to(dev), aux.to(dev)
    params = list(enc.parameters()) + list(proj.parameters()) + (list(aux.parameters()) if alpha > 0 else [])
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    spe = pool.steps_per_epoch()
    total = max(1, spe * int(epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.5 * (1.0 + math.cos(math.pi * min(st, total) / total)))
    start_ep, history = 0, []
    resumed_from = None
    if resume:
        for ep_done, _at, p in _resume_files(ckpt_dir):
            try:
                st = torch.load(p, map_location=dev)
            except Exception:  # noqa: BLE001  (partial file after a crash -> try the previous one)
                continue
            if st.get("meta") != meta or st.get("enc_cfg") != enc_cfg or int(st.get("seed")) != int(seed):
                og.refuse("resume checkpoint does not match this run (meta / encoder / seed)")
            enc.load_state_dict(st["enc"])
            proj.load_state_dict(st["proj"])
            aux.load_state_dict(st["aux"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            start_ep, history = int(st["epochs_done"]), list(st["history"])
            resumed_from = p.name
            break
    t0 = time.time()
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
            rec = {"epoch": ep + 1, "train_loss": tot / max(n, 1), "steps": n}
            if holdout is not None:
                rec["holdout_ntxent"] = holdout_loss(enc, proj, holdout, cfg, dev)
            history.append(rec)
            log(f"0150 pretrain {meta.get('fold')} {enc_cfg['name']} seed {seed} epoch {ep + 1}/{epochs} "
                f"loss {rec['train_loss']:.4f} holdout {rec.get('holdout_ntxent', float('nan')):.4f} "
                f"elapsed_min {(time.time() - t0) / 60:.1f}")
            if (ep + 1) % int(ckpt_every) == 0 or ep + 1 == int(epochs):
                k = 0
                while (ckpt_dir / f"resume_ep{ep + 1:03d}_a{k}.pt").exists():
                    k += 1
                c50.write_once_torch(ckpt_dir / f"resume_ep{ep + 1:03d}_a{k}.pt",
                                     {"enc": enc.state_dict(), "proj": proj.state_dict(), "aux": aux.state_dict(),
                                      "opt": opt.state_dict(), "sched": sched.state_dict(), "epochs_done": ep + 1,
                                      "history": history, "meta": meta, "enc_cfg": enc_cfg, "seed": int(seed),
                                      "note": "operational resume file (optimiser state); not an analysis artefact"})
            if stop_after_epoch is not None and ep + 1 >= int(stop_after_epoch) and ep + 1 < int(epochs):
                return {"status": "stopped_for_test", "epochs_done": ep + 1, "history": history}
    except RuntimeError as e:  # torch.cuda.OutOfMemoryError subclasses RuntimeError
        if "out of memory" in str(e).lower():
            og.refuse("CUDA OOM under the --max-vram-mb cap; resume later with the same command (resume files kept)", 6)
        raise
    md5 = c50.write_once_torch(final, {"enc": enc.state_dict(), "proj": proj.state_dict(), "aux": aux.state_dict(),
                                        "meta": meta, "enc_cfg": enc_cfg, "seed": int(seed), "init_seed": init_seed,
                                        "history": history, "version": VERSION})
    return {"status": "done", "final_md5": md5, "history": history, "resumed_from": resumed_from,
            "steps_per_epoch": spe, "elapsed_s": round(time.time() - t0, 2)}


def holdout_loss(enc, proj, holdout: Pool, cfg, dev, rounds: int = 4) -> float:
    torch = _torch()
    enc.eval(), proj.eval()
    vals = []
    with torch.no_grad():
        for r in range(min(rounds, holdout.rounds)):
            idx = np.asarray([holdout.off[k] + (r % holdout.len[k]) for k in range(holdout.n)], int)
            if len(idx) < 2:
                continue
            xb = torch.from_numpy(holdout.X[idx].astype(np.float32)).to(dev)
            g = torch.Generator(device=dev)
            g.manual_seed(987_654 + r)
            vals.append(float(nt_xent(proj(enc(augment(xb, cfg, g))), proj(enc(augment(xb, cfg, g))))))
    return float(np.mean(vals)) if vals else float("nan")


def load_encoder(path, device="cpu"):
    torch = _torch()
    st = torch.load(path, map_location=device)
    enc, proj, aux = build_models(0)
    enc.load_state_dict(st["enc"])
    return enc.to(device).eval(), st


def random_encoder(seed: int, init_offset: int, device="cpu"):
    enc, _proj, _aux = build_models(init_seed_for(seed, init_offset))
    return enc.to(device).eval()


def embed(enc, eeg: np.ndarray, device="cpu", batch: int = 512) -> np.ndarray:
    """[n, 4, 1920] fp16 -> [n, 128] float32 (frozen encoder, no grad)."""
    torch = _torch()
    out = np.zeros((len(eeg), EMB), np.float32)
    with torch.no_grad():
        for a in range(0, len(eeg), batch):
            xb = torch.from_numpy(np.asarray(eeg[a:a + batch], np.float32)).to(device)
            out[a:a + batch] = enc(xb).float().cpu().numpy()
    return out
