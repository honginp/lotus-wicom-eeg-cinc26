"""Stage-aware gated MIL pooling, age-matched case-control ranking, and inductive percentile-rank fusion."""
from __future__ import annotations

import math
import os

import numpy as np

NUM_STAGES = 5
MIL_LR = 1e-2
MIL_WD = 1e-3
MIL_EPOCHS = 200
MIN_STAGE_EPOCHS = 5
GATE_RANK = 8
GATE_SEED_OFFSET = 1_000_003
SHRINKAGE_TAU = 0.1  # lambda = 1 / (2 * tau^2) = 50.0
DIRICHLET_ALPHA = 5.0
AGE_CALIPER_YEARS = 2.0
MARGIN_SQUARE_M = 1.0


def compute_embedding_zstats(H: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-dimension mean and SD strictly across valid fit-set epoch embeddings."""
    valid_epochs = np.asarray(H, np.float64)[np.asarray(mask, bool)]
    mu = valid_epochs.mean(0)
    sd = valid_epochs.std(0)
    return mu, np.where(sd > 1e-12, sd, 1.0)


def apply_embedding_zstats(H: np.ndarray, mask: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (np.asarray(H, np.float64) - mu) / sd
    return np.where(np.asarray(mask, bool)[..., None], z, 0.0)


def eligible_stages_mask(mask: np.ndarray, stages: np.ndarray, min_epochs: int = MIN_STAGE_EPOCHS) -> np.ndarray:
    """Boolean ``[N, 5]`` mask indicating stages with at least ``min_epochs`` sampled epochs."""
    m_bool = np.asarray(mask, bool)
    st = np.asarray(stages)
    counts = np.stack([(m_bool & (st == k)).sum(1) for k in range(NUM_STAGES)], axis=1)
    return counts >= int(min_epochs)


def age_matched_case_control_pairs(
    labels: np.ndarray,
    ages: np.ndarray,
    caliper_years: float = AGE_CALIPER_YEARS,
    device: str = "cpu",
):
    """Build index tensors ``(pos_idx, neg_idx, n_pairs)`` for all case-control pairs within ``caliper_years``."""
    import torch

    y = np.asarray(labels, int)
    age = np.asarray(ages, float)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if pos.size == 0 or neg.size == 0:
        empty = torch.zeros(0, dtype=torch.int64, device=device)
        return empty, empty, 0
    within_caliper = np.abs(age[pos][:, None] - age[neg][None, :]) <= caliper_years
    ii, jj = np.nonzero(within_caliper)
    pi = torch.from_numpy(pos[ii].astype(np.int64)).to(device)
    pj = torch.from_numpy(neg[jj].astype(np.int64)).to(device)
    return pi, pj, int(len(ii))


def pairwise_ranking_loss(loss_type: str, scores, pos_idx, neg_idx, n_pairs: int):
    """Compute pairwise logistic softplus (Branch A) or bounded unit-margin square loss (Branch B)."""
    import torch
    import torch.nn.functional as F

    if not n_pairs:
        return scores.sum() * 0.0
    if loss_type == "softplus":
        return F.softplus(-(scores[pos_idx] - scores[neg_idx])).mean()
    if loss_type == "margin_square":
        diff = torch.sigmoid(scores[pos_idx]) - torch.sigmoid(scores[neg_idx])
        return ((MARGIN_SQUARE_M - diff) ** 2).mean()
    raise ValueError(f"Unsupported pairwise ranking loss: {loss_type}")


def build_stage_gated_mil_head(
    seed: int,
    dim: int = 128,
    tau: float = SHRINKAGE_TAU,
    gate_rank: int = GATE_RANK,
):
    """Construct the 3,604-parameter stage-aware gated MIL pooling head (float64 deterministic)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(int(seed))
    u_core = nn.Linear(dim, 1).double()
    v_core = nn.Linear(dim, 1).double()

    class StageCoreHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.u = u_core
            self.v = v_core
            self.tied = not (tau > 0)
            self.learn_pi = True
            self.du = nn.Parameter(torch.zeros(NUM_STAGES, dim, dtype=torch.float64))
            self.dv = nn.Parameter(torch.zeros(NUM_STAGES, dim, dtype=torch.float64))
            self.db = nn.Parameter(torch.zeros(NUM_STAGES, dtype=torch.float64))
            self.rho = nn.Parameter(torch.zeros(NUM_STAGES, dtype=torch.float64))

        def global_params(self):
            return [self.u.weight, self.u.bias, self.v.weight, self.v.bias]

        def local_params(self):
            return [self.du, self.dv, self.db, self.rho]

        def pi(self):
            return torch.softmax(self.rho, 0)

    base = StageCoreHead()
    gen = torch.Generator().manual_seed(int(seed) + GATE_SEED_OFFSET)
    sdv = 1.0 / math.sqrt(dim)

    class StageAwareGatedMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.gate_l = int(gate_rank)
            if self.gate_l:
                self.gV = nn.Parameter(torch.randn(self.gate_l, dim, generator=gen, dtype=torch.float64) * sdv)
                self.gU = nn.Parameter(torch.randn(self.gate_l, dim, generator=gen, dtype=torch.float64) * sdv)
                self.gw = nn.Parameter(torch.zeros(self.gate_l, dtype=torch.float64))

        def gate_params(self):
            return [self.gV, self.gU, self.gw] if self.gate_l else []

        def gate_term(self, H):
            return torch.einsum(
                "nel,l->ne",
                torch.tanh(torch.einsum("ned,ld->nel", H, self.gV))
                * torch.sigmoid(torch.einsum("ned,ld->nel", H, self.gU)),
                self.gw,
            )

        def forward(self, H, M, ST, PR):
            b = self.base
            U = b.u.weight + b.du
            V = b.v.weight + b.dv
            ks = torch.arange(NUM_STAGES, device=H.device)
            Mk = M[:, None, :] & (ST[:, None, :] == ks[None, :, None]) & PR[:, :, None]
            has = Mk.any(-1)
            attn_logits = torch.einsum("ned,kd->nke", H, U) + b.u.bias
            if self.gate_l:
                attn_logits = attn_logits + self.gate_term(H)[:, None, :]
            attn_logits = attn_logits.masked_fill(~Mk, float("-inf"))
            attn_logits = torch.where(has[..., None], attn_logits, torch.zeros_like(attn_logits))
            weights = torch.softmax(attn_logits, dim=-1) * has[..., None]
            pooled = torch.einsum("nke,ned->nkd", weights, H)
            stage_scores = (pooled * V[None]).sum(-1) + b.v.bias + b.db
            stage_weights = b.pi()[None, :] * has
            stage_weights = stage_weights / stage_weights.sum(1, keepdim=True)
            night_score = (stage_weights * stage_scores).sum(1)
            return night_score, weights, stage_weights

    return StageAwareGatedMIL()


def _regularization_penalty(model, lam: float, dirichlet_alpha: float):
    import torch

    b = model.base
    pen = lam * ((b.du**2).sum() + (b.dv**2).sum() + (b.db**2).sum())
    if dirichlet_alpha != 1.0:
        pen = pen - (dirichlet_alpha - 1.0) * torch.log_softmax(b.rho, 0).sum()
    return pen


def _prepare_mil_tensors(
    H: np.ndarray,
    M: np.ndarray,
    ST: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    min_epochs: int = MIN_STAGE_EPOCHS,
    device: str = "cpu",
):
    import torch

    present = eligible_stages_mask(M, ST, min_epochs)
    tensors = (
        torch.from_numpy(apply_embedding_zstats(H, M, mu, sd)).to(device),
        torch.from_numpy(np.asarray(M, bool)).to(device),
        torch.from_numpy(np.asarray(ST, np.int64)).to(device),
        torch.from_numpy(present).to(device),
    )
    return tensors, present


def fit_stage_gated_mil(
    H: np.ndarray,
    M: np.ndarray,
    ST: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
    seed: int,
    *,
    loss_type: str,
    device: str = "cpu",
) -> dict:
    """Fit the stage-aware gated MIL head with ``loss_type`` in ``{'softplus', 'margin_square'}``."""
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if loss_type not in ("softplus", "margin_square"):
        raise ValueError(f"Unsupported loss_type: {loss_type}")
    y = np.asarray(labels, int)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Training labels must contain both CI+ (1) and CI- (0) classes")

    mu, sd = compute_embedding_zstats(H, M)
    tensors, present = _prepare_mil_tensors(H, M, ST, mu, sd, MIN_STAGE_EPOCHS, device)
    if not present.any(1).all():
        raise RuntimeError(f"A usable training night has no sleep stage with >= {MIN_STAGE_EPOCHS} epochs")

    pi, pj, n_pairs = age_matched_case_control_pairs(y, ages, AGE_CALIPER_YEARS, device)
    model = build_stage_gated_mil_head(seed, H.shape[-1], SHRINKAGE_TAU, GATE_RANK).to(device)
    param_groups = [
        {"params": model.base.global_params() + model.gate_params(), "weight_decay": MIL_WD},
        {"params": model.base.local_params(), "weight_decay": 0.0},
    ]
    optimizer = torch.optim.Adam(param_groups, lr=MIL_LR)
    lam = 1.0 / (2.0 * SHRINKAGE_TAU * SHRINKAGE_TAU)

    for _ep in range(MIL_EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        scores, _w, _pit = model(*tensors)
        loss = pairwise_ranking_loss(loss_type, scores, pi, pj, n_pairs) + _regularization_penalty(
            model, lam, DIRICHLET_ALPHA
        )
        loss.backward()
        optimizer.step()

    final_loss = float(loss.detach())
    model = model.cpu()
    model.eval()
    cpu_tensors = _prepare_mil_tensors(H, M, ST, mu, sd, MIN_STAGE_EPOCHS, "cpu")[0] if str(device) != "cpu" else tensors
    with torch.no_grad():
        fit_scores, _w, _pit = model(*cpu_tensors)

    return {
        "arch": "stage_gated_mil",
        "loss_type": loss_type,
        "model": model,
        "mu": mu,
        "sd": sd,
        "m": int(MIN_STAGE_EPOCHS),
        "fit_score": fit_scores.numpy().astype(np.float64),
        "n_pairs": n_pairs,
        "final_loss": final_loss,
    }


def predict_night_logits(
    fit_bundle: dict,
    E: np.ndarray,
    M: np.ndarray,
    ST: np.ndarray,
    usable_rows: np.ndarray,
    n_total: int,
) -> np.ndarray:
    """Predict raw night logits for usable recordings (NaN for unusable rows)."""
    import torch

    out = np.full(n_total, np.nan, dtype=np.float64)
    rows = np.asarray(usable_rows, bool)
    if rows.any():
        with np.errstate(invalid="ignore", divide="ignore"):
            tensors, _ = _prepare_mil_tensors(
                E[rows], M[rows], ST[rows], fit_bundle["mu"], fit_bundle["sd"], fit_bundle["m"], "cpu"
            )
            with torch.no_grad():
                scores, _w, _pit = fit_bundle["model"](*tensors)
            out[rows] = scores.numpy().astype(np.float64)
    return out


def empirical_percentile_rank(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map scores to inductive empirical percentile ranks against training-set ``reference`` scores alone."""
    ref = np.sort(np.asarray(reference, np.float64))
    if ref.size == 0 or not np.isfinite(ref).all():
        raise ValueError("Training reference score distribution is empty or non-finite")
    x = np.asarray(values, np.float64)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + 0.5 * (hi - lo)) / ref.size


def inductive_branch_percentile_rank(test_scores: np.ndarray, fit_scores: np.ndarray) -> np.ndarray:
    """Average inductive training-fold ECDF percentile ranks across encoder variants and seeds."""
    te = np.asarray(test_scores, np.float64)
    fi = np.asarray(fit_scores, np.float64)
    if te.ndim == 2:
        te = te[:, :, None]
        fi = fi[:, :, None]
    n_te, n_enc, n_seeds = te.shape
    per_seed = np.full((n_seeds, n_te), np.nan, dtype=np.float64)
    ok = np.isfinite(te).all(axis=(1, 2))
    for s in range(n_seeds):
        acc = np.zeros(n_te, dtype=np.float64)
        for e in range(n_enc):
            ref = fi[:, e, s]
            ref = ref[np.isfinite(ref)]
            r = np.full(n_te, np.nan, dtype=np.float64)
            r[ok] = empirical_percentile_rank(te[ok, e, s], ref)
            acc += r
        per_seed[s] = acc / n_enc
    return per_seed.mean(axis=0)


def impute_neutral_rank(scores: np.ndarray) -> np.ndarray:
    v = np.asarray(scores, np.float64)
    return np.where(np.isfinite(v), v, 0.5)


def fuse_dual_branch_ranks(branch_a_rank: np.ndarray, branch_b_rank: np.ndarray) -> np.ndarray:
    """Compute optional 50/50 dual-branch inductive rank fusion (WICOM)."""
    return 0.5 * impute_neutral_rank(branch_a_rank) + 0.5 * impute_neutral_rank(branch_b_rank)
