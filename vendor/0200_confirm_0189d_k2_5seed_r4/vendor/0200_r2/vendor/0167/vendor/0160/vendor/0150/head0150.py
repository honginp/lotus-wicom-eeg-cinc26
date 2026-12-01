"""0150 attention head 1.0.0 (rnd 2026-10-27 UTC+8): 258-parameter head on frozen epoch embeddings (DESIGN 3.2 / 3.3 / 3.5).

a_e = u . h_e + c ; w = softmax over the night's selected epochs ; score = v . sum_e w_e h_e + d   (2 x (128 + 1) = 258).
Loss  F-B (pairwise): mean over all (CI+, CI-) fit-set pairs with |age gap| <= 2 y of log(1 + exp(-(s_i - s_j))).
      B-ours / B-RAND / B-SFM / B-noaux (mixed, = 0149 C3): (1 - 0.2) mean_i w_i BCE_i + 0.2 pairwise; w = Lotus class
      weights normalised to mean 1 (core0149.normalized_class_weights); pairs = core0149.age_pairs (cross-site included).
Optim Adam lr 1e-2, weight decay 1e-3, 200 full-batch epochs, no early stopping; float64 on CPU (deterministic).
Input embeddings are z-scored per dimension with the fit set's usable-epoch mean / SD (our default; OPEN_QUESTIONS D8).
Fit set = train u val of the round, usable nights only. Test labels are never passed in.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core0150 as c50  # noqa: E402

VERSION = "0150 head 1.0.0"
LR, WD, EPOCHS = 1e-2, 1e-3, 200
N_PARAMS = 258


def make_head(seed: int, dim: int = 128):
    import torch
    import torch.nn as nn

    class AttnHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.u = nn.Linear(dim, 1)
            self.v = nn.Linear(dim, 1)

        def forward(self, H, M):
            a = self.u(H).squeeze(-1).masked_fill(~M, float("-inf"))
            w = torch.softmax(a, dim=1)
            pooled = (w.unsqueeze(-1) * H).sum(dim=1)
            return self.v(pooled).squeeze(-1), w

    torch.manual_seed(int(seed))
    return AttnHead().double()


def zstats(H, M):
    X = np.asarray(H, np.float64)[np.asarray(M, bool)]
    mu = X.mean(0)
    sd = X.std(0)
    return mu, np.where(sd > 1e-12, sd, 1.0)


def _apply(H, M, mu, sd):
    Z = (np.asarray(H, np.float64) - mu) / sd
    return np.where(np.asarray(M, bool)[..., None], Z, 0.0)


def loss_fn(kind, s, y, w, pi, pj):
    import torch
    import torch.nn.functional as F
    pair = F.softplus(-(s[pi] - s[pj])).mean() if len(pi) else s.sum() * 0.0
    if kind == "pairwise":
        return pair
    if kind != "mixed":
        raise ValueError(kind)
    bce = (w * F.binary_cross_entropy_with_logits(s, y, reduction="none")).mean()
    return (1.0 - c50.LAMBDA_PAIR) * bce + c50.LAMBDA_PAIR * pair


def fit_head(H, M, y, age, kind: str, seed: int) -> dict:
    """H [N, E, 128], M [N, E] bool (fit set, usable nights). -> {'model', 'mu', 'sd', 'fit_score', 'n_pairs'}."""
    import torch
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "4")))
    y = np.asarray(y, int)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("fit labels must contain both classes")
    mu, sd = zstats(H, M)
    Ht = torch.from_numpy(_apply(H, M, mu, sd))
    Mt = torch.from_numpy(np.asarray(M, bool))
    pi, pj = c50.cc49.age_pairs(y, age, c50.PAIR_GAP)
    pi_t, pj_t = torch.from_numpy(pi.astype(np.int64)), torch.from_numpy(pj.astype(np.int64))
    yt = torch.from_numpy(y.astype(np.float64))
    wt = torch.from_numpy(c50.cc49.normalized_class_weights(y))
    model = make_head(seed, H.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        s, _w = model(Ht, Mt)
        loss = loss_fn(kind, s, yt, wt, pi_t, pj_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        s, _w = model(Ht, Mt)
    return {"model": model, "mu": mu, "sd": sd, "fit_score": s.numpy().astype(np.float64), "n_pairs": int(len(pi)),
            "final_loss": float(loss.detach())}


def predict(fit: dict, H, M):
    import torch
    with torch.no_grad():
        s, w = fit["model"](torch.from_numpy(_apply(H, M, fit["mu"], fit["sd"])), torch.from_numpy(np.asarray(M, bool)))
    return s.numpy().astype(np.float64), w.numpy()
