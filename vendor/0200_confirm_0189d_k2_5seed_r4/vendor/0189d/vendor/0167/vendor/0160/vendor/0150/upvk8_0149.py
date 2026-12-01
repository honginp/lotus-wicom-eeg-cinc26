"""0149 UPV-K8 1.0.0 (rnd 2026-10-27 UTC+8): the faithful 'ala mereka' arm (DESIGN 3.2), re-implemented from the
CinC 2026 preprint #505 text only (UPV code is not on the box).

Input  (mode "both", our reading): frozen SleepFM BAS CAISR stage pooling (640-d, identical to C2) + whole-night BAS token
       mean/std/max (384-d) + age + sex (Lotus demographic one-hot, 3) + 10 CAISR clinical indices.
MLP    hidden [220, 104, 952], dropout 0.32868, Adam lr 0.010960, weight decay 7.251e-4, batch 16, cosine annealing,
       weighted BCE (pos_weight = n_neg / n_pos of the training rows).
Stop   early stopping on the fold's `val` list (training sites only) with the mean of the last 3 epochs' age-conditioned
       AUC (gap 2); max 100 epochs; stop after 10 epochs without improvement of that mean; the state of the best epoch
       is restored. Trains on `train` only (Head 2: val is an inner split of the same train u val).
Every UNSPECIFIED detail is our default and is listed in the fidelity table (DESIGN 3.2; CHECKLIST item 3).
"""
from __future__ import annotations

from typing import Any

import numpy as np

VERSION = "0149 upvk8 1.0.0"
HIDDEN = (220, 104, 952)
DROPOUT = 0.32868
LR = 0.010960
WEIGHT_DECAY = 7.251e-4
BATCH = 16
MAX_EPOCHS = 100
PATIENCE = 10
LAST_K = 3
# Lotus tabular 186 layout: [0] age, [1:4] sex one-hot (F, M, other), ..., [147:186] CAISR algorithmic block
# (Lotus extract_algorithmic_annotations_features: 147 AHI/h, 148 arousal/h, 149 limb/h, 150 %W, 151 %N1, 152 %N2,
#  153 %N3, 154 %REM, 155 efficiency, 156 transitions/h, 157 WASO min, ...).
TAB_IDX = {"ahi": 147, "arousal_index": 148, "limb_index": 149, "pct_n1": 151, "pct_n3": 153, "pct_rem": 154,
           "sleep_efficiency": 155, "waso_min": 157}
INDEX_NAMES = ("arousal_index", "sleep_efficiency", "ahi", "limb_index", "waso_min", "sol_min", "rem_latency_min",
               "pct_n1", "pct_n3", "pct_rem")


def build_features(tabular, basstage640, basw384, sol_min, reml_min, age) -> tuple[np.ndarray, list[str]]:
    """Row matrix with NaN for missing parts (imputed later with TRAIN-fold means)."""
    tab = np.asarray(tabular, np.float64)
    n = len(tab)
    algo_missing = np.all(tab[:, 147:186] == 0.0, axis=1)        # Lotus writes zeros when the CAISR file is absent
    idx = {}
    for k, col in TAB_IDX.items():
        v = tab[:, col].copy()
        v[algo_missing] = np.nan
        idx[k] = v
    idx["sol_min"] = np.asarray(sol_min, float)
    idx["rem_latency_min"] = np.asarray(reml_min, float)
    clin = np.column_stack([idx[k] for k in INDEX_NAMES])
    sex = tab[:, 1:4]
    a = np.asarray(age, float)[:, None]
    X = np.column_stack([a, sex, clin, np.asarray(basstage640, float), np.asarray(basw384, float)])
    names = ["age", "sex_f", "sex_m", "sex_other", *INDEX_NAMES] + [f"basstage_{i}" for i in range(640)] + \
            [f"basw_{i}" for i in range(384)]
    if X.shape != (n, 1 + 3 + 10 + 640 + 384):
        raise ValueError(f"K8 feature matrix shape {X.shape}")
    return X, names


class Preproc:
    """Train-fold mean imputation (no missingness flag: flags are site proxies) + train-fold standardisation."""

    def fit(self, X):
        X = np.asarray(X, float)
        with np.errstate(all="ignore"):
            mu = np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.all_missing = int((~np.isfinite(mu)).sum())
        mu = np.where(np.isfinite(mu), mu, 0.0)
        Xi = np.where(np.isfinite(X), X, mu)
        self.imp = mu
        self.mu = Xi.mean(0)
        sd = Xi.std(0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        Xi = np.where(np.isfinite(X), X, self.imp)
        return ((Xi - self.mu) / self.sd).astype(np.float32)


def make_mlp(d_in: int):
    import torch.nn as nn
    layers = []
    prev = d_in
    for h in HIDDEN:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(DROPOUT)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def fit_predict(X_tr, y_tr, X_es, y_es, age_es, X_pred: dict[str, np.ndarray], *, seed: int, scorer,
                device: str = "cpu", max_epochs: int = MAX_EPOCHS) -> dict[str, Any]:
    """Train on (X_tr, y_tr); early-stop on (X_es, y_es, age_es); predict each matrix in X_pred. No test labels used."""
    import copy

    import torch

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    torch.use_deterministic_algorithms(True)
    pre = Preproc().fit(X_tr)
    Xt = torch.from_numpy(pre.transform(X_tr))
    yt = torch.from_numpy(np.asarray(y_tr, np.float32))
    Xe = torch.from_numpy(pre.transform(X_es))
    y_es = np.asarray(y_es, int)
    model = make_mlp(Xt.shape[1]).to(device)
    n_pos = max(int(yt.sum().item()), 1)
    n_neg = max(int(len(yt) - yt.sum().item()), 1)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    gen = torch.Generator().manual_seed(int(seed))
    hist, best = [], {"score": -np.inf, "epoch": None, "state": None}
    n_undef = 0
    since = 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for k in range(0, len(Xt), BATCH):
            b = perm[k:k + BATCH]
            opt.zero_grad()
            loss = crit(model(Xt[b].to(device)).squeeze(1), yt[b].to(device))
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pe = torch.sigmoid(model(Xe.to(device)).squeeze(1)).cpu().numpy().astype(float)
        try:
            v = float(scorer(y_es, pe, np.asarray(age_es, float)))
        except ZeroDivisionError:
            v = float("nan")
        if not np.isfinite(v):
            n_undef += 1
        hist.append(v)
        window = [h for h in hist[-LAST_K:] if np.isfinite(h)]
        crit_v = float(np.mean(window)) if len(hist) >= LAST_K and len(window) == LAST_K else -np.inf
        if crit_v > best["score"]:
            best = {"score": crit_v, "epoch": ep, "state": copy.deepcopy(model.state_dict())}
            since = 0
        else:
            since += 1
        if ep + 1 >= LAST_K and since >= PATIENCE:
            break
    stopped = len(hist)
    if best["state"] is None:                       # never 3 defined epochs: keep the final state (counted)
        best = {"score": None, "epoch": stopped - 1, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    model.eval()
    preds = {}
    with torch.no_grad():
        for k, X in X_pred.items():
            xx = torch.from_numpy(pre.transform(X)).to(device)
            preds[k] = torch.sigmoid(model(xx).squeeze(1)).cpu().numpy().astype(np.float64)
    return {"preds": preds, "best_epoch": best["epoch"], "best_last3_mean": best["score"], "epochs_run": stopped,
            "n_undefined_es_epochs": n_undef, "state_dict": best["state"], "preproc": pre,
            "n_imputed_all_missing_cols": pre.all_missing}


def save_checkpoint(path, result: dict, meta: dict) -> str:
    """torch.save(state_dict + preprocessing stats + meta); write-once. Server only."""
    from pathlib import Path

    import torch

    import core0148 as c48
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"checkpoint exists: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pre = result["preproc"]
    with open(path, "xb") as fh:
        torch.save({"state_dict": result["state_dict"], "imp": torch.as_tensor(pre.imp), "mu": torch.as_tensor(pre.mu),
                    "sd": torch.as_tensor(pre.sd), "best_epoch": result["best_epoch"], **meta}, fh)
    return c48.md5_file(path)
