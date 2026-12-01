"""0189d heads (DESIGN 3): L1 = vendored arm0167.fit_any(arm_cfg("P4", 0.1, 5.0)) (= 0189a / 0189c L1), head seed =
encoder seed; data path = 0189b cmd_head / 0189c (float32 embeddings, CAISR stage matrix). Inductive rank ensemble =
vendored core0150.branch_rank on [n_te, E, S] (mean over encoders, then over seeds; fit-set reference)."""
from __future__ import annotations

import sys

import numpy as np

import core0189d as c

V167 = c.HERE / "vendor" / "0167"
for _p in (V167, V167 / "vendor" / "0160", V167 / "vendor" / "0160" / "vendor" / "0150", V167 / "vendor" / "0165",
           V167 / "vendor" / "0165" / "vendor" / "ssm0150"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import arm0167 as A  # noqa: E402

c167 = A.c
c50 = A.c50
sc = c167.sc
r165 = c167.r165
hd = A.hd
P4_TAU, P4_ALPHA, M_MIN = 0.1, 5.0, 5


def check_head_constants():
    bad = []
    if [P4_TAU, P4_ALPHA] not in [list(x) for x in A.HP["P4_grid"]]:
        bad.append("P4 grid")
    if A.HP["m_min_epochs"] != M_MIN:
        bad.append("m")
    if (hd.LR, hd.WD, hd.EPOCHS) != (1e-2, 1e-3, 200):
        bad.append("head0150 LR/WD/EPOCHS")
    if bad:
        c.refuse(f"head constants drift: {bad}", 7)
    return True


def spa(a):
    if c.selftest_mode():
        return sc.load_age_auc(None, prefer_vendor=True)
    return sc.load_age_auc(a.score_pool, prefer_vendor=False)


def fit_l1(H, M, ST, y, age, site, seed):
    return A.fit_any(A.arm_cfg("P4", P4_TAU, P4_ALPHA), H, M, ST, y, age, site, int(seed), "cpu")


def predict_rows(fit, E, M, ST, rows):
    out = np.full(int(rows.sum()), np.nan)
    return out if not rows.any() else np.asarray(A.predict_any(fit, E[rows], M[rows], ST[rows]), float)


def comb_inductive(te, fi):
    """te [n_te, E, S], fi [n_fit, E, S] -> rB [n_te] (core0150.branch_rank)."""
    rb, _ = c50.branch_rank(np.asarray(te, np.float64), np.asarray(fi, np.float64))
    return rb
