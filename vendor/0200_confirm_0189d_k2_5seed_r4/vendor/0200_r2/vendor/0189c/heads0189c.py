"""0189c heads (rnd 2026-11-04 UTC+8): L1 / L2 / L4 member fits + the two combiners. DESIGN 3, A1.1.

L1 = vendored arm0167.fit_any(arm_cfg("P4", 0.1, 5.0))      (= 0189a fit_member("L1"), = 0167 P4)
L2 = vendored head0189b.fit_ladder(..., "L2", seed)         (= 0189b cmd_head, byte copy; G-repro head)
L4 = vendored head0189b.fit_ladder(..., "L34", seed)["L4"]  (= 0189a L4; head0189b == head0189a but 4 header lines)
Data path = 0189b cmd_head (float32 embedding slices, CAISR sel_stage matrix, M = first len(sel_stage) epochs).
head0189b imports `core0189b` for 8 constants only; 0189c registers a constants-only module under that name
(values = 0189a/0189b cores, asserted against pins_A1.json) instead of vendoring the 33 KB 0189b core.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

import core0189c as c

V = c.HERE / "vendor"
V167 = V / "0167"
for _p in (V / "0189b", V167, V167 / "vendor" / "0160", V167 / "vendor" / "0160" / "vendor" / "0150",
           V167 / "vendor" / "0165", V167 / "vendor" / "0165" / "vendor" / "ssm0150"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SHIM = dict(c.PINS_A1["head_constants"])          # P4_TAU, P4_ALPHA, M_MIN, GATE_L, GATE_SEED_OFFSET, AUCM_MARGIN, EOA_START
if "core0189b" not in sys.modules:
    _m = types.ModuleType("core0189b")
    for _k, _v in SHIM.items():
        setattr(_m, _k, _v)
    _m.STAGES = ("W", "N1", "N2", "N3", "REM")
    _m.refuse = c.refuse
    _m.__doc__ = "0189c constants-only stand-in for core0189b (head0189b needs 8 constants)"
    sys.modules["core0189b"] = _m

import arm0167 as A  # noqa: E402
import head0189b as HD  # noqa: E402

c167 = A.c
c50 = A.c50
sc = c167.sc
r165 = c167.r165
hd = A.hd
FIT_KEYS = {"L1": "L1", "L2": "L2", "L4": "L34"}


def check_head_constants():
    """Shim constants == vendored 0167 P4 grid / m and == head0150 LR/WD/EPOCHS (rc 7 on drift)."""
    bad = []
    if [SHIM["P4_TAU"], SHIM["P4_ALPHA"]] not in [list(x) for x in A.HP["P4_grid"]]:
        bad.append("P4 grid")
    if A.HP["m_min_epochs"] != SHIM["M_MIN"]:
        bad.append("m")
    if (hd.LR, hd.WD, hd.EPOCHS) != (1e-2, 1e-3, 200):
        bad.append("head0150 LR/WD/EPOCHS")
    want = {"P4_TAU": 0.1, "P4_ALPHA": 5.0, "M_MIN": 5, "GATE_L": 8, "GATE_SEED_OFFSET": 1000003,
            "AUCM_MARGIN": 1.0, "EOA_START": 100}
    if SHIM != want:
        bad.append("shim constants")
    if bad:
        c.refuse(f"head constants drift: {bad}", 7)
    return True


def fit_heads(H, M, ST, y, age, site, seed):
    """-> {"L1": fit, "L2": fit, "L4": fit} on one fit block (0189b data path; float32 H as 0189b)."""
    out = {}
    out["L1"] = A.fit_any(A.arm_cfg("P4", SHIM["P4_TAU"], SHIM["P4_ALPHA"]), H, M, ST, y, age, site, seed, "cpu")
    out["L2"] = HD.fit_ladder(H, M, ST, y, age, None, "L2", seed, device="cpu")["L2"]
    out["L4"] = HD.fit_ladder(H, M, ST, y, age, None, "L34", seed, device="cpu")["L4"]
    return out


def predict(fit, H, M, ST):
    if fit["arch"] == "gsrap":
        return HD.predict_gsrap(fit, H, M, ST)
    return A.predict_any(fit, H, M, ST)


def predict_rows(fit, E, M, ST, rows, n):
    """Scores for the boolean row mask `rows` (usable nights only); NaN elsewhere (0189b: sc[usable] = predict)."""
    out = np.full(n, np.nan)
    if rows.any():
        with np.errstate(invalid="ignore", divide="ignore"):
            out[rows] = predict(fit, E[rows], M[rows], ST[rows])
    return out


def comb_0189b(member_scores):
    """EXACT 0189b cmd_head combiner (G-repro only): per-member argsort/linspace rank over finite nights, nanmean."""
    stack = np.vstack(member_scores)
    ranks = np.full_like(stack, np.nan)
    for j in range(stack.shape[0]):
        row = stack[j]
        ok = np.isfinite(row)
        if ok.sum() < 2:
            continue
        order = np.argsort(row[ok])
        r = np.empty(ok.sum())
        r[order] = np.linspace(0, 1, ok.sum())
        ranks[j, ok] = r
    with np.errstate(all="ignore"):
        rB = np.nanmean(ranks, axis=0)
    return rB.astype(np.float64)


def comb_inductive(test_scores, fit_scores):
    """Gate / report / selection combiner: vendored core0150.branch_rank (fit-set reference; test nights never
    enter another test night's score). test [n_te, E], fit [n_fit, E] -> [n_te]."""
    te = np.asarray(test_scores, np.float64)[:, :, None]
    fi = np.asarray(fit_scores, np.float64)[:, :, None]
    rb, _ = c50.branch_rank(te, fi)
    return rb
