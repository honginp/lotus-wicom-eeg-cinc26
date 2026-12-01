"""0189c selection / stitching / labels (pure functions; DESIGN 4.1-4.4, A1.2-A1.4).
Mirrors 0189b run0189b.py::cmd_select_a + core0189b select tie structure: max worst (min) inner auroc_age;
ties |d| <= 1e-12 -> larger mean -> fixed order (0189c: simplicity order). Inner scores only; never held-out."""
from __future__ import annotations

import numpy as np

import core0189c as c


def cell_name(arm, head):
    return f"{arm}x{head}"


def base_cells():
    """9 base cells in simplicity order: heads L1 > L2 > L4, then encoders B1 > B2 > B3."""
    return [cell_name(a, h) for h in c.HEADS for a in c.ARMS]


def swad_cells():
    return [cell_name(f"{a}-SWAD", h) for h in c.HEADS for a in c.SWAD_ARMS]


def crit(dir_aucs):
    """dir_aucs: list of the 2 inner-direction auroc_age -> (worst, mean); None if any missing / non-finite."""
    v = [float(x) for x in dir_aucs if x is not None and np.isfinite(x)]
    if len(v) != 2:
        return None
    return (min(v), float(np.mean(v)))


def pick(scored, order):
    """scored: {name: (worst, mean) or None}; order: tie order (first = preferred). -> name or None."""
    ok = {k: v for k, v in scored.items() if v is not None}
    if not ok:
        return None
    bw = max(v[0] for v in ok.values())
    c1 = {k: v for k, v in ok.items() if v[0] >= bw - c.TIE_TOL}
    bm = max(v[1] for v in c1.values())
    c2 = [k for k, v in c1.items() if v[1] >= bm - c.TIE_TOL]
    for k in order:
        if k in c2:
            return k
    return sorted(c2)[0]


def stability(picks):
    """picks: {fold: name}. AGREE_ALL3 | AGREE_PRIMARY2 (I0006 == I0002 != S0001) | DISAGREE (I0006 != I0002)."""
    a, b, s = picks.get("I0006"), picks.get("I0002"), picks.get("S0001")
    if a is None or b is None or a != b:
        return "DISAGREE"
    return "AGREE_ALL3" if s == a else "AGREE_PRIMARY2"


def candidate_label(flag, picks, delta, softgate, fb_ssm=c.FB_SSM):
    """DESIGN 4.4 wording + A1.4 rule (Delta > 0 AND softgate > F-B SSM). Descriptive label; never a gate."""
    a, b, s = picks.get("I0006"), picks.get("I0002"), picks.get("S0001")
    if flag == "DISAGREE":
        return {"status": "WITHHELD_UNSTABLE", "cell": None,
                "text": f"no candidate new baseline: train-side selection unstable across primary folds "
                        f"(I0006 -> {a}, I0002 -> {b})"}
    above = (delta is not None and delta > 0) and (softgate is not None and softgate > fb_ssm)
    if not above:
        return {"status": "WITHHELD_NOT_ABOVE_FB", "cell": a,
                "text": "no candidate new baseline: selected cell not above F-B (delta / softgate rule)"}
    if flag == "AGREE_ALL3":
        return {"status": "CANDIDATE", "cell": a,
                "text": f"candidate new baseline: {a}, pending 3-seed confirmation (seeds 57/58)"}
    return {"status": "CANDIDATE_QUALIFIED", "cell": a,
            "text": f"candidate new baseline (qualified: S0001 fold selected {s}): {a}, pending 3-seed "
                    f"confirmation (seeds 57/58)"}


def stitch(per_fold_vectors, picks, site):
    """per_fold_vectors: {(cell, fold): full-length vector (only fold rows used)}; picks {fold: cell}.
    -> new vector; each fold's rows come from that fold's own pick (nested CV). Built in memory only."""
    out = np.full(len(site), np.nan)
    for f, cell in picks.items():
        if cell is None:
            continue
        m = np.asarray(site) == f
        out[m] = per_fold_vectors[(cell, f)][m]
    return out


def verdict(delta, ci_low80):
    """PRIMARY gate (DESIGN 4.2): WIN iff Delta > 0 and CI_low80 > 0, else KILL."""
    return "WIN" if (delta is not None and ci_low80 is not None and delta > 0 and ci_low80 > 0) else "KILL"


def softgate(ssm, ci80):
    if ssm is None or ci80 is None or ci80[0] is None or ci80[1] is None:
        return None
    return float(ssm + ci80[0] + 0.5 * ci80[1])
