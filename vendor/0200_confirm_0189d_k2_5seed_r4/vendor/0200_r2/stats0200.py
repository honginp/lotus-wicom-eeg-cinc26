"""0199 statistics (rnd 2026-11-05 UTC+8): shared bootstrap rows (vendored ssm_core / rescore_0165, CI80/CI90 only),
pair-level influence (A2), k* search, trimmed CIs, Spearman + Holm (A3), factor decomposition (B1), verdicts (C).
numpy + stdlib only; the metric is always the vendored age_auc adapter (`spa`)."""
from __future__ import annotations

import itertools
import math

import numpy as np

import core0200 as c

VERSION = "0200 stats 1.0.0"
GAP = 2.0


def keep(ct):
    """Strip every 95-level field, the helper verdict and p_one_sided (= 0189c/0189e _keep)."""
    ps = {s: {"point": v["point"], "ci80": v["ci80"], "ci90": v["ci90"]} for s, v in ct["per_site_delta"].items()}
    return {"delta_ssm": ct["delta_ssm"], "ci80": ct["ci80"], "ci90": ct["ci90"], "ci_low80": ct["ci_low80"],
            "ci_high80": ct["ci_high80"], "n_boot_used": ct["n_boot_used"], "per_site_delta": ps}


def verdicts(d, lo, hi, ds1):
    """C verdicts. relayed ('rule as relayed by Head, t531u'): HOLD iff (lo + 0.5 hi > 0) OR (lo + dS0001 > 0).
    reference: WIN iff d > 0 and lo > 0, else KILL."""
    ok = all(v is not None and math.isfinite(v) for v in (d, lo, hi, ds1))
    c1 = bool(ok and lo + 0.5 * hi > 0)
    c3 = bool(ok and lo + ds1 > 0)
    return {"c1_lo80_plus_half_hi80_gt0": c1, "c3_lo80_plus_dS0001_gt0": c3,
            "verdict_relayed": "HOLD" if (c1 or c3) else "KILL",
            "verdict_relayed_t531u": "HOLD" if (c1 or c3) else "KILL",
            "verdict_relayed_label": "rule as relayed by Head",
            "verdict_reference": "WIN" if (ok and d > 0 and lo > 0) else "KILL"}


def row(r165, b, bref, name, ref="F-B"):
    ct = keep(r165.contrast_ci80(b, bref, name, ref))
    ssm = float(b["point_ssm"])
    lo, hi = ct["ci_low80"], ct["ci_high80"]
    s1 = ct["per_site_delta"]["S0001"]
    out = {"ssm": ssm, "auroc_age": {s: float(b["point_auroc_age"][s]) for s in c.SITES}, **ct,
           "dS0001": s1["point"], "dS0001_ci80": s1["ci80"], "dS0001_ci90": s1["ci90"]}
    ok = lo is not None and hi is not None and s1["point"] is not None
    out["c1"] = (lo + 0.5 * hi) if ok else None
    out["c3"] = (lo + s1["point"]) if ok else None
    out.update(verdicts(ct["delta_ssm"], lo, hi, s1["point"]))
    return out


def pctl(v, q):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if v.size else None


def ci(v):
    return {"ci80": [pctl(v, 10), pctl(v, 90)], "ci90": [pctl(v, 5), pctl(v, 95)],
            "n_boot_used": int(np.isfinite(np.asarray(v, float)).sum())}


# ------------------------------------------------------------------ A2 pair-level influence
def pair_mats(y, x, f, age):
    """Comparable (pos, neg) pairs (|dage| <= 2), win matrices for arm x and reference f (1 / 0.5 / 0)."""
    y = np.asarray(y, int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    comp = np.abs(age[pos][:, None] - age[neg][None, :]) <= GAP
    comp &= np.isfinite(age[pos])[:, None] & np.isfinite(age[neg])[None, :]

    def win(s):
        d = s[pos][:, None] - s[neg][None, :]
        return np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0))
    return pos, neg, comp, win(np.asarray(x, float)), win(np.asarray(f, float))


def flips(comp, wx, wf):
    d = (wx - wf)[comp]
    return {"n_pairs": int(comp.sum()), "x_only": int((d == 1).sum()), "ref_only": int((d == -1).sum()),
            "half_up": int((d == 0.5).sum()), "half_down": int((d == -0.5).sum()), "same": int((d == 0).sum()),
            "net_pairs": float(d.sum())}


def delta_after(D, comp, rm_pos, rm_neg):
    kp = np.ones(D.shape[0], bool)
    kn = np.ones(D.shape[1], bool)
    kp[list(rm_pos)] = False
    kn[list(rm_neg)] = False
    n = comp[np.ix_(kp, kn)].sum()
    return float(D[np.ix_(kp, kn)].sum() / n) if n else float("nan")


def loo(D, comp):
    """Closed-form leave-one-case-out: infl_c = delta - delta(-c) for every pos (rows) and neg (cols)."""
    tot, n = D.sum(), comp.sum()
    d0 = tot / n
    with np.errstate(invalid="ignore", divide="ignore"):
        dp = (tot - D.sum(1)) / (n - comp.sum(1))
        dn = (tot - D.sum(0)) / (n - comp.sum(0))
    return float(d0), d0 - dp, d0 - dn


def greedy(D, comp, allow="any", cap=60):
    """Remove the case whose removal lowers delta most (recomputed each step) until delta <= 0."""
    rp, rn, order = set(), set(), []
    d = delta_after(D, comp, rp, rn)
    while d > 0 and len(order) < cap:
        best = None
        cand = []
        if allow in ("any", "pos"):
            cand += [("p", i) for i in range(D.shape[0]) if i not in rp]
        if allow in ("any", "neg"):
            cand += [("n", j) for j in range(D.shape[1]) if j not in rn]
        for kind, i in cand:
            v = delta_after(D, comp, rp | {i} if kind == "p" else rp, rn | {i} if kind == "n" else rn)
            if math.isfinite(v) and (best is None or v < best[0]):
                best = (v, kind, i)
        if best is None:
            break
        d, kind, i = best
        (rp if kind == "p" else rn).add(i)
        order.append((kind, int(i)))
    return {"k": len(order) if d <= 0 else None, "order": order, "delta_end": d, "capped": d > 0}


def exhaustive(D, comp, kmax, allow="any"):
    cases = []
    if allow in ("any", "pos"):
        cases += [("p", i) for i in range(D.shape[0])]
    if allow in ("any", "neg"):
        cases += [("n", j) for j in range(D.shape[1])]
    if delta_after(D, comp, set(), set()) <= 0:
        return 0
    for k in range(1, int(kmax) + 1):
        for comb in itertools.combinations(cases, k):
            rp = {i for t, i in comb if t == "p"}
            rn = {i for t, i in comb if t == "n"}
            v = delta_after(D, comp, rp, rn)
            if math.isfinite(v) and v <= 0:
                return k
    return None


def greedy_ssm(mats, cap=60):
    """k*_SSM over both primary sites: minimise 0.5 (delta_I0006 + delta_I0002)."""
    rem = {s: (set(), set()) for s in mats}
    order = []

    def val():
        return 0.5 * sum(delta_after(mats[s][0], mats[s][1], *rem[s]) for s in mats)
    d = val()
    while d > 0 and len(order) < cap:
        best = None
        for s, (D, comp) in mats.items():
            rp, rn = rem[s]
            for kind, n in (("p", D.shape[0]), ("n", D.shape[1])):
                for i in range(n):
                    if i in (rp if kind == "p" else rn):
                        continue
                    (rp if kind == "p" else rn).add(i)
                    v = val()
                    (rp if kind == "p" else rn).discard(i)
                    if math.isfinite(v) and (best is None or v < best[0]):
                        best = (v, s, kind, i)
        if best is None:
            break
        d, s, kind, i = best
        (rem[s][0] if kind == "p" else rem[s][1]).add(i)
        order.append((s, kind, int(i)))
    return {"k": len(order) if d <= 0 else None, "delta_ssm_end": d, "capped": d > 0,
            "by_site": {s: sum(1 for o in order if o[0] == s) for s in mats}}


def site_delta_boot(spa, y, x, f, age, idx_site, draws, site_name, removed=()):
    """Per-site delta auroc_age (x - f) over the shared draws, removed world rows dropped from each draw."""
    rmv = np.asarray(sorted(removed), int)
    out = np.full(len(draws), np.nan)
    for b, pick in enumerate(draws):
        q = pick[site_name]
        if rmv.size:
            q = q[~np.isin(q, rmv)]
        if q.size == 0 or y[q].min() == y[q].max():
            continue
        out[b] = spa.age_auc(y[q], x[q], age[q]) - spa.age_auc(y[q], f[q], age[q])
    return out


# ------------------------------------------------------------------ A3 Spearman + Holm
def rankdata(v):
    v = np.asarray(v, np.float64)
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    sv = v[o]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    cc, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        cc = 1.0 + aa / cc if abs(cc) > 1e-300 else 1e300
        h *= d * cc
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        cc = 1.0 + aa / cc if abs(cc) > 1e-300 else 1e300
        de = d * cc
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def spearman(x, y):
    """rho (average ranks) and the asymptotic two-sided p (t with n-2 df), = scipy.stats.spearmanr."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None, None, n
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    df = n - 2
    if abs(rho) >= 1:
        return rho, 0.0, n
    t = rho * math.sqrt(df / (1 - rho * rho))
    p = betainc(df / 2.0, 0.5, df / (df + t * t))
    return rho, float(p), n


def holm(pvals):
    """Holm step-down adjusted p (None passes through)."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    out = [None] * len(pvals)
    m = len(idx)
    run = 0.0
    for r, i in enumerate(sorted(idx, key=lambda k: pvals[k])):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        out[i] = run
    return out


# ------------------------------------------------------------------ B1 two-way decomposition
def decompose(Y):
    """Y [enc, head] -> mu, alpha (enc), beta (head), gamma (residual); sum-to-zero."""
    Y = np.asarray(Y, np.float64)
    mu = Y.mean()
    a = Y.mean(1) - mu
    b = Y.mean(0) - mu
    g = Y - mu - a[:, None] - b[None, :]
    return mu, a, b, g


def impute(v):
    v = np.asarray(v, np.float64)
    return np.where(np.isfinite(v), v, 0.5)


def fuse2(a, b):
    """0.5*imp(a)+0.5*imp(b) (= 0199c MAIN / 0189c FUSE_FB)."""
    return 0.5 * impute(a) + 0.5 * impute(b)


def heldout_rank(v, site):
    """TRANSDUCTIVE sensitivity: within-fold percentile rank of already-computed held-out scores."""
    out = np.full(len(v), np.nan)
    for f in c.FOLDS:
        te = site == f
        x = impute(v[te])
        out[te] = (rankdata(x) - 0.5) / len(x)
    return out


def choose_k2(delta_ssm_k2_minus_k1, ci_low80_dS0001_k2_minus_k1):
    """DESIGN sec 6 (iii): choose K2 iff deltaSSM(K2-K1) >= -0.01 AND CI_low80(deltaS0001(K2-K1)) > 0; else K1."""
    d = delta_ssm_k2_minus_k1
    lo = ci_low80_dS0001_k2_minus_k1
    ok = d is not None and lo is not None and math.isfinite(d) and math.isfinite(lo)
    pick_k2 = bool(ok and d >= -0.01 and lo > 0)
    return {"chosen": "K2" if pick_k2 else "K1", "pick_k2": pick_k2,
            "rule": "K2 iff delta_ssm(K2-K1) >= -0.01 AND ci_low80(delta_S0001(K2-K1)) > 0; else K1",
            "delta_ssm_K2_minus_K1": d, "ci_low80_dS0001_K2_minus_K1": lo}
