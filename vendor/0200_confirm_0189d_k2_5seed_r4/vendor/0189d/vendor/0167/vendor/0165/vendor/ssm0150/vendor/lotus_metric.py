"""Exact, fast implementation of the official CinC 2026 ranking metric.

The organizer's `evaluate_model.compute_auroc_age` is an O(n_pos * n_neg) Python
double loop. It is the ground truth, but it is too slow to sit inside a
cross-validation loop, and too slow to bootstrap. This module provides a
mathematically identical vectorized version plus the uncertainty tooling the
promotion gates need.

The single most important property of the metric, and the thing every model
decision in this program should be derived from:

    compute_auroc_age(labels, predictions, ages, gap=2)

only compares (positive, negative) pairs whose ages differ by **at most 2 years**.
Age therefore contributes almost nothing. Calibration contributes nothing. Only
the local, age-matched ordering of scores matters.

**`gap` is 2, not 0.** The function signature in `evaluate_model.py` defaults to
`gap=0`, but the scoring harness never uses that default -- `evaluate_model.py`
line 273 calls it with `gap=2`. Reading the signature instead of the call site
produces a metric that is stricter than the real one and a different set of
comparable pairs. `GAP` below is the authority for this program; do not pass 0.

Consequences that are easy to miss:

  * A model trained with plain log-loss optimizes a global ranking. The metric
    scores a stratified ranking. Those are different objectives.
  * Averaging raw probabilities across experts is not a neutral operation. If two
    experts have different age-dependence, their average can rank same-age pairs
    worse than either expert alone, while looking better on plain AUROC.
  * Any feature whose signal is "this patient is old" is scored to exactly zero.

Reference: `evaluate_model.compute_auroc_age` (organizer-owned, do not edit).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "GAP",
    "auroc_age",
    "auroc_age_by_group",
    "within_age_rank",
    "bootstrap_delta",
    "verify_against_reference",
]

#: The gap the official harness actually scores with (evaluate_model.py:273).
GAP = 2


def _group_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[float, float]:
    """Concordant-pair count and pair count for one age stratum.

    Ties count 0.5, matching the reference implementation. Computed through the
    Mann-Whitney U midrank identity rather than an explicit pair loop.
    """
    n_pos = pos_scores.size
    n_neg = neg_scores.size
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0

    combined = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(combined.size, dtype=np.float64)
    ranks[order] = np.arange(1, combined.size + 1, dtype=np.float64)

    # Midranks for ties, so that an exact score tie contributes 0.5 per pair.
    sorted_vals = combined[order]
    start = 0
    for stop in range(1, combined.size + 1):
        if stop == combined.size or sorted_vals[stop] != sorted_vals[start]:
            if stop - start > 1:
                ranks[order[start:stop]] = ranks[order[start:stop]].mean()
            start = stop

    u = ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u), float(n_pos * n_neg)


def auroc_age(labels, predictions, ages, gap: int = GAP) -> float:
    """Age-conditioned AUROC, identical to the organizer's implementation.

    Records with non-finite age are excluded, because `abs(nan - x) <= gap` is
    False in the reference loop.

    Returns NaN when no comparable pair exists, rather than raising, so that a
    degenerate fold does not abort a sweep.
    """
    labels = np.asarray(labels).astype(np.int64)
    predictions = np.asarray(predictions, dtype=np.float64)
    ages = np.asarray(ages, dtype=np.float64)

    finite = np.isfinite(ages)
    labels, predictions, ages = labels[finite], predictions[finite], ages[finite]

    if gap == 0:
        numer = denom = 0.0
        for age in np.unique(ages):
            m = ages == age
            y, s = labels[m], predictions[m]
            n, d = _group_auc(s[y == 1], s[y == 0])
            numer += n
            denom += d
        return numer / denom if denom > 0 else float("nan")

    # gap > 0: pairs are formed across a window, so strata overlap and the
    # midrank shortcut no longer applies. Used only for sensitivity checks.
    pos = predictions[labels == 1]
    pos_age = ages[labels == 1]
    neg = predictions[labels == 0]
    neg_age = ages[labels == 0]
    comparable = np.abs(pos_age[:, None] - neg_age[None, :]) <= gap
    if not comparable.any():
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0))
    return float(wins[comparable].sum() / comparable.sum())


def auroc_age_by_group(labels, predictions, ages, groups, gap: int = GAP) -> dict[str, float]:
    """Per-site (or per-any-group) age-conditioned AUROC plus the pooled value.

    Pooled is computed over all records at once, not as a mean of the per-group
    values. The promotion gates in the blueprint read `pooled` for the headline
    number and the per-group values for the stability requirement.
    """
    groups = np.asarray(groups)
    out = {str(g): auroc_age(np.asarray(labels)[groups == g],
                             np.asarray(predictions)[groups == g],
                             np.asarray(ages)[groups == g], gap=gap)
           for g in np.unique(groups)}
    out["pooled"] = auroc_age(labels, predictions, ages, gap=gap)
    return out


def within_age_rank(predictions, ages) -> np.ndarray:
    """Map scores to within-age-stratum percentile ranks in [0, 1].

    This is the correct pre-ensemble normalization for this metric. Raw
    probabilities from different experts live on different scales *and* carry
    different amounts of age signal; averaging them mixes the age component back
    in. Ranking inside each age stratum first removes the age component from
    every expert before they are combined, so the fusion only ever trades
    within-age ordering, which is the only thing being scored.

    Ages that are non-finite or that form a singleton stratum fall back to 0.5.
    """
    predictions = np.asarray(predictions, dtype=np.float64)
    ages = np.asarray(ages, dtype=np.float64)
    out = np.full(predictions.shape, 0.5, dtype=np.float64)

    for age in np.unique(ages[np.isfinite(ages)]):
        m = ages == age
        n = int(m.sum())
        if n < 2:
            continue
        s = predictions[m]
        order = np.argsort(s, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        # Midranks so tied scores stay tied after normalization.
        sorted_vals = s[order]
        start = 0
        for stop in range(1, n + 1):
            if stop == n or sorted_vals[stop] != sorted_vals[start]:
                if stop - start > 1:
                    ranks[order[start:stop]] = ranks[order[start:stop]].mean()
                start = stop
        out[m] = (ranks - 0.5) / n
    return out


def bootstrap_delta(labels, pred_a, pred_b, ages, sites,
                    n_boot: int = 2000, seed: int = 56, gap: int = GAP) -> dict:
    """Site-stratified bootstrap of `auroc_age(a) - auroc_age(b)`.

    The promotion gate in the blueprint requires the lower bound of this
    interval to be strictly above zero before a candidate may consume a slot.
    Resampling is stratified by site because the site sizes are wildly unequal
    (857 / 192 / 54) and an unstratified bootstrap would frequently drop I0002
    entirely.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)
    ages = np.asarray(ages, dtype=np.float64)
    sites = np.asarray(sites)

    site_idx = [np.flatnonzero(sites == s) for s in np.unique(sites)]
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = np.concatenate([rng.choice(idx, size=idx.size, replace=True)
                               for idx in site_idx])
        da = auroc_age(labels[pick], pred_a[pick], ages[pick], gap=gap)
        db = auroc_age(labels[pick], pred_b[pick], ages[pick], gap=gap)
        deltas[b] = da - db

    deltas = deltas[np.isfinite(deltas)]
    point = (auroc_age(labels, pred_a, ages, gap=gap)
             - auroc_age(labels, pred_b, ages, gap=gap))
    return {
        "delta_point": float(point),
        "delta_mean": float(deltas.mean()),
        "ci_lower_95": float(np.percentile(deltas, 2.5)),
        "ci_upper_95": float(np.percentile(deltas, 97.5)),
        "prob_positive": float((deltas > 0).mean()),
        "n_boot_effective": int(deltas.size),
    }


def verify_against_reference(n: int = 300, seed: int = 56) -> None:
    """Assert bit-level agreement with the organizer's reference loop.

    Run this once in any environment before trusting a sweep. It deliberately
    includes exact score ties and non-finite ages, which are the two cases where
    a hand-rolled fast metric usually diverges from the reference.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evaluate_model import compute_auroc_age  # organizer-owned reference

    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.076).astype(int)
    if labels.sum() == 0:
        labels[:5] = 1
    ages = rng.integers(50, 89, size=n).astype(float)
    ages[rng.random(n) < 0.02] = np.nan
    # Coarse quantization forces exact ties, exercising the midrank path.
    preds = np.round(rng.random(n), 2)

    finite = np.isfinite(ages)
    for gap in (0, 1, GAP, 5):
        expected = compute_auroc_age(labels[finite].tolist(),
                                     preds[finite].tolist(),
                                     ages[finite].tolist(), gap=gap)
        got = auroc_age(labels, preds, ages, gap=gap)
        assert abs(expected - got) < 1e-12, f"gap={gap} mismatch: {expected} vs {got}"
    official = auroc_age(labels, preds, ages, gap=GAP)
    print(f"lotus_metric OK  (gap 0/1/{GAP}/5 all match reference; "
          f"official gap={GAP} -> {official:.12f})")


if __name__ == "__main__":
    verify_against_reference()
