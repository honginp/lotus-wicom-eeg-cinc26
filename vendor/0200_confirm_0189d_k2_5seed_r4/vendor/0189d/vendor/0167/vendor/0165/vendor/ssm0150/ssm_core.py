"""0150 SSM re-score core (CPU-only). LOCKED gate: SSM = mean(auroc_age I0006, I0002).

Hongi t103u / DESIGN_REOPEN_SMALLSITE_MEAN_LOCKED_2026-10-29.rnd.md (md5 7bae98d8...).
Bootstrap: same within-site paired draws as ci_eval / core0149 (n_boot=2000, seed=20261021).
No night IDs in aggregate outputs. No GPU. No retrain.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"

VERSION = "0150_ssm_rescore_r1 1.0.0"
EXP = "0150_ssm_rescore_r1"
GATE_NOTE = "DESIGN_REOPEN_SMALLSITE_MEAN_LOCKED_2026-10-29.rnd.md"
GATE_MD5 = "7bae98d847fd5037b31610dfb4388586"
INVENTORY_MD5 = "f3bfa22e"  # prefix; full checked in pins

# --- locked metric pins (ci_eval / PROTOCOL) ---
SCORE_POOL_MD5 = "6776db45399664729c1dd06cf77b4568"
LOTUS_MD5 = "92de55dcc4ece51e7b8b64e07dea44c1"
CI_EVAL_MD5 = "6468699f321adbff3908b2301317e6f7"

SITES = ("S0001", "I0006", "I0002")
PRIMARY_SITES = ("I0006", "I0002")  # equal-weight SSM; S0001 excluded from primary
REPORT_ONLY_SITES = ("S0001",)
N_BOOT = 2000
BOOT_SEED = 20261021

# Expected server paths (Head stages; placeholders match inventory)
DEFAULT_ROOT = "/media/user/d/HONGYI/0150_ssl_siren_r2"
DEFAULT_BLEND = f"{DEFAULT_ROOT}/work/blend/blend_0150.npz"
DEFAULT_BLEND_MD5 = "0e37828edc233d010bdd56a252eda54e"
DEFAULT_A1_OOF = "/media/user/d/HONGYI/0148_lotus_v1/work/run_a1/preds/A1/oof_1051.npz"
DEFAULT_A1_OOF_MD5 = "9e55fbd766f48fa7cd8a173386e03c95"
DEFAULT_SPLIT = "/media/user/d/HONGYI/splits/main_loso_v1.json"
DEFAULT_SPLIT_MD5 = "f3e59ce870f1340759bc3ec675f27c40"
DEFAULT_SCORE_POOL = "/media/user/d/HONGYI/matcha_loso/score_pool.py"
K_BLEND_KEY = "rF__bours"  # locked K arm
K_ARM_NAME = "K"
A1_ARM_NAME = "A1"

# Optional blend keys that are CPU-computable from the same NPZ (no GPU)
OPTIONAL_BLEND_ARMS = (
    ("K", "rF__bours"),
    ("F-blend", "rF__fb"),
    ("O1", "O1"),
    ("B-ours", "rB__bours"),  # may have NaNs where replaced; handled below
)


def md5_file(path: Path | str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def refuse(msg: str, rc: int = 2) -> None:
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def selftest_mode() -> bool:
    return os.environ.get("LOTUS_0150_SSM_SELFTEST") == "1"


# ------------------------------------------------------------------ metric loader
class _AgeAucAdapter:
    """Minimal score_pool-compatible surface for age_auc only."""

    def __init__(self, age_auc_fn: Callable, meta: dict[str, Any]):
        self._fn = age_auc_fn
        self.meta = meta
        self.lotus_metric = None

    def age_auc(self, y, p, age) -> float:
        return float(self._fn(y, p, age))


def load_age_auc(score_pool_path: str | None = None, prefer_vendor: bool = False) -> _AgeAucAdapter:
    """Load audited score_pool.age_auc when possible; else vendor lotus_metric (selftest/box)."""
    prefer_vendor = prefer_vendor or selftest_mode()
    if not prefer_vendor and score_pool_path:
        p = Path(score_pool_path)
        if not p.is_file():
            refuse(f"score_pool not found: {p}")
        got = md5_file(p)
        if got != SCORE_POOL_MD5:
            refuse(f"score_pool.py md5 {got[:8]}... != audited {SCORE_POOL_MD5[:8]}...")
        # Ensure lotus_metric is importable: prefer server scripts dir, fall back to vendor.
        server_scripts = "/home/user/Hongyi/lotus-analyst26/scripts"
        if Path(server_scripts, "lotus_metric.py").is_file():
            sys.path.insert(0, server_scripts)
        else:
            sys.path.insert(0, str(VENDOR))
        import importlib.util
        spec = importlib.util.spec_from_file_location("score_pool_audited_ssm", p)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            refuse(f"cannot import score_pool ({type(e).__name__}: {e})")
        if not hasattr(mod, "age_auc"):
            refuse("score_pool.py has no age_auc")
        lm_path = Path(mod.lotus_metric.__file__).resolve()
        lm = md5_file(lm_path)
        if lm != LOTUS_MD5:
            refuse(f"lotus_metric.py md5 {lm[:8]}... != {LOTUS_MD5[:8]}...")
        adapter = _AgeAucAdapter(mod.age_auc, {"score_pool_py": got, "lotus_metric_py": lm,
                                                 "source": str(p)})
        adapter.lotus_metric = mod.lotus_metric
        return adapter

    # Vendor path (selftest / box without server lotus)
    lm_path = VENDOR / "lotus_metric.py"
    if md5_file(lm_path) != LOTUS_MD5:
        refuse(f"vendor lotus_metric.md5 drift")
    sys.path.insert(0, str(VENDOR))
    import lotus_metric as lm_mod  # noqa: E402

    def _aa(y, p, age):
        return float(lm_mod.auroc_age(y, p, age, gap=2))

    adapter = _AgeAucAdapter(_aa, {"score_pool_py": None, "lotus_metric_py": LOTUS_MD5,
                                   "source": "vendor/lotus_metric.py"})
    adapter.lotus_metric = lm_mod
    return adapter


# ------------------------------------------------------------------ SSM formula
def ssm_from_site_aurocs(auroc_by_site: dict[str, float]) -> float:
    """LOCKED: equal-weight mean of I0006 and I0002 only. S0001 must not enter."""
    a6 = float(auroc_by_site["I0006"])
    a2 = float(auroc_by_site["I0002"])
    if not (math.isfinite(a6) and math.isfinite(a2)):
        return float("nan")
    return 0.5 * (a6 + a2)


def primary_pass(delta_ssm: float | None, ci_low: float | None) -> bool:
    """Win primary if Δ_SSM > 0 and CI_low(Δ_SSM) > 0."""
    if delta_ssm is None or ci_low is None:
        return False
    return bool(delta_ssm > 0 and ci_low > 0)


def outcome_category(delta_ssm: float | None, ci_low: float | None, ci_high: float | None) -> str:
    """Inherit ci_eval-style precedence applied to Δ_SSM (no S0001∧I0006 direction rule)."""
    if delta_ssm is None or ci_low is None or ci_high is None:
        return "inconclusive"
    if ci_low > 0 and delta_ssm > 0:
        return "win"
    if ci_high < 0:
        return "lose"
    if ci_low > -0.02:
        return "not-worse"
    return "inconclusive"


# ------------------------------------------------------------------ bootstrap (ci_eval-identical draws)
def boot_draws(site: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> list[dict[str, np.ndarray]]:
    """Exactly ci_eval.paired_eval / core0149.boot_draws: default_rng(seed); per b, per site in SITES order."""
    site = np.asarray(site).astype(str)
    rng = np.random.default_rng(seed)
    idx = {s: np.flatnonzero(site == s) for s in SITES}
    for s in SITES:
        if idx[s].size == 0:
            refuse(f"site {s} has zero nights for bootstrap")
    draws = []
    for _ in range(n_boot):
        draws.append({s: rng.choice(idx[s], size=idx[s].size, replace=True) for s in SITES})
    return draws


def _ci(v) -> tuple[list[float | None], int]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [None, None], 0
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], int(v.size)


def arm_ssm_boot(sp: _AgeAucAdapter, y, score, age, site, draws) -> dict[str, Any]:
    """Per-site auroc_age + SSM point and bootstrap (mean of I0006+I0002 per draw)."""
    aa = sp.age_auc
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    age = np.asarray(age, float)
    site = np.asarray(site).astype(str)
    pt_site = {}
    for s in SITES:
        m = site == s
        pt_site[s] = aa(y[m], score[m], age[m])
    pt_ssm = ssm_from_site_aurocs(pt_site)
    pt_pooled = aa(y, score, age)
    B = len(draws)
    bo_site = {s: np.full(B, np.nan) for s in SITES}
    bo_ssm = np.full(B, np.nan)
    bo_pooled = np.full(B, np.nan)
    for b, pick in enumerate(draws):
        allp = np.concatenate([pick[s] for s in SITES])
        bo_pooled[b] = aa(y[allp], score[allp], age[allp])
        site_vals = {}
        ok_primary = True
        for s in SITES:
            q = pick[s]
            if y[q].min() == y[q].max():
                if s in PRIMARY_SITES:
                    ok_primary = False
                continue
            bo_site[s][b] = aa(y[q], score[q], age[q])
            site_vals[s] = bo_site[s][b]
        if ok_primary and all(s in site_vals and math.isfinite(site_vals[s]) for s in PRIMARY_SITES):
            bo_ssm[b] = ssm_from_site_aurocs(site_vals)
    return {
        "point_auroc_age": {**pt_site, "pooled": pt_pooled},
        "point_ssm": pt_ssm,
        "boot_site": bo_site,
        "boot_ssm": bo_ssm,
        "boot_pooled": bo_pooled,
    }


def paired_ssm(ba: dict, bb: dict, na: str, nb: str) -> dict[str, Any]:
    """Δ_SSM = SSM(na) − SSM(nb) with paired bootstrap CI-on-mean."""
    d_point = ba["point_ssm"] - bb["point_ssm"]
    if not (math.isfinite(ba["point_ssm"]) and math.isfinite(bb["point_ssm"])):
        d_point = None
    dd = ba["boot_ssm"] - bb["boot_ssm"]
    cd, nD = _ci(dd)
    ca, nA = _ci(ba["boot_ssm"])
    cb, nB = _ci(bb["boot_ssm"])
    lo, hi = cd
    cat = outcome_category(d_point, lo, hi)
    passed = primary_pass(d_point, lo)
    # per-site deltas (report-only context)
    site_delta = {}
    for s in SITES:
        pa, pb = ba["point_auroc_age"][s], bb["point_auroc_age"][s]
        d = pa - pb if math.isfinite(pa) and math.isfinite(pb) else None
        cds, nS = _ci(ba["boot_site"][s] - bb["boot_site"][s])
        site_delta[s] = {"point": d, "ci95": cds, "n_boot_used": nS,
                         "role": "primary_component" if s in PRIMARY_SITES else "report_only"}
    return {
        "arm": na,
        "comparator": nb,
        "ssm": {"point": ba["point_ssm"], "ci95": ca, "n_boot_used": nA},
        "comparator_ssm": {"point": bb["point_ssm"], "ci95": cb, "n_boot_used": nB},
        "delta_ssm": {"point": d_point, "ci95": cd, "n_boot_used": nD,
                      "ci_low": lo, "ci_high": hi},
        "primary_pass": passed,
        "outcome": cat,
        "per_site_delta": site_delta,
        "rule": "win: Δ_SSM>0 AND CI_low(Δ_SSM)>0; lose: CI_high<0; not-worse: CI_low>-0.02; else inconclusive",
    }


# ------------------------------------------------------------------ I/O helpers
def load_blend_and_a1(blend_path: str, a1_path: str, blend_md5: str | None = None,
                      a1_md5: str | None = None) -> dict[str, Any]:
    """Align blend + A1 OOF on night order from blend; return y/age/site + score dict (aggregates path)."""
    bp, ap = Path(blend_path), Path(a1_path)
    if not bp.is_file():
        refuse(f"blend not found: {bp}")
    if not ap.is_file():
        refuse(f"A1 OOF not found: {ap}")
    bm, am = md5_file(bp), md5_file(ap)
    if blend_md5 and bm != blend_md5:
        refuse(f"blend md5 {bm} != expected {blend_md5}")
    if a1_md5 and am != a1_md5:
        refuse(f"A1 OOF md5 {am} != expected {a1_md5}")
    zb = np.load(bp, allow_pickle=False)
    za = np.load(ap, allow_pickle=False)
    for need in ("night_ids", "site", K_BLEND_KEY):
        if need not in zb.files:
            refuse(f"blend missing key {need}")
    for need in ("night_ids", "p_ci", "y", "age", "site"):
        if need not in za.files:
            refuse(f"A1 OOF missing key {need}")
    order = [str(x) for x in zb["night_ids"].tolist()]
    ia = {str(n): i for i, n in enumerate(za["night_ids"].tolist())}
    miss = [n for n in order if n not in ia]
    if miss:
        refuse(f"A1 OOF missing {len(miss)} blend nights (aggregates: count only)")
    idx = [ia[n] for n in order]
    y = np.asarray(za["y"], int)[idx]
    age = np.asarray(za["age"], float)[idx]
    site = np.asarray(za["site"]).astype(str)[idx]
    site_b = np.asarray(zb["site"]).astype(str)
    if not np.array_equal(site, site_b):
        refuse("blend site column != A1-aligned site")
    scores: dict[str, np.ndarray] = {
        A1_ARM_NAME: np.asarray(za["p_ci"], float)[idx],
        K_ARM_NAME: np.asarray(zb[K_BLEND_KEY], float),
    }
    # optional CPU-cheap arms from same blend
    for name, key in OPTIONAL_BLEND_ARMS:
        if name in scores:
            continue
        if key not in zb.files:
            continue
        arr = np.asarray(zb[key], float)
        if key.startswith("rB__"):
            # branch-alone: NaN (unusable) -> 0.5 neutral, same as run_0150 score
            arr = np.where(np.isfinite(arr), arr, 0.5)
        if not np.isfinite(arr).all():
            continue
        scores[name] = arr
    for a, v in scores.items():
        if not np.isfinite(v).all():
            refuse(f"arm {a}: nonfinite scores")
    # night IDs stay in memory only; never written to aggregate JSON
    return {
        "y": y, "age": age, "site": site, "scores": scores,
        "n_nights": int(y.size),
        "pos_by_site": {s: int(y[site == s].sum()) for s in SITES},
        "n_by_site": {s: int((site == s).sum()) for s in SITES},
        "blend_md5": bm, "a1_oof_md5": am,
        "blend_keys_used": {name: (K_BLEND_KEY if name == K_ARM_NAME else
                                   next((k for n, k in OPTIONAL_BLEND_ARMS if n == name), "p_ci"))
                            for name in scores},
    }


def score_arms(sp: _AgeAucAdapter, payload: dict[str, Any],
               n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Score all arms on SSM; Δ vs A1 and vs best baseline among scored arms; emit table."""
    y, age, site = payload["y"], payload["age"], payload["site"]
    scores = payload["scores"]
    draws = boot_draws(site, n_boot=n_boot, seed=seed)
    boots = {a: arm_ssm_boot(sp, y, sc, age, site, draws) for a, sc in scores.items()}

    # pin-2: table & sort by primary SSM; comparator = highest existing among baselines
    # For thin 0150: baselines = A1 at minimum; other blend arms are candidates too.
    table = []
    for a, b in boots.items():
        row = {
            "arm": a,
            "ssm": b["point_ssm"],
            "auroc_I0006": b["point_auroc_age"]["I0006"],
            "auroc_I0002": b["point_auroc_age"]["I0002"],
            "auroc_S0001": b["point_auroc_age"]["S0001"],  # report-only
            "auroc_pooled": b["point_auroc_age"]["pooled"],
            "within_site": {s: b["point_auroc_age"][s] for s in SITES},  # report-only
            "is_baseline_candidate": a == A1_ARM_NAME or a in ("O1", "F-blend", "B-ours"),
        }
        ssm_ci, nU = _ci(b["boot_ssm"])
        row["ssm_ci95"] = ssm_ci
        row["ssm_n_boot_used"] = nU
        table.append(row)
    table.sort(key=lambda r: (-r["ssm"] if math.isfinite(r["ssm"]) else float("inf"), r["arm"]))

    # Comparator = highest SSM among baseline candidates that are not the challenge arm K.
    # Pin-2: highest existing among Lotus/Matcha/SIREN/A1/other — for this thin package,
    # scored baselines on disk from same preds = A1 (+ optional O1/F-blend/B-ours if present).
    baseline_names = [r["arm"] for r in table if r["arm"] != K_ARM_NAME]
    if A1_ARM_NAME not in scores:
        refuse("A1 arm required for comparator")
    # Prefer max SSM among non-K arms as "best_on_disk"; also always emit vs A1.
    best_name = max(baseline_names, key=lambda a: boots[a]["point_ssm"])
    contrasts = {}
    if K_ARM_NAME in boots:
        contrasts["K_minus_A1"] = paired_ssm(boots[K_ARM_NAME], boots[A1_ARM_NAME], K_ARM_NAME, A1_ARM_NAME)
        contrasts["K_minus_best_baseline"] = paired_ssm(
            boots[K_ARM_NAME], boots[best_name], K_ARM_NAME, best_name)
        contrasts["K_minus_best_baseline"]["best_baseline_arm"] = best_name

    # Attach Δ vs best and vs A1 onto table rows
    for row in table:
        a = row["arm"]
        if a == A1_ARM_NAME:
            row["delta_ssm_vs_A1"] = 0.0
            row["delta_ssm_vs_best"] = boots[a]["point_ssm"] - boots[best_name]["point_ssm"]
            row["primary_pass_vs_A1"] = False
            row["primary_pass_vs_best"] = False
            continue
        vs_a1 = paired_ssm(boots[a], boots[A1_ARM_NAME], a, A1_ARM_NAME)
        vs_best = paired_ssm(boots[a], boots[best_name], a, best_name)
        row["delta_ssm_vs_A1"] = vs_a1["delta_ssm"]["point"]
        row["ci_low_vs_A1"] = vs_a1["delta_ssm"]["ci_low"]
        row["ci_high_vs_A1"] = vs_a1["delta_ssm"]["ci_high"]
        row["primary_pass_vs_A1"] = vs_a1["primary_pass"]
        row["outcome_vs_A1"] = vs_a1["outcome"]
        row["delta_ssm_vs_best"] = vs_best["delta_ssm"]["point"]
        row["ci_low_vs_best"] = vs_best["delta_ssm"]["ci_low"]
        row["ci_high_vs_best"] = vs_best["delta_ssm"]["ci_high"]
        row["primary_pass_vs_best"] = vs_best["primary_pass"]
        row["outcome_vs_best"] = vs_best["outcome"]
        if a == K_ARM_NAME:
            contrasts.setdefault("per_arm", {})[a] = {"vs_A1": vs_a1, "vs_best": vs_best}

    return {
        "table_sorted_by_ssm": table,
        "best_baseline_arm": best_name,
        "best_baseline_ssm": boots[best_name]["point_ssm"],
        "contrasts": contrasts,
        "bootstrap": {
            "n_boot": n_boot,
            "seed": seed,
            "scheme": "nights resampled within site (site-stratified), same draws for every arm; "
                      "SSM_b = 0.5*(auroc_I0006_b + auroc_I0002_b); paired Δ_SSM from same draws",
            "primary_sites": list(PRIMARY_SITES),
            "report_only_sites": list(REPORT_ONLY_SITES),
            "S0001_in_primary": False,
        },
    }


def strip_night_ids(obj: Any) -> None:
    """Refuse if any night-id-like keys sneak into aggregates (defense in depth)."""
    forbidden = {"night_ids", "night_id", "BidsFolder", "SessionID", "BDSPPatientID"}
    if isinstance(obj, dict):
        bad = forbidden & set(obj.keys())
        if bad:
            refuse(f"aggregate JSON must not contain {sorted(bad)}")
        for v in obj.values():
            strip_night_ids(v)
    elif isinstance(obj, list):
        for v in obj:
            strip_night_ids(v)


def write_json_new(path: Path | str, payload: dict) -> str:
    path = Path(path)
    if path.exists():
        refuse(f"refuse overwrite existing {path}")
    strip_night_ids(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    path.write_text(text)
    return md5_file(path)


def markdown_table(result: dict[str, Any]) -> str:
    rows = result["table_sorted_by_ssm"]
    best = result["best_baseline_arm"]
    lines = [
        f"# 0150 SSM re-score (aggregates)",
        "",
        f"Gate: SSM = 0.5*(auroc_age_I0006 + auroc_age_I0002); S0001 report-only. "
        f"Comparator best-on-disk = **{best}** (SSM={result['best_baseline_ssm']:.6f}).",
        "",
        "| arm | SSM | Δ_SSM vs A1 | CI_low | CI_high | pass vs A1 | "
        "Δ_SSM vs best | CI_low | pass vs best | I0006 | I0002 | S0001 (report) |",
        "|---|---:|---:|---:|---:|:---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for r in rows:
        def fmt(x):
            if x is None:
                return "—"
            if isinstance(x, float):
                return f"{x:.6f}"
            return str(x)
        lines.append(
            f"| {r['arm']} | {fmt(r['ssm'])} | {fmt(r.get('delta_ssm_vs_A1'))} | "
            f"{fmt(r.get('ci_low_vs_A1'))} | {fmt(r.get('ci_high_vs_A1'))} | "
            f"{'Y' if r.get('primary_pass_vs_A1') else 'n'} | "
            f"{fmt(r.get('delta_ssm_vs_best'))} | {fmt(r.get('ci_low_vs_best'))} | "
            f"{'Y' if r.get('primary_pass_vs_best') else 'n'} | "
            f"{fmt(r['auroc_I0006'])} | {fmt(r['auroc_I0002'])} | {fmt(r['auroc_S0001'])} |"
        )
    lines.append("")
    lines.append("Within-site auroc_age = per-site columns (report-only after primary). "
                 "No institution names. Bootstrap: n_boot=2000, seed=20261021, within-site paired.")
    return "\n".join(lines) + "\n"
