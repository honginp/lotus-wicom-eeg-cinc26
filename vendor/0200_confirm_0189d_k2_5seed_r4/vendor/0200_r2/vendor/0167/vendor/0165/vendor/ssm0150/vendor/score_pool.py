"""Pooled Matcha LOSO scoring (rnd, Oct 15). Runs on rtx4090 only; record-level data never leaves.
Join/metric follow score_fold.py: inner 1:1 join on SiteID,BDSPPatientID,SessionID; lotus_metric.auroc_age(gap=2).
Outputs results/pooled.json (aggregates only).
Usage: python score_pool.py [--root /media/user/d/HONGYI/matcha_loso] [--n-boot 2000] [--seed 0]
"""
import argparse, inspect, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

SITES = ("S0001", "I0006", "I0002")
KEY = ["SiteID", "BDSPPatientID", "SessionID"]
LABELS = "/media/user/d/HONGYI/DATASET/cinc_small_training/demographics.csv"
sys.path.insert(0, "/home/user/Hongyi/lotus-analyst26/scripts")
import lotus_metric  # noqa: E402

def parse_bool(s):
    v = s.astype(str).str.strip().str.lower()
    out = v.map({"true": 1, "1": 1, "1.0": 1, "false": 0, "0": 0, "0.0": 0})
    if out.isna().any(): raise SystemExit(f"unparsed Cognitive_Impairment values: {sorted(v[out.isna()].unique())[:10]}")
    return out.astype(int).to_numpy()

def age_auc(y, p, age):
    # same call as score_fold.py; signature printed on failure so Head can fix the one line
    try: return float(lotus_metric.auroc_age(y, p, age, gap=2))
    except TypeError as e:
        raise SystemExit(f"auroc_age signature mismatch: {inspect.signature(lotus_metric.auroc_age)} ({e}); copy the call from score_fold.py")

def load(root):
    lab = pd.read_csv(LABELS, dtype={k: str for k in KEY})[KEY + ["Cognitive_Impairment", "Age"]]
    parts = []
    for s in SITES:
        f = root / "folds" / s / "outputs" / "demographics.csv"
        pr = pd.read_csv(f, dtype={k: str for k in KEY})[KEY + ["Cognitive_Impairment_Probability"]]
        m = pr.merge(lab, on=KEY, how="inner", validate="one_to_one")
        if len(m) != len(pr): print(f"WARN {s}: {len(pr)} preds, {len(m)} joined")
        m["fold"] = s; parts.append(m)
    d = pd.concat(parts, ignore_index=True)
    return d["fold"].to_numpy(), parse_bool(d["Cognitive_Impairment"]), d["Cognitive_Impairment_Probability"].to_numpy(float), d["Age"].to_numpy(float)

def stats(fold, y, p, age):
    per = {s: roc_auc_score(y[fold == s], p[fold == s]) for s in SITES}
    return {"auroc_pooled": float(roc_auc_score(y, p)), "auroc_site_mean": float(np.mean(list(per.values()))),
            "age_gap2_pooled": age_auc(y, p, age), **{f"auroc_{s}": float(v) for s, v in per.items()}}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, default=Path("/media/user/d/HONGYI/matcha_loso"))
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    fold, y, p, age = load(a.root)
    point = stats(fold, y, p, age)
    rng = np.random.default_rng(a.seed); idx = {s: np.flatnonzero(fold == s) for s in SITES}; boots = []
    for _ in range(a.n_boot):  # bootstrap stratified by site
        b = np.concatenate([rng.choice(i, i.size, replace=True) for i in idx.values()])
        if any(len(set(y[b][fold[b] == s])) < 2 for s in SITES): continue
        boots.append(stats(fold[b], y[b], p[b], age[b]))
    ci = {k: [float(np.percentile([x[k] for x in boots], 2.5)), float(np.percentile([x[k] for x in boots], 97.5))] for k in point}
    out = {"n": int(y.size), "n_pos": int(y.sum()), "per_site_n": {s: [int(idx[s].size), int(y[idx[s]].sum())] for s in SITES},
           "point": point, "ci95": ci, "n_boot_used": len(boots), "seed": a.seed,
           "decision_rule": "Paper B go if ci95 lower bound of auroc_pooled > 0.55 (Hongi decides)",
           "paper_b_rule_met": ci["auroc_pooled"][0] > 0.55}
    (a.root / "results").mkdir(exist_ok=True)
    (a.root / "results" / "pooled.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))

if __name__ == "__main__": main()
