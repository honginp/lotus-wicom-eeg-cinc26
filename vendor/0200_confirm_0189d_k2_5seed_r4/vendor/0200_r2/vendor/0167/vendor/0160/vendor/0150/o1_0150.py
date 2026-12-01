"""0150 O1 inputs 1.0.0 (rnd 2026-10-27 UTC+8): the 0149 winner (O1) and its fit-set scores for the inductive rank rA.

0149 writes only test-site (OOF) predictions. The inductive percentile rank (DESIGN 3.5) needs O1's score distribution on
the fold's fit set, so this module RELOADS the 0149 checkpoints (write-once files of the 0149 unit run) and predicts the
fit-set rows; it never refits anything.
  v2      $WR/units/v2/ckpt/<fold>/seed<s>/: xgboost.(ubj|joblib), pooled_sleepfm.(ubj|joblib) (pairwise head: sigmoid of
          the float64 margin), lightgbm_member_<ps>.(lgb.txt|joblib), extratrees_member_<ps>.joblib; experts as
          core0149.fit_predict_unit_fold (Lotus feature variants, C5 flag drop, member mean), equal-four mix_rows, clip,
          seed mean. Fit set = train u val (as 0149 trained it).
  UPV-K8  $WR/units/upvk8/ckpt/<fold>/seed<s>/upvk8_mlp.pt (state_dict + imp/mu/sd) -> make_mlp(1038), sigmoid; seed
          mean. Fit set = train (the K8 training rows; val was its early-stopping list).
Reproduction gate: the reloaded models must reproduce the 0149 test-site OOF (p__v2 / p__UPVmK8) to <= 1e-9 per night,
else STOP (rc 5). STOP (rc 5) also if the 0149 select JSON / unit OOF is missing or the unit is not the winner.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core0150 as c50  # noqa: E402
import oofgate as og  # noqa: E402
import upvk8_0149 as k8  # noqa: E402

cc49 = c50.cc49
VERSION = "0150 o1 1.0.0"
REPRO_TOL = 1e-9
WINNER_UNIT = {"v2": ("v2", "p__v2"), "UPV-K8": ("upvk8", "p__UPVmK8")}
FEATURE_KEYS = ("ids", "sites", "labels", "ages", "tabular", "basstage_caisr", "basw_384", "caisr_sol_min",
                "caisr_reml_min", "schema")


def read_winner(select_json, select_md5, unit_oof, unit_oof_md5):
    """STOP gate on the 0149 outputs. -> (winner, unit, key, select dict, oof npz)."""
    import json
    if not select_json or not Path(select_json).is_file():
        og.refuse("0149 select-downstream JSON (0149_select_downstream.json) missing: 0149 has not finished; STOP", 5)
    if not unit_oof or not Path(unit_oof).is_file():
        og.refuse("0149 winner unit OOF (units/<winner>/preds/oof_1051.npz) missing; STOP", 5)
    if og.md5_file(select_json) != select_md5:
        og.refuse("0149 select JSON md5 != --o1-select-md5")
    if og.md5_file(unit_oof) != unit_oof_md5:
        og.refuse("0149 unit OOF md5 != --o1-unit-oof-md5")
    sel = json.loads(Path(select_json).read_text())
    winner = sel.get("winner_for_0150")
    if winner not in WINNER_UNIT:
        og.refuse(f"0149 select JSON winner_for_0150 = {winner!r} (expected v2 / UPV-K8); STOP", 5)
    if sel.get("stub_estimators") and not c50.selftest_mode():
        og.refuse("0149 select JSON was made with stub estimators; STOP", 5)
    unit, key = WINNER_UNIT[winner]
    z = np.load(unit_oof, allow_pickle=False)
    if str(z["unit"]) != unit or key not in z.files:
        og.refuse(f"--o1-unit-oof is not the {unit} unit OOF of the 0149 winner {winner}; STOP", 5)
    return winner, unit, key, sel, z


def load_features(path, md5):
    if not Path(path).is_file():
        og.refuse("--features-0149 not found")
    if og.md5_file(path) != md5:
        og.refuse("0149 features md5 != --features-0149-md5")
    z = np.load(path, allow_pickle=False)
    if set(FEATURE_KEYS) - set(z.files) or str(z["schema"]) != "0149_features_v1":
        og.refuse("0149 features lack keys / schema")
    F = {k: z[k] for k in FEATURE_KEYS}
    F["ids"] = np.asarray([str(x) for x in F["ids"].tolist()])
    F["index"] = {n: i for i, n in enumerate(F["ids"].tolist())}
    return F


def _rows(F, ids):
    miss = [i for i in ids if i not in F["index"]]
    if miss:
        og.refuse(f"{len(miss)} split nights missing from the 0149 features")
    return np.asarray([F["index"][i] for i in ids], int)


def _load_model(d: Path, stem: str):
    for ext in ("ubj", "lgb.txt", "joblib"):
        p = d / f"{stem}.{ext}"
        if p.is_file():
            if ext == "ubj":
                import xgboost as xgb
                b = xgb.Booster()
                b.load_model(str(p))
                return "ubj", b, p
            if ext == "lgb.txt":
                import lightgbm as lgb
                return "lgb", lgb.Booster(model_file=str(p)), p
            import joblib
            with open(p, "rb") as fh:
                return "joblib", joblib.load(fh), p
    og.refuse(f"0149 checkpoint {stem}.* missing in a seed dir; STOP", 5)


def _proba(kind, m, X, L, pairwise=False):
    if kind == "ubj":
        import xgboost as xgb
        d = xgb.DMatrix(np.asarray(X, np.float32), missing=np.nan)
        if pairwise:
            mg = np.asarray(m.predict(d, output_margin=True), np.float64)
            return np.clip(1.0 / (1.0 + np.exp(-mg)), 0.0, 1.0)
        return np.clip(np.asarray(m.predict(d), float), 0.0, 1.0)
    if kind == "lgb":
        return np.clip(np.asarray(m.predict(np.asarray(X, np.float32)), float), 0.0, 1.0)
    return L["positive_probability"](m, X)


def v2_predict(ckpt_seed_dir: Path, tab, rep, L) -> np.ndarray:
    spec = cc49.UNITS["v2"]
    TP = L["TREE_POLICY"]
    v = L["build_feature_variants"](np.asarray(tab, np.float32))
    rep = np.asarray(rep, np.float32)
    k, m, _ = _load_model(ckpt_seed_dir, "xgboost")
    cols = [_proba(k, m, v["V0_zero"], L)]
    k, m, _ = _load_model(ckpt_seed_dir, "pooled_sleepfm")
    cols.append(_proba(k, m, rep, L, pairwise=spec["head"] == "pairwise"))
    for alg in ("lightgbm", "extratrees"):
        mem = []
        for ps in cc49.POLICY_SITE_ORDER:
            var = cc49.variant_for(TP[alg][ps], spec["drop_flags"])
            k, m, _ = _load_model(ckpt_seed_dir, f"{alg}_member_{ps}")
            mem.append(_proba(k, m, v[var], L))
        cols.append(np.mean(np.stack(mem), axis=0))
    E = np.column_stack(cols)
    return np.clip(cc49.mix_rows(E, cc49.FALLBACK_WEIGHTS), 0.0, 1.0)


def k8_predict(pt: Path, X) -> np.ndarray:
    import torch
    if not pt.is_file():
        og.refuse("0149 UPV-K8 checkpoint upvk8_mlp.pt missing; STOP", 5)
    st = torch.load(pt, map_location="cpu")
    model = k8.make_mlp(X.shape[1])
    model.load_state_dict(st["state_dict"])
    model.eval()
    pre = k8.Preproc()
    pre.imp, pre.mu, pre.sd = (np.asarray(st[k].numpy(), float) for k in ("imp", "mu", "sd"))
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(pre.transform(X))).squeeze(1)).numpy().astype(np.float64)


def k8_features(F, idx):
    X, _ = k8.build_features(F["tabular"][idx], F["basstage_caisr"][idx], F["basw_384"][idx], F["caisr_sol_min"][idx],
                             F["caisr_reml_min"][idx], F["ages"][idx])
    return X


def fit_scores(unit: str, key: str, oof, F, sp, ckpt_root: Path) -> dict:
    """Per fold: fit-set seed-mean scores + reproduction of the 0149 test OOF. Server-side arrays only."""
    L = cc49.import_lotus()
    oid = [str(x) for x in oof["night_ids"].tolist()]
    oix = {n: i for i, n in enumerate(oid)}
    p_oof = np.asarray(oof[key], float)
    out = {}
    for fold in c50.SITES:
        r = sp["rounds"][fold]
        fit_ids = list(r["train"]) + (list(r["val"]) if unit == "v2" else [])
        te_ids = list(r["test"])
        ifit, ite = _rows(F, fit_ids), _rows(F, te_ids)
        pf, pt = [], []
        for s in c50.SEEDS:
            d = Path(ckpt_root) / fold / f"seed{s}"
            if unit == "v2":
                pf.append(v2_predict(d, F["tabular"][ifit], F["basstage_caisr"][ifit], L))
                pt.append(v2_predict(d, F["tabular"][ite], F["basstage_caisr"][ite], L))
            else:
                pf.append(k8_predict(d / "upvk8_mlp.pt", k8_features(F, ifit)))
                pt.append(k8_predict(d / "upvk8_mlp.pt", k8_features(F, ite)))
        fit_p = np.clip(np.mean(np.stack(pf), axis=0), 0.0, 1.0)
        te_p = np.clip(np.mean(np.stack(pt), axis=0), 0.0, 1.0)
        if any(n not in oix for n in te_ids):
            og.refuse("0149 unit OOF lacks test nights of a fold")
        ref = p_oof[[oix[n] for n in te_ids]]
        diff = float(np.max(np.abs(te_p - ref)))
        if not np.isfinite(fit_p).all() or diff > REPRO_TOL:
            og.refuse(f"fold {fold}: reloaded 0149 {unit} checkpoints do not reproduce the 0149 test OOF "
                      f"(max |diff| {diff:.2e} > {REPRO_TOL:g}); STOP", 5)
        out[fold] = {"fit_ids": fit_ids, "fit_score": fit_p, "test_ids": te_ids, "test_score": ref,
                     "repro_max_abs_diff": diff, "n_fit": len(fit_ids), "n_test": len(te_ids)}
    return out
