"""0167 synthetic world (SYNTHETIC ONLY; no real data, no real ids). Never deletes; writes only new files.

Under a scratch base outside /media it builds:
  world/  split.json (main_loso_v1 schema), demographics.csv with planted, label-correlated DATE / FOLLOW-UP / VISIT
          columns that must never be read (the allow-list loader must ignore them), a 0148-A1-like OOF npz
  d150/   work/cache/nights/*.npz (0150 cache schema keys; per-epoch CAISR stage sel_stage; some nights without N3,
          some with < m N3 epochs, 1 unusable night in S0001 and I0006) + manifest.npz; work/blend/blend_0150.npz with
          rB__fb made by the VENDORED head0150.fit_head + core0150.branch_rank on the synthetic embeddings (= 0150
          cmd_head / cmd_blend for F-B), i.e. an independent reference for the G2 reproduction gate
  d160/   work/emb/<F>/<enc>/seed<s>.npy  [N, 128, D] float32 per-epoch embeddings with a PLANTED WITHIN-SITE signal
          (CI+ shifts N2 / REM epochs on two dims) and a site-offset shortcut dim (prevalence differs by site)
  pins_0167.json  selftest pins (md5s, sizes, expected F-B values from the vendored lotus metric)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
V150 = PKG / "vendor" / "0160" / "vendor" / "0150"
VSSM = PKG / "vendor" / "0165" / "vendor" / "ssm0150"
SITES = ("S0001", "I0006", "I0002")
COUNTS = {"S0001": 60, "I0006": 36, "I0002": 30}
POS = {"S0001": 8, "I0006": 6, "I0002": 6}
ENCS = ["weak_a0.1", "strong_a1.0"]
SEEDS = [56, 57]
D = 16
NSEL = 40


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def night_ids(counts):
    return {s: [f"sub-{s}{k + 1:09d}_ses-1" for k in range(n)] for s, n in counts.items()}


def make_split(path, ids_by_site):
    rounds = {}
    for s, ids in ids_by_site.items():
        rest = [i for t, v in ids_by_site.items() if t != s for i in v]
        nv = max(1, len(rest) // 10)
        rounds[s] = {"train": rest[nv:], "val": rest[:nv], "test": list(ids)}
    with open(path, "x") as fh:
        fh.write(json.dumps({"schema_version": "main_loso_v1", "seed": 1, "rounds": rounds}, indent=1))
    return md5(path)


def write_demo(path, ids_by_site, y, age):
    rows = ["SiteID,BDSPPatientID,CreationTime,BidsFolder,SessionID,Age,Sex,Time_to_Event,Cognitive_Impairment,"
            "Last_Known_Visit_Date,Time_to_Last_Visit,days_since_psg"]
    k = 0
    for s in SITES:
        for nid in ids_by_site[s]:
            bids = nid.split("_ses-")[0]
            yr = 2010 + (8 if y[k] else 0)
            rows.append(f"{s},{bids[4:]},{yr}-03-01 22:00:00,{bids},1,{age[k]:.1f},F,{200 if y[k] else 3000},"
                        f"{'True' if y[k] else 'False'},{yr + 1}-01-01,{400 if y[k] else 2500},{11 if y[k] else 99}")
            k += 1
    with open(path, "x") as fh:
        fh.write("\n".join(rows) + "\n")
    return md5(path)


def stage_plan(rng, i, usable):
    if not usable:
        return np.zeros(0, np.int8)
    kind = i % 4
    if kind == 0:
        q = [8, 8, 8, 8, 8]
    elif kind == 1:
        q = [10, 10, 10, 0, 10]          # no N3 (older adults)
    elif kind == 2:
        q = [9, 9, 9, 3, 10]             # N3 below m = 5 -> excluded from K_i
    else:
        q = [12, 6, 10, 4, 8]
    st = np.concatenate([np.full(n, k, np.int8) for k, n in enumerate(q)])
    return st[np.argsort(rng.random(st.size), kind="stable")].astype(np.int8)


def build(base, seed=7, blend_tamper=0.0):
    base = Path(base)
    sys.path.insert(0, str(V150))
    rng = np.random.default_rng(seed)
    ids = night_ids(COUNTS)
    order = [n for s in SITES for n in ids[s]]
    site = np.asarray([s for s in SITES for _ in ids[s]])
    n = site.size
    age = rng.uniform(62, 70, n).round(1)
    y = np.zeros(n, int)
    for s in SITES:
        m = np.flatnonzero(site == s)
        y[rng.choice(m, POS[s], replace=False)] = 1
    wd = base / "world"
    wd.mkdir(parents=True)
    split_md5 = make_split(wd / "split.json", ids)
    demo_md5 = write_demo(wd / "demographics.csv", ids, y, age)
    sp = json.loads((wd / "split.json").read_text())
    expect_val = {s: len(sp["rounds"][s]["val"]) for s in SITES}
    with open(wd / "a1_oof.npz", "xb") as fh:
        np.savez(fh, night_ids=np.asarray(order), p_ci=rng.random(n), y=y, age=age, site=site)
    # ---- 0150-shaped cache (stages) + manifest
    d150, d160 = base / "d150", base / "d160"
    nd = d150 / "work" / "cache" / "nights"
    nd.mkdir(parents=True)
    unusable = {int(np.flatnonzero(site == "S0001")[0]), int(np.flatnonzero(site == "I0006")[0])}
    usable = np.asarray([i not in unusable for i in range(n)])
    STs, nsel, nmd5 = [], [], []
    for i, nid in enumerate(order):
        st = stage_plan(rng, i, usable[i])
        STs.append(st)
        nsel.append(st.size)
        z = {"eeg": np.zeros((st.size, 4, 8), np.float16), "sel_epoch": np.arange(st.size, dtype=np.int32),
             "sel_stage": st, "ch_present": np.ones(4, bool), "ch_mode": np.zeros(4, np.int8),
             "n_usable": np.int64(max(st.size, 70) if usable[i] else 0), "n_sel": np.int64(st.size),
             "n_full_windows": np.int64(8), "n_psg_epochs": np.int64(80), "usable_night": np.bool_(usable[i]),
             "why": np.asarray("ok" if usable[i] else "lt_64_usable"), "schema": np.asarray("0150_eeg_v1")}
        p = nd / f"{nid}.npz"
        with open(p, "xb") as fh:
            np.savez(fh, **z)
        nmd5.append(md5(p))
    with open(d150 / "work" / "cache" / "manifest.npz", "xb") as fh:
        np.savez(fh, schema=np.asarray("0150_manifest_v1"), night_ids=np.asarray(order), usable=usable,
                 n_sel=np.asarray(nsel, np.int64), md5=np.asarray(nmd5))
    man_md5 = md5(d150 / "work" / "cache" / "manifest.npz")
    # ---- per-epoch embeddings (planted within-site signal + site shortcut)
    prev = {s: POS[s] / COUNTS[s] for s in SITES}
    emb_md5 = {}
    for fi, f in enumerate(SITES):
        emb_md5[f] = {}
        for ei, e in enumerate(ENCS):
            for s in SEEDS:
                r = np.random.default_rng([seed, fi, ei, s])
                E = np.zeros((n, 128, D), np.float32)
                for i in range(n):
                    k = nsel[i]
                    if not k:
                        continue
                    st = STs[i]
                    h = r.normal(0, 1, (k, D))
                    h[:, 0] += 6.0 * prev[site[i]]                       # site shortcut (prevalence-linked)
                    h[:, 1] += {"S0001": 0.0, "I0006": 0.8, "I0002": -0.5}[site[i]]
                    if y[i]:
                        h[st == 2, 2] += 1.2                             # N2 within-site signal
                        h[st == 4, 3] += 0.8                             # REM within-site signal
                    h[st == 0, 4] += 0.3 * (fi + 1)                      # stage-specific encoder style
                    E[i, :k] = h.astype(np.float32)
                p = d160 / "work" / "emb" / f / e / f"seed{s}.npy"
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "xb") as fh:
                    np.save(fh, E, allow_pickle=False)
                emb_md5[f][f"{e}/seed{s}"] = md5(p)
    # ---- reference F-B (vendored 0150 head + branch_rank = 0150 cmd_head / cmd_blend)
    import core0150 as c50
    import head0150 as hd
    pos_of = {nid: i for i, nid in enumerate(order)}
    rB = np.full(n, np.nan)
    for f in SITES:
        r_ = sp["rounds"][f]
        fit_idx = np.asarray([pos_of[x] for x in r_["train"] + r_["val"] if usable[pos_of[x]]], int)
        te_idx = np.asarray([pos_of[x] for x in r_["test"]], int)
        te = np.full((te_idx.size, len(ENCS), len(SEEDS)), np.nan)
        fs = np.full((fit_idx.size, len(ENCS), len(SEEDS)), np.nan)
        for ei, e in enumerate(ENCS):
            for si, s in enumerate(SEEDS):
                E = np.load(d160 / "work" / "emb" / f / e / f"seed{s}.npy")

                def mk(idx):
                    M = np.zeros((idx.size, 128), bool)
                    for j, i in enumerate(idx):
                        if usable[i]:
                            M[j, :nsel[i]] = True
                    return M
                fit = hd.fit_head(E[fit_idx].astype(np.float64), mk(fit_idx), y[fit_idx], age[fit_idx], "pairwise", seed=s)
                with np.errstate(invalid="ignore"):
                    st_, _w = hd.predict(fit, E[te_idx].astype(np.float64), mk(te_idx))
                tu = usable[te_idx]
                te[tu, ei, si] = st_[tu]
                fs[:, ei, si] = fit["fit_score"]
        rr, _ = c50.branch_rank(te, fs)
        rB[te_idx] = rr
    if blend_tamper:
        rB = np.where(np.isfinite(rB), np.clip(rB + blend_tamper * rng.normal(0, 1, n), 0, 1), rB)
    (d150 / "work" / "blend").mkdir(parents=True)
    rA = rng.random(n)
    with open(d150 / "work" / "blend" / "blend_0150.npz", "xb") as fh:
        np.savez(fh, night_ids=np.asarray(order), site=site, rB__fb=rB,
                 rF__fb=0.6 * rA + 0.4 * np.where(np.isfinite(rB), rB, rA))
    sys.path.insert(0, str(VSSM))
    sys.path.insert(0, str(VSSM / "vendor"))
    import ssm_core as sc
    aa = sc.load_age_auc(None, prefer_vendor=True).age_auc
    fb = np.where(np.isfinite(rB), rB, 0.5)
    fbv = {s: float(aa(y[site == s], fb[site == s], age[site == s])) for s in SITES}
    fbv["ssm"] = 0.5 * (fbv["I0006"] + fbv["I0002"])
    pins = {"split_md5": split_md5, "demo_md5": demo_md5, "a1_oof_md5": md5(wd / "a1_oof.npz"),
            "blend_md5": md5(d150 / "work" / "blend" / "blend_0150.npz"), "manifest_md5": man_md5, "emb_md5": emb_md5,
            "expect_test": dict(COUNTS), "expect_pos": dict(POS), "expect_val": expect_val,
            "expect_usable": {s: int(usable[site == s].sum()) for s in SITES}, "fb_nan_count": int(len(unusable)),
            "fb0150": fbv, "encs": ENCS, "seeds": SEEDS}
    pf = base / "pins_0167.json"
    with open(pf, "x") as fh:
        fh.write(json.dumps(pins, indent=1))
    return {"base": base, "pins": pins, "pinsf": pf, "split": wd / "split.json", "demo": wd / "demographics.csv",
            "a1": wd / "a1_oof.npz", "d150": d150, "d160": d160, "site": site, "y": y, "age": age, "order": order,
            "score_pool": VSSM / "vendor" / "score_pool.py", "blend": d150 / "work" / "blend" / "blend_0150.npz",
            "ST": STs, "usable": usable, "nsel": nsel}
