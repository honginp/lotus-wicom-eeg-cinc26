#!/usr/bin/env python3
"""0200 selftest synthetic world (rnd 2026-11-05 UTC+8). Mirrors REAL 0189d layout under
$LOTUS_0200_SELFTEST_ROOT/in/D at small dims. world_0189d.npz keys/dtypes match server:
site uint8 (N,5), y int64, age float64, usable bool, ST int8 (N,128), M bool (N,128),
ids_md5 uint8 (32,); NO night_ids. Also writes fb (FB_NAN6), B1/B2 emb final+swad26_50,
0189d A1/A0 fit+score + score_0189d.json (G_repro), and synthetic pins/pins.json."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import core0200 as c  # noqa: E402

SIZES = {"S0001": (40, 8), "I0006": (30, 8), "I0002": (24, 7)}
UNUSABLE = {"S0001": 3, "I0006": 3, "I0002": 0}
K, D = 128, 8  # real 0189d ST/M width is 128; emb dim D stays small for selftest
ST_ROOT = Path(os.environ[c.SELFTEST_ROOT_ENV])
SKIP = os.environ.get("LOTUS_0200_SYNTH_SKIP", "")
TWEAK = os.environ.get("LOTUS_0200_SYNTH_TWEAK", "")


def md5_text(lines) -> str:
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def site_u8(sites) -> np.ndarray:
    """Encode site labels as uint8[N,5] ASCII (0189d steps0189d.prep)."""
    s = np.asarray(list(sites), dtype="U5")
    return s.astype("S5").view(np.uint8).reshape(-1, 5)


def wnpz(rel, **arr):
    if rel == SKIP:
        return
    p = c.R(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        np.savez(f, **arr)


def wnpy(rel, a):
    if rel == SKIP:
        return
    p = c.R(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        np.save(f, a)


def wjson(rel, o):
    p = c.R(rel) if ":" in rel else Path(rel)
    if ":" in rel:
        p = c.R(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x") as f:
        f.write(json.dumps(o, indent=0, sort_keys=True, default=lambda x: float(x) if hasattr(x, "item") else x))


def world(r):
    """Build arrays + in-memory ids (ids never written to world npz)."""
    ids, site, y, age, use = [], [], [], [], []
    for s, (n, npos) in SIZES.items():
        yy = np.zeros(n, int); yy[:npos] = 1; r.shuffle(yy)
        ids += [f"sub-{s}X{j:04d}_ses-1" for j in range(n)]
        site += [s] * n; y += yy.tolist()
        age += np.round(r.uniform(60, 72, n)).tolist()
        u = np.ones(n, bool)
        if UNUSABLE[s]:
            u[r.choice(np.where(yy == 0)[0], UNUSABLE[s], replace=False)] = False
        use += u.tolist()
    N = len(ids)
    ST = np.full((N, K), -1, np.int8); M = np.zeros((N, K), bool)
    for i in range(N):
        ns = int(r.integers(25, K + 1))
        # ensure every stage has >= M_MIN=5 epochs (GSRAP PR.any)
        st = np.asarray([2] * 6 + [3] * 6 + list(r.integers(0, 5, ns - 12)), np.int8)
        r.shuffle(st)
        ST[i, :ns], M[i, :ns] = st, True
    # exact real 0189d keys/dtypes (no night_ids)
    return {
        "site": site_u8(site),
        "y": np.asarray(y, np.int64),
        "age": np.asarray(age, np.float64),
        "usable": np.asarray(use, bool),
        "ST": ST,
        "M": M,
        "ids_md5": np.frombuffer(md5_text(ids).encode(), np.uint8),
    }, ids


def emb(r, y, ST, M, shift):
    H = r.normal(0, 1, (len(y), K, D)).astype(np.float32)
    st = np.clip(ST.astype(np.int64), 0, 4)
    H[:, :, 0] += (shift * y[:, None] * (st == 2)).astype(np.float32)
    H *= M[..., None]
    return H


def main():
    c.checked = lambda rel: c.R(rel)
    r = c.rng(56, 990)
    pins_d = ST_ROOT / "pins"; pins_d.mkdir(parents=True, exist_ok=True)
    pn = json.loads((c.HERE / "pins.json").read_text())
    (pins_d / "pins.json").write_text(json.dumps(pn, indent=0, sort_keys=True))
    import heads0200 as hz
    import inputs0200 as I
    Wd, ids = world(r)
    # refuse accidental night_ids
    assert "night_ids" not in Wd and Wd["site"].dtype == np.uint8 and Wd["site"].shape[1] == 5
    assert Wd["ST"].dtype == np.int8 and Wd["M"].dtype == bool and Wd["ids_md5"].shape == (32,)
    wnpz("D:work/world_0189d.npz", **Wd)
    # clear world cache if any (fresh process normally)
    I._W.clear()
    W = I.world()
    assert W["site"].ndim == 1 and set(W["site"]) <= set(c.SITES)
    site, y, age, use, ST, M, N = W["site"], W["y"], W["age"], W["usable"], W["ST"], W["M"], W["N"]
    # prefer real synth ids for nid_md5 / output-guard scan consistency
    c.set_ids(ids)
    W["ids"] = ids
    encs, seeds = c.enc_names(), c.seeds()
    g = c.rng(56, 991)
    fbv = np.where(use, 0.4 * y + g.normal(0, 1, N) * 0.2 + 0.3, np.nan)
    assert int((~np.isfinite(fbv)).sum()) == sum(UNUSABLE.values())
    wnpz("D:work/fb_0189d.npz", rB__fb=fbv)
    shifts = {("B1", "final"): 0.8, ("B1", c.SWAD_TAG): 1.2, ("B2", "final"): 0.6, ("B2", c.SWAD_TAG): 0.95}
    for (traj, tag), sh in shifts.items():
        for f in c.FOLDS:
            for ei, e in enumerate(encs):
                for si, s in enumerate(seeds):
                    H = emb(c.rng(56, 1000 + ei * 10 + si + (0 if tag == "final" else 17)), y, ST, M, sh + 0.05 * si)
                    H = H + (0.01 * si + 0.001 * ei)
                    wnpy(I.emb_rel(traj, f, e, s, tag), H.astype(np.float32))
    if TWEAK == "drop_b2":
        pass
    spa = hz.get_spa(None)
    for arm, sh in (("A1", 1.1), ("A0", 0.7)):
        for f in c.FOLDS:
            te = site == f
            fm = use & (site != f)
            n_te, n_fm = int(te.sum()), int(fm.sum())
            for ei, e in enumerate(encs):
                for si, s in enumerate(seeds):
                    gg = c.rng(56, 2000 + ei * 20 + si + (0 if arm == "A1" else 50))
                    te_sc = np.full(n_te, np.nan)
                    te_sc[use[te]] = sh * y[te][use[te]] + gg.normal(0, 0.3, int(use[te].sum()))
                    fit_sc = sh * y[fm] + gg.normal(0, 0.3, n_fm)
                    wnpz(I.d_fit_rel(arm, f, e, s), te_score=te_sc, fit_score=fit_sc)
    import score0200 as SC
    src_ssm, src_aa = {}, {}
    for tag, (arm, sds) in I.REPRO_ARMS.items():
        per = {f: SC.ensemble_from_0189d(arm, sds, f) for f in c.FOLDS}
        for f in c.FOLDS:
            wnpz(I.d_score_rel(tag, f), rB=per[f])
        v = SC.stitch(per)
        pt = {s: float(spa.age_auc(y[site == s], np.where(np.isfinite(v), v, 0.5)[site == s], age[site == s]))
              for s in c.SITES}
        pt["ssm"] = 0.5 * (pt["I0006"] + pt["I0002"])
        if TWEAK == "g1" and tag == "A1-s3":
            pt["ssm"] += 1e-9
        src_ssm[tag] = pt["ssm"]
        src_aa[tag] = {s: pt[s] for s in c.SITES}
    fbs = np.where(np.isfinite(fbv), fbv, 0.5)
    ref = {s: float(spa.age_auc(y[site == s], fbs[site == s], age[site == s])) for s in c.SITES}
    ref["ssm"] = 0.5 * (ref["I0006"] + ref["I0002"])
    if TWEAK == "gref":
        ref["ssm"] += 1e-9
    wjson("D:results/score_0189d.json", {"ssm": src_ssm, "auroc_age": src_aa,
                                          "ref": {"ssm": ref["ssm"]}, "arms": {}, "contrasts": {}})
    pn["ref_fb"] = {**pn["ref_fb"], **ref, "fb_nan_count": int((~np.isfinite(fbv)).sum())}
    (pins_d / "pins.json").write_text(json.dumps(pn, indent=0, sort_keys=True))
    print(f"synth OK: N {N}, encs {len(encs)}, seeds {list(seeds)}, F-B SSM {ref['ssm']:.6f}, "
          f"fb NaN {pn['ref_fb']['fb_nan_count']}, manifest {len(I.manifest())}, "
          f"site {Wd['site'].dtype}/{Wd['site'].shape}, ST {Wd['ST'].dtype}/{Wd['ST'].shape}, "
          f"tweak '{TWEAK}' skip '{SKIP}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
