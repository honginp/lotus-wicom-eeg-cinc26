"""0189d CPU steps (rnd 2026-11-05 UTC+8): prep / refgate / parity_reuse / parity_b1 / parity_b2 / embed / heads.
Every write is a write-once file under the 0189d ROOT; night ids are only held in memory (ids md5 in the world npz).
Gates: parity_reuse -> rc 9 (needs --retrain opt-in), parity_b1 -> rc 10 PASS_TOL (needs --accept-pass-tol) / rc 7."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import core0189d as c
import lineage0189d as L

K = 128


# ------------------------------------------------------------------ prep / refgate
def load_world(a):
    if c.selftest_mode():
        z = np.load(Path(c.roots()["d150"]).parent / "syn" / "world_syn.npz", allow_pickle=False)
        return {"order": [str(x) for x in z["night_ids"]], "site": z["site"].astype(str), "y": z["y"].astype(int),
                "age": z["age"].astype(float), "usable": z["usable"].astype(bool)}
    import heads0189d as hz
    return hz.A.load_world(a)                                     # = 0189b / 0189c cmd_prep (server-proven)


def stage_matrix(order, usable):
    import sslw0189d as W
    ST = np.full((len(order), K), -1, np.int8)
    M = np.zeros((len(order), K), bool)
    for i, nid in enumerate(order):
        if usable[i]:
            st = np.asarray(W.cch.load_night(W.nights_dir(), nid)["sel_stage"], np.int8)
            k = min(len(st), K)
            ST[i, :k], M[i, :k] = st[:k], True
    return ST, M


def cmd_prep(a):
    c.guards(1)
    Wd = load_world(a)
    order, usable = Wd["order"], np.asarray(Wd["usable"], bool)
    z = np.load(c.D("work", "cache", "manifest.npz"), allow_pickle=False)
    if [str(x) for x in z["night_ids"].tolist()] != order or not np.array_equal(np.asarray(z["usable"], bool), usable):
        c.refuse("0150 manifest order / usable != world", 7)
    with np.load(c.B("work", "world_index.npz"), allow_pickle=False) as wb:
        same = {"night_order": [str(x) for x in wb["night_ids"]] == order,
                "usable": np.array_equal(wb["usable"].astype(bool), usable),
                "y": np.array_equal(wb["y"].astype(int), np.asarray(Wd["y"], int)),
                "age": np.array_equal(wb["age"].astype(float), np.asarray(Wd["age"], float)),
                "site": np.array_equal(wb["site"].astype(str), np.asarray(Wd["site"]).astype(str))}
    if not all(same.values()):
        c.refuse(f"LC3 world != 0189b world_index.npz: {[k for k, v in same.items() if not v]}", 7)
    ST, M = stage_matrix(order, usable)
    site = np.asarray(Wd["site"]).astype(str)
    m5 = c.save_npz_once(c.P("work", "world_0189d.npz"), site=site.astype("S5").view(np.uint8).reshape(-1, 5),
                         y=np.asarray(Wd["y"], int), age=np.asarray(Wd["age"], float), usable=usable, ST=ST, M=M,
                         ids_md5=np.frombuffer(c.md5_text(order).encode(), np.uint8))
    by = {s: {"n": int((site == s).sum()), "n_usable": int(((site == s) & usable).sum())} for s in c.SITES}
    c.write_json_once(c.P("results", "prep_0189d.json"), {"run_info": c.run_info(), "by_site": by, "LC3": same,
                                                         "world_npz_md5": m5})
    c.log(f"prep ok {by}")
    return 0


def world():
    z = np.load(c.P("work", "world_0189d.npz"), allow_pickle=False)
    w = {k: z[k] for k in z.files}
    w["site"] = np.asarray([bytes(r).decode() for r in w["site"]])
    w["ids_md5"] = bytes(w["ids_md5"]).decode()
    return w


def order_checked(w):
    z = np.load(c.D("work", "cache", "manifest.npz"), allow_pickle=False)
    order = [str(x) for x in z["night_ids"].tolist()]
    if c.md5_text(order) != w["ids_md5"]:
        c.refuse("manifest order != prep world", 7)
    return order


def load_fb(a, order):
    if c.selftest_mode():
        z = np.load(Path(c.roots()["d150"]).parent / "syn" / "blend_syn.npz", allow_pickle=False)
        ix = {str(n): i for i, n in enumerate(z["night_ids"])}
        return np.asarray(z["rB__fb"], float)[[ix[n] for n in order]]
    import heads0189d as hz
    return hz.A.load_blend({"order": list(order)}, a.blend)


def cmd_refgate(a):
    c.guards(1)
    import heads0189d as hz
    w = world()
    order = order_checked(w)
    fb = load_fb(a, order)
    ids, want_md5 = c.fb_nan6()
    nan_ids = sorted(order[i] for i in np.flatnonzero(~np.isfinite(fb)))
    if c.md5_text(sorted(ids)) != want_md5 or nan_ids != sorted(ids):
        c.refuse(f"rB__fb NaN nights != pinned FB_NAN6 ({len(nan_ids)} NaN)", 7)
    spa = hz.spa(a)
    s = np.where(np.isfinite(fb), fb, 0.5)
    site, y, age = w["site"], w["y"], w["age"]
    v = {f: float(spa.age_auc(y[site == f], s[site == f], age[site == f])) for f in c.SITES}
    ssm = 0.5 * (v["I0006"] + v["I0002"])
    want = float(c.pins_run()["fb_ssm_selftest"]) if c.selftest_mode() else c.FB_SSM
    ok = abs(ssm - want) <= c.REFGATE_TOL
    c.save_npz_once(c.P("work", "fb_0189d.npz"), rB__fb=fb)
    c.write_json_once(c.P("results", "refgate_0189d.json"), {"run_info": c.run_info(), "fb_ssm": ssm, "fb_by_site": v,
                                                            "pinned": want, "fb_nan6_ok": True, "pass": ok})
    if not ok:
        c.refuse(f"R0 refgate: F-B SSM {ssm} != {want}", 7)
    c.log(f"refgate PASS F-B SSM {ssm}")
    return 0


# ------------------------------------------------------------------ parity gates
def _optin(a):
    return sorted(x for x in (a.retrain or "").split(",") if x)


def cmd_parity_reuse(a):
    """R1 (B1 s56/s57 vs 0150) + R3 (B3 s56 vs B2 s56) + P1 manifest. FAIL cell -> rc 9 unless opted in."""
    c.guards(1)
    p = c.P("results", "parity_reuse_0189d.json")
    if not p.exists():
        r = L.parity_reuse()
        c.write_json_once(p, {"run_info": c.run_info(), **r})
        c.write_text_once(c.P("results", "PARITY_FLAGS_reuse.txt"),
                          "".join(f"PARITY_{k}={v}\n" for k, v in sorted(r["flags"].items())))
    r = c.read_json(p)
    if not r["manifest_ok"]:
        c.refuse(f"P1 reuse manifest mismatch: {r['manifest_fail'][:3]}", 7)
    fails = sorted(k for k, v in r["flags"].items() if v == "FAIL")
    opt = _optin(a)
    bad = [k for k in opt if k not in L.OPTIN or k not in fails]
    if bad:
        c.refuse(f"--retrain {bad}: opt-in only for a cell whose parity FAILED ({fails})", 2)
    if [k for k in fails if k not in opt]:
        print(f"PARITY STOP: {fails} FAILED -> report to Head; relaunch with --resume --retrain {','.join(fails)}")
        return c.RC["reuse_stop"]
    q = c.P("results", "optin_0189d.json")
    if q.exists():
        if c.read_json(q)["optin"] != opt:
            c.refuse(f"opt-in set changed after it was fixed ({c.read_json(q)['optin']} -> {opt})", 2)
    else:
        c.write_json_once(q, {"optin": opt, "r1_all_exact": not any(k in fails for k in ("B1S56", "B1S57"))})
    c.log(f"parity_reuse ok (opt-in retrain {opt})")
    return 0


def cmd_parity_b1(a):
    c.guards(1)
    q = c.read_json(c.P("results", "optin_0189d.json"))
    p = c.P("results", "parity_b1_0189d.json")
    if not p.exists():
        r = L.parity_b1(q["optin"], q["r1_all_exact"])
        nd = sum(c.read_json(x).get("nondeterministic_warnings", 0) for x in sorted(c.P("results", "pretrain").glob("B1_*.json")))
        c.write_json_once(p, {"run_info": c.run_info(), **r, "nondeterministic_warnings_jobs": nd})
        c.write_text_once(c.P("results", "PARITY_FLAGS_b1.txt"), f"PARITY_B1_RETRAIN={r['verdict']}\n")
    r = c.read_json(p)
    if r["verdict"] == "EXACT":
        c.log("parity_b1 EXACT")
        return 0
    if r["verdict"] == "PASS_TOL":
        if a.accept_pass_tol:
            c.log("parity_b1 PASS_TOL accepted by --accept-pass-tol (flagged)")
            return 0
        print("PARITY PASS_TOL: float noise only (max|d| <= 1e-5, R1 exact) -> report; relaunch with --resume "
              "--accept-pass-tol")
        return c.RC["pass_tol_stop"]
    c.refuse("R2 B1 retrain parity FAIL vs 0150 (see parity_b1_0189d.json)", 7)


def cmd_parity_b2(a):
    c.guards(1)
    q = c.read_json(c.P("results", "optin_0189d.json"))
    p = c.P("results", "parity_b2_0189d.json")
    if not p.exists():
        c.write_json_once(p, {"run_info": c.run_info(), **L.parity_b2(q["optin"])})
    if not c.read_json(p)["pass"]:
        c.refuse("R4 B2 per-seed split parity FAIL (n_pool / n_holdout / seed vs 0150 meta)", 7)
    return 0


# ------------------------------------------------------------------ embed (CPU)
def emb_path(traj, fold, enc, seed, tag):
    return c.P("work", "emb", traj, fold, enc, f"seed{seed}_{tag}.npy")


def _wtask(t):
    import torch
    if torch.cuda.is_available():
        c.refuse("embed worker sees CUDA", 2)
    torch.set_num_threads(c.THREADS_PER_WORKER)
    import sslw0189d as W
    w = world()
    order = order_checked(w)
    d = Path(t["dir"])
    t0 = time.time()
    if t["tag"] == "final":
        enc = W.load_final(d / "final.pt")
        info = {"n_averaged": 0}
    else:
        eps = c.SWAD_EPOCHS if t["tag"] == c.SWAD_TAG else tuple(range(c.R5_WINDOW[0], c.R5_WINDOW[1] + 1, 2))
        enc, info = W.average_window(d, t["seed"], t["enc"], eps)
    E = W.embed_world(enc, order, w["usable"].astype(bool))
    out = Path(t["out"])
    m5 = c.save_npy_once(out, E)
    return {**{k: t[k] for k in ("traj", "fold", "enc", "seed", "tag")}, "md5": m5, "array_md5": _amd5(E),
            "n_averaged": info["n_averaged"], "sec": round(time.time() - t0, 1)}


def _amd5(E):
    import hashlib
    return hashlib.md5(np.ascontiguousarray(E).tobytes()).hexdigest()


def run_pool(fn, tasks, workers):
    if workers == 1:
        return [fn(t) for t in tasks]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks))


def cmd_embed(a):
    w = c.guards(a.workers)
    opt = c.read_json(c.P("results", "optin_0189d.json"))["optin"]
    tasks = []
    for traj in c.TRAJ:
        for f in c.FOLDS:
            for e in c.enc_names():
                for s in c.SEEDS:
                    d = L.run_dir(traj, s, f, e, opt)
                    for tag in ("final", c.SWAD_TAG):
                        out = emb_path(traj, f, e, s, tag)
                        if not out.exists():
                            tasks.append({"traj": traj, "fold": f, "enc": e, "seed": s, "tag": tag, "dir": str(d),
                                          "out": str(out)})
    for f in c.FOLDS:                                             # R5b: [20,50] average == 0189b seed56_swad20
        e = c.enc_names()[0]
        out = c.P("work", "emb_r5", f, e, "seed56_swad20.npy")
        if ("B1", 56) not in L.retrain_set(opt) and not out.exists():
            tasks.append({"traj": "B1", "fold": f, "enc": e, "seed": 56, "tag": "r5swad20",
                          "dir": str(c.B(L.ckpt_rel("B1", f, e, 56))), "out": str(out)})
    t0 = time.time()
    res = run_pool(_wtask, tasks, w)
    k = 0
    while c.P("results", f"embed_0189d_a{k}.json").exists():
        k += 1
    c.write_json_once(c.P("results", f"embed_0189d_a{k}.json"), {"run_info": c.run_info(), "tasks": res,
                                                                  "elapsed_s": round(time.time() - t0, 1)})
    c.log(f"embed: {len(res)} new files")
    return 0
