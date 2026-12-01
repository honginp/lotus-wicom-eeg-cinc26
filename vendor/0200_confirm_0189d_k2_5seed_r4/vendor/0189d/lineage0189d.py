"""0189d lineage + parity (DESIGN 5, A1.2-A1.4). Read-only on 0189b / 0150. Every check is TENSOR-level
(state_dict key set, shapes, dtypes, torch.equal / max|d|) + per-epoch loss history; file md5 is used only for the
P1 reuse manifest (the pickles carry different metadata, so file md5 can never decide parity)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import core0189d as c
import sslw0189d as W

BASE_RETRAIN = (("B1", 58), ("B2", 57), ("B2", 58))
OPTIN = {"B1S56": ("B1", 56), "B1S57": ("B1", 57), "B2S56": ("B2", 56)}
REUSE = {("B1", 56): "B1", ("B1", 57): "B1", ("B2", 56): "B3"}      # 0189b arm dir of the reused run


def ckpt_rel(arm, fold, enc, seed):
    return Path("work") / "ckpt" / arm / fold / enc / f"seed{seed}"


def ref150_dir(fold, enc, seed):
    return c.D("work", "ckpt", "ssl", fold, enc, f"seed{seed}")


def ref150_json(fold, seed):
    return c.D("results", f"0150_pretrain_ssl_{fold}_s{seed}.json")


def retrain_set(optin):
    return list(BASE_RETRAIN) + [OPTIN[k] for k in sorted(optin)]


def run_dir(traj, seed, fold, enc, optin):
    """Where the run (final + snapshots) of (trajectory, seed) lives: 0189d ROOT if retrained, else 0189b ROOT."""
    if (traj, int(seed)) in retrain_set(optin):
        return c.P(ckpt_rel(traj, fold, enc, seed))
    return c.B(ckpt_rel(REUSE[(traj, int(seed))], fold, enc, seed))


# ------------------------------------------------------------------ P1 reuse manifest (md5sum format)
def manifest():
    """{"ROOT_B/<rel>" | "D150/<rel>": md5}. Production: package manifest/reuse_*.md5 (from Head inventory, A1.1);
    selftest: <selftest root>/reuse_manifest.md5."""
    if c.selftest_mode():
        files = [Path(os.environ[c.SELFTEST_ROOT_ENV]) / "reuse_manifest.md5"]
    else:
        files = sorted((c.HERE / "manifest").glob("reuse_*.md5"))
        if [f.name for f in files] != list(c.PINS_A1["manifest_parts"]):
            c.refuse("manifest parts != pins_A1.manifest_parts", 3)
        for f in files:
            if c.md5(f) != c.PINS_A1["manifest_parts"][f.name]:
                c.refuse(f"manifest part {f.name} md5 != pins_A1", 3)
    out = {}
    for f in files:
        for ln in f.read_text().splitlines():
            if ln.strip():
                m, rel = ln.split(None, 1)
                out[rel.strip()] = m
    return out


def _abs(key):
    pre, rel = key.split("/", 1)
    return c.B(rel) if pre == "ROOT_B" else c.D(rel)


def check_manifest(keys, man, rows):
    ok = True
    for k in keys:
        want = man.get(k)
        p = _abs(k)
        if want is None:
            rows.append((f"manifest {k}", False, "not in manifest")); ok = False
        elif not p.is_file():
            rows.append((f"manifest {k}", False, "missing")); ok = False
        else:
            got = c.md5(p)
            if got != want:
                rows.append((f"manifest {k}", False, f"md5 {got} != {want}")); ok = False
    return ok


def reuse_keys(fold, enc):
    ks = []
    for (traj, s), arm in REUSE.items():
        rel = ckpt_rel(arm, fold, enc, s)
        ks.append(f"ROOT_B/{rel}/final.pt")
        ks += [f"ROOT_B/{rel}/analysis_ep{e:03d}.pt" for e in c.SWAD_EPOCHS]
    ks.append(f"ROOT_B/{ckpt_rel('B2', fold, enc, 56)}/final.pt")
    for s in c.SEEDS:
        ks.append(f"D150/{Path('work/ckpt/ssl') / fold / enc / f'seed{s}' / 'final.pt'}")
        ks.append(f"D150/results/0150_pretrain_ssl_{fold}_s{s}.json")
    return ks


# ------------------------------------------------------------------ 0150 reference history
def hist150(fold, enc, seed):
    """0150 history from final.pt; must equal the results/0150_pretrain_ssl_{F}_s{seed}.json job history (rc 7)."""
    st = W.load_ckpt(ref150_dir(fold, enc, seed) / "final.pt")
    j = json.loads(ref150_json(fold, seed).read_text())
    jj = [x for x in j.get("jobs", []) if x.get("enc") == enc and int(x.get("seed", -1)) == int(seed)]
    if len(jj) != 1 or W.compare_history(st["history"], jj[0].get("history") or [])["exact"] is not True:
        c.refuse(f"0150 history final.pt != results JSON ({fold}/{enc}/s{seed})", 7)
    return st, j


def pair_row(name, a, b, tol=None, keys=W.HIST_KEYS):
    t = W.compare_tensors(a, b)
    h = W.compare_history(a["history"], b["history"], keys)
    v = W.verdict(t, h, tol)
    return {"cell": name, "verdict": v, "tensor_exact": t["exact"], "tensor_max_abs": t["max_abs"],
            "n_tensors": t["n_tensors"], "key_mismatch": t["key_mismatch"][:5], "history_exact": h["exact"],
            "sha256_a": t["sha256_a"], "sha256_b": t["sha256_b"], "diff_keys_top": sorted(t["diff_keys"], key=lambda x: -x[1])[:5],
            "history_max_abs": h["max_abs"]}


# ------------------------------------------------------------------ R1 / R3 (reuse; before any GPU step)
def parity_reuse():
    man = manifest()
    rows, mrows, cells = [], [], {k: True for k in OPTIN}
    for f in c.FOLDS:
        for e in c.enc_names():
            if not check_manifest(reuse_keys(f, e), man, mrows):
                continue
            for s in (56, 57):
                a = W.load_ckpt(c.B(ckpt_rel("B1", f, e, s), "final.pt"))
                b, _j = hist150(f, e, s)
                r = pair_row(f"R1 B1 s{s} {f}/{e} vs 0150", a, b)
                rows.append(r)
                cells[f"B1S{s}"] &= r["verdict"] == "EXACT"
            a = W.load_ckpt(c.B(ckpt_rel("B3", f, e, 56), "final.pt"))
            b = W.load_ckpt(c.B(ckpt_rel("B2", f, e, 56), "final.pt"))
            r = pair_row(f"R3 B3 s56 {f}/{e} vs B2 s56", a, b, keys=("epoch", "steps", "train_loss"))
            rows.append(r)
            cells["B2S56"] &= r["verdict"] == "EXACT"
    return {"rows": rows, "manifest_fail": [(n, d) for n, ok, d in mrows if not ok][:20],
            "manifest_ok": not any(not ok for _n, ok, _d in mrows),
            "flags": {k: ("PASS" if v else "FAIL") for k, v in cells.items()}}


def snapshot_rows(dirs):
    out = []
    for name, d in dirs:
        miss = [e for e in c.SWAD_EPOCHS if not (Path(d) / f"analysis_ep{e:03d}.pt").is_file()]
        out.append({"run": name, "n_window": len(c.SWAD_EPOCHS) - len(miss), "complete": not miss})
    return out


# ------------------------------------------------------------------ R2 (B1 retrains vs 0150) / R4 (B2 split)
def parity_b1(optin, r1_all_exact):
    rows = []
    for traj, s in retrain_set(optin):
        if traj != "B1":
            continue
        for f in c.FOLDS:
            for e in c.enc_names():
                a = W.load_ckpt(c.P(ckpt_rel("B1", f, e, s), "final.pt"))
                b, _j = hist150(f, e, s)
                r = pair_row(f"R2 B1 s{s} {f}/{e} vs 0150", a, b, tol=c.PASS_TOL)
                r.update(split_ok=_split_ok(a, b, f, s))
                rows.append(r)
    return {"rows": rows, "verdict": aggregate(rows, r1_all_exact), "tol": c.PASS_TOL, "r1_all_exact": bool(r1_all_exact),
            "rule": "EXACT: every tensor torch.equal + identical loss history; PASS_TOL: max|d| <= 1e-5 over all "
                    "tensors and losses AND all R1 cells exact (stop rc 10, opt-in --accept-pass-tol); else FAIL rc 7"}


def aggregate(rows, r1_all_exact):
    """A1.2: EXACT iff every cell EXACT; PASS_TOL iff no FAIL cell, some PASS_TOL cell, all splits ok AND every R1
    cell exact; else FAIL."""
    vs = [r["verdict"] for r in rows]
    if not rows or any(v == "FAIL" for v in vs) or not all(r.get("split_ok", True) for r in rows):
        return "FAIL"
    if all(v == "EXACT" for v in vs):
        return "EXACT"
    return "PASS_TOL" if r1_all_exact else "FAIL"


def _split_ok(a, b150, fold, seed):
    m = a.get("meta", {})
    return (int(m.get("n_pool", -1)) == int(b150["meta"].get("n_pool_nights", -2)) and
            int(m.get("n_holdout", -1)) == int(b150["meta"].get("n_holdout_nights", -2)) and int(m.get("seed", -1)) == int(seed))


def parity_b2(optin):
    rows = []
    for traj, s in retrain_set(optin):
        if traj != "B2":
            continue
        for f in c.FOLDS:
            for e in c.enc_names():
                a = W.load_ckpt(c.P(ckpt_rel("B2", f, e, s), "final.pt"))
                b = W.load_ckpt(ref150_dir(f, e, s) / "final.pt")
                rows.append({"cell": f"R4 B2 s{s} {f}/{e}", "split_ok": _split_ok(a, b, f, s)})
    return {"rows": rows, "pass": all(r["split_ok"] for r in rows)}
