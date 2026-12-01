#!/usr/bin/env python3
"""0189d runner (rnd 2026-11-05 UTC+8). DESIGN.md (LOCKED r1) + ADDENDUM_A1.md. Steps (LAUNCH order):
preflight (read-only; --probe writes nothing) -> prep -> refgate -> parity_reuse [rc 9] -> devcheck/pretrain b1 (GPU)
-> parity_b1 [rc 10 PASS_TOL / rc 7] -> devcheck/pretrain b2 (GPU) -> parity_b2 -> embed -> check_emb -> heads -> score.
GPU steps import no arm0167 code; CPU steps run with CUDA_VISIBLE_DEVICES=""."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core0189d as c  # noqa: E402

VERSION = "0189d run 1.0.0"


def cmd_preflight(a):
    """Read-only: guards, package vendor md5 (pins_A1), pins_run filled, startup sanity (A1.2: 0150 vs 0189b B1 s56
    final for the first cell must be tensor-EXACT, else rc 7), ROOT must not exist unless --resume (rc 4)."""
    c.guards(a.workers, need_root=False)
    rows = []
    for rel, want in c.PINS_A1["vendor_md5"].items():
        q = c.HERE / rel
        got = c.md5(q) if q.is_file() else None
        rows.append((f"vendor {rel}", got == want, "ok" if got == want else f"{got} != {want}"))
    pr = c.pins_run()
    pend = sorted(k for k, v in _flat(pr).items() if v == c.PENDING)
    rows.append(("pins_run complete", not pend, "ok" if not pend else f"PENDING: {pend[:5]}"))
    import torch
    if torch.cuda.is_available():
        rows.append(("preflight is CPU-only", False, "torch sees CUDA"))
    tv = pr.get("torch_version_0150")
    rows.append(("torch == 0150 torch", c.selftest_mode() or tv == torch.__version__, f"{torch.__version__} vs {tv}"))
    import lineage0189d as L
    import sslw0189d as W
    f, e = c.FOLDS[0], c.enc_names()[0]
    try:
        a_ = W.load_ckpt(c.B(L.ckpt_rel("B1", f, e, 56), "final.pt"))
        b_, _j = L.hist150(f, e, 56)
        r = L.pair_row(f"sanity B1 s56 {f}/{e} vs 0150", a_, b_)
        rows.append((r["cell"], r["verdict"] == "EXACT", f"{r['verdict']} max|d| {r['tensor_max_abs']} sha {r['sha256_a'][:12]}"))
    except (OSError, KeyError) as ex:
        rows.append(("sanity B1 s56 vs 0150", False, f"{type(ex).__name__}"))
    nv = sum(1 for r in rows if r[0].startswith("vendor "))
    vbad = [r for r in rows if r[0].startswith("vendor ") and not r[1]]
    print(f"preflight {'ok  ' if not vbad else 'FAIL'} vendor md5 vs pins_A1: {nv - len(vbad)}/{nv}")
    for name, ok, det in rows:
        if not name.startswith("vendor ") or not ok:
            print(f"preflight {'ok  ' if ok else 'FAIL'} {name}: {det}")
    if a.probe:
        print("PROBE: nothing written")
        return 3
    if c.P().exists() and not a.resume:
        c.refuse("ROOT exists (fresh ROOT required; use --resume only to continue a stopped run)", 4)
    if a.resume and not c.P().exists():
        c.refuse("--resume but ROOT missing", 5)
    bad = [r for r in rows if not r[1]]
    if bad:
        c.refuse(f"preflight failed ({len(bad)}): {[b[0] for b in bad[:6]]}", 7)
    print("preflight OK")
    return 0


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "prep", "refgate", "parity_reuse", "devcheck", "pretrain", "parity_b1",
                                    "parity_b2", "embed", "check_emb", "heads", "score", "sched"])
    for k in ("--split", "--d150", "--d160", "--demo", "--score-pool", "--lotus-metric", "--a1-oof", "--blend",
              "--retrain"):
        ap.add_argument(k, default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--accept-pass-tol", action="store_true")
    ap.add_argument("--group", choices=["b1", "b2"], default="b1")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--queue-mode", choices=["concurrent", "serial"], default="concurrent")
    ap.add_argument("--parallel", type=int, default=1)               # devcheck: processes per VRAM estimate
    ap.add_argument("--max-concurrent", type=int, default=2)        # sched: b2 cap (b1 / serial always 1)
    ap.add_argument("--poll-s", type=float, default=60.0)           # sched: VRAM re-check interval
    ap.add_argument("--start-gap-s", type=float, default=90.0)      # sched: wait after a start before the next check
    ap.add_argument("--job", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-cpu-fallback", action="store_true")
    ap.add_argument("--allow-cpu-b1", action="store_true")
    a = ap.parse_args(argv)
    if a.score_pool:
        sys.path.insert(0, str(Path(a.score_pool).resolve().parent))
    if a.cmd == "preflight":
        return cmd_preflight(a)
    if a.cmd == "sched":
        import sched0189d as SD
        return SD.cmd_sched(a)
    if a.cmd in ("devcheck", "pretrain"):
        import pretrain0189d as PT
        return {"devcheck": PT.cmd_devcheck, "pretrain": PT.cmd_pretrain}[a.cmd](a)
    import steps0189d as S
    if a.cmd in ("check_emb", "heads"):
        import fit0189d as FT
        return {"check_emb": FT.cmd_check_emb, "heads": FT.cmd_heads}[a.cmd](a)
    if a.cmd == "score":
        import score0189d as SC
        return SC.cmd_score(a)
    return {"prep": S.cmd_prep, "refgate": S.cmd_refgate, "parity_reuse": S.cmd_parity_reuse, "parity_b1": S.cmd_parity_b1,
            "parity_b2": S.cmd_parity_b2, "embed": S.cmd_embed}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
