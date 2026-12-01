"""0200 selftest units (rnd 2026-11-05 UTC+8)."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rc_of(fn, *a, **k):
    try:
        fn(*a, **k)
    except SystemExit as e:
        return e.code
    return 0


def run_units(check, st):
    import importlib, sys
    os.environ["LOTUS_0200_SELFTEST"] = "1"
    os.environ["LOTUS_0200_SELFTEST_ROOT"] = str(st)
    for m in ("core0200", "stats0200", "inputs0200", "heads0200"):
        sys.modules.pop(m, None)
    c = importlib.import_module("core0200")
    S = importlib.import_module("stats0200")
    # U1 verdict (i)/(ii)
    V = S.verdicts
    cases = [((0.01, -0.01, 0.05, 0.0), "HOLD", "KILL"), ((0.01, -0.05, 0.05, 0.0), "KILL", "KILL"),
             ((0.01, -0.05, 0.05, 0.06), "HOLD", "KILL"), ((0.02, 0.01, 0.03, -0.5), "HOLD", "WIN"),
             ((-0.01, -0.03, 0.06, 0.0), "KILL", "KILL"), ((0.0, -0.02, 0.04, 0.0), "KILL", "KILL")]
    ok = all(V(*a)["verdict_relayed"] == h and V(*a)["verdict_reference"] == w for a, h, w in cases)
    ok &= V(0.01, -0.01, 0.05, 0.0)["verdict_relayed_label"] == "rule as relayed by Head"
    check("U1 softgate HOLD + WIN/KILL reference truth table", ok)
    # U2 choose_k2 boundaries (iii)
    C = S.choose_k2
    rows = [
        ((-0.01, 0.01), "K2"),   # boundary delta == -0.01 and lo > 0
        ((-0.0100001, 0.01), "K1"),
        ((0.0, 0.0), "K1"),      # lo not > 0
        ((0.05, 0.001), "K2"),
        ((-0.005, -0.001), "K1"),
        ((None, 0.01), "K1"),
        ((0.0, None), "K1"),
    ]
    ok = all(C(d, lo)["chosen"] == want for (d, lo), want in rows)
    check("U2 K2-vs-K1 rule (iii) boundaries (delta>=-0.01 AND lo_dS0001>0)", ok, str([C(d, lo)["chosen"] for (d, lo), _ in rows]))
    # U3 fuse
    a = np.array([0.2, np.nan, 0.9]); b = np.array([0.4, 0.6, np.nan])
    f = S.fuse2(a, b)
    check("U3 fuse2 = 0.5*imp(a)+0.5*imp(b) (NaN->0.5)", np.allclose(f, [0.3, 0.55, 0.7]))
    # U4 feature / input guards
    bad = ["age", "sex", "BMI", "race", "label", "y", "site", "ICD", "icd10"]
    check("U4 feature guard refuses clinical tokens", all(rc_of(c.assert_features, [n]) == 2 for n in bad))
    check("U4 input guard accepts rB / refuses age", rc_of(c.assert_inputs, ["rB"]) == 0 and
          rc_of(c.assert_inputs, ["age"]) == 2)
    # U5 output guard
    d = st / "root" / "unit"
    n5 = "9" + "5"
    texts = ["CI" + n5, n5 + "%", "N" + "I flag", "non-" + "inferior", "97.5 %", "sub-S0001X0000_ses-1"]
    c.set_ids(["sub-S0001X0000_ses-1"])
    rcs = [rc_of(c.write_text_once, d / f"u5_{i}.txt", t) for i, t in enumerate(texts)]
    check("U5 output guard: 95 / NI / non-inf / night id -> rc 4", all(r == 4 for r in rcs), str(rcs))
    check("U5 write-once + write outside ROOT",
          (c.write_text_once(d / "ok.txt", "CI80 CI90 ok\n") or True) and
          rc_of(c.write_text_once, d / "ok.txt", "x") == 4 and
          rc_of(c.write_text_once, st / "in" / "D" / "x.txt", "x") == 2)
    # U6 keep strips 95
    ct = {"delta_ssm": 0.1, "ci80": [0, 1], "ci90": [0, 1], "ci_low80": 0, "ci_high80": 1, "n_boot_used": 5,
          "ci" + n5: [0, 1], "p_one_sided": 0.1, "verdict_CI80": "x",
          "per_site_delta": {"S0001": {"point": 0.1, "ci80": [0, 1], "ci90": [0, 1], "ci" + n5: [0, 1]}}}
    k = S.keep(ct)
    check("U6 keep() strips 95-level / p_one_sided / helper verdict", not re.search(n5 + "|p_one|verdict", str(k)))
    # U7 hygiene
    pat = re.compile(r"(\brm\s+-|\bunlink\(|rmtree|shutil\.move|os\.rename|os\.replace|os\.remove|\bmv\s|"
                     r"(?<![A-Za-z_.])hash\(|np\.random\.(seed|rand|normal|choice|default_rng\(\d)|matplotlib)")
    hits = []
    for p in sorted(HERE.glob("*")):
        if p.suffix in (".py", ".sh") and p.name not in ("selftest_units0200.py", "selftest0200.py"):
            for i, ln in enumerate(p.read_text().splitlines()):
                if pat.search(ln) and not ln.lstrip().startswith("#"):
                    hits.append(f"{p.name}:{i+1}")
    rngs = [p.name for p in HERE.glob("*.py")
            if "default_rng(" in p.read_text() and p.name not in ("core0200.py", "selftest_units0200.py", "synth0200.py",
                                                                   "selftest0200.py")]
    check("U7 no rm/mv/hash(/legacy RNG/matplotlib in package code", not hits and not rngs, str(hits[:5] + rngs))
    # U8 sizes / DESIGN locked
    sizes = {p.name: p.stat().st_size for p in HERE.iterdir() if p.is_file()}
    # 15 KB package-file cap (DESIGN/pins_design locked-exempt; ADDENDUM may be present)
    exempt = ("DESIGN.md", "pins_design.json")
    big = [k for k, v in sizes.items() if v > 15360 and k not in exempt]
    check("U8 top-level files <=15 KB (DESIGN/pins_design exempt)", not big, str(big))
    dm = hashlib.md5((HERE / "DESIGN.md").read_bytes()).hexdigest()
    check("U8 DESIGN.md md5 == LOCKED 08045d03", dm == "08045d0340928412ec62a0071201ba3b", dm)
    pd = hashlib.md5((HERE / "pins_design.json").read_bytes()).hexdigest()
    check("U8 pins_design.json md5 == LOCKED a7424aed", pd == "a7424aedf6ac8d986741d29f51746ecf", pd)
    # U9 vendor == 0199 vendor
    import filecmp
    sealed = Path("/workspace/rnd/stage/0199_diag_0189_r1_r1/vendor")
    allf = [str(p.relative_to(HERE / "vendor")) for p in (HERE / "vendor").rglob("*") if p.is_file()]
    _, mism, err = filecmp.cmpfiles(str(HERE / "vendor"), str(sealed), allf, shallow=False)
    check("U9 vendor/ byte-identical to sealed 0199 vendor", not mism and not err, f"{len(allf)} files")
    # U10 compile
    errs = []
    for p in sorted(HERE.glob("*.py")):
        try:
            compile(p.read_text(), str(p), "exec")
        except SyntaxError as e:
            errs.append(f"{p.name}:{e}")
    check("U10 compile all package .py", not errs, "; ".join(errs))
    # U11 exhaustive k*=0 when delta<=0
    D = np.zeros((2, 2)); comp = np.ones((2, 2))
    check("U11 exhaustive returns k=0 when delta<=0", S.exhaustive(D, comp, 2, "any") == 0)
    # U12 world() site decode: uint8[N,5] / 1-D str / object -> 1-D str; bad shapes refuse
    I = importlib.import_module("inputs0200")
    labels = ["S0001", "I0006", "I0002", "S0001"]
    u8 = np.asarray(labels, dtype="U5").astype("S5").view(np.uint8).reshape(-1, 5)
    s1 = I.decode_site(u8)
    s2 = I.decode_site(np.asarray(labels))
    s3 = I.decode_site(np.asarray(labels, dtype=object))
    ok = (s1.ndim == 1 and s2.ndim == 1 and s3.ndim == 1
          and list(s1) == labels and list(s2) == labels and list(s3) == labels)
    # confirm the fail1 bug path: kind 'u' must NOT go through astype(str)
    bad_mask = (u8.astype(str) == "S0001")  # 2-D if wrongly decoded
    ok &= getattr(bad_mask, "ndim", 0) == 2 and s1.ndim == 1
    check("U12 decode_site uint8[N,5] / str1d / object -> 1-D; uint8 not astype(str)", ok,
          f"s1={s1[:2]} bad_mask.ndim={getattr(bad_mask, 'ndim', None)}")
    # refuse unknown site label via world() asserts: craft npz under st and patch load
    bad_site = I.decode_site(np.asarray(["ZZZZZ", "S0001"], dtype="U5").astype("S5").view(np.uint8).reshape(-1, 5))
    check("U12 decode_site returns labels even if not in SITES (assert is in world())",
          list(bad_site) == ["ZZZZZ", "S0001"])
