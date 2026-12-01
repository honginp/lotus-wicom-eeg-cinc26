"""0150 core 1.0.0 (rnd 2026-10-27 UTC+8): constants, guards, inductive ranks, blends, write-once I/O.

DESIGN.rnd.md (LOCKED, md5 c685e45b...). Algorithms for the EEG cache, SSL encoder and attention head live in cache_0150.py,
ssl0150.py and head0150.py; O1 fit-set reconstruction in o1_0150.py; the CLI in run_0150.py.
Reuse: ci_eval.py / oofgate.py / core0148.py / core0149.py / upvk8_0149.py / vendor/ / vendor_0146v4/ are byte copies of the
0149 package (md5 pinned in BYTE_COPIES and re-checked at every run). Statistics (within-site paired bootstrap draws,
one-sided p, Holm, ci_eval outcome) are core0149's functions called unchanged; Holm k = len(family) = 4 here.
No record-level I/O on the box: every per-night file goes under ALLOWED_ROOT (server) and every aggregate JSON is
night-ID free (refused otherwise).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core0149 as cc49  # noqa: E402  (byte copy; statistics + pair builder + O1 unit definitions)
import oofgate as og  # noqa: E402

VERSION = "0150 core 1.0.0"
EXP = "0150"
DESIGN_MD5 = "c685e45b7f6c071d1071aa7814b63f49"
SITES = cc49.SITES
DIRECTION_SITES = cc49.DIRECTION_SITES
SEEDS = (56, 57, 58)
SPLIT_MD5 = cc49.SPLIT_MD5
BOOT_SEED = cc49.BOOT_SEED
N_BOOT = cc49.N_BOOT
HOLM_ALPHA = 0.025
HOLM_K = 4
HOLM_THRESHOLDS = tuple(HOLM_ALPHA / (HOLM_K - r) for r in range(HOLM_K))   # 0.00625 0.008333 0.0125 0.025
W_A, W_B = 0.6, 0.4                         # blend rF = 0.6 rA + 0.4 rB (Head 8: 0.4 locked)
LAMBDA_PAIR = 0.2                           # B-ours mixed head (= 0149 C3)
PAIR_GAP = 2.0
# EEG input (DESIGN 3.5)
CHANNELS = ("C3-M2", "C4-M1", "O1-M2", "O2-M1")
FS = 64
EPOCH_S = 30
EPOCH_LEN = FS * EPOCH_S                    # 1920
N_SEL = 128
STAGE_QUOTA = (26, 26, 26, 25, 25)          # W N1 N2 N3 REM (25/26 each; sum 128)
STAGES = ("W", "N1", "N2", "N3", "REM")
MIN_USABLE = 64                             # < 64 usable epochs -> rB := rA
CLIP = 20.0
MAD_K = 1.4826
EPOCHS_PER_WINDOW = 10                      # SleepFM 300-s window = 10 epochs (B-SFM shares the selected epochs)
# encoder ensembles (DESIGN 3.5 / 3.4)
STRENGTHS = ("weak", "strong")
ALPHAS = (0.1, 0.3, 1.0)
ENC_SSL = tuple({"name": f"{st}_a{a}", "strength": st, "alpha": a, "init_offset": 0} for st in STRENGTHS for a in ALPHAS)
ENC_NOAUX = tuple({"name": f"{st}_noaux_i{o}", "strength": st, "alpha": 0.0, "init_offset": o}
                  for st in STRENGTHS for o in (0, 1, 2))
ENC_RAND = tuple({"name": f"rand_i{o}", "strength": None, "alpha": None, "init_offset": o} for o in range(6))
ENCODERS = {"ssl": ENC_SSL, "noaux": ENC_NOAUX, "rand": ENC_RAND}
# branches: (encoder family, head loss)
BRANCH_HEADS = {"ssl": ("bours", "fb"), "noaux": ("bnoaux",), "rand": ("brand",), "sfm": ("bsfm",)}
HEAD_LOSS = {"bours": "mixed", "fb": "pairwise", "bnoaux": "mixed", "brand": "mixed", "bsfm": "mixed"}
BRANCH_ARM = {"bours": "B-ours", "fb": "F-B", "bnoaux": "B-noaux", "brand": "B-RAND", "bsfm": "B-SFM"}
BLEND_ARM = {"bours": "K", "fb": "F-blend", "brand": "blend(O1,B-RAND)", "bsfm": "blend(O1,B-SFM)",
             "bnoaux": "blend(O1,B-noaux)"}
HOLM_FAMILY = (("a1", "blend(O1,B-RAND)", "SSL vs random init"), ("a2", "blend(O1,B-SFM)", "SSL vs frozen SleepFM"),
               ("a3", "O1", "Branch B adds to O1"), ("a4", "blend(O1,B-noaux)", "staging auxiliary task"))
LN128 = float(np.log(128.0))                # 4.852 (max attention entropy)
COLLAPSE_MAX_W = 0.9

BYTE_COPIES = {"ci_eval.py": "6468699f321adbff3908b2301317e6f7", "oofgate.py": "7f479f467d13d4796fc3b13b07ef4d71",
               "core0148.py": "86163993eba218befa2ad513c848a426", "core0149.py": "f404c0e26549a15a9c0b65c5c27909f0",
               "upvk8_0149.py": "76f9c85b2f98c06560e9f56a3a40ff5e",
               "vendor_0146v4/extract_0146.py": "27d846c1f0291b5d566a6a9b744e00af",
               "vendor_0146v4/edf0146.py": "cb834a5c9678937a1ede047ebbfdd949",
               "vendor_0146v4/oofgate.py": "7f479f467d13d4796fc3b13b07ef4d71",
               "vendor_0146v4/ALIGNMENT_RULE.rnd.md": "ab89acf6aca6a8976d30a6e4fac21733"}

# Server roots: defined ONLY here; every entry point (run_0150 and all modules) reads c50.ALLOWED_ROOT / ALLOWED_TMP_ROOT.
ALLOWED_ROOT = "/media/user/d/HONGYI/0150_ssl_siren_r2"
ALLOWED_TMP_ROOT = "/media/user/d/HONGYI/tmp/0150_ssl_siren_r2"
# Server interpreter + where its torch comes from (documented, deliberate; see OPEN_QUESTIONS "torch origin"):
# the r8-sklearn161-compat venv has NO torch of its own. Its site-packages holds the 85-byte file
# lotus_shared_encoder_readonly.pth (sha256 ed373ed9..., recorded by the Lotus R8 rebind checkpoint) whose single line is
# the encoder-sleepfm venv's site-packages; site.py appends that line to sys.path at start-up, so `import torch`
# resolves to the encoder-sleepfm torch 2.0.1+cu117. Nothing in this package adds that path.
SERVER_PY_PREFIX = "/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat"
TORCH_EXPECT = {"site_packages": "/home/user/Hongyi/lotus-analyst26/.venv-encoder-sleepfm/lib/python3.10/site-packages",
                "version": "2.0.1+cu117", "pth_name": "lotus_shared_encoder_readonly.pth",
                "pth_sha256": "ed373ed931cd5dc3f439865bedb65201674cabd582d1e56ed063ff1548fa13d8"}
FORBIDDEN_ROOTS = ("/home/user/Hongyi",)
EXPECT_TEST = {"S0001": 815, "I0006": 189, "I0002": 47}
EXPECT_POS = {"S0001": 53, "I0006": 20, "I0002": 7}
EXPECT_VAL = {"S0001": 23, "I0006": 86, "I0002": 100}


# ------------------------------------------------------------------ integrity / env
def md5_file(path) -> str:
    return og.md5_file(path)


def check_integrity() -> dict[str, Any]:
    bad = {f: m for f, m in BYTE_COPIES.items() if md5_file(HERE / f) != m}
    if bad:
        og.refuse(f"byte copies changed: {sorted(bad)}")
    cc49.check_reuse_integrity()
    return {"byte_copies": len(BYTE_COPIES), "vendor_pins": "31/31"}


def env_flag(name: str) -> bool:
    return os.environ.get(name) == "1"


def selftest_mode() -> bool:
    return env_flag("LOTUS_0150_SELFTEST")


def check_bytecode():
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1" and not sys.dont_write_bytecode:
        og.refuse("run with python -B or PYTHONDONTWRITEBYTECODE=1")


def night_seed(night_id: str, salt: str = "0150-select") -> int:
    """Deterministic per-night sampling seed (DESIGN 3.5); never printed."""
    return int(hashlib.md5(f"{salt}|{night_id}".encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------ path guards (as 0149)
def _real(p):
    return Path(os.path.realpath(os.path.abspath(str(p))))


def inside(p, root):
    p, root = _real(p), _real(root)
    return p == root or root in p.parents


def check_out(p, what="--out", must_not_exist=True):
    if any(inside(p, f) for f in FORBIDDEN_ROOTS):
        og.refuse(f"{what} lies under a forbidden root (/home/user/Hongyi)")
    if not inside(p, ALLOWED_ROOT) or _real(p) == _real(ALLOWED_ROOT):
        og.refuse(f"{what} must lie inside {ALLOWED_ROOT}")
    if must_not_exist and os.path.lexists(p):
        og.refuse(f"{what} already exists (no overwrite)", 4)
    if inside(p, HERE) and _real(HERE) != _real(ALLOWED_ROOT):
        og.refuse(f"{what} inside the package folder")


def check_tmp():
    t = os.environ.get("TMPDIR")
    if not t or not inside(t, ALLOWED_TMP_ROOT):
        og.refuse(f"TMPDIR must be set and lie under {ALLOWED_TMP_ROOT}")
    if _real(tempfile.gettempdir()) != _real(t):
        og.refuse("tempfile.gettempdir() != TMPDIR")
    if inside(t, HERE) or inside(t, ALLOWED_ROOT):
        og.refuse("TMPDIR must lie outside every package / run folder")


def check_in_root(p, what):
    if not inside(p, ALLOWED_ROOT):
        og.refuse(f"{what} must lie inside {ALLOWED_ROOT}")


# ------------------------------------------------------------------ write-once I/O
def save_new_npz(path, **arrays) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(path, "xb")
    except FileExistsError:
        og.refuse(f"server-side file {path.name} already exists", 4)
    with f:
        np.savez_compressed(f, **arrays)
    return md5_file(path)


def write_json_new(path, obj, forbidden_ids=()):
    obj = og.clean(obj)
    cc49.refuse_ids_in_obj(obj, list(forbidden_ids))
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    og.assert_no_ids(raw, forbidden_ids)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
    except FileExistsError:
        og.refuse(f"aggregate JSON already exists: {path.name}", 4)


def write_once_torch(path, obj) -> str:
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fh = open(path, "xb")
    except FileExistsError:
        og.refuse(f"checkpoint exists: {path.name}", 4)
    with fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    return md5_file(path)


# ------------------------------------------------------------------ split
def load_split_checked(path):
    sp = og.load_split(path)
    r = sp["rounds"]
    got = {s: len(r[s]["test"]) for s in SITES}
    if got != EXPECT_TEST:
        og.refuse(f"split test sizes {got} != {EXPECT_TEST}")
    gv = {s: len(r[s]["val"]) for s in SITES}
    if gv != EXPECT_VAL:
        og.refuse(f"split val sizes {gv} != {EXPECT_VAL}")
    return sp


def all_nights(sp) -> list[tuple[str, str]]:
    return [(n, s) for s in SITES for n in sp["rounds"][s]["test"]]


def fold_lists(sp, fold):
    r = sp["rounds"][fold]
    fit = list(r["train"]) + list(r["val"])
    return fit, list(r["test"])


def load_labels(path, md5, sp):
    """Labels / ages / sites from the md5-pinned 0148 A1 OOF (same source the score uses). Returns dict by night id."""
    if not Path(path).is_file():
        og.refuse("--a1-oof not found")
    if md5_file(path) != md5:
        og.refuse("0148 A1 OOF md5 != --a1-oof-md5")
    z = np.load(path, allow_pickle=False)
    if {"night_ids", "p_ci", "y", "age", "site"} - set(z.files):
        og.refuse("A1 OOF lacks keys")
    ids = [str(x) for x in z["night_ids"].tolist()]
    order = [n for n, _ in all_nights(sp)]
    if len(set(ids)) != len(ids) or set(ids) != set(order):
        og.refuse("A1 OOF night set != split test lists")
    lab = {n: (int(y), float(a), str(s)) for n, y, a, s in zip(ids, z["y"].tolist(), z["age"].tolist(),
                                                                 np.asarray(z["site"]).astype(str).tolist())}
    pos = {s: sum(lab[n][0] for n, ss in all_nights(sp) if ss == s) for s in SITES}
    if pos != EXPECT_POS:
        og.refuse(f"CI+ per site {pos} != {EXPECT_POS}")
    return lab


# ------------------------------------------------------------------ inductive percentile ranks + blend
def pct_rank(x, ref) -> np.ndarray:
    """Percentile of each x within the reference (fit-set) distribution: (#ref < x + 0.5 #ref == x) / n_ref.
    Depends only on x and ref (never on the other test nights)."""
    ref = np.sort(np.asarray(ref, np.float64))
    if ref.size == 0 or not np.isfinite(ref).all():
        raise ValueError("reference distribution empty / nonfinite")
    x = np.asarray(x, np.float64)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + 0.5 * (hi - lo)) / ref.size


def branch_rank(test_scores, fit_scores) -> tuple[np.ndarray, np.ndarray]:
    """test_scores [n_te, E, S], fit_scores [n_fit, E, S] (NaN rows = unusable nights, excluded from the reference).
    -> rB [n_te] (mean over seeds of the E-encoder mean rank), per-seed [S, n_te]. NaN where the test night is unusable."""
    te = np.asarray(test_scores, np.float64)
    fi = np.asarray(fit_scores, np.float64)
    n_te, E, S = te.shape
    per_seed = np.full((S, n_te), np.nan)
    ok = np.isfinite(te).all(axis=(1, 2))
    for s in range(S):
        acc = np.zeros(n_te)
        for e in range(E):
            ref = fi[:, e, s]
            ref = ref[np.isfinite(ref)]
            r = np.full(n_te, np.nan)
            r[ok] = pct_rank(te[ok, e, s], ref)
            acc += r
        per_seed[s] = acc / E
    return per_seed.mean(axis=0), per_seed


def blend(rA, rB) -> tuple[np.ndarray, np.ndarray]:
    """rF = 0.6 rA + 0.4 rB; nights with rB = NaN (unusable waveform) keep rA (rB := rA). Returns (rF, replaced mask)."""
    rA = np.asarray(rA, np.float64)
    rB = np.asarray(rB, np.float64)
    rep = ~np.isfinite(rB)
    rBf = np.where(rep, rA, rB)
    return W_A * rA + W_B * rBf, rep


def safe_scorer(fn):
    def f(y, p, a):
        y = np.asarray(y, int)
        if y.size == 0 or y.min() == y.max():
            return None
        try:
            return float(fn(y, p, a))
        except ZeroDivisionError:
            return None
    return f


# ------------------------------------------------------------------ torch origin (env-probe; server interpreter only)
def torch_origin(torch_mod=None, prefix=None, site_dirs=None) -> dict:
    """Where torch was imported from + the .pth that put it on sys.path. On the server interpreter (sys.prefix ==
    SERVER_PY_PREFIX) torch must resolve under TORCH_EXPECT['site_packages'] with version TORCH_EXPECT['version'] and the
    pinned .pth must be present with its sha256; any difference -> 'mismatch' (env-probe hard blocker). Elsewhere (box
    selftest) the check is reported as not applicable."""
    import hashlib
    import site
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    prefix = os.path.realpath(sys.prefix if prefix is None else prefix)
    tf = os.path.realpath(getattr(torch_mod, "__file__", "") or "")
    dirs = list(site.getsitepackages() if site_dirs is None else site_dirs)
    pths = []
    for d in dirs:
        for q in sorted(Path(d).glob("*.pth")) if Path(d).is_dir() else []:
            txt = q.read_bytes()
            pths.append({"file": str(q), "sha256": hashlib.sha256(txt).hexdigest(), "bytes": len(txt),
                         "adds": [ln.strip() for ln in txt.decode("utf-8", "replace").splitlines()
                                  if ln.strip() and not ln.startswith(("#", "import"))]})
    own = [d for d in dirs if Path(d, "torch", "__init__.py").is_file()]
    out = {"torch_file": tf, "torch_version": getattr(torch_mod, "__version__", None), "sys_prefix": prefix,
           "interpreter_site_packages": dirs, "torch_in_own_site_packages": own,
           "pth_adding_torch": [p for p in pths if any(Path(a, "torch", "__init__.py").is_file() for a in p["adds"])],
           "server_interpreter": prefix == os.path.realpath(SERVER_PY_PREFIX)}
    if not out["server_interpreter"]:
        out["check"] = "n/a (not the pinned server interpreter)"
        return out
    exp = TORCH_EXPECT
    pin = [p for p in pths if Path(p["file"]).name == exp["pth_name"]]
    ok = (tf.startswith(os.path.realpath(exp["site_packages"]) + "/torch/")
          and out["torch_version"] == exp["version"] and len(pin) == 1 and pin[0]["sha256"] == exp["pth_sha256"]
          and not own)
    out["check"] = "ok" if ok else "mismatch"
    out["expected"] = exp
    return out
