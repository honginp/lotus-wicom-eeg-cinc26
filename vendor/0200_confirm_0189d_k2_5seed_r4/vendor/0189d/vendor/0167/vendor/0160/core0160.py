"""0160 core (rnd 2026-10-30 UTC+8): F-B head learning curve via CPU re-embedding from the 0150 checkpoints.

THE ONE definition of 0160 constants, server defaults, md5 pins, guards (bytecode, nice, TMPDIR, CPU-only, threads,
workers), the PERMANENT date/follow-up ban (Hongi t146u; rc 8), write-once I/O and the night-id refusal for
aggregate outputs. Imports only numpy + stdlib, so it can be imported before torch / any vendored module.
DESIGN: DESIGN_0160_FB_LC_2026-10-30.rnd.md (same folder). DESCRIPTIVE, NO GATE (rc 7 = reproduction stop only).
Never deletes, moves or overwrites anything.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

CUDA_AT_IMPORT = os.environ.get("CUDA_VISIBLE_DEVICES", None)     # captured before torch / vendored code can touch it

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
V150 = HERE / "vendor" / "0150"
V159 = HERE / "vendor" / "0159"
VERSION = "0160 core 1.0.0"
EXP = "0160_fb_lc_r1"
LABEL = "NOT LIKE-FOR-LIKE vs 0150"
CAVEAT = ("NOT LIKE-FOR-LIKE vs 0150: 0150 F-B trained its head on BOTH training sites per LOSO fold with an encoder "
          "pretrained on those sites; here the head trains on S0001 (sub)samples only and the encoder is FROZEN from "
          "0150 fold T, so it already saw (unlabelled) all S0001 nights and the other non-target site. Head-only "
          "learning curve with a full-data encoder; range 204-815 S0001 nights vs SIREN 5123; no extrapolation; "
          "I0006 has 20 positives, I0002 7.")

SITES = ("S0001", "I0006", "I0002")
TARGETS = ("I0006", "I0002")
REF_FOLDS = ("I0006", "I0002", "S0001")
THREADS_PER_WORKER = 4            # = 0150 OMP_NUM_THREADS (bit-parity with 0150 Step 5)
MAX_WORKERS = 3                   # 3 x 4 = 12 torch threads max
MAX_TOTAL_THREADS = 12
N_BOOT, BOOT_SEED = 2000, 20261021

# ---- reproduction tolerances (DESIGN 5, locked before any number) ----
TOL_SSM = 0.01
TOL_SITE = 0.02
TOL_EMB_REL = 1e-2
SCORER_TOL = 1e-12                # recomputed 0150 F-B auroc vs score_0156.json values (scorer drift check)

# ---- server defaults (LAUNCH.sh may override by env; md5s are always enforced) ----
SERVER = {
    "root": "/media/user/d/HONGYI/0160_fb_lc_r1",
    "tmp_root": "/media/user/d/HONGYI/tmp/0160_fb_lc_r1",
    "python": "/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python",
    "d150": "/media/user/d/HONGYI/0150_ssl_siren_r2",
    "r159": "/media/user/d/HONGYI/0159_lc_r1",
    "split": "/media/user/d/HONGYI/splits/main_loso_v1.json",
    "demo": "/media/user/d/HONGYI/DATASET/cinc_small_training/demographics.csv",
    "score_pool": "/media/user/d/HONGYI/matcha_loso/score_pool.py",
    "lotus_metric": "/home/user/Hongyi/lotus-analyst26/scripts/lotus_metric.py",
    "a1_oof": "/media/user/d/HONGYI/0148_lotus_v1/work/run_a1/preds/A1/oof_1051.npz",
}

# ---- md5 pins (production). Sources in pins.json ("sources"). ----
PINS = {
    "split_md5": "f3e59ce870f1340759bc3ec675f27c40",
    "demo_md5": "0a1e37f5d2b59cdc9325e637638df716",
    "score_pool_md5": "6776db45399664729c1dd06cf77b4568",
    "lotus_metric_md5": "92de55dcc4ece51e7b8b64e07dea44c1",
    "ci_eval_md5": "6468699f321adbff3908b2301317e6f7",
    "a1_oof_md5": "9e55fbd766f48fa7cd8a173386e03c95",
    "blend_md5": "0e37828edc233d010bdd56a252eda54e",
    "manifest_md5": "ed2d123e2d7caca429824ef8c8f6356b",
    "heads_md5": {"I0006": "9d9633a294ac17333cef18a47552b561", "I0002": "1d5bd2ae4560acb32fd4e6293ada4752",
                  "S0001": "4d445c109a8b18b758e528fd58e663a5"},
    "lc0159_wake_md5": {
        "f025_s159001": "3f6022f7c1f4eee182789416dd41487e", "f025_s159002": "54307ec936b01b71a5c8af9969db55ca",
        "f025_s159003": "32aa9d45cf1b8575f2821e87172f7418", "f050_s159001": "add1291fe1e1b0e56771e15af29a6492",
        "f050_s159002": "613ea70e42e7fa2994f86b8cbad69a92", "f050_s159003": "4833ced6e6bf74cf7a73828e348246f9",
        "f075_s159001": "a7716b82dafff4d2e1a143e312a4227e", "f075_s159002": "e1864688ad36ef63f08c55fe4cf15e33",
        "f075_s159003": "62c0df3f2cc50aecbeb6a870b631b92b", "f100": "90e40a617610ce5c0e94ccc3f77fdb80"},
    "expect_test": {"S0001": 815, "I0006": 189, "I0002": 47},
    "expect_pos": {"S0001": 53, "I0006": 20, "I0002": 7},
    "expect_val": {"S0001": 23, "I0006": 86, "I0002": 100},
    # 0150 F-B (blend_0150.npz rB__fb, NaN -> 0.5) as scored by 0156 (box copy score_0156.json md5 40efe3fc...)
    "fb0150": {"ssm": 0.776075151363835, "I0006": 0.7413394919168591, "I0002": 0.8108108108108109,
               "S0001": 0.5297073933437569},
    "lc_n_fit": {"0.25": [204, 13], "0.5": [408, 27], "0.75": [612, 40], "1.0": [815, 53]},
    "torch_version": "2.0.1+cu117",
}

SELFTEST_ENV, SELFTEST_ROOT_ENV, SELFTEST_PINS_ENV = "LOTUS_0160_SELFTEST", "LOTUS_0160_SELFTEST_ROOT", "LOTUS_0160_SELFTEST_PINS"
FOREIGN_SELFTEST_ENVS = ("LOTUS_0159_SELFTEST", "LOTUS_0159_SELFTEST_ROOT", "LOTUS_0159_SELFTEST_PINS",
                         "LOTUS_0156_SELFTEST", "LOTUS_0156_SELFTEST_ROOT", "LOTUS_0156_SELFTEST_PINS",
                         "LOTUS_0150_SELFTEST")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def refuse(msg, rc=2):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


# ------------------------------------------------------------------ selftest mode (synthetic only)
def selftest_mode() -> bool:
    return os.environ.get(SELFTEST_ENV) == "1"


def _apply_selftest_pins():
    if not selftest_mode():
        for k in (SELFTEST_ROOT_ENV, SELFTEST_PINS_ENV) + FOREIGN_SELFTEST_ENVS:
            if os.environ.get(k):
                refuse(f"{k} is set outside the 0160 selftest (production must not run in a selftest mode)")
        return
    st = os.environ.get(SELFTEST_ROOT_ENV, "")
    if not st or os.path.realpath(st).startswith("/media/"):
        refuse("selftest mode needs a scratch LOTUS_0160_SELFTEST_ROOT outside /media")
    pins = json.loads(Path(os.environ[SELFTEST_PINS_ENV]).read_text())
    for k in PINS:
        if k in pins:
            PINS[k] = pins[k]


_apply_selftest_pins()


def roots():
    if selftest_mode():
        st = os.environ[SELFTEST_ROOT_ENV]
        return str(Path(st) / "root"), str(Path(st) / "tmp")
    return (os.environ.get("ROOT_0160", SERVER["root"]), os.environ.get("TMPR_0160", SERVER["tmp_root"]))


def P(*parts) -> Path:
    return Path(roots()[0]).joinpath(*parts)


def _real(p) -> str:
    return os.path.realpath(os.path.abspath(str(p)))


def inside(p, root) -> bool:
    a, r = _real(p), _real(root)
    return a == r or a.startswith(r.rstrip("/") + "/")


# ------------------------------------------------------------------ PERMANENT BAN (Hongi t146u), rc 8
# Recording date / time / follow-up / visit / days metadata may never be an input. Applied to EVERY key / column of
# every input file 0160 opens (not only the consumed ones). Deliberately broad: a false positive only stops the run.
BANNED_PATTERNS = (r"date", r"creation", r"follow", r"time", r"visit", r"day", r"tte", r"event", r"year", r"month",
                   r"calendar", r"cutoff", r"era\b", r"elapsed", r"recorded_?on", r"stamp")
_BANNED_RE = re.compile("|".join(BANNED_PATTERNS), re.IGNORECASE)


def banned(names):
    return [str(n) for n in names if _BANNED_RE.search(str(n))]


def assert_no_banned(names, where):
    bad = banned(names)
    if bad:
        refuse(f"DATE/FOLLOW-UP BAN (Hongi t146u): {where} has {len(bad)} key(s)/column(s) matching banned "
               f"patterns: {bad[:10]}", 8)
    return len(list(names))


def npz_keys(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        return [n[:-4] if n.endswith(".npy") else n for n in z.namelist()]


def load_npz_checked(path, where):
    """np.load after the ban check on ALL keys of the file."""
    assert_no_banned(npz_keys(path), where)
    return np.load(path, allow_pickle=False)


# ------------------------------------------------------------------ guards
def check_cpu_env():
    if CUDA_AT_IMPORT != "" or os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        refuse('CPU ONLY: CUDA_VISIBLE_DEVICES must be set to "" at launch (another user holds the GPU)', 2)


def check_threads_env():
    for v in THREAD_VARS:
        if os.environ.get(v) != str(THREADS_PER_WORKER):
            refuse(f"{v} must be {THREADS_PER_WORKER} (0150 parity; <= {MAX_TOTAL_THREADS} threads total)", 2)


def _has_B_flag():
    """True iff the interpreter command line itself carried -B (PYTHONDONTWRITEBYTECODE alone also sets the flag)."""
    argv = list(getattr(sys, "orig_argv", []))[1:]
    for a in argv:
        if a == "-B" or (a.startswith("-") and not a.startswith("--") and len(a) > 1 and "B" in a[1:]
                         and a[1:].isalpha()):
            return True
        if not a.startswith("-"):
            break
    return False


def guards(workers=1, threads=True):
    if not (sys.flags.dont_write_bytecode and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1" and _has_B_flag()):
        refuse("run python with -B and PYTHONDONTWRITEBYTECODE=1 (no bytecode anywhere)", 2)
    if os.nice(0) < 19:
        refuse(f"niceness {os.nice(0)} < 19: launch under ionice -c3 nice -n19", 2)
    if not inside(os.environ.get("TMPDIR", "/tmp"), roots()[1]):
        refuse(f"TMPDIR must be under {roots()[1]}", 2)
    if inside(roots()[1], roots()[0]) or inside(roots()[0], roots()[1]):
        refuse("TMPDIR root and run root must not contain each other", 2)
    check_cpu_env()
    if threads:
        check_threads_env()
    w = int(workers)
    if w < 1 or w > MAX_WORKERS or w * THREADS_PER_WORKER > MAX_TOTAL_THREADS:
        refuse(f"--workers {w} outside 1..{MAX_WORKERS} (<= {MAX_TOTAL_THREADS} torch threads)", 2)
    return w


def torch_cpu_guard(torch):
    """After `import torch`: no CUDA device may be visible; thread count == THREADS_PER_WORKER."""
    check_cpu_env()
    if torch.cuda.is_available() or torch.cuda.device_count() != 0:
        refuse("CPU ONLY: torch sees a CUDA device although CUDA_VISIBLE_DEVICES is empty", 2)
    torch.set_num_threads(THREADS_PER_WORKER)
    if torch.get_num_threads() != THREADS_PER_WORKER:
        refuse("torch thread count could not be set to 4", 2)
    if not selftest_mode() and torch.__version__ != PINS["torch_version"]:
        refuse(f"torch {torch.__version__} != {PINS['torch_version']} (0150 parity needs the same torch)", 3)
    return {"torch": torch.__version__, "torch_file": getattr(torch, "__file__", None),
            "threads": torch.get_num_threads(), "cuda_available": False}


# ------------------------------------------------------------------ I/O (write-once, never delete)
def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_md5(path, want, what):
    if not Path(path).is_file():
        refuse(f"{what} not found: {path}", 5)
    got = md5(path)
    if got != want:
        refuse(f"{what} md5 {got} != pinned {want}", 3)
    return got


def check_out(p):
    root = roots()[0]
    if not inside(p, root):
        refuse(f"output outside the run root {root}", 4)
    if os.path.lexists(p):
        refuse(f"output exists (write-once): {Path(p).name}", 4)


def save_npz_once(path, **arrays) -> str:
    path = Path(path)
    check_out(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        np.savez(f, **arrays)
    return md5(path)


def save_npy_once(path, arr) -> str:
    path = Path(path)
    check_out(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        np.save(f, arr, allow_pickle=False)
    return md5(path)


ID_RE = re.compile(r"sub-[A-Za-z]\d{4}\d+|_ses-")
FORBIDDEN_KEYS = {"night_ids", "night_id", "BidsFolder", "SessionID", "BDSPPatientID", "order", "test_ids", "fit_ids"}


def refuse_ids(obj, ids=()):
    ids = set(map(str, ids))

    def walk(o):
        if isinstance(o, dict):
            if FORBIDDEN_KEYS & set(map(str, o)):
                refuse("aggregate JSON would contain a night-id key", 4)
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            if ID_RE.search(o) or o in ids:
                refuse("aggregate JSON would contain a night id", 4)
    walk(obj)


def _jd(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def write_text_once(path, text, ids=()) -> str:
    path = Path(path)
    check_out(path)
    for i in ids:
        if i in text:
            refuse("aggregate text would contain a night id", 4)
    if ID_RE.search(text):
        refuse("aggregate text would contain a night-id-like string", 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return md5(path)


def write_json_once(path, obj, ids=()) -> str:
    obj = json.loads(json.dumps(obj, default=_jd, allow_nan=True))
    refuse_ids(obj, ids)
    return write_text_once(path, json.dumps(obj, indent=1, allow_nan=True, sort_keys=True) + "\n", ids)


def read_json(path, what):
    if not Path(path).is_file():
        refuse(f"{what} missing: {path} (run the previous step first)", 5)
    return json.loads(Path(path).read_text())


def stamp():
    t = time.time()
    return (time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.gmtime(t + 8 * 3600)) + " | "
            + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)))


def log(msg):
    print(f"[{stamp()}] {msg}", flush=True)


def fitset_tags():
    """(tag, fraction, outer_seed) in 0159 order: 25/50/75 % x seeds, then 100 % once (0159 lc_0159.fit_sets)."""
    seeds = (159001, 159002, 159003)
    out = [(f"f{int(round(f * 100)):03d}_s{s}", f, s) for f in (0.25, 0.50, 0.75) for s in seeds]
    return out + [("f100", 1.0, seeds[0])]


def run_info():
    import platform
    return {"python": platform.python_version(), "numpy": np.__version__, "exp": EXP, "core": VERSION,
            "nice": os.nice(0), "threads": {v: os.environ.get(v) for v in THREAD_VARS},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "time": stamp(),
            "selftest": selftest_mode()}
