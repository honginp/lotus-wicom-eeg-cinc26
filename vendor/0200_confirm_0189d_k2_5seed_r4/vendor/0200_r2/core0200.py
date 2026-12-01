"""0200 confirm_0189d core (rnd 2026-11-05 UTC+8): constants, roots (D=0189d), pins.json + pins_run.json, guards,
write-once I/O, fuse-input / feature guard. DESIGN LOCKED 08045d03. numpy + stdlib only. Never deletes / moves /
overwrites; never signals a process; read-only on the 0189d ROOT."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

CUDA_AT_IMPORT = os.environ.get("CUDA_VISIBLE_DEVICES", None)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
VERSION = "0200 core 1.0.0"
EXP = "0200_confirm_0189d_r1"
SITES = ("S0001", "I0006", "I0002")
PRIMARY = ("I0006", "I0002")
FOLDS = ("I0006", "I0002", "S0001")
SEED = 56
SEEDS = (56, 57, 58)
ENC_NAMES = ("weak_a0.1", "weak_a0.3", "weak_a1.0", "strong_a0.1", "strong_a0.3", "strong_a1.0")
SWAD_TAG = "swad26_50"
SWAD_EPOCHS = tuple(range(26, 51, 2))
WINDOW_PRINT = "fixed 26-50"
STAGES = ("W", "N1", "N2", "N3", "REM")
HEAD_CONST = {"P4_TAU": 0.1, "P4_ALPHA": 5.0, "M_MIN": 5, "GATE_L": 8, "GATE_SEED_OFFSET": 1000003,
              "AUCM_MARGIN": 1.0, "EOA_START": 100}
N_BOOT, BOOT_SEED = 2000, 20261021
REFGATE_TOL = 1e-12
THREADS_PER_WORKER, MAX_WORKERS, MAX_THREADS = 4, 2, 8
FORBIDDEN_PGID = 95817
SELFTEST_ENV, SELFTEST_ROOT_ENV = "LOTUS_0200_SELFTEST", "LOTUS_0200_SELFTEST_ROOT"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
ROOT_KEYS = ("D",)
POSTHOC = ("DISCLOSURE: 0200 confirm_0189d is PRE-REGISTERED (DESIGN locked 2026-11-05 12:52 UTC+8) but the locked "
           "candidates K1=SWAD26_50xL2 and K2=K1+B3-SWADxL3 were named from earlier 0189c/0189e/0199c work, so every "
           "vs-F-B number is OPTIMISTIC. Seeds 56/57/58. CI80/CI90 only. No claim. ENSP=N/A (Q2). Q6 vs A1 is "
           "descriptive only and never enters a verdict.")
TRANSDUCTIVE = "TRANSDUCTIVE"
# fuse-input guard: only stored inductive score keys may enter a fuse (no clinical / label / site field ever)
INPUT_FIELDS = ("rB", "rB__fb")
BANNED_FEATURE_TOKENS = ("age", "sex", "gender", "bmi", "race", "ethnic", "ethnicity", "label", "labels", "y", "site",
                         "icd", "dx", "diag", "diagnosis", "ci", "case", "cog", "mmse", "moca", "demo", "demographics",
                         "stage", "st", "sel_stage", "ids", "night")
# output guard tokens (assembled so this file itself does not match)
_N5 = "9" + "5"
FORBIDDEN_OUT = ("CI" + _N5, "ci" + _N5, "ci_low" + _N5, "ci_high" + _N5, "FLAG_" + "NI", "non-" + "inf",
                 "non" + "inf", "97" + ".5")
_BAD_RE = [re.compile(p) for p in (r"(?i)ci[_\s-]?" + _N5, _N5 + r"\s*%", r"\bN" + r"I\b", r"(?i)non[-_\s]?inf",
                                   r"(?i)inferior", r"sub-[A-Za-z0-9]+_ses-")]
_IDS: set = set()


def refuse(msg, rc=2):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def log(msg):
    print(f"[0200 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def nid_md5(ids) -> np.ndarray:
    """md5(night_id) as uint8 [n,16] (numeric; never the id string)."""
    return np.asarray([list(hashlib.md5(str(i).encode()).digest()) for i in ids], np.uint8).reshape(-1, 16)


def rng(seed, j):
    """The only RNG constructor for new randomness: default_rng([seed, j]) (j documented at each call)."""
    return np.random.default_rng([int(seed), int(j)])


def selftest_mode() -> bool:
    return os.environ.get(SELFTEST_ENV) == "1"


def _st_root() -> Path:
    st = os.environ.get(SELFTEST_ROOT_ENV, "")
    if not st or os.path.realpath(st).startswith("/media/"):
        refuse("selftest needs a scratch LOTUS_0200_SELFTEST_ROOT outside /media", 2)
    return Path(st)


def pins_dir() -> Path:
    return _st_root() / "pins" if selftest_mode() else HERE


def _load(name):
    p = pins_dir() / name
    if not p.is_file():
        refuse(f"{name} missing ({p.parent})", 5)
    return json.loads(p.read_text())


PINS_FILES = ("pins.json",)
_PC: dict = {}


def pins(name="pins.json") -> dict:
    if name not in _PC:
        _PC[name] = _load(name)
    return _PC[name]


def pins_md5() -> dict:
    return {n: md5(pins_dir() / n) for n in PINS_FILES}


def roots() -> dict:
    if selftest_mode():
        s = _st_root()
        r = {k: str(s / "in" / k) for k in ROOT_KEYS}
        r.update(root=str(s / "root"), tmp=str(s / "tmp"))
        return r
    for k in (SELFTEST_ROOT_ENV, "LOTUS_0200_ENCS", "LOTUS_0200_SEEDS", "LOTUS_0200_NEG"):
        if os.environ.get(k):
            refuse(f"{k} set outside the selftest", 2)
    p = pins()
    r = {k: os.environ.get(f"ROOT_{k}_0200", p["roots"][k]) for k in ROOT_KEYS}
    r.update(root=os.environ.get("ROOT_0200", p["root_0200"]), tmp=os.environ.get("TMPR_0200", p["tmp_root_0200"]))
    return r


def R(key, rel="") -> Path:
    """R('C', 'work/x') -> path under input root C; 'C:work/x' style also accepted."""
    if ":" in key and not rel:
        key, rel = key.split(":", 1)
    return Path(roots()[key]) / rel


def P(*parts) -> Path:
    return Path(roots()["root"]).joinpath(*parts)


def pins_run_path() -> Path:
    return Path(roots()["tmp"]) / "pins_run.json"


def enc_names():
    if selftest_mode() and os.environ.get("LOTUS_0200_ENCS"):
        return tuple(os.environ["LOTUS_0200_ENCS"].split(","))
    return tuple(pins().get("encoders", ENC_NAMES))


def seeds():
    if selftest_mode() and os.environ.get("LOTUS_0200_SEEDS"):
        return tuple(int(x) for x in os.environ["LOTUS_0200_SEEDS"].split(","))
    return SEEDS


def window_print() -> str:
    return WINDOW_PRINT


def t0_str(picks) -> str:
    """Lead clarification (a): the per-fold t0 pick printed as I0006/I0002/S0001."""
    if isinstance(picks, str):
        return picks                                      # e.g. "fixed 26-50" (SWAD26_50: one fixed window)
    if not picks:
        return "-"
    return "/".join(str(picks[f]) for f in FOLDS)


# ------------------------------------------------------------------ guards
def _real(p) -> str:
    return os.path.realpath(os.path.abspath(str(p)))


def inside(child, parent) -> bool:
    c_, p_ = _real(child), _real(parent)
    return c_ == p_ or c_.startswith(p_.rstrip("/") + "/")


def check_cpu_env():
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "" or CUDA_AT_IMPORT != "":
        refuse('CUDA_VISIBLE_DEVICES must be "" (CPU only)', 2)


def check_threads_env(workers=1):
    for k in THREAD_VARS:
        if os.environ.get(k) != str(THREADS_PER_WORKER):
            refuse(f"{k} must be {THREADS_PER_WORKER} (bit parity with 0189c)", 2)
    if int(workers) * THREADS_PER_WORKER > MAX_THREADS:
        refuse(f"workers x threads > {MAX_THREADS}", 2)


def check_bytecode():
    if not sys.dont_write_bytecode or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        refuse("run with python -B and PYTHONDONTWRITEBYTECODE=1", 2)


def guards(workers=1, need_root=True):
    check_bytecode()
    check_cpu_env()
    w = int(workers)
    if w < 1 or w > MAX_WORKERS:
        refuse(f"--workers {w} outside 1..{MAX_WORKERS}", 2)
    check_threads_env(w)
    if os.getpgid(0) == FORBIDDEN_PGID or os.getpid() == FORBIDDEN_PGID:
        refuse(f"refusing to run inside PGID {FORBIDDEN_PGID}", 2)
    if os.nice(0) < 19:
        refuse("niceness < 19: launch under ionice -c3 nice -n19", 2)
    r = roots()
    tmpd = os.environ.get("TMPDIR", "")
    if not tmpd or not Path(tmpd).is_dir() or not inside(tmpd, r["tmp"]):
        refuse(f"TMPDIR must exist and be under {r['tmp']}", 2)
    for k in ROOT_KEYS:
        if inside(r["root"], r[k]) or inside(r[k], r["root"]):
            refuse(f"ROOT and input root {k} must not contain each other", 2)
    if inside(r["root"], HERE) or inside(r["root"], r["tmp"]):
        refuse("ROOT inside the package or TMP", 2)
    if need_root and not Path(r["root"]).is_dir():
        refuse("ROOT missing (run steps through LAUNCH.sh)", 5)
    return w


def assert_writable(p):
    r = roots()
    if any(inside(p, r[k]) for k in ROOT_KEYS) or inside(p, HERE) or not inside(p, r["root"]):
        refuse(f"write outside the 0200 ROOT refused: {p}", 2)


def assert_inputs(names, where="fuse"):
    """Fuse-input guard: only INPUT_FIELDS (stored inductive score keys) may enter a fuse; any clinical / label / site /
    id-like name is refused (rc 2). Age enters only inside auroc_age (matching variable), never a fuse."""
    names = list(names)
    for n in names:
        toks = [t for t in re.split(r"[^a-z0-9]+", str(n).lower()) if t]
        if n not in INPUT_FIELDS or any(t in BANNED_FEATURE_TOKENS for t in toks if t not in ("rb", "fb")):
            refuse(f"input guard ({where}): '{n}' is not an allowed fuse input field", 2)
    return names


def assert_features(names, where="features"):
    """Feature guard: refuse any name whose tokens hit age/sex/BMI/race/label/site/ICD/... (rc 2). Age is allowed
    only as the auroc_age matching variable, never as a fitted feature."""
    names = list(names)
    for n in names:
        toks = [t for t in re.split(r"[^a-z0-9]+", str(n).lower()) if t]
        hit = any(t in BANNED_FEATURE_TOKENS for t in toks)
        hit = hit or any(t.startswith(b) for t in toks for b in BANNED_FEATURE_TOKENS if len(b) >= 3)
        if hit:
            refuse(f"feature guard ({where}): '{n}' is not an allowed non-clinical feature", 2)
    return names


# ------------------------------------------------------------------ pins_run (server facts from make_pins0200.py)
def pins_run() -> dict:
    p = pins_run_path()
    if not p.is_file():
        refuse(f"pins_run.json missing: {p} (run make_pins0200.py first)", 7)
    pr = json.loads(p.read_text())
    if pr.get("exp") != EXP or pr.get("complete") is not True:
        refuse("pins_run.json incomplete / foreign", 7)
    if pr.get("pins_md5") != pins_md5():
        refuse("pins_run.json was built against different package pins (re-run make_pins0200.py)", 7)
    if pr.get("roots") != {k: roots()[k] for k in ROOT_KEYS}:
        refuse("pins_run.json roots != current roots", 7)
    return pr


_VER: dict = {}


def checked(rel) -> Path:
    """Path of input `rel` ('C:work/...') after its md5 == pins_run (G0; rc 7). Cached per process."""
    p = R(rel)
    pr = pins_run()["files"]
    if rel not in pr:
        refuse(f"input not pinned in pins_run.json: {rel}", 7)
    if rel not in _VER:
        if not p.is_file():
            refuse(f"input missing: {rel}", 5)
        if md5(p) != pr[rel]:
            refuse(f"G0: md5 mismatch for {rel}", 7)
        _VER[rel] = True
    return p


def load_npz(rel) -> dict:
    with np.load(checked(rel), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read_json(p) -> dict:
    p = Path(p)
    if not p.is_file():
        refuse(f"missing {p.name}", 5)
    return json.loads(p.read_text())


# ------------------------------------------------------------------ output guard + write-once I/O
def set_ids(ids):
    _IDS.update(str(i) for i in ids)


_RAW_RE = [re.compile(r"(?<![\d.])" + _N5 + r"\s*%"), re.compile(r"(?<![\d.])97\.5\s*%")]


def scan_forbidden(text, where):
    raw = [r.pattern for r in _RAW_RE if r.search(text)]    # percent levels are checked BEFORE number masking
    if raw:
        refuse(f"output guard: forbidden percent level {raw} in {where}", 4)
    t2 = re.sub(r"[0-9a-f]{32}", "#", text)
    t2 = re.sub(r"(?<![A-Za-z_.\d])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", "#", t2)
    bad = [s for s in FORBIDDEN_OUT if s in t2]
    bad += [r.pattern for r in _BAD_RE if r.search(t2)]
    if bad:
        refuse(f"output guard: forbidden strings {bad} in {where}", 4)
    if _IDS and any(i in text for i in _IDS if i):
        refuse(f"output guard: a night id would be written to {where}", 4)


def _jdef(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.name
    raise TypeError(type(o))


def _open_once(p, mode):
    try:
        return open(p, mode)
    except FileExistsError:
        refuse(f"write-once: {Path(p).name} already exists (outputs are never overwritten)", 4)


def write_text_once(p, txt) -> str:
    p = Path(p)
    assert_writable(p)
    scan_forbidden(txt, p.name)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _open_once(p, "x") as f:
        f.write(txt)
    return md5(p)


def write_json_once(p, obj) -> str:
    return write_text_once(p, json.dumps(obj, indent=1, sort_keys=True, default=_jdef) + "\n")


def save_npz_once(p, **arrays) -> str:
    """Numeric arrays only (no night_ids key, no string / object arrays)."""
    p = Path(p)
    assert_writable(p)
    for k, v in arrays.items():
        a = np.asarray(v)
        scan_forbidden(k, p.name)
        if k == "night_ids" or a.dtype.kind in "USO":
            refuse(f"npz guard: non-numeric array {k} refused ({p.name})", 4)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _open_once(p, "xb") as f:
        np.savez(f, **arrays)
    return md5(p)


def run_info() -> dict:
    import platform
    return {"exp": EXP, "version": VERSION, "python": platform.python_version(), "numpy": np.__version__,
            "selftest": selftest_mode(), "pins_md5": pins_md5(), "posthoc": True, "seed": SEED}
