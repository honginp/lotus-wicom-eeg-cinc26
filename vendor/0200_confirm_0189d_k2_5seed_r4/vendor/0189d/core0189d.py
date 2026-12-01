"""0189d core (rnd 2026-11-05 UTC+8): constants, pins (pins.json LOCKED + pins_A1.json + server pins_run.json), roots,
guards, rc codes, write-once I/O with the output guard (rc 4). DESIGN.md (LOCKED r1) + ADDENDUM_A1.md. numpy + stdlib.
Never deletes / moves / overwrites; never signals any process (PGID 95817 untouched); read-only on 0189b / 0150."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CUDA_AT_IMPORT = os.environ.get("CUDA_VISIBLE_DEVICES", None)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
VERSION = "0189d core 1.0.0"
EXP = "0189d_swad_3seed_r1"
SITES = ("S0001", "I0006", "I0002")
PRIMARY = ("I0006", "I0002")
FOLDS = ("I0006", "I0002", "S0001")
SEEDS = (56, 57, 58)
TRAJ = ("B1", "B2")                                   # B1 = F-B NT-Xent, B2 = stage-conditional NT-Xent
ENC_CONFIGS = (                                       # = core0189b.ENC_CONFIGS = core0150.ENC_SSL
    {"name": "weak_a0.1", "strength": "weak", "alpha": 0.1, "init_offset": 0},
    {"name": "weak_a0.3", "strength": "weak", "alpha": 0.3, "init_offset": 0},
    {"name": "weak_a1.0", "strength": "weak", "alpha": 1.0, "init_offset": 0},
    {"name": "strong_a0.1", "strength": "strong", "alpha": 0.1, "init_offset": 0},
    {"name": "strong_a0.3", "strength": "strong", "alpha": 0.3, "init_offset": 0},
    {"name": "strong_a1.0", "strength": "strong", "alpha": 1.0, "init_offset": 0},
)
EPOCHS = 50
SWAD_T0, SWAD_END, SWAD_STRIDE = 26, 50, 2
SWAD_EPOCHS = tuple(range(SWAD_T0, SWAD_END + 1, SWAD_STRIDE))     # 26, 28, ..., 50 (13) -- explicit list (A1.3)
SWAD_TAG = "swad26_50"
R5_WINDOW = (20, 50)                                   # parity-only: == 0189b seed56_swad20 (never scored)
ARMS = {"A1": ("B1", SWAD_TAG), "A0": ("B1", "final"), "A3": ("B2", SWAD_TAG), "A2": ("B2", "final")}
ARM_ROLE = {"A1": "PRIMARY", "A0": "same-run control (F-B encoder)", "A3": "SECONDARY (real B3)",
            "A2": "same-run control for A3"}
FB_SSM, FB_I0006, FB_I0002 = 0.776075151363835, 0.7413394919168591, 0.8108108108108109
N_BOOT, BOOT_SEED = 2000, 20261021
REFGATE_TOL = 1e-12
PASS_TOL = 1e-5                                        # A1.2: B1 s58 float-noise tolerance (opt-in)
THREADS_PER_WORKER, MAX_WORKERS, MAX_THREADS = 4, 2, 8
FORBIDDEN_PGID = 95817
# GPU (A1.5): 0189b numbers: per-process tensor cap 1536 MiB (+512 context), + 2048 MiB headroom; min free 1300 MiB
VRAM_EST_MB, VRAM_CAP_MB, VRAM_CTX_MB, HEADROOM_MB = 1300, 1536, 512, 2048
PENDING = "PENDING_HEAD"
# rc codes (A1.6)
RC = {"ok": 0, "guard": 2, "probe": 3, "exists": 4, "missing": 5, "gpu": 6, "lineage": 7, "reuse_stop": 9,
      "pass_tol_stop": 10}
# the 6 rB__fb-NaN nights (0197 r2 constant; md5 of "\n".join(sorted)); in-memory checks only, never written
FB_NAN6 = ("sub-I0006179003879_ses-1", "sub-I0006179004727_ses-1", "sub-I0006179006797_ses-2",
           "sub-S0001116371150_ses-1", "sub-S0001120595221_ses-1", "sub-S0001122348072_ses-1")
FB_NAN6_MD5 = "6d476e8b652460ff2a736f8034533f03"
SERVER = {
    "root": "/media/user/d/HONGYI/0189d_swad_3seed_r1",
    "tmp_root": "/media/user/d/HONGYI/tmp/0189d_swad_3seed_r1",
    "root_b": "/media/user/d/HONGYI/0189b_fb_ssl_eoa_stagentxent_r1",
    "d150": "/media/user/d/HONGYI/0150_ssl_siren_r2",
}
SELFTEST_ENV, SELFTEST_ROOT_ENV, SELFTEST_EXT_ENV = "LOTUS_0189D_SELFTEST", "LOTUS_0189D_SELFTEST_ROOT", "LOTUS_0189D_EXT"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
FORBIDDEN_OUT = re.compile(r"CI95|ci95|ci_low95|ci_high95|FLAG_NI|\bNI\b|non-inf|noninf|97\.5")
ID_RE = re.compile(r"sub-[A-Za-z]\d{4}\d+|_ses-\d")
FORBIDDEN_KEYS = {"night_ids", "night_id", "order", "test_ids", "fit_ids", "ids"}


def refuse(msg, rc=2):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_text(lines) -> str:
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def rng(seed, j):
    """The only constructor for new randomness: np.random.default_rng([seed, j]) (never the builtin hash)."""
    return np.random.default_rng([int(seed), int(j)])


def selftest_mode() -> bool:
    return os.environ.get(SELFTEST_ENV) == "1"


def roots() -> dict:
    if selftest_mode():
        st, ext = os.environ.get(SELFTEST_ROOT_ENV, ""), os.environ.get(SELFTEST_EXT_ENV, "")
        if not st or not ext or os.path.realpath(st).startswith("/media/"):
            refuse("selftest needs scratch LOTUS_0189D_SELFTEST_ROOT + LOTUS_0189D_EXT outside /media", 2)
        return {"root": str(Path(st) / "root"), "tmp": str(Path(st) / "tmp"), "root_b": str(Path(ext) / "root_b"),
                "d150": str(Path(ext) / "d150")}
    for k in (SELFTEST_ROOT_ENV, SELFTEST_EXT_ENV, "LOTUS_0189D_ENCS", "LOTUS_0189D_NBOOT", "LOTUS_0189D_MAX_ROUNDS",
              "LOTUS_0189D_FAKEJOB", "NVSMI_0189D"):
        if os.environ.get(k):
            refuse(f"{k} set outside the selftest", 2)
    return {"root": os.environ.get("ROOT_0189D", SERVER["root"]), "tmp": os.environ.get("TMPR_0189D", SERVER["tmp_root"]),
            "root_b": os.environ.get("ROOT_B_0189D", SERVER["root_b"]), "d150": os.environ.get("D150_0189D", SERVER["d150"])}


def P(*parts) -> Path:
    return Path(roots()["root"]).joinpath(*parts)


def B(*parts) -> Path:
    return Path(roots()["root_b"]).joinpath(*parts)


def D(*parts) -> Path:
    return Path(roots()["d150"]).joinpath(*parts)


def _real(p) -> str:
    return os.path.realpath(os.path.abspath(str(p)))


def inside(child, parent) -> bool:
    c_, p_ = _real(child), _real(parent)
    return c_ == p_ or c_.startswith(p_.rstrip("/") + "/")


# ------------------------------------------------------------------ pins
def _load(name):
    p = HERE / name
    if not p.is_file():
        refuse(f"{name} missing in package", 5)
    return json.loads(p.read_text())


PINS = _load("pins.json")
PINS_A1 = _load("pins_A1.json")


def pins_run_path() -> Path:
    if selftest_mode():
        return Path(os.environ[SELFTEST_ROOT_ENV]) / "pins_run.json"
    return Path(os.environ.get("PINS_RUN_0189D", str(Path(SERVER["tmp_root"]) / "pins_run.json")))


def pins_run() -> dict:
    p = pins_run_path()
    if not p.is_file():
        refuse(f"pins_run.json not found: {p} (copy pins_run.TEMPLATE.json and fill it)", 7)
    return json.loads(p.read_text())


def enc_cfgs():
    """Production: the 6 ENC_CONFIGS. Selftest may reduce (LOTUS_0189D_ENCS, selftest only)."""
    if selftest_mode() and os.environ.get("LOTUS_0189D_ENCS"):
        want = os.environ["LOTUS_0189D_ENCS"].split(",")
        return [e for e in ENC_CONFIGS if e["name"] in want]
    return list(ENC_CONFIGS)


def enc_names():
    return [e["name"] for e in enc_cfgs()]


def max_rounds():
    if selftest_mode() and os.environ.get("LOTUS_0189D_MAX_ROUNDS"):
        return int(os.environ["LOTUS_0189D_MAX_ROUNDS"])
    return None


def fb_nan6():
    """(ids, md5). Selftest: synthetic list from pins_run (never in production)."""
    if selftest_mode():
        pr = pins_run()
        return tuple(pr["fb_nan6_selftest"]), md5_text(sorted(pr["fb_nan6_selftest"]))
    return FB_NAN6, FB_NAN6_MD5


# ------------------------------------------------------------------ guards
def check_bytecode():
    if not sys.dont_write_bytecode or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        refuse("run with python -B and PYTHONDONTWRITEBYTECODE=1", 2)


def check_cpu_env():
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "" or CUDA_AT_IMPORT != "":
        refuse('CUDA_VISIBLE_DEVICES must be "" (CPU step)', 2)


def check_threads_env(workers=1):
    for k in THREAD_VARS:
        if os.environ.get(k) != str(THREADS_PER_WORKER):
            refuse(f"{k} must be {THREADS_PER_WORKER} (0150 / 0189b parity)", 2)
    if int(workers) * THREADS_PER_WORKER > MAX_THREADS:
        refuse(f"workers x threads > {MAX_THREADS}", 2)


def check_pgid():
    if os.getpgid(0) == FORBIDDEN_PGID or os.getpid() == FORBIDDEN_PGID:
        refuse(f"refusing to run inside PGID {FORBIDDEN_PGID}", 2)


def guards(workers=1, need_root=True, gpu=False):
    check_bytecode()
    if not gpu:
        check_cpu_env()
    check_threads_env(workers)
    check_pgid()
    if not selftest_mode() and os.nice(0) < 19:
        refuse("niceness < 19: launch under ionice -c3 nice -n19", 2)
    w = int(workers)
    if w < 1 or w > MAX_WORKERS:
        refuse(f"--workers {w} outside 1..{MAX_WORKERS}", 2)
    r = roots()
    tmpd = os.environ.get("TMPDIR", "")
    if not tmpd or not Path(tmpd).is_dir() or not inside(tmpd, r["tmp"]):
        refuse(f"TMPDIR must exist and be under {r['tmp']}", 2)
    for a_ in ("root_b", "d150", "tmp"):
        if inside(r["root"], r[a_]) or inside(r[a_], r["root"]):
            refuse(f"ROOT and {a_} must not contain each other", 2)
    if need_root and not Path(r["root"]).is_dir():
        refuse("ROOT missing (run steps through LAUNCH.sh)", 5)
    return w


# ------------------------------------------------------------------ GPU (read-only nvidia-smi; never signals)
def _nvsmi(args):
    exe = os.environ.get("NVSMI_0189D") if selftest_mode() else None
    try:
        p = subprocess.run([exe or "nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"nvidia-smi unavailable ({type(e).__name__})"
    if p.returncode != 0:
        return None, f"nvidia-smi rc {p.returncode}"
    return [[x.strip() for x in ln.split(",")] for ln in p.stdout.splitlines() if ln.strip()], "ok"


def query_gpus():
    rows, note = _nvsmi(["--query-gpu=index,memory.free,memory.total"])
    out = []
    for r in rows or []:
        try:
            out.append((int(r[0]), float(r[1]), float(r[2])))
        except (ValueError, IndexError):
            continue
    return out, note


def gpu_apps():
    """Foreign GPU compute processes (pid, MiB) -- logged per job (concurrent mode) / refused (serial mode)."""
    rows, note = _nvsmi(["--query-compute-apps=pid,used_memory"])
    me = os.getpid()
    out = []
    for r in rows or []:
        try:
            if int(r[0]) != me:
                out.append({"pid": int(r[0]), "used_mb": float(r[1])})
        except (ValueError, IndexError):
            continue
    return out, note


def need_mb(procs):
    return int(procs) * (VRAM_CAP_MB + VRAM_CTX_MB) + HEADROOM_MB


def decide_device(requested, rows, note, procs=1):
    """cuda iff some GPU has free >= procs x (cap + context) + 2048 MiB headroom; else CPU fallback. Pure."""
    if requested not in ("auto", "cpu", "cuda"):
        refuse("--device must be auto, cpu or cuda", 2)
    need = need_mb(procs)
    rec = {"requested": requested, "procs": int(procs), "need_free_mb": need, "est_mb": VRAM_EST_MB,
           "cap_mb": VRAM_CAP_MB, "headroom_mb": HEADROOM_MB, "query_note": note,
           "gpus": [{"index": i, "free_mb": f, "total_mb": t} for i, f, t in rows]}
    if requested == "cpu":
        rec.update(device="cpu", reason="requested cpu")
    elif not rows:
        rec.update(device="cpu", reason=f"no usable GPU ({note}) -> CPU fallback")
    else:
        i, f, t = max(rows, key=lambda r: (r[1], -r[0]))
        rec.update(gpu_index=i, free_mb=f)
        if f >= need:
            rec.update(device="cuda", reason=f"free {f:.0f} MiB >= need {need} MiB")
        else:
            rec.update(device="cpu", reason=f"free {f:.0f} MiB < need {need} MiB -> CPU fallback")
    if requested == "cuda" and rec["device"] != "cuda":
        refuse(f"--device cuda but {rec['reason']}; nothing started", 6)
    return rec


# ------------------------------------------------------------------ write-once I/O + output guard (rc 4)
def assert_writable(p):
    r = roots()
    p = Path(p)
    if any(inside(p, r[k]) for k in ("root_b", "d150")) or not inside(p, r["root"]):
        refuse(f"write outside the 0189d ROOT refused: {p}", 4)
    if os.path.lexists(p):
        refuse(f"output exists (write-once): {p.name}", 4)


def scan_out(text, where):
    if FORBIDDEN_OUT.search(text):
        refuse(f"forbidden 95 % / NI string in {where}", 4)
    if ID_RE.search(text):
        refuse(f"night-id-like string in {where}", 4)


def _keys(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(str(k))
            _keys(v, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _keys(v, acc)
    return acc


def write_json_once(p, obj) -> str:
    p = Path(p)
    assert_writable(p)
    bad = _keys(obj, set()) & FORBIDDEN_KEYS
    if bad:
        refuse(f"id key {sorted(bad)} in {p.name}", 4)
    txt = json.dumps(obj, indent=1, sort_keys=True, default=_jdef)
    scan_out(txt, p.name)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x") as f:
        f.write(txt + "\n")
    return md5(p)


def write_text_once(p, txt) -> str:
    p = Path(p)
    assert_writable(p)
    scan_out(txt, p.name)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x") as f:
        f.write(txt)
    return md5(p)


def save_npz_once(p, **arrays) -> str:
    p = Path(p)
    assert_writable(p)
    if set(arrays) & FORBIDDEN_KEYS:
        refuse(f"id key in {p.name}", 4)
    for k, v in arrays.items():
        if np.asarray(v).dtype.kind in "USO":
            refuse(f"string array {k} in {p.name} (no ids in outputs)", 4)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        np.savez(f, **arrays)
    return md5(p)


def save_npy_once(p, arr) -> str:
    p = Path(p)
    assert_writable(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        np.save(f, arr, allow_pickle=False)
    return md5(p)


def read_json(p):
    p = Path(p)
    if not p.is_file():
        refuse(f"missing {p.name}", 5)
    return json.loads(p.read_text())


def _jdef(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.name
    raise TypeError(type(o))


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_info() -> dict:
    return {"exp": EXP, "version": VERSION, "selftest": selftest_mode(), "python": sys.version.split()[0],
            "numpy": np.__version__, "threads": os.environ.get("OMP_NUM_THREADS")}
