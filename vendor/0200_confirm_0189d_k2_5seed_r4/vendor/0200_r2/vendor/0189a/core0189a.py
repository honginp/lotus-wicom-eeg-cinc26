"""0189a core (rnd 2026-10-31 UTC+8): HEAD-ONLY ladder on the FROZEN F-B encoders (0150 F-B per-epoch embeddings,
0160 CPU re-embed): L1 stage-routed MIL (= 0167 P4) -> L2 + gated within-stage attention -> L3 + age-conditioned
AUC-margin loss -> L4 + head EoA (PRIMARY). DESIGN_0189A_FB_STAGEMIL_AUCM_EOA_2026-10-31.rnd.md.

Built from the sealed 0174 core (server-proven 0174 r1b, rc 0): the date / follow-up ban, write-once I/O, guards and
the read-only device decision are 0174 code (function bodies unchanged unless marked "0189a"). THE ONE definition of
the 0189a constants (ladder, candidates, gate / NI / kill rules, device policy, 0188 isolation). numpy + stdlib only.
Never deletes, moves or overwrites anything; never touches any other process (0188 r1c and pid 1399442 untouched).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CUDA_AT_IMPORT = os.environ.get("CUDA_VISIBLE_DEVICES", None)     # captured before torch / vendored code

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
V167 = HERE / "vendor" / "0167"
V165 = V167 / "vendor" / "0165"
V150 = V167 / "vendor" / "0160" / "vendor" / "0150"
VERSION = "0189a core 1.0.0"
EXP = "0189a_fb_stagemil_aucm_eoa_r1"
DESIGN_FILE = "DESIGN_0189A_FB_STAGEMIL_AUCM_EOA_2026-10-31.rnd.md"
LABEL = "head-only ladder on frozen F-B encoders: stage-routed MIL -> gated attention -> AUC-margin -> head EoA (CI80 gate)"

SITES = ("S0001", "I0006", "I0002")          # split order
PRIMARY = ("I0006", "I0002")
FOLDS = ("I0006", "I0002", "S0001")          # S0001 report-only
STAGES = ("W", "N1", "N2", "N3", "REM")
THREADS_PER_WORKER = 4                       # 0150 / 0160 / 0167 parity (G2 bitwise)
MAX_WORKERS = 6                              # 0189a: 6 x 4 = 24 threads (<= 28 free next to 0188)
N_BOOT, BOOT_SEED = 2000, 20261021
REPRO_TOL = 1e-12                            # G1 / G2
G3_TOL = 1e-12                               # report-only P4R5 vs 0167 r1
TIE_TOL = 1e-12                              # selection ties
NI_MARGIN = -0.02                            # NI iff CI_low95 > -0.02
WORST_TOL = 1e-12                            # worst-site "better" means > F-B + 1e-12
STAB_FLAG = 0.5                              # selection stability < 0.5 -> UNSTABLE (descriptive)

# ---- 0189a ladder (DESIGN 3; locked before any 0189a number exists) ----
P4_TAU, P4_ALPHA, M_MIN = 0.1, 5.0, 5        # = 0167 P4 (inner-chosen in 0167 for I0006 / I0002), = 0174 P4R5
GATE_L = 8                                   # gated-attention width (Ilse 2018 tanh * sigmoid), shared over stages
GATE_SEED_OFFSET = 1000003                   # gate init: torch.Generator().manual_seed(seed + offset) (never hash())
AUCM_MARGIN = 1.0                            # L3 / L4 loss: mean over F-B pairs of (m - (sig(s+) - sig(s-)))^2
EOA_START = 100                              # L4: uniform average of the head weights after epochs 101..200
ROUTES = {"R5": (0, 1, 2, 3, 4)}             # identity: one slot per CAISR stage (= 0167 P4)
ROUTE_GROUPS = {"R5": {"W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}}
MEMBERS = ("FB", "L1", "L2", "L3", "L4")
ROUTED = ("L1", "L2", "L3", "L4")
FITS = ("FB", "L1", "L2", "L34")             # trainings per (fold, encoder, seed, split): L3 and L4 share one trajectory
LADDER_PREV = {"L1": "FB", "L2": "L1", "L3": "L2", "L4": "L3"}
RUNG = {"FB": "0150 F-B head (comparator; refgate 1e-12)",
        "L1": "stage-routed MIL (0167 P4: per-stage attention, shrinkage tau 0.1, Dirichlet pi alpha 5, m 5)",
        "L2": "L1 + gated within-stage attention term (L 8, w init 0 -> starts exactly at L1)",
        "L3": "L2 + age-conditioned AUC-margin loss on the F-B pair set (cross-site age-matched pairs kept)",
        "L4": "L3 + head EoA (uniform weight average, epochs 101..200, same trajectory as L3)"}
PRIMARY_ARM = "L4"


def _cands():
    return [{"idx": i, "name": m, "w": {k: (1.0 if k == m else 0.0) for k in MEMBERS}, "n_groups": i}
            for i, m in enumerate(MEMBERS)]


CANDIDATES = _cands()                        # SECONDARY inner pick: 5 single-member candidates, ladder order
TIE_BREAK = ("max worst-site inner auroc_age; ties |d|<=1e-12 -> larger mean inner auroc_age -> FB first -> "
             "lower ladder rung")

# ---- 0188 isolation (0189a): no input / output / tmp path may contain this token ----
FORBIDDEN_PATH_TOKENS = ("0188",)


# ---- device policy (DESIGN 6) ----
HEADROOM_MB = 2048
VRAM_PER_WORKER = {"fit": {"tensor_cap_mb": 1024, "context_mb": 512}}
CPU_ONLY_STEPS = ("preflight", "prep", "refgate", "select", "score")
GPU_STEPS = ("fit",)

# ---- server defaults (LAUNCH.sh may override by env; md5 pins always enforced) ----
SERVER = {
    "root": "/media/user/d/HONGYI/0189a_fb_stagemil_aucm_eoa_r1",
    "tmp_root": "/media/user/d/HONGYI/tmp/0189a_fb_stagemil_aucm_eoa_r1",
    "python": "/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python",
    "d150": "/media/user/d/HONGYI/0150_ssl_siren_r2",
    "d160": "/media/user/d/HONGYI/0160_fb_lc_r1",
    "split": "/media/user/d/HONGYI/splits/main_loso_v1.json",
    "demo": "/media/user/d/HONGYI/DATASET/cinc_small_training/demographics.csv",
    "score_pool": "/media/user/d/HONGYI/matcha_loso/score_pool.py",
    "lotus_metric": "/home/user/Hongyi/lotus-analyst26/scripts/lotus_metric.py",
    "a1_oof": "/media/user/d/HONGYI/0148_lotus_v1/work/run_a1/preds/A1/oof_1051.npz",
}

SELFTEST_ENV, SELFTEST_ROOT_ENV, SELFTEST_PINS_ENV = "LOTUS_0189A_SELFTEST", "LOTUS_0189A_SELFTEST_ROOT", "LOTUS_0189A_SELFTEST_PINS"
SELFTEST_ONLY_ENVS = ("NVSMI_0189A",)
V167_ENVS = ("LOTUS_0167_SELFTEST", "LOTUS_0167_SELFTEST_ROOT", "LOTUS_0167_SELFTEST_PINS", "DEVICE_0167", "CAP_MB_0167",
             "NVIDIA_SMI_0167")
FOREIGN_SELFTEST_ENVS = ("LOTUS_0174_SELFTEST", "LOTUS_0188_SELFTEST",
                         "LOTUS_0171_SELFTEST", "LOTUS_0170_SELFTEST", "LOTUS_0169_SELFTEST", "LOTUS_0168_SELFTEST",
                         "LOTUS_0160_SELFTEST", "LOTUS_0165_SELFTEST", "LOTUS_0150_SELFTEST", "LOTUS_0150_SSM_SELFTEST",
                         "LOTUS_0159_SELFTEST", "LOTUS_0156_SELFTEST")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def refuse(msg, rc=2):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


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


def pins_json() -> dict:
    p = HERE / "pins.json"
    if not p.is_file():
        refuse("pins.json missing in package", 5)
    return json.loads(p.read_text())


PJ = pins_json()
PINS = dict(PJ["pins"])
VENDOR_MD5 = dict(PJ["vendor_md5"])


def check_vendor():
    """Every vendored byte copy == pins.json vendor_md5 (rc 3)."""
    bad = [k for k, m in VENDOR_MD5.items() if not (HERE / k).is_file() or md5(HERE / k) != m]
    if bad:
        refuse(f"vendored byte copies changed or missing: {bad[:5]} (+{max(0, len(bad) - 5)})", 3)
    return len(VENDOR_MD5)


# ------------------------------------------------------------------ selftest mode (synthetic only)
def selftest_mode() -> bool:
    return os.environ.get(SELFTEST_ENV) == "1"


def _apply_selftest_pins():
    if not selftest_mode():
        for k in (SELFTEST_ROOT_ENV, SELFTEST_PINS_ENV) + SELFTEST_ONLY_ENVS + V167_ENVS + FOREIGN_SELFTEST_ENVS:
            if os.environ.get(k):
                refuse(f"{k} is set outside the 0189a selftest (production must not run in a selftest mode)", 2)
        return
    st = os.environ.get(SELFTEST_ROOT_ENV, "")
    if not st or os.path.realpath(st).startswith("/media/"):
        refuse("selftest mode needs a scratch LOTUS_0189A_SELFTEST_ROOT outside /media", 2)
    for k in FOREIGN_SELFTEST_ENVS:
        if os.environ.get(k):
            refuse(f"foreign selftest env {k} set", 2)
    pf = os.environ.get(SELFTEST_PINS_ENV, "")
    if not pf or not Path(pf).is_file():
        refuse("selftest mode needs LOTUS_0189A_SELFTEST_PINS", 2)
    pins = json.loads(Path(pf).read_text())
    for k in pins:
        PINS[k] = pins[k]
    # the vendored 0167 modules run in THEIR selftest mode with the same synthetic pins (synthetic sizes / md5s)
    os.environ["LOTUS_0167_SELFTEST"] = "1"
    os.environ["LOTUS_0167_SELFTEST_ROOT"] = str(Path(st) / "v167")
    os.environ["LOTUS_0167_SELFTEST_PINS"] = pf


_apply_selftest_pins()


def encs():
    return list(PINS["encs"])


def seeds():
    return [int(s) for s in PINS["seeds"]]


def roots():
    if selftest_mode():
        st = os.environ[SELFTEST_ROOT_ENV]
        return str(Path(st) / "root"), str(Path(st) / "tmp")
    return (os.environ.get("ROOT_0189A", SERVER["root"]), os.environ.get("TMPR_0189A", SERVER["tmp_root"]))


def P(*parts) -> Path:
    return Path(roots()[0]).joinpath(*parts)


def _real(p) -> str:
    return os.path.realpath(os.path.abspath(str(p)))


def assert_no_0188(paths, where="paths"):
    """0189a: refuse (rc 2) if any given path (as written or resolved) contains a 0188 token: 0189a never reads or
    writes a 0188 path (0188 r1c runs concurrently on the same server)."""
    bad = []
    for p in paths:
        if p is None:
            continue
        for s in (str(p), _real(p)):
            if any(t in s for t in FORBIDDEN_PATH_TOKENS):
                bad.append(str(p))
                break
    if bad:
        refuse(f"0188 ISOLATION: {where} contains a 0188 path ({len(bad)}): 0189a must not read or write any 0188 path", 2)
    return True


def inside(p, root) -> bool:
    a, r = _real(p), _real(root)
    return a == r or a.startswith(r.rstrip("/") + "/")


# ------------------------------------------------------------------ PERMANENT BAN (Hongi t146u), rc 8
# (copied from 0171_fb_i0004_diag_r1/core0171.py, sealed; function bodies identical; selftested against it)
def _load_date_re():
    """DATE_RE taken verbatim from the md5-pinned 0165 byte copy (AST), exactly as 0169."""
    src = (V165 / "rescore_0165.py").read_text()
    tree = ast.parse(src)
    ns = {"re": re}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in ("_DATE_TOKEN", "DATE_RE") for t in node.targets):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "rescore_0165.py", "exec"), ns)
    if "DATE_RE" not in ns:
        refuse("DATE_RE not found in vendored rescore_0165.py", 3)
    return ns["DATE_RE"]


DATE_RE = _load_date_re()
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def banned(names):
    """0165 DATE_RE on the name AND its camelCase-split form (CreationTime -> Creation_Time). = 0169."""
    return sorted({str(n) for n in names if DATE_RE.search(str(n)) or DATE_RE.search(_CAMEL.sub("_", str(n)))})


def assert_no_banned(names, where):
    bad = banned(names)
    if bad:
        refuse(f"DATE/FOLLOW-UP BAN (Hongi t146u): {where} has {len(bad)} key(s)/column(s) matching banned "
               f"tokens: {bad[:10]}", 8)
    return len(list(names))


# Pinned upstream launch JSON carries launch stamps. Allow ONLY these dotted paths when *loading* pinned upstream
# JSON (0168 rc-8 lesson; 0170 added run_stamp / host_time). Never allowed in features or in our own outputs.
UPSTREAM_JSON_ALLOW_PATHS = frozenset({"run_info.time", "run_info.run_stamp", "run_info.host_time"})


def walk_keys(o, acc=None):
    acc = [] if acc is None else acc
    if isinstance(o, dict):
        for k, v in o.items():
            acc.append(str(k))
            walk_keys(v, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            walk_keys(v, acc)
    return acc


def walk_key_paths(o, prefix="", acc=None):
    acc = [] if acc is None else acc
    if isinstance(o, dict):
        for k, v in o.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            acc.append(p)
            walk_key_paths(v, p, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            walk_key_paths(v, prefix, acc)
    return acc


def banned_paths(paths, allow_paths=()):
    allow = set(allow_paths)
    bad = []
    for p in paths:
        if str(p) in allow:
            continue
        leaf = str(p).rsplit(".", 1)[-1]
        if DATE_RE.search(leaf) or DATE_RE.search(_CAMEL.sub("_", leaf)):
            bad.append(str(p))
    return sorted(set(bad))


def assert_no_banned_paths(paths, where, allow_paths=()):
    bad = banned_paths(paths, allow_paths=allow_paths)
    if bad:
        refuse(f"DATE/FOLLOW-UP BAN (Hongi t146u): {where} has {len(bad)} key path(s) matching banned "
               f"tokens: {bad[:10]}", 8)
    return len(list(paths))


def load_pinned_upstream_json(path, want_md5, what, allow_paths=None):
    if allow_paths is None:
        allow_paths = UPSTREAM_JSON_ALLOW_PATHS
    check_md5(path, want_md5, what)
    j = json.loads(Path(path).read_text())
    assert_no_banned_paths(walk_key_paths(j), what, allow_paths=allow_paths)
    return j


def npz_keys(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        return [n[:-4] if n.endswith(".npy") else n for n in z.namelist()]


def load_npz_checked(path, where):
    """np.load only after the date-ban check on ALL keys of the file (0174 is a labelled experiment, so the 0171
    no-label guard does not apply; labels come only from the vendored 0167 loaders)."""
    assert_no_banned(npz_keys(path), where)
    return np.load(path, allow_pickle=False)


# ---- date-like VALUE scan of aggregates (copied from core0171; run_info subtree skipped: platform versions) ----
_MON = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
DATE_VALUE_RE = re.compile(
    r"(?i)(\b\d{1,2}([./-])\d{1,2}\2\d{2,4}\b"            # dd.mm.yy / dd-mm-yyyy (same separator twice)
    r"|\b(?:19|20)\d{2}([./-])\d{1,2}\3\d{1,2}\b"          # yyyy-mm-dd
    r"|\b\d{1,2}[- ]?(?:" + _MON + r")[a-z]*[- ]?\d{2,4}\b"  # 01-FEB-2026
    r"|\b\d{1,2}([.:])\d{2}\4\d{2}\b"                      # hh.mm.ss / hh:mm:ss
    r"|startdate|start ?time|admin(?:istration)?[ _]?code|\btechnician\b)")
DATE_VALUE_SKIP = ("run_info",)


def date_like(s) -> bool:
    return bool(DATE_VALUE_RE.search(str(s)))


def assert_no_date_values(obj, where):
    """Every string VALUE and key of an aggregate (except the run_info subtree) and every aggregate text is scanned
    for date / time-like patterns: a masked header field (or a date carried by a free-text field) reaching an
    output -> rc 8."""
    def walk(o, top=True):
        if isinstance(o, dict):
            for k, v in o.items():
                if top and k in DATE_VALUE_SKIP:
                    continue
                if date_like(k):
                    return k
                r = walk(v, False)
                if r:
                    return r
        elif isinstance(o, (list, tuple)):
            for v in o:
                r = walk(v, False)
                if r:
                    return r
        elif isinstance(o, str) and date_like(o):
            return o
        return None
    hit = walk(obj) if not isinstance(obj, str) else (obj if date_like(obj) else None)
    if hit:
        refuse(f"HEADER-MASK / DATE GUARD: {where} would contain a date / time-like value (masked field leak)", 8)
    return True


# ------------------------------------------------------------------ guards
def _has_B_flag():
    argv = list(getattr(sys, "orig_argv", []))[1:]
    for a in argv:
        if a == "-B" or (a.startswith("-") and not a.startswith("--") and len(a) > 1 and "B" in a[1:]
                         and a[1:].isalpha()):
            return True
        if not a.startswith("-"):
            break
    return False


def check_bytecode():
    if not (sys.flags.dont_write_bytecode and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1" and _has_B_flag()):
        refuse("run python with -B and PYTHONDONTWRITEBYTECODE=1 (no bytecode anywhere)", 2)


def check_cpu_env():
    if CUDA_AT_IMPORT != "" or os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        refuse('CPU mode: CUDA_VISIBLE_DEVICES must be set to "" (enforced in every CPU step)', 2)


def check_threads_env(n=THREADS_PER_WORKER):
    for v in THREAD_VARS:
        if os.environ.get(v) != str(n):
            refuse(f"{v} must be {n} (0150 / 0167 parity)", 2)


def guards(workers=1, device="cpu", tmp=True):
    check_bytecode()
    if os.nice(0) < 19:
        refuse(f"niceness {os.nice(0)} < 19: launch under ionice -c3 nice -n19", 2)
    if tmp:
        if not inside(os.environ.get("TMPDIR", "/tmp"), roots()[1]):
            refuse(f"TMPDIR must be under {roots()[1]}", 2)
        if inside(roots()[1], roots()[0]) or inside(roots()[0], roots()[1]):
            refuse("TMPDIR root and run root must not contain each other", 2)
    assert_no_0188(roots(), "run root / tmp root")
    if device == "cpu":
        check_cpu_env()
    elif device == "cuda":
        v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if CUDA_AT_IMPORT != v or not v.isdigit():
            refuse("GPU fit step: CUDA_VISIBLE_DEVICES must be the one GPU index chosen by devcheck", 2)
    else:
        refuse(f"device {device!r} invalid", 2)
    check_threads_env()
    w = int(workers)
    if w < 1 or w > MAX_WORKERS:
        refuse(f"--workers {w} outside 1..{MAX_WORKERS} (4 threads each)", 2)
    return w


def torch_guard(torch, device="cpu"):
    """Worker / parent torch check. cpu: torch sees no CUDA device. cuda: exactly one device + vendored 0150
    ssl0150.device_guard (deterministic algorithms, per-process memory-fraction cap). A GPU-side failure -> rc 6
    (caller falls back to CPU; nothing written)."""
    info = {"device": device}
    if device == "cpu":
        check_cpu_env()
        if torch.cuda.is_available() or torch.cuda.device_count() != 0:
            refuse("CPU mode: torch sees a CUDA device although CUDA_VISIBLE_DEVICES is empty", 2)
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            refuse("GPU mode: torch does not see exactly one CUDA device -> rc 6 (CPU fallback)", 6)
        if str(V150) not in sys.path:
            sys.path.insert(0, str(V150))
        import ssl0150 as ssl
        cap = float(VRAM_PER_WORKER["fit"]["tensor_cap_mb"])
        try:
            info["cuda"] = ssl.device_guard("cuda:0", min_free_mb=cap, max_vram_mb=cap)
        except SystemExit:
            refuse("GPU device_guard refused (free VRAM / cap) -> rc 6 (CPU fallback)", 6)
    torch.set_num_threads(THREADS_PER_WORKER)
    if torch.get_num_threads() != THREADS_PER_WORKER:
        refuse("torch thread count could not be set to 4", 2)
    if not selftest_mode() and torch.__version__ != PINS["torch_version"]:
        refuse(f"torch {torch.__version__} != {PINS['torch_version']} (0150 parity needs the same torch)", 3)
    info.update(torch=torch.__version__, threads=torch.get_num_threads())
    return info


# ------------------------------------------------------------------ device decision (read-only nvidia-smi)
def nvsmi_cmd():
    exe = os.environ.get("NVSMI_0189A") if selftest_mode() else None
    return [exe or "nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv"]


def parse_nvsmi_csv(text):
    rows = []
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines or not lines[0].lower().startswith("index"):
        return rows
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) != 3:
            continue
        try:
            rows.append((int(parts[0]), float(parts[1].split()[0]), float(parts[2].split()[0])))
        except (ValueError, IndexError):
            continue
    return rows


def query_gpus():
    """Read-only nvidia-smi query (never touches any process). -> (rows, note)."""
    try:
        p = subprocess.run(nvsmi_cmd(), capture_output=True, text=True, timeout=60)
    except (FileNotFoundError, PermissionError, OSError, subprocess.TimeoutExpired) as e:
        return [], f"nvidia-smi unavailable ({type(e).__name__})"
    if p.returncode != 0:
        return [], f"nvidia-smi rc {p.returncode}"
    rows = parse_nvsmi_csv(p.stdout)
    return rows, ("ok" if rows else "nvidia-smi listed no GPU")


def need_mb(step, workers):
    v = VRAM_PER_WORKER[step]
    return int(workers) * (v["tensor_cap_mb"] + v["context_mb"]) + HEADROOM_MB


def decide_device(step, requested, rows, note="", workers=1):
    """CUDA only if some GPU has free VRAM >= workers x per-worker estimate + 2048 MiB; else CPU. Pure (selftested)."""
    if requested not in ("auto", "cpu", "cuda"):
        refuse("--device must be auto, cpu or cuda", 2)
    if step not in GPU_STEPS:
        return {"step": step, "requested": requested, "device": "cpu", "reason": "CPU-only step (0 VRAM)", "est_mb": 0}
    need = need_mb(step, workers)
    v = VRAM_PER_WORKER[step]
    rec = {"step": step, "requested": requested, "workers": int(workers),
           "est_mb_per_worker": v["tensor_cap_mb"] + v["context_mb"], "cap_mb_per_worker": v["tensor_cap_mb"],
           "headroom_mb": HEADROOM_MB, "need_free_mb": need,
           "gpus": [{"index": i, "free_mb": f, "total_mb": t} for i, f, t in rows], "query_note": note}
    if requested == "cpu":
        rec.update(device="cpu", reason="requested cpu")
        return rec
    if not rows:
        rec.update(device="cpu", reason=f"no usable GPU ({note}) -> CPU fallback")
    else:
        i, f, t = max(rows, key=lambda r: (r[1], -r[0]))
        rec.update(gpu_index=i, free_mb=f, total_mb=t)
        if f >= need:
            rec.update(device="cuda", reason=f"free {f:.0f} MiB >= need {need} MiB")
        else:
            rec.update(device="cpu", reason=f"free {f:.0f} MiB < need {need} MiB (another job holds the GPU) -> CPU fallback")
    if requested == "cuda" and rec["device"] != "cuda":
        refuse(f"--device cuda but {rec['reason']}; nothing started (use auto or cpu)", 2)
    return rec


# ------------------------------------------------------------------ I/O (write-once, never delete)
ID_RE = re.compile(r"sub-[A-Za-z]\d{4}\d+|_ses-|\.(?:edf|npz|npy|csv)\b", re.IGNORECASE)
FORBIDDEN_KEYS = {"night_ids", "night_id", "BidsFolder", "SessionID", "BDSPPatientID", "order", "test_ids", "fit_ids",
                  "filename", "filenames", "file", "files", "path", "paths"}


def check_out(p):
    root = roots()[0]
    if not inside(p, root):
        refuse(f"output outside the run root {root}", 4)
    if os.path.lexists(p):
        refuse(f"output exists (write-once): {Path(p).name}", 4)


def save_npz_once(path, **arrays) -> str:
    path = Path(path)
    check_out(path)
    if not inside(path, P("work")):
        refuse("record-level arrays may only be written under work/", 4)
    assert_no_banned(list(arrays), "output npz keys")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        np.savez(f, **arrays)
    return md5(path)


def refuse_ids(obj, ids=()):
    ids = set(map(str, ids))

    def walk(o):
        if isinstance(o, dict):
            if FORBIDDEN_KEYS & set(map(str, o)):
                refuse("aggregate JSON would contain a night-id / filename key", 4)
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            if ID_RE.search(o) or o in ids or any(i and i in o for i in ids):
                refuse("aggregate JSON would contain a night id / filename", 4)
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


def write_text_once(path, text, ids=(), date_scan=True) -> str:
    path = Path(path)
    check_out(path)
    for i in ids:
        if i and i in text:
            refuse("aggregate text would contain a night id / filename", 4)
    if ID_RE.search(text):
        refuse("aggregate text would contain a night-id-like / filename string", 4)
    if date_scan:
        assert_no_date_values(text, f"output text {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return md5(path)


def write_json_once(path, obj, ids=()) -> str:
    obj = json.loads(json.dumps(obj, default=_jd, allow_nan=True))
    refuse_ids(obj, ids)
    assert_no_date_values(obj, f"output JSON {Path(path).name}")
    assert_no_banned(walk_keys(obj), f"output JSON {Path(path).name} keys")
    return write_text_once(path, json.dumps(obj, indent=1, allow_nan=True, sort_keys=True) + "\n", ids, date_scan=False)


def read_json(path, what):
    if not Path(path).is_file():
        refuse(f"{what} missing: {path} (run the previous step first)", 5)
    j = json.loads(Path(path).read_text())
    assert_no_banned(walk_keys(j), what)
    return j


def stamp():
    t = time.time()
    return (time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.gmtime(t + 8 * 3600)) + " | "
            + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)))


def log(msg):
    print(f"[{stamp()}] {msg}", flush=True)


def run_info():
    import platform
    return {"python": platform.python_version(), "numpy": np.__version__, "exp": EXP, "core": VERSION,
            "nice": os.nice(0), "threads": {v: os.environ.get(v) for v in THREAD_VARS},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "selftest": selftest_mode()}


# ------------------------------------------------------------------ pure 0189a logic (selftested; 0174 bodies unless marked)
def remap_stages(ST, route):
    """CAISR stage codes -> vendored SRAP slot codes for a routing variant; pads (-1) stay -1."""
    lut = np.asarray(ROUTES[route], np.int64)
    ST = np.asarray(ST)
    out = np.full(ST.shape, -1, np.int8 if ST.dtype == np.int8 else ST.dtype)
    ok = (ST >= 0) & (ST <= 4)
    out[ok] = lut[ST[ok].astype(np.int64)]
    return out


def combine(rB, w, fallback_mask=None):
    """Ensemble night score s = sum_m w_m rB_m. Stage-free fallback: where a routed member is NaN (cannot route) but FB
    is finite, or where fallback_mask is True (stage-dropout readout), the routed member's rB is replaced by rB_FB.
    Returns (s, n_fallback_nights) with s NaN where FB is NaN (unusable night -> 0.5 at scoring)."""
    fb = np.asarray(rB["FB"], float)
    s = np.zeros(fb.size)
    fb_ok = np.isfinite(fb)
    used = np.zeros(fb.size, bool)
    for m in MEMBERS:
        wm = float(w.get(m, 0.0))
        if wm == 0.0:
            continue
        x = np.asarray(rB[m], float)
        if m != "FB":
            repl = fb_ok & (~np.isfinite(x))
            if fallback_mask is not None:
                repl = repl | (fb_ok & np.asarray(fallback_mask, bool))
            used |= repl
            x = np.where(repl, fb, x)
        s = s + wm * x
    s = np.where(fb_ok, s, np.nan)
    return s, int(used.sum())


def select_candidate(table):
    """table: [{"idx", "worst", "mean", "w_fb", "n_groups"}] -> chosen idx by the DESIGN 3.4 rule (deterministic).
    NaN worst / mean rank last."""
    def key(r):
        w = r["worst"] if r["worst"] is not None and math.isfinite(r["worst"]) else -np.inf
        m = r["mean"] if r["mean"] is not None and math.isfinite(r["mean"]) else -np.inf
        return w, m
    best_w = max(key(r)[0] for r in table)
    c1 = [r for r in table if key(r)[0] >= best_w - TIE_TOL]
    best_m = max(key(r)[1] for r in c1)
    c2 = [r for r in c1 if key(r)[1] >= best_m - TIE_TOL]
    c2.sort(key=lambda r: (-r["w_fb"], r["n_groups"], r["idx"]))
    return c2[0]["idx"]


def inner_boot_draws(site_codes, n_boot=N_BOOT, seed=BOOT_SEED):
    """= ssm_core.boot_draws restricted to the sites present: default_rng(seed); per draw, per site in SITES order,
    rng.choice(idx, size=n, replace=True). site_codes: array over the inner validation nights."""
    site_codes = np.asarray(site_codes).astype(str)
    rng = np.random.default_rng(seed)
    present = [s for s in SITES if (site_codes == s).any()]
    idx = {s: np.flatnonzero(site_codes == s) for s in present}
    return [{s: rng.choice(idx[s], size=idx[s].size, replace=True) for s in present} for _ in range(n_boot)]


def verdict(delta, ci_low80, ci_low95, worst_arm, worst_fb, g3_ok=True):
    """0189a: CONTINUE iff delta > 0 AND CI_low80 > 0 (WIN); else FLAG_NI iff CI_low95 > -0.02; else KILL.
    G3 failure on a CPU fit (L1 != sealed 0167 P4) -> INVALID_G3 (interface broken; nothing is interpreted)."""
    win = bool(delta is not None and delta > 0 and ci_low80 is not None and ci_low80 > 0)
    ni = bool(ci_low95 is not None and ci_low95 > NI_MARGIN)
    better = bool(worst_arm is not None and worst_fb is not None and worst_arm > worst_fb + WORST_TOL)
    if not g3_ok:
        final = "INVALID_G3"
    elif win:
        final = "CONTINUE"
    elif ni:
        final = "FLAG_NI"
    else:
        final = "KILL"
    return {"gate_CI80": "WIN" if win else "FAIL", "WIN_CI80": win, "NI": ni, "worst_site_better": better,
            "G3_ok": bool(g3_ok), "final": final,
            "rules": {"win": "delta > 0 AND CI_low80 > 0 -> CONTINUE", "ni": f"not WIN and CI_low95 > {NI_MARGIN} -> FLAG_NI",
                      "kill": "neither -> KILL", "g3": "CPU fit: L1 must reproduce the sealed 0167 r1 P4 (1e-12) else INVALID_G3",
                      "worst_site": "reported (min auroc_age over I0006, I0002), not a kill rule in 0189a"}}


def pctl(v, q):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if v.size else None
