"""0167 core (rnd 2026-10-30 UTC+8): F-B head + P1 (SIRP) / P4 (SRAP) on frozen 0150 F-B embeddings (0160 re-embed).

THE ONE definition of 0167 constants, server defaults, md5 pins, guards (bytecode, nice, TMPDIR, CPU-only, threads,
workers), the PERMANENT date/follow-up ban (Hongi t146u; rc 8; token-aware DATE_RE = vendored byte copy of
0165 rescore_0165.DATE_RE), write-once I/O, night-id refusal for aggregate outputs, and the allow-listed
demographics loader. Imports numpy + stdlib (+ the md5-checked vendored 0165 module for the guard / CI80 code).
DESIGN: DESIGN_0167_FB_P1P4_2026-10-30.rnd.md (same folder). Never deletes, moves or overwrites anything.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

CUDA_AT_IMPORT = os.environ.get("CUDA_VISIBLE_DEVICES", None)     # captured before torch / vendored code

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
V160 = HERE / "vendor" / "0160"
V150 = V160 / "vendor" / "0150"
V165 = HERE / "vendor" / "0165"
VSSM = V165 / "vendor" / "ssm0150"
VERSION = "0167 core 1.1.0 (device policy A1)"
EXP = "0167_fb_p1p4_r1"
DESIGN_FILE = "DESIGN_0167_FB_P1P4_2026-10-30.rnd.md"

SITES = ("S0001", "I0006", "I0002")
PRIMARY = ("I0006", "I0002")
FOLDS = ("I0006", "I0002", "S0001")
STAGES = ("W", "N1", "N2", "N3", "REM")
THREADS_PER_WORKER = 4            # = 0150 / 0160 OMP_NUM_THREADS (bit parity of the F-B refit)
MAX_WORKERS = 3
MAX_TOTAL_THREADS = 12
N_BOOT, BOOT_SEED = 2000, 20261021
REPRO_TOL = 1e-12                 # DESIGN 4.1 (G1 and G2)
TIE_TOL = 1e-12                   # DESIGN 3.4 inner-selection ties

# ---- pre-registered hyper-parameters (DESIGN 3; locked before any number) ----
HP = {
    "lr": 1e-2, "wd": 1e-3, "epochs": 200, "pair_gap": 2.0,
    "P1": {"beta": 10.0, "c": 1.0},
    "P1a": {"beta": 0.0, "c": 1.0},
    "P4_grid": [[0.1, 2.0], [0.1, 5.0], [0.3, 2.0], [0.3, 5.0]],     # (tau, alpha)
    "m_min_epochs": 5,
    "tie_break": "max inner mean auroc_age; ties |d|<=1e-12 -> smaller tau, then larger alpha",
}
ARMS_PRIMARY = ("P1", "P4", "P1P4")
ARMS_SECONDARY = ("P1a", "SRAP0")

# ---- server defaults (LAUNCH.sh may override by env; md5s always enforced) ----
SERVER = {
    "root": "/media/user/d/HONGYI/0167_fb_p1p4_r1",
    "tmp_root": "/media/user/d/HONGYI/tmp/0167_fb_p1p4_r1",
    "python": "/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python",
    "d150": "/media/user/d/HONGYI/0150_ssl_siren_r2",
    "d160": "/media/user/d/HONGYI/0160_fb_lc_r1",
    "split": "/media/user/d/HONGYI/splits/main_loso_v1.json",
    "demo": "/media/user/d/HONGYI/DATASET/cinc_small_training/demographics.csv",
    "score_pool": "/media/user/d/HONGYI/matcha_loso/score_pool.py",
    "lotus_metric": "/home/user/Hongyi/lotus-analyst26/scripts/lotus_metric.py",
    "a1_oof": "/media/user/d/HONGYI/0148_lotus_v1/work/run_a1/preds/A1/oof_1051.npz",
}

# ---- vendored byte copies: md5s live in pins.json "vendor_md5" (checked before any vendored import) ----


def refuse(msg, rc=2):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_pins_json():
    p = HERE / "pins.json"
    if not p.is_file():
        refuse("pins.json missing in package", 5)
    return json.loads(p.read_text())


PINS_JSON = _load_pins_json()
PINS = dict(PINS_JSON["pins"])
VENDOR_MD5 = dict(PINS_JSON["vendor_md5"])
VENDOR_PY_MD5 = {k: VENDOR_MD5[k] for k in VENDOR_MD5 if k.endswith(".py")}


def check_vendor(full=True):
    """Every vendored file == its byte-copy md5 (pins.json vendor_md5). rc 3 otherwise."""
    keys = VENDOR_MD5 if full else VENDOR_PY_MD5
    bad = [k for k, m in keys.items() if not (HERE / k).is_file() or md5(HERE / k) != m]
    if bad:
        refuse(f"vendored byte copies changed or missing: {bad[:5]} (+{max(0, len(bad) - 5)})", 3)
    return len(keys)


check_vendor(full=False)
for _p in (str(VSSM / "vendor"), str(VSSM), str(V165)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rescore_0165 as r165  # noqa: E402  (vendored byte copy: DATE_RE, date_guard, contrast_ci80, pctl, clean)
import ssm_core as sc  # noqa: E402
import ci_eval as ce  # noqa: E402

# ------------------------------------------------------------------ PERMANENT BAN (Hongi t146u), rc 8
DATE_RE = r165.DATE_RE            # the token-aware 0165 guard, object identity (not a re-typed copy)


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _camel(n):
    """'CreationTime' -> 'Creation_Time': the 0165 token guard does not split camelCase; 0167 screens both forms."""
    return _CAMEL.sub("_", str(n))


def banned(names):
    return sorted({str(n) for n in names if DATE_RE.search(str(n)) or DATE_RE.search(_camel(n))})


def assert_no_banned(names, where):
    names = [str(n) for n in names]
    r165.date_guard(names + [_camel(n) for n in names], where)        # rc 8 on violation (0165 guard, both forms)
    return len(names)


def npz_keys(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        return [n[:-4] if n.endswith(".npy") else n for n in z.namelist()]


def load_npz_checked(path, where):
    """np.load only after the ban check on ALL keys of the file."""
    assert_no_banned(npz_keys(path), where)
    return np.load(path, allow_pickle=False)


# ------------------------------------------------------------------ selftest mode (synthetic only)
SELFTEST_ENV, SELFTEST_ROOT_ENV, SELFTEST_PINS_ENV = "LOTUS_0167_SELFTEST", "LOTUS_0167_SELFTEST_ROOT", "LOTUS_0167_SELFTEST_PINS"
FOREIGN_SELFTEST_ENVS = ("LOTUS_0160_SELFTEST", "LOTUS_0165_SELFTEST", "LOTUS_0150_SELFTEST", "LOTUS_0150_SSM_SELFTEST",
                         "LOTUS_0159_SELFTEST", "LOTUS_0156_SELFTEST")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def selftest_mode() -> bool:
    return os.environ.get(SELFTEST_ENV) == "1"


def _apply_selftest_pins():
    if not selftest_mode():
        for k in (SELFTEST_ROOT_ENV, SELFTEST_PINS_ENV) + FOREIGN_SELFTEST_ENVS:
            if os.environ.get(k):
                refuse(f"{k} is set outside the 0167 selftest (production must not run in a selftest mode)", 2)
        return
    st = os.environ.get(SELFTEST_ROOT_ENV, "")
    if not st or os.path.realpath(st).startswith("/media/"):
        refuse("selftest mode needs a scratch LOTUS_0167_SELFTEST_ROOT outside /media", 2)
    pins = json.loads(Path(os.environ[SELFTEST_PINS_ENV]).read_text())
    for k in pins:
        PINS[k] = pins[k]


_apply_selftest_pins()


def encs():
    return list(PINS["encs"])


def seeds():
    return [int(s) for s in PINS["seeds"]]


def roots():
    if selftest_mode():
        st = os.environ[SELFTEST_ROOT_ENV]
        return str(Path(st) / "root"), str(Path(st) / "tmp")
    return (os.environ.get("ROOT_0167", SERVER["root"]), os.environ.get("TMPR_0167", SERVER["tmp_root"]))


def P(*parts) -> Path:
    return Path(roots()[0]).joinpath(*parts)


def _real(p) -> str:
    return os.path.realpath(os.path.abspath(str(p)))


def inside(p, root) -> bool:
    a, r = _real(p), _real(root)
    return a == r or a.startswith(r.rstrip("/") + "/")


# ------------------------------------------------------------------ guards
# ---- device policy (DESIGN addendum A1, Hongi 2026-10-30 12:58 via Head: speed first, GPU where faster) ----
# LAUNCH always exports CUDA_VISIBLE_DEVICES="" (every process starts CPU-only). Only a GPU step (arms phase A,
# arms phase B, opt-in reembed) may, after an nvidia-smi free-VRAM check, set CUDA_VISIBLE_DEVICES=<one index> for
# its own spawned workers. prep / refgate (F-B 1e-12 gate on the frozen embeddings) / score are CPU in every mode.
DEVICE_MODES = ("auto", "cpu", "cuda")
GPU_HEADROOM_MB = 2048            # free VRAM must be >= step estimate + 2 GB
VRAM_EST = {                      # per worker process, MB (analytic estimate; actual peaks are logged per task)
    "arms_phaseA": {"tensor_cap_mb": 1024, "context_mb": 512, "batch": "full batch, N <= 998 fit nights x 128 epochs x 128 dims fp64"},
    "arms_phaseB": {"tensor_cap_mb": 1024, "context_mb": 512, "batch": "full batch, N <= 998 fit nights x 128 epochs x 128 dims fp64"},
    "reembed":     {"tensor_cap_mb": 1024, "context_mb": 512, "batch": "512 epochs x 4 ch x 1920 samples fp32 (ssl0150.embed)"},
}
CPU_ONLY_STEPS = ("prep", "refgate", "score")
_DEV = {"device": "cpu", "cuda_visible": ""}     # this process' decided device (set by decide_device)


def step_need_mb(step, workers):
    v = VRAM_EST[step]
    return int(workers) * (v["tensor_cap_mb"] + v["context_mb"]) + GPU_HEADROOM_MB


def _smi_path():
    if selftest_mode() and os.environ.get("NVIDIA_SMI_0167"):
        return os.environ["NVIDIA_SMI_0167"]            # mocked nvidia-smi (selftest only)
    return "nvidia-smi"


def gpu_query():
    """READ-ONLY `nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv` -> [(index, free_mb, total_mb)]
    or None (no nvidia-smi / no GPU / unparsable). Never touches any other process."""
    import subprocess
    try:
        r = subprocess.run([_smi_path(), "--query-gpu=index,memory.free,memory.total", "--format=csv"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    out = []
    for ln in r.stdout.strip().splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) != 3 or not parts[0].isdigit():
            continue                                     # header "index, memory.free [MiB], memory.total [MiB]"
        try:
            out.append((int(parts[0]), float(parts[1].split()[0]), float(parts[2].split()[0])))
        except (ValueError, IndexError):
            return None
    return out or None


def decide_device(mode, step, workers):
    """Before EACH GPU step. mode auto: cuda iff some GPU has free >= estimate + 2 GB, else CPU (logged).
    mode cpu: CPU. mode cuda: refuse rc 2 if it does not fit (never squeeze in next to another job)."""
    if mode not in DEVICE_MODES:
        refuse(f"--device {mode} not in {DEVICE_MODES}", 2)
    if step in CPU_ONLY_STEPS:
        refuse(f"{step} is CPU-only by design", 2)
    need = step_need_mb(step, workers)
    dec = {"step": step, "mode": mode, "workers": int(workers), "need_mb": need, "headroom_mb": GPU_HEADROOM_MB,
           "per_worker_cap_mb": VRAM_EST[step]["tensor_cap_mb"], "gpus": None, "device": "cpu", "cuda_index": None,
           "free_mb": None, "total_mb": None, "clock": stamp()}
    if mode == "cpu":
        dec["reason"] = "--device cpu"
    else:
        q = gpu_query()
        dec["gpus"] = [{"index": i, "free_mb": f, "total_mb": t} for i, f, t in q] if q else None
        if not q:
            dec["reason"] = "no GPU visible to nvidia-smi (or nvidia-smi unavailable)"
        else:
            i, f, t = max(q, key=lambda x: (x[1], -x[0]))
            dec.update(free_mb=f, total_mb=t)
            if f >= need:
                dec.update(device="cuda", cuda_index=i, reason=f"GPU {i} free {f:.0f} MB >= need {need} MB")
            else:
                dec["reason"] = f"best GPU {i} free {f:.0f} MB < need {need} MB (estimate + 2 GB headroom)"
        if mode == "cuda" and dec["device"] != "cuda":
            refuse(f"--device cuda but {dec['reason']}; nothing started (use --device auto or cpu)", 2)
        if mode == "auto" and dec["device"] == "cpu":
            dec["reason"] = "auto -> CPU fallback: " + dec["reason"]
    _DEV.update(device=dec["device"], cuda_visible="" if dec["device"] == "cpu" else str(dec["cuda_index"]))
    os.environ["CUDA_VISIBLE_DEVICES"] = _DEV["cuda_visible"]
    if dec["device"] == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # deterministic cuBLAS
        os.environ["DEVICE_0167"] = "cuda"
        os.environ["CAP_MB_0167"] = str(VRAM_EST[step]["tensor_cap_mb"])
    else:
        os.environ["DEVICE_0167"] = "cpu"
    log(f"device decision {step}: {dec['device']} ({dec['reason']}); need {need} MB, free "
        f"{'NA' if dec['free_mb'] is None else round(dec['free_mb'])} MB")
    return dec


def check_cpu_env(device=None):
    """CPU mode: CUDA_VISIBLE_DEVICES must be "" (at import AND now). GPU mode: "" at import, then exactly the one
    index chosen by decide_device (inherited by spawned workers through DEVICE_0167)."""
    if CUDA_AT_IMPORT != "":
        refuse('CUDA_VISIBLE_DEVICES must be set to "" at launch (LAUNCH.sh does this; GPU is chosen per step)', 2)
    device = device or os.environ.get("DEVICE_0167", "cpu")
    cur = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if device == "cpu":
        if cur != "":
            refuse('CPU mode: CUDA_VISIBLE_DEVICES must be ""', 2)
    elif device == "cuda":
        if cur is None or not cur.isdigit():
            refuse("GPU mode: CUDA_VISIBLE_DEVICES must be exactly one index chosen by the free-VRAM check", 2)
    else:
        refuse(f"DEVICE_0167 {device!r} invalid", 2)


def check_threads_env():
    for v in THREAD_VARS:
        if os.environ.get(v) != str(THREADS_PER_WORKER):
            refuse(f"{v} must be {THREADS_PER_WORKER} (0150 parity; <= {MAX_TOTAL_THREADS} threads total)", 2)


def _has_B_flag():
    argv = list(getattr(sys, "orig_argv", []))[1:]
    for a in argv:
        if a == "-B" or (a.startswith("-") and not a.startswith("--") and len(a) > 1 and "B" in a[1:] and a[1:].isalpha()):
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
    if os.environ.get("DEVICE_0167", "cpu") != "cpu":
        refuse("DEVICE_0167 must not be preset at launch", 2)
    check_cpu_env("cpu")
    if threads:
        check_threads_env()
    w = int(workers)
    if w < 1 or w > MAX_WORKERS or w * THREADS_PER_WORKER > MAX_TOTAL_THREADS:
        refuse(f"--workers {w} outside 1..{MAX_WORKERS} (<= {MAX_TOTAL_THREADS} torch threads)", 2)
    return w


def torch_cpu_guard(torch, step=None):
    """Worker init. CPU: torch must see no CUDA device. GPU (decided per step): exactly one visible device, the 0150
    ssl0150.device_guard (deterministic algorithms, min free VRAM, per-process memory-fraction cap = estimate)."""
    device = os.environ.get("DEVICE_0167", "cpu")
    check_cpu_env(device)
    info = {"device": device}
    if device == "cpu":
        if torch.cuda.is_available() or torch.cuda.device_count() != 0:
            refuse("CPU ONLY: torch sees a CUDA device although CUDA_VISIBLE_DEVICES is empty", 2)
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            refuse("GPU mode: torch must see exactly one CUDA device", 2)
        import ssl0150 as ssl
        cap = float(os.environ.get("CAP_MB_0167", "1024"))
        info["cuda"] = ssl.device_guard("cuda:0", min_free_mb=cap, max_vram_mb=cap)
    torch.set_num_threads(THREADS_PER_WORKER)
    if torch.get_num_threads() != THREADS_PER_WORKER:
        refuse("torch thread count could not be set to 4", 2)
    if not selftest_mode() and torch.__version__ != PINS["torch_version"]:
        refuse(f"torch {torch.__version__} != {PINS['torch_version']} (0150 parity needs the same torch)", 3)
    info.update(torch=torch.__version__, threads=torch.get_num_threads(), cuda_available=bool(device == "cuda"))
    return info


# ------------------------------------------------------------------ I/O (write-once, never delete)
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
    assert_no_banned(list(arrays), "0167 work npz keys")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        np.savez(f, **arrays)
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


def all_keys(o, acc=None):
    acc = [] if acc is None else acc
    if isinstance(o, dict):
        for k, v in o.items():
            acc.append(str(k))
            all_keys(v, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            all_keys(v, acc)
    return acc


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
    r165.assert_no_night_ids(obj, Path(path).name)
    assert_no_banned(all_keys(obj), f"output keys of {Path(path).name}")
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


def run_info():
    import platform
    return {"python": platform.python_version(), "numpy": np.__version__, "exp": EXP, "core": VERSION,
            "nice": os.nice(0), "threads": {v: os.environ.get(v) for v in THREAD_VARS},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": os.environ.get("DEVICE_0167", "cpu"),
            "clock": stamp(),
            "selftest": selftest_mode()}


# ------------------------------------------------------------------ demographics: allow-listed columns only
DEMO_ALLOW = ("SiteID", "BidsFolder", "SessionID", "Age", "Cognitive_Impairment")


def load_demo_labels(demo_csv, spmod, ids_by_site):
    """Same rule as vendored ci_eval.load_labels (night id = f'{BidsFolder}_ses-{SessionID}', parse_bool, Age,
    SiteID check, CI+ per site check) but pandas parses ONLY the allow-listed columns (usecols), so no other column
    (e.g. any date / follow-up / visit column) is ever read. Used for the CI label and age matching only."""
    import pandas as pd
    assert_no_banned(DEMO_ALLOW, "demographics allow-list")
    p = Path(demo_csv)
    if not p.is_file():
        refuse("demographics csv not found", 5)
    df = pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c in DEMO_ALLOW)
    if set(df.columns) != set(DEMO_ALLOW):
        refuse(f"demographics csv lacks allow-listed columns {sorted(set(DEMO_ALLOW) - set(df.columns))}", 5)
    rid = [f"{ce.clean_identifier(b)}_ses-{ce.norm_session(s)}" for b, s in zip(df["BidsFolder"], df["SessionID"])]
    df = df.assign(_rid=rid)
    ids_all = [i for s in SITES for i in ids_by_site[s]]
    sub = df[df["_rid"].isin(set(ids_all))]
    if sub["_rid"].duplicated().any():
        refuse("demographics: some split nights appear more than once", 5)
    sub = sub.set_index("_rid")
    if any(i not in sub.index for i in ids_all):
        refuse("demographics: some split nights have no row", 5)
    sub = sub.loc[ids_all]
    y = np.asarray(spmod.parse_bool(sub["Cognitive_Impairment"]), int)
    age = pd.to_numeric(sub["Age"], errors="coerce").to_numpy(float)
    if not np.isfinite(age).all():
        refuse("demographics: non-finite Age for some split nights", 5)
    site = np.array([s for s in SITES for _ in ids_by_site[s]])
    if (sub["SiteID"].map(ce.clean_identifier).to_numpy() != site).any():
        refuse("demographics SiteID != split site for some nights", 5)
    pos = {s: int(y[site == s].sum()) for s in SITES}
    if pos != {k: int(v) for k, v in PINS["expect_pos"].items()}:
        refuse(f"CI+ per site {pos} != pinned {PINS['expect_pos']}", 5)
    return y, age, site, {"demographics_md5": md5(p), "n_allowlisted_columns_read": len(DEMO_ALLOW), "n": int(y.size),
                          "pos_by_site": pos}


def import_score_pool(path):
    """Audited score_pool (md5 6776db45...) + its lotus_metric (md5 92de55dc...) via vendored ci_eval."""
    return ce.import_score_pool(path)
