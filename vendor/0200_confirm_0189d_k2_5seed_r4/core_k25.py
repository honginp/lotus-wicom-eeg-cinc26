"""0200 confirm 0189d K2 5-seed extension: paths, seals, write-once, refuse.
Does not edit locked 0189d or 0200 trees. New ROOTs only. RnD does not launch."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

EXP = "0200_confirm_0189d_k2_5seed_r4"
VERSION = "k2-5seed-ext 4.0.0"
SEEDS_ALL = (56, 57, 58, 59, 60)
SEEDS_NEW = (59, 60)
SEEDS_REUSE = (56, 57, 58)
FOLDS = ("I0006", "I0002", "S0001")
ENC_NAMES = (
    "weak_a0.1", "weak_a0.3", "weak_a1.0",
    "strong_a0.1", "strong_a0.3", "strong_a1.0",
)
ARMS = ("B1", "B2")
FIT_CELLS = ("K1", "B3SWADxL3")
HEAD_OF = {"K1": "L2", "B3SWADxL3": "L3"}
EMB_OF = {
    "K1": ("B1", "swad26_50"),
    "B3SWADxL3": ("B2", "swad26_50"),
}
SWAD_EPOCHS = (26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50)
SWAD_TAG = "swad26_50"
SWAD_PRINT = "fixed 26-50"
THREADS_PER_WORKER = 4
MAX_WORKERS = 2
MEMORY_MAX = 25769803776  # 24 GiB
MEMORY_SWAP_MAX = 0
KERNEL_HEADROOM_MIB = 64
PY_OFFICIAL = "/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python"
GO_ENV = "HEAD_K25_LAUNCH_GO"

SEAL_0189D = "34c69eb925237a3f701b795643570bf7"
SEAL_0200_R2 = "0b7fac5f9fc2e953cab4d3e33af8b8d6"
SEAL_K25_R2 = "9d4e83ed0171af003743bb381e096880"  # sealed r2, do not edit
SEAL_K25_R3 = "211cff7ed19a9dd2114bb534453c090c"  # sealed r3, do not edit
DESIGN_MD5 = "08045d0340928412ec62a0071201ba3b"
PINS_DESIGN_MD5 = "a7424aedf6ac8d986741d29f51746ecf"
PINS_JSON_MD5 = "bb97c7040acd026e4cce91210810ee1a"
WORLD_MD5 = "ab75609f77ab54be9237318cbd02dc56"
IDS_MD5_OFFICIAL = "a0330d55cf1de8a84dbb16cafc36e698"
LOTUS_METRIC_MD5 = "92de55dcc4ece51e7b8b64e07dea44c1"
PINS_RUN_0200_MD5 = "ca2f70a4fa7e2a4f20b190dfb8f8b228"

ROOT_0189D_3SEED = "/media/user/d/HONGYI/0189d_swad_3seed_r1"
ROOT_0200_R2 = "/media/user/d/HONGYI/0200_confirm_0189d_r1_r2"
PINS_RUN_0200 = "/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1/pins_run.json"
D150_OFFICIAL = "/media/user/d/HONGYI/0150_ssl_siren_r2"
POOL_0200_OFFICIAL = "/media/user/d/HONGYI/matcha_loso/score_pool.py"
# Box copy used only by the official-shaped world selftest (read-only).
OFFICIAL_WORLD_COPY = "/workspace/rnd/exp/_head_checks/p2_eogh_r2_copy/ecg_dissect_20261114/inputs/world_0189d.npz"
OFFICIAL_MANIFEST_COPY = "/workspace/rnd/exp/_head_checks/p2_eogh_r2_copy/ecg_dissect_20261114/inputs/manifest.npz"
PROPOSED_ROOT_A = "/media/user/d/HONGYI/0189d_swad_s59s60_r1"
PROPOSED_ROOT_B = "/media/user/d/HONGYI/0200_confirm_0189d_k2_5seed_r2"
PROPOSED_TMPR = "/media/user/d/HONGYI/tmp/0200_confirm_0189d_k2_5seed_r2"

POLE_702 = {
    "median_SSM": 0.7899319642968604,
    "median_S0001": 0.5710297073933438,
    "poin": 0.9659956895417741,
    "mean5_SSM": 0.7945509019412023,
}

# rc 0 ok | 2 guard/arg | 3 probe / package md5 | 4 write-once / ROOT exists | 5 missing input | 6 env | 7 pins / recipe


def pkg_dir() -> Path:
    return Path(__file__).resolve().parent


def vendor_0189d() -> Path:
    return pkg_dir() / "vendor" / "0189d"


def vendor_0200() -> Path:
    return pkg_dir() / "vendor" / "0200_r2"


def md5(p: Path | str) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def md5_text(xs) -> str:
    """Official 0189d / steps0189d / core0189d.md5_text: join lines with newline, no trailing newline."""
    if isinstance(xs, (bytes, bytearray)):
        return hashlib.md5(xs).hexdigest()
    if isinstance(xs, str):
        return hashlib.md5(xs.encode()).hexdigest()
    return hashlib.md5("\n".join(str(x) for x in xs).encode()).hexdigest()


def load_pins() -> dict:
    return json.loads((pkg_dir() / "pins_k25.json").read_text())


def refuse(msg: str, rc: int = 2) -> None:
    sys.stderr.write(f"REFUSED: {msg}\n")
    raise SystemExit(rc)


def selftest_mode() -> bool:
    return os.environ.get("LOTUS_K25_SELFTEST") == "1"


def authorized() -> bool:
    if selftest_mode():
        return True
    return os.environ.get(GO_ENV, "") == "1"


def launch_authorized_file() -> bool:
    p = pkg_dir() / "LAUNCH_AUTHORIZED"
    if not p.is_file():
        return False
    return p.read_text().strip().lower() == "true"


def require_launch(step: str) -> None:
    if launch_authorized_file():
        refuse(f"{step}: sealed LAUNCH_AUTHORIZED must stay false; do not flip it", 2)
    if not authorized():
        refuse(f"{step}: needs {GO_ENV}=1 after Head ACCEPT (package LAUNCH_AUTHORIZED stays false)", 2)


def _real(p: Path | str) -> Path:
    return Path(p).resolve()


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def protected_paths() -> list[Path]:
    pins = load_pins()
    out = [
        Path(ROOT_0189D_3SEED),
        Path(ROOT_0200_R2),
        Path(PINS_RUN_0200),
    ]
    for s in pins.get("do_not_edit_or_overwrite", []):
        out.append(Path(s))
    # official 0219 outs: never write under these prefixes
    out.extend([
        Path("/media/user/d/HONGYI/tmp/0219_realstorage_20261121a"),
        Path("/media/user/d/HONGYI/0219_named_physio_seq"),
    ])
    return out


def assert_not_protected(target: Path | str, *, kind: str = "write") -> Path:
    t = Path(target)
    # resolve only existing parents for proposed new roots
    try:
        rt = t.resolve() if t.exists() else Path(os.path.abspath(t))
    except OSError:
        rt = Path(os.path.abspath(t))
    for p in protected_paths():
        try:
            rp = p.resolve() if p.exists() else Path(os.path.abspath(p))
        except OSError:
            rp = Path(os.path.abspath(p))
        if rt == rp or _is_under(rt, rp):
            refuse(f"{kind} path is protected and must not be overwritten: {rt}", 4)
    return rt


def write_once(path: Path, data: bytes) -> str:
    path = Path(path)
    assert_not_protected(path)
    if path.exists():
        refuse(f"write-once: already exists: {path}", 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if tmp.exists():
        refuse(f"write-once: stale tmp exists: {tmp}", 4)
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return md5(path)


def write_json_once(path: Path, obj) -> str:
    return write_once(Path(path), (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def write_text_once(path: Path, text: str) -> str:
    return write_once(Path(path), text.encode())


def save_npz_once(path: Path, **arrays) -> str:
    import io
    import numpy as np
    path = Path(path)
    assert_not_protected(path)
    if path.exists():
        refuse(f"write-once: already exists: {path}", 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return write_once(path, buf.getvalue())


def checked(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_file():
        refuse(f"missing input: {p}", 5)
    return p


def assert_parent_seals() -> dict:
    a = vendor_0189d() / "MD5SUMS"
    b = vendor_0200() / "MD5SUMS"
    sa, sb = md5(a), md5(b)
    if sa != SEAL_0189D:
        refuse(f"vendor 0189d seal {sa} != {SEAL_0189D}", 7)
    if sb != SEAL_0200_R2:
        refuse(f"vendor 0200 r2 seal {sb} != {SEAL_0200_R2}", 7)
    des = vendor_0200() / "DESIGN.md"
    pd = vendor_0200() / "pins_design.json"
    pj = vendor_0200() / "pins.json"
    for p, exp, name in (
        (des, DESIGN_MD5, "DESIGN.md"),
        (pd, PINS_DESIGN_MD5, "pins_design.json"),
        (pj, PINS_JSON_MD5, "pins.json"),
    ):
        h = md5(p)
        if h != exp:
            refuse(f"locked {name} md5 {h} != {exp}", 7)
    return {"0189d": sa, "0200_r2": sb, "DESIGN": DESIGN_MD5,
            "pins_design": PINS_DESIGN_MD5, "pins.json": PINS_JSON_MD5}


def add_vendor_syspath() -> None:
    """Import vendored 0200/0189d without editing them. Package modules stay first."""
    for p in (str(vendor_0200()), str(vendor_0189d())):
        if p not in sys.path:
            sys.path.append(p)


def roots() -> dict:
    if selftest_mode():
        base = Path(os.environ["LOTUS_K25_SELFTEST_ROOT"])
        return {
            "root_a": str(base / "root_a"),
            "root_b": str(base / "root_b"),
            "tmpr": str(base / "tmp"),
            "d_0189d": os.environ.get("LOTUS_K25_D_0189D", str(base / "d_0189d_ro")),
            "d150": os.environ.get("LOTUS_K25_D150", str(base / "d150")),
            "r_0200": os.environ.get("LOTUS_K25_R_0200", str(base / "r_0200_ro")),
        }
    return {
        "root_a": os.environ.get("ROOT_K25_A", PROPOSED_ROOT_A),
        "root_b": os.environ.get("ROOT_K25_B", PROPOSED_ROOT_B),
        "tmpr": os.environ.get("TMPR_K25", PROPOSED_TMPR),
        # World + F-B only (read-only locked 3-seed ROOT).
        "d_0189d": os.environ.get("D_0189D", ROOT_0189D_3SEED),
        # Manifest + nights from official 0150 (not the 3-seed cache).
        "d150": os.environ.get("D150_K25") or os.environ.get("D150_0189D") or D150_OFFICIAL,
        "r_0200": os.environ.get("R_0200", ROOT_0200_R2),
    }


def P_a(*parts) -> Path:
    return Path(roots()["root_a"], *parts)


def P_b(*parts) -> Path:
    return Path(roots()["root_b"], *parts)


def log(msg: str) -> None:
    sys.stderr.write(f"[{EXP}] {msg}\n")



def job_json_rel(t, f, e, s) -> str:
    return f"results/pretrain/{t}_{f}_{e}_s{s}.json"


def resume_inventory_root_a(root=None) -> dict:
    """Read-only inventory of ROOT A for resume. Does not write or delete."""
    root = Path(root if root is not None else roots()["root_a"])
    jobs = pretrain_jobs()
    b1 = [j for j in jobs if j[0] == "B1"]
    b2 = [j for j in jobs if j[0] == "B2"]

    def _has(j):
        t, f, e, s = j
        return (root / job_json_rel(t, f, e, s)).is_file()

    n_b1 = sum(1 for j in b1 if _has(j))
    n_b2 = sum(1 for j in b2 if _has(j))
    remaining = [(t, f, e, s) for t, f, e, s in jobs if not _has((t, f, e, s))]
    empty_b2 = root / "work" / "ckpt" / "B2" / "I0006" / "weak_a0.1" / "seed59"
    embed_json = root / "results" / "embed_k25.json"
    return {
        "root_a": str(root),
        "exists": root.is_dir(),
        "n_b1_json": n_b1,
        "n_b1_expected": len(b1),
        "n_b2_json": n_b2,
        "n_b2_expected": len(b2),
        "n_json_present": n_b1 + n_b2,
        "n_remaining": len(remaining),
        "remaining_first": (list(remaining[0]) if remaining else None),
        "embed_k25_json": embed_json.is_file(),
        "empty_b2_dir_present": empty_b2.is_dir(),
        "empty_b2_dir": str(empty_b2),
        "resume": bool(root.is_dir()),
        "skip_existing_json": True,
        "do_not_rewrite_b1": True,
        "do_not_rewrite_b2": True,
    }


def pretrain_jobs():
    out = []
    for t in ARMS:
        for s in SEEDS_NEW:
            for f in FOLDS:
                for e in ENC_NAMES:
                    out.append((t, f, e, s))
    return out


def job_tag(t, f, e, s) -> str:
    return f"{t}_{f}_{e}_s{s}"


def fit_tasks():
    out = []
    for cell in FIT_CELLS:
        for f in FOLDS:
            for e in ENC_NAMES:
                for s in SEEDS_NEW:
                    out.append({"cell": cell, "fold": f, "enc": e, "seed": int(s),
                                "head": HEAD_OF[cell]})
    return out


def our_fit_rel(cell, f, e, s) -> str:
    return f"work/fit/{cell}__{f}__{e}__s{s}.npz"


def official_reuse_fit(r_0200: Path, cell, f, e, s) -> Path:
    return Path(r_0200) / "work" / "fit" / f"{cell}__{f}__{e}__s{s}.npz"


def emb_rel(arm, f, e, s, tag=SWAD_TAG) -> str:
    # Official 0189d / 0200 layout: work/emb/{traj}/{fold}/{enc}/seed{seed}_{tag}.npy
    return f"work/emb/{arm}/{f}/{e}/seed{int(s)}_{tag}.npy"


def ckpt_rel(t, f, e, s) -> str:
    # Official 0189d layout: work/ckpt/{arm}/{fold}/{enc}/seed{seed}
    return f"work/ckpt/{t}/{f}/{e}/seed{int(s)}"


def official_poin(ssm, s0001) -> float:
    return 0.5 * float(ssm) + float(s0001)


def official_median5(per_seed: dict) -> dict:
    """Official 5-seed number = median of five per-seed SSMs (702 pin construction).
    Site medians are labeled as site medians. Official SSM is not 1/2 of two site medians.
    Official poin = 1/2 * official_SSM + official_S0001 (S0001 = median of five per-seed S0001).
    """
    import numpy as np
    ssms = [float(per_seed[s]["SSM"]) for s in SEEDS_ALL]
    s0001s = [float(per_seed[s]["S0001"]) for s in SEEDS_ALL]
    i2 = [float(per_seed[s]["I0002"]) for s in SEEDS_ALL]
    i6 = [float(per_seed[s]["I0006"]) for s in SEEDS_ALL]
    official_ssm = float(np.median(ssms))
    official_s0001 = float(np.median(s0001s))
    site_medians = {
        "I0002": float(np.median(i2)),
        "I0006": float(np.median(i6)),
        "S0001": official_s0001,
    }
    half_sites = 0.5 * (site_medians["I0002"] + site_medians["I0006"])
    return {
        "official_5seed_median_SSM": official_ssm,
        "official_5seed_median_S0001": official_s0001,
        "official_5seed_poin": official_poin(official_ssm, official_s0001),
        "site_medians": site_medians,
        "site_medians_are_site_medians": True,
        "official_SSM_is_not_half_of_two_site_medians": True,
        "half_of_I0002_I0006_site_medians": half_sites,
        "per_seed_SSM": {str(s): float(per_seed[s]["SSM"]) for s in SEEDS_ALL},
        "construction": "median of five per-seed SSM values; same construction as the official 702 5-seed pin",
    }




def world_paths() -> dict:
    """World and F-B from the locked 3-seed ROOT; manifest and nights from official D150."""
    R = roots()
    return {
        "world": Path(R["d_0189d"]) / "work" / "world_0189d.npz",
        "fb": Path(R["d_0189d"]) / "work" / "fb_0189d.npz",
        "manifest": Path(R["d150"]) / "work" / "cache" / "manifest.npz",
        "nights_dir": Path(R["d150"]) / "work" / "cache" / "nights",
    }


def decode_world_0189d(world_path: Path | str) -> dict:
    """Official steps0189d.world decode on an explicit path (site row-wise ASCII, ids_md5 bytes.decode)."""
    import numpy as np
    z = np.load(world_path, allow_pickle=False)
    w = {k: z[k] for k in z.files}
    w["site"] = np.asarray([bytes(r).decode() for r in w["site"]])
    w["ids_md5"] = bytes(w["ids_md5"]).decode()
    return w


def world_ids():
    """Official 0189d check: 0150 manifest order vs decoded world ids_md5 + usable."""
    import numpy as np
    p = world_paths()
    if not p["manifest"].is_file() or not p["world"].is_file():
        refuse(f"official world/manifest missing: world={p['world']} manifest={p['manifest']}", 5)
    if md5(p["world"]) != WORLD_MD5 and not selftest_mode():
        refuse(f"world_0189d.md5 {md5(p['world'])} != {WORLD_MD5}", 7)
    z = np.load(p["manifest"], allow_pickle=False)
    w = decode_world_0189d(p["world"])
    order = [str(x) for x in z["night_ids"].tolist()]
    if md5_text(order) != w["ids_md5"] or not np.array_equal(np.asarray(z["usable"], bool), w["usable"].astype(bool)):
        refuse("0150 manifest order / usable != prep world", 7)
    return order, w["site"], w["usable"].astype(bool)


def pin_0189d_write_root(root_a: Path | str) -> dict:
    """Pin vendored 0189d write env so c.P / ROOT_0189D cannot land on the locked 3-seed ROOT.
    SHIM out_root and ROOT_0189D both equal the new ROOT A. D150_0189D is official D150 (nights+manifest)."""
    ra = Path(os.path.abspath(root_a))
    assert_not_protected(ra, kind="ROOT_0189D write")
    locked = Path(os.path.abspath(ROOT_0189D_3SEED))
    if ra == locked or _is_under(ra, locked):
        refuse("ROOT_0189D for writes must be the new ROOT A, not the locked 3-seed ROOT", 4)
    if not selftest_mode():
        for k in ("LOTUS_0189D_SELFTEST", "LOTUS_0189D_SELFTEST_ROOT", "LOTUS_0189D_EXT"):
            if os.environ.get(k):
                refuse(f"{k} set outside the 0189d selftest; would redirect vendored c.P", 2)
    os.environ["ROOT_0189D"] = str(ra)
    d150 = Path(os.path.abspath(roots()["d150"]))
    os.environ["D150_0189D"] = str(d150)
    tmpr = Path(os.path.abspath(roots()["tmpr"]))
    os.environ["TMPR_0189D"] = str(tmpr)
    return {"root": str(ra), "d150": str(d150), "tmpr": str(tmpr)}


def assert_0189d_write_pin(c0189, root_a: Path | str) -> None:
    got = Path(os.path.abspath(c0189.roots()["root"]))
    want = Path(os.path.abspath(root_a))
    locked = Path(os.path.abspath(ROOT_0189D_3SEED))
    if got == locked or _is_under(got, locked):
        refuse("vendored c.P / roots()['root'] still points at the locked 3-seed ROOT", 4)
    if got != want:
        refuse(f"vendored ROOT_0189D is {got}, expected new ROOT A {want}", 4)
    p0 = Path(os.path.abspath(c0189.P()))
    if p0 == locked or _is_under(p0, locked):
        refuse("vendored c.P() still resolves to the locked 3-seed ROOT", 4)


def official_score_pool() -> str | None:
    """Official Phase B uses the audited 0200 LAUNCH default. Never get_spa(None) outside selftest."""
    if selftest_mode():
        return os.environ.get("SCORE_POOL_K25") or os.environ.get("POOL_0200")
    p = os.environ.get("SCORE_POOL_K25") or os.environ.get("POOL_0200") or POOL_0200_OFFICIAL
    if not Path(p).is_file():
        refuse(f"official Phase B score_pool missing: {p}", 5)
    return p

def check_cpu_env(step: str = "CPU step") -> None:
    """Refuse unless CUDA_VISIBLE_DEVICES is exactly empty. Shared by CPU steps.

    Pass the actual CPU step name (embed or heads) so the refuse names the
    call site. Unset is not empty: the official check is cvd == "".
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET")
    if cvd != "":
        refuse(f'{step} is CPU only: CUDA_VISIBLE_DEVICES must be "" (got {cvd!r})', 6)


def assert_workers(w: int) -> int:
    w = int(w)
    if w not in (1, 2):
        refuse("--workers must be 1 or 2 (x4 threads)", 2)
    return w
