"""oofgate v1.0 (rnd 2026-10-21): shared gate + loader for exp B2 / 0131 / 0132.

IDENTICAL copy in /workspace/rnd/exp/{B2,0131,0132}/oofgate.py (same md5; MD5SUMS of each package lists it).
Input = one npz per test site, written by 0127 eval_e1_stage.py (code/eval_e1_stage.py lines 304-310):
  <L>/folds/<SITE>/record_level_logs/*.npz  (exactly one, *.partial.npz ignored)
  arrays : night_ids [K] str, offsets [K+1] int64 (night k = epochs offsets[k]:offsets[k+1]), epoch_index [N],
           prob [N,5] float32 (columns in class_order), logits_e1_native [N,5] (native E1 order, NOT used),
           e1_eligible [N] bool, human_idx / caisr_idx [N] int8 (index into class_order, -1 = not scored),
           a1_human_idx [N] int8 (-2 = A1 labels not given)
  scalars: fold, part, split_md5, checkpoint_sha256, class_order, label, state (0-d arrays)

Gate (every driver calls gate_and_load before reading anything else):
  1. --oof-verified <attestation.json> must be given (explicit flag); missing -> REFUSED rc 2.
     Attestation (written by whoever did the separate out-of-fold check, NOT by these scripts):
       {"oof_check": "PASS", "fold_specific_checkpoints": true, "split_md5": "<locked md5>",
        "checkpoint_sha256": {"S0001": "<64 hex>", "I0006": "<64 hex>", "I0002": "<64 hex>"},
        "checked_by": "...", "checked_at": "..."}
  2. split json md5 == LOCKED_SPLIT_MD5 (main_loso_v1, PROTOCOL section 2).
  3. every site npz: split_md5 == locked (starts with f3e59ce8), fold == site dir, part == 'test',
     class_order read from the file (never hard-coded) and must be a permutation of W,N1,N2,N3,REM.
  4. checkpoint_sha256: the 3 values must be pairwise DISTINCT and equal the attestation value per site
     (= documented fold-specific). Log line 'OOF_GATE PASS ...' is printed (sha prefixes only).
  4b. explicit leak check: <data_root>/shared_e1/<SITE>/e1_summary.json (written by 0127 pretrain_e1.py) must exist and
     say transductive_staging_label_leak == false, arm == fold_train, fold == SITE, split_md5 == locked, and
     checkpoint_sha256 == the npz value. Anything else -> REFUSED rc 2.
  5. night set of each npz == split rounds[site]['test']; the training nights of round S (train+val) == union of
     the other two sites' test nights (so every night's prediction is out-of-fold for its own round).
Night ids are never printed; messages carry counts only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

VERSION = "oofgate 1.2"
LOCKED_SPLIT_MD5 = "f3e59ce870f1340759bc3ec675f27c40"   # PROTOCOL.md section 2 (main_loso_v1)
LOCKED_SPLIT_PREFIX = "f3e59ce8"
SITES = ("S0001", "I0006", "I0002")
EXPECT_TEST = {"S0001": 815, "I0006": 189, "I0002": 47}   # PROTOCOL section 2 (total 1051)
CANON = ("W", "N1", "N2", "N3", "REM")
SCHEMA = "main_loso_v1"
REQUIRED_ARRAYS = ("night_ids", "offsets", "epoch_index", "prob", "logits_e1_native", "e1_eligible",
                   "human_idx", "caisr_idx", "a1_human_idx")
REQUIRED_SCALARS = ("fold", "part", "split_md5", "checkpoint_sha256", "class_order", "label", "state")
ID_PATTERN = re.compile(r"sub-[A-Za-z]\d{4}\d+")
assert LOCKED_SPLIT_MD5.startswith(LOCKED_SPLIT_PREFIX)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")


def cpu_only_env(n_threads: str = "4") -> None:
    """Call BEFORE numpy is imported. CPU only; thread caps unless Head already set them."""
    for v in THREAD_VARS:
        os.environ.setdefault(v, n_threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def refuse(msg: str, rc: int = 2) -> None:
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def person_of(rid: str) -> str:
    if "_ses-" not in rid:
        refuse("night id without _ses- (id withheld)", 3)
    return rid.split("_ses-")[0]


# ------------------------------------------------------------------ attestation + split
def load_attestation(path) -> dict:
    if path is None:
        refuse("--oof-verified <attestation.json> is required. The out-of-fold check is done separately; "
               "pass the attestation it produced (oof_check=PASS, fold_specific_checkpoints=true, "
               "checkpoint_sha256 per site). Nothing was read.")
    p = Path(path)
    if not p.is_file():
        refuse("--oof-verified file not found; the out-of-fold check must be completed first")
    try:
        a = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        refuse(f"--oof-verified is not valid JSON ({type(e).__name__})")
    if not isinstance(a, dict) or a.get("oof_check") != "PASS":
        refuse("--oof-verified attestation does not say oof_check == 'PASS'")
    if a.get("fold_specific_checkpoints") is not True:
        refuse("--oof-verified attestation does not document fold_specific_checkpoints == true")
    if a.get("split_md5") != LOCKED_SPLIT_MD5:
        refuse("--oof-verified attestation split_md5 != locked main_loso_v1 md5")
    sha = a.get("checkpoint_sha256")
    if not isinstance(sha, dict) or set(sha) != set(SITES):
        refuse(f"--oof-verified attestation checkpoint_sha256 must map exactly {SITES}")
    for s, v in sha.items():
        if not (isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)):
            refuse(f"--oof-verified attestation checkpoint_sha256[{s}] is not a 64-hex sha256")
    if len(set(sha.values())) != len(SITES):
        refuse("--oof-verified attestation lists the same checkpoint_sha256 for several sites (not fold-specific)")
    return {"md5": md5_file(p), "checkpoint_sha256": dict(sha)}


def load_split(path) -> dict:
    p = Path(path) if path else None
    if p is None or not p.is_file():
        refuse("--split main_loso_v1.json not found")
    got = md5_file(p)
    if got != LOCKED_SPLIT_MD5:
        refuse(f"split md5 {got[:8]}... != locked main_loso_v1 {LOCKED_SPLIT_MD5[:8]}... (only the locked split)")
    try:
        spec = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        refuse(f"split file is not valid JSON ({type(e).__name__})")
    if not isinstance(spec, dict) or spec.get("schema_version") != SCHEMA:
        refuse(f"split schema != {SCHEMA}")
    rounds = spec.get("rounds")
    if not isinstance(rounds, dict) or set(rounds) != set(SITES):
        refuse("split rounds malformed")
    for s in SITES:
        for k in ("train", "val", "test"):
            v = rounds[s].get(k) if isinstance(rounds[s], dict) else None
            if not isinstance(v, list) or not all(isinstance(i, str) for i in v) or len(set(v)) != len(v):
                refuse(f"split round {s} '{k}' malformed or has duplicates")
        parts = {k: {person_of(i) for i in rounds[s][k]} for k in ("train", "val", "test")}
        for a_, b_ in (("train", "val"), ("train", "test"), ("val", "test")):
            if parts[a_] & parts[b_]:
                refuse(f"split round {s}: person overlap {a_}/{b_} ({len(parts[a_] & parts[b_])} persons)")
    return {"md5": got, "rounds": rounds}


# ------------------------------------------------------------------ site npz
def _scalar(z, k) -> str:
    v = z[k]
    if v.shape != ():
        refuse(f"npz scalar field '{k}' is not 0-d")
    return str(v)


def find_site_npz(data_root, site) -> Path:
    d = Path(data_root) / "folds" / site / "record_level_logs"
    c = sorted(p for p in d.glob("*.npz") if not p.name.endswith(".partial.npz")) if d.is_dir() else []
    if len(c) != 1:
        refuse(f"{site}: expected exactly one *.npz in folds/{site}/record_level_logs, found {len(c)}")
    return c[0]


def load_site(path, site: str) -> dict:
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in REQUIRED_ARRAYS + REQUIRED_SCALARS if k not in z.files]
        if missing:
            refuse(f"{site}: npz lacks keys {missing}")
        meta = {k: _scalar(z, k) for k in REQUIRED_SCALARS}
        if meta["split_md5"] != LOCKED_SPLIT_MD5:     # full md5 equality (LOCKED_SPLIT_MD5 starts with f3e59ce8)
            refuse(f"{site}: npz split_md5 {meta['split_md5'][:8]}... is not the locked main_loso_v1 split")
        if meta["fold"] != site:
            refuse(f"{site}: npz fold field != site directory")
        if meta["part"] != "test":
            refuse(f"{site}: npz part != 'test' (only out-of-fold test predictions are allowed)")
        names = [c.strip() for c in meta["class_order"].split(",")]
        if sorted(names) != sorted(CANON) or len(names) != 5:
            refuse(f"{site}: class_order {names} is not a permutation of {CANON}")
        a = {k: z[k] for k in REQUIRED_ARRAYS}
    ids = a["night_ids"].astype(str)
    off = a["offsets"].astype(np.int64)
    n = a["prob"].shape[0]
    if a["prob"].ndim != 2 or a["prob"].shape[1] != 5:
        refuse(f"{site}: prob shape {a['prob'].shape} != [N,5]")
    if off.shape != (ids.size + 1,) or off[0] != 0 or off[-1] != n or np.any(np.diff(off) < 1):
        refuse(f"{site}: offsets inconsistent with night count / epoch count")
    for k in ("epoch_index", "e1_eligible", "human_idx", "caisr_idx", "a1_human_idx"):
        if a[k].shape != (n,):
            refuse(f"{site}: {k} length != N")
    if len(set(ids.tolist())) != ids.size:
        refuse(f"{site}: duplicate night ids ({ids.size - len(set(ids.tolist()))})")
    if ids.size != EXPECT_TEST[site]:
        refuse(f"{site}: {ids.size} nights != locked split test count {EXPECT_TEST[site]}")
    nights_bad = sum(int(not np.array_equal(a["epoch_index"][off[i]:off[i + 1]], np.arange(off[i + 1] - off[i])))
                     for i in range(ids.size))
    if nights_bad:
        refuse(f"{site}: epoch_index is not 0..n-1 on {nights_bad} nights")
    elig = a["e1_eligible"].astype(bool)
    prob = a["prob"].astype(np.float64)
    if not np.isfinite(prob[elig]).all():
        refuse(f"{site}: non-finite prob on {int((~np.isfinite(prob[elig])).any(1).sum())} eligible epochs")
    perm = np.array([names.index(c) for c in CANON])          # canonical column j <- file column perm[j]
    to_canon = np.array([CANON.index(c) for c in names])       # file index i -> canonical index
    def remap(x):
        x = x.astype(np.int64)
        out = x.copy()
        ok = (x >= 0) & (x < 5)
        bad = (x >= 5) | ((x < 0) & (x != -1) & (x != -2))
        if bad.any():
            refuse(f"{site}: label index out of range on {int(bad.sum())} epochs")
        out[ok] = to_canon[x[ok]]
        return out
    return {"site": site, "night_ids": ids, "offsets": off, "prob": prob[:, perm], "eligible": elig,
            "human": remap(a["human_idx"]), "caisr": remap(a["caisr_idx"]), "a1_human": remap(a["a1_human_idx"]),
            "meta": meta, "class_order_file": names, "path_md5": md5_file(path)}


def gate_and_load(data_root, split_path, oof_verified, sites=SITES) -> tuple[dict, dict, dict]:
    """Order matters: the attestation is checked before any data file is opened."""
    att = load_attestation(oof_verified)
    split = load_split(split_path)
    data = {s: load_site(find_site_npz(data_root, s), s) for s in sites}
    sha = {s: data[s]["meta"]["checkpoint_sha256"] for s in sites}
    if len(set(sha.values())) != len(sites):
        refuse("checkpoint_sha256 is identical across site files: predictions are not from fold-specific "
               "checkpoints (cannot be out-of-fold)")
    for s in sites:
        if sha[s] != att["checkpoint_sha256"][s]:
            refuse(f"{s}: npz checkpoint_sha256 != the value documented in the --oof-verified attestation")
    check_e1_summaries(data_root, sha, sites)
    rounds = split["rounds"]
    for s in sites:
        if set(data[s]["night_ids"].tolist()) != set(rounds[s]["test"]):
            refuse(f"{s}: npz night set != split rounds[{s}].test (counts only: "
                   f"{len(set(data[s]['night_ids'].tolist()) ^ set(rounds[s]['test']))} differ)")
    if set(sites) == set(SITES):
        for s in SITES:
            others = set().union(*[set(data[o]["night_ids"].tolist()) for o in SITES if o != s])
            if set(rounds[s]["train"]) | set(rounds[s]["val"]) != others:
                refuse(f"round {s}: split train+val != union of the other two sites' test nights")
    print(f"OOF_GATE PASS: --oof-verified attestation md5 {att['md5'][:8]}; checkpoint_sha256 fold-specific "
          + " ".join(f"{s}={sha[s][:12]}" for s in sites)
          + f" ({len(set(sha.values()))} distinct, match attestation); split_md5={split['md5'][:8]} "
          f"(locked main_loso_v1); class_order read from file", flush=True)
    return att, split, data


def check_e1_summaries(data_root, sha, sites=SITES) -> None:
    """Explicit leak check against 0127 shared_e1/<fold>/e1_summary.json (cf. 0127 eval_e1_stage.check_e1)."""
    for s in sites:
        p = Path(data_root) / "shared_e1" / s / "e1_summary.json"
        if not p.is_file():
            refuse(f"{s}: shared_e1/{s}/e1_summary.json missing (explicit leak check needs it)")
        try:
            e = json.loads(p.read_text())
        except Exception as ex:  # noqa: BLE001
            refuse(f"{s}: shared_e1/{s}/e1_summary.json unreadable ({type(ex).__name__})")
        if e.get("transductive_staging_label_leak") is not False:
            refuse(f"{s}: e1_summary.json does not say transductive_staging_label_leak == false (LEAK or missing)")
        if e.get("arm") != "fold_train" or e.get("fold") != s:
            refuse(f"{s}: e1_summary.json arm/fold != fold_train/{s}")
        if e.get("split_md5") != LOCKED_SPLIT_MD5:
            refuse(f"{s}: e1_summary.json split_md5 != locked main_loso_v1")
        if e.get("checkpoint_sha256") != sha[s]:
            refuse(f"{s}: e1_summary.json checkpoint_sha256 != npz checkpoint_sha256")
    print("E1_LEAK_CHECK PASS: shared_e1/<fold>/e1_summary.json leak=false, fold_train, locked split, sha matches npz "
          f"({len(sites)} folds)", flush=True)


# ------------------------------------------------------------------ screen-json verification (0131 / 0132 full runs)
def verify_screen_json(path, md5_pinned, exp, split_md5, n_boot, code_md5_now, code_keys):
    """A full run is only allowed after a PASSING screen of the same experiment, pinned by md5 (LAUNCH.rnd.md),
    with the same n_boot, split and code md5s (driver + shared modules). The caller must also reproduce the screen
    round and FATAL on any difference."""
    if path is None:
        refuse(f"--rounds full needs --screen-json from a PASSING {exp} screen round (PROTOCOL s4)")
    if md5_pinned is None or not re.fullmatch(r"[0-9a-f]{32}", str(md5_pinned)):
        refuse("--rounds full needs --screen-json-md5 <32 hex> (the screen JSON md5 pinned in LAUNCH.rnd.md)")
    if not Path(path).is_file():
        refuse("--screen-json not found")
    if md5_file(path) != md5_pinned:
        refuse("--screen-json md5 != pinned --screen-json-md5 (edited or wrong file)")
    try:
        s = json.loads(Path(path).read_text())
    except Exception as e:  # noqa: BLE001
        refuse(f"--screen-json unreadable ({type(e).__name__})")
    if s.get("exp") != exp or s.get("rounds_mode") != "screen":
        refuse(f"--screen-json is not a {exp} screen result")
    if s.get("decision", {}).get("screen_pass") is not True:
        refuse(f"{exp} screen did not pass -> idea stops (PROTOCOL s4); full rounds refused")
    if s.get("gate", {}).get("split_md5") != split_md5:
        refuse("--screen-json split md5 differs")
    if s.get("n_boot") != n_boot:
        refuse(f"--screen-json n_boot {s.get('n_boot')} != this run's --n-boot {n_boot}")
    got = s.get("run", {}).get("code_md5", {})
    bad = [k for k in code_keys if got.get(k) != code_md5_now.get(k)]
    if bad:
        refuse(f"--screen-json was produced by different code (md5 mismatch: {bad})")
    return s


def same_number(x, y, tol=1e-9) -> bool:
    """Equality for reproduced metrics; NaN and None (NaN after strict-JSON cleaning) count as equal."""
    import math
    fx = None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)
    fy = None if y is None or (isinstance(y, float) and not math.isfinite(y)) else float(y)
    if fx is None or fy is None:
        return fx is None and fy is None
    return abs(fx - fy) < tol


def save_npz_new(path, **arrays) -> None:
    """Server-side per-night/per-epoch file. Written to '<name>.partial' (open 'xb') and renamed to <name> only when
    complete; refuses (rc 4) if <name> or a leftover <name>.partial exists. A crash leaves only the .partial file,
    which must be removed by hand (LAUNCH.rnd.md) before a rerun into the same workdir."""
    import numpy as np
    p = Path(path)
    tmp = p.with_name(p.name + ".partial")
    if p.exists():
        refuse(f"server-side file {p.name} already exists in --workdir (no overwrite; use a fresh workdir)", 4)
    try:
        f = open(tmp, "xb")
    except FileExistsError:
        refuse(f"leftover {tmp.name} in --workdir (crashed earlier run?); remove it (see LAUNCH.rnd.md) or use a fresh "
               "workdir", 4)
    with f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, p)


def cli(main_fn) -> None:
    """Entry point wrapper: Ctrl-C exits with its own code 130 (not rc 3); other exits unchanged."""
    try:
        main_fn()
    except KeyboardInterrupt:
        print("INTERRUPTED (Ctrl-C): exit 130; remove any *.partial left in --workdir before a rerun", file=sys.stderr,
              flush=True)
        raise SystemExit(130)


# ------------------------------------------------------------------ outputs
def all_ids(data: dict) -> set:
    return set().union(*[set(d["night_ids"].tolist()) for d in data.values()])


def assert_no_ids(text: str, ids) -> None:
    if ID_PATTERN.search(text) or any(i and i in text for i in ids):
        refuse("night id found in an aggregate output text; nothing written", 4)


def check_workdir(workdir, out) -> Path:
    if workdir is None:
        refuse("--workdir (server-side, per-night/per-epoch files) is required")
    w = Path(workdir).resolve()
    o = Path(out).resolve().parent
    if w == o or o in w.parents:
        refuse("--workdir must not be inside the aggregate output directory (per-night files must stay server-side)")
    w.mkdir(parents=True, exist_ok=True)
    return w


def clean(o):
    """Recursively make JSON-safe: numpy -> python, NaN/inf -> None (strict JSON)."""
    import math
    import numpy as np
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def write_json_new(out, obj, ids) -> None:
    txt = json.dumps(clean(obj), indent=2, sort_keys=False, allow_nan=False)
    assert_no_ids(txt, ids)
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(p, "x") as f:
            f.write(txt)
    except FileExistsError:
        refuse("output json already exists (no overwrite)", 4)


def run_info(files) -> dict:
    import numpy as np
    try:
        import sklearn
        skv = sklearn.__version__
    except Exception:  # noqa: BLE001
        skv = None
    return {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": skv, "oofgate": VERSION,
            "code_md5": {Path(f).name: md5_file(f) for f in files},
            "TMPDIR": os.environ.get("TMPDIR"), "threads": {v: os.environ.get(v) for v in THREAD_VARS},
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
