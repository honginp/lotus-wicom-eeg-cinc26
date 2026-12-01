"""0200 inputs (rnd 2026-11-05 UTC+8): world, F-B, embedding / fit / score paths under the 0189d ROOT (D:),
cell map (DESIGN section 3), manifest for make_pins0200.py. Night ids stay in memory only. numpy + stdlib only.

fail1 (2026-11-05): world() must decode site uint8[N,5] (real 0189d); never astype(str) on integer kind."""
from __future__ import annotations

import json

import numpy as np

import core0200 as c

VERSION = "0200 inputs 1.0.1"
_W: dict = {}
FIT_CELLS = ("K1", "FINALxL2", "B3SWADxL3")  # cells that need head fits
EMB_OF = {"K1": ("B1", c.SWAD_TAG), "FINALxL2": ("B1", "final"), "B3SWADxL3": ("B2", c.SWAD_TAG)}
HEAD_OF = {"K1": "L2", "FINALxL2": "L2", "B3SWADxL3": "L3"}
REPRO_VARS = ("A1-s56", "A1-s57", "A1-s58", "A0-s3", "A1-s3")
REPRO_ARMS = {"A1-s56": ("A1", (56,)), "A1-s57": ("A1", (57,)), "A1-s58": ("A1", (58,)),
              "A0-s3": ("A0", (56, 57, 58)), "A1-s3": ("A1", (56, 57, 58))}


def decode_site(a) -> np.ndarray:
    """Robust site decode to 1-D str[N]. Real 0189d: uint8[N,5] ASCII (dtype.kind 'u') -- never astype(str)."""
    a = np.asarray(a)
    if a.ndim == 2 and a.dtype.kind in "iu":
        return np.asarray([bytes(row).decode("ascii").rstrip("\x00") for row in a])
    if a.ndim == 1 and a.dtype.kind in "US":
        return a.astype(str)
    if a.ndim == 1 and a.dtype.kind == "O":
        return np.asarray([str(x) for x in a.tolist()])
    if a.ndim == 1 and a.dtype.kind in "iu":
        # unexpected 1-D integer codes -- refuse rather than guess
        c.refuse(f"world site 1-D integer kind={a.dtype.kind} unsupported (want uint8[N,5] or str[N])", 5)
    c.refuse(f"world site shape/dtype unsupported: shape={a.shape} dtype={a.dtype}", 5)


def world() -> dict:
    if "W" not in _W:
        z = c.load_npz("D:work/world_0189d.npz")
        site = decode_site(z["site"])
        y = np.asarray(z["y"]).astype(int).reshape(-1)
        age = np.asarray(z["age"]).astype(np.float64).reshape(-1)
        usable = np.asarray(z["usable"]).astype(bool).reshape(-1)
        ST = np.asarray(z["ST"])
        M = np.asarray(z["M"]).astype(bool)
        N = int(y.shape[0])
        if site.ndim != 1 or site.shape[0] != N:
            c.refuse(f"world site not 1-D length N={N}: shape={site.shape}", 5)
        if y.ndim != 1 or age.ndim != 1 or usable.ndim != 1:
            c.refuse("world y/age/usable must be 1-D", 5)
        if len(age) != N or len(usable) != N:
            c.refuse("world y/age/usable length mismatch", 5)
        if ST.ndim != 2 or ST.shape[0] != N or M.shape != ST.shape:
            c.refuse(f"world ST/M shape mismatch: ST={ST.shape} M={M.shape} N={N}", 5)
        sites_set = set(str(x) for x in site.tolist())
        if not sites_set.issubset(set(c.SITES)):
            c.refuse(f"world site values {sorted(sites_set)} not subset of {list(c.SITES)}", 5)
        W = {"site": site, "y": y, "age": age, "usable": usable, "ST": ST, "M": M, "N": N}
        if "night_ids" in z:
            W["ids"] = [str(x) for x in z["night_ids"].tolist()]
        else:
            # real 0189d: ids only as ids_md5; placeholders for output-guard set (never written)
            W["ids"] = [f"nid{i:04d}" for i in range(N)]
        if "ids_md5" in z:
            W["ids_md5"] = bytes(np.asarray(z["ids_md5"]).reshape(-1).astype(np.uint8)).decode("ascii")
        c.set_ids(W["ids"])
        _W["W"] = W
    return _W["W"]


def fb() -> np.ndarray:
    v = c.load_npz("D:work/fb_0189d.npz")["rB__fb"].astype(np.float64).reshape(-1)
    if v.ndim != 1:
        c.refuse(f"fb rB__fb must be 1-D, got shape={v.shape}", 5)
    return v


def emb_rel(traj, f, enc, seed, tag) -> str:
    return f"D:work/emb/{traj}/{f}/{enc}/seed{int(seed)}_{tag}.npy"


def emb_path_for(cell, f, enc, seed) -> str:
    traj, tag = EMB_OF[cell]
    return emb_rel(traj, f, enc, seed, tag)


def d_fit_rel(arm, f, enc, seed) -> str:
    return f"D:work/fit/{arm}__{f}__{enc}__s{int(seed)}.npz"


def d_score_rel(tag, f) -> str:
    return f"D:work/score/{tag}__{f}.npz"


def our_fit_rel(cell, f, enc, seed) -> str:
    return f"work/fit/{cell}__{f}__{enc}__s{int(seed)}.npz"


def our_score_rel(name, f) -> str:
    return f"work/score/{name}__{f}.npz"


def window_of(cell) -> str:
    if cell in ("K1", "B3SWADxL3") or cell.startswith("K2"):
        return c.window_print()
    if cell in ("A1-s56", "A1-s57", "A1-s58", "A1-s3"):
        return c.window_print()
    return "-"


def manifest() -> dict:
    """rel -> known md5 (None = server-pin). make_pins refuses (rc 5) if any B2 swad26_50 is missing."""
    m = {
        "D:work/world_0189d.npz": None,
        "D:work/fb_0189d.npz": None,
        "D:results/score_0189d.json": None,
    }
    for arm in ("A1", "A0"):
        for f in c.FOLDS:
            for e in c.enc_names():
                for s in c.seeds():
                    m[d_fit_rel(arm, f, e, s)] = None
    for tag in REPRO_VARS:
        for f in c.FOLDS:
            m[d_score_rel(tag, f)] = None
    for cell in FIT_CELLS:
        traj, tag = EMB_OF[cell]
        for f in c.FOLDS:
            for e in c.enc_names():
                for s in c.seeds():
                    m[emb_rel(traj, f, e, s, tag)] = None
    return dict(sorted(m.items()))


def b2_swad_rels() -> list:
    return [emb_rel("B2", f, e, s, c.SWAD_TAG) for f in c.FOLDS for e in c.enc_names() for s in c.seeds()]


def load_emb(cell, f, enc, seed) -> np.ndarray:
    rel = emb_path_for(cell, f, enc, seed)
    p = c.checked(rel)
    E = np.load(p)
    if E.ndim != 3:
        c.refuse(f"embedding rank != 3 for {rel}: shape={E.shape}", 7)
    return E


def source_0189d() -> dict:
    return json.loads(c.checked("D:results/score_0189d.json").read_text())
