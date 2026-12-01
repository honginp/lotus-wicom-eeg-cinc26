"""Builds manifest/reuse_NN.md5 (P1 reuse manifest, from Head's read-only server inventory; each part <= 20 KB) and
pins_A1.json (vendor md5s, manifest part md5s, A1 constants). Box-only helper; never run on the server.
usage: python -B make_pins_A1.py <inventory.tsv> <summary.md> [--replace]"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRE = {"/media/user/d/HONGYI/0189b_fb_ssl_eoa_stagentxent_r1/": "ROOT_B/", "/media/user/d/HONGYI/0150_ssl_siren_r2/": "D150/"}
SKIP_GROUPS = ("info_B1_s58_WRONGSPLIT",)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def rel(path):
    for k, v in PRE.items():
        if path.startswith(k):
            return v + path[len(k):]
    raise SystemExit(f"unknown prefix {path}")


def main(inv, summ):
    lines = []
    for ln in Path(inv).read_text().splitlines()[1:]:
        f = ln.split("\t")
        if f[0] in SKIP_GROUPS:
            continue
        if f[6] != "OK" or not re.fullmatch(r"[0-9a-f]{32}", f[8]):
            raise SystemExit(f"bad inventory row {f[:6]}")
        lines.append(f"{f[8]}  {rel(f[9])}")
    for m, p in re.findall(r"([0-9a-f]{32})\s+(/media/\S+0150_pretrain_ssl_\S+\.json)", Path(summ).read_text()):
        lines.append(f"{m}  {rel(p)}")
    lines = sorted(set(lines), key=lambda x: x.split("  ", 1)[1])
    out = HERE / "manifest"
    out.mkdir(exist_ok=True)
    parts, per = {}, 170
    for i in range(0, len(lines), per):
        name = f"reuse_{i // per + 1:02d}.md5"
        p = out / name
        txt = "\n".join(lines[i:i + per]) + "\n"
        if p.exists():
            if p.read_text() != txt:
                raise SystemExit(f"{name} exists with different content (write-once)")
        else:
            p.write_text(txt)
        parts[name] = md5(p)
    vend = {str(p.relative_to(HERE)): md5(p) for p in sorted((HERE / "vendor").rglob("*")) if p.is_file()}
    pins = {
        "exp": "0189d_swad_3seed_r1", "design_locked": {"DESIGN.md": "eed8ffa858039c33fa3e39af7d3aedb6",
                                                       "pins.json": "1638222b19f8e67cd12e2d7246999adb"},
        "addendum": "ADDENDUM_A1.md", "head_checks_source": {"inventory.tsv": md5(inv), "summary.md": md5(summ)},
        "manifest_parts": parts, "manifest_n_files": len(lines), "vendor_md5": vend,
        "vendor_source": "byte copy of the 0189b package (MD5SUMS c0ec583bb8cf4ea8133ad5e3ed5a761c): ssl0189b.py + vendor/0167 tree",
        "swad": {"epochs": list(range(26, 51, 2)), "n": 13, "selection": "explicit epoch list; ep020/022/024 ignored; rc 5 if any missing"},
        "parity": {"level": "tensor (enc/proj/aux key set, shape, dtype, torch.equal, sha256 over sorted keys) + loss history",
                   "pass_tol": 1e-5, "pass_tol_rc": 10, "reuse_stop_rc": 9, "fail_rc": 7},
        "gpu": {"vram_est_mb": 1300, "cap_mb": 1536, "context_mb": 512, "headroom_mb": 2048,
                "queue_mode_default": "concurrent", "queue_modes": ["concurrent", "serial"], "b1_first": True,
                "b1_gate_before_b2": True, "b1_max_concurrent": 1, "b2_max_concurrent_default": 2,
                "b2_max_concurrent_allowed": [1, 2], "start_free_vram_mb": 4096, "poll_s_default": 60,
                "start_gap_s_default": 90, "per_job": "own log, own TMPDIR, own ckpt dir, own job JSON",
                "CUBLAS_WORKSPACE_CONFIG": "not exported (0150 setdefault ':4096:8'); logged per job",
                "CUDA_MODULE_LOADING": "LAZY (as 0150 common block)"},
        "estimates_P2_P3": {"min_per_job_b2": 17.7, "b1_s58_gpu_h": 1.07, "b2_per_seed_gpu_h": 5.31,
                            "total_gpu_h_serial": 11.7, "b2s56_extra_gpu_h": 5.3,
                            "wall_h_serial": 11.7, "wall_h_concurrent_cap2": [6.4, 9.6],
                            "embed_s_per_file": 34, "embed_files": 219, "embed_h_1worker": 2.1, "embed_h_2workers": 1.1},
        "fb_nan6_md5": "6d476e8b652460ff2a736f8034533f03",
    }
    p = HERE / "pins_A1.json"
    if p.exists() and "--replace" not in sys.argv:
        raise SystemExit("pins_A1.json exists (write-once; --replace only before Head LOCKs A1)")
    p.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"parts": parts, "n": len(lines), "pins_A1": md5(p)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
