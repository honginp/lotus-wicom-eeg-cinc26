# Extension brief (does not replace locked DESIGN.md)

This is K2 5-seed r4. Sealed r3 at `/workspace/rnd/exp/0200_confirm_0189d_k2_5seed_r3` (MD5SUMS `211cff7ed19a9dd2114bb534453c090c`) and sealed r2 at `/workspace/rnd/exp/0200_confirm_0189d_k2_5seed_r2` (MD5SUMS `9d4e83ed0171af003743bb381e096880`) are left untouched.

r4 is a sealed-package correction, not a new scientific design. Official unit `k25-phase-a-r3-20261127` finished all 72 pretrain jobs, then died at rc 6 because Phase A embed inherited `CUDA_VISIBLE_DEVICES=0`. r4 resumes the existing official ROOT A `/media/user/d/HONGYI/0189d_swad_s59s60_r1` (skip the 72 complete pretrain JSON; do not rewrite finished B1 or B2 checkpoints or JSON). After pretrain returns 0, official embed runs with `CUDA_VISIBLE_DEVICES=""` via `py_cpu`. Phase B / ROOT B is not created or started automatically. MemoryMax stays 24 GiB, swap 0, and the 64 MiB gate is unchanged. `LAUNCH_AUTHORIZED` stays false. Do not restart the failed r3 or r2 units. Do not launch until after ACCEPT.

## r2 history

This is a follow-on wrap of sealed 0189d and sealed 0200 confirm r2. It does not amend the locked DESIGN. See NOTE_FOR_HEAD.md and pins_k25.json.

New work is seeds 59 and 60 only, arms B1 and B2, heads L2 (K1) and L3 (B3SWADxL3). Official 5-seed K2 is the median of five per-seed SSMs, with per-seed K2 defined as Q4 on one seed. Comparison is only against the locked 702 5-seed pole.

Revision r2 (after Head REFUSE of r1 `e435b2cc`): official world decode and `md5_text`; manifest and nights from official D150, world and F-B from the locked 3-seed ROOT; the same `nights_dir` for pretrain and embed; `ROOT_0189D` and SHIM `out_root` pinned to the new ROOT A only; official `device_guard` plus documented devcheck and single-index `CUDA_VISIBLE_DEVICES`; official Phase B `POOL_0200` at the audited `/media/user/d/HONGYI/matcha_loso/score_pool.py`; selftest on the official-shaped world and sibling manifest asserting ids_md5 `a0330d55cf1de8a84dbb16cafc36e698`. `LAUNCH_AUTHORIZED` stays false. Do not probe refused r1 as clearance. Do not launch until after ACCEPT.
