#!/usr/bin/env bash
# Echo-only unless HEAD_K25_LAUNCH_GO=1 is already in the environment of a real launch.
# This file documents the commands. It does not launch by itself when sourced without GO.
# MemoryMax=25769803776, MemorySwapMax=0, 64 MiB kernel headroom gate unchanged.
# Proposed ROOTs (Head may override):
#   ROOT_K25_A=/media/user/d/HONGYI/0189d_swad_s59s60_r1   # resume existing
#   ROOT_K25_B=/media/user/d/HONGYI/0200_confirm_0189d_k2_5seed_r2
#   TMPR_K25=/media/user/d/HONGYI/tmp/0200_confirm_0189d_k2_5seed_r2
# Read-only inputs:
#   D_0189D=/media/user/d/HONGYI/0189d_swad_3seed_r1          # world + F-B only
#   D150_0189D=/media/user/d/HONGYI/0150_ssl_siren_r2         # manifest + nights
#   R_0200=/media/user/d/HONGYI/0200_confirm_0189d_r1_r2
#   POOL_0200=/media/user/d/HONGYI/matcha_loso/score_pool.py  # audited 0200 LAUNCH default
# PY=/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python
set -u
PKG="${K25_PKG:-/path/to/0200_confirm_0189d_k2_5seed_r4}"
echo "Limited probe (writes nothing; exit 3 on a passing preflight)."
echo "ROOT A may already exist; probe prints a resume inventory and must not refuse for that reason."
echo "Probe still refuses if ROOT B already exists. Phase B is not auto-started."
echo "Clearance remains: preflight rc 0, then wrapper exit 3. Do not treat exit 3 alone as a pass."
echo "Preflight exercises official world decode + ids_md5 when world and the 0150 manifest are present:"
echo "  bash $PKG/LAUNCH.sh --probe"
echo
echo "Official-style GPU pick (0189d devcheck / 0150 A1.7). Writes nothing if ROOT A does not exist."
echo "It prints: DEVICE <cuda|cpu> <index>"
echo "  bash $PKG/LAUNCH.sh --devcheck --device cuda --parallel 1"
echo "Set CUDA_VISIBLE_DEVICES to that single index (one integer, not a list, not empty)."
echo "  export CUDA_VISIBLE_DEVICES=<index>"
echo
echo "After ACCEPT, with HEAD_K25_LAUNCH_GO=1, Phase A resumes existing ROOT A."
echo "It skips the 72 completed pretrain JSON, does not rewrite finished B1 or B2 checkpoints or JSON,"
echo "and does not recreate ROOT A. After pretrain rc 0, official embed runs with CUDA_VISIBLE_DEVICES"
echo "cleared (py_cpu). Embed workers must not see CUDA. Do not restart k25-phase-a-r3-20261127"
echo "or k25-phase-a-20261127. Use a new named user unit, not --scope."
echo "  export HEAD_K25_LAUNCH_GO=1"
echo "  export CUDA_VISIBLE_DEVICES=<index>   # required for GPU pretrain; embed clears it"
echo "  export D150_0189D=/media/user/d/HONGYI/0150_ssl_siren_r2"
echo "  export D_0189D=/media/user/d/HONGYI/0189d_swad_3seed_r1"
echo "  export ROOT_K25_A=/media/user/d/HONGYI/0189d_swad_s59s60_r1"
echo "  UNIT=k25-phase-a-r4-\$(date +%Y%m%d)"
echo "  systemd-run --user --unit=\$UNIT --property=MemoryMax=25769803776 --property=MemorySwapMax=0 \\"
echo "    bash $PKG/LAUNCH.sh --phase a --device cuda --shard 0/1"
echo "Phase A pins ROOT_0189D to ROOT A (vendored c.P cannot write the locked 3-seed ROOT),"
echo "calls W.ssl.device_guard(cuda, VRAM_EST_MB, VRAM_CAP_MB) before the job loop,"
echo "caches pools by (traj, fold, seed), and uses the same D150 nights_dir for pretrain and embed."
echo "Do not create or start Phase B / ROOT B until Phase A has actually finished."
echo
echo "Then Phase B (CPU heads, reuse official 56/57/58 fits, score)."
echo "POOL_0200 defaults to the audited /media/user/d/HONGYI/matcha_loso/score_pool.py; do not leave it unset."
echo "  export HEAD_K25_LAUNCH_GO=1"
echo "  export POOL_0200=/media/user/d/HONGYI/matcha_loso/score_pool.py"
echo "  mkdir -p /media/user/d/HONGYI/tmp/0200_confirm_0189d_k2_5seed_r2/tmp"
echo "  export TMPDIR=/media/user/d/HONGYI/tmp/0200_confirm_0189d_k2_5seed_r2/tmp"
echo "  systemd-run --user --scope --property=MemoryMax=25769803776 --property=MemorySwapMax=0 \\"
echo "    bash $PKG/LAUNCH.sh --phase b --workers 2"
echo
echo "Do not write /media/user/d/HONGYI/0189d_swad_3seed_r1"
echo "Do not write /media/user/d/HONGYI/0200_confirm_0189d_r1_r2"
echo "Do not overwrite /media/user/d/HONGYI/tmp/0200_confirm_0189d_r1/pins_run.json"
echo "Do not touch official 0219 outs, the cheap-test package, STEP3, or residual CTRL-POOL."
echo "Do not raise MemoryMax. Do not lower the 64 MiB gate."
echo "Do not edit sealed r3 or r2. Do not probe refused r1 as clearance. Do not launch this revision until after ACCEPT."
echo "Do not restart k25-phase-a-r3-20261127 or k25-phase-a-20261127."
echo "RnD does not launch."
