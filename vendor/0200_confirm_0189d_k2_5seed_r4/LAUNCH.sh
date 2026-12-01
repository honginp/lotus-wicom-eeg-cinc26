#!/usr/bin/env bash
# 0200_confirm_0189d_k2_5seed_r4 -- LAUNCH (build-only until Head ACCEPT).
# Scientific recipe stays the locked 0200 confirm (DESIGN 08045d03). Seeds 59 and 60 only for new work.
# Heads: CPU only, CUDA_VISIBLE_DEVICES="", ionice -c3 nice -n19, <=2 workers x 4 threads.
# GPU only for Phase A pretrain of seeds 59 and 60.
# MemoryMax 25769803776 (24 GiB), MemorySwapMax=0; do not raise MemoryMax; do not lower the 64 MiB gate.
# Resume existing ROOT A /media/user/d/HONGYI/0189d_swad_s59s60_r1 (skip complete pretrain JSON; do not rewrite finished B1 or B2 checkpoints or JSON). After GPU pretrain rc 0, run official embed with CUDA_VISIBLE_DEVICES="" (py_cpu).
# Do not auto-start Phase B / ROOT B. Never writes locked 0189d 3-seed ROOT, 0200 confirm r2, pins_run ca2f70a4, or official 0219 outs.
# Probe writes nothing and exits 3 after a passing preflight (same convention as 0200).
# Official launch requires HEAD_K25_LAUNCH_GO=1. The sealed LAUNCH_AUTHORIZED file stays false.
# usage: bash LAUNCH.sh --probe
#        bash LAUNCH.sh --phase a [--device cuda] [--shard 0/1] [--workers 1]
#        bash LAUNCH.sh --phase b [--workers 1|2]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE=0; PHASE=""; WORKERS=2; DEVICE="cuda"; SHARD="0/1"; ROOTA_OPT=""; ROOTB_OPT=""; TMPR_OPT=""; ALLOW_CPU=0; JOB=""; DEVCHECK=0; PARALLEL=1
while [ $# -gt 0 ]; do
  case "$1" in
    --probe) PROBE=1 ;;
    --devcheck) DEVCHECK=1 ;;
    --parallel) PARALLEL="${2:-}"; shift ;;
    --phase) PHASE="${2:-}"; shift ;;
    --workers) WORKERS="${2:-}"; shift ;;
    --device) DEVICE="${2:-}"; shift ;;
    --shard) SHARD="${2:-}"; shift ;;
    --job) JOB="${2:-}"; shift ;;
    --root-a) ROOTA_OPT="${2:-}"; shift ;;
    --root-b) ROOTB_OPT="${2:-}"; shift ;;
    --tmpr) TMPR_OPT="${2:-}"; shift ;;
    --allow-cpu) ALLOW_CPU=1 ;;
    *) echo "REFUSED: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
case "$WORKERS" in 1|2) ;; *) echo "REFUSED: --workers 1|2 (x4 threads)" >&2; exit 2 ;; esac
case "$PHASE" in ""|a|b|A|B) ;; *) echo "REFUSED: --phase a|b" >&2; exit 2 ;; esac
case "$DEVICE" in cuda|cpu) ;; *) echo "REFUSED: --device cuda|cpu" >&2; exit 2 ;; esac

OFFICIAL_PY="/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python"
if [ "${LOTUS_K25_SELFTEST:-}" = "1" ]; then
  PY="${PY_K25:-${PYTHON:-python3}}"
else
  PY="${PY_K25:-${PY_0200:-$OFFICIAL_PY}}"
fi

if [ "${LOTUS_K25_SELFTEST:-}" = "1" ]; then
  ROOT_A="${LOTUS_K25_SELFTEST_ROOT}/root_a"
  ROOT_B="${LOTUS_K25_SELFTEST_ROOT}/root_b"
  TMPR="${LOTUS_K25_SELFTEST_ROOT}/tmp"
else
  ROOT_A="${ROOT_K25_A:-/media/user/d/HONGYI/0189d_swad_s59s60_r1}"
  ROOT_B="${ROOT_K25_B:-/media/user/d/HONGYI/0200_confirm_0189d_k2_5seed_r2}"
  TMPR="${TMPR_K25:-/media/user/d/HONGYI/tmp/0200_confirm_0189d_k2_5seed_r2}"
  [ -n "$ROOTA_OPT" ] && ROOT_A="$ROOTA_OPT"
  [ -n "$ROOTB_OPT" ] && ROOT_B="$ROOTB_OPT"
  [ -n "$TMPR_OPT" ] && TMPR="$TMPR_OPT"
  unset LOTUS_K25_SELFTEST_ROOT
fi

# Hard refusals: never the locked trees.
LOCKED_A="/media/user/d/HONGYI/0189d_swad_3seed_r1"
LOCKED_B="/media/user/d/HONGYI/0200_confirm_0189d_r1_r2"
LOCKED_PINS="/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1/pins_run.json"
[ "$(realpath -m "$ROOT_A")" != "$(realpath -m "$LOCKED_A")" ] || { echo "REFUSED: ROOT A is the locked 0189d 3-seed ROOT" >&2; exit 4; }
[ "$(realpath -m "$ROOT_B")" != "$(realpath -m "$LOCKED_B")" ] || { echo "REFUSED: ROOT B is the locked 0200 confirm r2 ROOT" >&2; exit 4; }
[ "$(realpath -m "$TMPR/pins_run.json")" != "$(realpath -m "$LOCKED_PINS")" ] || { echo "REFUSED: would overwrite locked pins_run" >&2; exit 4; }

AUTH="$(tr -d '[:space:]' < "$HERE/LAUNCH_AUTHORIZED" 2>/dev/null || true)"
[ "$AUTH" != "true" ] || { echo "REFUSED: sealed LAUNCH_AUTHORIZED must stay false" >&2; exit 2; }

[ -x "$PY" ] || { echo "REFUSED: python not found: $PY" >&2; exit 5; }

if [ "${LOTUS_K25_SELFTEST:-}" = "1" ]; then
  :
elif [ -f "$HERE/MD5SUMS" ]; then
  ( cd "$HERE" && md5sum --quiet --strict -c MD5SUMS ) || { echo "REFUSED: package md5 mismatch (MD5SUMS)" >&2; exit 3; }
  UNLISTED="$(cd "$HERE" && comm -23 <(find . -type f ! -name MD5SUMS | sed 's|^\./||' | LC_ALL=C sort) \
                                    <(sed 's/^[0-9a-f]*  //; s|^\./||' MD5SUMS | LC_ALL=C sort))"
  [ -z "$UNLISTED" ] || { echo "REFUSED: files not in MD5SUMS: $(echo "$UNLISTED" | head -3 | tr '\n' ' ')" >&2; exit 3; }
else
  echo "REFUSED: MD5SUMS missing (unsealed package)" >&2; exit 3
fi
if find "$HERE" \( -name '__pycache__' -o -name '*.pyc' \) | grep -q .; then echo "REFUSED: bytecode in package" >&2; exit 2; fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export ROOT_K25_A="$ROOT_A" ROOT_K25_B="$ROOT_B" TMPR_K25="$TMPR"
# World + F-B: locked 3-seed ROOT (read-only). Manifest + nights: official 0150.
export D_0189D="${D_0189D:-/media/user/d/HONGYI/0189d_swad_3seed_r1}"
export D150_0189D="${D150_0189D:-/media/user/d/HONGYI/0150_ssl_siren_r2}"
export D150_K25="${D150_K25:-$D150_0189D}"
export R_0200="${R_0200:-/media/user/d/HONGYI/0200_confirm_0189d_r1_r2}"
# Writes: vendored c.P / ROOT_0189D must be the new ROOT A, never the 3-seed tree.
export ROOT_0189D="$ROOT_A"
export TMPR_0189D="$TMPR"
# Official Phase B score pool (0200 LAUNCH default). Do not leave unset.
export POOL_0200="${POOL_0200:-/media/user/d/HONGYI/matcha_loso/score_pool.py}"

py_cpu() {
  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
      ionice -c3 nice -n19 "$PY" -B "$HERE/run_k25.py" "$@"
}

# Official-style devcheck (read-only unless ROOT A already exists and --write-result is passed separately).
# Prints: DEVICE <cuda|cpu> <index>. CUDA_VISIBLE_DEVICES for Phase A must be that single index.
if [ "$DEVCHECK" = "1" ]; then
  "$PY" -B "$HERE/run_k25.py" devcheck --device "$DEVICE" --parallel "$PARALLEL"
  exit $?
fi

# Probe: preflight only, write nothing, exit 3. Preflight exercises world_ids when files exist.
if [ "$PROBE" = "1" ]; then
  py_cpu preflight --probe --workers "$WORKERS"
  RC=$?
  echo "PROBE done (rc $RC from preflight; nothing written) -> exit 3"
  exit 3
fi

if [ -z "$PHASE" ]; then
  echo "REFUSED: pass --probe or --phase a|b (Head launches after ACCEPT; this script does not auto-chain A then B)" >&2
  exit 2
fi

if [ "${LOTUS_K25_SELFTEST:-}" != "1" ] && [ "${HEAD_K25_LAUNCH_GO:-}" != "1" ]; then
  echo "REFUSED: official launch needs HEAD_K25_LAUNCH_GO=1 after Head ACCEPT (LAUNCH_AUTHORIZED stays false)" >&2
  exit 2
fi

if [ "$PHASE" = "a" ] || [ "$PHASE" = "A" ]; then
  if [ -e "$ROOT_A" ]; then
    [ -d "$ROOT_A" ] || { echo "REFUSED: ROOT A exists but is not a directory: $ROOT_A" >&2; exit 4; }
    echo "RESUMING existing ROOT A (skip complete pretrain JSON; do not rewrite finished B1 or B2 checkpoints or JSON; do not recreate ROOT): $ROOT_A"
  else
    mkdir "$ROOT_A" || { echo "REFUSED: cannot create ROOT A $ROOT_A" >&2; exit 2; }
    echo "Created fresh ROOT A: $ROOT_A"
  fi
  LOG="$ROOT_A/launch_k25_phase_a.log"
  echo "K25 Phase A start $(date '+%F %T %z') device=$DEVICE shard=$SHARD py=$PY resume=$([ -f "$LOG" ] && echo yes || echo no)" | tee -a "$LOG"
  EXTRA=(); [ -n "$JOB" ] && EXTRA+=(--job "$JOB"); [ "$ALLOW_CPU" = "1" ] && EXTRA+=(--allow-cpu)
  if [ "$DEVICE" = "cpu" ]; then
    py_cpu phase-a --device cpu --shard "$SHARD" --workers 1 "${EXTRA[@]}" 2>&1 | tee -a "$LOG"
    RC=${PIPESTATUS[0]}
    if [ "$RC" != "0" ]; then echo "STOP: phase a rc $RC" | tee -a "$LOG"; exit "$RC"; fi
  else
    # GPU pretrain: CUDA_VISIBLE_DEVICES must already be the single index from devcheck (not a list, not empty).
    # Official embed is CPU-only. Do not keep the GPU index in the embed process (r3 rc 6).
    case "${CUDA_VISIBLE_DEVICES:-}" in
      ''|*[!0-9]*) echo "REFUSED: Phase A GPU needs CUDA_VISIBLE_DEVICES set to the single devcheck index" >&2; exit 2 ;;
    esac
    echo "K25 Phase A pretrain (GPU, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)" | tee -a "$LOG"
    ionice -c3 nice -n19 "$PY" -B "$HERE/run_k25.py" pretrain --device cuda --shard "$SHARD" "${EXTRA[@]}" 2>&1 | tee -a "$LOG"
    RC=${PIPESTATUS[0]}
    if [ "$RC" != "0" ]; then echo "STOP: phase a pretrain rc $RC" | tee -a "$LOG"; exit "$RC"; fi
    echo "K25 Phase A embed (CPU, CUDA_VISIBLE_DEVICES=)" | tee -a "$LOG"
    py_cpu embed --workers 1 2>&1 | tee -a "$LOG"
    RC=${PIPESTATUS[0]}
    if [ "$RC" != "0" ]; then echo "STOP: phase a embed rc $RC" | tee -a "$LOG"; exit "$RC"; fi
  fi
  echo "K25 Phase A done $(date '+%F %T %z')" | tee -a "$LOG"
  exit 0
fi

# Phase B: CPU only
[ ! -e "$ROOT_B" ] || { echo "REFUSED: ROOT B exists (write-once): $ROOT_B" >&2; exit 4; }
mkdir "$ROOT_B" || { echo "REFUSED: cannot create ROOT B $ROOT_B" >&2; exit 2; }
if [ -z "${TMPDIR:-}" ] || [ ! -d "${TMPDIR:-}" ]; then
  mkdir -p "$TMPR/tmp" || { echo "REFUSED: cannot create TMPR $TMPR/tmp" >&2; exit 2; }
  export TMPDIR="$TMPR/tmp"
fi
LOG="$ROOT_B/launch_k25_phase_b.log"
echo "K25 Phase B start $(date '+%F %T %z') workers=$WORKERS py=$PY" | tee -a "$LOG"
py_cpu phase-b --workers "$WORKERS" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
if [ "$RC" != "0" ]; then echo "STOP: phase b rc $RC" | tee -a "$LOG"; exit "$RC"; fi
echo "K25 Phase B done $(date '+%F %T %z')" | tee -a "$LOG"
exit 0
