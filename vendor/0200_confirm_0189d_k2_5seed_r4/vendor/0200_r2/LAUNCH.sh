#!/usr/bin/env bash
# 0200_confirm_0189d_r1 -- LAUNCH (rnd 2026-11-05 UTC+8). DESIGN LOCKED 08045d03. PRE-REG, seeds 56/57/58.
# CPU ONLY: CUDA_VISIBLE_DEVICES="", ionice -c3 nice -n19, 2 workers x 4 threads. python -B.
# Read-only on 0189d ROOT; fresh ROOT (must NOT pre-exist); never deletes/moves/overwrites; PGID 95817 untouched.
# Requires $TMPR/pins_run.json from make_pins0200.py (run after 0189d DONE).
# rc 0 ok | 2 guard/arg | 3 --probe or package md5 | 4 ROOT exists / write-once / output guard | 5 missing input
#   | 7 pins_run / G0 / G-ref / G_window / G_repro / G_head FAIL
# usage: bash LAUNCH.sh [--probe] [--workers 1|2] [--stop-after gate|fit|score] [--root PATH] [--tmpr PATH]
# --root / --tmpr override ROOT_0200 / TMPR_0200 (write-once rc4 unchanged: fresh ROOT must not exist).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE=0; WORKERS=2; STOP=""; ROOT_OPT=""; TMPR_OPT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --probe) PROBE=1 ;;
    --workers) WORKERS="${2:-}"; shift ;;
    --stop-after) STOP="${2:-}"; shift ;;
    --root) ROOT_OPT="${2:-}"; shift ;;
    --tmpr) TMPR_OPT="${2:-}"; shift ;;
    *) echo "REFUSED: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
case "$WORKERS" in 1|2) ;; *) echo "REFUSED: --workers 1|2 (x4 threads <= 8)" >&2; exit 2 ;; esac
case "$STOP" in ""|gate|fit|score) ;; *) echo "REFUSED: --stop-after gate|fit|score" >&2; exit 2 ;; esac

PY="${PY_0200:-/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python}"
if [ "${LOTUS_0200_SELFTEST:-}" = "1" ]; then
  ROOT="${LOTUS_0200_SELFTEST_ROOT}/root"; TMPR="${LOTUS_0200_SELFTEST_ROOT}/tmp"
else
  unset LOTUS_0200_SELFTEST_ROOT LOTUS_0200_ENCS LOTUS_0200_SEEDS LOTUS_0200_NEG
  ROOT="${ROOT_0200:-/media/user/d/HONGYI/0200_confirm_0189d_r1}"
  TMPR="${TMPR_0200:-/media/user/d/HONGYI/tmp/0200_confirm_0189d_r1}"
  [ -n "$ROOT_OPT" ] && ROOT="$ROOT_OPT"
  [ -n "$TMPR_OPT" ] && TMPR="$TMPR_OPT"
fi
POOL="${POOL_0200:-/media/user/d/HONGYI/matcha_loso/score_pool.py}"

PG="$(ps -o pgid= $$ | tr -d ' ')"
[ "$PG" != "95817" ] || { echo "REFUSED: running inside PGID 95817" >&2; exit 2; }
[ -n "${TMPDIR:-}" ] && [ -d "$TMPDIR" ] || { echo "REFUSED: TMPDIR must exist (mkdir -p $TMPR/tmp; export TMPDIR=...)" >&2; exit 2; }
case "$(realpath "$TMPDIR")/" in "$(realpath -m "$TMPR")"/*) ;; *) echo "REFUSED: TMPDIR must be under $TMPR" >&2; exit 2 ;; esac
[ -x "$PY" ] || { echo "REFUSED: python not found: $PY" >&2; exit 5; }
[ -f "$TMPR/pins_run.json" ] || { echo "REFUSED: $TMPR/pins_run.json missing (run make_pins0200.py first)" >&2; exit 7; }
# Selftest runs before MD5SUMS is sealed (MD5SUMS written last); skip package md5 when SELFTEST=1.
if [ "${LOTUS_0200_SELFTEST:-}" = "1" ]; then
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

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 ROOT_0200="$ROOT" TMPR_0200="$TMPR"
py() {
  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
      ionice -c3 nice -n19 "$PY" -B "$HERE/run0200.py" "$@"
}
PARGS=(); [ "$PROBE" = "1" ] && PARGS=(--probe)
py preflight --workers "$WORKERS" --score-pool "$POOL" "${PARGS[@]}"
RC=$?
if [ "$PROBE" = "1" ]; then echo "PROBE done (rc $RC from preflight; nothing written) -> exit 3"; exit 3; fi
[ "$RC" = "0" ] || exit "$RC"
[ ! -e "$ROOT" ] || { echo "REFUSED: ROOT exists: $ROOT" >&2; exit 4; }
mkdir "$ROOT" || { echo "REFUSED: cannot create ROOT $ROOT" >&2; exit 2; }
LOG="$ROOT/launch_0200.log"
echo "0200 LAUNCH start $(date '+%F %T %z') workers=$WORKERS py=$PY" | tee -a "$LOG"
for STEP in gate fit score seal; do
  echo "== $STEP $(date '+%T')" | tee -a "$LOG"
  W=1; [ "$STEP" = "fit" ] && W="$WORKERS"
  py "$STEP" --workers "$W" --score-pool "$POOL" 2>&1 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}
  if [ "$RC" != "0" ]; then echo "STOP: $STEP rc $RC" | tee -a "$LOG"; exit "$RC"; fi
  [ "$STEP" = "$STOP" ] && { echo "stop-after $STEP" | tee -a "$LOG"; exit 0; }
done
echo "0200 LAUNCH done $(date '+%F %T %z')" | tee -a "$LOG"
exit 0
