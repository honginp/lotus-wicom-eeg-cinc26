#!/usr/bin/env bash
# 0189d_swad_3seed_r1 -- LAUNCH (rnd 2026-11-05 UTC+8). DESIGN.md (LOCKED r1) + ADDENDUM_A1.md.
# PRIMARY A1 = B1-SWAD[26,50] x L1 vs F-B 0.776075151363835; controls A0 (same-run final), A3 (real B3 = B2 + SWAD), A2.
# GPU: pretrain b1 (B1 s58, one job at a time, first; its tensor gate finishes before any B2 job) then b2 (B2 s57/s58,
# up to --max-concurrent 2 jobs of this package next to other projects' GPU jobs, e.g. 0190 / 0192). Each start needs
# nvidia-smi free VRAM >= 4096 MiB (wait --poll-s, re-check before each start). --queue-mode serial = 1 job and refuse
# if any other GPU compute process. Own log / TMPDIR / ckpt dir / job JSON per job (A1.5b).
# CPU steps: CUDA_VISIBLE_DEVICES="", OMP/MKL 4 x workers <= 8. ionice -c3 nice -n19. python -B. Never deletes/moves/
# overwrites; never signals any process (PGID 95817 untouched). CUBLAS_WORKSPACE_CONFIG: NOT exported (0150 setdefault
# behaviour, A1.7); CUDA_MODULE_LOADING=LAZY as 0150.
# rc 0 ok | 2 guard/arg | 3 --probe / package md5 | 4 ROOT exists (no --resume) / output guard | 5 missing input |
#    6 GPU unavailable (no fallback) | 7 lineage / parity FAIL | 9 PARITY STOP reuse (relaunch --resume --retrain X) |
#    10 PASS_TOL STOP (relaunch --resume --accept-pass-tol)
# usage: bash LAUNCH.sh [--probe] [--resume] [--retrain B2S56,B1S56,B1S57] [--accept-pass-tol]
#        [--queue-mode concurrent|serial] [--max-concurrent 1|2] [--poll-s 60] [--start-gap-s 90] [--device auto|cpu|cuda] [--no-cpu-fallback]
#        [--allow-cpu-b1] [--workers 1|2] [--stop-after STEP]
set -u
set -o noclobber
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE=0; RESUME=0; MAXC=2; POLL=60; GAP=90; RETRAIN=""; APT=0; QMODE=concurrent; PAR=1; DEV=auto; NOFB=0; CPUB1=0; WORKERS=2; STOP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --probe) PROBE=1 ;; --resume) RESUME=1 ;; --accept-pass-tol) APT=1 ;; --no-cpu-fallback) NOFB=1 ;;
    --allow-cpu-b1) CPUB1=1 ;;
    --retrain) RETRAIN="${2:-}"; shift ;; --queue-mode) QMODE="${2:-}"; shift ;; --max-concurrent|--parallel) MAXC="${2:-}"; shift ;; --poll-s) POLL="${2:-}"; shift ;;
    --start-gap-s) GAP="${2:-}"; shift ;;
    --device) DEV="${2:-}"; shift ;; --workers) WORKERS="${2:-}"; shift ;; --stop-after) STOP="${2:-}"; shift ;;
    *) echo "REFUSED: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
case "$WORKERS" in 1|2) ;; *) echo "REFUSED: --workers 1|2" >&2; exit 2 ;; esac
case "$MAXC" in 1|2) ;; *) echo "REFUSED: --max-concurrent 1|2 (x4 threads <= 8)" >&2; exit 2 ;; esac
case "$QMODE" in concurrent|serial) ;; *) echo "REFUSED: --queue-mode concurrent|serial" >&2; exit 2 ;; esac
case "$DEV" in auto|cpu|cuda) ;; *) echo "REFUSED: --device auto|cpu|cuda" >&2; exit 2 ;; esac
case "$RETRAIN" in ""|B2S56|B1S56|B1S57|B1S56,B1S57|B1S56,B2S56|B1S57,B2S56|B1S56,B1S57,B2S56) ;;
  *) echo "REFUSED: --retrain subset of B1S56,B1S57,B2S56 (sorted, comma)" >&2; exit 2 ;; esac
STEPS="prep refgate parity_reuse pretrain_b1 parity_b1 pretrain_b2 parity_b2 embed check_emb heads score"
case " $STEPS " in *" $STOP "*|"  ") ;; *) [ -z "$STOP" ] || { echo "REFUSED: --stop-after one of: $STEPS" >&2; exit 2; } ;; esac

PY="${PY_0189D:-/home/user/Hongyi/lotus-r8a-handoff-prep/.venv-r8-sklearn161-compat/bin/python}"
if [ "${LOTUS_0189D_SELFTEST:-}" = "1" ]; then
  ROOT="${LOTUS_0189D_SELFTEST_ROOT}/root"; TMPR="${LOTUS_0189D_SELFTEST_ROOT}/tmp"
  ROOTB="${LOTUS_0189D_EXT}/root_b"; D150="${LOTUS_0189D_EXT}/d150"
else
  unset LOTUS_0189D_SELFTEST_ROOT LOTUS_0189D_EXT LOTUS_0189D_ENCS LOTUS_0189D_NBOOT LOTUS_0189D_MAX_ROUNDS NVSMI_0189D
  ROOT="${ROOT_0189D:-/media/user/d/HONGYI/0189d_swad_3seed_r1}"
  TMPR="${TMPR_0189D:-/media/user/d/HONGYI/tmp/0189d_swad_3seed_r1}"
  ROOTB="${ROOT_B_0189D:-/media/user/d/HONGYI/0189b_fb_ssl_eoa_stagentxent_r1}"
  D150="${D150_0189D:-/media/user/d/HONGYI/0150_ssl_siren_r2}"
fi
INPUTS=(--split "${SPLIT_0189D:-/media/user/d/HONGYI/splits/main_loso_v1.json}" --d150 "$D150"
        --demo "${DEMO_0189D:-/media/user/d/HONGYI/DATASET/cinc_small_training/demographics.csv}"
        --score-pool "${POOL_0189D:-/media/user/d/HONGYI/matcha_loso/score_pool.py}"
        --lotus-metric "${LOTUS_0189D:-/home/user/Hongyi/lotus-analyst26/scripts/lotus_metric.py}"
        --a1-oof "${A1OOF_0189D:-/media/user/d/HONGYI/0148_lotus_v1/work/run_a1/preds/A1/oof_1051.npz}"
        --blend "$D150/work/blend/blend_0150.npz")

PG="$(ps -o pgid= $$ | tr -d ' ')"
[ "$PG" != "95817" ] || { echo "REFUSED: running inside PGID 95817" >&2; exit 2; }
[ -n "${TMPDIR:-}" ] && [ -d "$TMPDIR" ] || { echo "REFUSED: TMPDIR must exist (mkdir -p $TMPR/tmp; export TMPDIR=...)" >&2; exit 2; }
case "$(realpath "$TMPDIR")/" in "$(realpath -m "$TMPR")"/*) ;; *) echo "REFUSED: TMPDIR must be under $TMPR" >&2; exit 2 ;; esac
for X in "$ROOTB" "$D150"; do
  case "$(realpath -m "$ROOT")/" in "$(realpath -m "$X")"/*) echo "REFUSED: ROOT inside $X" >&2; exit 2 ;; esac
done
[ -x "$PY" ] || { echo "REFUSED: python not found: $PY" >&2; exit 5; }
if [ -f "$HERE/MD5SUMS" ]; then
  ( cd "$HERE" && md5sum --quiet --strict -c MD5SUMS ) || { echo "REFUSED: package md5 mismatch (MD5SUMS)" >&2; exit 3; }
  UNLISTED="$(cd "$HERE" && comm -23 <(find . -type f ! -name MD5SUMS | sed 's|^\./||' | LC_ALL=C sort) \
                                    <(sed 's/^[0-9a-f]*  //; s|^\./||' MD5SUMS | LC_ALL=C sort))"
  [ -z "$UNLISTED" ] || { echo "REFUSED: files not in MD5SUMS: $(echo "$UNLISTED" | head -3 | tr '\n' ' ')" >&2; exit 3; }
elif [ "${LOTUS_0189D_SELFTEST:-}" != "1" ]; then
  echo "REFUSED: MD5SUMS missing (unsealed package)" >&2; exit 3
fi
if find "$HERE" \( -name '__pycache__' -o -name '*.pyc' \) | grep -q .; then echo "REFUSED: bytecode in package" >&2; exit 2; fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_MODULE_LOADING=LAZY
export ROOT_0189D="$ROOT" TMPR_0189D="$TMPR" ROOT_B_0189D="$ROOTB" D150_0189D="$D150"
TH=(OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4)
pyc() { env CUDA_VISIBLE_DEVICES="" "${TH[@]}" ionice -c3 nice -n19 "$PY" -B "$HERE/run0189d.py" "$@"; }
OPT=(); [ -n "$RETRAIN" ] && OPT=(--retrain "$RETRAIN")
RS=(); [ "$RESUME" = "1" ] && RS=(--resume)
PARGS=(); [ "$PROBE" = "1" ] && PARGS=(--probe)
pyc preflight --workers "$WORKERS" "${PARGS[@]}" "${RS[@]}" "${INPUTS[@]}"
RC=$?
if [ "$PROBE" = "1" ]; then echo "PROBE done (rc $RC from preflight; nothing written) -> exit 3"; exit 3; fi
[ "$RC" = "0" ] || exit "$RC"
if [ "$RESUME" = "0" ]; then
  [ ! -e "$ROOT" ] || { echo "REFUSED: ROOT exists: $ROOT (use --resume to continue a stopped run)" >&2; exit 4; }
  mkdir "$ROOT" && mkdir "$ROOT/results" || { echo "REFUSED: cannot create ROOT" >&2; exit 2; }
else
  [ -d "$ROOT/results" ] || { echo "REFUSED: --resume but $ROOT/results missing" >&2; exit 5; }
fi
K=0; while [ -e "$ROOT/results/launch_0189d_a$K.log" ]; do K=$((K+1)); done
LOG="$ROOT/results/launch_0189d_a$K.log"
echo "0189d LAUNCH a$K start $(date '+%F %T %z') qmode=$QMODE max_concurrent=$MAXC poll_s=$POLL gap_s=$GAP device=$DEV retrain=[$RETRAIN] accept_pass_tol=$APT py=$PY" | tee "$LOG"
echo "CUBLAS_WORKSPACE_CONFIG inherited=${CUBLAS_WORKSPACE_CONFIG-<unset>} (not exported; ssl0150 setdefault ':4096:8' applies if unset; active value logged per job)" | tee -a "$LOG"

stop_or_continue() { [ "$1" = "$STOP" ] && { echo "stop-after $1" | tee -a "$LOG"; exit 0; }; return 0; }
cpu_step() {  # $1 step, $2 done-marker (skip if present on --resume)
  if [ -n "$2" ] && [ -e "$ROOT/results/$2" ]; then echo "== $1 skip (done)" | tee -a "$LOG"; stop_or_continue "$1"; return 0; fi
  echo "== $1 $(date '+%T')" | tee -a "$LOG"
  pyc "$1" --workers "$WORKERS" "${OPT[@]}" "${INPUTS[@]}" $( [ "$APT" = "1" ] && echo --accept-pass-tol ) 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" != "0" ]; then echo "STOP: $1 rc $rc" | tee -a "$LOG"; exit "$rc"; fi
  stop_or_continue "$1"
}
gpu_group() {  # $1 = b1 | b2 ; devcheck (one job's need = 4096 MiB) then the scheduler (A1.5b)
  local g="$1" fb=() dline dev idx
  [ "$NOFB" = "1" ] && fb=(--no-cpu-fallback)
  echo "== pretrain_$g devcheck $(date '+%T')" | tee -a "$LOG"
  dline="$(env "${TH[@]}" ionice -c3 nice -n19 "$PY" -B "$HERE/run0189d.py" devcheck --group "$g" --device "$DEV" \
           --parallel 1 --queue-mode "$QMODE" "${fb[@]}" 2>>"$LOG" | grep '^DEVICE ')"
  [ -n "$dline" ] || { echo "STOP: devcheck $g failed" | tee -a "$LOG"; exit 6; }
  dev="$(echo "$dline" | awk '{print $2}')"; idx="$(echo "$dline" | awk '{print $3}')"
  echo "   $dline" | tee -a "$LOG"
  local cvd=""; [ "$dev" = "cuda" ] && cvd="$idx"
  local extra=(); [ "$CPUB1" = "1" ] && extra=(--allow-cpu-b1)
  env CUDA_VISIBLE_DEVICES="$cvd" "${TH[@]}" ionice -c3 nice -n19 "$PY" -B "$HERE/run0189d.py" sched --group "$g" \
      --device "$dev" --queue-mode "$QMODE" --max-concurrent "$MAXC" --poll-s "$POLL" --start-gap-s "$GAP" \
      "${extra[@]}" 2>&1 | tee -a "$LOG"
  local bad=${PIPESTATUS[0]}
  local nd; nd="$(cat "$ROOT"/results/logs/*.log 2>/dev/null | grep -c 'does not have a deterministic implementation')"
  echo "   pretrain_$g done (rc $bad); nondeterministic-implementation warnings in job logs: $nd" | tee -a "$LOG"
  [ "$bad" = "0" ] || { echo "STOP: pretrain_$g rc $bad" | tee -a "$LOG"; exit "$bad"; }
  stop_or_continue "pretrain_$g"
}
cpu_step prep prep_0189d.json
cpu_step refgate refgate_0189d.json
cpu_step parity_reuse ""
gpu_group b1
cpu_step parity_b1 ""
gpu_group b2
cpu_step parity_b2 ""
cpu_step embed ""
cpu_step check_emb check_emb_0189d.json
cpu_step heads ""
cpu_step score score_0189d.json
echo "0189d LAUNCH done $(date '+%F %T %z')" | tee -a "$LOG"
exit 0
