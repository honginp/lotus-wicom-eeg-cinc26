#!/usr/bin/env bash
# Local Docker smoke for the Lotus Sleep Analysts PhysioNet Challenge 2026 entry.
# Style follows historical Lotus Sleep Analysts tests: docker build, then
# train -> run -> evaluate with --network none.
# Official template commands: https://github.com/physionetchallenges/python-example-2026
# and https://moody-challenge.physionet.org/2026/submissions/
#
# Requires Docker on the machine that runs this script. A missing docker
# binary exits 127 and is not a pass.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-lotus-wicom-eeg-cinc26}"
TRAIN_DATA="${TRAIN_DATA:-$ROOT/tests/fixtures/mini_public}"
HOLDOUT_DATA="${HOLDOUT_DATA:-$TRAIN_DATA}"
MODEL_DIR="${MODEL_DIR:-$ROOT/outputs/docker_smoke/model}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/docker_smoke/predictions}"
SCORE_FILE="${SCORE_FILE:-$ROOT/outputs/docker_smoke/scores.csv}"
PREVALENCE="${PREVALENCE:-$HOLDOUT_DATA/demographics.csv}"

if ! command -v docker >/dev/null 2>&1; then
  echo "BLOCKER: docker is not installed or not on PATH." >&2
  echo "Tried command: docker" >&2
  echo "cwd: $(pwd)" >&2
  echo "Install Docker on this machine, then retry. Do not treat a missing binary as a pass." >&2
  exit 127
fi

if [ ! -d "$TRAIN_DATA" ] || [ ! -f "$TRAIN_DATA/demographics.csv" ]; then
  echo "BLOCKER: smoke data folder is missing or incomplete: $TRAIN_DATA" >&2
  echo "For the synthetic packaging fixture, run: python scripts/make_synthetic_fixture.py" >&2
  echo "Use a tiny public-night subset or the synthetic fixture. Do not point this at official result trees or sealed training packages." >&2
  exit 2
fi

# The synthetic fixture is packaging evidence only. Allow loading that smoke
# model inside this script; never use it as a scored Challenge model.
if [ -f "$TRAIN_DATA/SYNTHETIC_FIXTURE" ]; then
  export K2_CINC_ALLOW_SYNTHETIC_SMOKE=1
fi

mkdir -p "$MODEL_DIR" "$OUTPUT_DIR"

echo "== docker build (plain tag python:3.10.1-buster; never a truncated digest) =="
docker build -t "$IMAGE" "$ROOT"

echo "== train_model (network disabled) =="
docker run --rm --network none \
  -e K2_CINC_ALLOW_SYNTHETIC_SMOKE \
  -v "$TRAIN_DATA:/challenge/training_data:ro" \
  -v "$MODEL_DIR:/challenge/model" \
  "$IMAGE" python train_model.py -d training_data -m model -v

echo "== run_model (network disabled) =="
docker run --rm --network none \
  -e K2_CINC_ALLOW_SYNTHETIC_SMOKE \
  -v "$HOLDOUT_DATA:/challenge/holdout_data:ro" \
  -v "$MODEL_DIR:/challenge/model:ro" \
  -v "$OUTPUT_DIR:/challenge/holdout_outputs" \
  "$IMAGE" python run_model.py -d holdout_data -m model -o holdout_outputs -v

echo "== evaluate_model (official flags require labels, predictions, and prevalence CSVs) =="
# Official evaluate_model.py -d/-o/-p take CSV files, not folders. Use paths
# inside the container (the fixture demographics already mounted at holdout_data).
LABELS_CSV="${LABELS_CSV:-holdout_data/demographics.csv}"
PRED_CSV="${PRED_CSV:-holdout_outputs/demographics.csv}"
PREV_CSV="${PREV_CSV:-holdout_data/demographics.csv}"
docker run --rm --network none \
  -v "$HOLDOUT_DATA:/challenge/holdout_data:ro" \
  -v "$OUTPUT_DIR:/challenge/holdout_outputs:ro" \
  -v "$(dirname "$SCORE_FILE"):/challenge/scores_dir" \
  "$IMAGE" python evaluate_model.py \
    -d "$LABELS_CSV" \
    -o "$PRED_CSV" \
    -p "$PREV_CSV" \
    -s /challenge/scores_dir/"$(basename "$SCORE_FILE")"

echo "Smoke finished. Synthetic or tiny-public scores are packaging evidence only, not an official Challenge score."
if [ -f "$MODEL_DIR/SYNTHETIC_SMOKE_MODEL" ]; then
  echo "NOTE: this run produced a SYNTHETIC_SMOKE_MODEL. It must not be submitted or scored."
fi
