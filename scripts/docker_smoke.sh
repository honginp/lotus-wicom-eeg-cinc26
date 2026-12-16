#!/usr/bin/env bash
# Local Docker smoke test for the physiologically conditioned sleep-EEG Challenge entry.
# Builds the container image, then runs train_model -> run_model -> evaluate_model with --network none.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-lotus-wicom-eeg-cinc26}"
TRAIN_DATA="${TRAIN_DATA:-$ROOT/tests/fixtures/mini_public}"
HOLDOUT_DATA="${HOLDOUT_DATA:-$TRAIN_DATA}"
MODEL_DIR="${MODEL_DIR:-$ROOT/outputs/docker_smoke/model}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/docker_smoke/predictions}"
SCORE_FILE="${SCORE_FILE:-$ROOT/outputs/docker_smoke/scores.csv}"

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker is not installed or not on PATH." >&2
  exit 127
fi

if [ ! -d "$TRAIN_DATA" ] || [ ! -f "$TRAIN_DATA/demographics.csv" ]; then
  echo "ERROR: smoke data folder is missing or incomplete: $TRAIN_DATA" >&2
  echo "Generate the synthetic packaging fixture first: python scripts/make_synthetic_fixture.py" >&2
  exit 2
fi

if [ -f "$TRAIN_DATA/SYNTHETIC_FIXTURE" ]; then
  export WICOM_ALLOW_SYNTHETIC_SMOKE=1
fi

mkdir -p "$MODEL_DIR" "$OUTPUT_DIR"

echo "== docker build =="
docker build -t "$IMAGE" "$ROOT"

echo "== train_model (network disabled) =="
docker run --rm --network none \
  -e WICOM_ALLOW_SYNTHETIC_SMOKE \
  -v "$TRAIN_DATA:/challenge/training_data:ro" \
  -v "$MODEL_DIR:/challenge/model" \
  "$IMAGE" python train_model.py -d training_data -m model -v

echo "== run_model (network disabled) =="
docker run --rm --network none \
  -e WICOM_ALLOW_SYNTHETIC_SMOKE \
  -v "$HOLDOUT_DATA:/challenge/holdout_data:ro" \
  -v "$MODEL_DIR:/challenge/model:ro" \
  -v "$OUTPUT_DIR:/challenge/holdout_outputs" \
  "$IMAGE" python run_model.py -d holdout_data -m model -o holdout_outputs -v

echo "== evaluate_model =="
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

echo "Docker packaging smoke test completed successfully."
