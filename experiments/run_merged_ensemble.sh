#!/usr/bin/env bash
# Train and evaluate the Plan 3 ensemble on Waymo and Run 4 LiDAR windows.
# Usage, from the repository root, on the school GPU node:
#   bash experiments/run_merged_ensemble.sh /path/train_n1000000.npz /path/val_fixed.npz
# LiDAR defaults are the Plan 3 Run 4 files. Pass two more paths to override them.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

WAYMO_TRAIN="${1:?Need the PR 28 million-window train npz}"
WAYMO_VAL="${2:?Need the PR 28 fixed validation npz}"
LIDAR_TRAIN="${3:-$ROOT/data/plan3_run4/run4_highd_sim_womd_train.npz}"
LIDAR_VAL="${4:-$ROOT/data/plan3_run4/run4_highd_sim_womd_val.npz}"
OUT="${MERGED_OUT:-$ROOT/outputs/merged_ensemble}"
TRAIN_COUNT="${MERGED_WAYMO_TRAIN_COUNT:-}"
WORKERS="${MERGED_CLOSED_LOOP_WORKERS:-1}"

for path in "$WAYMO_TRAIN" "$WAYMO_VAL" "$LIDAR_TRAIN" "$LIDAR_VAL"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing dataset file: $path" >&2
    exit 2
  fi
done

build_args=()
train_args=()
if [[ -n "$TRAIN_COUNT" ]]; then
  build_args+=(--waymo-train-count "$TRAIN_COUNT")
fi
if [[ -f "$OUT/run/training_config.json" ]]; then
  build_args+=(--reuse)
  train_args+=(--resume)
fi

python experiments/build_merged_dataset.py \
  --waymo-train "$WAYMO_TRAIN" \
  --waymo-val "$WAYMO_VAL" \
  --lidar-train "$LIDAR_TRAIN" \
  --lidar-val "$LIDAR_VAL" \
  --out "$OUT/data" \
  --seed 20261201 \
  "${build_args[@]}"

python experiments/train_deep_ensemble.py \
  --train-npz "$OUT/data/train.npz" \
  --val-npz "$OUT/data/val.npz" \
  --members 10 \
  --seed 20261201 \
  --device cuda \
  --out "$OUT/run" \
  "${train_args[@]}"

python experiments/eval_merged_open_loop.py \
  --weights "$OUT/run/deep_ensemble_h256.npz" \
  --waymo-val "$WAYMO_VAL" \
  --lidar-val "$LIDAR_VAL" \
  --out "$OUT/open_loop.json"

if [[ "${MERGED_SKIP_CLOSED_LOOP:-0}" == 1 ]]; then
  echo "OPEN_LOOP_DONE $OUT/open_loop.json"
  exit 0
fi

python experiments/exp10_lidar_robust_nn.py \
  --ensemble-weights "$OUT/run/deep_ensemble_h256.npz" \
  --workers "$WORKERS" \
  --out-dir "$OUT/exp10"

python experiments/check_merged_acceptance.py \
  --open-loop "$OUT/open_loop.json" \
  --closed-loop "$OUT/exp10/exp10_summary.json" \
  --out "$OUT/acceptance.json"

echo "MERGED_ENSEMBLE_DONE $OUT"
