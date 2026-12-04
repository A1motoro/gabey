#!/usr/bin/env bash
# Single-run GPU runner for Plan 3 Run 4 (highD + Simulator + WOMD training shards, noise_prob=0.0).
# Designed for CUHKSZ RTX 5090 offline runtime (/ai/highd-runtime).

set -euo pipefail

RUNTIME_DIR="${RUNTIME_DIR:-/ai/highd-runtime}"
WORK_DIR="${WORK_DIR:-$(pwd)}"
DATA_DIR="${DATA_DIR:-$WORK_DIR/data/plan3_run4}"
OUT_ROOT="${OUT_ROOT:-$WORK_DIR/outputs/plan3_run4}"
OUT_TAR="${OUT_TAR:-/ai/plan3-run4-results.tar.gz}"
N_STRESS="${N_STRESS:-20}"
BATCH_SIZE="${BATCH_SIZE:-512}"
EPOCHS_WARMUP="${EPOCHS_WARMUP:-25}"
EPOCHS_NLL="${EPOCHS_NLL:-35}"
NOISE_PROB="${NOISE_PROB:-0.0}"
SLUG="${SLUG:-run4_highd_sim_womd_n00}"

if [ -n "${PY_BIN:-}" ]; then
  PY="$PY_BIN"
elif [ -x "$RUNTIME_DIR/python/bin/python3.11" ]; then
  PY="$RUNTIME_DIR/python/bin/python3.11"
else
  PY="$(command -v python3 || command -v python)"
fi

if [ -d "$RUNTIME_DIR/linux-packages" ]; then
  export PYTHONPATH="$RUNTIME_DIR/linux-packages:$WORK_DIR/src"
  export PYTHONNOUSERSITE=1
else
  export PYTHONPATH="$WORK_DIR/src"
fi
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"

mkdir -p "$OUT_ROOT/$SLUG/exp10" "$MPLCONFIGDIR"
cd "$WORK_DIR"

echo "============================================================"
echo "[Plan3 Run 4] PY=$PY"
echo "[Plan3 Run 4] DATA_DIR=$DATA_DIR"
echo "[Plan3 Run 4] OUT_ROOT=$OUT_ROOT"
echo "============================================================"

"$PY" -u - <<'PY'
import sys, torch
print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is not available!"
print("GPU verified:", torch.cuda.get_device_name(0))
PY

CKPT="$OUT_ROOT/$SLUG/${SLUG}.npz"
echo ">>> [Step 1/3] Training [$SLUG] (noise_prob=$NOISE_PROB)..."
"$PY" -u experiments/train_lidar_neural.py \
  --train-npz "$DATA_DIR/run4_highd_sim_womd_train.npz" \
  --val-npz "$DATA_DIR/run4_highd_sim_womd_val.npz" \
  --output "$CKPT" \
  --log-dir "$OUT_ROOT/$SLUG" \
  --hidden-dim 256 \
  --epochs-warmup "$EPOCHS_WARMUP" \
  --epochs-nll "$EPOCHS_NLL" \
  --batch-size "$BATCH_SIZE" \
  --noise-prob "$NOISE_PROB" \
  --device cuda

echo ">>> [Step 2/3] Evaluating [$SLUG] on exp10 (--n-stress $N_STRESS)..."
"$PY" -u experiments/exp10_lidar_robust_nn.py \
  --lidar-weights "$CKPT" \
  --out-dir "$OUT_ROOT/$SLUG/exp10" \
  --n-stress "$N_STRESS"

echo ">>> [Step 3/3] Summarizing & packing results..."
"$PY" -u experiments/summarize_plan3_batch.py --batch-dir "$OUT_ROOT" --run "$SLUG"
tar -czf "$OUT_TAR" -C "$(dirname "$OUT_ROOT")" "$(basename "$OUT_ROOT")"
gzip -t "$OUT_TAR"
ls -lh "$OUT_TAR"
echo "============================================================"
echo "[DONE] Download $OUT_TAR and RELEASE (回收) your GPU instance!"
echo "============================================================"
