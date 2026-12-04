#!/usr/bin/env bash
# One-shot GPU batch runner for Plan 3 (3 runs + 3 exp10 evaluations + result tarball).
# Designed for CUHKSZ RTX 5090 offline runtime (/ai/highd-runtime).

set -euo pipefail

RUNTIME_DIR="${RUNTIME_DIR:-/ai/highd-runtime}"
WORK_DIR="${WORK_DIR:-$(pwd)}"
DATA_DIR="${DATA_DIR:-$WORK_DIR/data/plan3_batch}"
OUT_ROOT="${OUT_ROOT:-$WORK_DIR/outputs/plan3_batch}"
OUT_TAR="${OUT_TAR:-/ai/plan3-batch-results.tar.gz}"
N_STRESS="${N_STRESS:-20}"
BATCH_SIZE="${BATCH_SIZE:-512}"
EPOCHS_WARMUP="${EPOCHS_WARMUP:-25}"
EPOCHS_NLL="${EPOCHS_NLL:-35}"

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

mkdir -p "$OUT_ROOT" "$MPLCONFIGDIR"
cd "$WORK_DIR"

echo "============================================================"
echo "[Plan3 Batch] PY=$PY"
echo "[Plan3 Batch] WORK_DIR=$WORK_DIR"
echo "[Plan3 Batch] DATA_DIR=$DATA_DIR"
echo "[Plan3 Batch] OUT_ROOT=$OUT_ROOT"
echo "============================================================"

# 0. Verify CUDA on RTX 5090 + core unit tests
"$PY" -u - <<'PY'
import sys, torch
print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is not available!"
x = torch.randn(256, 256, device="cuda:0", requires_grad=True)
(x @ x.T).square().mean().backward()
torch.cuda.synchronize(0)
print("GPU verified:", torch.cuda.get_device_name(0))
PY

echo ">>> [Step 0/4] Running unit tests..."
"$PY" -m pytest -q \
  tests/test_lidar_dataset.py \
  tests/test_highd_adapter.py \
  tests/test_neural_predictor.py

run_one() {
  local slug="$1"
  local train_npz="$2"
  local val_npz="$3"
  local noise_prob="$4"
  local rdir="$OUT_ROOT/$slug"
  local ckpt="$rdir/${slug}.npz"

  echo ""
  echo ">>> Training [$slug] (noise_prob=$noise_prob)..."
  mkdir -p "$rdir/exp10"
  "$PY" -u experiments/train_lidar_neural.py \
    --train-npz "$train_npz" \
    --val-npz "$val_npz" \
    --output "$ckpt" \
    --log-dir "$rdir" \
    --hidden-dim 256 \
    --epochs-warmup "$EPOCHS_WARMUP" \
    --epochs-nll "$EPOCHS_NLL" \
    --batch-size "$BATCH_SIZE" \
    --noise-prob "$noise_prob" \
    --device cuda

  echo ">>> Evaluating [$slug] on exp10 (--n-stress $N_STRESS)..."
  "$PY" -u experiments/exp10_lidar_robust_nn.py \
    --lidar-weights "$ckpt" \
    --out-dir "$rdir/exp10" \
    --n-stress "$N_STRESS"
}

echo ">>> [Step 1/4] Run 1: Fixed-label highD-only (noise_prob=0.3)"
run_one "run1_highd_fixed" \
  "$DATA_DIR/run1_highd_train.npz" \
  "$DATA_DIR/run1_highd_val.npz" \
  "0.3"

echo ">>> [Step 2/4] Run 2: Fixed-label highD + Simulator (noise_prob=0.3)"
run_one "run2_highd_sim_n03" \
  "$DATA_DIR/run2_highd_sim_train.npz" \
  "$DATA_DIR/run2_highd_sim_val.npz" \
  "0.3"

echo ">>> [Step 3/4] Run 3: Fixed-label highD + Simulator (noise_prob=0.0, no double Gaussian jitter)"
run_one "run3_highd_sim_n00" \
  "$DATA_DIR/run2_highd_sim_train.npz" \
  "$DATA_DIR/run2_highd_sim_val.npz" \
  "0.0"

echo ">>> [Step 4/4] Aggregating comparison table & packing results..."
"$PY" -u experiments/summarize_plan3_batch.py --batch-dir "$OUT_ROOT"

tar -czf "$OUT_TAR" -C "$(dirname "$OUT_ROOT")" "$(basename "$OUT_ROOT")"
gzip -t "$OUT_TAR"
ls -lh "$OUT_TAR"
echo "============================================================"
echo "[DONE] Download $OUT_TAR and RELEASE (回收) your GPU instance!"
echo "============================================================"
