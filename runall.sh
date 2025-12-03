set -euo pipefail

./build.sh "$@" || { echo "Build failed"; exit 1; }

OUT_DIR="out"; mkdir -p "$OUT_DIR"
echo "Test Inputs"
echo "- vector_add: N=16777216"
echo "- matmul_naive: M=N=K=512; shapes: (16x16, 32x8, 8x32, 32x16, 16x32, 32x32)"
echo "- reduction_sum: N=16777216; threads: (32, 64, 128, 256, 512, 1024)"
echo "- transpose: W=H=2048; shapes: (16x16, 32x8, 8x32, 32x16, 16x32, 32x32)"
echo "- stencil_2d: W=H=2048; shapes: (16x16, 32x8, 8x32, 32x16, 16x32, 32x32)"

PRED_LOG="$OUT_DIR/predictions_$(date +%F).log"
echo "Running predictions (log: $PRED_LOG)"
./gridadvisor | tee "$PRED_LOG"

VAL_LOG="$OUT_DIR/validation_$(date +%F).log"
echo "Running validation (log: $VAL_LOG)"
set +e
./validate | tee "$VAL_LOG"
RET=${PIPESTATUS[0]}
set -e

ACC_LINE=$(grep -m1 "Overall Accuracy:" "$VAL_LOG" || true)
if [ $RET -eq 0 ]; then
  echo "PASS"; [ -n "$ACC_LINE" ] && echo "$ACC_LINE"
else
  echo "FAIL"; [ -n "$ACC_LINE" ] && echo "$ACC_LINE"
fi
echo "Logs: $PRED_LOG | $VAL_LOG"