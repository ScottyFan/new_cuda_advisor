set -euo pipefail

# Usage examples:
# ./runone.sh --kernel=vector_add --N=16777216
# ./runone.sh --kernel=reduction_sum --N=16777216
# ./runone.sh --kernel=matmul_naive --M=512 --N=512 --K=512
# ./runone.sh --kernel=transpose --W=2048 --H=2048
# ./runone.sh --kernel=stencil_2d --W=2048 --H=2048
# Optional: --arch=sm_89 --verbose (forwarded to build)

KERNEL=""
ARGS=()
for arg in "$@"; do
  case $arg in
    --kernel=*) KERNEL="${arg#*=}";;
    *) ARGS+=("$arg");;
  esac
done

if [ -z "$KERNEL" ]; then
  echo "Error: --kernel=<name> is required"; exit 1
fi

./build.sh "${ARGS[@]}" || { echo "Build failed"; exit 1; }
OUT_DIR="out"; mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/${KERNEL}_$(date +%F_%H-%M-%S).log"
echo "Running one kernel: $KERNEL (log: $LOG)"
./gridadvisor "$@" | tee "$LOG"