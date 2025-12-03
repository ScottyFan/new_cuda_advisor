set -euo pipefail

ARCH_OVERRIDE=""
VERBOSE=0
for arg in "$@"; do
  case $arg in
    --arch=*) ARCH_OVERRIDE="${arg#*=}" ;;
    --verbose) VERBOSE=1 ;;
  esac
done

if ! command -v nvcc &> /dev/null; then
  echo "nvcc not found"; exit 1
fi

GPU_ARCH="sm_75"
GPU_NAME="Unknown GPU"
if command -v nvidia-smi &> /dev/null; then
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  case "$GPU_NAME" in
    *"A100"*) GPU_ARCH="sm_80" ;;
    *"3090"*|*"3080"*) GPU_ARCH="sm_86" ;;
    *"4090"*|*"4080"*|*"4070"*) GPU_ARCH="sm_89" ;;
    *"V100"*) GPU_ARCH="sm_70" ;;
    *"T4"*) GPU_ARCH="sm_75" ;;
  esac
fi
[ -n "$ARCH_OVERRIDE" ] && GPU_ARCH="$ARCH_OVERRIDE"
echo "Detected GPU: $GPU_NAME (using $GPU_ARCH)"

BUILD_FLAGS=( -arch=$GPU_ARCH -O3 --std=c++14 )
[ $VERBOSE -eq 1 ] && BUILD_FLAGS+=( -Xptxas -v )

nvcc -o gridadvisor tools/gridadvisor.cu -I./core -I./models -I./benchmarks "${BUILD_FLAGS[@]}"
nvcc -o validate tools/validate.cu -I./core -I./models -I./benchmarks "${BUILD_FLAGS[@]}"
echo "Build complete"