#!/bin/bash

echo "═══════════════════════════════════════════════════════════"
echo "         GridAdvisor V2 - Build & Test Script"
echo "═══════════════════════════════════════════════════════════"
echo ""

# Check CUDA
if ! command -v nvcc &> /dev/null; then
    echo "✗ Error: nvcc not found. Install CUDA toolkit."
    exit 1
fi

# Detect GPU architecture
GPU_ARCH="sm_75"  # Default RTX 2080 Ti
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    case "$GPU_NAME" in
        *"A100"*) GPU_ARCH="sm_80" ;;
        *"3090"*|*"3080"*) GPU_ARCH="sm_86" ;;
        *"4090"*|*"4080"*|*"4070"*) GPU_ARCH="sm_89" ;;
        *"V100"*) GPU_ARCH="sm_70" ;;
    esac
    echo "Detected GPU: $GPU_NAME (using $GPU_ARCH)"
fi

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "Step 1: Building gridadvisor..."
echo "─────────────────────────────────────────────────────────────"

nvcc -o gridadvisor tools/gridadvisor.cu -I./core -I./models -I./benchmarks -arch=$GPU_ARCH -O3 --std=c++14 2>&1 | tail -5

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "✗ Build failed"
    exit 1
fi
echo "✓ Build successful"

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "Step 2: Building validate..."
echo "─────────────────────────────────────────────────────────────"

nvcc -o validate tools/validate.cu -I./core -I./models -I./benchmarks -arch=$GPU_ARCH -O3 --std=c++14 2>&1 | tail -5

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "✗ Build failed"
    exit 1
fi
echo "✓ Build successful"

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "Step 3: Running GridAdvisor (predictions)..."
echo "─────────────────────────────────────────────────────────────"
echo ""

./gridadvisor

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "Step 4: Running Validation (accuracy test)..."
echo "─────────────────────────────────────────────────────────────"
echo ""

./validate
VALIDATION_EXIT=$?

echo ""
if [ $VALIDATION_EXIT -eq 0 ]; then
    echo "═══════════════════════════════════════════════════════════"
    echo "✓ SUCCESS - GridAdvisor V2 meets accuracy target (≥60%)"
    echo "═══════════════════════════════════════════════════════════"
else
    echo "═══════════════════════════════════════════════════════════"
    echo "⚠ WARNING - Accuracy below target (needs tuning)"
    echo "═══════════════════════════════════════════════════════════"
fi

echo ""
