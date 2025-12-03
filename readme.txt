CUDA Grid/Block Configuration Advisor

Note: We must run the code in Cuda5 through cuda5.cims.nyu.edu because I set Nvidia is the default option.

1) Overview
- Inputs: device info (auto), kernel function, problem size, optional search overrides
- Output: recommended Threads/Block and Num Blocks, measured best time, confidence
- Method: classify kernel, measure candidate configs, select minimum median time

2)Prebuild (Based on your environment)
# For my environment, I could not find nvcc. Therefore, I am using the below commands to get the path of the nvcc
# If your environment has no problem running nvcc --version, you don't need to run this command.
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

3) Build
- Auto-detects GPU architecture or override via flag
- Commands:
  # if no nvcc found, go to step 2
  - nvcc --version
  
  - ./build.sh

  # optional
  - ./build.sh --arch=sm_89 --verbose

4) Run All (suite + validation)
- Runs 5 canonical kernels and then the exhaustive validation
- Saves logs under out/
- Command: ./runall.sh
- Prints:
  - Tested inputs per kernel
  - Per-kernel recommendations
  - Validation table and Final Summary
  - Overall Accuracy

5) Run One Kernel
- Accepts per-kernel problem sizes and optional search overrides
- Commands:
  - 1D kernels:
    - ./runone.sh --kernel=vector_add --N=16777216 --candidates=32,64,128,256,512,1024
    - ./runone.sh --kernel=reduction_sum --N=16777216 --candidates=32,64,128,256,512,1024
  - 2D kernels:
    - ./runone.sh --kernel=transpose --W=2048 --H=2048 --shapes=16x16,32x8,8x32,32x16,16x32,32x32
    - ./runone.sh --kernel=stencil_2d --W=2048 --H=2048 --shapes=16x16,32x8,8x32,32x16,16x32,32x32
  - Matmul:
    - ./runone.sh --kernel=matmul_naive --M=512 --N=512 --K=512 --shapes=16x16,32x8,8x32,32x16,16x32,32x32

6) Comparison data
- ./build.sh or ./build.sh --arch=sm_89 --verbose 

- ./compare.sh 
  optionally with --arch / --verbose forwarded to the build step

- The script writes per-run logs to out/ and a CSV aggregate to out/compare_<date>.csv 

7) Flags (advisor)
- --kernel=vector_add|reduction_sum|matmul_naive|transpose|stencil_2d
- --N=<int> (1D), --M=<int>, --N=<int>, --K=<int> (matmul), --W=<int>, --H=<int> (2D)
- --candidates=a,b,c (1D override)
- --shapes=axb,cxd,… (2D override; e.g., 16x16,32x8)
- If no --kernel is provided, full suite runs

8) Output Files and Naming
- predictions_<date>.log: created by ./runall.sh when running advisor predictions; contains per-kernel inputs, recommendation, tested configurations, and resource summary.
- validation_<date>.log: created by ./runall.sh when running accuracy validation; contains test statuses, validation table, final summary, and overall accuracy.
- compare_<date>.csv: created by ./compare.sh; aggregates per-input results across kernels (threads/block, blocks, best time, confidence, category, baseline time, speedup, effective bandwidth, resources).
- out/plots/*.png: created by plot_compare.py from compare_<date>.csv; per-kernel time/speedup/bandwidth/occupancy/shared-memory charts, plus overview plots.

9) Output Interpretation
- Threads/Block and Num Blocks are totals
- Confidence is based on timing gaps
- Final Summary (validation) shows per-test inputs/outputs and match with the optimal

10) Note
- You can add shapes: --shapes=64x4,4x64
- You can add candidates: --candidates=32,64,96,128
