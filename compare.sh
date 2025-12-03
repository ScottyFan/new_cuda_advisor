set -euo pipefail

./build.sh "$@" || { echo "Build failed"; exit 1; }

OUT_DIR="out"; mkdir -p "$OUT_DIR"
TS="$(date +%F)"
CSV="$OUT_DIR/compare_${TS}.csv"

# CSV header
echo "kernel,N,M,K,W,H,threads_block,num_blocks,best_time_ms,confidence,category,baseline_time_ms,speedup,effective_bandwidth_GBps,regs_per_thread,static_smem_bytes,dynamic_smem_bytes,occupancy_percent" > "$CSV"

run_and_capture() {
  local args="$1"
  local tmp="$OUT_DIR/tmp_${TS}_$$.log"
  ./gridadvisor $args > "$tmp"
  echo "$tmp"
}

extract_field() {
  local file="$1"; local key="$2"
  case "$key" in
    threads_block) grep -m1 'Threads/Block:' "$file" | sed -E 's/.*Threads\/Block:\s+([0-9]+).*/\1/' ;;
    num_blocks)    grep -m1 'Num Blocks:' "$file"    | sed -E 's/.*Num Blocks:\s+([0-9]+).*/\1/' ;;
    best_time_ms)  grep -m1 'Best Time:' "$file"     | sed -E 's/.*Best Time:\s+([0-9.]+)\s+ms.*/\1/' ;;
    confidence)    grep -m1 'Confidence:' "$file"    | sed -E 's/.*Confidence:\s+([A-Z]+).*/\1/' ;;
    category)      grep -m1 'Category:' "$file"      | sed -E 's/.*Category:\s+(.*)/\1/' ;;
    baseline_256)  grep -E '^\s+256\s+threads' "$file" | head -1 | sed -E 's/.*threads →\s+([0-9.]+)\s+ms.*/\1/' ;;
    regs_thread)   grep -m1 'Registers/Thread:' "$file" | sed -E 's/.*Registers\/Thread:\s+([0-9]+).*/\1/' ;;
    static_smem)   grep -m1 'Static Shared Memory:' "$file" | sed -E 's/.*Static Shared Memory:\s+([0-9]+).*/\1/' ;;
    dynamic_smem)  grep -m1 'Dynamic Shared Memory:' "$file" | sed -E 's/.*Dynamic Shared Memory:\s+([0-9]+).*/\1/' ;;
    occupancy)     grep -m1 'Estimated Occupancy:' "$file" | sed -E 's/.*Estimated Occupancy:\s+([0-9]+).*/\1/' ;;
    *)             echo "" ;;
  esac
}

compute_speedup() {
  local b="$1"; local t="$2"
  awk -v b="$b" -v t="$t" 'BEGIN{if(t>0 && b>0) printf "%.3f", b/t; else print ""}'
}

#GB/s = bytes / time(s) / 1e9
compute_gbps() {
  local bytes="$1"; local t_ms="$2"
  awk -v bytes="$bytes" -v t_ms="$t_ms" 'BEGIN{sec=t_ms/1000; if(sec>0) printf "%.1f", bytes/1e9/sec; else print ""}'
}

# add, N = 2^20, 2^22, 2^24, 2^26
for N in 1048576 4194304 16777216 67108864; do
  LOG=$(run_and_capture "--kernel=vector_add --N=$N")
  tb=$(extract_field "$LOG" threads_block)
  nb=$(extract_field "$LOG" num_blocks)
  bt=$(extract_field "$LOG" best_time_ms)
  cf=$(extract_field "$LOG" confidence)
  ct=$(extract_field "$LOG" category)
  bl=$(extract_field "$LOG" baseline_256)
  sp=$(compute_speedup "$bl" "$bt")

  bytes=$(awk -v N="$N" 'BEGIN{print 3*N*4}')
  gbps=$(compute_gbps "$bytes" "$bt")
  regs=$(extract_field "$LOG" regs_thread)
  ssmem=$(extract_field "$LOG" static_smem)
  dsmem=$(extract_field "$LOG" dynamic_smem)
  occ=$(extract_field "$LOG" occupancy)
  echo "vector_add,$N,,,,$tb,$nb,$bt,$cf,$ct,$bl,$sp,$gbps,$regs,$ssmem,$dsmem,$occ" >> "$CSV"
done

# -, N = 2^20, 2^22, 2^24, 2^26
for N in 1048576 4194304 16777216 67108864; do
  LOG=$(run_and_capture "--kernel=reduction_sum --N=$N --candidates=32,64,128,256,512,1024")
  tb=$(extract_field "$LOG" threads_block)
  nb=$(extract_field "$LOG" num_blocks)
  bt=$(extract_field "$LOG" best_time_ms)
  cf=$(extract_field "$LOG" confidence)
  ct=$(extract_field "$LOG" category)
  bl=$(extract_field "$LOG" baseline_256)
  sp=$(compute_speedup "$bl" "$bt")

  bytes=$(awk -v N="$N" -v nb="$nb" 'BEGIN{print N*4 + nb*4}')
  gbps=$(compute_gbps "$bytes" "$bt")
  regs=$(extract_field "$LOG" regs_thread)
  ssmem=$(extract_field "$LOG" static_smem)
  dsmem=$(extract_field "$LOG" dynamic_smem)
  occ=$(extract_field "$LOG" occupancy)
  echo "reduction_sum,$N,,,,$tb,$nb,$bt,$cf,$ct,$bl,$sp,$gbps,$regs,$ssmem,$dsmem,$occ" >> "$CSV"
done

# transpose
for WH in 1024 2048 4096; do
  W=$WH; H=$WH
  LOG=$(run_and_capture "--kernel=transpose --W=$W --H=$H --shapes=16x16,32x8,8x32,32x16,16x32,32x32")
  tb=$(extract_field "$LOG" threads_block)
  nb=$(extract_field "$LOG" num_blocks)
  bt=$(extract_field "$LOG" best_time_ms)
  cf=$(extract_field "$LOG" confidence)
  ct=$(extract_field "$LOG" category)
  bl=$(extract_field "$LOG" baseline_256)
  sp=$(compute_speedup "$bl" "$bt")
  # bytes: read + write
  bytes=$(awk -v W="$W" -v H="$H" 'BEGIN{print 2*W*H*4}')
  gbps=$(compute_gbps "$bytes" "$bt")
  regs=$(extract_field "$LOG" regs_thread)
  ssmem=$(extract_field "$LOG" static_smem)
  dsmem=$(extract_field "$LOG" dynamic_smem)
  occ=$(extract_field "$LOG" occupancy)
  echo "transpose,,,$W,$H,$tb,$nb,$bt,$cf,$ct,$bl,$sp,$gbps,$regs,$ssmem,$dsmem,$occ" >> "$CSV"
done

# stencil
for WH in 1024 2048 4096; do
  W=$WH; H=$WH
  LOG=$(run_and_capture "--kernel=stencil_2d --W=$W --H=$H --shapes=16x16,32x8,8x32,32x16,16x32,32x32")
  tb=$(extract_field "$LOG" threads_block)
  nb=$(extract_field "$LOG" num_blocks)
  bt=$(extract_field "$LOG" best_time_ms)
  cf=$(extract_field "$LOG" confidence)
  ct=$(extract_field "$LOG" category)
  bl=$(extract_field "$LOG" baseline_256)
  sp=$(compute_speedup "$bl" "$bt")

  bytes=$(awk -v W="$W" -v H="$H" 'BEGIN{print 10*W*H*4}')
  gbps=$(compute_gbps "$bytes" "$bt")
  regs=$(extract_field "$LOG" regs_thread)
  ssmem=$(extract_field "$LOG" static_smem)
  dsmem=$(extract_field "$LOG" dynamic_smem)
  occ=$(extract_field "$LOG" occupancy)
  echo "stencil_2d,,,$W,$H,$tb,$nb,$bt,$cf,$ct,$bl,$sp,$gbps,$regs,$ssmem,$dsmem,$occ" >> "$CSV"
done

# matmul
for MNK in 256 512 1024; do
  M=$MNK; N=$MNK; K=$MNK
  LOG=$(run_and_capture "--kernel=matmul_naive --M=$M --N=$N --K=$K --shapes=16x16,32x8,8x32,32x16,16x32,32x32")
  tb=$(extract_field "$LOG" threads_block)
  nb=$(extract_field "$LOG" num_blocks)
  bt=$(extract_field "$LOG" best_time_ms)
  cf=$(extract_field "$LOG" confidence)
  ct=$(extract_field "$LOG" category)
  bl=$(extract_field "$LOG" baseline_256)
  sp=$(compute_speedup "$bl" "$bt")
  
  bytes=$(awk -v M="$M" -v N="$N" -v K="$K" 'BEGIN{print M*N*(2*K+1)*4}')
  gbps=$(compute_gbps "$bytes" "$bt")
  regs=$(extract_field "$LOG" regs_thread)
  ssmem=$(extract_field "$LOG" static_smem)
  dsmem=$(extract_field "$LOG" dynamic_smem)
  occ=$(extract_field "$LOG" occupancy)
  echo "matmul_naive,$N,$M,$K,,,$tb,$nb,$bt,$cf,$ct,$bl,$sp,$gbps,$regs,$ssmem,$dsmem,$occ" >> "$CSV"
done

echo "Compare complete: $CSV"
