// lightweight_profiler.cu
// Simple kernel profiling - just measure execution time

#ifndef LIGHTWEIGHT_PROFILER_CU
#define LIGHTWEIGHT_PROFILER_CU
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <iostream>

namespace gridadvisor {

struct BenchmarkResult {
    int threads_per_block;
    int num_blocks;
    float median_time_ms;
    float min_time_ms;
    float max_time_ms;
};

// Helper: Get median from vector
float get_median(std::vector<float>& times) {
    std::sort(times.begin(), times.end());
    size_t n = times.size();
    if (n % 2 == 0) {
        return (times[n/2 - 1] + times[n/2]) / 2.0f;
    } else {
        return times[n/2];
    }
}

// Benchmark a kernel with specific configuration
template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel(
    KernelFunc kernel,
    int threads_per_block,
    int problem_size,
    int warmup_runs,
    int timing_runs,
    Args... args
) {
    // Calculate grid size
    int num_blocks = (problem_size + threads_per_block - 1) / threads_per_block;
    
    // Limit blocks (some kernels like reduction need this)
    num_blocks = std::min(num_blocks, 65536);
    
    dim3 grid(num_blocks, 1, 1);
    dim3 block(threads_per_block, 1, 1);
    
    // Warmup runs
    for (int i = 0; i < warmup_runs; i++) {
        kernel<<<grid, block>>>(args...);
    }
    cudaDeviceSynchronize();
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Timing runs
    std::vector<float> times;
    for (int i = 0; i < timing_runs; i++) {
        cudaEventRecord(start);
        kernel<<<grid, block>>>(args...);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        times.push_back(ms);
    }
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // Calculate statistics
    BenchmarkResult result;
    result.threads_per_block = threads_per_block;
    result.num_blocks = num_blocks;
    result.median_time_ms = get_median(times);
    result.min_time_ms = *std::min_element(times.begin(), times.end());
    result.max_time_ms = *std::max_element(times.begin(), times.end());
    
    return result;
}

// Special version for kernels with dynamic shared memory
template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel_with_smem(
    KernelFunc kernel,
    int threads_per_block,
    size_t shared_mem_bytes,
    int problem_size,
    int warmup_runs,
    int timing_runs,
    Args... args
) {
    int num_blocks = (problem_size + threads_per_block - 1) / threads_per_block;
    num_blocks = std::min(num_blocks, 65536);
    
    dim3 grid(num_blocks, 1, 1);
    dim3 block(threads_per_block, 1, 1);
    
    // Warmup
    for (int i = 0; i < warmup_runs; i++) {
        kernel<<<grid, block, shared_mem_bytes>>>(args...);
    }
    cudaDeviceSynchronize();
    
    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    std::vector<float> times;
    for (int i = 0; i < timing_runs; i++) {
        cudaEventRecord(start);
        kernel<<<grid, block, shared_mem_bytes>>>(args...);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        times.push_back(ms);
    }
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    BenchmarkResult result;
    result.threads_per_block = threads_per_block;
    result.num_blocks = num_blocks;
    result.median_time_ms = get_median(times);
    result.min_time_ms = *std::min_element(times.begin(), times.end());
    result.max_time_ms = *std::max_element(times.begin(), times.end());
    
    return result;
}

// Print benchmark result
void print_result(const BenchmarkResult& r) {
    std::cout << "  " << r.threads_per_block << " threads: " 
              << r.median_time_ms << " ms "
              << "(min: " << r.min_time_ms << ", max: " << r.max_time_ms << ")\n";
}

} // namespace gridadvisor

#endif // LIGHTWEIGHT_PROFILER_CU
