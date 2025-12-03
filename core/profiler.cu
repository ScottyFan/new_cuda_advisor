// lightweight_profiler.cu
// Simple kernel profiling - just measure execution time

#ifndef PROFILER_CU
#define PROFILER_CU
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <iostream>

namespace gridadvisor {

struct BenchmarkResult {
    int tpb;
    int num_blocks;
    float med_ms;
    float min_ms;
    float max_ms;
};

float get_median(std::vector<float>& times) {
    std::sort(times.begin(), times.end());
    size_t n = times.size();
    if (n % 2 == 0) {
        return (times[n/2 - 1] + times[n/2]) / 2.0f;
    } else {
        return times[n/2];
    }
}

template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel(
    KernelFunc kernel,
    int tpb,
    int problem_size,
    int warmup_runs,
    int timing_runs,
    Args... args
) {
    int num_blocks = (problem_size + tpb - 1) / tpb;
    cudaDeviceProp prop;
    int dev = 0; cudaGetDeviceProperties(&prop, dev);
    num_blocks = std::min<int>(num_blocks, prop.maxGridSize[0]);
    dim3 grid(num_blocks, 1, 1);
    dim3 block(tpb, 1, 1);
    
    //warmup 
    for (int i = 0; i < warmup_runs; i++) {
        kernel<<<grid, block>>>(args...);
    }
    cudaDeviceSynchronize();
    
    //CUDA timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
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
    
    BenchmarkResult result;
    result.tpb = tpb;
    result.num_blocks = num_blocks;
    result.med_ms = get_median(times);
    result.min_ms = *std::min_element(times.begin(), times.end());
    result.max_ms = *std::max_element(times.begin(), times.end());
    
    return result;
}

//dynamic shared memory
template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel_with_smem(
    KernelFunc kernel,
    int tpb,
    size_t shared_mem_bytes,
    int problem_size,
    int warmup_runs,
    int timing_runs,
    Args... args
) {
    int num_blocks = (problem_size + tpb - 1) / tpb;
    num_blocks = std::min(num_blocks, 65536);
    
    dim3 grid(num_blocks, 1, 1);
    dim3 block(tpb, 1, 1);
    
    //warmup
    for (int i = 0; i < warmup_runs; i++) {
        kernel<<<grid, block, shared_mem_bytes>>>(args...);
    }
    cudaDeviceSynchronize();
    
    // timing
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
    result.tpb = tpb;
    result.num_blocks = num_blocks;
    result.med_ms = get_median(times);
    result.min_ms = *std::min_element(times.begin(), times.end());
    result.max_ms = *std::max_element(times.begin(), times.end());
    
    return result;
}

template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel_2d(
    KernelFunc kernel,
    int block_x,
    int block_y,
    int width,
    int height,
    int warmup_runs,
    int timing_runs,
    Args... args
) {
    int grid_x = (width + block_x - 1) / block_x;
    int grid_y = (height + block_y - 1) / block_y;
    cudaDeviceProp prop;
    int dev = 0; cudaGetDeviceProperties(&prop, dev);
    grid_x = std::min<int>(grid_x, prop.maxGridSize[0]);
    grid_y = std::min<int>(grid_y, prop.maxGridSize[1]);
    dim3 grid(grid_x, grid_y, 1);
    dim3 block(block_x, block_y, 1);
    for (int i = 0; i < warmup_runs; i++) {
        kernel<<<grid, block>>>(args...);
    }
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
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
    BenchmarkResult result;
    result.tpb = block_x * block_y;
    result.num_blocks = grid_x * grid_y;
    result.med_ms = get_median(times);
    result.min_ms = *std::min_element(times.begin(), times.end());
    result.max_ms = *std::max_element(times.begin(), times.end());
    return result;
}

void print_result(const BenchmarkResult& r) {
    std::cout << "  " << r.tpb << " threads: " 
              << r.med_ms << " ms "
              << "(min: " << r.min_ms << ", max: " << r.max_ms << ")\n";
}

} 

#endif // PROFILER_CU
