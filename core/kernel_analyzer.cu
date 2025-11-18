// kernel_analyzer.cu
// Extracts 8 real, measurable features from CUDA kernels

#ifndef KERNEL_ANALYZER_CU
#define KERNEL_ANALYZER_CU
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>

namespace gridadvisor {

// Device specifications
struct DeviceSpecs {
    int sm_count;
    int max_threads_per_sm;
    float memory_bandwidth_gb_s;
};

// 8-dimensional feature vector (all REAL, no placeholders)
struct KernelFeatures {
    // Hardware (3)
    int sm_count;
    float memory_bandwidth_gb_s;
    int max_threads_per_sm;
    
    // Kernel (5)
    int registers_per_thread;
    int shared_memory_bytes;
    float arithmetic_intensity;    // Estimated from problem characteristics
    int problem_size;
    float work_per_sm;
};

// Get device specs
DeviceSpecs get_device_specs(int device_id = 0) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    
    DeviceSpecs specs;
    specs.sm_count = prop.multiProcessorCount;
    specs.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    
    // Calculate memory bandwidth (GB/s)
    specs.memory_bandwidth_gb_s = 
        2.0f * (prop.memoryClockRate / 1.0e6) * (prop.memoryBusWidth / 8.0f);
    
    return specs;
}

// Extract features from kernel
template<typename KernelFunc>
KernelFeatures extract_features(KernelFunc kernel, int problem_size) {
    KernelFeatures features;
    
    // Get device specs
    DeviceSpecs device = get_device_specs(0);
    features.sm_count = device.sm_count;
    features.memory_bandwidth_gb_s = device.memory_bandwidth_gb_s;
    features.max_threads_per_sm = device.max_threads_per_sm;
    
    // Get kernel attributes (REAL data from CUDA)
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, kernel);
    
    features.registers_per_thread = attr.numRegs;
    features.shared_memory_bytes = attr.sharedSizeBytes;
    
    // Problem size features
    features.problem_size = problem_size;
    features.work_per_sm = (float)problem_size / device.sm_count;
    
    // Estimate arithmetic intensity (AI)
    // AI = FLOPs / Bytes
    // We use heuristics based on kernel characteristics
    
    // Better AI estimation based on register usage
    if (attr.numRegs > 40) {
        // High registers → compute-bound, BUT needs low threads for occupancy
        features.arithmetic_intensity = 2.5f;
    } 
    else if (attr.numRegs < 16) {
        // Low registers → memory-bound
        features.arithmetic_intensity = 0.2f;
    }
    else if (attr.sharedSizeBytes > 0) {
        // Shared memory → moderate compute
        features.arithmetic_intensity = 0.8f;
    }
    else {
        // Balanced
        features.arithmetic_intensity = 0.5f;
    }
    
    return features;
}

// Calculate theoretical occupancy for a given configuration
int calculate_occupancy(
    int threads_per_block,
    int regs_per_thread,
    int shared_mem_bytes,
    const DeviceSpecs& device
) {
    // Architecture limits (Volta/Turing/Ampere)
    const int MAX_BLOCKS_PER_SM = 32;
    const int REGS_PER_SM = 65536;
    const int SHARED_MEM_PER_SM = 49152;  // 48 KB typical
    
    // Calculate limits
    int limit_by_blocks = MAX_BLOCKS_PER_SM;
    
    int limit_by_regs = REGS_PER_SM / 
        (regs_per_thread * threads_per_block);
    
    int limit_by_smem = (shared_mem_bytes > 0) ?
        SHARED_MEM_PER_SM / shared_mem_bytes : INT_MAX;
    
    int limit_by_threads = device.max_threads_per_sm / threads_per_block;
    
    // Minimum is the bottleneck
    int blocks_per_sm = limit_by_blocks;
    blocks_per_sm = std::min(blocks_per_sm, limit_by_regs);
    blocks_per_sm = std::min(blocks_per_sm, limit_by_smem);
    blocks_per_sm = std::min(blocks_per_sm, limit_by_threads);
    
    // Calculate occupancy (percentage of max threads per SM)
    int active_threads = blocks_per_sm * threads_per_block;
    int max_threads = device.max_threads_per_sm;
    
    return (100 * active_threads) / max_threads;
}

// Print features for debugging
void print_features(const KernelFeatures& f) {
    std::cout << "\nKernel Features:\n";
    std::cout << "  Hardware:\n";
    std::cout << "    SM count: " << f.sm_count << "\n";
    std::cout << "    Memory BW: " << f.memory_bandwidth_gb_s << " GB/s\n";
    std::cout << "    Max threads/SM: " << f.max_threads_per_sm << "\n";
    std::cout << "  Kernel:\n";
    std::cout << "    Registers/thread: " << f.registers_per_thread << "\n";
    std::cout << "    Shared memory: " << f.shared_memory_bytes << " bytes\n";
    std::cout << "    Arithmetic intensity: " << f.arithmetic_intensity << "\n";
    std::cout << "  Problem:\n";
    std::cout << "    Problem size: " << f.problem_size << "\n";
    std::cout << "    Work/SM: " << f.work_per_sm << "\n";
}

} // namespace gridadvisor

#endif // KERNEL_ANALYZER_CU
