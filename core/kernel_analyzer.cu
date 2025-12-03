// kernel_analyzer.cu
// Extracts 8 features from CUDA kernels

#ifndef KERNEL_ANALYZER_CU
#define KERNEL_ANALYZER_CU
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>

namespace gridadvisor {

struct DeviceSpecs {
    int sm_count;
    int max_t_sm;
    float mem_bw;
};

struct KernelFeatures {
    int sm_count;
    float mem_bw;
    int max_t_sm;
    int regs_thr;
    int shmem_b;
    float ai;
    int prob_sz;
    float work_sm;
};

DeviceSpecs get_device_specs(int device_id = 0) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    
    DeviceSpecs specs;
    specs.sm_count = prop.multiProcessorCount;
    specs.max_t_sm = prop.maxThreadsPerMultiProcessor;
    specs.mem_bw = 2.0f * (prop.memoryClockRate / 1.0e6) * (prop.memoryBusWidth / 8.0f);
    
    return specs;
}

template<typename KernelFunc>
KernelFeatures extract_features(KernelFunc kernel, int problem_size) {
    KernelFeatures features;
    
    DeviceSpecs device = get_device_specs(0);
    features.sm_count = device.sm_count;
    features.mem_bw = device.mem_bw;
    features.max_t_sm = device.max_t_sm;
    
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, kernel);
    
    features.regs_thr = attr.numRegs;
    features.shmem_b = attr.sharedSizeBytes;
    features.prob_sz = problem_size;
    features.work_sm = (float)problem_size / device.sm_count;
    
    // AI = FLOPs / Bytes
    if (attr.numRegs > 40) {
        features.ai = 2.5f;
    } else if (attr.numRegs < 16) {
        features.ai = 0.2f;
    } else if (attr.sharedSizeBytes > 0) {
        features.ai = 0.8f;
    } else {
        features.ai = 0.5f;
    }
    
    return features;
}

int calculate_occupancy(
    int tpb,
    int regs_thr,
    int shmem_b,
    const DeviceSpecs& device
) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int MAX_BLOCKS_PER_SM = 32;
    int REGS_PER_SM = prop.regsPerMultiprocessor;
    int SHARED_MEM_PER_SM = prop.sharedMemPerMultiprocessor;
    int limit_by_blocks = MAX_BLOCKS_PER_SM;
    int limit_by_regs = REGS_PER_SM / (regs_thr * tpb);
    int limit_by_smem = (shmem_b > 0) ? (SHARED_MEM_PER_SM / shmem_b) : INT_MAX;
    int limit_by_threads = device.max_t_sm / tpb;
    int blocks_per_sm = limit_by_blocks;
    blocks_per_sm = std::min(blocks_per_sm, limit_by_regs);
    blocks_per_sm = std::min(blocks_per_sm, limit_by_smem);
    blocks_per_sm = std::min(blocks_per_sm, limit_by_threads);
    int active_threads = blocks_per_sm * tpb;
    int max_threads = device.max_t_sm;
    return (100 * active_threads) / max_threads;
}

void print_features(const KernelFeatures& f) {
    std::cout << "\nKernel Features:\n";
    std::cout << "  Hardware:\n";
    std::cout << "    SM count: " << f.sm_count << "\n";
    std::cout << "    Memory BW: " << f.mem_bw << " GB/s\n";
    std::cout << "    Max threads/SM: " << f.max_t_sm << "\n";
    std::cout << "  Kernel:\n";
    std::cout << "    Registers/thread: " << f.regs_thr << "\n";
    std::cout << "    Shared memory: " << f.shmem_b << " bytes\n";
    std::cout << "    Arithmetic intensity: " << f.ai << "\n";
    std::cout << "  Problem:\n";
    std::cout << "    Problem size: " << f.prob_sz << "\n";
    std::cout << "    Work/SM: " << f.work_sm << "\n";
}

} 

#endif // KERNEL_ANALYZER_CU
