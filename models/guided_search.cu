// guided_search.cu
// Orchestrate kernel testing and find best configuration

#ifndef GUIDED_SEARCH_CU
#define GUIDED_SEARCH_CU
#include "roofline_classifier.cu"
#include <vector>
#include <algorithm>
#include <string>

namespace gridadvisor {

// Forward declarations
struct KernelFeatures;
struct BenchmarkResult;
struct DeviceSpecs;

int calculate_occupancy(int threads, int regs, int smem, const DeviceSpecs& device);

template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel(KernelFunc kernel, int threads, int problem_size,
                                int warmup, int timing, Args... args);

template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel_with_smem(KernelFunc kernel, int threads, 
                                           size_t smem, int problem_size,
                                           int warmup, int timing, Args... args);

struct SearchResult {
    int best_thr;
    int num_blocks;
    float best_ms;
    std::string confidence;
    std::vector<BenchmarkResult> all_res;
};

template<typename KernelFunc, typename... Args>
SearchResult guided_search(
    KernelFunc kernel,
    const KernelFeatures& features,
    Args... args
) {
    SearchResult result;
    
    Category cat = classify_kernel(features);
    std::vector<int> candidates = get_search_range(cat);
    
    DeviceSpecs device = {
        features.sm_count,
        features.max_t_sm,
        features.mem_bw
    };
    
    //test each candidate
    std::vector<BenchmarkResult> val_res;
    
    for (int threads : candidates) {
        BenchmarkResult bench;
        if (features.shmem_b > 0) {
            bench = benchmark_kernel_with_smem(
                kernel, threads,
                features.shmem_b,
                features.prob_sz,
                5, 10,
                args...
            );
        } else {
            bench = benchmark_kernel(
                kernel, threads,
                features.prob_sz,
                5, 10,
                args...
            );
        }
        
        val_res.push_back(bench);
    }
    
    //best configuration
    if (val_res.empty()) {
        //default
        result.best_thr = 256;
        result.num_blocks = (features.prob_sz + 255) / 256;
        result.best_ms = -1.0f;
        result.confidence = "FALLBACK";
        return result;
    }
    
    auto best = std::min_element(val_res.begin(), val_res.end(),
        [](const BenchmarkResult& a, const BenchmarkResult& b){
            return a.med_ms < b.med_ms;
        });
    
    result.best_thr = best->tpb;
    result.num_blocks = best->num_blocks;
    result.best_ms = best->med_ms;
    result.all_res = val_res;
    
    //confidence
    if (val_res.size() >= 2) {
        std::vector<float> times;
        for (auto& r : val_res) {
            times.push_back(r.med_ms);
        }
        std::sort(times.begin(), times.end());
        
        float gap = (times[1] - times[0]) / times[0];
        
        if (gap > 0.2f) {
            result.confidence = "HIGH";
        } else if (gap > 0.1f) {
            result.confidence = "MEDIUM";
        } else {
            result.confidence = "LOW";
        }
    } else {
        result.confidence = "SINGLE";
    }
    
    return result;
}

} 

#endif // GUIDED_SEARCH_CU
