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
    int best_threads;
    int num_blocks;
    float best_time_ms;
    std::string confidence;
    std::vector<BenchmarkResult> all_results;
};

// Main guided search function
template<typename KernelFunc, typename... Args>
SearchResult guided_search(
    KernelFunc kernel,
    const KernelFeatures& features,
    Args... args
) {
    SearchResult result;
    
    // Step 1: Classify kernel
    Category cat = classify_kernel(features);
    std::vector<int> candidates = get_search_range(cat);
    
    // Step 2: Get device specs for occupancy check
    DeviceSpecs device = {
        features.sm_count,
        features.max_threads_per_sm,
        features.memory_bandwidth_gb_s
    };
    
    // Step 3: Test each candidate
    std::vector<BenchmarkResult> valid_results;
    
    for (int threads : candidates) {
        // Check occupancy first
        int occ = calculate_occupancy(
            threads,
            features.registers_per_thread,
            features.shared_memory_bytes,
            device
        );
        
        // Skip if occupancy too low
        if (occ < 25) continue;
        
        // Benchmark this configuration
        BenchmarkResult bench;
        if (features.shared_memory_bytes > 0) {
            bench = benchmark_kernel_with_smem(
                kernel, threads,
                features.shared_memory_bytes,
                features.problem_size,
                3, 5,  // warmup, timing runs
                args...
            );
        } else {
            bench = benchmark_kernel(
                kernel, threads,
                features.problem_size,
                3, 5,
                args...
            );
        }
        
        valid_results.push_back(bench);
    }
    
    // Step 4: Find best configuration
    if (valid_results.empty()) {
        // Fallback: no valid configs, use safe default
        result.best_threads = 256;
        result.num_blocks = (features.problem_size + 255) / 256;
        result.best_time_ms = -1.0f;
        result.confidence = "FALLBACK";
        return result;
    }
    
    // Find best, with tie-breaking for similar times (within 5%)
    auto best = valid_results.begin();
    float best_time = best->median_time_ms;
    
    for (auto it = valid_results.begin(); it != valid_results.end(); ++it) {
        float time_diff = std::abs(it->median_time_ms - best_time) / best_time;
        
        if (time_diff < 0.05f) {
            // Within 5% - prefer middle thread count for stability
            if (std::abs(it->threads_per_block - 256) < std::abs(best->threads_per_block - 256)) {
                best = it;
                best_time = it->median_time_ms;
            }
        } else if (it->median_time_ms < best_time) {
            best = it;
            best_time = it->median_time_ms;
        }
    }
    
    result.best_threads = best->threads_per_block;
    result.num_blocks = best->num_blocks;
    result.best_time_ms = best->median_time_ms;
    result.all_results = valid_results;
    
    // Step 5: Calculate confidence
    if (valid_results.size() >= 2) {
        std::vector<float> times;
        for (auto& r : valid_results) {
            times.push_back(r.median_time_ms);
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

} // namespace gridadvisor

#endif // GUIDED_SEARCH_CU
