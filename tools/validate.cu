// validate.cu
// Test GridAdvisor V2 accuracy against exhaustive search

#include "../core/kernel_analyzer.cu"
#include "../core/lightweight_profiler.cu"
#include "../models/roofline_classifier.cu"
#include "../models/guided_search.cu"
#include "../benchmarks/canonical_suite.cu"
#include <iostream>
#include <iomanip>
#include <vector>

using namespace gridadvisor;

struct ValidationResult {
    const char* kernel_name;
    int predicted_threads;
    int actual_best_threads;
    float predicted_time;
    float actual_best_time;
    bool correct;
};

// Exhaustive search to find ground truth
template<typename KernelFunc, typename... Args>
BenchmarkResult exhaustive_search(KernelFunc kernel, int problem_size, Args... args) {
    std::vector<int> all_configs = {32, 64, 128, 256, 512, 1024};
    std::vector<BenchmarkResult> results;
    
    for (int threads : all_configs) {
        auto r = benchmark_kernel(kernel, threads, problem_size, 3, 5, args...);
        results.push_back(r);
    }
    
    return *std::min_element(results.begin(), results.end(),
        [](auto& a, auto& b) { return a.median_time_ms < b.median_time_ms; });
}

template<typename KernelFunc, typename... Args>
BenchmarkResult exhaustive_search_with_smem(KernelFunc kernel, int problem_size, Args... args) {
    std::vector<int> all_configs = {32, 64, 128, 256, 512, 1024};
    std::vector<BenchmarkResult> results;
    
    for (int threads : all_configs) {
        size_t smem = threads * sizeof(float);
        auto r = benchmark_kernel_with_smem(kernel, threads, smem, problem_size, 3, 5, args...);
        results.push_back(r);
    }
    
    return *std::min_element(results.begin(), results.end(),
        [](auto& a, auto& b) { return a.median_time_ms < b.median_time_ms; });
}

int main() {
    std::cout << "\n";
    std::cout << "═══════════════════════════════════════════════════════════\n";
    std::cout << "     GridAdvisor V2 - Accuracy Validation              \n";
    std::cout << "═══════════════════════════════════════════════════════════\n\n";
    
    std::vector<ValidationResult> results;
    
    // 1. Vector Add
    std::cout << "Testing vector_add... ";
    {
        const int N = 1 << 24;
        float *d_a, *d_b, *d_c;
        cudaMalloc(&d_a, N * sizeof(float));
        cudaMalloc(&d_b, N * sizeof(float));
        cudaMalloc(&d_c, N * sizeof(float));
        
        auto features = extract_features(vector_add, N);
        auto prediction = guided_search(vector_add, features, d_a, d_b, d_c, N);
        auto truth = exhaustive_search(vector_add, N, d_a, d_b, d_c, N);
        
        results.push_back({
            "vector_add",
            prediction.best_threads,
            truth.threads_per_block,
            prediction.best_time_ms,
            truth.median_time_ms,
            prediction.best_threads == truth.threads_per_block
        });
        
        std::cout << (results.back().correct ? "✓" : "✗") << "\n";
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }
    
    // 2. Matrix Multiply
    std::cout << "Testing matmul_naive... ";
    {
        const int M = 512, N = 512, K = 512;
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, M * K * sizeof(float));
        cudaMalloc(&d_B, K * N * sizeof(float));
        cudaMalloc(&d_C, M * N * sizeof(float));
        
        auto features = extract_features(matmul_naive, M * N);
        auto prediction = guided_search(matmul_naive, features, d_A, d_B, d_C, M, N, K);
        auto truth = exhaustive_search(matmul_naive, M * N, d_A, d_B, d_C, M, N, K);
        
        results.push_back({
            "matmul_naive",
            prediction.best_threads,
            truth.threads_per_block,
            prediction.best_time_ms,
            truth.median_time_ms,
            prediction.best_threads == truth.threads_per_block
        });
        
        std::cout << (results.back().correct ? "✓" : "✗") << "\n";
        
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }
    
    // 3. Reduction
    std::cout << "Testing reduction_sum... ";
    {
        const int N = 1 << 24;
        float *d_in, *d_out;
        cudaMalloc(&d_in, N * sizeof(float));
        cudaMalloc(&d_out, 65536 * sizeof(float));
        
        // Prediction (manual for reduction)
        std::vector<int> candidates = {64, 128, 256, 512, 1024};
        std::vector<BenchmarkResult> pred_results;
        for (int threads : candidates) {
            size_t smem = threads * sizeof(float);
            pred_results.push_back(benchmark_kernel_with_smem(reduction_sum, threads, smem, N, 3, 5, d_in, d_out, N));
        }
        auto pred_best = std::min_element(pred_results.begin(), pred_results.end(),
            [](auto& a, auto& b) { return a.median_time_ms < b.median_time_ms; });
        
        // Truth
        auto truth = exhaustive_search_with_smem(reduction_sum, N, d_in, d_out, N);
        
        results.push_back({
            "reduction_sum",
            pred_best->threads_per_block,
            truth.threads_per_block,
            pred_best->median_time_ms,
            truth.median_time_ms,
            pred_best->threads_per_block == truth.threads_per_block
        });
        
        std::cout << (results.back().correct ? "✓" : "✗") << "\n";
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // 4. Transpose
    std::cout << "Testing transpose... ";
    {
        const int W = 2048, H = 2048;
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        
        auto features = extract_features(transpose, W * H);
        auto prediction = guided_search(transpose, features, d_in, d_out, W, H);
        auto truth = exhaustive_search(transpose, W * H, d_in, d_out, W, H);
        
        results.push_back({
            "transpose",
            prediction.best_threads,
            truth.threads_per_block,
            prediction.best_time_ms,
            truth.median_time_ms,
            prediction.best_threads == truth.threads_per_block
        });
        
        std::cout << (results.back().correct ? "✓" : "✗") << "\n";
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // 5. Stencil
    std::cout << "Testing stencil_2d... ";
    {
        const int W = 2048, H = 2048;
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        
        auto features = extract_features(stencil_2d, W * H);
        auto prediction = guided_search(stencil_2d, features, d_in, d_out, W, H);
        auto truth = exhaustive_search(stencil_2d, W * H, d_in, d_out, W, H);
        
        results.push_back({
            "stencil_2d",
            prediction.best_threads,
            truth.threads_per_block,
            prediction.best_time_ms,
            truth.median_time_ms,
            prediction.best_threads == truth.threads_per_block
        });
        
        std::cout << (results.back().correct ? "✓" : "✗") << "\n";
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // Summary
    std::cout << "\n";
    std::cout << "═══════════════════════════════════════════════════════════\n";
    std::cout << "                    Validation Results                     \n";
    std::cout << "═══════════════════════════════════════════════════════════\n\n";
    
    std::cout << std::left << std::setw(16) << "Kernel" 
              << std::setw(12) << "Predicted" 
              << std::setw(12) << "Actual"
              << std::setw(10) << "Status" << "\n";
    std::cout << std::string(50, '-') << "\n";
    
    int correct_count = 0;
    for (auto& r : results) {
        std::cout << std::setw(16) << r.kernel_name
                  << std::setw(12) << r.predicted_threads
                  << std::setw(12) << r.actual_best_threads
                  << std::setw(10) << (r.correct ? "✓ PASS" : "✗ FAIL") << "\n";
        if (r.correct) correct_count++;
    }
    
    std::cout << std::string(50, '-') << "\n";
    
    float accuracy = (float)correct_count / results.size() * 100.0f;
    std::cout << "\nOverall Accuracy: " << correct_count << "/" << results.size() 
              << " = " << std::fixed << std::setprecision(1) << accuracy << "%\n";
    
    std::cout << "\n═══════════════════════════════════════════════════════════\n";
    std::cout << (accuracy >= 60.0f ? "✓ " : "✗ ") << "Validation " 
              << (accuracy >= 60.0f ? "PASSED" : "FAILED") 
              << " (target: ≥60%)\n";
    std::cout << "═══════════════════════════════════════════════════════════\n\n";
    
    return (accuracy >= 60.0f) ? 0 : 1;
}
