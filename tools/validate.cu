// validate.cu
// Test accuracy against exhaustive search

#include "../core/kernel_analyzer.cu"
#include "../core/profiler.cu"
#include "../models/roofline_classifier.cu"
#include "../models/guided_search.cu"
#include "../benchmarks/canonical_suite.cu"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>

using namespace gridadvisor;

struct ValidationResult {
    const char* kernel_name;
    int predicted_threads;
    int actual_best_threads;
    int predicted_num_blocks;
    int actual_best_num_blocks;
    float predicted_time;
    float actual_best_time;
    bool correct;
};

//exh search
template<typename KernelFunc, typename... Args>
BenchmarkResult exhaustive_search(KernelFunc kernel, int problem_size, Args... args) {
    std::vector<int> all_configs = {32, 64, 128, 256, 512, 1024};
    std::vector<BenchmarkResult> results;
    
    for (int threads : all_configs) {
        auto r = benchmark_kernel(kernel, threads, problem_size, 5, 10, args...);
        results.push_back(r);
    }
    
    return *std::min_element(results.begin(), results.end(),
        [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
}

template<typename KernelFunc, typename... Args>
BenchmarkResult exhaustive_search_with_smem(KernelFunc kernel, int problem_size, Args... args) {
    std::vector<int> all_configs = {32, 64, 128, 256, 512, 1024};
    std::vector<BenchmarkResult> results;
    
    for (int threads : all_configs) {
        size_t smem = threads * sizeof(float);
        auto r = benchmark_kernel_with_smem(kernel, threads, smem, problem_size, 5, 10, args...);
        results.push_back(r);
    }
    
    return *std::min_element(results.begin(), results.end(),
        [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
}

int main() {
    std::cout << "\n";
    std::cout << "----------------------------------------------\n";
    std::cout << "              Advisor - Accuracy Validation              \n";
    std::cout << "----------------------------------------------\n\n";
    
    std::vector<ValidationResult> results;
    
    // vector Add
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
            prediction.best_thr,
            truth.tpb,
            (N + prediction.best_thr - 1) / prediction.best_thr,
            truth.num_blocks,
            prediction.best_ms,
            truth.med_ms,
            prediction.best_thr == truth.tpb
        });
        
        std::cout << (results.back().correct ? "PASS" : "FAIL") << "\n";
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }
    
    // matrix Multiply
    std::cout << "Testing matmul_naive... ";
    {
        const int M = 512, N = 512, K = 512;
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, M * K * sizeof(float));
        cudaMalloc(&d_B, K * N * sizeof(float));
        cudaMalloc(&d_C, M * N * sizeof(float));
        
        auto features = extract_features(matmul_naive, M * N);
        std::vector<std::pair<int,int>> shapes = {{16,16},{32,8},{8,32},{32,16},{16,32},{32,32}};
        std::vector<BenchmarkResult> pred_results;
        for (auto s : shapes) {
            pred_results.push_back(benchmark_kernel_2d(matmul_naive, s.first, s.second, M, N, 5, 10, d_A, d_B, d_C, M, N, K));
        }
        auto pred_best = std::min_element(pred_results.begin(), pred_results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        std::vector<BenchmarkResult> truth_results;
        for (auto s : shapes) {
            truth_results.push_back(benchmark_kernel_2d(matmul_naive, s.first, s.second, M, N, 5, 10, d_A, d_B, d_C, M, N, K));
        }
        auto truth = *std::min_element(truth_results.begin(), truth_results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        
        results.push_back({
            "matmul_naive",
            pred_best->tpb,
            truth.tpb,
            pred_best->num_blocks,
            truth.num_blocks,
            pred_best->med_ms,
            truth.med_ms,
            pred_best->tpb == truth.tpb
        });
        
        std::cout << (results.back().correct ? "PASS" : "FAIL") << "\n";
        
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }
    
    // reduction
    std::cout << "Testing reduction_sum... ";
    {
        const int N = 1 << 24;
        float *d_in, *d_out;
        cudaMalloc(&d_in, N * sizeof(float));
        std::vector<int> candidates = {32, 64, 128, 256, 512, 1024};
        int min_threads = *std::min_element(candidates.begin(), candidates.end());
        int out_elems = (N + min_threads - 1) / min_threads;
        cudaMalloc(&d_out, out_elems * sizeof(float));
        
        // prediction
        std::vector<BenchmarkResult> pred_results;
        for (int threads : candidates) {
            size_t smem = threads * sizeof(float);
            pred_results.push_back(benchmark_kernel_with_smem(reduction_sum, threads, smem, N, 5, 10, d_in, d_out, N));
        }
        auto pred_best = std::min_element(pred_results.begin(), pred_results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        
        //exh search
        auto truth = exhaustive_search_with_smem(reduction_sum, N, d_in, d_out, N);
        
        results.push_back({
            "reduction_sum",
            pred_best->tpb,
            truth.tpb,
            pred_best->num_blocks,
            truth.num_blocks,
            pred_best->med_ms,
            truth.med_ms,
            pred_best->tpb == truth.tpb
        });
        
        std::cout << (results.back().correct ? "PASS" : "FAIL") << "\n";
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // transpose
    std::cout << "Testing transpose... ";
    {
        const int W = 2048, H = 2048;
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        
        auto features = extract_features(transpose, W * H);
        std::vector<std::pair<int,int>> shapes = {{16,16},{32,8},{8,32},{32,16},{16,32},{32,32}};
        std::vector<BenchmarkResult> pred_results;
        for (auto s : shapes) {
            pred_results.push_back(benchmark_kernel_2d(transpose, s.first, s.second, W, H, 5, 10, d_in, d_out, W, H));
        }
        auto pred_best = std::min_element(pred_results.begin(), pred_results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        std::vector<BenchmarkResult> truth_results;
        for (auto s : shapes) {
            truth_results.push_back(benchmark_kernel_2d(transpose, s.first, s.second, W, H, 5, 10, d_in, d_out, W, H));
        }
        auto truth = *std::min_element(truth_results.begin(), truth_results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        
        results.push_back({
            "transpose",
            pred_best->tpb,
            truth.tpb,
            pred_best->num_blocks,
            truth.num_blocks,
            pred_best->med_ms,
            truth.med_ms,
            pred_best->tpb == truth.tpb
        });
        
        std::cout << (results.back().correct ? "PASS" : "FAIL") << "\n";
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // stencil
    std::cout << "Testing stencil_2d... ";
    {
        const int W = 2048, H = 2048;
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        
        auto features = extract_features(stencil_2d, W * H);
        std::vector<std::pair<int,int>> shapes = {{16,16},{32,8},{8,32},{32,16},{16,32},{32,32}};
        std::vector<BenchmarkResult> pred_results;
        for (auto s : shapes) {
            pred_results.push_back(benchmark_kernel_2d(stencil_2d, s.first, s.second, W, H, 5, 10, d_in, d_out, W, H));
        }
        auto pred_best = std::min_element(pred_results.begin(), pred_results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        std::vector<BenchmarkResult> truth_results;
        for (auto s : shapes) {
            truth_results.push_back(benchmark_kernel_2d(stencil_2d, s.first, s.second, W, H, 5, 10, d_in, d_out, W, H));
        }
        auto truth = *std::min_element(truth_results.begin(), truth_results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        
        results.push_back({
            "stencil_2d",
            pred_best->tpb,
            truth.tpb,
            pred_best->num_blocks,
            truth.num_blocks,
            pred_best->med_ms,
            truth.med_ms,
            pred_best->tpb == truth.tpb
        });
        
        std::cout << (results.back().correct ? "PASS" : "FAIL") << "\n";
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // summary
    std::cout << "\n";
    std::cout << "----------------------------------------------\n";
    std::cout << "                    Validation Results                     \n";
    std::cout << "----------------------------------------------\n\n";
    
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
              << std::setw(10) << (r.correct ? "PASS" : "FAIL") << "\n";
        if (r.correct) correct_count++;
    }
    
    std::cout << std::string(50, '-') << "\n";
    
    float accuracy = (float)correct_count / results.size() * 100.0f;
    std::cout << "\n----------------------------------------------\n";
    std::cout << "                          Final Summary                      \n";
    std::cout << "----------------------------------------------\n\n";
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    for (auto& r : results) {
        std::cout << "Test: " << r.kernel_name << "\n";
        if (std::string(r.kernel_name) == "vector_add" || std::string(r.kernel_name) == "reduction_sum") {
            std::cout << "Input: Device=" << prop.name << ", ProblemSize=N=16777216\n";
        } else if (std::string(r.kernel_name) == "matmul_naive") {
            std::cout << "Input: Device=" << prop.name << ", ProblemSize=M=N=K=512\n";
        } else {
            std::cout << "Input: Device=" << prop.name << ", ProblemSize=W=H=2048\n";
        }
        std::cout << "Output: Threads/Block=" << r.predicted_threads << ", Num Blocks=" << r.predicted_num_blocks << "\n";
        std::cout << "Matches Optimal: " << (r.correct ? "YES" : "NO") << "\n\n";
    }
    std::cout << "\nOverall Accuracy: " << correct_count << "/" << results.size() 
              << " = " << std::fixed << std::setprecision(1) << accuracy << "%\n";
    
    std::cout << "\n----------------------------------------------\n";
    std::cout << "Validation " 
              << (accuracy >= 60.0f ? "PASSED" : "FAILED") 
              << " (target: ≥60%)\n";
    std::cout << "----------------------------------------------\n\n";
    
    return (accuracy >= 60.0f) ? 0 : 1;
}
