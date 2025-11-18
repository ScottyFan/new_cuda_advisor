// gridadvisor.cu
// Main tool: predict optimal grid/block configuration

#include "../core/kernel_analyzer.cu"
#include "../core/lightweight_profiler.cu"
#include "../models/roofline_classifier.cu"
#include "../models/guided_search.cu"
#include "../benchmarks/canonical_suite.cu"
#include <iostream>
#include <iomanip>

using namespace gridadvisor;

// Print recommendation
void print_recommendation(const char* kernel_name, const SearchResult& result, Category cat) {
    std::cout << "\n╔══════════════════════════════════════════════════════════╗\n";
    std::cout << "║ GridAdvisor V2 - Recommendation for: " << std::left << std::setw(17) << kernel_name << "║\n";
    std::cout << "╚══════════════════════════════════════════════════════════╝\n";
    std::cout << "\nRecommended Configuration:\n";
    std::cout << "  Threads/Block: " << result.best_threads << "\n";
    std::cout << "  Num Blocks:    " << result.num_blocks << "\n";
    std::cout << "  Best Time:     " << std::fixed << std::setprecision(3) << result.best_time_ms << " ms\n";
    std::cout << "  Confidence:    " << result.confidence << "\n";
    std::cout << "  Category:      " << category_name(cat) << "\n";
    
    if (!result.all_results.empty()) {
        std::cout << "\nTested Configurations:\n";
        for (auto& r : result.all_results) {
            bool is_best = (r.threads_per_block == result.best_threads);
            std::cout << "  " << std::setw(4) << r.threads_per_block << " threads → " 
                      << std::fixed << std::setprecision(3) << std::setw(8) << r.median_time_ms << " ms";
            if (is_best) std::cout << " ← BEST";
            std::cout << "\n";
        }
    }
    std::cout << "\n";
}

int main() {
    std::cout << "\n";
    std::cout << "═══════════════════════════════════════════════════════════\n";
    std::cout << "         GridAdvisor V2 - CUDA Configuration Tool         \n";
    std::cout << "═══════════════════════════════════════════════════════════\n";
    
    // Test all 5 canonical kernels
    
    // 1. Vector Add
    {
        const int N = 1 << 24;
        float *d_a, *d_b, *d_c;
        cudaMalloc(&d_a, N * sizeof(float));
        cudaMalloc(&d_b, N * sizeof(float));
        cudaMalloc(&d_c, N * sizeof(float));
        
        auto features = extract_features(vector_add, N);
        auto cat = classify_kernel(features);
        auto result = guided_search(vector_add, features, d_a, d_b, d_c, N);
        
        print_recommendation("vector_add", result, cat);
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }
    
    // 2. Matrix Multiply
    {
        const int M = 512, N = 512, K = 512;
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, M * K * sizeof(float));
        cudaMalloc(&d_B, K * N * sizeof(float));
        cudaMalloc(&d_C, M * N * sizeof(float));
        
        auto features = extract_features(matmul_naive, M * N);
        auto cat = classify_kernel(features);
        auto result = guided_search(matmul_naive, features, d_A, d_B, d_C, M, N, K);
        
        print_recommendation("matmul_naive", result, cat);
        
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }
    
    // 3. Reduction (needs special handling for shared memory)
    {
        const int N = 1 << 24;
        float *d_in, *d_out;
        cudaMalloc(&d_in, N * sizeof(float));
        cudaMalloc(&d_out, 65536 * sizeof(float));
        
        auto features = extract_features(reduction_sum, N);
        auto cat = classify_kernel(features);
        
        // Manual search for reduction (dynamic shared memory)
        std::vector<int> candidates = {64, 128, 256, 512, 1024};
        std::vector<BenchmarkResult> results;
        
        for (int threads : candidates) {
            size_t smem = threads * sizeof(float);
            auto r = benchmark_kernel_with_smem(reduction_sum, threads, smem, N, 3, 5, d_in, d_out, N);
            results.push_back(r);
        }
        
        auto best = std::min_element(results.begin(), results.end(),
            [](auto& a, auto& b) { return a.median_time_ms < b.median_time_ms; });
        
        SearchResult result;
        result.best_threads = best->threads_per_block;
        result.num_blocks = best->num_blocks;
        result.best_time_ms = best->median_time_ms;
        result.all_results = results;
        result.confidence = "HIGH";
        
        print_recommendation("reduction_sum", result, cat);
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // 4. Transpose
    {
        const int W = 2048, H = 2048;
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        
        auto features = extract_features(transpose, W * H);
        auto cat = classify_kernel(features);
        auto result = guided_search(transpose, features, d_in, d_out, W, H);
        
        print_recommendation("transpose", result, cat);
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // 5. Stencil
    {
        const int W = 2048, H = 2048;
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        
        auto features = extract_features(stencil_2d, W * H);
        auto cat = classify_kernel(features);
        auto result = guided_search(stencil_2d, features, d_in, d_out, W, H);
        
        print_recommendation("stencil_2d", result, cat);
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    std::cout << "═══════════════════════════════════════════════════════════\n";
    std::cout << "✓ GridAdvisor V2 predictions complete\n";
    std::cout << "═══════════════════════════════════════════════════════════\n\n";
    
    return 0;
}
