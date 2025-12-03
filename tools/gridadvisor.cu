// gridadvisor.cu
// predict grid/block configuration

#include "../core/kernel_analyzer.cu"
#include "../core/profiler.cu"
#include "../models/roofline_classifier.cu"
#include "../models/guided_search.cu"
#include "../benchmarks/canonical_suite.cu"
#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <string>
#include <sstream>
#include <string>

using namespace gridadvisor;

void print_recommendation(const char* kernel_name, const SearchResult& result, Category cat) {
    std::cout << "\n----------------------------------------------\n";
    std::cout << "Advisor  - Recommendation for: " << std::left << std::setw(17) << kernel_name << "\n";
    std::cout << "----------------------------------------------\n";
    std::cout << "\nRecommended Configuration:\n";
    std::cout << "  Threads/Block: " << result.best_thr << "\n";
    std::cout << "  Num Blocks:    " << result.num_blocks << "\n";
    std::cout << "  Best Time:     " << std::fixed << std::setprecision(3) << result.best_ms << " ms\n";
    std::cout << "  Confidence:    " << result.confidence << "\n";
    std::cout << "  Category:      " << category_name(cat) << "\n";
    
    if (!result.all_res.empty()) {
        std::cout << "\nTested Configurations:\n";
        for (auto& r : result.all_res) {
            bool is_best = (r.tpb == result.best_thr);
            std::cout << "  " << std::setw(4) << r.tpb << " threads → " 
                      << std::fixed << std::setprecision(3) << std::setw(8) << r.med_ms << " ms";
            if (is_best) std::cout << " ← BEST";
            std::cout << "\n";
        }
    }
    std::cout << "\n";
}

int main(int argc, char** argv) {
    std::cout << "\n";
    std::cout << "----------------------------------------------\n";
    std::cout << "            Advisor - CUDA Configuration Tool         \n";
    std::cout << "----------------------------------------------\n";
    
    cudaFree(0);
    
    //parse flags and overrides
    std::string kernel_arg; int N_arg=0,M_arg=0,K_arg=0,W_arg=0,H_arg=0;
    std::vector<std::pair<int,int>> shapes_override; std::vector<int> candidates_override;
    for (int i=1;i<argc;++i){ std::string a(argv[i]);
        if (a.rfind("--kernel=",0)==0) kernel_arg=a.substr(9);
        else if (a.rfind("--N=",0)==0) N_arg=std::stoi(a.substr(4));
        else if (a.rfind("--M=",0)==0) M_arg=std::stoi(a.substr(4));
        else if (a.rfind("--K=",0)==0) K_arg=std::stoi(a.substr(4));
        else if (a.rfind("--W=",0)==0) W_arg=std::stoi(a.substr(4));
        else if (a.rfind("--H=",0)==0) H_arg=std::stoi(a.substr(4));
        else if (a.rfind("--shapes=",0)==0){ std::string list=a.substr(9); size_t pos=0; while(pos<list.size()){ size_t comma=list.find(',',pos); std::string tok=list.substr(pos, comma==std::string::npos? std::string::npos: comma-pos); size_t x=tok.find('x'); if(x==std::string::npos) x=tok.find('X'); if(x!=std::string::npos){ int bx=std::stoi(tok.substr(0,x)); int by=std::stoi(tok.substr(x+1)); shapes_override.emplace_back(bx,by);} if(comma==std::string::npos) break; pos=comma+1; } }
        else if (a.rfind("--candidates=",0)==0){ std::string list=a.substr(13); size_t pos=0; while(pos<list.size()){ size_t comma=list.find(',',pos); std::string tok=list.substr(pos, comma==std::string::npos? std::string::npos: comma-pos); if(!tok.empty()) candidates_override.push_back(std::stoi(tok)); if(comma==std::string::npos) break; pos=comma+1; } }
    }


    for (int i=1;i<argc;++i){ std::string a(argv[i]);
        if (a.rfind("--kernel=",0)==0) kernel_arg=a.substr(9);
        else if (a.rfind("--N=",0)==0) N_arg=std::stoi(a.substr(4));
        else if (a.rfind("--M=",0)==0) M_arg=std::stoi(a.substr(4));
        else if (a.rfind("--K=",0)==0) K_arg=std::stoi(a.substr(4));
        else if (a.rfind("--W=",0)==0) W_arg=std::stoi(a.substr(4));
        else if (a.rfind("--H=",0)==0) H_arg=std::stoi(a.substr(4));
        else if (a.rfind("--shapes=",0)==0){ std::string list=a.substr(9); size_t pos=0; while(pos<list.size()){ size_t comma=list.find(',',pos); std::string tok=list.substr(pos, comma==std::string::npos? std::string::npos: comma-pos); size_t x=tok.find('x'); if(x==std::string::npos) x=tok.find('X'); if(x!=std::string::npos){ int bx=std::stoi(tok.substr(0,x)); int by=std::stoi(tok.substr(x+1)); shapes_override.emplace_back(bx,by);} if(comma==std::string::npos) break; pos=comma+1; } }
        else if (a.rfind("--candidates=",0)==0){ std::string list=a.substr(13); size_t pos=0; while(pos<list.size()){ size_t comma=list.find(',',pos); std::string tok=list.substr(pos, comma==std::string::npos? std::string::npos: comma-pos); if(!tok.empty()) candidates_override.push_back(std::stoi(tok)); if(comma==std::string::npos) break; pos=comma+1; } }
    }
    
    // vector Add
    if (kernel_arg.empty() || kernel_arg == "vector_add") {
        int N = (N_arg>0)?N_arg:(1<<24);
        float *d_a, *d_b, *d_c;
        cudaMalloc(&d_a, N * sizeof(float));
        cudaMalloc(&d_b, N * sizeof(float));
        cudaMalloc(&d_c, N * sizeof(float));
        std::cout << "\nInput:\n";
        std::cout << "  N: " << N << "\n";
        auto features = extract_features(vector_add, N);
        auto cat = classify_kernel(features);
        SearchResult result;
        if (candidates_override.empty()) {
            result = guided_search(vector_add, features, d_a, d_b, d_c, N);
        } else {
            std::vector<BenchmarkResult> results;
            for (int threads : candidates_override) {
                results.push_back(benchmark_kernel(vector_add, threads, N, 5, 10, d_a, d_b, d_c, N));
            }
            auto best = std::min_element(results.begin(), results.end(),
                [](auto& a, auto& b){ return a.med_ms < b.med_ms; });
            result.best_thr = best->tpb;
            result.num_blocks = best->num_blocks;
            result.best_ms = best->med_ms;
            result.all_res = results;
            result.confidence = "HIGH";
        }
        {
            DeviceSpecs dev = get_device_specs(0);
            int occ = calculate_occupancy(result.best_thr, features.regs_thr, 0, dev);
            long long bytes = 3LL * N * 4LL;
            double gbps = (result.best_ms > 0.0f) ? (bytes / 1e9) / (result.best_ms / 1000.0) : 0.0;
            std::cout << "Resource Summary:\n";
            std::cout << "  Registers/Thread: " << features.regs_thr << "\n";
            std::cout << "  Static Shared Memory: " << features.shmem_b << "\n";
            std::cout << "  Dynamic Shared Memory: " << 0 << "\n";
            std::cout << "  Estimated Occupancy: " << occ << "\n";
            std::cout << "  Effective Bandwidth: " << std::fixed << std::setprecision(1) << gbps << "\n";
        }
        print_recommendation("vector_add", result, cat);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }
    
    // matrix multiply
    if (kernel_arg.empty() || kernel_arg == "matmul_naive") {
        int M = (M_arg>0?M_arg:512), N = (N_arg>0?N_arg:512), K = (K_arg>0?K_arg:512);
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, M * K * sizeof(float));
        cudaMalloc(&d_B, K * N * sizeof(float));
        cudaMalloc(&d_C, M * N * sizeof(float));
        std::cout << "\nInput:\n";
        std::cout << "  M: " << M << "\n";
        std::cout << "  N: " << N << "\n";
        std::cout << "  K: " << K << "\n";
        
        auto features = extract_features(matmul_naive, M * N);
        auto cat = classify_kernel(features);

        std::vector<std::pair<int,int>> shapes = shapes_override.empty() ? std::vector<std::pair<int,int>>{{16,16},{32,8},{8,32},{32,16},{16,32},{32,32}} : shapes_override;
        if (!shapes.empty()) {
            std::cout << "  Shapes: ";
            for (size_t i=0;i<shapes.size();++i){ std::cout << "(" << shapes[i].first << "x" << shapes[i].second << ")"; if(i+1<shapes.size()) std::cout << ", "; }
            std::cout << "\n";
        }
        std::vector<BenchmarkResult> results;
        for (auto s : shapes) {
            results.push_back(benchmark_kernel_2d(matmul_naive, s.first, s.second, M, N, 5, 10, d_A, d_B, d_C, M, N, K));
        }
        auto best = std::min_element(results.begin(), results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        SearchResult result;
        result.best_thr = best->tpb;
        result.num_blocks = best->num_blocks;
        result.best_ms = best->med_ms;
        result.all_res = results;
        result.confidence = "HIGH";

        {
            DeviceSpecs dev = get_device_specs(0);
            int occ = calculate_occupancy(result.best_thr, features.regs_thr, features.shmem_b, dev);
            long long bytes = 1LL * M * N * (2LL * K + 1LL) * 4LL;
            double gbps = (result.best_ms > 0.0f) ? (bytes / 1e9) / (result.best_ms / 1000.0) : 0.0;
            std::cout << "Resource Summary:\n";
            std::cout << "  Registers/Thread: " << features.regs_thr << "\n";
            std::cout << "  Static Shared Memory: " << features.shmem_b << "\n";
            std::cout << "  Dynamic Shared Memory: " << 0 << "\n";
            std::cout << "  Estimated Occupancy: " << occ << "\n";
            std::cout << "  Effective Bandwidth: " << std::fixed << std::setprecision(1) << gbps << "\n";
        }
        print_recommendation("matmul_naive", result, cat);
        
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }
    
    // reduction
    if (kernel_arg.empty() || kernel_arg == "reduction_sum") {
        int N = (N_arg>0)?N_arg:(1<<24);
        float *d_in, *d_out;
        cudaMalloc(&d_in, N * sizeof(float));
        std::vector<int> candidates = candidates_override.empty() ? std::vector<int>{32,64,128,256,512,1024} : candidates_override;
        int min_threads = *std::min_element(candidates.begin(), candidates.end());
        int out_elems = (N + min_threads - 1) / min_threads;
        cudaMalloc(&d_out, out_elems * sizeof(float));
        std::cout << "\nInput:\n";
        std::cout << "  N: " << N << "\n";
        if (!candidates.empty()) {
            std::cout << "  Candidates: ";
            for (size_t i=0;i<candidates.size();++i){ std::cout << candidates[i]; if(i+1<candidates.size()) std::cout << ", "; }
            std::cout << "\n";
        }
        
        auto features = extract_features(reduction_sum, N);
        auto cat = classify_kernel(features);
        
        std::vector<BenchmarkResult> results;
        
        for (int threads : candidates) {
            size_t smem = threads * sizeof(float);
            auto r = benchmark_kernel_with_smem(reduction_sum, threads, smem, N, 5, 10, d_in, d_out, N);
            results.push_back(r);
        }
        
        auto best = std::min_element(results.begin(), results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        
        SearchResult result;
        result.best_thr = best->tpb;
        result.num_blocks = best->num_blocks;
        result.best_ms = best->med_ms;
        result.all_res = results;
        result.confidence = "HIGH";
        
        {
            DeviceSpecs dev = get_device_specs(0);
            int occ = calculate_occupancy(result.best_thr, features.regs_thr, 0, dev);
            long long bytes = 1LL * N * 4LL + 1LL * result.num_blocks * 4LL;
            long long dyn = 1LL * result.best_thr * 4LL;
            double gbps = (result.best_ms > 0.0f) ? (bytes / 1e9) / (result.best_ms / 1000.0) : 0.0;
            std::cout << "Resource Summary:\n";
            std::cout << "  Registers/Thread: " << features.regs_thr << "\n";
            std::cout << "  Static Shared Memory: " << features.shmem_b << "\n";
            std::cout << "  Dynamic Shared Memory: " << dyn << "\n";
            std::cout << "  Estimated Occupancy: " << occ << "\n";
            std::cout << "  Effective Bandwidth: " << std::fixed << std::setprecision(1) << gbps << "\n";
        }
        print_recommendation("reduction_sum", result, cat);
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // transpose
    if (kernel_arg.empty() || kernel_arg == "transpose") {
        int W = (W_arg>0?W_arg:2048), H = (H_arg>0?H_arg:2048);
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        std::cout << "\nInput:\n";
        std::cout << "  W: " << W << "\n";
        std::cout << "  H: " << H << "\n";
        
        auto features = extract_features(transpose, W * H);
        auto cat = classify_kernel(features);
        std::vector<std::pair<int,int>> shapes = shapes_override.empty() ? std::vector<std::pair<int,int>>{{16,16},{32,8},{8,32},{32,16},{16,32},{32,32}} : shapes_override;
        if (!shapes.empty()) {
            std::cout << "  Shapes: ";
            for (size_t i=0;i<shapes.size();++i){ std::cout << "(" << shapes[i].first << "x" << shapes[i].second << ")"; if(i+1<shapes.size()) std::cout << ", "; }
            std::cout << "\n";
        }
        std::vector<BenchmarkResult> results;
        for (auto s : shapes) {
            results.push_back(benchmark_kernel_2d(transpose, s.first, s.second, W, H, 5, 10, d_in, d_out, W, H));
        }
        auto best = std::min_element(results.begin(), results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        SearchResult result;
        result.best_thr = best->tpb;
        result.num_blocks = best->num_blocks;
        result.best_ms = best->med_ms;
        result.all_res = results;
        result.confidence = "HIGH";
        {
            DeviceSpecs dev = get_device_specs(0);
            int occ = calculate_occupancy(result.best_thr, features.regs_thr, features.shmem_b, dev);
            long long bytes = 2LL * W * H * 4LL;
            double gbps = (result.best_ms > 0.0f) ? (bytes / 1e9) / (result.best_ms / 1000.0) : 0.0;
            std::cout << "Resource Summary:\n";
            std::cout << "  Registers/Thread: " << features.regs_thr << "\n";
            std::cout << "  Static Shared Memory: " << features.shmem_b << "\n";
            std::cout << "  Dynamic Shared Memory: " << 0 << "\n";
            std::cout << "  Estimated Occupancy: " << occ << "\n";
            std::cout << "  Effective Bandwidth: " << std::fixed << std::setprecision(1) << gbps << "\n";
        }
        print_recommendation("transpose", result, cat);
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    // stencil
    if (kernel_arg.empty() || kernel_arg == "stencil_2d") {
        int W = (W_arg>0?W_arg:2048), H = (H_arg>0?H_arg:2048);
        float *d_in, *d_out;
        cudaMalloc(&d_in, W * H * sizeof(float));
        cudaMalloc(&d_out, W * H * sizeof(float));
        std::cout << "\nInput:\n";
        std::cout << "  W: " << W << "\n";
        std::cout << "  H: " << H << "\n";
        
        auto features = extract_features(stencil_2d, W * H);
        auto cat = classify_kernel(features);
        std::vector<std::pair<int,int>> shapes = shapes_override.empty() ? std::vector<std::pair<int,int>>{{16,16},{32,8},{8,32},{32,16},{16,32},{32,32}} : shapes_override;
        if (!shapes.empty()) {
            std::cout << "  Shapes: ";
            for (size_t i=0;i<shapes.size();++i){ std::cout << "(" << shapes[i].first << "x" << shapes[i].second << ")"; if(i+1<shapes.size()) std::cout << ", "; }
            std::cout << "\n";
        }
        std::vector<BenchmarkResult> results;
        for (auto s : shapes) {
            results.push_back(benchmark_kernel_2d(stencil_2d, s.first, s.second, W, H, 5, 10, d_in, d_out, W, H));
        }
        auto best = std::min_element(results.begin(), results.end(),
            [](auto& a, auto& b) { return a.med_ms < b.med_ms; });
        SearchResult result;
        result.best_thr = best->tpb;
        result.num_blocks = best->num_blocks;
        result.best_ms = best->med_ms;
        result.all_res = results;
        result.confidence = "HIGH";
        {
            DeviceSpecs dev = get_device_specs(0);
            int occ = calculate_occupancy(result.best_thr, features.regs_thr, features.shmem_b, dev);
            long long bytes = 10LL * W * H * 4LL;
            double gbps = (result.best_ms > 0.0f) ? (bytes / 1e9) / (result.best_ms / 1000.0) : 0.0;
            std::cout << "Resource Summary:\n";
            std::cout << "  Registers/Thread: " << features.regs_thr << "\n";
            std::cout << "  Static Shared Memory: " << features.shmem_b << "\n";
            std::cout << "  Dynamic Shared Memory: " << 0 << "\n";
            std::cout << "  Estimated Occupancy: " << occ << "\n";
            std::cout << "  Effective Bandwidth: " << std::fixed << std::setprecision(1) << gbps << "\n";
        }
        print_recommendation("stencil_2d", result, cat);
        
        cudaFree(d_in);
        cudaFree(d_out);
    }
    
    std::cout << "----------------------------------------------\n";
    std::cout << "              Advisor predictions complete\n";
    std::cout << "----------------------------------------------\n\n";
    
    return 0;
}
