// roofline_classifier.cu
// Categorize kernels and suggest search ranges

#ifndef ROOFLINE_CLASSIFIER_CU
#define ROOFLINE_CLASSIFIER_CU
#include <vector>

namespace gridadvisor {

struct KernelFeatures;

enum Category {
    MEMORY_BOUND,
    COMPUTE_BOUND,
    REGISTER_LIMITED,
    SHARED_MEM_HEAVY,
    BALANCED
};

Category classify_kernel(const KernelFeatures& f) {
    //rule 1: register
    if (f.regs_thr < 16) {
        return MEMORY_BOUND;
    }
    
    if (f.regs_thr > 40) {
        return REGISTER_LIMITED;
    }
    
    //rule 2: shared memory
    if (f.shmem_b > 16384) {
        return SHARED_MEM_HEAVY;
    }
    
    //rule 3: AI
    if (f.ai < 0.3f) {
        return MEMORY_BOUND;
    }
    
    if (f.ai > 2.0f) {
        return COMPUTE_BOUND;
    }
    
    return BALANCED;
}

std::vector<int> get_search_range(Category cat) {
    switch(cat) {
        case MEMORY_BOUND:
            return {32, 64, 128, 256, 512, 1024};
        
        case COMPUTE_BOUND:
            return {64, 128, 256, 512};  
        
        case REGISTER_LIMITED:
            return {32, 64, 128, 256};  
        
        case SHARED_MEM_HEAVY:
            return {32, 64, 128, 256};  
        
        case BALANCED:
            return {32, 64, 128, 256, 512, 1024};
        
        default:
            return {256};
    }
}

const char* category_name(Category cat) {
    switch(cat) {
        case MEMORY_BOUND: return "Memory-bound";
        case COMPUTE_BOUND: return "Compute-bound";
        case REGISTER_LIMITED: return "Register-limited";
        case SHARED_MEM_HEAVY: return "Shared-memory-heavy";
        case BALANCED: return "Balanced";
        default: return "Unknown";
    }
}

}

#endif // ROOFLINE_CLASSIFIER_CU
