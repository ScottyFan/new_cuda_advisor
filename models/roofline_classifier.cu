// roofline_classifier.cu
// Categorize kernels and suggest search ranges

#ifndef ROOFLINE_CLASSIFIER_CU
#define ROOFLINE_CLASSIFIER_CU
#include <vector>

namespace gridadvisor {

// Forward declaration
struct KernelFeatures;

enum Category {
    MEMORY_BOUND,
    COMPUTE_BOUND,
    REGISTER_LIMITED,
    SHARED_MEM_HEAVY,
    BALANCED
};

Category classify_kernel(const KernelFeatures& f) {
    // Rule 1: Check registers first (most important)
    if (f.registers_per_thread < 16) {
        // Very low registers → memory-bound, prefers smaller blocks
        return MEMORY_BOUND;
    }
    
    if (f.registers_per_thread > 40) {
        // High registers → register-limited
        return REGISTER_LIMITED;
    }
    
    // Rule 2: Shared memory
    if (f.shared_memory_bytes > 16384) {
        return SHARED_MEM_HEAVY;
    }
    
    // Rule 3: Arithmetic intensity (secondary)
    if (f.arithmetic_intensity < 0.3f) {
        return MEMORY_BOUND;
    }
    
    if (f.arithmetic_intensity > 2.0f) {
        return COMPUTE_BOUND;
    }
    
    return BALANCED;
}

std::vector<int> get_search_range(Category cat) {
    switch(cat) {
        case MEMORY_BOUND:
            return {32, 64, 128, 256, 512};  // Wider range
        
        case COMPUTE_BOUND:
            return {64, 128, 256, 512};  // Add 64
        
        case REGISTER_LIMITED:
            return {32, 64, 128, 256};  // Add 256
        
        case SHARED_MEM_HEAVY:
            return {32, 64, 128, 256};  // Add 32
        
        case BALANCED:
            return {32, 64, 128, 256, 512};  // Much wider
        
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

} // namespace gridadvisor

#endif // ROOFLINE_CLASSIFIER_CU
