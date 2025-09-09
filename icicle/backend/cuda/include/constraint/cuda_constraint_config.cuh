#pragma once

#include <cuda_runtime.h>
#include <cuda.h>

namespace constraint {

// Constraint evaluation configuration
struct ConstraintConfig {
    // Basic parameters
    int device_id = 0;
    cudaStream_t stream = nullptr;
    bool is_async = false;
    
    // Performance tuning
    int num_threads_per_block = 256;
    int num_blocks = 0;
    
    // Debug options
    bool enable_profiling = false;
    bool check_results = false;
};

// Constraint evaluation result
struct ConstraintResult {
    bool success = false;
    cudaError_t cuda_error = cudaSuccess;
    float execution_time_ms = 0.0f;
    size_t memory_used_bytes = 0;
};

} // namespace constraint
