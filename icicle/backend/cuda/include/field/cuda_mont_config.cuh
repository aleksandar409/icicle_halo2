#pragma once

#include <cuda_runtime.h>
#include <cuda.h>

namespace field_mont {

// Montgomery conversion configuration
struct MontConfig {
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

// Montgomery conversion result
struct MontResult {
    bool success = false;
    cudaError_t cuda_error = cudaSuccess;
    float execution_time_ms = 0.0f;
    size_t memory_used_bytes = 0;
};

} // namespace field_mont
