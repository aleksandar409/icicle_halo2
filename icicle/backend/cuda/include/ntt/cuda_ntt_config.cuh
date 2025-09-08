#pragma once

#include <cuda_runtime.h>
#include <cuda.h>

namespace ntt {

// NTT direction enumeration
enum class NTTDir {
    kForward = 0,
    kInverse = 1
};

// NTT configuration structure
struct NTTConfig {
    // Basic parameters
    int device_id = 0;
    cudaStream_t stream = nullptr;
    bool is_async = false;
    
    // NTT specific parameters
    int log_n = 0;  // log2 of the size
    int n = 0;      // actual size (2^log_n)
    bool inverse = false;
    
    // Memory management
    size_t max_memory_usage = 0;  // 0 means no limit
    bool use_shared_memory = true;
    int shared_memory_size = 0;
    
    // Performance tuning
    bool use_mixed_radix = true;
    bool use_parallel_butterfly = true;
    int num_threads_per_block = 256;
    int num_blocks = 0;
    
    // Debug options
    bool enable_profiling = false;
    bool check_results = false;
    bool verbose = false;
};

// NTT result structure
struct NTTResult {
    bool success = false;
    cudaError_t cuda_error = cudaSuccess;
    float execution_time_ms = 0.0f;
    size_t memory_used_bytes = 0;
    int num_kernel_launches = 0;
};

// Butterfly operation configuration
struct ButterflyConfig {
    int stage;
    int stride;
    int num_butterflies;
    int num_threads_per_block;
    int num_blocks;
    int shared_memory_size;
};

// Mixed radix configuration
struct MixedRadixConfig {
    int* radix_factors;
    int num_factors;
    int* stage_sizes;
    int* stage_strides;
    int total_stages;
};

// NTT kernel parameters
struct NTTKernelParams {
    int n;
    int log_n;
    int stage;
    int stride;
    int num_butterflies;
    int num_threads_per_block;
    int num_blocks;
    int shared_memory_size;
    bool inverse;
};

// Utility functions
__host__ __device__ __forceinline__ int get_optimal_threads_per_block(int n) {
    if (n <= 256) return 256;
    if (n <= 512) return 512;
    if (n <= 1024) return 1024;
    return 1024;  // Maximum threads per block
}

__host__ __device__ __forceinline__ int get_optimal_blocks(int n, int threads_per_block) {
    return (n + threads_per_block - 1) / threads_per_block;
}

__host__ __device__ __forceinline__ int get_shared_memory_size(int n, int threads_per_block) {
    // Estimate shared memory needed for butterfly operations
    int elements_per_thread = (n + threads_per_block - 1) / threads_per_block;
    return elements_per_thread * sizeof(void*);  // Replace with actual type
}

// Memory management utilities
__host__ __forceinline__ size_t estimate_memory_usage(int n) {
    size_t data_memory = n * sizeof(void*);  // Replace with actual type
    size_t twiddle_memory = n * sizeof(void*);  // Replace with actual type
    size_t shared_memory = get_shared_memory_size(n, get_optimal_threads_per_block(n));
    return data_memory + twiddle_memory + shared_memory;
}

// Performance monitoring
struct NTTPerformanceMetrics {
    float kernel_time_ms = 0.0f;
    float memory_copy_time_ms = 0.0f;
    float total_time_ms = 0.0f;
    size_t memory_allocated_bytes = 0;
    size_t memory_used_bytes = 0;
    int num_kernel_launches = 0;
    float gpu_utilization = 0.0f;
    int num_butterfly_operations = 0;
    float butterfly_time_ms = 0.0f;
};

// Twiddle factor management
struct TwiddleFactors {
    void* forward_factors;
    void* inverse_factors;
    int n;
    bool is_allocated;
    
    __host__ __forceinline__ TwiddleFactors() : forward_factors(nullptr), inverse_factors(nullptr), n(0), is_allocated(false) {}
    
    __host__ __forceinline__ ~TwiddleFactors() {
        if (is_allocated) {
            if (forward_factors) cudaFree(forward_factors);
            if (inverse_factors) cudaFree(inverse_factors);
        }
    }
};

// Domain management for Halo2
struct NTTDomain {
    int log_n;
    int n;
    void* omega;        // Root of unity
    void* omega_inv;    // Inverse root of unity
    void* n_inv;        // 1/n
    TwiddleFactors twiddles;
    bool is_initialized;
    
    __host__ __forceinline__ NTTDomain() : log_n(0), n(0), omega(nullptr), omega_inv(nullptr), n_inv(nullptr), is_initialized(false) {}
    
    __host__ __forceinline__ ~NTTDomain() {
        if (is_initialized) {
            if (omega) cudaFree(omega);
            if (omega_inv) cudaFree(omega_inv);
            if (n_inv) cudaFree(n_inv);
        }
    }
};

} // namespace ntt
