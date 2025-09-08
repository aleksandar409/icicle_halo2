#pragma once

#include <cuda_runtime.h>
#include <cuda.h>

namespace msm {

// MSM configuration parameters
struct MSMConfig {
    // Basic parameters
    int device_id = 0;
    cudaStream_t stream = nullptr;
    bool is_async = false;
    
    // MSM specific parameters
    int c = 0;  // Bucket size parameter
    int num_threads = 256;
    int num_blocks = 0;
    
    // Memory management
    bool precompute_bases = false;
    size_t max_memory_usage = 0;  // 0 means no limit
    
    // Performance tuning
    bool use_bucket_method = true;
    bool use_pippenger = false;
    int bucket_size = 16;
    
    // Debug options
    bool enable_profiling = false;
    bool check_results = false;
};

// MSM result structure
struct MSMResult {
    bool success = false;
    cudaError_t cuda_error = cudaSuccess;
    float execution_time_ms = 0.0f;
    size_t memory_used_bytes = 0;
    int num_buckets_used = 0;
};

// Bucket structure for MSM
template<typename Point>
struct MSMBucket {
    Point sum;
    int count;
    
    __device__ __forceinline__ MSMBucket() : count(0) {
        sum = Point::zero();
    }
    
    __device__ __forceinline__ void add(const Point& point) {
        sum = sum + point;
        count++;
    }
    
    __device__ __forceinline__ void clear() {
        sum = Point::zero();
        count = 0;
    }
};

// MSM kernel parameters
struct MSMKernelParams {
    int num_points;
    int num_scalars;
    int c;
    int num_buckets;
    int num_threads_per_block;
    int num_blocks;
    int shared_memory_size;
};

// Utility functions
__host__ __device__ __forceinline__ int get_optimal_c(int msm_size) {
    if (msm_size <= 1) return 1;
    if (msm_size <= 4) return 2;
    if (msm_size <= 16) return 3;
    if (msm_size <= 64) return 4;
    if (msm_size <= 256) return 5;
    if (msm_size <= 1024) return 6;
    if (msm_size <= 4096) return 7;
    if (msm_size <= 16384) return 8;
    if (msm_size <= 65536) return 9;
    if (msm_size <= 262144) return 10;
    if (msm_size <= 1048576) return 11;
    if (msm_size <= 4194304) return 12;
    return 13;  // For very large MSMs
}

__host__ __device__ __forceinline__ int get_num_buckets(int c) {
    return 1 << c;
}

__host__ __device__ __forceinline__ int get_bucket_index(int scalar_bits, int c, int bit_offset) {
    int bucket_bits = scalar_bits >> bit_offset;
    return bucket_bits & ((1 << c) - 1);
}

// Memory management utilities
__host__ __forceinline__ size_t estimate_memory_usage(int num_points, int c) {
    size_t bucket_memory = get_num_buckets(c) * sizeof(MSMBucket<void*>);
    size_t point_memory = num_points * sizeof(void*);
    size_t scalar_memory = num_points * sizeof(void*);
    return bucket_memory + point_memory + scalar_memory;
}

// Performance monitoring
struct MSMPerformanceMetrics {
    float kernel_time_ms = 0.0f;
    float memory_copy_time_ms = 0.0f;
    float total_time_ms = 0.0f;
    size_t memory_allocated_bytes = 0;
    size_t memory_used_bytes = 0;
    int num_kernel_launches = 0;
    float gpu_utilization = 0.0f;
};

} // namespace msm
