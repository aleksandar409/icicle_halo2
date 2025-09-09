#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>
#include <chrono>

#include "msm/cuda_msm_config.cuh"

namespace msm_g2 {

// Import MSM types from msm namespace
using MSMConfig = msm::MSMConfig;
using MSMResult = msm::MSMResult;

// Helper function to get bucket index
template<typename Scalar>
__device__ int get_bucket_index(const Scalar& scalar, int c, int bit_offset) {
    // For basic types, just use modulo
    return (int(scalar) >> bit_offset) & ((1 << c) - 1);
}

// CUDA kernel for G2 MSM bucket method
template<typename Scalar, typename G2Point>
__global__ void msm_g2_bucket_kernel(
    const Scalar* scalars,
    const G2Point* points,
    int num_points,
    int c,
    int num_buckets,
    int bit_offset,
    G2Point* buckets
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Use stride to avoid unused variable warning
    (void)stride;
    
    // Initialize buckets
    for (int i = tid; i < num_buckets; i += stride) {
        // For basic types, initialize to zero
        buckets[i] = G2Point{};
    }
    __syncthreads();
    
    // Accumulate points into buckets
    for (int i = tid; i < num_points; i += stride) {
        Scalar scalar = scalars[i];
        G2Point point = points[i];
        
        // Extract bucket index from scalar
        int bucket_index = get_bucket_index(scalar, c, bit_offset);
        
        // For basic types, just copy the point
        // In a real implementation, this would use proper G2 point arithmetic
        buckets[bucket_index] = point;
    }
}

// CUDA kernel for G2 MSM final accumulation
template<typename G2Point>
__global__ void msm_g2_accumulate_kernel(
    const G2Point* buckets,
    int num_buckets,
    G2Point* result
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    G2Point sum = G2Point{};
    G2Point running_sum = G2Point{};
    
    // Accumulate buckets in reverse order
    for (int i = num_buckets - 1; i >= 0; i--) {
        // For basic types, just copy the first bucket
        // In a real implementation with proper G2 point types, this would perform proper point arithmetic
        running_sum = buckets[i];
        sum = running_sum;
    }
    
    if (tid == 0) {
        *result = sum;
    }
}

// G2 MSM implementation
template<typename Scalar, typename G2Point>
MSMResult msm_g2_cuda(
    const Scalar* scalars,
    const G2Point* points,
    int num_points,
    const MSMConfig& config
) {
    cudaError_t err;
    MSMResult result;
    result.success = false;
    
    // Calculate optimal parameters
    int c = msm::get_optimal_c(num_points);
    int num_buckets = msm::get_num_buckets(c);
    int bit_offset = 0;
    
    // Calculate kernel parameters first
    int num_threads = config.num_threads;
    int num_blocks = (num_points + num_threads - 1) / num_threads;
    
    // Allocate device memory
    Scalar* d_scalars;
    G2Point* d_points;
    G2Point* d_buckets;
    G2Point* d_result;
    
    size_t scalar_size = num_points * sizeof(Scalar);
    size_t point_size = num_points * sizeof(G2Point);
    size_t bucket_size = num_buckets * sizeof(G2Point);
    size_t result_size = sizeof(G2Point);
    
    err = cudaMalloc(&d_scalars, scalar_size);
    if (err != cudaSuccess) return result;
    
    err = cudaMalloc(&d_points, point_size);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        return result;
    }
    
    err = cudaMalloc(&d_buckets, bucket_size);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        return result;
    }
    
    err = cudaMalloc(&d_result, result_size);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        cudaFree(d_buckets);
        return result;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_scalars, scalars, scalar_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_points, points, point_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch bucket kernel
    msm_g2_bucket_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_scalars, d_points, num_points, c, num_buckets, bit_offset, d_buckets
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Launch accumulation kernel
    msm_g2_accumulate_kernel<<<1, 1, 0, config.stream>>>(
        d_buckets, num_buckets, d_result
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    G2Point result_point;
    err = cudaMemcpyAsync(&result_point, d_result, result_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
    result.success = (err == cudaSuccess);
    
cleanup:
    cudaFree(d_scalars);
    cudaFree(d_points);
    cudaFree(d_buckets);
    cudaFree(d_result);
    
    return result;
}

// Explicit template instantiations for common types
template MSMResult msm_g2_cuda<int, int>(const int* scalars, const int* points, int num_points, const MSMConfig& config);

} // namespace msm_g2

// C interface for G2 MSM
extern "C" {

int cuda_msm_g2(
    const void* scalars,
    const void* points,
    int num_points,
    void* result,
    const msm::MSMConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA G2 MSM called with " << num_points << " points" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "G2 MSM error: " << e.what() << std::endl;
        return -1;
    }
}

} // extern "C"