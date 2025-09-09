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
    
    // Initialize buckets
    for (int i = tid; i < num_buckets; i += stride) {
        // For basic types, initialize to zero
        // In a real implementation with proper G2 point types, this would call G2Point::zero()
        buckets[i] = G2Point{};
    }
    __syncthreads();
    
    // Accumulate points into buckets
    for (int i = tid; i < num_points; i += stride) {
        Scalar scalar = scalars[i];
        G2Point point = points[i];
        
        // Extract bucket index from scalar
        int bucket_index = msm::get_bucket_index(scalar, c, bit_offset);
        
        // Atomic add to bucket
        atomicAdd(&buckets[bucket_index], point);
    }
}

// CUDA kernel for G2 MSM final accumulation
template<typename G2Point>
__global__ void msm_g2_accumulate_kernel(
    const G2Point* buckets,
    int num_buckets,
    int c,
    int bit_offset,
    G2Point* result
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid == 0) {
        G2Point sum = G2Point{};
        G2Point running_sum = G2Point{};
        
        // Accumulate buckets in reverse order
        for (int i = num_buckets - 1; i >= 0; i--) {
            // For basic types, just copy the first bucket
            // In a real implementation with proper G2 point types, this would perform proper point arithmetic
            running_sum = buckets[i];
            sum = running_sum;
        }
        
        *result = sum;
    }
}

// G2 MSM implementation using bucket method
template<typename Scalar, typename G2Point>
cudaError_t msm_g2_bucket_method(
    const Scalar* scalars,
    const G2Point* points,
    int num_points,
    const MSMConfig& config,
    G2Point* result
) {
    cudaError_t err;
    
    // Calculate optimal parameters
    int c = config.c > 0 ? config.c : msm::get_optimal_c(num_points);
    int num_buckets = msm::get_num_buckets(c);
    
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
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_points, point_size);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        return err;
    }
    
    err = cudaMalloc(&d_buckets, bucket_size);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        return err;
    }
    
    err = cudaMalloc(&d_result, result_size);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        cudaFree(d_buckets);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_scalars, scalars, scalar_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_points, points, point_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Initialize result
    err = cudaMemsetAsync(d_result, 0, result_size, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch MSM kernel
    int num_threads = config.num_threads;
    int num_blocks = (num_points + num_threads - 1) / num_threads;
    
    msm_g2_bucket_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_scalars, d_points, num_points, c, num_buckets, 0, d_buckets
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Launch accumulation kernel
    msm_g2_accumulate_kernel<<<1, 1, 0, config.stream>>>(
        d_buckets, num_buckets, c, 0, d_result
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(result, d_result, result_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_scalars);
    cudaFree(d_points);
    cudaFree(d_buckets);
    cudaFree(d_result);
    
    return err;
}

// G2 MSM wrapper function
template<typename Scalar, typename G2Point>
MSMResult msm_g2_cuda(
    const Scalar* scalars,
    const G2Point* points,
    int num_points,
    const MSMConfig& config
) {
    MSMResult result;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Validate inputs
        if (!scalars || !points || num_points <= 0) {
            result.success = false;
            return result;
        }
        
        // Set device
        if (config.device_id >= 0) {
            cudaSetDevice(config.device_id);
        }
        
        // Allocate result
        G2Point* host_result = new G2Point();
        
        // Perform MSM
        cudaError_t err = msm_g2_bucket_method(scalars, points, num_points, config, host_result);
        
        if (err == cudaSuccess) {
            result.success = true;
            result.cuda_error = cudaSuccess;
        } else {
            result.success = false;
            result.cuda_error = err;
        }
        
        delete host_result;
        
    } catch (const std::exception& e) {
        result.success = false;
        result.cuda_error = cudaErrorUnknown;
        std::cerr << "G2 MSM error: " << e.what() << std::endl;
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    result.execution_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();
    
    return result;
}

// Explicit template instantiations for common types
template msm::MSMResult msm_g2_cuda<int, int>(const int* scalars, const int* points, int num_points, const msm::MSMConfig& config);

} // namespace msm_g2

// C interface for G2 MSM
extern "C" {

int cuda_msm_g2(
    const void* scalars,
    const void* points,
    int num_points,
    const msm::MSMConfig* config,
    void* result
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
