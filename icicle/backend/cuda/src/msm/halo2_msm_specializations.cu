#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>
#include <chrono>

#include "msm/cuda_msm_config.cuh"
#include "halo2_specializations.h"

namespace halo2_msm {

// Import MSM types from msm namespace
using MSMConfig = msm::MSMConfig;
using MSMResult = msm::MSMResult;

// Specialized Halo2 G1 MSM bucket kernel
__global__ void halo2_g1_msm_bucket_kernel(
    const halo2_specializations::Halo2Fr* scalars,
    const halo2_specializations::Halo2G1Projective* points,
    int num_points,
    int c,
    int num_buckets,
    int bit_offset,
    halo2_specializations::Halo2G1Projective* buckets
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Initialize buckets using Halo2 curve operations
    for (int i = tid; i < num_buckets; i += stride) {
        buckets[i] = halo2_specializations::Halo2CurveOps::g1_zero();
    }
    __syncthreads();
    
    // Accumulate points into buckets using real Halo2 arithmetic
    for (int i = tid; i < num_points; i += stride) {
        halo2_specializations::Halo2Fr scalar = scalars[i];
        halo2_specializations::Halo2G1Projective point = points[i];
        
        // Extract bucket index from scalar
        int bucket_index = (scalar.limbs[0] >> bit_offset) & ((1 << c) - 1);
        
        // Add point to bucket using Halo2 curve operations
        buckets[bucket_index] = halo2_specializations::Halo2CurveOps::g1_add(
            &buckets[bucket_index], &point
        );
    }
}

// Specialized Halo2 G1 MSM accumulation kernel
__global__ void halo2_g1_msm_accumulate_kernel(
    const halo2_specializations::Halo2G1Projective* buckets,
    int num_buckets,
    halo2_specializations::Halo2G1Projective* result
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    halo2_specializations::Halo2G1Projective sum = halo2_specializations::Halo2CurveOps::g1_zero();
    halo2_specializations::Halo2G1Projective running_sum = halo2_specializations::Halo2CurveOps::g1_zero();
    
    // Accumulate buckets in reverse order using Halo2 curve operations
    for (int i = num_buckets - 1; i >= 0; i--) {
        running_sum = halo2_specializations::Halo2CurveOps::g1_add(&running_sum, &buckets[i]);
        sum = running_sum;
    }
    
    if (tid == 0) {
        *result = sum;
    }
}

// Specialized Halo2 G2 MSM bucket kernel
__global__ void halo2_g2_msm_bucket_kernel(
    const halo2_specializations::Halo2Fr* scalars,
    const halo2_specializations::Halo2G2Projective* points,
    int num_points,
    int c,
    int num_buckets,
    int bit_offset,
    halo2_specializations::Halo2G2Projective* buckets
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Initialize buckets using Halo2 curve operations
    for (int i = tid; i < num_buckets; i += stride) {
        buckets[i] = halo2_specializations::Halo2CurveOps::g2_zero();
    }
    __syncthreads();
    
    // Accumulate points into buckets using real Halo2 arithmetic
    for (int i = tid; i < num_points; i += stride) {
        halo2_specializations::Halo2Fr scalar = scalars[i];
        halo2_specializations::Halo2G2Projective point = points[i];
        
        // Extract bucket index from scalar
        int bucket_index = (scalar.limbs[0] >> bit_offset) & ((1 << c) - 1);
        
        // Add point to bucket using Halo2 curve operations
        buckets[bucket_index] = halo2_specializations::Halo2CurveOps::g2_add(
            &buckets[bucket_index], &point
        );
    }
}

// Specialized Halo2 G2 MSM accumulation kernel
__global__ void halo2_g2_msm_accumulate_kernel(
    const halo2_specializations::Halo2G2Projective* buckets,
    int num_buckets,
    halo2_specializations::Halo2G2Projective* result
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    halo2_specializations::Halo2G2Projective sum = halo2_specializations::Halo2CurveOps::g2_zero();
    halo2_specializations::Halo2G2Projective running_sum = halo2_specializations::Halo2CurveOps::g2_zero();
    
    // Accumulate buckets in reverse order using Halo2 curve operations
    for (int i = num_buckets - 1; i >= 0; i--) {
        running_sum = halo2_specializations::Halo2CurveOps::g2_add(&running_sum, &buckets[i]);
        sum = running_sum;
    }
    
    if (tid == 0) {
        *result = sum;
    }
}

// Specialized Halo2 G1 MSM function
MSMResult halo2_g1_msm_cuda(
    const halo2_specializations::Halo2Fr* scalars,
    const halo2_specializations::Halo2G1Projective* points,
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
    
    // Calculate kernel parameters
    int num_threads = config.num_threads;
    int num_blocks = (num_points + num_threads - 1) / num_threads;
    
    // Allocate device memory using Halo2 utilities
    halo2_specializations::Halo2Fr* d_scalars;
    halo2_specializations::Halo2G1Projective* d_points;
    halo2_specializations::Halo2G1Projective* d_buckets;
    halo2_specializations::Halo2G1Projective* d_result;
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_scalars, num_points);
    if (err != cudaSuccess) return result;
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_points, num_points);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        return result;
    }
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_buckets, num_buckets);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        return result;
    }
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_result, 1);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        cudaFree(d_buckets);
        return result;
    }
    
    // Copy input data to device using Halo2 utilities
    err = halo2_specializations::utils::copy_halo2_array_async(
        d_scalars, scalars, num_points, cudaMemcpyHostToDevice, config.stream
    );
    if (err != cudaSuccess) goto cleanup;
    
    err = halo2_specializations::utils::copy_halo2_array_async(
        d_points, points, num_points, cudaMemcpyHostToDevice, config.stream
    );
    if (err != cudaSuccess) goto cleanup;
    
    // Launch specialized Halo2 G1 bucket kernel
    halo2_g1_msm_bucket_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_scalars, d_points, num_points, c, num_buckets, bit_offset, d_buckets
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Launch specialized Halo2 G1 accumulation kernel
    halo2_g1_msm_accumulate_kernel<<<1, 1, 0, config.stream>>>(
        d_buckets, num_buckets, d_result
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    halo2_specializations::Halo2G1Projective result_point;
    err = halo2_specializations::utils::copy_halo2_array_async(
        &result_point, d_result, 1, cudaMemcpyDeviceToHost, config.stream
    );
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

// Specialized Halo2 G2 MSM function
MSMResult halo2_g2_msm_cuda(
    const halo2_specializations::Halo2Fr* scalars,
    const halo2_specializations::Halo2G2Projective* points,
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
    
    // Calculate kernel parameters
    int num_threads = config.num_threads;
    int num_blocks = (num_points + num_threads - 1) / num_threads;
    
    // Allocate device memory using Halo2 utilities
    halo2_specializations::Halo2Fr* d_scalars;
    halo2_specializations::Halo2G2Projective* d_points;
    halo2_specializations::Halo2G2Projective* d_buckets;
    halo2_specializations::Halo2G2Projective* d_result;
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_scalars, num_points);
    if (err != cudaSuccess) return result;
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_points, num_points);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        return result;
    }
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_buckets, num_buckets);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        return result;
    }
    
    err = halo2_specializations::utils::allocate_halo2_array(&d_result, 1);
    if (err != cudaSuccess) {
        cudaFree(d_scalars);
        cudaFree(d_points);
        cudaFree(d_buckets);
        return result;
    }
    
    // Copy input data to device using Halo2 utilities
    err = halo2_specializations::utils::copy_halo2_array_async(
        d_scalars, scalars, num_points, cudaMemcpyHostToDevice, config.stream
    );
    if (err != cudaSuccess) goto cleanup;
    
    err = halo2_specializations::utils::copy_halo2_array_async(
        d_points, points, num_points, cudaMemcpyHostToDevice, config.stream
    );
    if (err != cudaSuccess) goto cleanup;
    
    // Launch specialized Halo2 G2 bucket kernel
    halo2_g2_msm_bucket_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_scalars, d_points, num_points, c, num_buckets, bit_offset, d_buckets
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Launch specialized Halo2 G2 accumulation kernel
    halo2_g2_msm_accumulate_kernel<<<1, 1, 0, config.stream>>>(
        d_buckets, num_buckets, d_result
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    halo2_specializations::Halo2G2Projective result_point;
    err = halo2_specializations::utils::copy_halo2_array_async(
        &result_point, d_result, 1, cudaMemcpyDeviceToHost, config.stream
    );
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

} // namespace halo2_msm

// C interface for Halo2 MSM operations
extern "C" {

int cuda_halo2_g1_msm(
    const void* scalars,
    const void* points,
    int num_points,
    void* result,
    int num_threads,
    cudaStream_t stream
) {
    try {
        // Create MSM configuration
        msm::MSMConfig config;
        config.num_threads = num_threads;
        config.stream = stream;
        config.is_async = (stream != 0);
        
        // Cast pointers to Halo2 types
        const halo2_specializations::Halo2Fr* h_scalars = 
            static_cast<const halo2_specializations::Halo2Fr*>(scalars);
        const halo2_specializations::Halo2G1Projective* h_points = 
            static_cast<const halo2_specializations::Halo2G1Projective*>(points);
        halo2_specializations::Halo2G1Projective* h_result = 
            static_cast<halo2_specializations::Halo2G1Projective*>(result);
        
        // Perform Halo2 G1 MSM
        msm::MSMResult msm_result = halo2_msm::halo2_g1_msm_cuda(
            h_scalars, h_points, num_points, config
        );
        
        return msm_result.success ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int cuda_halo2_g2_msm(
    const void* scalars,
    const void* points,
    int num_points,
    void* result,
    int num_threads,
    cudaStream_t stream
) {
    try {
        // Create MSM configuration
        msm::MSMConfig config;
        config.num_threads = num_threads;
        config.stream = stream;
        config.is_async = (stream != 0);
        
        // Cast pointers to Halo2 types
        const halo2_specializations::Halo2Fr* h_scalars = 
            static_cast<const halo2_specializations::Halo2Fr*>(scalars);
        const halo2_specializations::Halo2G2Projective* h_points = 
            static_cast<const halo2_specializations::Halo2G2Projective*>(points);
        halo2_specializations::Halo2G2Projective* h_result = 
            static_cast<halo2_specializations::Halo2G2Projective*>(result);
        
        // Perform Halo2 G2 MSM
        msm::MSMResult msm_result = halo2_msm::halo2_g2_msm_cuda(
            h_scalars, h_points, num_points, config
        );
        
        return msm_result.success ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

} // extern "C"
