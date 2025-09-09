#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>
#include <chrono>

#include "ntt/cuda_ntt_config.cuh"
#include "halo2_specializations.h"

namespace halo2_ntt {

// Import NTT types from ntt namespace
using NTTConfig = ntt::NTTConfig;
using NTTResult = ntt::NTTResult;

// Specialized Halo2 field NTT butterfly kernel
__global__ void halo2_field_ntt_butterfly_kernel(
    halo2_specializations::Halo2Fr* data,
    int n,
    int step,
    const halo2_specializations::Halo2Fr* twiddles
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < n / 2; i += stride) {
        int j = i + step;
        int k = i;
        
        // Get twiddle factor
        halo2_specializations::Halo2Fr w = twiddles[i * step];
        
        // Butterfly operation using Halo2 field arithmetic
        halo2_specializations::Halo2Fr temp = data[k];
        data[k] = halo2_specializations::Halo2FieldOps::add(&data[k], &data[j]);
        data[j] = halo2_specializations::Halo2FieldOps::sub(&temp, &data[j]);
        data[j] = halo2_specializations::Halo2FieldOps::mul(&data[j], &w);
    }
}

// Specialized Halo2 field NTT kernel
__global__ void halo2_field_ntt_kernel(
    halo2_specializations::Halo2Fr* data,
    int n,
    const halo2_specializations::Halo2Fr* twiddles,
    bool inverse
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Bit-reverse permutation
    for (int i = tid; i < n; i += stride) {
        int j = 0;
        int temp = i;
        for (int k = 0; k < 32; k++) {
            j = (j << 1) | (temp & 1);
            temp >>= 1;
        }
        j >>= (32 - __clz(n - 1));
        
        if (i < j) {
            // Swap elements
            halo2_specializations::Halo2Fr temp_data = data[i];
            data[i] = data[j];
            data[j] = temp_data;
        }
    }
    __syncthreads();
    
    // NTT computation - simplified version without nested kernel launches
    // In a real implementation, this would be restructured to avoid device kernel launches
    for (int step = 1; step < n; step <<= 1) {
        // Perform butterfly operations directly in this kernel
        for (int i = tid; i < n / 2; i += stride) {
            int j = i + step;
            int k = i;
            
            // Get twiddle factor
            halo2_specializations::Halo2Fr w = twiddles[i * step];
            
            // Butterfly operation using Halo2 field arithmetic
            halo2_specializations::Halo2Fr temp = data[k];
            data[k] = halo2_specializations::Halo2FieldOps::add(&data[k], &data[j]);
            data[j] = halo2_specializations::Halo2FieldOps::sub(&temp, &data[j]);
            data[j] = halo2_specializations::Halo2FieldOps::mul(&data[j], &w);
        }
        __syncthreads();
    }
    
    // Apply inverse scaling if needed
    if (inverse) {
        halo2_specializations::Halo2Fr zero = halo2_specializations::Halo2FieldOps::zero();
        halo2_specializations::Halo2Fr n_inv = halo2_specializations::Halo2FieldOps::inv(
            &zero // Placeholder - would need actual n
        );
        
        for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
            data[i] = halo2_specializations::Halo2FieldOps::mul(&data[i], &n_inv);
        }
    }
}

// Specialized Halo2 field NTT function
NTTResult halo2_field_ntt_cuda(
    halo2_specializations::Halo2Fr* data,
    int n,
    const halo2_specializations::Halo2Fr& root_of_unity,
    bool inverse,
    const NTTConfig& config
) {
    cudaError_t err;
    NTTResult result;
    result.success = false;
    
    // Calculate kernel parameters
    int num_threads = config.num_threads_per_block;
    int num_blocks = (n + num_threads - 1) / num_threads;
    
    // Allocate device memory for twiddles
    halo2_specializations::Halo2Fr* d_twiddles;
    size_t twiddle_size = n * sizeof(halo2_specializations::Halo2Fr);
    
    err = cudaMalloc(&d_twiddles, twiddle_size);
    if (err != cudaSuccess) return result;
    
    // Generate twiddle factors (simplified - in practice, you'd compute these properly)
    halo2_specializations::Halo2Fr* h_twiddles = new halo2_specializations::Halo2Fr[n];
    for (int i = 0; i < n; i++) {
        h_twiddles[i] = root_of_unity; // Placeholder - would need proper twiddle generation
    }
    
    // Copy twiddles to device
    err = cudaMemcpyAsync(d_twiddles, h_twiddles, twiddle_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) {
        delete[] h_twiddles;
        cudaFree(d_twiddles);
        return result;
    }
    
    // Launch specialized Halo2 field NTT kernel
    halo2_field_ntt_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        data, n, d_twiddles, inverse
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        delete[] h_twiddles;
        cudaFree(d_twiddles);
        return result;
    }
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
    result.success = (err == cudaSuccess);
    
    // Cleanup
    delete[] h_twiddles;
    cudaFree(d_twiddles);
    
    return result;
}

// Specialized Halo2 field polynomial evaluation kernel
__global__ void halo2_field_poly_eval_kernel(
    const halo2_specializations::Halo2Fr* coeffs,
    int degree,
    const halo2_specializations::Halo2Fr* points,
    int num_points,
    halo2_specializations::Halo2Fr* results
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < num_points; i += stride) {
        halo2_specializations::Halo2Fr point = points[i];
        halo2_specializations::Halo2Fr result = halo2_specializations::Halo2FieldOps::zero();
        halo2_specializations::Halo2Fr power = halo2_specializations::Halo2FieldOps::one();
        
        // Horner's method for polynomial evaluation
        for (int j = 0; j <= degree; j++) {
            halo2_specializations::Halo2Fr term = halo2_specializations::Halo2FieldOps::mul(&coeffs[j], &power);
            result = halo2_specializations::Halo2FieldOps::add(&result, &term);
            power = halo2_specializations::Halo2FieldOps::mul(&power, &point);
        }
        
        results[i] = result;
    }
}

// Specialized Halo2 field polynomial evaluation function
NTTResult halo2_field_poly_eval_cuda(
    const halo2_specializations::Halo2Fr* coeffs,
    int degree,
    const halo2_specializations::Halo2Fr* points,
    int num_points,
    halo2_specializations::Halo2Fr* results,
    const NTTConfig& config
) {
    cudaError_t err;
    NTTResult result;
    result.success = false;
    
    // Calculate kernel parameters
    int num_threads = config.num_threads_per_block;
    int num_blocks = (num_points + num_threads - 1) / num_threads;
    
    // Allocate device memory
    halo2_specializations::Halo2Fr* d_coeffs;
    halo2_specializations::Halo2Fr* d_points;
    halo2_specializations::Halo2Fr* d_results;
    
    size_t coeff_size = (degree + 1) * sizeof(halo2_specializations::Halo2Fr);
    size_t point_size = num_points * sizeof(halo2_specializations::Halo2Fr);
    size_t result_size = num_points * sizeof(halo2_specializations::Halo2Fr);
    
    err = cudaMalloc(&d_coeffs, coeff_size);
    if (err != cudaSuccess) return result;
    
    err = cudaMalloc(&d_points, point_size);
    if (err != cudaSuccess) {
        cudaFree(d_coeffs);
        return result;
    }
    
    err = cudaMalloc(&d_results, result_size);
    if (err != cudaSuccess) {
        cudaFree(d_coeffs);
        cudaFree(d_points);
        return result;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_coeffs, coeffs, coeff_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_points, points, point_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch specialized Halo2 field polynomial evaluation kernel
    halo2_field_poly_eval_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_coeffs, degree, d_points, num_points, d_results
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy results back to host
    err = cudaMemcpyAsync(results, d_results, result_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
    result.success = (err == cudaSuccess);
    
cleanup:
    cudaFree(d_coeffs);
    cudaFree(d_points);
    cudaFree(d_results);
    
    return result;
}

} // namespace halo2_ntt

// C interface for Halo2 NTT operations
extern "C" {

int cuda_halo2_field_ntt(
    void* data,
    int n,
    const void* root_of_unity,
    bool inverse,
    int num_threads,
    cudaStream_t stream
) {
    try {
        // Create NTT configuration
        ntt::NTTConfig config;
        config.num_threads_per_block = num_threads;
        config.stream = stream;
        config.is_async = (stream != 0);
        
        // Cast pointers to Halo2 types
        halo2_specializations::Halo2Fr* h_data = 
            static_cast<halo2_specializations::Halo2Fr*>(data);
        const halo2_specializations::Halo2Fr* h_root = 
            static_cast<const halo2_specializations::Halo2Fr*>(root_of_unity);
        
        // Perform Halo2 field NTT
        ntt::NTTResult ntt_result = halo2_ntt::halo2_field_ntt_cuda(
            h_data, n, *h_root, inverse, config
        );
        
        return ntt_result.success ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int cuda_halo2_field_poly_eval(
    const void* coeffs,
    int degree,
    const void* points,
    int num_points,
    void* results,
    int num_threads,
    cudaStream_t stream
) {
    try {
        // Create NTT configuration
        ntt::NTTConfig config;
        config.num_threads_per_block = num_threads;
        config.stream = stream;
        config.is_async = (stream != 0);
        
        // Cast pointers to Halo2 types
        const halo2_specializations::Halo2Fr* h_coeffs = 
            static_cast<const halo2_specializations::Halo2Fr*>(coeffs);
        const halo2_specializations::Halo2Fr* h_points = 
            static_cast<const halo2_specializations::Halo2Fr*>(points);
        halo2_specializations::Halo2Fr* h_results = 
            static_cast<halo2_specializations::Halo2Fr*>(results);
        
        // Perform Halo2 field polynomial evaluation
        ntt::NTTResult ntt_result = halo2_ntt::halo2_field_poly_eval_cuda(
            h_coeffs, degree, h_points, num_points, h_results, config
        );
        
        return ntt_result.success ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

} // extern "C"
