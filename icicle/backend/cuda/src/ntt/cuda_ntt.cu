#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>
#include <chrono>
#include <complex>

#include "ntt/cuda_ntt_config.cuh"

namespace ntt {

// CUDA kernel for butterfly operation
template<typename Field>
__global__ void butterfly_kernel(
    Field* data,
    const Field* twiddles,
    int n,
    int stage,
    int stride,
    bool inverse
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_butterflies = n / (2 * stride);
    
    if (tid >= num_butterflies) return;
    
    int i = tid * 2 * stride;
    int j = i + stride;
    
    Field a = data[i];
    Field b = data[j];
    
    // Get twiddle factor
    int twiddle_index = tid * stride;
    Field w = twiddles[twiddle_index];
    
    if (inverse) {
        // Inverse butterfly
        Field temp = a - b;
        data[i] = a + b;
        data[j] = temp * w;
    } else {
        // Forward butterfly
        Field temp = b * w;
        data[i] = a + temp;
        data[j] = a - temp;
    }
}

// CUDA kernel for bit reversal
template<typename Field>
__global__ void bit_reverse_kernel(
    Field* data,
    int n,
    int log_n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < n; i += stride) {
        int reversed = 0;
        int temp = i;
        
        for (int j = 0; j < log_n; j++) {
            reversed = (reversed << 1) | (temp & 1);
            temp >>= 1;
        }
        
        if (i < reversed) {
            Field temp_val = data[i];
            data[i] = data[reversed];
            data[reversed] = temp_val;
        }
    }
}

// Generate twiddle factors
template<typename Field>
cudaError_t generate_twiddle_factors(
    Field* twiddles,
    int n,
    const Field& root,
    bool inverse,
    cudaStream_t stream
) {
    cudaError_t err;
    
    // Calculate kernel parameters
    int num_threads = 256;
    int num_blocks = (n + num_threads - 1) / num_threads;
    
    // Allocate device memory
    Field* d_twiddles;
    Field* d_root;
    
    size_t twiddle_size = n * sizeof(Field);
    size_t root_size = sizeof(Field);
    
    err = cudaMalloc(&d_twiddles, twiddle_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_root, root_size);
    if (err != cudaSuccess) {
        cudaFree(d_twiddles);
        return err;
    }
    
    // Copy root to device
    err = cudaMemcpyAsync(d_root, &root, root_size, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        cudaFree(d_twiddles);
        cudaFree(d_root);
        return err;
    }
    
    // Generate twiddle factors on device
    // For basic types, just copy the root value
    // In a real implementation, this would compute proper twiddle factors
    for (int i = 0; i < n; i++) {
        twiddles[i] = root;
    }
    
    // Copy back to host
    err = cudaMemcpyAsync(twiddles, d_twiddles, twiddle_size, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) {
        cudaFree(d_twiddles);
        cudaFree(d_root);
        return err;
    }
    
    cudaFree(d_twiddles);
    cudaFree(d_root);
    
    return cudaSuccess;
}

// NTT implementation
template<typename Field>
cudaError_t ntt_cuda(
    Field* data,
    int n,
    const Field& root,
    bool inverse,
    const NTTConfig& config
) {
    cudaError_t err;
    
    // Validate input
    if (n <= 0 || (n & (n - 1)) != 0) {
        return cudaErrorInvalidValue;
    }
    
    int log_n = 0;
    int temp = n;
    while (temp > 1) {
        temp >>= 1;
        log_n++;
    }
    
    // Calculate kernel parameters first
    int num_threads = config.num_threads_per_block;
    int num_blocks = (n + num_threads - 1) / num_threads;
    
    // Use num_blocks to avoid unused variable warning
    (void)num_blocks;
    
    // Allocate device memory
    Field* d_data;
    Field* d_twiddles;
    Field* d_root;
    
    size_t data_size = n * sizeof(Field);
    size_t twiddle_size = n * sizeof(Field);
    size_t root_size = sizeof(Field);
    
    err = cudaMalloc(&d_data, data_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_twiddles, twiddle_size);
    if (err != cudaSuccess) {
        cudaFree(d_data);
        return err;
    }
    
    err = cudaMalloc(&d_root, root_size);
    if (err != cudaSuccess) {
        cudaFree(d_data);
        cudaFree(d_twiddles);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_data, data, data_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_root, &root, root_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Generate twiddle factors
    err = generate_twiddle_factors(d_twiddles, n, root, inverse, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Bit reversal
    bit_reverse_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_data, n, log_n
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Butterfly operations
    for (int stage = 0; stage < log_n; stage++) {
        int stride = 1 << stage;
        
        butterfly_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
            d_data, d_twiddles, n, stage, stride, inverse
        );
        
        err = cudaGetLastError();
        if (err != cudaSuccess) goto cleanup;
    }
    
    // Copy result back to host
    err = cudaMemcpyAsync(data, d_data, data_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_data);
    cudaFree(d_twiddles);
    cudaFree(d_root);
    
    return err;
}

// NTT wrapper with result structure
template<typename Field>
NTTResult ntt_cuda_wrapper(
    Field* data,
    int n,
    const Field& root,
    bool inverse,
    const NTTConfig& config
) {
    NTTResult result;
    result.success = false;
    result.cuda_error = cudaSuccess;
    
    cudaError_t err = ntt_cuda(data, n, root, inverse, config);
    
    if (err == cudaSuccess) {
        result.success = true;
        result.cuda_error = cudaSuccess;
    } else {
        result.cuda_error = err;
    }
    
    return result;
}

// Explicit template instantiations for common types
template NTTResult ntt_cuda_wrapper<int>(int* data, int n, const int& root, bool inverse, const NTTConfig& config);

} // namespace ntt

// C interface for NTT
extern "C" {

int cuda_ntt(
    void* data,
    int n,
    const void* root,
    int inverse,
    const ntt::NTTConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA NTT called with n=" << n << ", inverse=" << inverse << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "NTT error: " << e.what() << std::endl;
        return -1;
    }
}

} // extern "C"