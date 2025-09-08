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
        data[j] temp * w;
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
    
    if (tid >= n) return;
    
    int reversed = 0;
    int temp = tid;
    
    for (int i = 0; i < log_n; i++) {
        reversed = (reversed << 1) | (temp & 1);
        temp >>= 1;
    }
    
    if (tid < reversed) {
        Field temp = data[tid];
        data[tid] = data[reversed];
        data[reversed] = temp;
    }
}

// Generate twiddle factors
template<typename Field>
cudaError_t generate_twiddle_factors(
    Field* twiddles,
    int n,
    const Field& omega,
    bool inverse,
    cudaStream_t stream
) {
    int num_twiddles = n / 2;
    Field* host_twiddles = new Field[num_twiddles];
    
    Field current = Field::one();
    Field step = inverse ? omega.inverse() : omega;
    
    for (int i = 0; i < num_twiddles; i++) {
        host_twiddles[i] = current;
        current = current * step;
    }
    
    cudaError_t err = cudaMemcpyAsync(
        twiddles, host_twiddles, num_twiddles * sizeof(Field),
        cudaMemcpyHostToDevice, stream
    );
    
    delete[] host_twiddles;
    return err;
}

// NTT implementation
template<typename Field>
cudaError_t ntt_cuda(
    Field* data,
    int n,
    const Field& omega,
    bool inverse,
    const NTTConfig& config
) {
    cudaError_t err;
    
    // Allocate device memory
    Field* d_data;
    Field* d_twiddles;
    
    size_t data_size = n * sizeof(Field);
    size_t twiddle_size = (n / 2) * sizeof(Field);
    
    err = cudaMalloc(&d_data, data_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_twiddles, twiddle_size);
    if (err != cudaSuccess) {
        cudaFree(d_data);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_data, data, data_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Generate twiddle factors
    err = generate_twiddle_factors(d_twiddles, n, omega, inverse, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Bit reversal
    int log_n = __builtin_ctz(n);
    int num_threads = config.num_threads_per_block;
    int num_blocks = (n + num_threads - 1) / num_threads;
    
    bit_reverse_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_data, n, log_n
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Butterfly stages
    for (int stage = 0; stage < log_n; stage++) {
        int stride = 1 << stage;
        int num_butterflies = n / (2 * stride);
        
        num_blocks = (num_butterflies + num_threads - 1) / num_threads;
        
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
    
    return err;
}

// NTT wrapper function
template<typename Field>
NTTResult ntt_cuda_wrapper(
    Field* data,
    int n,
    const Field& omega,
    bool inverse,
    const NTTConfig& config
) {
    NTTResult result;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Validate inputs
        if (!data || n <= 0 || (n & (n - 1)) != 0) {
            result.success = false;
            return result;
        }
        
        // Set device
        if (config.device_id >= 0) {
            cudaSetDevice(config.device_id);
        }
        
        // Perform NTT
        cudaError_t err = ntt_cuda(data, n, omega, inverse, config);
        
        if (err == cudaSuccess) {
            result.success = true;
            result.cuda_error = cudaSuccess;
        } else {
            result.success = false;
            result.cuda_error = err;
        }
        
    } catch (const std::exception& e) {
        result.success = false;
        result.cuda_error = cudaErrorUnknown;
        std::cerr << "NTT error: " << e.what() << std::endl;
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    result.execution_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();
    
    return result;
}

// Explicit template instantiations for common types
// Note: These would need to be replaced with actual Halo2 field types
template NTTResult ntt_cuda_wrapper<int>(int* data, int n, const int& omega, bool inverse, const NTTConfig& config);

} // namespace ntt

// C interface for NTT
extern "C" {

int cuda_ntt(
    void* data,
    int n,
    const void* omega,
    bool inverse,
    const ntt::NTTConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA NTT called with size " << n << ", inverse: " << inverse << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "NTT error: " << e.what() << std::endl;
        return -1;
    }
}

} // extern "C"
