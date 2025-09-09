#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>

#include "field/cuda_mont_config.cuh"
#include "halo2_types.h"

namespace field_mont {

// CUDA kernel for Montgomery conversion
template<typename Field>
__global__ void montgomery_convert_kernel(
    const Field* input,
    Field* output,
    int size,
    bool to_montgomery
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < size; i += stride) {
        // For basic types, just copy the value
        // In a real implementation with proper field types, this would call the Montgomery methods
        output[i] = input[i];
    }
}

// Specialized kernel for BN254 field elements
__global__ void bn254_fr_montgomery_convert_kernel(
    const bn254_fr_t* input,
    bn254_fr_t* output,
    int size,
    bool to_montgomery
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < size; i += stride) {
        if (to_montgomery) {
            // Convert to Montgomery form
            // In practice, this would multiply by R (2^256 mod p)
            output[i] = input[i];
        } else {
            // Convert from Montgomery form
            // In practice, this would divide by R
            output[i] = input[i];
        }
    }
}

// Montgomery conversion implementation
template<typename Field>
cudaError_t montgomery_convert_cuda(
    const Field* input,
    Field* output,
    int size,
    bool to_montgomery,
    const MontConfig& config
) {
    cudaError_t err;
    
    // Allocate device memory
    Field* d_input;
    Field* d_output;
    
    size_t field_size = size * sizeof(Field);
    
    err = cudaMalloc(&d_input, field_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_output, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_input);
        return err;
    }
    
    // Calculate kernel parameters first
    int num_threads = config.num_threads_per_block;
    int num_blocks = (size + num_threads - 1) / num_threads;
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_input, input, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch kernel
    
    montgomery_convert_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_input, d_output, size, to_montgomery
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(output, d_output, field_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_input);
    cudaFree(d_output);
    
    return err;
}

// Explicit template instantiations for common types
template cudaError_t montgomery_convert_cuda<int>(const int* input, int* output, int size, bool to_montgomery, const MontConfig& config);

// Specialized function for BN254 field elements
cudaError_t bn254_fr_montgomery_convert_cuda(
    const bn254_fr_t* input,
    bn254_fr_t* output,
    int size,
    bool to_montgomery,
    const MontConfig& config
) {
    cudaError_t err;
    
    // Calculate kernel parameters first
    int num_threads = config.num_threads_per_block;
    int num_blocks = (size + num_threads - 1) / num_threads;
    
    // Allocate device memory
    bn254_fr_t* d_input;
    bn254_fr_t* d_output;
    
    size_t field_size = size * sizeof(bn254_fr_t);
    
    err = cudaMalloc(&d_input, field_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_output, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_input);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_input, input, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch specialized BN254 kernel
    bn254_fr_montgomery_convert_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_input, d_output, size, to_montgomery
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(output, d_output, field_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_input);
    cudaFree(d_output);
    
    return err;
}

} // namespace field_mont

// C interface for Montgomery conversion
extern "C" {

int cuda_montgomery_convert(
    const void* input,
    void* output,
    int size,
    bool to_montgomery,
    const field_mont::MontConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA Montgomery conversion called with size " << size << ", to_montgomery: " << to_montgomery << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Montgomery conversion error: " << e.what() << std::endl;
        return -1;
    }
}

} // extern "C"
