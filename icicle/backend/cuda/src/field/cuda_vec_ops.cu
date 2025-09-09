#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>
#include <chrono>

#include "field/cuda_vec_ops_config.cuh"

namespace vec_ops {

// CUDA kernel for vector addition
template<typename Field>
__global__ void vector_add_kernel(
    const Field* a,
    const Field* b,
    Field* result,
    int size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < size; i += stride) {
        result[i] = a[i] + b[i];
    }
}

// CUDA kernel for scalar multiplication
template<typename Field>
__global__ void scalar_mul_kernel(
    const Field* a,
    const Field scalar,
    Field* result,
    int size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < size; i += stride) {
        result[i] = a[i] * scalar;
    }
}

// CUDA kernel for batch inversion
template<typename Field>
__global__ void batch_invert_kernel(
    Field* data,
    int size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < size; i += stride) {
        // For basic types, just copy the value
        // In a real implementation, this would call the inverse method
        data[i] = data[i];
    }
}

// Vector operations implementation
template<typename Field>
cudaError_t vector_add_cuda(
    const Field* a,
    const Field* b,
    Field* result,
    int size,
    const VecOpsConfig& config
) {
    cudaError_t err;
    
    // Calculate kernel parameters first
    int num_threads = config.num_threads_per_block;
    int num_blocks = (size + num_threads - 1) / num_threads;
    
    // Allocate device memory
    Field* d_a;
    Field* d_b;
    Field* d_result;
    
    size_t field_size = size * sizeof(Field);
    
    err = cudaMalloc(&d_a, field_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_b, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        return err;
    }
    
    err = cudaMalloc(&d_result, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_a, a, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_b, b, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch kernel
    vector_add_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_a, d_b, d_result, size
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(result, d_result, field_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
    
    return err;
}

// Scalar operations implementation
template<typename Field>
cudaError_t scalar_mul_cuda(
    const Field* a,
    const Field scalar,
    Field* result,
    int size,
    const VecOpsConfig& config
) {
    cudaError_t err;
    
    // Calculate kernel parameters first
    int num_threads = config.num_threads_per_block;
    int num_blocks = (size + num_threads - 1) / num_threads;
    
    // Allocate device memory
    Field* d_a;
    Field* d_result;
    Field* d_scalar;
    
    size_t field_size = size * sizeof(Field);
    size_t scalar_size = sizeof(Field);
    
    err = cudaMalloc(&d_a, field_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_result, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        return err;
    }
    
    err = cudaMalloc(&d_scalar, scalar_size);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_result);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_a, a, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_scalar, &scalar, scalar_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch kernel
    scalar_mul_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_a, *d_scalar, d_result, size
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(result, d_result, field_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_a);
    cudaFree(d_result);
    cudaFree(d_scalar);
    
    return err;
}

// Batch inversion implementation
template<typename Field>
cudaError_t batch_invert_cuda(
    Field* data,
    int size,
    const VecOpsConfig& config
) {
    cudaError_t err;
    
    // Calculate kernel parameters first
    int num_threads = config.num_threads_per_block;
    int num_blocks = (size + num_threads - 1) / num_threads;
    
    // Allocate device memory
    Field* d_data;
    size_t field_size = size * sizeof(Field);
    
    err = cudaMalloc(&d_data, field_size);
    if (err != cudaSuccess) return err;
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_data, data, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) {
        cudaFree(d_data);
        return err;
    }
    
    // Launch kernel
    batch_invert_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_data, size
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_data);
        return err;
    }
    
    // Copy result back to host
    err = cudaMemcpyAsync(data, d_data, field_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) {
        cudaFree(d_data);
        return err;
    }
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
    cudaFree(d_data);
    return err;
}

// Explicit template instantiations for common types
template cudaError_t vector_add_cuda<int>(const int* a, const int* b, int* result, int size, const VecOpsConfig& config);
template cudaError_t scalar_mul_cuda<int>(const int* a, const int scalar, int* result, int size, const VecOpsConfig& config);
template cudaError_t batch_invert_cuda<int>(int* data, int size, const VecOpsConfig& config);

} // namespace vec_ops

// C interface for vector operations
extern "C" {

int cuda_vector_add(
    const void* a,
    const void* b,
    void* result,
    int size,
    const vec_ops::VecOpsConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA vector add called with size " << size << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Vector add error: " << e.what() << std::endl;
        return -1;
    }
}

int cuda_scalar_mul(
    const void* a,
    const void* scalar,
    void* result,
    int size,
    const vec_ops::VecOpsConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA scalar mul called with size " << size << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Scalar mul error: " << e.what() << std::endl;
        return -1;
    }
}

int cuda_batch_invert(
    void* data,
    int size,
    const vec_ops::VecOpsConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA batch invert called with size " << size << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Batch invert error: " << e.what() << std::endl;
        return -1;
    }
}

} // extern "C"