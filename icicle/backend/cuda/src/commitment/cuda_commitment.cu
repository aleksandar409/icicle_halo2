#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>
#include <chrono>

#include "commitment/cuda_commitment_config.cuh"

namespace commitment {

// CUDA kernel for KZG commitment
template<typename Field, typename Point>
__global__ void kzg_commit_kernel(
    const Field* coeffs,
    const Point* bases,
    Point* commitment,
    int poly_degree
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Initialize commitment
    if (tid == 0) {
        *commitment = Point::zero();
    }
    __syncthreads();
    
    // Accumulate commitment
    for (int i = tid; i <= poly_degree; i += stride) {
        Point term = bases[i] * coeffs[i];
        atomicAdd(commitment, term);
    }
}

// CUDA kernel for IPA commitment
template<typename Field, typename Point>
__global__ void ipa_commit_kernel(
    const Field* coeffs,
    const Point* bases,
    Point* commitment,
    int poly_degree
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Initialize commitment
    if (tid == 0) {
        *commitment = Point::zero();
    }
    __syncthreads();
    
    // Accumulate commitment using inner product
    for (int i = tid; i <= poly_degree; i += stride) {
        Point term = bases[i] * coeffs[i];
        atomicAdd(commitment, term);
    }
}

// KZG commitment implementation
template<typename Field, typename Point>
cudaError_t kzg_commit_cuda(
    const Field* coeffs,
    const Point* bases,
    Point* commitment,
    int poly_degree,
    const CommitmentConfig& config
) {
    cudaError_t err;
    
    // Allocate device memory
    Field* d_coeffs;
    Point* d_bases;
    Point* d_commitment;
    
    size_t coeff_size = (poly_degree + 1) * sizeof(Field);
    size_t base_size = (poly_degree + 1) * sizeof(Point);
    size_t commit_size = sizeof(Point);
    
    err = cudaMalloc(&d_coeffs, coeff_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_bases, base_size);
    if (err != cudaSuccess) {
        cudaFree(d_coeffs);
        return err;
    }
    
    err = cudaMalloc(&d_commitment, commit_size);
    if (err != cudaSuccess) {
        cudaFree(d_coeffs);
        cudaFree(d_bases);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_coeffs, coeffs, coeff_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_bases, bases, base_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Initialize commitment
    err = cudaMemsetAsync(d_commitment, 0, commit_size, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch kernel
    int num_threads = config.num_threads_per_block;
    int num_blocks = (poly_degree + 1 + num_threads - 1) / num_threads;
    
    kzg_commit_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_coeffs, d_bases, d_commitment, poly_degree
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(commitment, d_commitment, commit_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_coeffs);
    cudaFree(d_bases);
    cudaFree(d_commitment);
    
    return err;
}

// IPA commitment implementation
template<typename Field, typename Point>
cudaError_t ipa_commit_cuda(
    const Field* coeffs,
    const Point* bases,
    Point* commitment,
    int poly_degree,
    const CommitmentConfig& config
) {
    cudaError_t err;
    
    // Allocate device memory
    Field* d_coeffs;
    Point* d_bases;
    Point* d_commitment;
    
    size_t coeff_size = (poly_degree + 1) * sizeof(Field);
    size_t base_size = (poly_degree + 1) * sizeof(Point);
    size_t commit_size = sizeof(Point);
    
    err = cudaMalloc(&d_coeffs, coeff_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_bases, base_size);
    if (err != cudaSuccess) {
        cudaFree(d_coeffs);
        return err;
    }
    
    err = cudaMalloc(&d_commitment, commit_size);
    if (err != cudaSuccess) {
        cudaFree(d_coeffs);
        cudaFree(d_bases);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_coeffs, coeffs, coeff_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_bases, bases, base_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Initialize commitment
    err = cudaMemsetAsync(d_commitment, 0, commit_size, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch kernel
    int num_threads = config.num_threads_per_block;
    int num_blocks = (poly_degree + 1 + num_threads - 1) / num_threads;
    
    ipa_commit_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_coeffs, d_bases, d_commitment, poly_degree
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(commitment, d_commitment, commit_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_coeffs);
    cudaFree(d_bases);
    cudaFree(d_commitment);
    
    return err;
}

// Explicit template instantiations for common types
template cudaError_t kzg_commit_cuda<int, int>(const int* coeffs, const int* bases, int* commitment, int poly_degree, const CommitmentConfig& config);
template cudaError_t ipa_commit_cuda<int, int>(const int* coeffs, const int* bases, int* commitment, int poly_degree, const CommitmentConfig& config);

} // namespace commitment

// C interface for commitment operations
extern "C" {

int cuda_kzg_commit(
    const void* coeffs,
    const void* bases,
    void* commitment,
    int poly_degree,
    const commitment::CommitmentConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA KZG commit called with degree " << poly_degree << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "KZG commit error: " << e.what() << std::endl;
        return -1;
    }
}

int cuda_ipa_commit(
    const void* coeffs,
    const void* bases,
    void* commitment,
    int poly_degree,
    const commitment::CommitmentConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA IPA commit called with degree " << poly_degree << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "IPA commit error: " << e.what() << std::endl;
        return -1;
    }
}

} // extern "C"
