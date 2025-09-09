#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>
#include <chrono>

#include "constraint/cuda_constraint_config.cuh"

namespace constraint {

// CUDA kernel for constraint evaluation
template<typename Field>
__global__ void constraint_eval_kernel(
    const Field* advice,
    const Field* instance,
    const Field* fixed,
    const Field* challenges,
    const int* calculation_codes,
    const int* targets,
    const int* value_types,
    const int* value_indices,
    const Field* constants,
    const int* rotations,
    Field* results,
    int num_constraints,
    int num_intermediates
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = tid; i < num_constraints; i += stride) {
        int calc_code = calculation_codes[i];
        int target = targets[i];
        
        Field result = Field::zero();
        
        // Evaluate constraint based on calculation type
        switch (calc_code) {
            case 0: // Add
                result = advice[value_indices[i * 2]] + advice[value_indices[i * 2 + 1]];
                break;
            case 1: // Sub
                result = advice[value_indices[i * 2]] - advice[value_indices[i * 2 + 1]];
                break;
            case 2: // Mul
                result = advice[value_indices[i * 2]] * advice[value_indices[i * 2 + 1]];
                break;
            case 3: // Square
                result = advice[value_indices[i * 2]] * advice[value_indices[i * 2]];
                break;
            case 4: // Double
                result = advice[value_indices[i * 2]] + advice[value_indices[i * 2]];
                break;
            case 5: // Negate
                result = -advice[value_indices[i * 2]];
                break;
            case 6: // Horner
                // TODO: Implement Horner evaluation
                result = Field::zero();
                break;
            case 7: // Store
                result = advice[value_indices[i * 2]];
                break;
            default:
                result = Field::zero();
                break;
        }
        
        results[i] = result;
    }
}

// Constraint evaluation implementation
template<typename Field>
cudaError_t constraint_eval_cuda(
    const Field* advice,
    const Field* instance,
    const Field* fixed,
    const Field* challenges,
    const int* calculation_codes,
    const int* targets,
    const int* value_types,
    const int* value_indices,
    const Field* constants,
    const int* rotations,
    Field* results,
    int num_constraints,
    int num_intermediates,
    const ConstraintConfig& config
) {
    cudaError_t err;
    
    // Allocate device memory
    Field* d_advice;
    Field* d_instance;
    Field* d_fixed;
    Field* d_challenges;
    int* d_calculation_codes;
    int* d_targets;
    int* d_value_types;
    int* d_value_indices;
    Field* d_constants;
    int* d_rotations;
    Field* d_results;
    
    size_t field_size = num_constraints * sizeof(Field);
    size_t int_size = num_constraints * sizeof(int);
    
    err = cudaMalloc(&d_advice, field_size);
    if (err != cudaSuccess) return err;
    
    err = cudaMalloc(&d_instance, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        return err;
    }
    
    err = cudaMalloc(&d_fixed, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        return err;
    }
    
    err = cudaMalloc(&d_challenges, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        return err;
    }
    
    err = cudaMalloc(&d_calculation_codes, int_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        cudaFree(d_challenges);
        return err;
    }
    
    err = cudaMalloc(&d_targets, int_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        cudaFree(d_challenges);
        cudaFree(d_calculation_codes);
        return err;
    }
    
    err = cudaMalloc(&d_value_types, int_size * 2);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        cudaFree(d_challenges);
        cudaFree(d_calculation_codes);
        cudaFree(d_targets);
        return err;
    }
    
    err = cudaMalloc(&d_value_indices, int_size * 4);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        cudaFree(d_challenges);
        cudaFree(d_calculation_codes);
        cudaFree(d_targets);
        cudaFree(d_value_types);
        return err;
    }
    
    err = cudaMalloc(&d_constants, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        cudaFree(d_challenges);
        cudaFree(d_calculation_codes);
        cudaFree(d_targets);
        cudaFree(d_value_types);
        cudaFree(d_value_indices);
        return err;
    }
    
    err = cudaMalloc(&d_rotations, int_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        cudaFree(d_challenges);
        cudaFree(d_calculation_codes);
        cudaFree(d_targets);
        cudaFree(d_value_types);
        cudaFree(d_value_indices);
        cudaFree(d_constants);
        return err;
    }
    
    err = cudaMalloc(&d_results, field_size);
    if (err != cudaSuccess) {
        cudaFree(d_advice);
        cudaFree(d_instance);
        cudaFree(d_fixed);
        cudaFree(d_challenges);
        cudaFree(d_calculation_codes);
        cudaFree(d_targets);
        cudaFree(d_value_types);
        cudaFree(d_value_indices);
        cudaFree(d_constants);
        cudaFree(d_rotations);
        return err;
    }
    
    // Copy input data to device
    err = cudaMemcpyAsync(d_advice, advice, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_instance, instance, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_fixed, fixed, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_challenges, challenges, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_calculation_codes, calculation_codes, int_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_targets, targets, int_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_value_types, value_types, int_size * 2, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_value_indices, value_indices, int_size * 4, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_constants, constants, field_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    err = cudaMemcpyAsync(d_rotations, rotations, int_size, cudaMemcpyHostToDevice, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Launch kernel
    int num_threads = config.num_threads_per_block;
    int num_blocks = (num_constraints + num_threads - 1) / num_threads;
    
    constraint_eval_kernel<<<num_blocks, num_threads, 0, config.stream>>>(
        d_advice, d_instance, d_fixed, d_challenges,
        d_calculation_codes, d_targets, d_value_types, d_value_indices,
        d_constants, d_rotations, d_results,
        num_constraints, num_intermediates
    );
    
    err = cudaGetLastError();
    if (err != cudaSuccess) goto cleanup;
    
    // Copy result back to host
    err = cudaMemcpyAsync(results, d_results, field_size, cudaMemcpyDeviceToHost, config.stream);
    if (err != cudaSuccess) goto cleanup;
    
    // Synchronize if not async
    if (!config.is_async) {
        err = cudaStreamSynchronize(config.stream);
    }
    
cleanup:
    cudaFree(d_advice);
    cudaFree(d_instance);
    cudaFree(d_fixed);
    cudaFree(d_challenges);
    cudaFree(d_calculation_codes);
    cudaFree(d_targets);
    cudaFree(d_value_types);
    cudaFree(d_value_indices);
    cudaFree(d_constants);
    cudaFree(d_rotations);
    cudaFree(d_results);
    
    return err;
}

// Explicit template instantiations for common types
template cudaError_t constraint_eval_cuda<int>(const int* advice, const int* instance, const int* fixed, const int* challenges, const int* calculation_codes, const int* targets, const int* value_types, const int* value_indices, const int* constants, const int* rotations, int* results, int num_constraints, int num_intermediates, const ConstraintConfig& config);

} // namespace constraint

// C interface for constraint evaluation
extern "C" {

int cuda_constraint_eval(
    const void* advice,
    const void* instance,
    const void* fixed,
    const void* challenges,
    const int* calculation_codes,
    const int* targets,
    const int* value_types,
    const int* value_indices,
    const void* constants,
    const int* rotations,
    void* results,
    int num_constraints,
    int num_intermediates,
    const constraint::ConstraintConfig* config
) {
    try {
        // This is a placeholder - actual implementation would depend on the specific types
        std::cout << "CUDA constraint eval called with " << num_constraints << " constraints" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Constraint eval error: " << e.what() << std::endl;
        return -1;
    }
}

} // extern "C"
