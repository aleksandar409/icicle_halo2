#pragma once

#include "halo2_specializations.h"
#include <cuda_runtime.h>

// Halo2 CUDA Backend Interface
// This file provides a clean, high-level interface for Halo2 CUDA operations
// with proper type safety and performance optimization

namespace halo2_cuda_backend {

// Backend configuration
struct BackendConfig {
    int num_threads = 256;
    cudaStream_t stream = 0;
    bool is_async = false;
    bool enable_profiling = false;
};

// Operation results
struct OperationResult {
    bool success = false;
    cudaError_t cuda_error = cudaSuccess;
    float execution_time_ms = 0.0f;
    size_t memory_used_bytes = 0;
};

// MSM operations
class MSMBackend {
public:
    // G1 MSM
    static OperationResult g1_msm(
        const halo2_specializations::Halo2Fr* scalars,
        const halo2_specializations::Halo2G1Projective* points,
        int num_points,
        halo2_specializations::Halo2G1Projective* result,
        const BackendConfig& config = BackendConfig{}
    );
    
    // G2 MSM
    static OperationResult g2_msm(
        const halo2_specializations::Halo2Fr* scalars,
        const halo2_specializations::Halo2G2Projective* points,
        int num_points,
        halo2_specializations::Halo2G2Projective* result,
        const BackendConfig& config = BackendConfig{}
    );
    
    // Batch MSM operations
    static OperationResult batch_g1_msm(
        const halo2_specializations::Halo2Fr* scalars,
        const halo2_specializations::Halo2G1Projective* points,
        int num_points,
        int batch_size,
        halo2_specializations::Halo2G1Projective* results,
        const BackendConfig& config = BackendConfig{}
    );
};

// NTT operations
class NTTBackend {
public:
    // Field NTT
    static OperationResult field_ntt(
        halo2_specializations::Halo2Fr* data,
        int n,
        const halo2_specializations::Halo2Fr& root_of_unity,
        bool inverse = false,
        const BackendConfig& config = BackendConfig{}
    );
    
    // Polynomial evaluation
    static OperationResult poly_eval(
        const halo2_specializations::Halo2Fr* coeffs,
        int degree,
        const halo2_specializations::Halo2Fr* points,
        int num_points,
        halo2_specializations::Halo2Fr* results,
        const BackendConfig& config = BackendConfig{}
    );
    
    // Batch NTT operations
    static OperationResult batch_field_ntt(
        halo2_specializations::Halo2Fr* data,
        int n,
        int batch_size,
        const halo2_specializations::Halo2Fr& root_of_unity,
        bool inverse = false,
        const BackendConfig& config = BackendConfig{}
    );
};

// Field operations
class FieldBackend {
public:
    // Vector field operations
    static OperationResult vector_add(
        const halo2_specializations::Halo2Fr* a,
        const halo2_specializations::Halo2Fr* b,
        int n,
        halo2_specializations::Halo2Fr* result,
        const BackendConfig& config = BackendConfig{}
    );
    
    static OperationResult vector_mul(
        const halo2_specializations::Halo2Fr* a,
        const halo2_specializations::Halo2Fr* b,
        int n,
        halo2_specializations::Halo2Fr* result,
        const BackendConfig& config = BackendConfig{}
    );
    
    // Montgomery conversion
    static OperationResult montgomery_convert(
        const halo2_specializations::Halo2Fr* input,
        int n,
        halo2_specializations::Halo2Fr* output,
        bool to_montgomery = true,
        const BackendConfig& config = BackendConfig{}
    );
};

// Curve operations
class CurveBackend {
public:
    // G1 operations
    static OperationResult g1_batch_add(
        const halo2_specializations::Halo2G1Projective* points,
        int n,
        halo2_specializations::Halo2G1Projective* result,
        const BackendConfig& config = BackendConfig{}
    );
    
    static OperationResult g1_batch_to_affine(
        const halo2_specializations::Halo2G1Projective* points,
        int n,
        halo2_specializations::Halo2G1Affine* result,
        const BackendConfig& config = BackendConfig{}
    );
    
    // G2 operations
    static OperationResult g2_batch_add(
        const halo2_specializations::Halo2G2Projective* points,
        int n,
        halo2_specializations::Halo2G2Projective* result,
        const BackendConfig& config = BackendConfig{}
    );
    
    static OperationResult g2_batch_to_affine(
        const halo2_specializations::Halo2G2Projective* points,
        int n,
        halo2_specializations::Halo2G2Affine* result,
        const BackendConfig& config = BackendConfig{}
    );
};

// Utility functions
class UtilityBackend {
public:
    // Memory management
    static OperationResult allocate_field_array(
        halo2_specializations::Halo2Fr** ptr,
        size_t count
    );
    
    static OperationResult allocate_g1_array(
        halo2_specializations::Halo2G1Projective** ptr,
        size_t count
    );
    
    static OperationResult allocate_g2_array(
        halo2_specializations::Halo2G2Projective** ptr,
        size_t count
    );
    
    // Device synchronization
    static OperationResult synchronize_device(
        cudaStream_t stream = 0
    );
    
    // Performance profiling
    static OperationResult start_profiling();
    static OperationResult stop_profiling();
    static OperationResult get_profiling_results();
};

// High-level Halo2 operations
class Halo2Backend {
public:
    // Complete proof generation pipeline
    static OperationResult generate_proof(
        const halo2_specializations::Halo2Fr* witness,
        int witness_size,
        const halo2_specializations::Halo2Fr* public_inputs,
        int public_inputs_size,
        void* proof_output,
        const BackendConfig& config = BackendConfig{}
    );
    
    // Constraint evaluation
    static OperationResult evaluate_constraints(
        const halo2_specializations::Halo2Fr* witness,
        int witness_size,
        const halo2_specializations::Halo2Fr* constraints,
        int num_constraints,
        halo2_specializations::Halo2Fr* results,
        const BackendConfig& config = BackendConfig{}
    );
    
    // Polynomial commitment
    static OperationResult commit_polynomial(
        const halo2_specializations::Halo2Fr* coeffs,
        int degree,
        halo2_specializations::Halo2G1Projective* commitment,
        const BackendConfig& config = BackendConfig{}
    );
};

// Backend initialization and cleanup
class BackendManager {
public:
    static OperationResult initialize();
    static OperationResult cleanup();
    static bool is_initialized();
    static BackendConfig get_default_config();
    static OperationResult set_default_config(const BackendConfig& config);
};

} // namespace halo2_cuda_backend

// C interface for Halo2 CUDA Backend
extern "C" {

// Backend management
int halo2_cuda_backend_init();
int halo2_cuda_backend_cleanup();
int halo2_cuda_backend_is_initialized();

// MSM operations
int halo2_cuda_g1_msm(
    const void* scalars,
    const void* points,
    int num_points,
    void* result,
    int num_threads,
    cudaStream_t stream
);

int halo2_cuda_g2_msm(
    const void* scalars,
    const void* points,
    int num_points,
    void* result,
    int num_threads,
    cudaStream_t stream
);

// NTT operations
int halo2_cuda_field_ntt(
    void* data,
    int n,
    const void* root_of_unity,
    bool inverse,
    int num_threads,
    cudaStream_t stream
);

int halo2_cuda_field_poly_eval(
    const void* coeffs,
    int degree,
    const void* points,
    int num_points,
    void* results,
    int num_threads,
    cudaStream_t stream
);

// Field operations
int halo2_cuda_field_vector_add(
    const void* a,
    const void* b,
    int n,
    void* result,
    int num_threads,
    cudaStream_t stream
);

int halo2_cuda_field_vector_mul(
    const void* a,
    const void* b,
    int n,
    void* result,
    int num_threads,
    cudaStream_t stream
);

// Utility functions
int halo2_cuda_synchronize_device(cudaStream_t stream);
int halo2_cuda_get_device_properties(int device_id, void* properties);

} // extern "C"
