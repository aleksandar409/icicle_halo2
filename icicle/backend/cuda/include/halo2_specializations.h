#pragma once

#include "halo2_types.h"
#include <cuda_runtime.h>

// Halo2 Template Specializations for BN254
// This file provides explicit template specializations for Halo2 types
// to ensure proper type mapping and performance optimization

namespace halo2_specializations {

// Type aliases for Halo2 BN254 types
using Halo2Fr = bn254_fr_t;
using Halo2Fq = bn254_fq_t;
using Halo2G1Affine = bn254_g1_affine_t;
using Halo2G1Projective = bn254_g1_projective_t;
using Halo2Fq2 = bn254_fq2_t;
using Halo2G2Affine = bn254_g2_affine_t;
using Halo2G2Projective = bn254_g2_projective_t;

// Specialized field operations for Halo2 types
struct Halo2FieldOps {
    // Field element zero and one
    static __device__ __forceinline__ Halo2Fr zero() { return bn254_fr_zero(); }
    static __device__ __forceinline__ Halo2Fr one() { return bn254_fr_one(); }
    static __device__ __forceinline__ Halo2Fq fq_zero() { return bn254_fq_zero(); }
    static __device__ __forceinline__ Halo2Fq fq_one() { return bn254_fq_one(); }
    
    // Field arithmetic operations
    static __device__ __forceinline__ Halo2Fr add(const Halo2Fr* a, const Halo2Fr* b) {
        return bn254_fr_add(a, b);
    }
    
    static __device__ __forceinline__ Halo2Fr sub(const Halo2Fr* a, const Halo2Fr* b) {
        return bn254_fr_sub(a, b);
    }
    
    static __device__ __forceinline__ Halo2Fr mul(const Halo2Fr* a, const Halo2Fr* b) {
        return bn254_fr_mul(a, b);
    }
    
    static __device__ __forceinline__ Halo2Fr inv(const Halo2Fr* a) {
        return bn254_fr_inv(a);
    }
    
    static __device__ __forceinline__ Halo2Fr neg(const Halo2Fr* a) {
        return bn254_fr_neg(a);
    }
    
    // Fq operations
    static __device__ __forceinline__ Halo2Fq fq_add(const Halo2Fq* a, const Halo2Fq* b) {
        return bn254_fq_add(a, b);
    }
    
    static __device__ __forceinline__ Halo2Fq fq_sub(const Halo2Fq* a, const Halo2Fq* b) {
        return bn254_fq_sub(a, b);
    }
    
    static __device__ __forceinline__ Halo2Fq fq_mul(const Halo2Fq* a, const Halo2Fq* b) {
        return bn254_fq_mul(a, b);
    }
    
    static __device__ __forceinline__ Halo2Fq fq_inv(const Halo2Fq* a) {
        return bn254_fq_inv(a);
    }
    
    static __device__ __forceinline__ Halo2Fq fq_neg(const Halo2Fq* a) {
        return bn254_fq_neg(a);
    }
};

// Specialized curve operations for Halo2 types
struct Halo2CurveOps {
    // G1 operations
    static __device__ __forceinline__ Halo2G1Projective g1_zero() {
        return bn254_g1_projective_zero();
    }
    
    static __device__ __forceinline__ Halo2G1Projective g1_add(const Halo2G1Projective* a, const Halo2G1Projective* b) {
        return bn254_g1_add(a, b);
    }
    
    static __device__ __forceinline__ Halo2G1Projective g1_sub(const Halo2G1Projective* a, const Halo2G1Projective* b) {
        return bn254_g1_sub(a, b);
    }
    
    static __device__ __forceinline__ Halo2G1Projective g1_mul_scalar(const Halo2G1Projective* point, const Halo2Fr* scalar) {
        return bn254_g1_mul_scalar(point, scalar);
    }
    
    static __device__ __forceinline__ Halo2G1Affine g1_to_affine(const Halo2G1Projective* point) {
        return bn254_g1_to_affine(point);
    }
    
    // G2 operations
    static __device__ __forceinline__ Halo2G2Projective g2_zero() {
        return bn254_g2_projective_zero();
    }
    
    static __device__ __forceinline__ Halo2G2Projective g2_add(const Halo2G2Projective* a, const Halo2G2Projective* b) {
        return bn254_g2_add(a, b);
    }
    
    static __device__ __forceinline__ Halo2G2Projective g2_sub(const Halo2G2Projective* a, const Halo2G2Projective* b) {
        return bn254_g2_sub(a, b);
    }
    
    static __device__ __forceinline__ Halo2G2Projective g2_mul_scalar(const Halo2G2Projective* point, const Halo2Fr* scalar) {
        return bn254_g2_mul_scalar(point, scalar);
    }
    
    static __device__ __forceinline__ Halo2G2Affine g2_to_affine(const Halo2G2Projective* point) {
        return bn254_g2_to_affine(point);
    }
};

// Specialized MSM operations for Halo2 types
struct Halo2MSMOps {
    // G1 MSM
    static __device__ __forceinline__ Halo2G1Projective g1_msm_bucket_accumulate(
        const Halo2Fr* scalar,
        const Halo2G1Projective* point,
        int bucket_index,
        Halo2G1Projective* buckets
    ) {
        // Use real BN254 G1 arithmetic for bucket accumulation
        buckets[bucket_index] = bn254_g1_add(&buckets[bucket_index], point);
        return buckets[bucket_index];
    }
    
    // G2 MSM
    static __device__ __forceinline__ Halo2G2Projective g2_msm_bucket_accumulate(
        const Halo2Fr* scalar,
        const Halo2G2Projective* point,
        int bucket_index,
        Halo2G2Projective* buckets
    ) {
        // Use real BN254 G2 arithmetic for bucket accumulation
        buckets[bucket_index] = bn254_g2_add(&buckets[bucket_index], point);
        return buckets[bucket_index];
    }
};

// Type traits for Halo2 types
template<typename T>
struct Halo2TypeTraits;

template<>
struct Halo2TypeTraits<Halo2Fr> {
    static constexpr const char* name = "Halo2Fr";
    static constexpr size_t size = sizeof(Halo2Fr);
    using FieldOps = Halo2FieldOps;
};

template<>
struct Halo2TypeTraits<Halo2G1Projective> {
    static constexpr const char* name = "Halo2G1Projective";
    static constexpr size_t size = sizeof(Halo2G1Projective);
    using FieldOps = Halo2FieldOps;
    using CurveOps = Halo2CurveOps;
    using MSMOps = Halo2MSMOps;
};

template<>
struct Halo2TypeTraits<Halo2G2Projective> {
    static constexpr const char* name = "Halo2G2Projective";
    static constexpr size_t size = sizeof(Halo2G2Projective);
    using FieldOps = Halo2FieldOps;
    using CurveOps = Halo2CurveOps;
    using MSMOps = Halo2MSMOps;
};

// Utility functions for Halo2 types
namespace utils {
    // Memory management for Halo2 types
    template<typename T>
    __host__ cudaError_t allocate_halo2_array(T** ptr, size_t count) {
        return cudaMalloc(ptr, count * sizeof(T));
    }
    
    template<typename T>
    __host__ cudaError_t copy_halo2_array(T* dst, const T* src, size_t count, cudaMemcpyKind kind) {
        return cudaMemcpy(dst, src, count * sizeof(T), kind);
    }
    
    template<typename T>
    __host__ cudaError_t copy_halo2_array_async(T* dst, const T* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
        return cudaMemcpyAsync(dst, src, count * sizeof(T), kind, stream);
    }
    
    // Type validation
    template<typename T>
    __host__ __device__ bool is_valid_halo2_type() {
        return std::is_same_v<T, Halo2Fr> || 
               std::is_same_v<T, Halo2G1Projective> || 
               std::is_same_v<T, Halo2G2Projective>;
    }
}

} // namespace halo2_specializations
