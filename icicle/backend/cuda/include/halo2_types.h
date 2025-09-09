#pragma once

#include <cuda_runtime.h>
#include <cuda.h>
#include <stdint.h>

// Halo2 BN254 Field and Curve Types for CUDA
// These correspond to the Rust types in halo2curves and icicle_bn254

// BN254 Field Element (Fr) - 4 limbs of 64 bits each
typedef struct {
    uint64_t limbs[4];
} bn254_fr_t;

// BN254 Base Field Element (Fq) - 4 limbs of 64 bits each  
typedef struct {
    uint64_t limbs[4];
} bn254_fq_t;

// BN254 G1 Affine Point
typedef struct {
    bn254_fq_t x;
    bn254_fq_t y;
} bn254_g1_affine_t;

// BN254 G1 Projective Point
typedef struct {
    bn254_fq_t x;
    bn254_fq_t y;
    bn254_fq_t z;
} bn254_g1_projective_t;

// BN254 G2 Base Field Element (Fq2) - 2 Fq elements
typedef struct {
    bn254_fq_t c0;
    bn254_fq_t c1;
} bn254_fq2_t;

// BN254 G2 Affine Point
typedef struct {
    bn254_fq2_t x;
    bn254_fq2_t y;
} bn254_g2_affine_t;

// BN254 G2 Projective Point
typedef struct {
    bn254_fq2_t x;
    bn254_fq2_t y;
    bn254_fq2_t z;
} bn254_g2_projective_t;

// BN254 Field Constants
#define BN254_FR_MODULUS_0 0x43e1f593f0000001ULL
#define BN254_FR_MODULUS_1 0x2833e84879b97091ULL
#define BN254_FR_MODULUS_2 0xb85045b68181585dULL
#define BN254_FR_MODULUS_3 0x30644e72e131a029ULL

#define BN254_FQ_MODULUS_0 0x3c208c16d87cfd47ULL
#define BN254_FQ_MODULUS_1 0x97816a916871ca8dULL
#define BN254_FQ_MODULUS_2 0xb85045b68181585dULL
#define BN254_FQ_MODULUS_3 0x30644e72e131a029ULL

// BN254 Field Operations
__device__ __forceinline__ bn254_fr_t bn254_fr_zero() {
    bn254_fr_t result = {0};
    return result;
}

__device__ __forceinline__ bn254_fr_t bn254_fr_one() {
    bn254_fr_t result = {0};
    result.limbs[0] = 1;
    return result;
}

__device__ __forceinline__ bn254_fq_t bn254_fq_zero() {
    bn254_fq_t result = {0};
    return result;
}

__device__ __forceinline__ bn254_fq_t bn254_fq_one() {
    bn254_fq_t result = {0};
    result.limbs[0] = 1;
    return result;
}

// BN254 G1 Point Operations
__device__ __forceinline__ bn254_g1_affine_t bn254_g1_affine_zero() {
    bn254_g1_affine_t result;
    result.x = bn254_fq_zero();
    result.y = bn254_fq_zero();
    return result;
}

__device__ __forceinline__ bn254_g1_projective_t bn254_g1_projective_zero() {
    bn254_g1_projective_t result;
    result.x = bn254_fq_zero();
    result.y = bn254_fq_one();
    result.z = bn254_fq_zero();
    return result;
}

// BN254 G2 Point Operations
__device__ __forceinline__ bn254_g2_affine_t bn254_g2_affine_zero() {
    bn254_g2_affine_t result;
    result.x = {bn254_fq_zero(), bn254_fq_zero()};
    result.y = {bn254_fq_zero(), bn254_fq_zero()};
    return result;
}

__device__ __forceinline__ bn254_g2_projective_t bn254_g2_projective_zero() {
    bn254_g2_projective_t result;
    result.x = {bn254_fq_zero(), bn254_fq_zero()};
    result.y = {bn254_fq_one(), bn254_fq_zero()};
    result.z = {bn254_fq_zero(), bn254_fq_zero()};
    return result;
}

// Field arithmetic functions (to be implemented)
__device__ bn254_fr_t bn254_fr_add(const bn254_fr_t* a, const bn254_fr_t* b);
__device__ bn254_fr_t bn254_fr_sub(const bn254_fr_t* a, const bn254_fr_t* b);
__device__ bn254_fr_t bn254_fr_mul(const bn254_fr_t* a, const bn254_fr_t* b);
__device__ bn254_fr_t bn254_fr_inv(const bn254_fr_t* a);
__device__ bn254_fr_t bn254_fr_neg(const bn254_fr_t* a);

// Base field arithmetic functions
__device__ bn254_fq_t bn254_fq_add(const bn254_fq_t* a, const bn254_fq_t* b);
__device__ bn254_fq_t bn254_fq_sub(const bn254_fq_t* a, const bn254_fq_t* b);
__device__ bn254_fq_t bn254_fq_mul(const bn254_fq_t* a, const bn254_fq_t* b);
__device__ bn254_fq_t bn254_fq_inv(const bn254_fq_t* a);
__device__ bn254_fq_t bn254_fq_neg(const bn254_fq_t* a);

// G1 point arithmetic functions
__device__ bn254_g1_projective_t bn254_g1_add(const bn254_g1_projective_t* a, const bn254_g1_projective_t* b);
__device__ bn254_g1_projective_t bn254_g1_sub(const bn254_g1_projective_t* a, const bn254_g1_projective_t* b);
__device__ bn254_g1_projective_t bn254_g1_mul_scalar(const bn254_g1_projective_t* point, const bn254_fr_t* scalar);
__device__ bn254_g1_affine_t bn254_g1_to_affine(const bn254_g1_projective_t* point);

// G2 point arithmetic functions
__device__ bn254_g2_projective_t bn254_g2_add(const bn254_g2_projective_t* a, const bn254_g2_projective_t* b);
__device__ bn254_g2_projective_t bn254_g2_sub(const bn254_g2_projective_t* a, const bn254_g2_projective_t* b);
__device__ bn254_g2_projective_t bn254_g2_mul_scalar(const bn254_g2_projective_t* point, const bn254_fr_t* scalar);
__device__ bn254_g2_affine_t bn254_g2_to_affine(const bn254_g2_projective_t* point);
