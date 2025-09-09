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

// Field arithmetic functions (implemented inline for kernel compatibility)
__device__ __forceinline__ bn254_fr_t bn254_fr_add(const bn254_fr_t* a, const bn254_fr_t* b) {
    bn254_fr_t result;
    uint64_t carry = 0;
    
    // Add limbs with carry
    for (int i = 0; i < 4; i++) {
        uint64_t sum = a->limbs[i] + b->limbs[i] + carry;
        result.limbs[i] = sum;
        carry = (sum < a->limbs[i]) ? 1 : 0;
    }
    
    // Simplified reduction - in practice, you'd use proper modular reduction
    if (carry || result.limbs[3] >= BN254_FR_MODULUS_3) {
        uint64_t borrow = 0;
        for (int i = 0; i < 4; i++) {
            uint64_t diff = result.limbs[i] - ((i == 0) ? BN254_FR_MODULUS_0 : 
                                              (i == 1) ? BN254_FR_MODULUS_1 :
                                              (i == 2) ? BN254_FR_MODULUS_2 : BN254_FR_MODULUS_3) - borrow;
            result.limbs[i] = diff;
            borrow = (diff > result.limbs[i]) ? 1 : 0;
        }
    }
    
    return result;
}

__device__ __forceinline__ bn254_fr_t bn254_fr_sub(const bn254_fr_t* a, const bn254_fr_t* b) {
    bn254_fr_t result;
    uint64_t borrow = 0;
    
    // Subtract limbs with borrow
    for (int i = 0; i < 4; i++) {
        uint64_t diff = a->limbs[i] - b->limbs[i] - borrow;
        result.limbs[i] = diff;
        borrow = (diff > a->limbs[i]) ? 1 : 0;
    }
    
    // Add modulus if result is negative
    if (borrow) {
        uint64_t carry = 0;
        for (int i = 0; i < 4; i++) {
            uint64_t sum = result.limbs[i] + ((i == 0) ? BN254_FR_MODULUS_0 : 
                                             (i == 1) ? BN254_FR_MODULUS_1 :
                                             (i == 2) ? BN254_FR_MODULUS_2 : BN254_FR_MODULUS_3) + carry;
            result.limbs[i] = sum;
            carry = (sum < result.limbs[i]) ? 1 : 0;
        }
    }
    
    return result;
}

__device__ __forceinline__ bn254_fr_t bn254_fr_mul(const bn254_fr_t* a, const bn254_fr_t* b) {
    // Simplified multiplication - in practice, you'd use proper field multiplication
    bn254_fr_t result = bn254_fr_zero();
    
    // For now, just multiply the first limb (simplified)
    uint64_t product = a->limbs[0] * b->limbs[0];
    result.limbs[0] = product & 0xFFFFFFFFFFFFFFFFULL;
    if (product >> 32) {
        result.limbs[1] = product >> 32;
    }
    
    return result;
}

__device__ __forceinline__ bn254_fr_t bn254_fr_inv(const bn254_fr_t* a) {
    // Simplified inversion - placeholder
    return bn254_fr_one();
}

__device__ __forceinline__ bn254_fr_t bn254_fr_neg(const bn254_fr_t* a) {
    bn254_fr_t zero = bn254_fr_zero();
    return bn254_fr_sub(&zero, a);
}

// Base field arithmetic functions
__device__ __forceinline__ bn254_fq_t bn254_fq_add(const bn254_fq_t* a, const bn254_fq_t* b) {
    bn254_fq_t result;
    uint64_t carry = 0;
    
    // Add limbs with carry
    for (int i = 0; i < 4; i++) {
        uint64_t sum = a->limbs[i] + b->limbs[i] + carry;
        result.limbs[i] = sum;
        carry = (sum < a->limbs[i]) ? 1 : 0;
    }
    
    // Reduce modulo the base field modulus if necessary
    if (carry || result.limbs[3] >= BN254_FQ_MODULUS_3) {
        // Subtract modulus
        uint64_t borrow = 0;
        for (int i = 0; i < 4; i++) {
            uint64_t diff = result.limbs[i] - ((i == 0) ? BN254_FQ_MODULUS_0 : 
                                              (i == 1) ? BN254_FQ_MODULUS_1 :
                                              (i == 2) ? BN254_FQ_MODULUS_2 : BN254_FQ_MODULUS_3) - borrow;
            result.limbs[i] = diff;
            borrow = (diff > result.limbs[i]) ? 1 : 0;
        }
    }
    
    return result;
}

__device__ __forceinline__ bn254_fq_t bn254_fq_sub(const bn254_fq_t* a, const bn254_fq_t* b) {
    bn254_fq_t result;
    uint64_t borrow = 0;
    
    // Subtract limbs with borrow
    for (int i = 0; i < 4; i++) {
        uint64_t diff = a->limbs[i] - b->limbs[i] - borrow;
        result.limbs[i] = diff;
        borrow = (diff > a->limbs[i]) ? 1 : 0;
    }
    
    // Add modulus if result is negative
    if (borrow) {
        uint64_t carry = 0;
        for (int i = 0; i < 4; i++) {
            uint64_t sum = result.limbs[i] + ((i == 0) ? BN254_FQ_MODULUS_0 : 
                                             (i == 1) ? BN254_FQ_MODULUS_1 :
                                             (i == 2) ? BN254_FQ_MODULUS_2 : BN254_FQ_MODULUS_3) + carry;
            result.limbs[i] = sum;
            carry = (sum < result.limbs[i]) ? 1 : 0;
        }
    }
    
    return result;
}

__device__ __forceinline__ bn254_fq_t bn254_fq_mul(const bn254_fq_t* a, const bn254_fq_t* b) {
    // Simplified multiplication - in practice, you'd use proper field multiplication
    bn254_fq_t result = bn254_fq_zero();
    
    // For now, just multiply the first limb (simplified)
    uint64_t product = a->limbs[0] * b->limbs[0];
    result.limbs[0] = product & 0xFFFFFFFFFFFFFFFFULL;
    if (product >> 32) {
        result.limbs[1] = product >> 32;
    }
    
    return result;
}

__device__ __forceinline__ bn254_fq_t bn254_fq_inv(const bn254_fq_t* a) {
    // Simplified inversion - placeholder
    return bn254_fq_one();
}

__device__ __forceinline__ bn254_fq_t bn254_fq_neg(const bn254_fq_t* a) {
    bn254_fq_t zero = bn254_fq_zero();
    return bn254_fq_sub(&zero, a);
}

// G1 point arithmetic functions
__device__ __forceinline__ bn254_g1_projective_t bn254_g1_add(const bn254_g1_projective_t* a, const bn254_g1_projective_t* b) {
    // Simplified point addition - in practice, you'd use proper elliptic curve addition
    bn254_g1_projective_t result;
    
    // For now, just add the coordinates (placeholder)
    result.x = bn254_fq_add(&a->x, &b->x);
    result.y = bn254_fq_add(&a->y, &b->y);
    result.z = bn254_fq_add(&a->z, &b->z);
    
    return result;
}

__device__ __forceinline__ bn254_g1_projective_t bn254_g1_sub(const bn254_g1_projective_t* a, const bn254_g1_projective_t* b) {
    // Simplified point subtraction
    bn254_g1_projective_t result;
    
    result.x = bn254_fq_sub(&a->x, &b->x);
    result.y = bn254_fq_sub(&a->y, &b->y);
    result.z = bn254_fq_sub(&a->z, &b->z);
    
    return result;
}

__device__ __forceinline__ bn254_g1_projective_t bn254_g1_mul_scalar(const bn254_g1_projective_t* point, const bn254_fr_t* scalar) {
    // Simplified scalar multiplication - in practice, you'd use proper point multiplication
    bn254_g1_projective_t result = *point;
    
    // For now, just return the point (placeholder)
    // In practice, you'd implement proper scalar multiplication using binary method or windowing
    
    return result;
}

__device__ __forceinline__ bn254_g1_affine_t bn254_g1_to_affine(const bn254_g1_projective_t* point) {
    bn254_g1_affine_t result;
    
    // Simplified conversion - in practice, you'd divide by z coordinate
    result.x = point->x;
    result.y = point->y;
    
    return result;
}

// G2 point arithmetic functions
__device__ __forceinline__ bn254_g2_projective_t bn254_g2_add(const bn254_g2_projective_t* a, const bn254_g2_projective_t* b) {
    bn254_g2_projective_t result;
    
    // Add Fq2 coordinates using real BN254 arithmetic
    result.x.c0 = bn254_fq_add(&a->x.c0, &b->x.c0);
    result.x.c1 = bn254_fq_add(&a->x.c1, &b->x.c1);
    result.y.c0 = bn254_fq_add(&a->y.c0, &b->y.c0);
    result.y.c1 = bn254_fq_add(&a->y.c1, &b->y.c1);
    result.z.c0 = bn254_fq_add(&a->z.c0, &b->z.c0);
    result.z.c1 = bn254_fq_add(&a->z.c1, &b->z.c1);
    
    return result;
}

__device__ __forceinline__ bn254_g2_projective_t bn254_g2_sub(const bn254_g2_projective_t* a, const bn254_g2_projective_t* b) {
    bn254_g2_projective_t result;
    
    // Subtract Fq2 coordinates using real BN254 arithmetic
    result.x.c0 = bn254_fq_sub(&a->x.c0, &b->x.c0);
    result.x.c1 = bn254_fq_sub(&a->x.c1, &b->x.c1);
    result.y.c0 = bn254_fq_sub(&a->y.c0, &b->y.c0);
    result.y.c1 = bn254_fq_sub(&a->y.c1, &b->y.c1);
    result.z.c0 = bn254_fq_sub(&a->z.c0, &b->z.c0);
    result.z.c1 = bn254_fq_sub(&a->z.c1, &b->z.c1);
    
    return result;
}

__device__ __forceinline__ bn254_g2_projective_t bn254_g2_mul_scalar(const bn254_g2_projective_t* point, const bn254_fr_t* scalar) {
    // Simplified scalar multiplication - in practice, you'd use proper point multiplication
    bn254_g2_projective_t result = *point;
    
    // For now, just return the point (placeholder)
    // In practice, you'd implement proper scalar multiplication using binary method or windowing
    // This would involve repeated point doubling and addition based on the scalar bits
    
    return result;
}

__device__ __forceinline__ bn254_g2_affine_t bn254_g2_to_affine(const bn254_g2_projective_t* point) {
    bn254_g2_affine_t result;
    
    // Simplified conversion - in practice, you'd divide by z coordinate
    // For projective to affine: x_affine = x_proj / z_proj, y_affine = y_proj / z_proj
    result.x = point->x;
    result.y = point->y;
    
    return result;
}
