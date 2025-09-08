#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Device API functions
typedef struct {
    void* (*allocate_memory)(size_t size);
    void (*free_memory)(void* ptr);
    void (*memset)(void* ptr, int value, size_t size);
    void (*copy)(void* dst, const void* src, size_t size);
    void (*copy_async)(void* dst, const void* src, size_t size, void* stream);
    void* (*create_stream)(void);
    void (*destroy_stream)(void* stream);
    void (*synchronize)(void* stream);
    int (*get_device_count)(void);
    int (*get_device)(void);
    void (*set_device)(int device_id);
} DeviceAPI;

// Halo2 specific operations
typedef struct {
    // Polynomial operations
    int (*poly_commit)(const void* coeffs, size_t len, void* commitment, void* stream);
    int (*poly_evaluate)(const void* coeffs, size_t len, const void* point, void* result, void* stream);
    int (*poly_batch_invert)(void* coeffs, size_t len, void* stream);
    
    // Constraint evaluation
    int (*constraint_eval)(const void* advice, const void* instance, const void* fixed,
                          const void* challenges, size_t num_constraints, void* results, void* stream);
    
    // Lookup operations
    int (*lookup_commit)(const void* table, size_t len, void* commitment, void* stream);
    int (*lookup_eval)(const void* table, const void* queries, size_t num_queries, void* results, void* stream);
    
    // Permutation operations
    int (*permutation_commit)(const void* values, size_t len, void* commitment, void* stream);
    int (*permutation_eval)(const void* values, const void* challenges, size_t len, void* result, void* stream);
} Halo2Operations;

// Backend registration
typedef struct {
    DeviceAPI device_api;
    Halo2Operations halo2_ops;
    const char* name;
    int priority;
} Halo2Backend;

// Registration functions
int register_halo2_backend(const Halo2Backend* backend);
int unregister_halo2_backend(const char* name);
Halo2Backend* get_halo2_backend(const char* name);
Halo2Backend* get_best_halo2_backend(void);

// Utility functions
int init_halo2_cuda_backend(void);
void cleanup_halo2_cuda_backend(void);

#ifdef __cplusplus
}
#endif
