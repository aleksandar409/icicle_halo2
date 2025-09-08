#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <iostream>

#include "backend_api.h"

// CUDA device API implementation
static void* cuda_allocate_memory(size_t size) {
    void* ptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) {
        std::cerr << "CUDA memory allocation failed: " << cudaGetErrorString(err) << std::endl;
        return nullptr;
    }
    return ptr;
}

static void cuda_free_memory(void* ptr) {
    if (ptr) {
        cudaError_t err = cudaFree(ptr);
        if (err != cudaSuccess) {
            std::cerr << "CUDA memory free failed: " << cudaGetErrorString(err) << std::endl;
        }
    }
}

static void cuda_memset(void* ptr, int value, size_t size) {
    cudaError_t err = cudaMemset(ptr, value, size);
    if (err != cudaSuccess) {
        std::cerr << "CUDA memset failed: " << cudaGetErrorString(err) << std::endl;
    }
}

static void cuda_copy(void* dst, const void* src, size_t size) {
    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyDefault);
    if (err != cudaSuccess) {
        std::cerr << "CUDA memcpy failed: " << cudaGetErrorString(err) << std::endl;
    }
}

static void cuda_copy_async(void* dst, const void* src, size_t size, void* stream) {
    cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    cudaError_t err = cudaMemcpyAsync(dst, src, size, cudaMemcpyDefault, cuda_stream);
    if (err != cudaSuccess) {
        std::cerr << "CUDA memcpy async failed: " << cudaGetErrorString(err) << std::endl;
    }
}

static void* cuda_create_stream(void) {
    cudaStream_t stream;
    cudaError_t err = cudaStreamCreate(&stream);
    if (err != cudaSuccess) {
        std::cerr << "CUDA stream creation failed: " << cudaGetErrorString(err) << std::endl;
        return nullptr;
    }
    return static_cast<void*>(stream);
}

static void cuda_destroy_stream(void* stream) {
    if (stream) {
        cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
        cudaError_t err = cudaStreamDestroy(cuda_stream);
        if (err != cudaSuccess) {
            std::cerr << "CUDA stream destruction failed: " << cudaGetErrorString(err) << std::endl;
        }
    }
}

static void cuda_synchronize(void* stream) {
    if (stream) {
        cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
        cudaError_t err = cudaStreamSynchronize(cuda_stream);
        if (err != cudaSuccess) {
            std::cerr << "CUDA stream synchronization failed: " << cudaGetErrorString(err) << std::endl;
        }
    } else {
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::cerr << "CUDA device synchronization failed: " << cudaGetErrorString(err) << std::endl;
        }
    }
}

static int cuda_get_device_count(void) {
    int count;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        std::cerr << "CUDA get device count failed: " << cudaGetErrorString(err) << std::endl;
        return 0;
    }
    return count;
}

static int cuda_get_device(void) {
    int device;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) {
        std::cerr << "CUDA get device failed: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }
    return device;
}

static void cuda_set_device(int device_id) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        std::cerr << "CUDA set device failed: " << cudaGetErrorString(err) << std::endl;
    }
}

// Halo2 specific operations (placeholder implementations)
static int cuda_poly_commit(const void* coeffs, size_t len, void* commitment, void* stream) {
    // TODO: Implement polynomial commitment
    std::cout << "CUDA polynomial commitment not yet implemented" << std::endl;
    return 0;
}

static int cuda_poly_evaluate(const void* coeffs, size_t len, const void* point, void* result, void* stream) {
    // TODO: Implement polynomial evaluation
    std::cout << "CUDA polynomial evaluation not yet implemented" << std::endl;
    return 0;
}

static int cuda_poly_batch_invert(void* coeffs, size_t len, void* stream) {
    // TODO: Implement batch inversion
    std::cout << "CUDA batch inversion not yet implemented" << std::endl;
    return 0;
}

static int cuda_constraint_eval(const void* advice, const void* instance, const void* fixed,
                               const void* challenges, size_t num_constraints, void* results, void* stream) {
    // TODO: Implement constraint evaluation
    std::cout << "CUDA constraint evaluation not yet implemented" << std::endl;
    return 0;
}

static int cuda_lookup_commit(const void* table, size_t len, void* commitment, void* stream) {
    // TODO: Implement lookup commitment
    std::cout << "CUDA lookup commitment not yet implemented" << std::endl;
    return 0;
}

static int cuda_lookup_eval(const void* table, const void* queries, size_t num_queries, void* results, void* stream) {
    // TODO: Implement lookup evaluation
    std::cout << "CUDA lookup evaluation not yet implemented" << std::endl;
    return 0;
}

static int cuda_permutation_commit(const void* values, size_t len, void* commitment, void* stream) {
    // TODO: Implement permutation commitment
    std::cout << "CUDA permutation commitment not yet implemented" << std::endl;
    return 0;
}

static int cuda_permutation_eval(const void* values, const void* challenges, size_t len, void* result, void* stream) {
    // TODO: Implement permutation evaluation
    std::cout << "CUDA permutation evaluation not yet implemented" << std::endl;
    return 0;
}

// Backend registration
static Halo2Backend cuda_backend = {
    .device_api = {
        .allocate_memory = cuda_allocate_memory,
        .free_memory = cuda_free_memory,
        .memset = cuda_memset,
        .copy = cuda_copy,
        .copy_async = cuda_copy_async,
        .create_stream = cuda_create_stream,
        .destroy_stream = cuda_destroy_stream,
        .synchronize = cuda_synchronize,
        .get_device_count = cuda_get_device_count,
        .get_device = cuda_get_device,
        .set_device = cuda_set_device
    },
    .halo2_ops = {
        .poly_commit = cuda_poly_commit,
        .poly_evaluate = cuda_poly_evaluate,
        .poly_batch_invert = cuda_poly_batch_invert,
        .constraint_eval = cuda_constraint_eval,
        .lookup_commit = cuda_lookup_commit,
        .lookup_eval = cuda_lookup_eval,
        .permutation_commit = cuda_permutation_commit,
        .permutation_eval = cuda_permutation_eval
    },
    .name = "CUDA",
    .priority = 100
};

// Global backend registry
static Halo2Backend* backend_registry[10] = {nullptr};
static int num_backends = 0;

extern "C" {

int register_halo2_backend(const Halo2Backend* backend) {
    if (num_backends >= 10) {
        std::cerr << "Backend registry full" << std::endl;
        return -1;
    }
    
    backend_registry[num_backends] = const_cast<Halo2Backend*>(backend);
    num_backends++;
    
    std::cout << "Registered backend: " << backend->name << std::endl;
    return 0;
}

int unregister_halo2_backend(const char* name) {
    for (int i = 0; i < num_backends; i++) {
        if (backend_registry[i] && strcmp(backend_registry[i]->name, name) == 0) {
            // Shift remaining backends
            for (int j = i; j < num_backends - 1; j++) {
                backend_registry[j] = backend_registry[j + 1];
            }
            backend_registry[num_backends - 1] = nullptr;
            num_backends--;
            std::cout << "Unregistered backend: " << name << std::endl;
            return 0;
        }
    }
    return -1;
}

Halo2Backend* get_halo2_backend(const char* name) {
    for (int i = 0; i < num_backends; i++) {
        if (backend_registry[i] && strcmp(backend_registry[i]->name, name) == 0) {
            return backend_registry[i];
        }
    }
    return nullptr;
}

Halo2Backend* get_best_halo2_backend(void) {
    Halo2Backend* best = nullptr;
    int best_priority = -1;
    
    for (int i = 0; i < num_backends; i++) {
        if (backend_registry[i] && backend_registry[i]->priority > best_priority) {
            best = backend_registry[i];
            best_priority = backend_registry[i]->priority;
        }
    }
    
    return best;
}

int init_halo2_cuda_backend(void) {
    // Initialize CUDA
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        std::cerr << "Failed to initialize CUDA device: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }
    
    // Register CUDA backend
    int result = register_halo2_backend(&cuda_backend);
    if (result != 0) {
        std::cerr << "Failed to register CUDA backend" << std::endl;
        return -1;
    }
    
    std::cout << "Halo2 CUDA backend initialized successfully" << std::endl;
    return 0;
}

void cleanup_halo2_cuda_backend(void) {
    // Unregister CUDA backend
    unregister_halo2_backend("CUDA");
    
    // Reset CUDA device
    cudaDeviceReset();
    
    std::cout << "Halo2 CUDA backend cleaned up" << std::endl;
}

} // extern "C"
