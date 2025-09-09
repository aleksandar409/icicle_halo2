# Test configuration for Halo2 CUDA Backend
cmake_minimum_required(VERSION 3.18)

# Find CUDA
find_package(CUDA REQUIRED)

# Set CUDA architecture
set(CUDA_ARCHITECTURES "70;75;80;86")

# Test executable
add_executable(test_halo2_cuda_backend
    test_halo2_cuda_backend.cu
)

# Benchmark executable
add_executable(benchmark_halo2_cuda
    benchmark_halo2_cuda.cu
)

# Set CUDA properties
set_target_properties(test_halo2_cuda_backend PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

set_target_properties(benchmark_halo2_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

# Include directories
target_include_directories(test_halo2_cuda_backend PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
)

# Include directories for benchmark
target_include_directories(benchmark_halo2_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
)

# Link libraries
target_link_libraries(test_halo2_cuda_backend
    ${CUDA_LIBRARIES}
)

target_link_libraries(benchmark_halo2_cuda
    ${CUDA_LIBRARIES}
)

# CUDA compilation flags
set_target_properties(test_halo2_cuda_backend PROPERTIES
    CUDA_NVCC_FLAGS "--device-link;-Xptxas=-w"
)

set_target_properties(benchmark_halo2_cuda PROPERTIES
    CUDA_NVCC_FLAGS "--device-link;-Xptxas=-w"
)

# Add test to CTest
enable_testing()
add_test(NAME Halo2CUDABackendTest COMMAND test_halo2_cuda_backend)
