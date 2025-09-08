cmake_minimum_required(VERSION 3.18)

project(icicle_backend_cuda_halo2)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)
enable_language(CUDA)

# Set CUDA architecture
set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../include)

# CUDA specific includes
include_directories(${CUDA_INCLUDE_DIRS})

# Source files
set(CUDA_SOURCES
    src/cuda_device_api.cu
    src/field/cuda_mont.cu
    src/field/cuda_vec_ops.cu
    src/curve/cuda_mont.cu
    src/msm/cuda_msm.cu
    src/msm/cuda_msm_g2.cu
    src/ntt/cuda_ntt.cu
    src/poly/cuda_poly_ops.cu
    src/commitment/cuda_commitment.cu
    src/constraint/cuda_constraint_eval.cu
)

# Create shared library
cuda_add_library(icicle_backend_cuda_halo2 SHARED ${CUDA_SOURCES})

# Set output directory
set_target_properties(icicle_backend_cuda_halo2 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../lib
    CUDA_SEPARABLE_COMPILATION ON
)

# Link CUDA libraries
target_link_libraries(icicle_backend_cuda_halo2
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_CURAND_LIBRARIES}
)

# Compiler flags
set_target_properties(icicle_backend_cuda_halo2 PROPERTIES
    CUDA_NVCC_FLAGS "-O3 -use_fast_math -lineinfo"
)

# Install target
install(TARGETS icicle_backend_cuda_halo2
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
