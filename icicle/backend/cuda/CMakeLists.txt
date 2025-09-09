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

# Source files - complete CUDA backend with all operations and real Halo2 arithmetic
set(CUDA_SOURCES
    src/cuda_device_api.cu
    src/field/cuda_mont.cu
    src/field/cuda_vec_ops.cu
    src/msm/cuda_msm.cu
    src/msm/cuda_msm_g2.cu
    src/msm/halo2_msm_specializations.cu
    src/ntt/cuda_ntt.cu
    src/ntt/halo2_ntt_specializations.cu
    src/poly/cuda_poly_ops.cu
    src/commitment/cuda_commitment.cu
    src/constraint/cuda_constraint_eval.cu
)

# Create shared library with explicit CUDA settings
cuda_add_library(icicle_backend_cuda_halo2 SHARED ${CUDA_SOURCES})

# Set output directory and CUDA properties
set_target_properties(icicle_backend_cuda_halo2 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../lib
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

# Link only essential CUDA libraries
target_link_libraries(icicle_backend_cuda_halo2
    ${CUDA_LIBRARIES}
)

# Set CUDA compiler flags to avoid linking issues
set_target_properties(icicle_backend_cuda_halo2 PROPERTIES
    CUDA_NVCC_FLAGS "-O3 -use_fast_math -lineinfo --device-link"
)

# Install target
install(TARGETS icicle_backend_cuda_halo2
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# Add tests if requested
option(BUILD_TESTS "Build tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
