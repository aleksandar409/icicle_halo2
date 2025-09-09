#!/bin/bash

# Build script for Halo2 CUDA backend

set -e

echo "Building Halo2 CUDA backend..."

# Check if CUDA is available
if ! command -v nvcc &> /dev/null; then
    echo "Error: nvcc not found. Please install CUDA toolkit."
    exit 1
fi

# Check CUDA version
CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/')
echo "CUDA version: $CUDA_VERSION"

# Create build directory
BUILD_DIR="build"
mkdir -p $BUILD_DIR
cd $BUILD_DIR

# Configure CMake
echo "Configuring CMake..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="70;75;80;86" \
    -DCMAKE_CUDA_COMPILER=nvcc \
    -DCMAKE_CXX_COMPILER=g++ \
    -DBUILD_TESTS=ON

# Build
echo "Building..."
make -j$(nproc)

# Check if build was successful
if [ $? -eq 0 ]; then
    echo "Build successful!"
    echo "Library location: $(pwd)/libicicle_backend_cuda_halo2.so"
else
    echo "Build failed!"
    exit 1
fi

# Run tests if available
if [ -f "tests/test_halo2_cuda_backend" ]; then
    echo "Running correctness tests..."
    ./tests/test_halo2_cuda_backend
fi

if [ -f "tests/benchmark_halo2_cuda" ]; then
    echo "Running performance benchmarks..."
    ./tests/benchmark_halo2_cuda
fi

echo "Build complete!"
