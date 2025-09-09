#!/bin/bash

# Build script for Halo2 CUDA Backend Tests
set -e

echo "Building Halo2 CUDA Backend Tests..."

# Create build directory
mkdir -p build
cd build

# Configure with CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build the tests
make -j$(nproc)

echo "Tests built successfully!"
echo ""
echo "To run the tests:"
echo "  ./test_halo2_cuda_backend"
echo "  ./benchmark_halo2_cuda"
echo ""
echo "To run with CTest:"
echo "  ctest --verbose"
