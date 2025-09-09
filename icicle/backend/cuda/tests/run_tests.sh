#!/bin/bash

# Test runner script for Halo2 CUDA Backend
set -e

echo "=========================================="
echo "Halo2 CUDA Backend Test Suite"
echo "=========================================="

# Check if tests are built
if [ ! -f "build/test_halo2_cuda_backend" ]; then
    echo "Tests not built. Building now..."
    ./build_tests.sh
fi

echo ""
echo "Running comprehensive tests..."
echo ""

# Run correctness tests
echo "1. Running Correctness Tests..."
echo "--------------------------------"
if ./build/test_halo2_cuda_backend; then
    echo "✅ Correctness tests passed!"
else
    echo "❌ Correctness tests failed!"
    exit 1
fi

echo ""
echo "2. Running Performance Benchmarks..."
echo "------------------------------------"
if ./build/benchmark_halo2_cuda; then
    echo "✅ Performance benchmarks completed!"
else
    echo "❌ Performance benchmarks failed!"
    exit 1
fi

echo ""
echo "3. Running CTest..."
echo "-------------------"
if ctest --verbose; then
    echo "✅ CTest passed!"
else
    echo "❌ CTest failed!"
    exit 1
fi

echo ""
echo "=========================================="
echo "All tests completed successfully! 🎉"
echo "The Halo2 CUDA backend is working correctly!"
echo "=========================================="
