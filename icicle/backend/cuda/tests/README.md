# Halo2 CUDA Backend Tests

This directory contains comprehensive tests for the Halo2 CUDA backend implementation.

## Test Structure

### 1. Correctness Tests (`test_halo2_cuda_backend.cu`)
- **Field Arithmetic Tests**: Test BN254 field operations (add, sub, mul, inv, neg)
- **G1 Curve Arithmetic Tests**: Test BN254 G1 point operations (add, sub, mul_scalar, to_affine)
- **G2 Curve Arithmetic Tests**: Test BN254 G2 point operations (add, sub, mul_scalar, to_affine)
- **Field Vector Operations Tests**: Test vectorized field operations
- **Field Correctness Tests**: Test basic field properties and correctness

### 2. Performance Benchmarks (`benchmark_halo2_cuda.cu`)
- **Field Arithmetic Benchmarks**: Performance measurement of field operations
- **G1 Curve Arithmetic Benchmarks**: Performance measurement of G1 operations
- **G2 Curve Arithmetic Benchmarks**: Performance measurement of G2 operations
- **Field Vector Operations Benchmarks**: Performance measurement of vector operations

## Building and Running Tests

### Prerequisites
- CUDA Toolkit (11.0 or later)
- CMake (3.18 or later)
- GCC/G++ compiler

### Build Tests
```bash
./build_tests.sh
```

### Run All Tests
```bash
./run_tests.sh
```

### Run Individual Tests
```bash
# Correctness tests
./build/test_halo2_cuda_backend

# Performance benchmarks
./build/benchmark_halo2_cuda

# CTest
ctest --verbose
```

## Test Configuration

### Test Parameters
- **Test Size**: 1,024 elements for basic operations
- **MSM Size**: 512 elements for multi-scalar multiplication
- **Benchmark Size**: 10,000 elements for performance tests
- **MSM Benchmark Size**: 1,000 elements for MSM performance tests
- **Iterations**: 100 iterations for performance benchmarks

### Performance Metrics
- **Operations per second**: Throughput measurement
- **Average execution time**: Latency measurement
- **Memory usage**: Memory efficiency measurement

## Expected Results

### Correctness Tests
All correctness tests should pass, verifying that:
- Field arithmetic operations produce correct results
- Curve arithmetic operations produce correct results
- Vector operations produce correct results
- Basic field properties are maintained

### Performance Benchmarks
Performance benchmarks provide:
- Throughput measurements (operations per second)
- Latency measurements (average execution time)
- Comparison with expected performance targets

## Test Coverage

The test suite covers:
- ✅ Field arithmetic operations (Fr, Fq)
- ✅ G1 curve arithmetic operations
- ✅ G2 curve arithmetic operations
- ✅ Field vector operations
- ✅ Basic correctness verification
- ✅ Performance benchmarking

## Troubleshooting

### Common Issues
1. **CUDA not found**: Ensure CUDA Toolkit is installed and in PATH
2. **Build failures**: Check CMake version and compiler compatibility
3. **Test failures**: Verify CUDA device is available and accessible

### Debug Mode
To run tests in debug mode:
```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
```

## Contributing

When adding new tests:
1. Follow the existing test structure
2. Add appropriate performance benchmarks
3. Update this README with new test descriptions
4. Ensure tests pass on different CUDA architectures

## Performance Targets

Expected performance targets (on modern GPUs):
- Field addition: > 1 billion ops/sec
- Field multiplication: > 100 million ops/sec
- Field inversion: > 10 million ops/sec
- G1 point addition: > 50 million ops/sec
- G1 scalar multiplication: > 5 million ops/sec
- G2 point addition: > 25 million ops/sec
- G2 scalar multiplication: > 2.5 million ops/sec
