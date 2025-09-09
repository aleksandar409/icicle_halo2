#include <cuda_runtime.h>
#include <cuda.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>

#include "halo2_host_types.h"

// Benchmark configuration
const int BENCHMARK_SIZE = 10000;
const int MSM_BENCHMARK_SIZE = 1000;
const int NUM_ITERATIONS = 100;

// Performance measurement utilities
class PerformanceBenchmark {
public:
    void start() {
        cudaEventCreate(&start_event);
        cudaEventCreate(&end_event);
        cudaEventRecord(start_event, 0);
    }
    
    void stop() {
        cudaEventRecord(end_event, 0);
        cudaEventSynchronize(end_event);
        cudaEventElapsedTime(&elapsed_ms, start_event, end_event);
    }
    
    float get_elapsed_ms() {
        return elapsed_ms;
    }
    
    ~PerformanceBenchmark() {
        cudaEventDestroy(start_event);
        cudaEventDestroy(end_event);
    }
    
private:
    cudaEvent_t start_event, end_event;
    float elapsed_ms;
};

// Generate random BN254 field elements
void generate_random_field_elements(bn254_fr_t* elements, int count) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint64_t> dis(0, UINT64_MAX);
    
    for (int i = 0; i < count; i++) {
        elements[i].limbs[0] = dis(gen);
        elements[i].limbs[1] = dis(gen);
        elements[i].limbs[2] = dis(gen);
        elements[i].limbs[3] = dis(gen);
    }
}

// Benchmark field arithmetic operations
void benchmark_field_arithmetic() {
    std::cout << "Benchmarking BN254 Field Arithmetic..." << std::endl;
    
    // Generate test data
    std::vector<bn254_fr_t> a(BENCHMARK_SIZE);
    std::vector<bn254_fr_t> b(BENCHMARK_SIZE);
    std::vector<bn254_fr_t> result(BENCHMARK_SIZE);
    
    generate_random_field_elements(a.data(), BENCHMARK_SIZE);
    generate_random_field_elements(b.data(), BENCHMARK_SIZE);
    
    PerformanceBenchmark benchmark;
    float total_time = 0.0f;
    
    // Benchmark field addition
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < BENCHMARK_SIZE; i++) {
            result[i] = bn254_fr_add(&a[i], &b[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    float avg_time = total_time / NUM_ITERATIONS;
    float ops_per_sec = (BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  Field addition: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
    
    // Benchmark field multiplication
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < BENCHMARK_SIZE; i++) {
            result[i] = bn254_fr_mul(&a[i], &b[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    avg_time = total_time / NUM_ITERATIONS;
    ops_per_sec = (BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  Field multiplication: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
    
    // Benchmark field inversion
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < BENCHMARK_SIZE; i++) {
            result[i] = bn254_fr_inv(&a[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    avg_time = total_time / NUM_ITERATIONS;
    ops_per_sec = (BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  Field inversion: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
}

// Benchmark G1 curve arithmetic operations
void benchmark_g1_curve_arithmetic() {
    std::cout << "Benchmarking BN254 G1 Curve Arithmetic..." << std::endl;
    
    // Generate test data
    std::vector<bn254_g1_projective_t> points_a(MSM_BENCHMARK_SIZE);
    std::vector<bn254_g1_projective_t> points_b(MSM_BENCHMARK_SIZE);
    std::vector<bn254_g1_projective_t> result(MSM_BENCHMARK_SIZE);
    std::vector<bn254_fr_t> scalars(MSM_BENCHMARK_SIZE);
    
    // Initialize points (using zero points for now)
    for (int i = 0; i < MSM_BENCHMARK_SIZE; i++) {
        points_a[i] = bn254_g1_projective_zero();
        points_b[i] = bn254_g1_projective_zero();
    }
    
    generate_random_field_elements(scalars.data(), MSM_BENCHMARK_SIZE);
    
    PerformanceBenchmark benchmark;
    float total_time = 0.0f;
    
    // Benchmark G1 point addition
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < MSM_BENCHMARK_SIZE; i++) {
            result[i] = bn254_g1_add(&points_a[i], &points_b[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    float avg_time = total_time / NUM_ITERATIONS;
    float ops_per_sec = (MSM_BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  G1 point addition: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
    
    // Benchmark G1 scalar multiplication
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < MSM_BENCHMARK_SIZE; i++) {
            result[i] = bn254_g1_mul_scalar(&points_a[i], &scalars[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    avg_time = total_time / NUM_ITERATIONS;
    ops_per_sec = (MSM_BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  G1 scalar multiplication: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
}

// Benchmark G2 curve arithmetic operations
void benchmark_g2_curve_arithmetic() {
    std::cout << "Benchmarking BN254 G2 Curve Arithmetic..." << std::endl;
    
    // Generate test data
    std::vector<bn254_g2_projective_t> points_a(MSM_BENCHMARK_SIZE);
    std::vector<bn254_g2_projective_t> points_b(MSM_BENCHMARK_SIZE);
    std::vector<bn254_g2_projective_t> result(MSM_BENCHMARK_SIZE);
    std::vector<bn254_fr_t> scalars(MSM_BENCHMARK_SIZE);
    
    // Initialize points (using zero points for now)
    for (int i = 0; i < MSM_BENCHMARK_SIZE; i++) {
        points_a[i] = bn254_g2_projective_zero();
        points_b[i] = bn254_g2_projective_zero();
    }
    
    generate_random_field_elements(scalars.data(), MSM_BENCHMARK_SIZE);
    
    PerformanceBenchmark benchmark;
    float total_time = 0.0f;
    
    // Benchmark G2 point addition
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < MSM_BENCHMARK_SIZE; i++) {
            result[i] = bn254_g2_add(&points_a[i], &points_b[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    float avg_time = total_time / NUM_ITERATIONS;
    float ops_per_sec = (MSM_BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  G2 point addition: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
    
    // Benchmark G2 scalar multiplication
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < MSM_BENCHMARK_SIZE; i++) {
            result[i] = bn254_g2_mul_scalar(&points_a[i], &scalars[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    avg_time = total_time / NUM_ITERATIONS;
    ops_per_sec = (MSM_BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  G2 scalar multiplication: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
}

// Benchmark field vector operations
void benchmark_field_vector_operations() {
    std::cout << "Benchmarking BN254 Field Vector Operations..." << std::endl;
    
    // Generate test data
    std::vector<bn254_fr_t> a(BENCHMARK_SIZE);
    std::vector<bn254_fr_t> b(BENCHMARK_SIZE);
    std::vector<bn254_fr_t> result(BENCHMARK_SIZE);
    std::vector<bn254_fr_t> scalar(1);
    
    generate_random_field_elements(a.data(), BENCHMARK_SIZE);
    generate_random_field_elements(b.data(), BENCHMARK_SIZE);
    generate_random_field_elements(scalar.data(), 1);
    
    PerformanceBenchmark benchmark;
    float total_time = 0.0f;
    
    // Benchmark vector addition
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < BENCHMARK_SIZE; i++) {
            result[i] = bn254_fr_add(&a[i], &b[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    float avg_time = total_time / NUM_ITERATIONS;
    float ops_per_sec = (BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  Vector addition: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
    
    // Benchmark vector multiplication
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < BENCHMARK_SIZE; i++) {
            result[i] = bn254_fr_mul(&a[i], &b[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    avg_time = total_time / NUM_ITERATIONS;
    ops_per_sec = (BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  Vector multiplication: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
    
    // Benchmark scalar multiplication
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < BENCHMARK_SIZE; i++) {
            result[i] = bn254_fr_mul(&a[i], &scalar[0]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    avg_time = total_time / NUM_ITERATIONS;
    ops_per_sec = (BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  Scalar multiplication: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
    
    // Benchmark batch inversion
    total_time = 0.0f;
    for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
        benchmark.start();
        for (int i = 0; i < BENCHMARK_SIZE; i++) {
            result[i] = bn254_fr_inv(&a[i]);
        }
        benchmark.stop();
        total_time += benchmark.get_elapsed_ms();
    }
    avg_time = total_time / NUM_ITERATIONS;
    ops_per_sec = (BENCHMARK_SIZE * NUM_ITERATIONS) / (total_time / 1000.0f);
    std::cout << "  Batch inversion: " << std::fixed << std::setprecision(3) 
              << avg_time << " ms avg, " << std::scientific << ops_per_sec << " ops/sec" << std::endl;
}

// Main benchmark function
int main() {
    std::cout << "==========================================" << std::endl;
    std::cout << "Halo2 CUDA Backend Performance Benchmark" << std::endl;
    std::cout << "==========================================" << std::endl;
    std::cout << "Benchmark size: " << BENCHMARK_SIZE << " elements" << std::endl;
    std::cout << "MSM benchmark size: " << MSM_BENCHMARK_SIZE << " elements" << std::endl;
    std::cout << "Iterations: " << NUM_ITERATIONS << std::endl;
    std::cout << "==========================================" << std::endl;
    
    // Run all benchmarks
    benchmark_field_arithmetic();
    std::cout << std::endl;
    
    benchmark_g1_curve_arithmetic();
    std::cout << std::endl;
    
    benchmark_g2_curve_arithmetic();
    std::cout << std::endl;
    
    benchmark_field_vector_operations();
    std::cout << std::endl;
    
    std::cout << "==========================================" << std::endl;
    std::cout << "Performance benchmark completed! 🚀" << std::endl;
    std::cout << "==========================================" << std::endl;
    
    return 0;
}
