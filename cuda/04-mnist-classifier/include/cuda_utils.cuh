/*
 * cuda_utils.cuh - CUDA Utility Functions and Macros
 *
 * Common utilities used throughout the MNIST classifier.
 */

#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// ============================================================
// Error Checking
// ============================================================

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

// ============================================================
// Memory Allocation Helpers
// ============================================================

inline float* cuda_malloc_float(size_t n) {
    float* ptr;
    CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
    return ptr;
}

inline int* cuda_malloc_int(size_t n) {
    int* ptr;
    CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(int)));
    return ptr;
}

inline void cuda_memcpy_to_device(float* dst, const float* src, size_t n) {
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
}

inline void cuda_memcpy_to_host(float* dst, const float* src, size_t n) {
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
}

inline void cuda_memcpy_int_to_device(int* dst, const int* src, size_t n) {
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(int), cudaMemcpyHostToDevice));
}

inline void cuda_memcpy_int_to_host(int* dst, const int* src, size_t n) {
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(int), cudaMemcpyDeviceToHost));
}

// ============================================================
// Random Initialization
// ============================================================

// Xavier/Glorot initialization scale
inline float xavier_scale(int fan_in, int fan_out) {
    return sqrtf(2.0f / (float)(fan_in + fan_out));
}

// He initialization scale (for ReLU)
inline float he_scale(int fan_in) {
    return sqrtf(2.0f / (float)fan_in);
}

// ============================================================
// Timing Utilities
// ============================================================

struct CudaTimer {
    cudaEvent_t start, stop;

    void create() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    void destroy() {
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    void record_start() {
        CUDA_CHECK(cudaEventRecord(start));
    }

    void record_stop() {
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
    }

    float elapsed_ms() {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

// ============================================================
// Common Kernel Launch Configurations
// ============================================================

#define BLOCK_SIZE_1D 256
#define TILE_SIZE 16

inline dim3 get_grid_1d(int n, int block_size = BLOCK_SIZE_1D) {
    return dim3((n + block_size - 1) / block_size);
}

inline dim3 get_grid_2d(int rows, int cols, int tile_size = TILE_SIZE) {
    return dim3((cols + tile_size - 1) / tile_size,
                (rows + tile_size - 1) / tile_size);
}

#endif // CUDA_UTILS_CUH
