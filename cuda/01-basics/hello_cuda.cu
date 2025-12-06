/*
 * hello_cuda.cu - Your First CUDA Program
 *
 * This program demonstrates the fundamental concepts of CUDA:
 * - Kernel functions (__global__)
 * - Thread and block indexing
 * - Kernel launch syntax <<<blocks, threads>>>
 *
 * Compile: nvcc -o hello_cuda hello_cuda.cu
 * Run: ./hello_cuda
 */

#include <stdio.h>

// CUDA error checking macro - use this EVERYWHERE
#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

/*
 * __global__ marks this as a KERNEL function that runs on GPU.
 *
 * Key concepts:
 * - blockIdx: which block this thread belongs to (0, 1, 2, ...)
 * - threadIdx: thread's position within its block (0, 1, 2, ...)
 * - blockDim: how many threads per block
 * - gridDim: how many blocks in the grid
 */
__global__ void hello_kernel() {
    // Calculate global thread ID
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    printf("Hello from GPU! Block %d, Thread %d (Global ID: %d)\n",
           blockIdx.x, threadIdx.x, global_id);
}

/*
 * A more practical kernel: each thread computes something based on its ID
 */
__global__ void compute_squares(int* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check - critical for avoiding out-of-bounds access
    if (idx < n) {
        output[idx] = idx * idx;
    }
}

int main() {
    printf("=== CUDA Hello World ===\n\n");

    // Check CUDA device
    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    printf("Found %d CUDA device(s)\n", device_count);

    if (device_count == 0) {
        printf("No CUDA devices found! Exiting.\n");
        return 1;
    }

    // Get device properties
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s\n", prop.name);
    printf("Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
    printf("Max blocks per grid: %d\n\n", prop.maxGridSize[0]);

    // Example 1: Simple hello from GPU
    printf("--- Example 1: Hello from GPU ---\n");

    // Launch with 2 blocks of 4 threads each = 8 threads total
    // Syntax: kernel<<<num_blocks, threads_per_block>>>()
    hello_kernel<<<2, 4>>>();

    // Wait for GPU to finish
    CUDA_CHECK(cudaDeviceSynchronize());

    // Example 2: Compute squares in parallel
    printf("\n--- Example 2: Computing Squares in Parallel ---\n");

    int n = 10;
    int* d_output;  // d_ prefix = device (GPU) memory
    int* h_output;  // h_ prefix = host (CPU) memory

    // Allocate host memory
    h_output = (int*)malloc(n * sizeof(int));

    // Allocate device memory
    CUDA_CHECK(cudaMalloc(&d_output, n * sizeof(int)));

    // Launch kernel: ceil(n / 256) blocks, 256 threads per block
    int threads_per_block = 256;
    int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    compute_squares<<<num_blocks, threads_per_block>>>(d_output, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy results back to CPU
    CUDA_CHECK(cudaMemcpy(h_output, d_output, n * sizeof(int), cudaMemcpyDeviceToHost));

    // Print results
    printf("Squares computed on GPU:\n");
    for (int i = 0; i < n; i++) {
        printf("%d^2 = %d\n", i, h_output[i]);
    }

    // Free memory
    free(h_output);
    CUDA_CHECK(cudaFree(d_output));

    printf("\nDone!\n");
    return 0;
}
