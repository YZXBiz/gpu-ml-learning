/*
 * vector_add.cu - Parallel Vector Addition
 *
 * The "hello world" of parallel computing: adding two vectors element-wise.
 * This demonstrates how CUDA parallelizes embarrassingly parallel tasks.
 *
 * On CPU: loop through N elements sequentially
 * On GPU: N threads execute simultaneously, each handling one element
 *
 * Compile: nvcc -o vector_add vector_add.cu
 * Run: ./vector_add
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

/*
 * GPU kernel for vector addition
 *
 * Each thread computes ONE element: C[i] = A[i] + B[i]
 * With N threads running in parallel, all N additions happen "simultaneously"
 */
__global__ void vector_add_kernel(float* A, float* B, float* C, int n) {
    // Global thread index
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check (crucial when n is not a multiple of block size)
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

/*
 * CPU version for comparison
 */
void vector_add_cpu(float* A, float* B, float* C, int n) {
    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

/*
 * Verify GPU results match CPU results
 */
int verify_results(float* cpu_result, float* gpu_result, int n) {
    for (int i = 0; i < n; i++) {
        if (fabs(cpu_result[i] - gpu_result[i]) > 1e-5) {
            printf("Mismatch at index %d: CPU=%f, GPU=%f\n",
                   i, cpu_result[i], gpu_result[i]);
            return 0;
        }
    }
    return 1;
}

int main() {
    printf("=== Vector Addition: CPU vs GPU ===\n\n");

    // Problem size - try different values!
    int n = 1 << 20;  // 1 million elements
    printf("Vector size: %d elements (%.2f MB each)\n", n, n * sizeof(float) / 1e6);

    // Host memory allocation
    float *h_A, *h_B, *h_C_cpu, *h_C_gpu;
    h_A = (float*)malloc(n * sizeof(float));
    h_B = (float*)malloc(n * sizeof(float));
    h_C_cpu = (float*)malloc(n * sizeof(float));
    h_C_gpu = (float*)malloc(n * sizeof(float));

    // Initialize vectors with random values
    srand(42);
    for (int i = 0; i < n; i++) {
        h_A[i] = (float)rand() / RAND_MAX;
        h_B[i] = (float)rand() / RAND_MAX;
    }

    // ========== CPU Version ==========
    clock_t cpu_start = clock();
    vector_add_cpu(h_A, h_B, h_C_cpu, n);
    clock_t cpu_end = clock();
    float cpu_time = (float)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000;
    printf("\nCPU time: %.3f ms\n", cpu_time);

    // ========== GPU Version ==========
    float *d_A, *d_B, *d_C;

    // Allocate device memory
    CUDA_CHECK(cudaMalloc(&d_A, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, n * sizeof(float)));

    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Copy data to GPU (this is often the bottleneck!)
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float copy_to_time;
    CUDA_CHECK(cudaEventElapsedTime(&copy_to_time, start, stop));
    printf("GPU copy to device: %.3f ms\n", copy_to_time);

    // Launch kernel
    int threads_per_block = 256;  // Common choice: 128, 256, or 512
    int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    printf("Launching %d blocks x %d threads = %d total threads\n",
           num_blocks, threads_per_block, num_blocks * threads_per_block);

    CUDA_CHECK(cudaEventRecord(start));
    vector_add_kernel<<<num_blocks, threads_per_block>>>(d_A, d_B, d_C, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float kernel_time;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_time, start, stop));
    printf("GPU kernel time: %.3f ms\n", kernel_time);

    // Copy results back to CPU
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float copy_from_time;
    CUDA_CHECK(cudaEventElapsedTime(&copy_from_time, start, stop));
    printf("GPU copy from device: %.3f ms\n", copy_from_time);

    float total_gpu_time = copy_to_time + kernel_time + copy_from_time;
    printf("GPU total time: %.3f ms\n", total_gpu_time);

    // Verify results
    printf("\nVerifying results... ");
    if (verify_results(h_C_cpu, h_C_gpu, n)) {
        printf("PASSED!\n");
    } else {
        printf("FAILED!\n");
    }

    // Performance comparison
    printf("\n=== Performance Summary ===\n");
    printf("CPU time: %.3f ms\n", cpu_time);
    printf("GPU time (kernel only): %.3f ms\n", kernel_time);
    printf("GPU time (with memory transfer): %.3f ms\n", total_gpu_time);
    printf("Speedup (kernel only): %.2fx\n", cpu_time / kernel_time);
    printf("Speedup (total): %.2fx\n", cpu_time / total_gpu_time);

    printf("\n** Note: For simple operations like vector add, memory transfer\n");
    printf("   often dominates. GPU shines for compute-heavy operations! **\n");

    // Cleanup
    free(h_A);
    free(h_B);
    free(h_C_cpu);
    free(h_C_gpu);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
