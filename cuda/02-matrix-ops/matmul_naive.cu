/*
 * matmul_naive.cu - Naive Matrix Multiplication
 *
 * Matrix multiplication: C = A * B
 * Where A is MxK, B is KxN, C is MxN
 *
 * Naive approach: Each thread computes ONE element of C
 * - Thread (row, col) computes C[row][col]
 * - Each thread reads one full row of A and one full column of B
 *
 * This is simple but inefficient because:
 * - Each element of A is read N times (once per column of C)
 * - Each element of B is read M times (once per row of C)
 * - Lots of redundant global memory access!
 *
 * Compile: nvcc -O3 -o matmul_naive matmul_naive.cu
 * Run: ./matmul_naive
 */

#include <stdio.h>
#include <stdlib.h>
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
 * Naive matrix multiplication kernel
 *
 * Each thread computes one element of C:
 * C[row][col] = sum(A[row][k] * B[k][col]) for k = 0 to K-1
 *
 * Grid: (ceil(N/BLOCK), ceil(M/BLOCK)) blocks
 * Block: (BLOCK, BLOCK) threads
 */
__global__ void matmul_naive(float* A, float* B, float* C, int M, int N, int K) {
    // Calculate which element this thread computes
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check
    if (row < M && col < N) {
        float sum = 0.0f;

        // Dot product of row from A and column from B
        for (int k = 0; k < K; k++) {
            // A is MxK, stored row-major: A[row][k] = A[row * K + k]
            // B is KxN, stored row-major: B[k][col] = B[k * N + col]
            sum += A[row * K + k] * B[k * N + col];
        }

        // C is MxN: C[row][col] = C[row * N + col]
        C[row * N + col] = sum;
    }
}

/*
 * CPU reference implementation
 */
void matmul_cpu(float* A, float* B, float* C, int M, int N, int K) {
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N; col++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

/*
 * Verify GPU results match CPU results
 */
int verify_results(float* cpu, float* gpu, int M, int N) {
    for (int i = 0; i < M * N; i++) {
        if (fabs(cpu[i] - gpu[i]) > 1e-3) {
            int row = i / N;
            int col = i % N;
            printf("Mismatch at [%d][%d]: CPU=%f, GPU=%f\n",
                   row, col, cpu[i], gpu[i]);
            return 0;
        }
    }
    return 1;
}

int main() {
    printf("=== Naive Matrix Multiplication ===\n\n");

    // Matrix dimensions: A(MxK) * B(KxN) = C(MxN)
    int M = 512;  // Rows of A, rows of C
    int K = 512;  // Cols of A, rows of B
    int N = 512;  // Cols of B, cols of C

    printf("Matrix sizes: A(%dx%d) * B(%dx%d) = C(%dx%d)\n", M, K, K, N, M, N);
    printf("Total FLOPs: %.2f million\n", 2.0 * M * N * K / 1e6);

    // Allocate host memory
    float *h_A, *h_B, *h_C_cpu, *h_C_gpu;
    h_A = (float*)malloc(M * K * sizeof(float));
    h_B = (float*)malloc(K * N * sizeof(float));
    h_C_cpu = (float*)malloc(M * N * sizeof(float));
    h_C_gpu = (float*)malloc(M * N * sizeof(float));

    // Initialize with random values
    srand(42);
    for (int i = 0; i < M * K; i++) h_A[i] = (float)rand() / RAND_MAX;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)rand() / RAND_MAX;

    // CPU computation
    printf("\nRunning CPU matmul...\n");
    clock_t cpu_start = clock();
    matmul_cpu(h_A, h_B, h_C_cpu, M, N, K);
    clock_t cpu_end = clock();
    float cpu_time = (float)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000;
    printf("CPU time: %.2f ms\n", cpu_time);

    // Allocate device memory
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice));

    // Setup kernel launch parameters
    dim3 block_size(16, 16);  // 16x16 = 256 threads per block
    dim3 grid_size((N + block_size.x - 1) / block_size.x,
                   (M + block_size.y - 1) / block_size.y);

    printf("\nLaunch config: Grid(%d, %d), Block(%d, %d)\n",
           grid_size.x, grid_size.y, block_size.x, block_size.y);

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm up
    matmul_naive<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    CUDA_CHECK(cudaEventRecord(start));
    matmul_naive<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_time;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_time, start, stop));
    printf("GPU time: %.2f ms\n", gpu_time);

    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify
    printf("\nVerifying results... ");
    if (verify_results(h_C_cpu, h_C_gpu, M, N)) {
        printf("PASSED!\n");
    } else {
        printf("FAILED!\n");
    }

    // Performance metrics
    float gflops = 2.0 * M * N * K / (gpu_time / 1000.0) / 1e9;
    printf("\n=== Performance ===\n");
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("Speedup: %.2fx\n", cpu_time / gpu_time);
    printf("GPU GFLOP/s: %.2f\n", gflops);

    printf("\n** Note: This naive version is inefficient. **\n");
    printf("** See matmul_tiled.cu for 10-50x speedup! **\n");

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
