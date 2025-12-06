/*
 * matmul_tiled.cu - Optimized Tiled Matrix Multiplication
 *
 * THE KEY OPTIMIZATION in GPU computing!
 *
 * Problem with naive approach:
 * - Each thread reads a full row of A (K reads from global memory)
 * - Each thread reads a full column of B (K reads from global memory)
 * - Adjacent threads read overlapping data but don't share it
 *
 * Solution: Tiling with Shared Memory
 * - Divide matrices into small tiles (e.g., 16x16)
 * - Load tile into fast shared memory
 * - All threads in block share the loaded data
 * - Massive reduction in global memory access!
 *
 * Memory access comparison (for MxK x KxN matmul):
 * - Naive: 2*M*N*K global memory reads
 * - Tiled: 2*M*N*K/TILE global memory reads (TILE=16 → 16x fewer!)
 *
 * Compile: nvcc -O3 -o matmul_tiled matmul_tiled.cu
 * Run: ./matmul_tiled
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

#define TILE_SIZE 16

/*
 * Tiled matrix multiplication kernel
 *
 * The idea:
 * 1. Each block computes a TILE_SIZE x TILE_SIZE tile of C
 * 2. Loop through tiles of A (horizontally) and B (vertically)
 * 3. For each tile pair:
 *    a. Load tile of A into shared memory
 *    b. Load tile of B into shared memory
 *    c. __syncthreads() to ensure all data is loaded
 *    d. Each thread computes its partial dot product
 *    e. __syncthreads() before loading next tile
 * 4. Write final result to global memory
 */
__global__ void matmul_tiled(float* A, float* B, float* C, int M, int N, int K) {
    // Shared memory for tiles
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    // Thread's position in the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Global row and column this thread computes
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    // Accumulator for this thread's result
    float sum = 0.0f;

    // Loop over tiles along K dimension
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        // Load tile of A into shared memory
        // Thread (ty, tx) loads A[row][t*TILE + tx]
        int a_col = t * TILE_SIZE + tx;
        if (row < M && a_col < K) {
            As[ty][tx] = A[row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;  // Pad with zeros
        }

        // Load tile of B into shared memory
        // Thread (ty, tx) loads B[t*TILE + ty][col]
        int b_row = t * TILE_SIZE + ty;
        if (b_row < K && col < N) {
            Bs[ty][tx] = B[b_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;  // Pad with zeros
        }

        // Wait for all threads to finish loading
        __syncthreads();

        // Compute partial dot product for this tile
        // This loop accesses SHARED memory - very fast!
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }

        // Wait before loading next tile (don't overwrite data others are using)
        __syncthreads();
    }

    // Write result to global memory
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

/*
 * Naive kernel for comparison
 */
__global__ void matmul_naive(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

/*
 * CPU reference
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

int verify_results(float* ref, float* test, int M, int N) {
    for (int i = 0; i < M * N; i++) {
        if (fabs(ref[i] - test[i]) > 1e-3) {
            int row = i / N;
            int col = i % N;
            printf("Mismatch at [%d][%d]: ref=%f, test=%f\n",
                   row, col, ref[i], test[i]);
            return 0;
        }
    }
    return 1;
}

int main() {
    printf("=== Tiled Matrix Multiplication ===\n\n");
    printf("TILE_SIZE = %d\n", TILE_SIZE);

    // Test multiple sizes
    int sizes[] = {256, 512, 1024, 2048};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    for (int s = 0; s < num_sizes; s++) {
        int M = sizes[s];
        int K = sizes[s];
        int N = sizes[s];

        printf("\n--- Matrix size: %dx%d ---\n", M, M);
        printf("FLOPs: %.2f GFLOP\n", 2.0 * M * N * K / 1e9);

        // Allocate
        float *h_A, *h_B, *h_C_ref, *h_C_naive, *h_C_tiled;
        h_A = (float*)malloc(M * K * sizeof(float));
        h_B = (float*)malloc(K * N * sizeof(float));
        h_C_ref = (float*)malloc(M * N * sizeof(float));
        h_C_naive = (float*)malloc(M * N * sizeof(float));
        h_C_tiled = (float*)malloc(M * N * sizeof(float));

        // Initialize
        srand(42);
        for (int i = 0; i < M * K; i++) h_A[i] = (float)rand() / RAND_MAX;
        for (int i = 0; i < K * N; i++) h_B[i] = (float)rand() / RAND_MAX;

        // CPU reference (only for small sizes)
        if (M <= 512) {
            matmul_cpu(h_A, h_B, h_C_ref, M, N, K);
        }

        // Device memory
        float *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice));

        // Kernel config
        dim3 block_size(TILE_SIZE, TILE_SIZE);
        dim3 grid_size((N + TILE_SIZE - 1) / TILE_SIZE,
                       (M + TILE_SIZE - 1) / TILE_SIZE);

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        // Warm up
        matmul_tiled<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Time naive kernel
        CUDA_CHECK(cudaEventRecord(start));
        matmul_naive<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float naive_time;
        CUDA_CHECK(cudaEventElapsedTime(&naive_time, start, stop));

        CUDA_CHECK(cudaMemcpy(h_C_naive, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

        // Time tiled kernel
        CUDA_CHECK(cudaEventRecord(start));
        matmul_tiled<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float tiled_time;
        CUDA_CHECK(cudaEventElapsedTime(&tiled_time, start, stop));

        CUDA_CHECK(cudaMemcpy(h_C_tiled, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

        // Verify
        if (M <= 512) {
            printf("Naive vs CPU: %s\n",
                   verify_results(h_C_ref, h_C_naive, M, N) ? "PASS" : "FAIL");
            printf("Tiled vs CPU: %s\n",
                   verify_results(h_C_ref, h_C_tiled, M, N) ? "PASS" : "FAIL");
        } else {
            printf("Naive vs Tiled: %s\n",
                   verify_results(h_C_naive, h_C_tiled, M, N) ? "PASS" : "FAIL");
        }

        // Performance
        float naive_gflops = 2.0 * M * N * K / (naive_time / 1000.0) / 1e9;
        float tiled_gflops = 2.0 * M * N * K / (tiled_time / 1000.0) / 1e9;

        printf("Naive:  %.2f ms (%.1f GFLOP/s)\n", naive_time, naive_gflops);
        printf("Tiled:  %.2f ms (%.1f GFLOP/s)\n", tiled_time, tiled_gflops);
        printf("Speedup: %.2fx\n", naive_time / tiled_time);

        // Cleanup
        free(h_A);
        free(h_B);
        free(h_C_ref);
        free(h_C_naive);
        free(h_C_tiled);
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    printf("\n=== Why Tiling Works ===\n");
    printf("1. Shared memory is ~100x faster than global memory\n");
    printf("2. Each element of A and B is loaded only once per tile\n");
    printf("3. With TILE=%d, we reduce global memory access by %dx\n",
           TILE_SIZE, TILE_SIZE);
    printf("4. This pattern is used in cuBLAS, cuDNN, and all fast GPU code!\n");

    return 0;
}
