/*
 * memory_types.cu - Understanding CUDA Memory Hierarchy
 *
 * CUDA has several memory types with different characteristics:
 *
 * 1. Global Memory (slowest, largest)
 *    - Accessible by all threads
 *    - ~500 GB/s bandwidth on modern GPUs
 *    - High latency (~400 cycles)
 *
 * 2. Shared Memory (fast, limited)
 *    - Shared within a block
 *    - ~10 TB/s bandwidth
 *    - Low latency (~5 cycles)
 *    - Typically 48KB-96KB per block
 *
 * 3. Registers (fastest, very limited)
 *    - Private to each thread
 *    - Compiler manages automatically
 *
 * 4. Constant Memory
 *    - Read-only, cached
 *    - Good for values read by all threads
 *
 * Understanding this hierarchy is KEY to writing fast CUDA code!
 *
 * Compile: nvcc -o memory_types memory_types.cu
 * Run: ./memory_types
 */

#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

#define N 1024
#define BLOCK_SIZE 256

// Constant memory - declared at file scope
__constant__ float d_constant_data[256];

/*
 * Example 1: Global Memory Only
 * Each thread reads from global memory multiple times - SLOW!
 */
__global__ void global_memory_kernel(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        // Each iteration reads from slow global memory
        for (int i = 0; i < 100; i++) {
            sum += input[idx] * 1.001f;
        }
        output[idx] = sum;
    }
}

/*
 * Example 2: Using Shared Memory
 * Load data once into shared memory, then access from there - FAST!
 */
__global__ void shared_memory_kernel(float* input, float* output, int n) {
    // Declare shared memory - visible to all threads in this block
    __shared__ float shared_data[BLOCK_SIZE];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_idx = threadIdx.x;

    // Step 1: Load from global to shared (coalesced read)
    if (idx < n) {
        shared_data[local_idx] = input[idx];
    }

    // Step 2: Synchronize - ensure all threads finished loading
    __syncthreads();

    // Step 3: Work with fast shared memory
    if (idx < n) {
        float sum = 0.0f;
        for (int i = 0; i < 100; i++) {
            sum += shared_data[local_idx] * 1.001f;
        }
        output[idx] = sum;
    }
}

/*
 * Example 3: Reduction using Shared Memory
 * Classic parallel reduction pattern - sum all elements in an array
 */
__global__ void reduce_sum_kernel(float* input, float* output, int n) {
    __shared__ float shared_data[BLOCK_SIZE];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_idx = threadIdx.x;

    // Load into shared memory (handle out-of-bounds)
    shared_data[local_idx] = (idx < n) ? input[idx] : 0.0f;
    __syncthreads();

    // Parallel reduction in shared memory
    // Each iteration halves the number of active threads
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (local_idx < stride) {
            shared_data[local_idx] += shared_data[local_idx + stride];
        }
        __syncthreads();  // Must sync after each iteration!
    }

    // Thread 0 writes the block's result
    if (local_idx == 0) {
        output[blockIdx.x] = shared_data[0];
    }
}

/*
 * Example 4: Using Constant Memory
 * Good for lookup tables read by all threads
 */
__global__ void constant_memory_kernel(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // All threads read same constant memory location - gets broadcast
        output[idx] = input[idx] * d_constant_data[idx % 256];
    }
}

void run_timing_test() {
    float *h_input, *h_output;
    float *d_input, *d_output;

    h_input = (float*)malloc(N * sizeof(float));
    h_output = (float*)malloc(N * sizeof(float));

    for (int i = 0; i < N; i++) {
        h_input[i] = 1.0f;
    }

    CUDA_CHECK(cudaMalloc(&d_input, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Warm up
    global_memory_kernel<<<num_blocks, BLOCK_SIZE>>>(d_input, d_output, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Test 1: Global memory
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 100; i++) {
        global_memory_kernel<<<num_blocks, BLOCK_SIZE>>>(d_input, d_output, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float global_time;
    CUDA_CHECK(cudaEventElapsedTime(&global_time, start, stop));
    printf("Global memory kernel: %.3f ms (100 runs)\n", global_time);

    // Test 2: Shared memory
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 100; i++) {
        shared_memory_kernel<<<num_blocks, BLOCK_SIZE>>>(d_input, d_output, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float shared_time;
    CUDA_CHECK(cudaEventElapsedTime(&shared_time, start, stop));
    printf("Shared memory kernel: %.3f ms (100 runs)\n", shared_time);

    printf("Speedup: %.2fx\n", global_time / shared_time);

    // Cleanup
    free(h_input);
    free(h_output);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

void run_reduction_demo() {
    printf("\n=== Parallel Reduction Demo ===\n");

    int n = 1024;
    float *h_input, *h_partial_sums;
    float *d_input, *d_partial_sums;

    h_input = (float*)malloc(n * sizeof(float));

    // Initialize: sum should be n * 1.0 = n
    for (int i = 0; i < n; i++) {
        h_input[i] = 1.0f;
    }

    int num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    h_partial_sums = (float*)malloc(num_blocks * sizeof(float));

    CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_sums, num_blocks * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float), cudaMemcpyHostToDevice));

    // Run reduction kernel
    reduce_sum_kernel<<<num_blocks, BLOCK_SIZE>>>(d_input, d_partial_sums, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy partial sums back
    CUDA_CHECK(cudaMemcpy(h_partial_sums, d_partial_sums, num_blocks * sizeof(float),
                          cudaMemcpyDeviceToHost));

    // Final reduction on CPU (or could do another kernel call)
    float total = 0.0f;
    for (int i = 0; i < num_blocks; i++) {
        total += h_partial_sums[i];
    }

    printf("Sum of %d ones = %.0f (expected: %d)\n", n, total, n);

    // Cleanup
    free(h_input);
    free(h_partial_sums);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_partial_sums));
}

void run_constant_memory_demo() {
    printf("\n=== Constant Memory Demo ===\n");

    // Initialize constant memory on host
    float h_constants[256];
    for (int i = 0; i < 256; i++) {
        h_constants[i] = (float)(i + 1);
    }

    // Copy to device constant memory
    CUDA_CHECK(cudaMemcpyToSymbol(d_constant_data, h_constants, 256 * sizeof(float)));

    float *h_input, *h_output;
    float *d_input, *d_output;

    h_input = (float*)malloc(N * sizeof(float));
    h_output = (float*)malloc(N * sizeof(float));

    for (int i = 0; i < N; i++) {
        h_input[i] = 2.0f;
    }

    CUDA_CHECK(cudaMalloc(&d_input, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice));

    int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    constant_memory_kernel<<<num_blocks, BLOCK_SIZE>>>(d_input, d_output, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost));

    printf("First 5 outputs (input=2.0, constants=1,2,3,4,5):\n");
    for (int i = 0; i < 5; i++) {
        printf("  output[%d] = %.1f (2.0 * %d = %.1f)\n",
               i, h_output[i], i + 1, 2.0f * (i + 1));
    }

    // Cleanup
    free(h_input);
    free(h_output);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

int main() {
    printf("=== CUDA Memory Types ===\n\n");

    // Print memory info
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s\n", prop.name);
    printf("Global memory: %.0f MB\n", prop.totalGlobalMem / 1e6);
    printf("Shared memory per block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Constant memory: %zu KB\n", prop.totalConstMem / 1024);
    printf("Registers per block: %d\n\n", prop.regsPerBlock);

    printf("=== Global vs Shared Memory Timing ===\n");
    run_timing_test();

    run_reduction_demo();

    run_constant_memory_demo();

    printf("\n=== Key Takeaways ===\n");
    printf("1. Shared memory is ~10-100x faster than global memory\n");
    printf("2. Use shared memory for data reused by multiple threads\n");
    printf("3. Always __syncthreads() after loading shared memory\n");
    printf("4. Constant memory is great for read-only lookup tables\n");
    printf("5. Memory access patterns matter a lot for performance!\n");

    return 0;
}
