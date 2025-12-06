/*
 * linear_layer.cu - Linear (Fully Connected) Layer
 *
 * The fundamental building block of neural networks.
 *
 * Forward: y = x @ W + b
 *   - x: input (batch_size x in_features)
 *   - W: weights (in_features x out_features)
 *   - b: bias (out_features)
 *   - y: output (batch_size x out_features)
 *
 * Backward (given grad_output = dL/dy):
 *   - dL/dx = grad_output @ W.T       (for previous layer)
 *   - dL/dW = x.T @ grad_output       (for weight update)
 *   - dL/db = sum(grad_output, axis=0) (for bias update)
 *
 * Compile: nvcc -O3 -o linear_layer linear_layer.cu
 * Run: ./linear_layer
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

// ============================================================
// Tiled Matrix Multiplication (from Module 2)
// ============================================================

__global__ void matmul_tiled(float* A, float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE_SIZE + tx;
        int b_row = t * TILE_SIZE + ty;

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ============================================================
// Add bias to each row: output[i][j] += bias[j]
// ============================================================

__global__ void add_bias(float* output, float* bias, int batch_size, int out_features) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < batch_size && col < out_features) {
        output[row * out_features + col] += bias[col];
    }
}

// ============================================================
// Sum gradient over batch for bias update: grad_bias[j] = sum_i(grad_output[i][j])
// ============================================================

__global__ void sum_grad_bias(float* grad_output, float* grad_bias, int batch_size, int out_features) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < out_features) {
        float sum = 0.0f;
        for (int i = 0; i < batch_size; i++) {
            sum += grad_output[i * out_features + col];
        }
        grad_bias[col] = sum;
    }
}

// ============================================================
// Matrix transpose for backward pass
// ============================================================

__global__ void transpose(float* input, float* output, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        output[col * rows + row] = input[row * cols + col];
    }
}

// ============================================================
// Linear Layer Class (CPU wrapper for GPU operations)
// ============================================================

struct LinearLayer {
    int in_features;
    int out_features;

    // Device pointers
    float* d_weights;    // Shape: in_features x out_features
    float* d_bias;       // Shape: out_features
    float* d_weights_T;  // Transposed weights (for backward)

    // Gradients
    float* d_grad_weights;
    float* d_grad_bias;

    void init(int in_f, int out_f) {
        in_features = in_f;
        out_features = out_f;

        // Allocate
        CUDA_CHECK(cudaMalloc(&d_weights, in_features * out_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bias, out_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_weights_T, in_features * out_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grad_weights, in_features * out_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grad_bias, out_features * sizeof(float)));

        // Initialize weights with Xavier initialization
        float* h_weights = (float*)malloc(in_features * out_features * sizeof(float));
        float* h_bias = (float*)malloc(out_features * sizeof(float));

        float scale = sqrtf(2.0f / (in_features + out_features));
        for (int i = 0; i < in_features * out_features; i++) {
            h_weights[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * scale;
        }
        for (int i = 0; i < out_features; i++) {
            h_bias[i] = 0.0f;  // Initialize bias to zero
        }

        CUDA_CHECK(cudaMemcpy(d_weights, h_weights, in_features * out_features * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias, out_features * sizeof(float), cudaMemcpyHostToDevice));

        free(h_weights);
        free(h_bias);
    }

    void forward(float* d_input, float* d_output, int batch_size) {
        // y = x @ W + b

        dim3 block(TILE_SIZE, TILE_SIZE);
        dim3 grid((out_features + TILE_SIZE - 1) / TILE_SIZE,
                  (batch_size + TILE_SIZE - 1) / TILE_SIZE);

        // Matrix multiply: (batch_size x in_features) @ (in_features x out_features)
        matmul_tiled<<<grid, block>>>(d_input, d_weights, d_output, batch_size, out_features, in_features);

        // Add bias
        add_bias<<<grid, block>>>(d_output, d_bias, batch_size, out_features);
    }

    void backward(float* d_input, float* d_grad_output, float* d_grad_input, int batch_size) {
        // Compute gradients

        dim3 block(TILE_SIZE, TILE_SIZE);

        // 1. Compute gradient w.r.t. input: grad_input = grad_output @ W.T
        //    First transpose W
        dim3 grid_t((out_features + TILE_SIZE - 1) / TILE_SIZE,
                    (in_features + TILE_SIZE - 1) / TILE_SIZE);
        transpose<<<grid_t, block>>>(d_weights, d_weights_T, in_features, out_features);

        dim3 grid_gi((in_features + TILE_SIZE - 1) / TILE_SIZE,
                     (batch_size + TILE_SIZE - 1) / TILE_SIZE);
        matmul_tiled<<<grid_gi, block>>>(d_grad_output, d_weights_T, d_grad_input,
                                          batch_size, in_features, out_features);

        // 2. Compute gradient w.r.t. weights: grad_W = x.T @ grad_output
        //    First transpose input
        float* d_input_T;
        CUDA_CHECK(cudaMalloc(&d_input_T, batch_size * in_features * sizeof(float)));
        dim3 grid_ti((in_features + TILE_SIZE - 1) / TILE_SIZE,
                     (batch_size + TILE_SIZE - 1) / TILE_SIZE);
        transpose<<<grid_ti, block>>>(d_input, d_input_T, batch_size, in_features);

        dim3 grid_gw((out_features + TILE_SIZE - 1) / TILE_SIZE,
                     (in_features + TILE_SIZE - 1) / TILE_SIZE);
        matmul_tiled<<<grid_gw, block>>>(d_input_T, d_grad_output, d_grad_weights,
                                          in_features, out_features, batch_size);
        CUDA_CHECK(cudaFree(d_input_T));

        // 3. Compute gradient w.r.t. bias: grad_b = sum(grad_output, axis=0)
        int bias_blocks = (out_features + 255) / 256;
        sum_grad_bias<<<bias_blocks, 256>>>(d_grad_output, d_grad_bias, batch_size, out_features);
    }

    void update_weights(float learning_rate) {
        // Simple SGD update: W = W - lr * grad_W
        int n = in_features * out_features;
        int blocks = (n + 255) / 256;

        // Inline kernel for SGD
        float* d_w = d_weights;
        float* d_gw = d_grad_weights;
        float lr = learning_rate;

        // Use a simple kernel
        // For simplicity, we do this on CPU
        float* h_weights = (float*)malloc(n * sizeof(float));
        float* h_grad = (float*)malloc(n * sizeof(float));
        float* h_bias = (float*)malloc(out_features * sizeof(float));
        float* h_grad_bias = (float*)malloc(out_features * sizeof(float));

        CUDA_CHECK(cudaMemcpy(h_weights, d_weights, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_grad, d_grad_weights, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_bias, d_bias, out_features * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_grad_bias, d_grad_bias, out_features * sizeof(float), cudaMemcpyDeviceToHost));

        for (int i = 0; i < n; i++) {
            h_weights[i] -= learning_rate * h_grad[i];
        }
        for (int i = 0; i < out_features; i++) {
            h_bias[i] -= learning_rate * h_grad_bias[i];
        }

        CUDA_CHECK(cudaMemcpy(d_weights, h_weights, n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias, out_features * sizeof(float), cudaMemcpyHostToDevice));

        free(h_weights);
        free(h_grad);
        free(h_bias);
        free(h_grad_bias);
    }

    void free_memory() {
        CUDA_CHECK(cudaFree(d_weights));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_weights_T));
        CUDA_CHECK(cudaFree(d_grad_weights));
        CUDA_CHECK(cudaFree(d_grad_bias));
    }
};

// ============================================================
// Test
// ============================================================

int main() {
    printf("=== Linear Layer Test ===\n\n");
    srand(42);

    int batch_size = 4;
    int in_features = 8;
    int out_features = 4;

    printf("Layer: %d -> %d\n", in_features, out_features);
    printf("Batch size: %d\n\n", batch_size);

    // Initialize layer
    LinearLayer layer;
    layer.init(in_features, out_features);

    // Create input
    float* h_input = (float*)malloc(batch_size * in_features * sizeof(float));
    float* h_output = (float*)malloc(batch_size * out_features * sizeof(float));

    printf("Input:\n");
    for (int i = 0; i < batch_size; i++) {
        printf("  [");
        for (int j = 0; j < in_features; j++) {
            h_input[i * in_features + j] = (float)(i + j) / 10.0f;
            printf("%.2f%s", h_input[i * in_features + j], j < in_features - 1 ? ", " : "");
        }
        printf("]\n");
    }

    // Allocate device memory for input/output
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, batch_size * in_features * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, batch_size * out_features * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, batch_size * in_features * sizeof(float),
                          cudaMemcpyHostToDevice));

    // Forward pass
    layer.forward(d_input, d_output, batch_size);
    CUDA_CHECK(cudaMemcpy(h_output, d_output, batch_size * out_features * sizeof(float),
                          cudaMemcpyDeviceToHost));

    printf("\nOutput (y = x @ W + b):\n");
    for (int i = 0; i < batch_size; i++) {
        printf("  [");
        for (int j = 0; j < out_features; j++) {
            printf("%.4f%s", h_output[i * out_features + j], j < out_features - 1 ? ", " : "");
        }
        printf("]\n");
    }

    // Backward pass
    float* h_grad_output = (float*)malloc(batch_size * out_features * sizeof(float));
    float* h_grad_input = (float*)malloc(batch_size * in_features * sizeof(float));

    // Simulate gradient from loss: all ones
    for (int i = 0; i < batch_size * out_features; i++) {
        h_grad_output[i] = 1.0f;
    }

    float *d_grad_output, *d_grad_input;
    CUDA_CHECK(cudaMalloc(&d_grad_output, batch_size * out_features * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_input, batch_size * in_features * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_grad_output, h_grad_output, batch_size * out_features * sizeof(float),
                          cudaMemcpyHostToDevice));

    layer.backward(d_input, d_grad_output, d_grad_input, batch_size);

    CUDA_CHECK(cudaMemcpy(h_grad_input, d_grad_input, batch_size * in_features * sizeof(float),
                          cudaMemcpyDeviceToHost));

    printf("\nGradient w.r.t. input:\n");
    for (int i = 0; i < batch_size; i++) {
        printf("  [");
        for (int j = 0; j < in_features; j++) {
            printf("%.4f%s", h_grad_input[i * in_features + j], j < in_features - 1 ? ", " : "");
        }
        printf("]\n");
    }

    // Weight update
    float learning_rate = 0.01f;
    layer.update_weights(learning_rate);
    printf("\nWeights updated with lr=%.2f\n", learning_rate);

    // Cleanup
    free(h_input);
    free(h_output);
    free(h_grad_output);
    free(h_grad_input);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_grad_output));
    CUDA_CHECK(cudaFree(d_grad_input));
    layer.free_memory();

    printf("\n=== Summary ===\n");
    printf("Linear layer implements:\n");
    printf("  Forward:  y = x @ W + b\n");
    printf("  Backward: dL/dx = dL/dy @ W.T\n");
    printf("            dL/dW = x.T @ dL/dy\n");
    printf("            dL/db = sum(dL/dy, axis=0)\n");
    printf("  Update:   W -= lr * dL/dW, b -= lr * dL/db\n");

    return 0;
}
