/*
 * activations.cu - Activation Functions for Neural Networks
 *
 * Activation functions add non-linearity to neural networks.
 * Without them, any stack of linear layers is just one linear layer!
 *
 * This file implements:
 * - ReLU: max(0, x) - Most common, fast, prevents vanishing gradient
 * - Sigmoid: 1/(1+e^-x) - Squashes to (0,1), used for binary classification
 * - Softmax: e^xi / Σe^xj - Outputs probability distribution
 *
 * Each function has forward and backward (gradient) implementations.
 *
 * Compile: nvcc -O3 -o activations activations.cu
 * Run: ./activations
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

#define BLOCK_SIZE 256

// ============================================================
// ReLU: Rectified Linear Unit
// Forward: y = max(0, x)
// Backward: dy/dx = 1 if x > 0, else 0
// ============================================================

__global__ void relu_forward(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

__global__ void relu_backward(float* input, float* grad_output, float* grad_input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Gradient flows through where input was positive
        grad_input[idx] = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
    }
}

// ============================================================
// Sigmoid
// Forward: y = 1 / (1 + e^(-x))
// Backward: dy/dx = y * (1 - y)
// ============================================================

__global__ void sigmoid_forward(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

__global__ void sigmoid_backward(float* output, float* grad_output, float* grad_input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float y = output[idx];
        grad_input[idx] = grad_output[idx] * y * (1.0f - y);
    }
}

// ============================================================
// Softmax (per-row for batch processing)
// Forward: y_i = e^(x_i - max(x)) / Σ e^(x_j - max(x))
// Note: Subtracting max for numerical stability
//
// For simplicity, this version handles one vector at a time.
// Production code would process batches in parallel.
// ============================================================

__global__ void softmax_forward(float* input, float* output, int n) {
    // Find max for numerical stability (single thread for simplicity)
    float max_val = input[0];
    for (int i = 1; i < n; i++) {
        max_val = fmaxf(max_val, input[i]);
    }

    // Compute exp(x - max) and sum
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        output[i] = expf(input[i] - max_val);
        sum += output[i];
    }

    // Normalize
    for (int i = 0; i < n; i++) {
        output[i] /= sum;
    }
}

/*
 * Softmax backward is complex because each output depends on all inputs.
 * For classification, we typically combine softmax + cross-entropy loss,
 * which has a simpler gradient: y - target (see loss.cu)
 */

// ============================================================
// Test utilities
// ============================================================

void print_array(const char* name, float* arr, int n, int max_print) {
    printf("%s: [", name);
    int to_print = (n < max_print) ? n : max_print;
    for (int i = 0; i < to_print; i++) {
        printf("%.4f%s", arr[i], (i < to_print - 1) ? ", " : "");
    }
    if (n > max_print) printf(", ...");
    printf("]\n");
}

void test_relu() {
    printf("\n=== ReLU Test ===\n");

    int n = 8;
    float h_input[] = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f};
    float h_grad_out[] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float h_output[8], h_grad_input[8];

    float *d_input, *d_output, *d_grad_out, *d_grad_input;
    CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_input, n * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grad_out, h_grad_out, n * sizeof(float), cudaMemcpyHostToDevice));

    // Forward
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    relu_forward<<<blocks, BLOCK_SIZE>>>(d_input, d_output, n);
    CUDA_CHECK(cudaMemcpy(h_output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost));

    print_array("Input   ", h_input, n, n);
    print_array("ReLU(x) ", h_output, n, n);

    // Backward
    relu_backward<<<blocks, BLOCK_SIZE>>>(d_input, d_grad_out, d_grad_input, n);
    CUDA_CHECK(cudaMemcpy(h_grad_input, d_grad_input, n * sizeof(float), cudaMemcpyDeviceToHost));
    print_array("Gradient", h_grad_input, n, n);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_grad_out));
    CUDA_CHECK(cudaFree(d_grad_input));
}

void test_sigmoid() {
    printf("\n=== Sigmoid Test ===\n");

    int n = 8;
    float h_input[] = {-3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    float h_grad_out[] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float h_output[8], h_grad_input[8];

    float *d_input, *d_output, *d_grad_out, *d_grad_input;
    CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_input, n * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grad_out, h_grad_out, n * sizeof(float), cudaMemcpyHostToDevice));

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Forward
    sigmoid_forward<<<blocks, BLOCK_SIZE>>>(d_input, d_output, n);
    CUDA_CHECK(cudaMemcpy(h_output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost));

    print_array("Input      ", h_input, n, n);
    print_array("Sigmoid(x) ", h_output, n, n);

    // Backward
    sigmoid_backward<<<blocks, BLOCK_SIZE>>>(d_output, d_grad_out, d_grad_input, n);
    CUDA_CHECK(cudaMemcpy(h_grad_input, d_grad_input, n * sizeof(float), cudaMemcpyDeviceToHost));
    print_array("Gradient   ", h_grad_input, n, n);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_grad_out));
    CUDA_CHECK(cudaFree(d_grad_input));
}

void test_softmax() {
    printf("\n=== Softmax Test ===\n");

    int n = 5;
    float h_input[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float h_output[5];

    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, n * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float), cudaMemcpyHostToDevice));

    // Forward (single block, single thread for this simple version)
    softmax_forward<<<1, 1>>>(d_input, d_output, n);
    CUDA_CHECK(cudaMemcpy(h_output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost));

    print_array("Input     ", h_input, n, n);
    print_array("Softmax(x)", h_output, n, n);

    // Verify sum = 1
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += h_output[i];
    printf("Sum of softmax outputs: %.6f (should be 1.0)\n", sum);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

int main() {
    printf("=== Activation Functions ===\n");

    test_relu();
    test_sigmoid();
    test_softmax();

    printf("\n=== Key Insights ===\n");
    printf("1. ReLU is fast (just a comparison) and prevents vanishing gradients\n");
    printf("2. Sigmoid squashes to (0,1), good for probabilities\n");
    printf("3. Softmax converts logits to probability distribution (sums to 1)\n");
    printf("4. Backward pass computes gradients for backpropagation\n");

    return 0;
}
