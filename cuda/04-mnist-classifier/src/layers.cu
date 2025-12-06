/*
 * layers.cu - Neural Network Layer Implementations
 *
 * All the CUDA kernels and layer implementations for the MNIST classifier.
 */

#include "../include/nn.cuh"
#include <cstdlib>
#include <ctime>

// ============================================================
// Matrix Multiplication (Tiled)
// ============================================================

__global__ void matmul_tiled_kernel(float* A, float* B, float* C, int M, int N, int K) {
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
// Bias Operations
// ============================================================

__global__ void add_bias_kernel(float* output, float* bias, int batch_size, int features) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < batch_size && col < features) {
        output[row * features + col] += bias[col];
    }
}

__global__ void sum_grad_bias_kernel(float* grad_output, float* grad_bias, int batch_size, int features) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < features) {
        float sum = 0.0f;
        for (int i = 0; i < batch_size; i++) {
            sum += grad_output[i * features + col];
        }
        grad_bias[col] = sum;
    }
}

// ============================================================
// Matrix Transpose
// ============================================================

__global__ void transpose_kernel(float* input, float* output, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        output[col * rows + row] = input[row * cols + col];
    }
}

// ============================================================
// ReLU Activation
// ============================================================

__global__ void relu_forward_kernel(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

__global__ void relu_backward_kernel(float* input, float* grad_output, float* grad_input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        grad_input[idx] = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
    }
}

// ============================================================
// Softmax + Cross-Entropy
// ============================================================

__global__ void softmax_forward_kernel(float* logits, float* probs, int batch_size, int num_classes) {
    int sample = blockIdx.x;
    if (sample >= batch_size) return;

    float* sample_logits = logits + sample * num_classes;
    float* sample_probs = probs + sample * num_classes;

    // Find max
    float max_val = sample_logits[0];
    for (int i = 1; i < num_classes; i++) {
        max_val = fmaxf(max_val, sample_logits[i]);
    }

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = 0; i < num_classes; i++) {
        sample_probs[i] = expf(sample_logits[i] - max_val);
        sum += sample_probs[i];
    }

    // Normalize
    for (int i = 0; i < num_classes; i++) {
        sample_probs[i] /= sum;
    }
}

__global__ void cross_entropy_loss_kernel(float* probs, int* targets, float* losses, int batch_size, int num_classes) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample < batch_size) {
        int target = targets[sample];
        float prob = fmaxf(probs[sample * num_classes + target], 1e-7f);
        losses[sample] = -logf(prob);
    }
}

__global__ void softmax_cross_entropy_backward_kernel(float* probs, int* targets, float* grad, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_classes;

    if (idx < total) {
        int sample = idx / num_classes;
        int cls = idx % num_classes;
        int target = targets[sample];

        // grad = (prob - one_hot) / batch_size
        grad[idx] = (probs[idx] - (cls == target ? 1.0f : 0.0f)) / batch_size;
    }
}

__global__ void compute_predictions_kernel(float* probs, int* predictions, int batch_size, int num_classes) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample < batch_size) {
        float max_prob = -1.0f;
        int max_class = 0;
        for (int c = 0; c < num_classes; c++) {
            float prob = probs[sample * num_classes + c];
            if (prob > max_prob) {
                max_prob = prob;
                max_class = c;
            }
        }
        predictions[sample] = max_class;
    }
}

// ============================================================
// SGD Update
// ============================================================

__global__ void sgd_update_kernel(float* weights, float* gradients, float lr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        weights[idx] -= lr * gradients[idx];
    }
}

// ============================================================
// Linear Layer Implementation
// ============================================================

void LinearLayer::init(int in_f, int out_f) {
    in_features = in_f;
    out_features = out_f;

    // Allocate device memory
    d_weights = cuda_malloc_float(in_features * out_features);
    d_bias = cuda_malloc_float(out_features);
    d_weights_T = cuda_malloc_float(in_features * out_features);
    d_grad_weights = cuda_malloc_float(in_features * out_features);
    d_grad_bias = cuda_malloc_float(out_features);
    d_input_cache = nullptr;
    cached_batch_size = 0;

    // Initialize weights (He initialization)
    float* h_weights = (float*)malloc(in_features * out_features * sizeof(float));
    float* h_bias = (float*)malloc(out_features * sizeof(float));

    float scale = he_scale(in_features);
    srand(42);
    for (int i = 0; i < in_features * out_features; i++) {
        h_weights[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * scale;
    }
    for (int i = 0; i < out_features; i++) {
        h_bias[i] = 0.0f;
    }

    cuda_memcpy_to_device(d_weights, h_weights, in_features * out_features);
    cuda_memcpy_to_device(d_bias, h_bias, out_features);

    free(h_weights);
    free(h_bias);
}

void LinearLayer::forward(float* d_input, float* d_output, int batch_size) {
    // Cache input for backward pass
    if (cached_batch_size < batch_size) {
        if (d_input_cache) cudaFree(d_input_cache);
        d_input_cache = cuda_malloc_float(batch_size * in_features);
        cached_batch_size = batch_size;
    }
    CUDA_CHECK(cudaMemcpy(d_input_cache, d_input, batch_size * in_features * sizeof(float),
                          cudaMemcpyDeviceToDevice));

    // y = x @ W
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid = get_grid_2d(batch_size, out_features);
    matmul_tiled_kernel<<<grid, block>>>(d_input, d_weights, d_output, batch_size, out_features, in_features);

    // y += b
    add_bias_kernel<<<grid, block>>>(d_output, d_bias, batch_size, out_features);
}

void LinearLayer::backward(float* d_grad_output, float* d_grad_input, int batch_size) {
    dim3 block(TILE_SIZE, TILE_SIZE);

    // Transpose weights
    dim3 grid_t = get_grid_2d(in_features, out_features);
    transpose_kernel<<<grid_t, block>>>(d_weights, d_weights_T, in_features, out_features);

    // grad_input = grad_output @ W.T
    dim3 grid_gi = get_grid_2d(batch_size, in_features);
    matmul_tiled_kernel<<<grid_gi, block>>>(d_grad_output, d_weights_T, d_grad_input,
                                             batch_size, in_features, out_features);

    // Transpose cached input
    float* d_input_T = cuda_malloc_float(batch_size * in_features);
    dim3 grid_ti = get_grid_2d(batch_size, in_features);
    transpose_kernel<<<grid_ti, block>>>(d_input_cache, d_input_T, batch_size, in_features);

    // grad_weights = input.T @ grad_output
    dim3 grid_gw = get_grid_2d(in_features, out_features);
    matmul_tiled_kernel<<<grid_gw, block>>>(d_input_T, d_grad_output, d_grad_weights,
                                             in_features, out_features, batch_size);
    cudaFree(d_input_T);

    // grad_bias = sum(grad_output, axis=0)
    int bias_blocks = (out_features + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    sum_grad_bias_kernel<<<bias_blocks, BLOCK_SIZE_1D>>>(d_grad_output, d_grad_bias, batch_size, out_features);
}

void LinearLayer::update(float learning_rate) {
    int n_weights = in_features * out_features;
    int blocks_w = (n_weights + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    sgd_update_kernel<<<blocks_w, BLOCK_SIZE_1D>>>(d_weights, d_grad_weights, learning_rate, n_weights);

    int blocks_b = (out_features + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    sgd_update_kernel<<<blocks_b, BLOCK_SIZE_1D>>>(d_bias, d_grad_bias, learning_rate, out_features);
}

void LinearLayer::free_memory() {
    cudaFree(d_weights);
    cudaFree(d_bias);
    cudaFree(d_weights_T);
    cudaFree(d_grad_weights);
    cudaFree(d_grad_bias);
    if (d_input_cache) cudaFree(d_input_cache);
}

// ============================================================
// ReLU Layer Implementation
// ============================================================

void ReLULayer::init() {
    d_input_cache = nullptr;
    cached_size = 0;
}

void ReLULayer::forward(float* d_input, float* d_output, int n) {
    // Cache input for backward
    if (cached_size < n) {
        if (d_input_cache) cudaFree(d_input_cache);
        d_input_cache = cuda_malloc_float(n);
        cached_size = n;
    }
    CUDA_CHECK(cudaMemcpy(d_input_cache, d_input, n * sizeof(float), cudaMemcpyDeviceToDevice));

    int blocks = (n + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    relu_forward_kernel<<<blocks, BLOCK_SIZE_1D>>>(d_input, d_output, n);
}

void ReLULayer::backward(float* d_grad_output, float* d_grad_input, int n) {
    int blocks = (n + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    relu_backward_kernel<<<blocks, BLOCK_SIZE_1D>>>(d_input_cache, d_grad_output, d_grad_input, n);
}

void ReLULayer::free_memory() {
    if (d_input_cache) cudaFree(d_input_cache);
}

// ============================================================
// Softmax + Cross-Entropy Layer Implementation
// ============================================================

void SoftmaxCrossEntropyLayer::init(int n_classes, int max_batch_size) {
    num_classes = n_classes;
    d_probs = cuda_malloc_float(max_batch_size * num_classes);
    d_losses = cuda_malloc_float(max_batch_size);
    d_predictions = cuda_malloc_int(max_batch_size);
}

void SoftmaxCrossEntropyLayer::forward(float* d_logits, int* d_targets, int batch_size) {
    // Softmax
    softmax_forward_kernel<<<batch_size, 1>>>(d_logits, d_probs, batch_size, num_classes);

    // Cross-entropy loss
    int blocks = (batch_size + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    cross_entropy_loss_kernel<<<blocks, BLOCK_SIZE_1D>>>(d_probs, d_targets, d_losses, batch_size, num_classes);

    // Compute predictions
    compute_predictions_kernel<<<blocks, BLOCK_SIZE_1D>>>(d_probs, d_predictions, batch_size, num_classes);
}

void SoftmaxCrossEntropyLayer::backward(int* d_targets, float* d_grad_logits, int batch_size) {
    int total = batch_size * num_classes;
    int blocks = (total + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    softmax_cross_entropy_backward_kernel<<<blocks, BLOCK_SIZE_1D>>>(d_probs, d_targets, d_grad_logits,
                                                                      batch_size, num_classes);
}

float SoftmaxCrossEntropyLayer::get_loss(int batch_size) {
    float* h_losses = (float*)malloc(batch_size * sizeof(float));
    cuda_memcpy_to_host(h_losses, d_losses, batch_size);

    float total = 0.0f;
    for (int i = 0; i < batch_size; i++) {
        total += h_losses[i];
    }
    free(h_losses);
    return total / batch_size;
}

int SoftmaxCrossEntropyLayer::get_accuracy(int* h_targets, int batch_size) {
    int* h_predictions = (int*)malloc(batch_size * sizeof(int));
    cuda_memcpy_int_to_host(h_predictions, d_predictions, batch_size);

    int correct = 0;
    for (int i = 0; i < batch_size; i++) {
        if (h_predictions[i] == h_targets[i]) correct++;
    }
    free(h_predictions);
    return correct;
}

void SoftmaxCrossEntropyLayer::free_memory() {
    cudaFree(d_probs);
    cudaFree(d_losses);
    cudaFree(d_predictions);
}

// ============================================================
// MNIST Network Implementation
// ============================================================

void MNISTNetwork::init(int batch_size, int input_sz, int hidden_sz, int n_classes) {
    max_batch_size = batch_size;
    input_size = input_sz;
    hidden_size = hidden_sz;
    num_classes = n_classes;

    // Initialize layers
    fc1.init(input_size, hidden_size);
    relu1.init();
    fc2.init(hidden_size, num_classes);
    loss_layer.init(num_classes, max_batch_size);

    // Allocate intermediate buffers
    d_fc1_out = cuda_malloc_float(max_batch_size * hidden_size);
    d_relu_out = cuda_malloc_float(max_batch_size * hidden_size);
    d_fc2_out = cuda_malloc_float(max_batch_size * num_classes);

    // Gradient buffers
    d_grad_fc2 = cuda_malloc_float(max_batch_size * num_classes);
    d_grad_relu = cuda_malloc_float(max_batch_size * hidden_size);
    d_grad_fc1 = cuda_malloc_float(max_batch_size * hidden_size);
}

float MNISTNetwork::forward(float* d_input, int* d_targets, int batch_size) {
    // FC1: input -> hidden
    fc1.forward(d_input, d_fc1_out, batch_size);

    // ReLU
    relu1.forward(d_fc1_out, d_relu_out, batch_size * hidden_size);

    // FC2: hidden -> output
    fc2.forward(d_relu_out, d_fc2_out, batch_size);

    // Softmax + Cross-Entropy
    loss_layer.forward(d_fc2_out, d_targets, batch_size);

    return loss_layer.get_loss(batch_size);
}

void MNISTNetwork::backward(int* d_targets, int batch_size) {
    // Gradient from loss
    loss_layer.backward(d_targets, d_grad_fc2, batch_size);

    // FC2 backward
    fc2.backward(d_grad_fc2, d_grad_relu, batch_size);

    // ReLU backward
    relu1.backward(d_grad_relu, d_grad_fc1, batch_size * hidden_size);

    // FC1 backward (don't need grad w.r.t. input)
    float* d_dummy = cuda_malloc_float(batch_size * input_size);
    fc1.backward(d_grad_fc1, d_dummy, batch_size);
    cudaFree(d_dummy);
}

void MNISTNetwork::update(float learning_rate) {
    fc1.update(learning_rate);
    fc2.update(learning_rate);
}

int MNISTNetwork::evaluate(float* d_input, int* h_targets, int batch_size) {
    // Forward pass (without storing for backward)
    fc1.forward(d_input, d_fc1_out, batch_size);
    relu1.forward(d_fc1_out, d_relu_out, batch_size * hidden_size);
    fc2.forward(d_relu_out, d_fc2_out, batch_size);

    // Softmax only (no loss needed)
    softmax_forward_kernel<<<batch_size, 1>>>(d_fc2_out, loss_layer.d_probs, batch_size, num_classes);

    int blocks = (batch_size + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
    compute_predictions_kernel<<<blocks, BLOCK_SIZE_1D>>>(loss_layer.d_probs, loss_layer.d_predictions,
                                                          batch_size, num_classes);

    return loss_layer.get_accuracy(h_targets, batch_size);
}

void MNISTNetwork::free_memory() {
    fc1.free_memory();
    relu1.free_memory();
    fc2.free_memory();
    loss_layer.free_memory();

    cudaFree(d_fc1_out);
    cudaFree(d_relu_out);
    cudaFree(d_fc2_out);
    cudaFree(d_grad_fc2);
    cudaFree(d_grad_relu);
    cudaFree(d_grad_fc1);
}
