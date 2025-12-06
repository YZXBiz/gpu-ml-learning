/*
 * nn.cuh - Neural Network Layer Definitions
 *
 * Defines the layer structures used in the MNIST classifier.
 */

#ifndef NN_CUH
#define NN_CUH

#include "cuda_utils.cuh"
#include <cmath>

// ============================================================
// CUDA Kernels (declared here, defined in layers.cu)
// ============================================================

// Matrix multiplication
__global__ void matmul_tiled_kernel(float* A, float* B, float* C, int M, int N, int K);

// Bias operations
__global__ void add_bias_kernel(float* output, float* bias, int batch_size, int features);
__global__ void sum_grad_bias_kernel(float* grad_output, float* grad_bias, int batch_size, int features);

// Matrix transpose
__global__ void transpose_kernel(float* input, float* output, int rows, int cols);

// Activation functions
__global__ void relu_forward_kernel(float* input, float* output, int n);
__global__ void relu_backward_kernel(float* input, float* grad_output, float* grad_input, int n);

// Softmax and loss
__global__ void softmax_forward_kernel(float* logits, float* probs, int batch_size, int num_classes);
__global__ void softmax_cross_entropy_backward_kernel(float* probs, int* targets, float* grad, int batch_size, int num_classes);
__global__ void cross_entropy_loss_kernel(float* probs, int* targets, float* losses, int batch_size, int num_classes);
__global__ void compute_predictions_kernel(float* probs, int* predictions, int batch_size, int num_classes);

// SGD update
__global__ void sgd_update_kernel(float* weights, float* gradients, float lr, int n);

// ============================================================
// Linear Layer
// ============================================================

struct LinearLayer {
    int in_features;
    int out_features;

    // Device memory
    float* d_weights;      // (in_features x out_features)
    float* d_bias;         // (out_features)
    float* d_weights_T;    // Transposed for backward pass

    // Gradients
    float* d_grad_weights;
    float* d_grad_bias;

    // Cached input for backward pass
    float* d_input_cache;
    int cached_batch_size;

    void init(int in_f, int out_f);
    void forward(float* d_input, float* d_output, int batch_size);
    void backward(float* d_grad_output, float* d_grad_input, int batch_size);
    void update(float learning_rate);
    void free_memory();
};

// ============================================================
// ReLU Activation Layer
// ============================================================

struct ReLULayer {
    float* d_input_cache;
    int cached_size;

    void init();
    void forward(float* d_input, float* d_output, int n);
    void backward(float* d_grad_output, float* d_grad_input, int n);
    void free_memory();
};

// ============================================================
// Softmax + Cross-Entropy Loss Layer
// ============================================================

struct SoftmaxCrossEntropyLayer {
    int num_classes;

    float* d_probs;        // Softmax probabilities
    float* d_losses;       // Per-sample losses
    int* d_predictions;    // Predicted classes

    void init(int n_classes, int max_batch_size);
    void forward(float* d_logits, int* d_targets, int batch_size);
    void backward(int* d_targets, float* d_grad_logits, int batch_size);
    float get_loss(int batch_size);
    int get_accuracy(int* h_targets, int batch_size);
    void free_memory();
};

// ============================================================
// Complete Network: 784 -> 128 -> 10
// ============================================================

struct MNISTNetwork {
    LinearLayer fc1;        // 784 -> 128
    ReLULayer relu1;
    LinearLayer fc2;        // 128 -> 10
    SoftmaxCrossEntropyLayer loss_layer;

    // Intermediate buffers
    float* d_fc1_out;      // (batch_size x 128)
    float* d_relu_out;     // (batch_size x 128)
    float* d_fc2_out;      // (batch_size x 10)

    // Gradient buffers
    float* d_grad_fc2;     // (batch_size x 10)
    float* d_grad_relu;    // (batch_size x 128)
    float* d_grad_fc1;     // (batch_size x 128)

    int max_batch_size;
    int hidden_size;
    int num_classes;
    int input_size;

    void init(int batch_size, int input_sz = 784, int hidden_sz = 128, int n_classes = 10);
    float forward(float* d_input, int* d_targets, int batch_size);
    void backward(int* d_targets, int batch_size);
    void update(float learning_rate);
    int evaluate(float* d_input, int* h_targets, int batch_size);
    void free_memory();
};

#endif // NN_CUH
