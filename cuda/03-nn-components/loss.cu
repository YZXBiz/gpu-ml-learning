/*
 * loss.cu - Loss Functions for Neural Networks
 *
 * Loss functions measure how wrong our predictions are.
 * For classification, we use Softmax + Cross-Entropy Loss.
 *
 * Softmax: Converts logits to probabilities
 *   p_i = exp(z_i) / sum(exp(z_j))
 *
 * Cross-Entropy Loss: Measures prediction quality
 *   L = -sum(y_true * log(y_pred))
 *   For one-hot targets: L = -log(p[correct_class])
 *
 * The magic: Combined gradient is simply (p - y)
 *   If target is class 2 and we predicted [0.1, 0.2, 0.7]:
 *   grad = [0.1-0, 0.2-0, 0.7-1] = [0.1, 0.2, -0.3]
 *
 * Compile: nvcc -O3 -o loss loss.cu
 * Run: ./loss
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

// ============================================================
// Softmax + Cross-Entropy Forward
// ============================================================

/*
 * Softmax forward - processes one sample per thread block
 *
 * Uses parallel reduction for max and sum
 * Stores softmax output for backward pass
 */
__global__ void softmax_forward_batch(float* logits, float* probs, int batch_size, int num_classes) {
    int sample = blockIdx.x;  // One block per sample
    int tid = threadIdx.x;

    extern __shared__ float shared[];
    float* s_max = shared;
    float* s_sum = shared + blockDim.x;

    if (sample >= batch_size) return;

    float* sample_logits = logits + sample * num_classes;
    float* sample_probs = probs + sample * num_classes;

    // Step 1: Find max (for numerical stability)
    float local_max = -FLT_MAX;
    for (int i = tid; i < num_classes; i += blockDim.x) {
        local_max = fmaxf(local_max, sample_logits[i]);
    }
    s_max[tid] = local_max;
    __syncthreads();

    // Parallel reduction for max
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        }
        __syncthreads();
    }
    float max_val = s_max[0];

    // Step 2: Compute exp(x - max) and sum
    float local_sum = 0.0f;
    for (int i = tid; i < num_classes; i += blockDim.x) {
        float exp_val = expf(sample_logits[i] - max_val);
        sample_probs[i] = exp_val;  // Store temporarily
        local_sum += exp_val;
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    // Parallel reduction for sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    float sum_val = s_sum[0];

    // Step 3: Normalize
    for (int i = tid; i < num_classes; i += blockDim.x) {
        sample_probs[i] /= sum_val;
    }
}

/*
 * Cross-entropy loss: L = -sum(y_true * log(y_pred))
 * For one-hot labels: L = -log(prob[target])
 */
__global__ void cross_entropy_loss(float* probs, int* targets, float* losses, int batch_size, int num_classes) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;

    if (sample < batch_size) {
        int target = targets[sample];
        float prob = probs[sample * num_classes + target];
        // Clamp prob to avoid log(0)
        prob = fmaxf(prob, 1e-7f);
        losses[sample] = -logf(prob);
    }
}

// ============================================================
// Softmax + Cross-Entropy Backward
// ============================================================

/*
 * The beautiful part: gradient of softmax + cross-entropy is simply (probs - one_hot_targets)
 *
 * For sample i with target class t:
 *   grad[i][j] = probs[i][j] - (j == t ? 1 : 0)
 */
__global__ void softmax_cross_entropy_backward(float* probs, int* targets, float* grad, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_classes;

    if (idx < total) {
        int sample = idx / num_classes;
        int cls = idx % num_classes;
        int target = targets[sample];

        // grad = prob - one_hot
        grad[idx] = probs[idx] - (cls == target ? 1.0f : 0.0f);
    }
}

// ============================================================
// Compute accuracy
// ============================================================

__global__ void compute_predictions(float* probs, int* predictions, int batch_size, int num_classes) {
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
// Test
// ============================================================

void print_array(const char* name, float* arr, int rows, int cols) {
    printf("%s:\n", name);
    for (int i = 0; i < rows; i++) {
        printf("  [");
        for (int j = 0; j < cols; j++) {
            printf("%7.4f%s", arr[i * cols + j], j < cols - 1 ? ", " : "");
        }
        printf("]\n");
    }
}

int main() {
    printf("=== Softmax + Cross-Entropy Loss ===\n\n");

    int batch_size = 4;
    int num_classes = 5;

    // Create sample logits (raw network output)
    float h_logits[] = {
        // Sample 0: highest at class 2
        1.0f, 2.0f, 5.0f, 1.0f, 0.5f,
        // Sample 1: highest at class 0
        4.0f, 1.0f, 0.5f, 0.5f, 1.0f,
        // Sample 2: highest at class 4
        0.5f, 0.5f, 0.5f, 1.0f, 3.0f,
        // Sample 3: uncertain
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f
    };

    // True labels
    int h_targets[] = {2, 0, 4, 1};  // Correct, correct, correct, wrong

    // Allocate device memory
    float *d_logits, *d_probs, *d_losses, *d_grad;
    int *d_targets, *d_predictions;

    CUDA_CHECK(cudaMalloc(&d_logits, batch_size * num_classes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_probs, batch_size * num_classes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_losses, batch_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad, batch_size * num_classes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_targets, batch_size * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_predictions, batch_size * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits, batch_size * num_classes * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_targets, h_targets, batch_size * sizeof(int), cudaMemcpyHostToDevice));

    // Print input
    print_array("Logits (raw network output)", h_logits, batch_size, num_classes);
    printf("\nTargets: [%d, %d, %d, %d]\n", h_targets[0], h_targets[1], h_targets[2], h_targets[3]);

    // Softmax forward
    int threads = 128;
    int shared_size = 2 * threads * sizeof(float);
    softmax_forward_batch<<<batch_size, threads, shared_size>>>(d_logits, d_probs, batch_size, num_classes);

    float* h_probs = (float*)malloc(batch_size * num_classes * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_probs, d_probs, batch_size * num_classes * sizeof(float),
                          cudaMemcpyDeviceToHost));

    printf("\n");
    print_array("Softmax probabilities", h_probs, batch_size, num_classes);

    // Verify probabilities sum to 1
    printf("\nProbability sums: ");
    for (int i = 0; i < batch_size; i++) {
        float sum = 0.0f;
        for (int j = 0; j < num_classes; j++) {
            sum += h_probs[i * num_classes + j];
        }
        printf("%.4f ", sum);
    }
    printf("\n");

    // Cross-entropy loss
    int loss_blocks = (batch_size + 255) / 256;
    cross_entropy_loss<<<loss_blocks, 256>>>(d_probs, d_targets, d_losses, batch_size, num_classes);

    float* h_losses = (float*)malloc(batch_size * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_losses, d_losses, batch_size * sizeof(float), cudaMemcpyDeviceToHost));

    printf("\nCross-entropy losses per sample:\n");
    float total_loss = 0.0f;
    for (int i = 0; i < batch_size; i++) {
        printf("  Sample %d (target=%d): loss=%.4f\n", i, h_targets[i], h_losses[i]);
        total_loss += h_losses[i];
    }
    printf("Mean loss: %.4f\n", total_loss / batch_size);

    // Backward pass
    int grad_blocks = (batch_size * num_classes + 255) / 256;
    softmax_cross_entropy_backward<<<grad_blocks, 256>>>(d_probs, d_targets, d_grad, batch_size, num_classes);

    float* h_grad = (float*)malloc(batch_size * num_classes * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_grad, d_grad, batch_size * num_classes * sizeof(float),
                          cudaMemcpyDeviceToHost));

    printf("\n");
    print_array("Gradient (probs - one_hot)", h_grad, batch_size, num_classes);

    // Compute predictions and accuracy
    compute_predictions<<<loss_blocks, 256>>>(d_probs, d_predictions, batch_size, num_classes);

    int* h_predictions = (int*)malloc(batch_size * sizeof(int));
    CUDA_CHECK(cudaMemcpy(h_predictions, d_predictions, batch_size * sizeof(int), cudaMemcpyDeviceToHost));

    printf("\nPredictions vs Targets:\n");
    int correct = 0;
    for (int i = 0; i < batch_size; i++) {
        int pred = h_predictions[i];
        int target = h_targets[i];
        int is_correct = (pred == target);
        correct += is_correct;
        printf("  Sample %d: predicted=%d, target=%d %s\n", i, pred, target,
               is_correct ? "(correct)" : "(WRONG)");
    }
    printf("Accuracy: %d/%d = %.1f%%\n", correct, batch_size, 100.0f * correct / batch_size);

    // Cleanup
    free(h_probs);
    free(h_losses);
    free(h_grad);
    free(h_predictions);
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_probs));
    CUDA_CHECK(cudaFree(d_losses));
    CUDA_CHECK(cudaFree(d_grad));
    CUDA_CHECK(cudaFree(d_targets));
    CUDA_CHECK(cudaFree(d_predictions));

    printf("\n=== Key Insights ===\n");
    printf("1. Softmax converts logits to probabilities (sum to 1)\n");
    printf("2. Cross-entropy loss = -log(prob[correct_class])\n");
    printf("3. Lower loss for confident correct predictions\n");
    printf("4. Gradient = probs - one_hot (beautifully simple!)\n");
    printf("5. Gradient pushes probability toward the correct class\n");

    return 0;
}
