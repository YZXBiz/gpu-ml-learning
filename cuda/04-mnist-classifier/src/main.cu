/*
 * main.cu - MNIST Classifier Training
 *
 * A complete 2-layer neural network trained on MNIST from scratch in CUDA.
 *
 * Network: 784 -> 128 (ReLU) -> 10 (Softmax)
 * Optimizer: SGD
 * Loss: Cross-Entropy
 *
 * Expected accuracy: ~97% on test set
 *
 * Compile: make
 * Run: ./mnist_classifier
 */

#include "../include/nn.cuh"
#include "data_loader.cu"
#include <cstdio>
#include <ctime>

// ============================================================
// Training Configuration
// ============================================================

struct TrainingConfig {
    int batch_size = 64;
    int epochs = 10;
    float learning_rate = 0.1f;
    float lr_decay = 0.95f;     // Multiply LR by this each epoch
    int hidden_size = 128;

    // Data paths
    const char* train_images = "data/train-images-idx3-ubyte";
    const char* train_labels = "data/train-labels-idx1-ubyte";
    const char* test_images = "data/t10k-images-idx3-ubyte";
    const char* test_labels = "data/t10k-labels-idx1-ubyte";
};

// ============================================================
// Training Loop
// ============================================================

void train(MNISTNetwork& net, MNISTDataset& train_data, MNISTDataset& test_data, TrainingConfig& config) {
    printf("\n=== Starting Training ===\n");
    printf("Batch size: %d\n", config.batch_size);
    printf("Learning rate: %.4f\n", config.learning_rate);
    printf("Hidden size: %d\n", config.hidden_size);
    printf("Epochs: %d\n\n", config.epochs);

    int num_batches = train_data.num_samples / config.batch_size;

    CudaTimer timer;
    timer.create();

    for (int epoch = 0; epoch < config.epochs; epoch++) {
        timer.record_start();

        float epoch_loss = 0.0f;
        int epoch_correct = 0;

        // Training loop
        for (int batch = 0; batch < num_batches; batch++) {
            int start = batch * config.batch_size;

            float* d_batch_images;
            int* d_batch_labels;
            train_data.get_batch(start, config.batch_size, &d_batch_images, &d_batch_labels);

            // Forward pass
            float loss = net.forward(d_batch_images, d_batch_labels, config.batch_size);

            // Backward pass
            net.backward(d_batch_labels, config.batch_size);

            // Update weights
            net.update(config.learning_rate);

            epoch_loss += loss;

            // Count correct predictions
            int correct = net.loss_layer.get_accuracy(train_data.labels + start, config.batch_size);
            epoch_correct += correct;

            // Progress indicator
            if ((batch + 1) % 100 == 0) {
                printf("\r  Batch %d/%d, Loss: %.4f", batch + 1, num_batches, loss);
                fflush(stdout);
            }
        }

        timer.record_stop();
        float epoch_time = timer.elapsed_ms();

        // Average loss and accuracy
        epoch_loss /= num_batches;
        float train_acc = 100.0f * epoch_correct / (num_batches * config.batch_size);

        // Evaluate on test set
        int test_correct = 0;
        int test_batches = test_data.num_samples / config.batch_size;
        for (int batch = 0; batch < test_batches; batch++) {
            int start = batch * config.batch_size;
            float* d_batch_images;
            int* d_batch_labels;
            test_data.get_batch(start, config.batch_size, &d_batch_images, &d_batch_labels);
            test_correct += net.evaluate(d_batch_images, test_data.labels + start, config.batch_size);
        }
        float test_acc = 100.0f * test_correct / (test_batches * config.batch_size);

        printf("\rEpoch %d/%d: Loss=%.4f, Train Acc=%.2f%%, Test Acc=%.2f%%, Time=%.1fs, LR=%.4f\n",
               epoch + 1, config.epochs, epoch_loss, train_acc, test_acc, epoch_time / 1000.0f,
               config.learning_rate);

        // Learning rate decay
        config.learning_rate *= config.lr_decay;
    }

    timer.destroy();
    printf("\n=== Training Complete ===\n");
}

// ============================================================
// Main
// ============================================================

int main(int argc, char** argv) {
    printf("=== MNIST Classifier (CUDA) ===\n\n");

    // Check CUDA device
    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        printf("Error: No CUDA devices found!\n");
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Using GPU: %s\n", prop.name);
    printf("Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("Global memory: %.0f MB\n\n", prop.totalGlobalMem / 1e6);

    // Configuration
    TrainingConfig config;

    // Allow command line overrides
    if (argc > 1) config.batch_size = atoi(argv[1]);
    if (argc > 2) config.epochs = atoi(argv[2]);
    if (argc > 3) config.learning_rate = atof(argv[3]);

    // Load data
    printf("Loading MNIST data...\n");

    MNISTDataset train_data, test_data;

    if (!train_data.load_images(config.train_images)) {
        printf("Failed to load training images!\n");
        printf("Please download MNIST data and place in 'data/' directory.\n");
        printf("See the notebook for download instructions.\n");
        return 1;
    }
    if (!train_data.load_labels(config.train_labels)) return 1;

    if (!test_data.load_images(config.test_images)) {
        printf("Failed to load test images!\n");
        return 1;
    }
    if (!test_data.load_labels(config.test_labels)) return 1;

    printf("\nTraining samples: %d\n", train_data.num_samples);
    printf("Test samples: %d\n", test_data.num_samples);

    // Show a sample
    printf("\nSample digit from training set:\n");
    train_data.print_sample(0);

    // Copy to device
    printf("\nTransferring data to GPU...\n");
    train_data.to_device();
    test_data.to_device();

    // Initialize network
    printf("Initializing network...\n");
    MNISTNetwork net;
    net.init(config.batch_size, 784, config.hidden_size, 10);

    // Train
    train(net, train_data, test_data, config);

    // Final evaluation
    printf("\nFinal Test Evaluation:\n");
    int total_correct = 0;
    int test_batches = test_data.num_samples / config.batch_size;
    for (int batch = 0; batch < test_batches; batch++) {
        int start = batch * config.batch_size;
        float* d_batch_images;
        int* d_batch_labels;
        test_data.get_batch(start, config.batch_size, &d_batch_images, &d_batch_labels);
        total_correct += net.evaluate(d_batch_images, test_data.labels + start, config.batch_size);
    }
    float final_acc = 100.0f * total_correct / (test_batches * config.batch_size);
    printf("Test Accuracy: %.2f%% (%d/%d)\n", final_acc, total_correct, test_batches * config.batch_size);

    // Cleanup
    net.free_memory();
    train_data.free_memory();
    test_data.free_memory();

    printf("\nDone!\n");
    return 0;
}
