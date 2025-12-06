/*
 * data_loader.cu - MNIST Data Loading
 *
 * Loads MNIST dataset from IDX file format.
 * The dataset contains 60,000 training and 10,000 test images of handwritten digits.
 *
 * IDX file format:
 * - Images: magic number (4 bytes), num images (4 bytes), rows (4 bytes), cols (4 bytes), pixel data
 * - Labels: magic number (4 bytes), num labels (4 bytes), label data
 *
 * All integers are big-endian.
 */

#include "../include/cuda_utils.cuh"
#include <cstdio>
#include <cstdlib>

// Reverse bytes for big-endian to little-endian conversion
int reverse_int(int i) {
    unsigned char c1, c2, c3, c4;
    c1 = i & 255;
    c2 = (i >> 8) & 255;
    c3 = (i >> 16) & 255;
    c4 = (i >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

// ============================================================
// MNIST Dataset Structure
// ============================================================

struct MNISTDataset {
    float* images;      // Normalized pixel values [0, 1]
    int* labels;
    int num_samples;
    int image_size;     // 28 * 28 = 784

    // Device memory
    float* d_images;
    int* d_labels;

    bool load_images(const char* filename) {
        FILE* file = fopen(filename, "rb");
        if (!file) {
            printf("Error: Cannot open %s\n", filename);
            return false;
        }

        int magic, num, rows, cols;
        fread(&magic, sizeof(int), 1, file);
        fread(&num, sizeof(int), 1, file);
        fread(&rows, sizeof(int), 1, file);
        fread(&cols, sizeof(int), 1, file);

        magic = reverse_int(magic);
        num = reverse_int(num);
        rows = reverse_int(rows);
        cols = reverse_int(cols);

        if (magic != 2051) {
            printf("Error: Invalid magic number for images: %d\n", magic);
            fclose(file);
            return false;
        }

        num_samples = num;
        image_size = rows * cols;

        printf("Loading %d images (%dx%d)...\n", num_samples, rows, cols);

        images = (float*)malloc(num_samples * image_size * sizeof(float));

        unsigned char* buffer = (unsigned char*)malloc(image_size);
        for (int i = 0; i < num_samples; i++) {
            fread(buffer, 1, image_size, file);
            for (int j = 0; j < image_size; j++) {
                // Normalize to [0, 1]
                images[i * image_size + j] = buffer[j] / 255.0f;
            }
        }

        free(buffer);
        fclose(file);
        return true;
    }

    bool load_labels(const char* filename) {
        FILE* file = fopen(filename, "rb");
        if (!file) {
            printf("Error: Cannot open %s\n", filename);
            return false;
        }

        int magic, num;
        fread(&magic, sizeof(int), 1, file);
        fread(&num, sizeof(int), 1, file);

        magic = reverse_int(magic);
        num = reverse_int(num);

        if (magic != 2049) {
            printf("Error: Invalid magic number for labels: %d\n", magic);
            fclose(file);
            return false;
        }

        if (num != num_samples) {
            printf("Warning: Label count (%d) doesn't match image count (%d)\n", num, num_samples);
        }

        printf("Loading %d labels...\n", num);

        labels = (int*)malloc(num_samples * sizeof(int));

        unsigned char* buffer = (unsigned char*)malloc(num_samples);
        fread(buffer, 1, num_samples, file);
        for (int i = 0; i < num_samples; i++) {
            labels[i] = (int)buffer[i];
        }

        free(buffer);
        fclose(file);
        return true;
    }

    void to_device() {
        d_images = cuda_malloc_float(num_samples * image_size);
        d_labels = cuda_malloc_int(num_samples);

        cuda_memcpy_to_device(d_images, images, num_samples * image_size);
        cuda_memcpy_int_to_device(d_labels, labels, num_samples);

        printf("Copied data to GPU\n");
    }

    void get_batch(int start, int batch_size, float** d_batch_images, int** d_batch_labels) {
        *d_batch_images = d_images + start * image_size;
        *d_batch_labels = d_labels + start;
    }

    void free_memory() {
        free(images);
        free(labels);
        if (d_images) cudaFree(d_images);
        if (d_labels) cudaFree(d_labels);
    }

    void print_sample(int idx) {
        if (idx >= num_samples) return;

        printf("Sample %d, Label: %d\n", idx, labels[idx]);

        for (int row = 0; row < 28; row++) {
            for (int col = 0; col < 28; col++) {
                float pixel = images[idx * image_size + row * 28 + col];
                if (pixel > 0.8f) printf("##");
                else if (pixel > 0.5f) printf("++");
                else if (pixel > 0.2f) printf("..");
                else printf("  ");
            }
            printf("\n");
        }
    }
};

// ============================================================
// Data Augmentation (optional, for better training)
// ============================================================

// Simple random horizontal shift
void augment_batch(float* images, int batch_size, int image_size, int shift_range = 2) {
    int height = 28;
    int width = 28;

    for (int b = 0; b < batch_size; b++) {
        float* img = images + b * image_size;
        int shift = (rand() % (2 * shift_range + 1)) - shift_range;

        if (shift == 0) continue;

        float temp[784];
        for (int i = 0; i < image_size; i++) temp[i] = 0;

        for (int row = 0; row < height; row++) {
            for (int col = 0; col < width; col++) {
                int new_col = col + shift;
                if (new_col >= 0 && new_col < width) {
                    temp[row * width + new_col] = img[row * width + col];
                }
            }
        }

        for (int i = 0; i < image_size; i++) img[i] = temp[i];
    }
}
