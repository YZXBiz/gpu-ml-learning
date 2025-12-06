# Makefile for MNIST Classifier
#
# Build: make
# Clean: make clean
# Run: ./mnist_classifier

# Compiler
NVCC = nvcc

# Flags
NVCC_FLAGS = -O3 -std=c++11
INCLUDES = -I./include

# Source files
SRC_DIR = src
SRCS = $(SRC_DIR)/main.cu $(SRC_DIR)/layers.cu

# Output
TARGET = mnist_classifier

# Default target
all: $(TARGET)

$(TARGET): $(SRCS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -o $@ $(SRC_DIR)/main.cu

# Download MNIST data
data:
	@echo "Creating data directory..."
	@mkdir -p data
	@echo "Downloading MNIST dataset..."
	@curl -s -o data/train-images-idx3-ubyte.gz http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz
	@curl -s -o data/train-labels-idx1-ubyte.gz http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz
	@curl -s -o data/t10k-images-idx3-ubyte.gz http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz
	@curl -s -o data/t10k-labels-idx1-ubyte.gz http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz
	@echo "Extracting..."
	@gunzip -f data/*.gz
	@echo "Done! MNIST data is in data/"

# Clean build files
clean:
	rm -f $(TARGET)

# Clean everything including data
distclean: clean
	rm -rf data

# Run with default settings
run: $(TARGET)
	./$(TARGET)

# Run with custom settings: make run-custom BATCH=128 EPOCHS=20 LR=0.05
run-custom: $(TARGET)
	./$(TARGET) $(BATCH) $(EPOCHS) $(LR)

.PHONY: all clean distclean data run run-custom
