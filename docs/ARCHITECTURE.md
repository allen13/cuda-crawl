# CUDA Neural Network Architecture Document

## Quick, Draw! Doodle Classifier - Technical Deep Dive

This document provides comprehensive technical details for implementing a GPU-accelerated neural network from scratch in CUDA C++ to classify hand-drawn doodles.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Dataset Specifications](#2-dataset-specifications)
3. [Network Architecture](#3-network-architecture)
4. [CUDA Kernel Specifications](#4-cuda-kernel-specifications)
5. [Memory Management](#5-memory-management)
6. [Class Hierarchy](#6-class-hierarchy)
7. [Data Pipeline](#7-data-pipeline)
8. [Training Algorithm](#8-training-algorithm)
9. [Performance Considerations](#9-performance-considerations)
10. [Error Handling](#10-error-handling)
11. [File Format Specifications](#11-file-format-specifications)
12. [API Reference](#12-api-reference)

---

## 1. System Overview

### 1.1 Design Philosophy

This implementation prioritizes **learning over performance**. We deliberately avoid cuBLAS and cuDNN to understand the fundamental CUDA programming patterns required for deep learning:

- Manual memory management with `cudaMalloc`/`cudaFree`
- Custom kernel implementations for all operations
- Explicit host-device data transfers
- Hand-tuned thread block configurations

### 1.2 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Training Application                          │
│                         (src/train_doodles.cpp)                         │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            Network Container                            │
│                         (src/nn/network.cu)                             │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐           │
│  │ Linear  │→│  ReLU   │→│ Dropout │→│ Linear  │→│ Softmax │→ ...     │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘ └─────────┘           │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                              Tensor Class                               │
│                          (src/nn/tensor.cu)                             │
│            GPU memory wrapper with automatic gradient tracking          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            CUDA Kernels                                 │
│  ┌──────────┐ ┌──────────────┐ ┌────────┐ ┌───────────┐ ┌───────────┐  │
│  │  MatMul  │ │ Activations  │ │  Loss  │ │ Optimizer │ │  Utilities │  │
│  └──────────┘ └──────────────┘ └────────┘ └───────────┘ └───────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           CUDA Runtime                                  │
│                    Device Memory, Streams, Events                       │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.3 Data Flow

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Raw .npy   │───▶│  Binary File │───▶│  Host Memory │───▶│Device Memory │
│    Files     │    │   (cached)   │    │   (pinned)   │    │   (GPU)      │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
     Python             C++ Load           cudaMemcpy          Training
   Preprocessing        on startup         per batch           happens here
```

---

## 2. Dataset Specifications

### 2.1 Quick, Draw! Dataset

**Source**: Google Cloud Storage - `gs://quickdraw_dataset/full/numpy_bitmap/`

**Selected Categories** (10 classes):
| Index | Category | Rationale |
|-------|----------|-----------|
| 0 | cat | Popular, distinctive shape |
| 1 | dog | Similar to cat, tests discrimination |
| 2 | fish | Simple curved shape |
| 3 | bird | Wings create unique patterns |
| 4 | apple | Circular with stem |
| 5 | banana | Curved, asymmetric |
| 6 | car | Rectangular with wheels |
| 7 | bicycle | Complex with circles |
| 8 | house | Geometric shapes |
| 9 | tree | Organic branching |

### 2.2 Data Format

**Original Format** (from Google):
- NumPy `.npy` files
- Shape: `(N, 784)` - flattened 28x28 images
- Dtype: `uint8` (0-255)
- Each category: ~100,000+ samples

**Processed Format** (our binary format):
```
Header (16 bytes):
  - Magic number: 0x44524157 ("DRAW" in ASCII)  [4 bytes]
  - Version: 1                                    [4 bytes]
  - Num samples: N                                [4 bytes]
  - Image size: 784                               [4 bytes]

Data (N * 785 bytes per sample):
  - Label: uint8 (0-9)                            [1 byte]
  - Pixels: uint8[784]                            [784 bytes]
```

### 2.3 Dataset Splits

| Split | Samples/Class | Total Samples | Purpose |
|-------|---------------|---------------|---------|
| Train | 10,000 | 100,000 | Model training |
| Validation | 1,000 | 10,000 | Hyperparameter tuning |
| Test | 1,000 | 10,000 | Final evaluation |

### 2.4 Preprocessing Pipeline

```cpp
// Normalization: [0, 255] → [0.0, 1.0]
float normalized = static_cast<float>(pixel) / 255.0f;

// Optional: Mean subtraction (per-channel, computed on training set)
// Quick, Draw! mean ≈ 0.0 (mostly white background)
// We skip this for simplicity

// No data augmentation in v1 (could add rotation, scaling later)
```

---

## 3. Network Architecture

### 3.1 Layer Configuration

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 0: Input                                                         │
│  Shape: (batch_size, 784)                                               │
│  Notes: Flattened 28x28 grayscale image                                │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 1: Linear (Fully Connected)                                      │
│  Input:  (batch_size, 784)                                              │
│  Output: (batch_size, 512)                                              │
│  Weights: (512, 784) = 401,408 parameters                              │
│  Bias:    (512,)     = 512 parameters                                  │
│  Total:   401,920 parameters                                            │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 2: ReLU Activation                                               │
│  Operation: output = max(0, input)                                      │
│  Shape: (batch_size, 512) → (batch_size, 512)                          │
│  Parameters: 0                                                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 3: Dropout                                                       │
│  Probability: 0.2 (drop 20% of neurons)                                │
│  Training: Apply mask, scale by 1/(1-p)                                │
│  Inference: Identity (no dropout)                                       │
│  Parameters: 0                                                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 4: Linear                                                        │
│  Input:  (batch_size, 512)                                              │
│  Output: (batch_size, 256)                                              │
│  Weights: (256, 512) = 131,072 parameters                              │
│  Bias:    (256,)     = 256 parameters                                  │
│  Total:   131,328 parameters                                            │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 5: ReLU                                                          │
│  Layer 6: Dropout (0.2)                                                 │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 7: Linear                                                        │
│  Input:  (batch_size, 256)                                              │
│  Output: (batch_size, 128)                                              │
│  Weights: (128, 256) = 32,768 parameters                               │
│  Bias:    (128,)     = 128 parameters                                  │
│  Total:   32,896 parameters                                             │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 8: ReLU                                                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 9: Linear                                                        │
│  Input:  (batch_size, 128)                                              │
│  Output: (batch_size, 10)                                               │
│  Weights: (10, 128) = 1,280 parameters                                 │
│  Bias:    (10,)     = 10 parameters                                    │
│  Total:   1,290 parameters                                              │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 10: Softmax                                                      │
│  Operation: softmax(x)_i = exp(x_i) / Σ exp(x_j)                       │
│  Output: (batch_size, 10) probability distribution                     │
│  Parameters: 0                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Parameter Summary

| Layer | Parameters | Cumulative |
|-------|------------|------------|
| Linear1 (784→512) | 401,920 | 401,920 |
| Linear2 (512→256) | 131,328 | 533,248 |
| Linear3 (256→128) | 32,896 | 566,144 |
| Linear4 (128→10) | 1,290 | **567,434** |

**Total Parameters**: 567,434 (≈ 2.2 MB in float32)

### 3.3 Weight Initialization

**He Initialization** (for ReLU networks):
```
W ~ N(0, sqrt(2 / fan_in))
b = 0
```

Rationale: Maintains variance through layers when using ReLU activation.

```cpp
// Example for Linear(784, 512)
float std_dev = sqrtf(2.0f / 784.0f);  // ≈ 0.0505
// Weights sampled from N(0, 0.0505)
```

---

## 4. CUDA Kernel Specifications

### 4.1 Matrix Multiplication

The most critical kernel - determines overall training performance.

#### 4.1.1 Naive Implementation

```cpp
__global__ void matmulNaiveKernel(
    const float* A,  // [M x K]
    const float* B,  // [K x N]
    float* C,        // [M x N]
    int M, int N, int K
) {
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

// Launch configuration
dim3 blockDim(16, 16);
dim3 gridDim((N + 15) / 16, (M + 15) / 16);
```

**Complexity Analysis**:
- Global memory reads per output element: 2K
- Global memory bandwidth bound
- No data reuse

#### 4.1.2 Tiled Implementation with Shared Memory

```cpp
#define TILE_SIZE 16

__global__ void matmulTiledKernel(
    const float* A,  // [M x K]
    const float* B,  // [K x N]
    float* C,        // [M x N]
    int M, int N, int K
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    // Loop over tiles
    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Collaborative load into shared memory
        int a_col = t * TILE_SIZE + tx;
        int b_row = t * TILE_SIZE + ty;
        
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        
        __syncthreads();
        
        // Compute partial dot product
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
```

**Optimization Details**:

| Aspect | Naive | Tiled |
|--------|-------|-------|
| Global memory reads/output | 2K | 2K/TILE_SIZE |
| Shared memory/block | 0 | 2 × TILE_SIZE² × 4 bytes |
| Registers/thread | ~4 | ~8-10 |
| Expected speedup | 1x | 10-20x |

**Memory Layout Visualization**:
```
Matrix A [M x K]              Matrix B [K x N]
┌─────────────────┐           ┌─────────────────┐
│ ░░░░ │         │           │ ░ │             │
│ ░░░░ │         │           │ ░ │             │
│ ░░░░ │  ...    │           │ ░ │    ...      │
│ ░░░░ │         │           │ ░ │             │
├──────┤         │           ├───┤             │
│      │         │           │   │             │
│      │         │           │   │             │
└─────────────────┘           └─────────────────┘
  ↑ Tile loaded                 ↑ Tile loaded
  into shared mem               into shared mem
  
              ↓ ↓ Compute ↓ ↓
              
        Matrix C [M x N]
        ┌─────────────────┐
        │ ▓▓▓▓ │         │
        │ ▓▓▓▓ │         │
        │ ▓▓▓▓ │  ...    │
        │ ▓▓▓▓ │         │
        ├──────┤         │
        │      │         │
        └─────────────────┘
          ↑ Output tile
```

#### 4.1.3 Transposed Matrix Multiplication

For backpropagation, we need: `C = A^T × B` and `C = A × B^T`

```cpp
__global__ void matmulATBKernel(
    const float* A,  // [K x M] but accessed as A^T [M x K]
    const float* B,  // [K x N]
    float* C,        // [M x N]
    int M, int N, int K
) {
    // Similar to tiled, but A access pattern is transposed:
    // A[row * K + a_col] becomes A[a_col * M + row]
    // ... implementation details ...
}
```

### 4.2 Activation Functions

#### 4.2.1 ReLU Forward

```cpp
__global__ void reluForwardKernel(
    const float* input,
    float* output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

// Launch: <<<(size + 255) / 256, 256>>>
```

#### 4.2.2 ReLU Backward

```cpp
__global__ void reluBackwardKernel(
    const float* grad_output,
    const float* input,  // Original input (cached during forward)
    float* grad_input,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad_input[idx] = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
    }
}
```

#### 4.2.3 Softmax Forward (Numerically Stable)

```cpp
__global__ void softmaxForwardKernel(
    const float* input,   // [batch_size x num_classes]
    float* output,        // [batch_size x num_classes]
    int batch_size,
    int num_classes
) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    
    extern __shared__ float shared[];
    float* max_val = shared;
    float* sum_exp = shared + 1;
    
    if (batch_idx >= batch_size) return;
    
    const float* in_row = input + batch_idx * num_classes;
    float* out_row = output + batch_idx * num_classes;
    
    // Step 1: Find max (parallel reduction)
    float local_max = -INFINITY;
    for (int i = tid; i < num_classes; i += blockDim.x) {
        local_max = fmaxf(local_max, in_row[i]);
    }
    
    // Warp-level reduction for max
    for (int offset = 16; offset > 0; offset /= 2) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    
    if (tid == 0) max_val[0] = local_max;
    __syncthreads();
    float max_v = max_val[0];
    
    // Step 2: Compute sum of exp(x - max)
    float local_sum = 0.0f;
    for (int i = tid; i < num_classes; i += blockDim.x) {
        local_sum += expf(in_row[i] - max_v);
    }
    
    // Warp-level reduction for sum
    for (int offset = 16; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }
    
    if (tid == 0) sum_exp[0] = local_sum;
    __syncthreads();
    float sum_v = sum_exp[0];
    
    // Step 3: Compute softmax
    for (int i = tid; i < num_classes; i += blockDim.x) {
        out_row[i] = expf(in_row[i] - max_v) / sum_v;
    }
}

// Launch: <<<batch_size, 32, 2 * sizeof(float)>>>
// One block per sample, 32 threads (one warp)
```

### 4.3 Loss Functions

#### 4.3.1 Cross-Entropy Loss

```cpp
__global__ void crossEntropyLossKernel(
    const float* predictions,  // [batch_size x num_classes] (after softmax)
    const int* labels,         // [batch_size]
    float* losses,             // [batch_size]
    int batch_size,
    int num_classes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        int label = labels[idx];
        float pred = predictions[idx * num_classes + label];
        // Clamp to prevent log(0)
        pred = fmaxf(pred, 1e-7f);
        losses[idx] = -logf(pred);
    }
}

// Mean loss computed via reduction kernel or on CPU
```

#### 4.3.2 Softmax + Cross-Entropy Backward (Combined)

This is the elegant shortcut: gradient of softmax-CE is simply `(softmax_output - one_hot_label)`.

```cpp
__global__ void softmaxCrossEntropyBackwardKernel(
    const float* softmax_output,  // [batch_size x num_classes]
    const int* labels,            // [batch_size]
    float* grad_input,            // [batch_size x num_classes]
    int batch_size,
    int num_classes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_classes;
    
    if (idx < total) {
        int batch_idx = idx / num_classes;
        int class_idx = idx % num_classes;
        int label = labels[batch_idx];
        
        // grad = softmax - one_hot
        float grad = softmax_output[idx];
        if (class_idx == label) {
            grad -= 1.0f;
        }
        // Scale by 1/batch_size for mean reduction
        grad_input[idx] = grad / static_cast<float>(batch_size);
    }
}
```

### 4.4 Optimizer Kernels

#### 4.4.1 SGD with Momentum

```cpp
__global__ void sgdMomentumKernel(
    float* weights,
    const float* gradients,
    float* velocity,
    float learning_rate,
    float momentum,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // v = momentum * v - lr * grad
        float v = momentum * velocity[idx] - learning_rate * gradients[idx];
        velocity[idx] = v;
        // w = w + v
        weights[idx] += v;
    }
}
```

#### 4.4.2 Adam Optimizer (Stretch Goal)

```cpp
__global__ void adamKernel(
    float* weights,
    const float* gradients,
    float* m,  // First moment
    float* v,  // Second moment
    float lr,
    float beta1,    // 0.9
    float beta2,    // 0.999
    float epsilon,  // 1e-8
    int t,          // Timestep
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float g = gradients[idx];
        
        // Update biased moments
        m[idx] = beta1 * m[idx] + (1.0f - beta1) * g;
        v[idx] = beta2 * v[idx] + (1.0f - beta2) * g * g;
        
        // Bias correction
        float m_hat = m[idx] / (1.0f - powf(beta1, t));
        float v_hat = v[idx] / (1.0f - powf(beta2, t));
        
        // Update weights
        weights[idx] -= lr * m_hat / (sqrtf(v_hat) + epsilon);
    }
}
```

### 4.5 Utility Kernels

#### 4.5.1 Bias Addition

```cpp
__global__ void biasAddKernel(
    float* input,       // [batch_size x features] - modified in place
    const float* bias,  // [features]
    int batch_size,
    int features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * features) {
        int feature_idx = idx % features;
        input[idx] += bias[feature_idx];
    }
}
```

#### 4.5.2 Dropout Forward

```cpp
__global__ void dropoutForwardKernel(
    const float* input,
    float* output,
    float* mask,  // Store mask for backward pass
    float drop_prob,
    unsigned long long seed,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Initialize cuRAND state
        curandState state;
        curand_init(seed, idx, 0, &state);
        
        float rand = curand_uniform(&state);
        float keep_prob = 1.0f - drop_prob;
        
        if (rand < keep_prob) {
            mask[idx] = 1.0f / keep_prob;  // Inverted dropout
            output[idx] = input[idx] * mask[idx];
        } else {
            mask[idx] = 0.0f;
            output[idx] = 0.0f;
        }
    }
}
```

#### 4.5.3 Dropout Backward

```cpp
__global__ void dropoutBackwardKernel(
    const float* grad_output,
    const float* mask,
    float* grad_input,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad_input[idx] = grad_output[idx] * mask[idx];
    }
}
```

#### 4.5.4 He Initialization

```cpp
__global__ void heInitKernel(
    float* weights,
    int fan_in,
    unsigned long long seed,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        curandState state;
        curand_init(seed, idx, 0, &state);
        
        // He initialization: N(0, sqrt(2/fan_in))
        float std_dev = sqrtf(2.0f / static_cast<float>(fan_in));
        weights[idx] = curand_normal(&state) * std_dev;
    }
}
```

#### 4.5.5 Argmax (for prediction)

```cpp
__global__ void argmaxKernel(
    const float* input,  // [batch_size x num_classes]
    int* output,         // [batch_size]
    int batch_size,
    int num_classes
) {
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx < batch_size) {
        const float* row = input + batch_idx * num_classes;
        
        int max_idx = 0;
        float max_val = row[0];
        
        for (int i = 1; i < num_classes; i++) {
            if (row[i] > max_val) {
                max_val = row[i];
                max_idx = i;
            }
        }
        
        output[batch_idx] = max_idx;
    }
}
```

---

## 5. Memory Management

### 5.1 Tensor Memory Layout

All tensors use **row-major** (C-style) layout:

```
Tensor shape: [D0, D1, D2, ..., Dn]
Element at [i0, i1, i2, ..., in]:
  offset = i0 * (D1*D2*...*Dn) + i1 * (D2*...*Dn) + ... + in

Example: [batch_size=128, features=784]
Element [b, f] at offset: b * 784 + f
```

### 5.2 Memory Pool Strategy

To reduce allocation overhead during training:

```cpp
class MemoryPool {
public:
    MemoryPool(size_t initial_size = 256 * 1024 * 1024);  // 256 MB
    
    float* allocate(size_t num_floats);
    void deallocate(float* ptr);
    void reset();  // Called between batches
    
private:
    float* pool_;
    size_t pool_size_;
    size_t offset_;
};
```

### 5.3 Memory Requirements

| Data | Size (batch=128) | Notes |
|------|------------------|-------|
| Input batch | 128 × 784 × 4 = 401 KB | |
| Labels | 128 × 4 = 512 B | |
| Layer 1 output | 128 × 512 × 4 = 262 KB | |
| Layer 1 weights | 512 × 784 × 4 = 1.6 MB | Persistent |
| Layer 1 gradients | 512 × 784 × 4 = 1.6 MB | Persistent |
| Layer 1 velocity | 512 × 784 × 4 = 1.6 MB | Persistent |
| ... | ... | |
| **Total Weights** | 567,434 × 4 = **2.2 MB** | |
| **Total Gradients** | 567,434 × 4 = **2.2 MB** | |
| **Total Velocity** | 567,434 × 4 = **2.2 MB** | |
| **Total Activations** | ~4 MB | Per batch |
| **Peak Usage** | ~**15 MB** | Comfortable |

### 5.4 Host-Device Transfer Pattern

```cpp
// Batch preparation (can be overlapped with computation)
void DataLoader::prepareBatch(int batch_idx) {
    // 1. Load from disk to host memory (if not cached)
    // 2. Shuffle indices
    // 3. Copy batch to pinned memory
    // 4. Async copy to device
    
    cudaMemcpyAsync(
        d_batch_images,
        h_pinned_images,
        batch_size * 784 * sizeof(float),
        cudaMemcpyHostToDevice,
        stream_
    );
    
    cudaMemcpyAsync(
        d_batch_labels,
        h_pinned_labels,
        batch_size * sizeof(int),
        cudaMemcpyHostToDevice,
        stream_
    );
}
```

---

## 6. Class Hierarchy

### 6.1 UML Class Diagram

```
┌───────────────────────────────────────────────────────────────┐
│                          Tensor                               │
├───────────────────────────────────────────────────────────────┤
│ - data_: float*           // Device pointer                   │
│ - grad_: float*           // Gradient (device)                │
│ - shape_: std::vector<int>                                    │
│ - size_: int                                                  │
│ - requires_grad_: bool                                        │
├───────────────────────────────────────────────────────────────┤
│ + Tensor(shape, requires_grad)                                │
│ + ~Tensor()                                                   │
│ + data() : float*                                             │
│ + grad() : float*                                             │
│ + shape() : std::vector<int>                                  │
│ + size() : int                                                │
│ + copyFromHost(float*)                                        │
│ + copyToHost(float*)                                          │
│ + zeroGrad()                                                  │
│ + fill(float)                                                 │
└───────────────────────────────────────────────────────────────┘
                              △
                              │ uses
                              │
┌───────────────────────────────────────────────────────────────┐
│                       Layer (abstract)                        │
├───────────────────────────────────────────────────────────────┤
│ # is_training_: bool                                          │
├───────────────────────────────────────────────────────────────┤
│ + forward(Tensor&) : Tensor        [pure virtual]             │
│ + backward(Tensor&) : Tensor       [pure virtual]             │
│ + updateWeights(lr, momentum)      [virtual, empty default]   │
│ + setTraining(bool)                [virtual]                  │
│ + parameters() : vector<Tensor*>   [virtual, empty default]   │
└───────────────────────────────────────────────────────────────┘
           △                    △                    △
           │                    │                    │
    ┌──────┴──────┐      ┌──────┴──────┐      ┌──────┴──────┐
    │   Linear    │      │    ReLU     │      │   Dropout   │
    ├─────────────┤      ├─────────────┤      ├─────────────┤
    │ - weights_  │      │ - cache_    │      │ - mask_     │
    │ - bias_     │      │             │      │ - prob_     │
    │ - w_grad_   │      └─────────────┘      └─────────────┘
    │ - b_grad_   │
    │ - w_vel_    │      ┌─────────────┐
    │ - b_vel_    │      │   Softmax   │
    │ - cache_    │      ├─────────────┤
    └─────────────┘      │ - cache_    │
                         └─────────────┘

┌───────────────────────────────────────────────────────────────┐
│                         Network                               │
├───────────────────────────────────────────────────────────────┤
│ - layers_: vector<unique_ptr<Layer>>                          │
├───────────────────────────────────────────────────────────────┤
│ + addLayer(unique_ptr<Layer>)                                 │
│ + forward(Tensor&) : Tensor                                   │
│ + backward(Tensor&)                                           │
│ + updateWeights(lr, momentum)                                 │
│ + setTraining(bool)                                           │
│ + computeLoss(Tensor&, Tensor&) : float                       │
│ + predict(Tensor&) : Tensor                                   │
│ + save(string)                                                │
│ + load(string)                                                │
└───────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────┐
│                        DataLoader                             │
├───────────────────────────────────────────────────────────────┤
│ - images_: float*          // Host memory                     │
│ - labels_: int*            // Host memory                     │
│ - d_batch_images_: float*  // Device memory                   │
│ - d_batch_labels_: int*    // Device memory                   │
│ - num_samples_: int                                           │
│ - batch_size_: int                                            │
│ - indices_: vector<int>    // Shuffled indices                │
│ - current_batch_: int                                         │
├───────────────────────────────────────────────────────────────┤
│ + DataLoader(path, batch_size)                                │
│ + ~DataLoader()                                               │
│ + reset()                  // Shuffle and reset to start      │
│ + hasNext() : bool                                            │
│ + nextBatch() : Batch      // Returns device pointers         │
│ + numBatches() : int                                          │
└───────────────────────────────────────────────────────────────┘
```

### 6.2 Linear Layer Implementation Details

```cpp
class Linear : public Layer {
public:
    Linear(int in_features, int out_features)
        : in_features_(in_features), out_features_(out_features),
          weights_({out_features, in_features}, true),
          bias_({out_features}, true),
          weights_grad_({out_features, in_features}),
          bias_grad_({out_features}),
          weights_velocity_({out_features, in_features}),
          bias_velocity_({out_features})
    {
        // He initialization
        initializeWeights();
        bias_.fill(0.0f);
        weights_velocity_.fill(0.0f);
        bias_velocity_.fill(0.0f);
    }
    
    Tensor forward(const Tensor& input) override {
        // Cache input for backward pass
        input_cache_ = input;  // Shallow copy (shares device pointer)
        
        // output = input @ weights^T + bias
        // input: [batch, in_features]
        // weights: [out_features, in_features]
        // output: [batch, out_features]
        
        int batch_size = input.shape()[0];
        Tensor output({batch_size, out_features_});
        
        // Compute: output = input × weights^T
        matmulABT(input.data(), weights_.data(), output.data(),
                  batch_size, out_features_, in_features_);
        
        // Add bias
        biasAdd(output.data(), bias_.data(), batch_size, out_features_);
        
        return output;
    }
    
    Tensor backward(const Tensor& grad_output) override {
        // grad_output: [batch, out_features]
        // Need to compute:
        //   grad_input: [batch, in_features]
        //   grad_weights: [out_features, in_features]
        //   grad_bias: [out_features]
        
        int batch_size = grad_output.shape()[0];
        
        // grad_weights = grad_output^T × input_cache
        matmulATB(grad_output.data(), input_cache_.data(), 
                  weights_grad_.data(),
                  out_features_, in_features_, batch_size);
        
        // grad_bias = sum(grad_output, axis=0)
        sumAlongBatch(grad_output.data(), bias_grad_.data(),
                      batch_size, out_features_);
        
        // grad_input = grad_output × weights
        Tensor grad_input({batch_size, in_features_});
        matmul(grad_output.data(), weights_.data(), grad_input.data(),
               batch_size, in_features_, out_features_);
        
        return grad_input;
    }
    
    void updateWeights(float lr, float momentum) override {
        // SGD with momentum
        sgdMomentumUpdate(weights_.data(), weights_grad_.data(),
                          weights_velocity_.data(), lr, momentum,
                          weights_.size());
        
        sgdMomentumUpdate(bias_.data(), bias_grad_.data(),
                          bias_velocity_.data(), lr, momentum,
                          bias_.size());
    }
    
private:
    int in_features_, out_features_;
    Tensor weights_, bias_;
    Tensor weights_grad_, bias_grad_;
    Tensor weights_velocity_, bias_velocity_;
    Tensor input_cache_;
};
```

---

## 7. Data Pipeline

### 7.1 Download Script

```python
#!/usr/bin/env python3
"""scripts/download_quickdraw.py - Download Quick, Draw! dataset"""

import os
import urllib.request
import numpy as np
from pathlib import Path

CATEGORIES = ['cat', 'dog', 'fish', 'bird', 'apple', 
              'banana', 'car', 'bicycle', 'house', 'tree']

BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'
DATA_DIR = Path(__file__).parent.parent / 'data' / 'quickdraw'

SAMPLES_PER_CLASS = {
    'train': 10000,
    'val': 1000,
    'test': 1000
}

def download_category(category: str) -> np.ndarray:
    """Download and return numpy array for a category."""
    url = f"{BASE_URL}{category}.npy"
    filepath = DATA_DIR / 'raw' / f"{category}.npy"
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if not filepath.exists():
        print(f"Downloading {category}...")
        urllib.request.urlretrieve(url, filepath)
    
    return np.load(filepath)

def create_binary_dataset(split: str, data: dict):
    """Create binary file for a split."""
    output_path = DATA_DIR / split / 'data.bin'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Collect samples
    all_images = []
    all_labels = []
    
    for label, (category, images) in enumerate(data.items()):
        n = SAMPLES_PER_CLASS[split]
        all_images.append(images[:n])
        all_labels.extend([label] * n)
    
    images = np.vstack(all_images).astype(np.uint8)
    labels = np.array(all_labels, dtype=np.uint8)
    
    # Shuffle
    perm = np.random.permutation(len(labels))
    images = images[perm]
    labels = labels[perm]
    
    # Write binary file
    with open(output_path, 'wb') as f:
        # Header
        f.write(b'DRAW')  # Magic
        f.write(np.uint32(1).tobytes())  # Version
        f.write(np.uint32(len(labels)).tobytes())  # Num samples
        f.write(np.uint32(784).tobytes())  # Image size
        
        # Data
        for label, image in zip(labels, images):
            f.write(np.uint8(label).tobytes())
            f.write(image.tobytes())
    
    print(f"Created {output_path}: {len(labels)} samples")

def main():
    np.random.seed(42)
    
    # Download all categories
    raw_data = {}
    for cat in CATEGORIES:
        raw_data[cat] = download_category(cat)
        print(f"  {cat}: {len(raw_data[cat])} samples")
    
    # Shuffle within each category
    for cat in CATEGORIES:
        perm = np.random.permutation(len(raw_data[cat]))
        raw_data[cat] = raw_data[cat][perm]
    
    # Create splits
    train_data = {cat: raw_data[cat][:10000] for cat in CATEGORIES}
    val_data = {cat: raw_data[cat][10000:11000] for cat in CATEGORIES}
    test_data = {cat: raw_data[cat][11000:12000] for cat in CATEGORIES}
    
    create_binary_dataset('train', train_data)
    create_binary_dataset('val', val_data)
    create_binary_dataset('test', test_data)
    
    print("Done!")

if __name__ == '__main__':
    main()
```

### 7.2 C++ Data Loader

```cpp
// include/cuda_crawl/data/dataloader.cuh

#pragma once
#include <string>
#include <vector>
#include <random>

namespace cuda_crawl {

struct Batch {
    float* images;  // Device pointer [batch_size, 784]
    int* labels;    // Device pointer [batch_size]
    int size;       // Actual batch size (may be smaller for last batch)
};

class DataLoader {
public:
    DataLoader(const std::string& data_path, int batch_size, bool shuffle = true);
    ~DataLoader();
    
    void reset();           // Shuffle and reset to beginning
    bool hasNext() const;
    Batch nextBatch();
    
    int numSamples() const { return num_samples_; }
    int numBatches() const { return (num_samples_ + batch_size_ - 1) / batch_size_; }
    int batchSize() const { return batch_size_; }
    
private:
    void loadData(const std::string& path);
    void allocateDeviceMemory();
    void copyBatchToDevice(int start_idx, int batch_size);
    
    // Host data
    std::vector<uint8_t> images_;   // [num_samples, 784]
    std::vector<uint8_t> labels_;   // [num_samples]
    std::vector<int> indices_;      // Shuffled indices
    
    // Device data (pre-allocated for max batch)
    float* d_images_;
    int* d_labels_;
    
    // Pinned host memory for async transfers
    float* h_pinned_images_;
    int* h_pinned_labels_;
    
    int num_samples_;
    int batch_size_;
    int current_idx_;
    bool shuffle_;
    
    std::mt19937 rng_;
};

}  // namespace cuda_crawl
```

---

## 8. Training Algorithm

### 8.1 Forward Pass

```
For each layer L[i] in sequence:
    activation[i] = L[i].forward(activation[i-1])
    
    Specifically:
    - Linear: a = W × input + b
    - ReLU:   a = max(0, input)
    - Dropout: a = input * mask / keep_prob  (training)
               a = input                      (inference)
    - Softmax: a = exp(input - max) / sum(exp)
```

### 8.2 Loss Computation

```
loss = CrossEntropy(softmax_output, labels)
     = -mean(log(softmax_output[i, labels[i]]))
```

### 8.3 Backward Pass

```
grad = softmax_output - one_hot(labels)  # Softmax+CE combined gradient

For each layer L[i] in REVERSE sequence:
    grad = L[i].backward(grad)
    
    Specifically:
    - Softmax: (combined with loss, skip)
    - Linear:  grad_W = grad^T × input_cache
               grad_b = sum(grad, axis=0)
               grad_input = grad × W
    - ReLU:    grad_input = grad * (input > 0)
    - Dropout: grad_input = grad * mask
```

### 8.4 Weight Update

```
For each layer with parameters:
    velocity = momentum * velocity - lr * gradient
    weight = weight + velocity
```

### 8.5 Complete Training Loop

```cpp
void train(Network& net, DataLoader& train_loader, DataLoader& val_loader,
           int epochs, float initial_lr, float momentum) {
    
    float lr = initial_lr;
    
    for (int epoch = 0; epoch < epochs; epoch++) {
        // Training phase
        net.setTraining(true);
        train_loader.reset();
        
        float epoch_loss = 0.0f;
        int num_batches = 0;
        
        while (train_loader.hasNext()) {
            Batch batch = train_loader.nextBatch();
            
            // Wrap in Tensors
            Tensor images({batch.size, 784});
            images.setDeviceData(batch.images);  // No copy, just pointer
            
            Tensor labels({batch.size});
            labels.setDeviceData(batch.labels);
            
            // Forward
            Tensor predictions = net.forward(images);
            
            // Loss
            float loss = net.computeLoss(predictions, labels);
            epoch_loss += loss;
            num_batches++;
            
            // Backward
            net.backward(predictions, labels);
            
            // Update
            net.updateWeights(lr, momentum);
        }
        
        // Validation phase
        net.setTraining(false);
        float val_accuracy = evaluate(net, val_loader);
        
        // Logging
        printf("Epoch %2d: loss=%.4f, val_acc=%.2f%%, lr=%.6f\n",
               epoch + 1, epoch_loss / num_batches, val_accuracy * 100, lr);
        
        // Learning rate decay
        lr *= 0.95f;
    }
}
```

---

## 9. Performance Considerations

### 9.1 Kernel Launch Configuration

| Kernel | Block Size | Grid Size | Shared Memory |
|--------|------------|-----------|---------------|
| matmulTiled | (16, 16) | ((N+15)/16, (M+15)/16) | 2×16×16×4 = 2 KB |
| relu | 256 | (size+255)/256 | 0 |
| softmax | 32 | batch_size | 8 B |
| biasAdd | 256 | (size+255)/256 | 0 |
| dropout | 256 | (size+255)/256 | 0 |
| sgdMomentum | 256 | (size+255)/256 | 0 |

### 9.2 Memory Coalescing

Ensure consecutive threads access consecutive memory:

```cpp
// GOOD - coalesced access
int idx = blockIdx.x * blockDim.x + threadIdx.x;
float val = input[idx];

// BAD - strided access
int idx = blockIdx.x + threadIdx.x * gridDim.x;
float val = input[idx];
```

### 9.3 Occupancy Optimization

Target: 50%+ occupancy for compute-bound kernels

```cpp
// Query and set optimal block size
int minGridSize, blockSize;
cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, 
                                    myKernel, 0, 0);
```

### 9.4 Expected Performance

| Metric | Expected Value |
|--------|----------------|
| Tiled matmul GFLOPS | 500-1000 (vs 50-100 naive) |
| Training throughput | 800-1200 images/sec |
| Forward pass (batch=128) | 0.5-1.0 ms |
| Backward pass (batch=128) | 1.0-2.0 ms |
| Full epoch (100k images) | 1-2 minutes |

---

## 10. Error Handling

### 10.1 CUDA Error Checking

```cpp
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                    __FILE__, __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                            \
        }                                                                   \
    } while (0)

// Usage
CUDA_CHECK(cudaMalloc(&ptr, size));
CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
```

### 10.2 Kernel Error Checking

```cpp
myKernel<<<grid, block>>>(args...);
CUDA_CHECK(cudaGetLastError());      // Check launch errors
CUDA_CHECK(cudaDeviceSynchronize()); // Check execution errors
```

### 10.3 Numerical Stability

```cpp
// Softmax: prevent exp overflow
float max_val = findMax(input);
float safe_exp = expf(input[i] - max_val);

// Cross-entropy: prevent log(0)
float safe_log = logf(fmaxf(pred, 1e-7f));

// Gradient clipping (optional)
float clipped = fminf(fmaxf(grad, -1.0f), 1.0f);
```

---

## 11. File Format Specifications

### 11.1 Binary Dataset Format

```
Offset  Size    Description
------  ------  -----------
0       4       Magic number: 0x44524157 ('DRAW')
4       4       Version: 1
8       4       Number of samples (N)
12      4       Image size (784)
16      N*785   Data:
                  - 1 byte: label (0-9)
                  - 784 bytes: pixel values (0-255)
```

### 11.2 Model Checkpoint Format

```
Offset  Size        Description
------  ----------  -----------
0       4           Magic: 0x4D444C31 ('MDL1')
4       4           Version: 1
8       4           Number of layers (L)
12      4           Total parameters (P)
16      L*12        Layer metadata:
                      - 4 bytes: layer type enum
                      - 4 bytes: in_features
                      - 4 bytes: out_features
16+L*12 P*4         Parameters (float32, weights then biases for each layer)
```

---

## 12. API Reference

### 12.1 Tensor API

```cpp
namespace cuda_crawl {

class Tensor {
public:
    // Constructors
    Tensor();
    Tensor(std::vector<int> shape, bool requires_grad = false);
    Tensor(const Tensor& other);              // Deep copy
    Tensor(Tensor&& other) noexcept;          // Move
    ~Tensor();
    
    // Assignment
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    
    // Accessors
    float* data();
    const float* data() const;
    float* grad();
    const float* grad() const;
    const std::vector<int>& shape() const;
    int size() const;
    int ndim() const;
    bool requiresGrad() const;
    
    // Memory operations
    void copyFromHost(const float* host_data);
    void copyToHost(float* host_data) const;
    void fill(float value);
    void zeroGrad();
    
    // Reshaping
    Tensor view(std::vector<int> new_shape) const;
    Tensor flatten() const;
    
    // Static factory methods
    static Tensor zeros(std::vector<int> shape);
    static Tensor ones(std::vector<int> shape);
    static Tensor randn(std::vector<int> shape);  // Standard normal
};

}  // namespace cuda_crawl
```

### 12.2 Layer API

```cpp
namespace cuda_crawl {

class Layer {
public:
    virtual ~Layer() = default;
    
    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& grad_output) = 0;
    virtual void updateWeights(float lr, float momentum) {}
    virtual void setTraining(bool training) { is_training_ = training; }
    virtual std::vector<Tensor*> parameters() { return {}; }
    
protected:
    bool is_training_ = true;
};

class Linear : public Layer { /* ... */ };
class ReLU : public Layer { /* ... */ };
class Softmax : public Layer { /* ... */ };
class Dropout : public Layer {
public:
    Dropout(float prob);  // prob = probability of dropping
    /* ... */
};

}  // namespace cuda_crawl
```

### 12.3 Network API

```cpp
namespace cuda_crawl {

class Network {
public:
    Network();
    ~Network();
    
    // Building
    void addLayer(std::unique_ptr<Layer> layer);
    
    // Forward/backward
    Tensor forward(const Tensor& input);
    void backward(const Tensor& predictions, const Tensor& labels);
    
    // Training
    void updateWeights(float lr, float momentum);
    void setTraining(bool training);
    float computeLoss(const Tensor& predictions, const Tensor& labels);
    
    // Inference
    Tensor predict(const Tensor& input);  // Returns class indices
    
    // Persistence
    void save(const std::string& path);
    void load(const std::string& path);
    
    // Info
    int numParameters() const;
    void summary() const;  // Print layer shapes
};

}  // namespace cuda_crawl
```

### 12.4 DataLoader API

```cpp
namespace cuda_crawl {

struct Batch {
    float* images;   // [batch_size, 784] on device
    int* labels;     // [batch_size] on device
    int size;        // Actual size (may be < batch_size for last batch)
};

class DataLoader {
public:
    DataLoader(const std::string& path, int batch_size, bool shuffle = true);
    ~DataLoader();
    
    void reset();
    bool hasNext() const;
    Batch nextBatch();
    
    int numSamples() const;
    int numBatches() const;
    int batchSize() const;
};

}  // namespace cuda_crawl
```

---

## Appendix A: Mathematical Derivations

### A.1 Softmax Gradient

Given softmax output $s_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$:

$$\frac{\partial s_i}{\partial x_j} = \begin{cases} s_i(1 - s_i) & \text{if } i = j \\ -s_i s_j & \text{if } i \neq j \end{cases}$$

### A.2 Cross-Entropy Gradient

Given loss $L = -\log(s_y)$ where $y$ is the true class:

$$\frac{\partial L}{\partial s_i} = \begin{cases} -\frac{1}{s_y} & \text{if } i = y \\ 0 & \text{otherwise} \end{cases}$$

### A.3 Combined Softmax-CE Gradient

Using chain rule:

$$\frac{\partial L}{\partial x_i} = \sum_k \frac{\partial L}{\partial s_k} \frac{\partial s_k}{\partial x_i} = s_i - \mathbf{1}_{i=y}$$

This elegant result means: **gradient = softmax output - one-hot label**

---

## Appendix B: Debugging Tips

### B.1 Gradient Checking

```cpp
// Numerical gradient (finite differences)
float epsilon = 1e-5f;
weights[i] += epsilon;
float loss_plus = forward_and_compute_loss();
weights[i] -= 2 * epsilon;
float loss_minus = forward_and_compute_loss();
weights[i] += epsilon;  // Restore

float numerical_grad = (loss_plus - loss_minus) / (2 * epsilon);
float analytical_grad = computed_gradient[i];

float relative_error = fabsf(numerical_grad - analytical_grad) /
                       fmaxf(fabsf(numerical_grad) + fabsf(analytical_grad), 1e-8f);

// Should be < 1e-5 for float32
```

### B.2 Common Issues

| Issue | Symptom | Solution |
|-------|---------|----------|
| Vanishing gradients | Loss stays high | Use He init, check ReLU backward |
| Exploding gradients | NaN loss | Gradient clipping, lower LR |
| Wrong shapes | CUDA errors | Print shapes at each step |
| Memory leaks | OOM after epochs | Check tensor destruction |
| Race conditions | Non-deterministic | Add `__syncthreads()` |

---

*Document Version: 1.0*  
*Last Updated: December 2024*
