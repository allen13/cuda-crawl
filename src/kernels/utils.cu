#include "cuda_crawl/kernels/utils.cuh"
#include "cuda_crawl/kernels.cuh"
#include <curand_kernel.h>

namespace cuda_crawl {

// =============================================================================
// Bias Add Kernel
// =============================================================================

__global__ void biasAddKernel(
    float* __restrict__ input,
    const float* __restrict__ bias,
    int batch_size,
    int features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * features;
    
    if (idx < total) {
        int feature_idx = idx % features;
        input[idx] += bias[feature_idx];
    }
}

// =============================================================================
// Bias Gradient Kernel
// =============================================================================

__global__ void biasGradKernel(
    const float* __restrict__ grad_output,
    float* __restrict__ grad_bias,
    int batch_size,
    int features
) {
    int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (feature_idx < features) {
        float sum = 0.0f;
        for (int b = 0; b < batch_size; b++) {
            sum += grad_output[b * features + feature_idx];
        }
        grad_bias[feature_idx] = sum;
    }
}

// =============================================================================
// Dropout Forward Kernel
// =============================================================================

__global__ void dropoutForwardKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    float* __restrict__ mask,
    float drop_prob,
    unsigned long long seed,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Initialize cuRAND state
        curandState state;
        curand_init(seed, idx, 0, &state);
        
        float rand_val = curand_uniform(&state);
        float keep_prob = 1.0f - drop_prob;
        
        if (rand_val < keep_prob) {
            // Keep this neuron, scale by 1/keep_prob (inverted dropout)
            float scale = 1.0f / keep_prob;
            mask[idx] = scale;
            output[idx] = input[idx] * scale;
        } else {
            // Drop this neuron
            mask[idx] = 0.0f;
            output[idx] = 0.0f;
        }
    }
}

// =============================================================================
// Dropout Backward Kernel
// =============================================================================

__global__ void dropoutBackwardKernel(
    const float* __restrict__ grad_output,
    const float* __restrict__ mask,
    float* __restrict__ grad_input,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        grad_input[idx] = grad_output[idx] * mask[idx];
    }
}

// =============================================================================
// He Initialization Kernel
// =============================================================================

__global__ void heInitKernel(
    float* __restrict__ weights,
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

// =============================================================================
// Xavier Initialization Kernel
// =============================================================================

__global__ void xavierInitKernel(
    float* __restrict__ weights,
    int fan_in,
    int fan_out,
    unsigned long long seed,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        curandState state;
        curand_init(seed, idx, 0, &state);
        
        // Xavier uniform: U(-limit, limit) where limit = sqrt(6/(fan_in+fan_out))
        float limit = sqrtf(6.0f / static_cast<float>(fan_in + fan_out));
        float rand_val = curand_uniform(&state);  // [0, 1)
        weights[idx] = (rand_val * 2.0f - 1.0f) * limit;  // [-limit, limit)
    }
}

// =============================================================================
// Fill Kernel
// =============================================================================

__global__ void fillKernel(
    float* __restrict__ data,
    float value,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        data[idx] = value;
    }
}

// =============================================================================
// Argmax Kernel
// =============================================================================

__global__ void argmaxKernel(
    const float* __restrict__ input,
    int* __restrict__ output,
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

// =============================================================================
// Count Correct Kernel
// =============================================================================

__global__ void countCorrectKernel(
    const int* __restrict__ predictions,
    const int* __restrict__ labels,
    int* __restrict__ count,
    int batch_size
) {
    __shared__ int shared_count;
    
    if (threadIdx.x == 0) {
        shared_count = 0;
    }
    __syncthreads();
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < batch_size) {
        if (predictions[idx] == labels[idx]) {
            atomicAdd(&shared_count, 1);
        }
    }
    __syncthreads();
    
    if (threadIdx.x == 0) {
        atomicAdd(count, shared_count);
    }
}

// =============================================================================
// Transpose Kernel
// =============================================================================

__global__ void transposeKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    
    if (idx < total) {
        int row = idx / cols;
        int col = idx % cols;
        
        // output[col, row] = input[row, col]
        output[col * rows + row] = input[idx];
    }
}

// =============================================================================
// Host Wrapper Functions
// =============================================================================

void biasAdd(float* input, const float* bias, int batch_size, int features) {
    const int total = batch_size * features;
    const int blockSize = 256;
    const int gridSize = (total + blockSize - 1) / blockSize;
    
    biasAddKernel<<<gridSize, blockSize>>>(input, bias, batch_size, features);
    CUDA_CHECK(cudaGetLastError());
}

void biasGrad(const float* grad_output, float* grad_bias, 
              int batch_size, int features) {
    const int blockSize = 256;
    const int gridSize = (features + blockSize - 1) / blockSize;
    
    biasGradKernel<<<gridSize, blockSize>>>(grad_output, grad_bias, 
                                             batch_size, features);
    CUDA_CHECK(cudaGetLastError());
}

void dropoutForward(const float* input, float* output, float* mask,
                    float drop_prob, unsigned long long seed, int size) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    dropoutForwardKernel<<<gridSize, blockSize>>>(input, output, mask, 
                                                   drop_prob, seed, size);
    CUDA_CHECK(cudaGetLastError());
}

void dropoutBackward(const float* grad_output, const float* mask,
                     float* grad_input, int size) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    dropoutBackwardKernel<<<gridSize, blockSize>>>(grad_output, mask, 
                                                    grad_input, size);
    CUDA_CHECK(cudaGetLastError());
}

void heInit(float* weights, int fan_in, unsigned long long seed, int size) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    heInitKernel<<<gridSize, blockSize>>>(weights, fan_in, seed, size);
    CUDA_CHECK(cudaGetLastError());
}

void xavierInit(float* weights, int fan_in, int fan_out, 
                unsigned long long seed, int size) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    xavierInitKernel<<<gridSize, blockSize>>>(weights, fan_in, fan_out, 
                                               seed, size);
    CUDA_CHECK(cudaGetLastError());
}

void fill(float* data, float value, int size) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    fillKernel<<<gridSize, blockSize>>>(data, value, size);
    CUDA_CHECK(cudaGetLastError());
}

void argmax(const float* input, int* output, int batch_size, int num_classes) {
    const int blockSize = 256;
    const int gridSize = (batch_size + blockSize - 1) / blockSize;
    
    argmaxKernel<<<gridSize, blockSize>>>(input, output, batch_size, num_classes);
    CUDA_CHECK(cudaGetLastError());
}

int countCorrect(const int* predictions, const int* labels, int batch_size) {
    const int blockSize = 256;
    const int gridSize = (batch_size + blockSize - 1) / blockSize;
    
    int* d_count;
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(int)));
    
    countCorrectKernel<<<gridSize, blockSize>>>(predictions, labels, 
                                                 d_count, batch_size);
    CUDA_CHECK(cudaGetLastError());
    
    int count;
    CUDA_CHECK(cudaMemcpy(&count, d_count, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_count));
    
    return count;
}

void transpose(const float* input, float* output, int rows, int cols) {
    const int total = rows * cols;
    const int blockSize = 256;
    const int gridSize = (total + blockSize - 1) / blockSize;
    
    transposeKernel<<<gridSize, blockSize>>>(input, output, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_crawl
