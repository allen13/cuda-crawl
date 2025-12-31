#include "cuda_crawl/kernels/loss.cuh"
#include "cuda_crawl/kernels.cuh"
#include <cfloat>

namespace cuda_crawl {

// =============================================================================
// Cross-Entropy Loss Kernel
// =============================================================================

__global__ void crossEntropyLossKernel(
    const float* __restrict__ predictions,
    const int* __restrict__ labels,
    float* __restrict__ losses,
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

// =============================================================================
// Sum Reduction Kernel
// =============================================================================

__global__ void sumReductionKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int size
) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    
    // Load and add two elements per thread
    float sum = 0.0f;
    if (idx < size) {
        sum = input[idx];
    }
    if (idx + blockDim.x < size) {
        sum += input[idx + blockDim.x];
    }
    sdata[tid] = sum;
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    
    // Write block result
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

// =============================================================================
// Softmax + Cross-Entropy Backward Kernel
// =============================================================================

__global__ void softmaxCrossEntropyBackwardKernel(
    const float* __restrict__ softmax_output,
    const int* __restrict__ labels,
    float* __restrict__ grad_input,
    int batch_size,
    int num_classes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_classes;
    
    if (idx < total) {
        int batch_idx = idx / num_classes;
        int class_idx = idx % num_classes;
        int label = labels[batch_idx];
        
        // Gradient = softmax_output - one_hot(label)
        float grad = softmax_output[idx];
        if (class_idx == label) {
            grad -= 1.0f;
        }
        
        // Scale by 1/batch_size for mean reduction
        grad_input[idx] = grad / static_cast<float>(batch_size);
    }
}

// =============================================================================
// Host Wrapper Functions
// =============================================================================

void crossEntropyLoss(
    const float* predictions,
    const int* labels,
    float* losses,
    int batch_size,
    int num_classes
) {
    const int blockSize = 256;
    const int gridSize = (batch_size + blockSize - 1) / blockSize;
    
    crossEntropyLossKernel<<<gridSize, blockSize>>>(
        predictions, labels, losses, batch_size, num_classes
    );
    CUDA_CHECK(cudaGetLastError());
}

float computeMean(const float* input, int size) {
    const int blockSize = 256;
    int gridSize = (size + blockSize * 2 - 1) / (blockSize * 2);
    
    // Allocate temporary buffer for partial sums
    float* d_partial;
    CUDA_CHECK(cudaMalloc(&d_partial, gridSize * sizeof(float)));
    
    // First reduction pass
    sumReductionKernel<<<gridSize, blockSize, blockSize * sizeof(float)>>>(
        input, d_partial, size
    );
    CUDA_CHECK(cudaGetLastError());
    
    // If we have more than one block, continue reducing
    while (gridSize > 1) {
        int newGridSize = (gridSize + blockSize * 2 - 1) / (blockSize * 2);
        float* d_partial2;
        CUDA_CHECK(cudaMalloc(&d_partial2, newGridSize * sizeof(float)));
        
        sumReductionKernel<<<newGridSize, blockSize, blockSize * sizeof(float)>>>(
            d_partial, d_partial2, gridSize
        );
        CUDA_CHECK(cudaGetLastError());
        
        CUDA_CHECK(cudaFree(d_partial));
        d_partial = d_partial2;
        gridSize = newGridSize;
    }
    
    // Copy final result to host
    float sum;
    CUDA_CHECK(cudaMemcpy(&sum, d_partial, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_partial));
    
    return sum / static_cast<float>(size);
}

void softmaxCrossEntropyBackward(
    const float* softmax_output,
    const int* labels,
    float* grad_input,
    int batch_size,
    int num_classes
) {
    const int total = batch_size * num_classes;
    const int blockSize = 256;
    const int gridSize = (total + blockSize - 1) / blockSize;
    
    softmaxCrossEntropyBackwardKernel<<<gridSize, blockSize>>>(
        softmax_output, labels, grad_input, batch_size, num_classes
    );
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_crawl
