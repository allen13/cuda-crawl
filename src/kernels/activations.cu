#include "cuda_crawl/kernels/activations.cuh"
#include "cuda_crawl/kernels.cuh"
#include <cfloat>

namespace cuda_crawl {

// =============================================================================
// ReLU Forward Kernel
// =============================================================================

__global__ void reluForwardKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

// =============================================================================
// ReLU Backward Kernel
// =============================================================================

__global__ void reluBackwardKernel(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,
    float* __restrict__ grad_input,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Gradient is passed through if input > 0, otherwise 0
        grad_input[idx] = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
    }
}

// =============================================================================
// Softmax Forward Kernel (Numerically Stable)
// =============================================================================

__global__ void softmaxForwardKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch_size,
    int num_classes
) {
    // Each block handles one sample in the batch
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    
    if (batch_idx >= batch_size) return;
    
    // Shared memory for reductions
    extern __shared__ float shared[];
    float* s_max = shared;
    float* s_sum = shared + blockDim.x;
    
    const float* in_row = input + batch_idx * num_classes;
    float* out_row = output + batch_idx * num_classes;
    
    // Step 1: Find maximum value (for numerical stability)
    float local_max = -FLT_MAX;
    for (int i = tid; i < num_classes; i += blockDim.x) {
        local_max = fmaxf(local_max, in_row[i]);
    }
    s_max[tid] = local_max;
    __syncthreads();
    
    // Parallel reduction to find global max
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        }
        __syncthreads();
    }
    float max_val = s_max[0];
    __syncthreads();
    
    // Step 2: Compute sum of exp(x - max)
    float local_sum = 0.0f;
    for (int i = tid; i < num_classes; i += blockDim.x) {
        local_sum += expf(in_row[i] - max_val);
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    
    // Parallel reduction to find global sum
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    float sum_exp = s_sum[0];
    __syncthreads();
    
    // Step 3: Compute softmax output
    for (int i = tid; i < num_classes; i += blockDim.x) {
        out_row[i] = expf(in_row[i] - max_val) / sum_exp;
    }
}

// =============================================================================
// Host Wrapper Functions
// =============================================================================

void reluForward(const float* input, float* output, int size) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    reluForwardKernel<<<gridSize, blockSize>>>(input, output, size);
    CUDA_CHECK(cudaGetLastError());
}

void reluBackward(const float* grad_output, const float* input, 
                  float* grad_input, int size) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    reluBackwardKernel<<<gridSize, blockSize>>>(grad_output, input, 
                                                 grad_input, size);
    CUDA_CHECK(cudaGetLastError());
}

void softmaxForward(const float* input, float* output, 
                    int batch_size, int num_classes) {
    // Use power of 2 threads, capped at 256
    int blockSize = 1;
    while (blockSize < num_classes && blockSize < 256) {
        blockSize *= 2;
    }
    
    // Shared memory: 2 arrays for max and sum reductions
    size_t sharedMemSize = 2 * blockSize * sizeof(float);
    
    softmaxForwardKernel<<<batch_size, blockSize, sharedMemSize>>>(
        input, output, batch_size, num_classes
    );
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_crawl
