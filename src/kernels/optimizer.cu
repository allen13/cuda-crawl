#include "cuda_crawl/kernels/optimizer.cuh"
#include "cuda_crawl/kernels.cuh"

namespace cuda_crawl {

// =============================================================================
// SGD with Momentum Kernel
// =============================================================================

__global__ void sgdMomentumKernel(
    float* __restrict__ weights,
    const float* __restrict__ gradients,
    float* __restrict__ velocity,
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

// =============================================================================
// Vanilla SGD Kernel
// =============================================================================

__global__ void sgdKernel(
    float* __restrict__ weights,
    const float* __restrict__ gradients,
    float learning_rate,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        weights[idx] -= learning_rate * gradients[idx];
    }
}

// =============================================================================
// Adam Optimizer Kernel
// =============================================================================

__global__ void adamKernel(
    float* __restrict__ weights,
    const float* __restrict__ gradients,
    float* __restrict__ m,
    float* __restrict__ v,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    int t,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float g = gradients[idx];
        
        // Update biased first moment estimate
        float m_new = beta1 * m[idx] + (1.0f - beta1) * g;
        m[idx] = m_new;
        
        // Update biased second moment estimate
        float v_new = beta2 * v[idx] + (1.0f - beta2) * g * g;
        v[idx] = v_new;
        
        // Compute bias-corrected estimates
        float m_hat = m_new / (1.0f - powf(beta1, static_cast<float>(t)));
        float v_hat = v_new / (1.0f - powf(beta2, static_cast<float>(t)));
        
        // Update weights
        weights[idx] -= learning_rate * m_hat / (sqrtf(v_hat) + epsilon);
    }
}

// =============================================================================
// Host Wrapper Functions
// =============================================================================

void sgdMomentumUpdate(
    float* weights,
    const float* gradients,
    float* velocity,
    float learning_rate,
    float momentum,
    int size
) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    sgdMomentumKernel<<<gridSize, blockSize>>>(
        weights, gradients, velocity, learning_rate, momentum, size
    );
    CUDA_CHECK(cudaGetLastError());
}

void sgdUpdate(
    float* weights,
    const float* gradients,
    float learning_rate,
    int size
) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    sgdKernel<<<gridSize, blockSize>>>(
        weights, gradients, learning_rate, size
    );
    CUDA_CHECK(cudaGetLastError());
}

void adamUpdate(
    float* weights,
    const float* gradients,
    float* m,
    float* v,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    int t,
    int size
) {
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    adamKernel<<<gridSize, blockSize>>>(
        weights, gradients, m, v, learning_rate, beta1, beta2, epsilon, t, size
    );
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_crawl
