#pragma once

#include <cuda_runtime.h>

namespace cuda_crawl {

// =============================================================================
// SGD with Momentum
// =============================================================================

/**
 * @brief SGD with momentum update kernel
 * 
 * v = momentum * v - learning_rate * gradient
 * weights = weights + v
 * 
 * @param weights Weight tensor to update (modified in place)
 * @param gradients Computed gradients
 * @param velocity Momentum velocity (modified in place)
 * @param learning_rate Learning rate
 * @param momentum Momentum coefficient (typically 0.9)
 * @param size Number of elements
 */
__global__ void sgdMomentumKernel(
    float* __restrict__ weights,
    const float* __restrict__ gradients,
    float* __restrict__ velocity,
    float learning_rate,
    float momentum,
    int size
);

/**
 * @brief Vanilla SGD update kernel (no momentum)
 * 
 * weights = weights - learning_rate * gradient
 * 
 * @param weights Weight tensor to update
 * @param gradients Computed gradients
 * @param learning_rate Learning rate
 * @param size Number of elements
 */
__global__ void sgdKernel(
    float* __restrict__ weights,
    const float* __restrict__ gradients,
    float learning_rate,
    int size
);

// =============================================================================
// Adam Optimizer (Stretch Goal)
// =============================================================================

/**
 * @brief Adam optimizer update kernel
 * 
 * m = beta1 * m + (1 - beta1) * g
 * v = beta2 * v + (1 - beta2) * g^2
 * m_hat = m / (1 - beta1^t)
 * v_hat = v / (1 - beta2^t)
 * weights = weights - lr * m_hat / (sqrt(v_hat) + epsilon)
 * 
 * @param weights Weights to update
 * @param gradients Gradients
 * @param m First moment estimate
 * @param v Second moment estimate
 * @param learning_rate Learning rate
 * @param beta1 First moment decay (typically 0.9)
 * @param beta2 Second moment decay (typically 0.999)
 * @param epsilon Small constant for numerical stability (typically 1e-8)
 * @param t Current timestep (for bias correction)
 * @param size Number of elements
 */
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
);

// =============================================================================
// Host Wrapper Functions
// =============================================================================

/**
 * @brief Apply SGD with momentum update
 */
void sgdMomentumUpdate(
    float* weights,
    const float* gradients,
    float* velocity,
    float learning_rate,
    float momentum,
    int size
);

/**
 * @brief Apply vanilla SGD update
 */
void sgdUpdate(
    float* weights,
    const float* gradients,
    float learning_rate,
    int size
);

/**
 * @brief Apply Adam optimizer update
 */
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
);

}  // namespace cuda_crawl
