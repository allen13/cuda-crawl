#pragma once

#include <cuda_runtime.h>

namespace cuda_crawl {

// =============================================================================
// ReLU Activation
// =============================================================================

/**
 * @brief ReLU forward pass: output = max(0, input)
 * 
 * @param input Input tensor (device pointer)
 * @param output Output tensor (device pointer)
 * @param size Total number of elements
 */
__global__ void reluForwardKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int size
);

/**
 * @brief ReLU backward pass: grad_input = grad_output * (input > 0)
 * 
 * @param grad_output Gradient from next layer (device pointer)
 * @param input Original input from forward pass (device pointer)
 * @param grad_input Output gradient (device pointer)
 * @param size Total number of elements
 */
__global__ void reluBackwardKernel(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,
    float* __restrict__ grad_input,
    int size
);

// =============================================================================
// Softmax Activation
// =============================================================================

/**
 * @brief Numerically stable softmax forward pass
 * 
 * Computes softmax(x)_i = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
 * Uses shared memory for reduction operations.
 * 
 * @param input Input tensor [batch_size x num_classes]
 * @param output Output tensor [batch_size x num_classes]
 * @param batch_size Number of samples in batch
 * @param num_classes Number of output classes
 */
__global__ void softmaxForwardKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch_size,
    int num_classes
);

// =============================================================================
// Host Wrapper Functions
// =============================================================================

/**
 * @brief Apply ReLU activation (forward pass)
 * 
 * @param input Device pointer to input
 * @param output Device pointer to output
 * @param size Number of elements
 */
void reluForward(const float* input, float* output, int size);

/**
 * @brief Compute ReLU gradient (backward pass)
 * 
 * @param grad_output Device pointer to incoming gradient
 * @param input Device pointer to cached input from forward
 * @param grad_input Device pointer to output gradient
 * @param size Number of elements
 */
void reluBackward(const float* grad_output, const float* input, 
                  float* grad_input, int size);

/**
 * @brief Apply softmax activation (forward pass)
 * 
 * @param input Device pointer to input [batch_size x num_classes]
 * @param output Device pointer to output [batch_size x num_classes]
 * @param batch_size Number of samples
 * @param num_classes Number of classes
 */
void softmaxForward(const float* input, float* output, 
                    int batch_size, int num_classes);

}  // namespace cuda_crawl
