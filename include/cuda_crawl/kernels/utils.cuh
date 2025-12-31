#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>

namespace cuda_crawl {

// =============================================================================
// Bias Operations
// =============================================================================

/**
 * @brief Add bias to each row of a matrix
 * 
 * output[i, j] = input[i, j] + bias[j]
 * 
 * @param input Input matrix [batch_size x features] (modified in place)
 * @param bias Bias vector [features]
 * @param batch_size Number of rows
 * @param features Number of columns
 */
__global__ void biasAddKernel(
    float* __restrict__ input,
    const float* __restrict__ bias,
    int batch_size,
    int features
);

/**
 * @brief Compute gradient for bias (sum along batch dimension)
 * 
 * grad_bias[j] = sum_i(grad_output[i, j])
 * 
 * @param grad_output Gradient from next layer [batch_size x features]
 * @param grad_bias Output gradient for bias [features]
 * @param batch_size Number of samples
 * @param features Number of features
 */
__global__ void biasGradKernel(
    const float* __restrict__ grad_output,
    float* __restrict__ grad_bias,
    int batch_size,
    int features
);

// =============================================================================
// Dropout
// =============================================================================

/**
 * @brief Dropout forward pass with inverted dropout
 * 
 * If rand > keep_prob: output = 0
 * Else: output = input / keep_prob
 * 
 * @param input Input tensor
 * @param output Output tensor
 * @param mask Mask to save for backward (0 or 1/keep_prob)
 * @param drop_prob Probability of dropping (e.g., 0.2)
 * @param seed Random seed
 * @param size Number of elements
 */
__global__ void dropoutForwardKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    float* __restrict__ mask,
    float drop_prob,
    unsigned long long seed,
    int size
);

/**
 * @brief Dropout backward pass
 * 
 * grad_input = grad_output * mask
 * 
 * @param grad_output Gradient from next layer
 * @param mask Mask from forward pass
 * @param grad_input Output gradient
 * @param size Number of elements
 */
__global__ void dropoutBackwardKernel(
    const float* __restrict__ grad_output,
    const float* __restrict__ mask,
    float* __restrict__ grad_input,
    int size
);

// =============================================================================
// Initialization
// =============================================================================

/**
 * @brief He initialization for weights (for ReLU networks)
 * 
 * weights ~ N(0, sqrt(2/fan_in))
 * 
 * @param weights Output weights
 * @param fan_in Number of input features
 * @param seed Random seed
 * @param size Number of elements
 */
__global__ void heInitKernel(
    float* __restrict__ weights,
    int fan_in,
    unsigned long long seed,
    int size
);

/**
 * @brief Xavier/Glorot initialization
 * 
 * weights ~ U(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out)))
 * 
 * @param weights Output weights
 * @param fan_in Number of input features
 * @param fan_out Number of output features
 * @param seed Random seed
 * @param size Number of elements
 */
__global__ void xavierInitKernel(
    float* __restrict__ weights,
    int fan_in,
    int fan_out,
    unsigned long long seed,
    int size
);

/**
 * @brief Fill tensor with constant value
 * 
 * @param data Output tensor
 * @param value Fill value
 * @param size Number of elements
 */
__global__ void fillKernel(
    float* __restrict__ data,
    float value,
    int size
);

// =============================================================================
// Utility Operations
// =============================================================================

/**
 * @brief Argmax along last dimension (for predictions)
 * 
 * output[i] = argmax_j(input[i, j])
 * 
 * @param input Input probabilities [batch_size x num_classes]
 * @param output Output indices [batch_size]
 * @param batch_size Number of samples
 * @param num_classes Number of classes
 */
__global__ void argmaxKernel(
    const float* __restrict__ input,
    int* __restrict__ output,
    int batch_size,
    int num_classes
);

/**
 * @brief Count correct predictions
 * 
 * @param predictions Predicted class indices [batch_size]
 * @param labels True labels [batch_size]
 * @param count Output: number of correct predictions
 * @param batch_size Number of samples
 */
__global__ void countCorrectKernel(
    const int* __restrict__ predictions,
    const int* __restrict__ labels,
    int* __restrict__ count,
    int batch_size
);

/**
 * @brief Matrix transpose
 * 
 * output[j, i] = input[i, j]
 * 
 * @param input Input matrix [rows x cols]
 * @param output Output matrix [cols x rows]
 * @param rows Number of rows in input
 * @param cols Number of columns in input
 */
__global__ void transposeKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int rows,
    int cols
);

// =============================================================================
// Host Wrapper Functions
// =============================================================================

void biasAdd(float* input, const float* bias, int batch_size, int features);
void biasGrad(const float* grad_output, float* grad_bias, int batch_size, int features);

void dropoutForward(const float* input, float* output, float* mask,
                    float drop_prob, unsigned long long seed, int size);
void dropoutBackward(const float* grad_output, const float* mask,
                     float* grad_input, int size);

void heInit(float* weights, int fan_in, unsigned long long seed, int size);
void xavierInit(float* weights, int fan_in, int fan_out, 
                unsigned long long seed, int size);
void fill(float* data, float value, int size);

void argmax(const float* input, int* output, int batch_size, int num_classes);
int countCorrect(const int* predictions, const int* labels, int batch_size);
void transpose(const float* input, float* output, int rows, int cols);

}  // namespace cuda_crawl
