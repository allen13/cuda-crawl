#pragma once

#include <cuda_runtime.h>

namespace cuda_crawl {

// =============================================================================
// Cross-Entropy Loss
// =============================================================================

/**
 * @brief Compute per-sample cross-entropy loss
 * 
 * loss[i] = -log(predictions[i, labels[i]])
 * 
 * @param predictions Softmax output [batch_size x num_classes]
 * @param labels Ground truth labels [batch_size]
 * @param losses Per-sample losses [batch_size]
 * @param batch_size Number of samples
 * @param num_classes Number of classes
 */
__global__ void crossEntropyLossKernel(
    const float* __restrict__ predictions,
    const int* __restrict__ labels,
    float* __restrict__ losses,
    int batch_size,
    int num_classes
);

/**
 * @brief Sum reduction kernel for computing mean loss
 * 
 * @param input Input array to sum
 * @param output Single output value (partial sum per block)
 * @param size Number of elements
 */
__global__ void sumReductionKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int size
);

// =============================================================================
// Combined Softmax + Cross-Entropy Backward
// =============================================================================

/**
 * @brief Compute gradient of softmax + cross-entropy loss
 * 
 * The elegant shortcut: grad = softmax_output - one_hot(labels)
 * Already scaled by 1/batch_size for mean reduction.
 * 
 * @param softmax_output Output from softmax forward [batch_size x num_classes]
 * @param labels Ground truth labels [batch_size]
 * @param grad_input Output gradient [batch_size x num_classes]
 * @param batch_size Number of samples
 * @param num_classes Number of classes
 */
__global__ void softmaxCrossEntropyBackwardKernel(
    const float* __restrict__ softmax_output,
    const int* __restrict__ labels,
    float* __restrict__ grad_input,
    int batch_size,
    int num_classes
);

// =============================================================================
// Host Wrapper Functions
// =============================================================================

/**
 * @brief Compute cross-entropy loss
 * 
 * @param predictions Softmax output [batch_size x num_classes]
 * @param labels Ground truth labels [batch_size]
 * @param losses Per-sample losses [batch_size] (output)
 * @param batch_size Number of samples
 * @param num_classes Number of classes
 */
void crossEntropyLoss(
    const float* predictions,
    const int* labels,
    float* losses,
    int batch_size,
    int num_classes
);

/**
 * @brief Compute mean of array elements
 * 
 * @param input Device pointer to input array
 * @param size Number of elements
 * @return Mean value (computed on host after reduction)
 */
float computeMean(const float* input, int size);

/**
 * @brief Compute gradient of softmax + cross-entropy loss
 * 
 * @param softmax_output Softmax output from forward pass
 * @param labels Ground truth labels
 * @param grad_input Output gradient (to pass to previous layer)
 * @param batch_size Number of samples
 * @param num_classes Number of classes
 */
void softmaxCrossEntropyBackward(
    const float* softmax_output,
    const int* labels,
    float* grad_input,
    int batch_size,
    int num_classes
);

}  // namespace cuda_crawl
