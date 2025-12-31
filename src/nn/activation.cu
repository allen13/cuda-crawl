#include "cuda_crawl/nn/activation.cuh"
#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/kernels/activations.cuh"

namespace cuda_crawl {

// =============================================================================
// ReLU Implementation
// =============================================================================

Tensor ReLU::forward(const Tensor& input) {
    // Cache input for backward pass
    input_cache_ = input;
    
    // Allocate output with same shape
    Tensor output(input.shape());
    
    // Apply ReLU
    reluForward(input.data(), output.data(), input.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return output;
}

Tensor ReLU::backward(const Tensor& grad_output) {
    // Allocate gradient
    Tensor grad_input(grad_output.shape());
    
    // Compute ReLU gradient
    reluBackward(grad_output.data(), input_cache_.data(), 
                 grad_input.data(), grad_output.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return grad_input;
}

// =============================================================================
// Softmax Implementation
// =============================================================================

Tensor Softmax::forward(const Tensor& input) {
    // Input shape: [batch_size, num_classes]
    if (input.ndim() != 2) {
        throw std::runtime_error("Softmax expects 2D input [batch, classes]");
    }
    
    int batch_size = input.shape()[0];
    int num_classes = input.shape()[1];
    
    // Allocate output
    Tensor output(input.shape());
    
    // Apply softmax
    softmaxForward(input.data(), output.data(), batch_size, num_classes);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Cache output for potential use in loss computation
    output_cache_ = output;
    
    return output;
}

Tensor Softmax::backward(const Tensor& grad_output) {
    // When combined with cross-entropy loss, the gradient computation
    // is done in the loss backward (softmax-CE combined gradient).
    // This backward pass simply returns the gradient as-is.
    // 
    // If you need the full Jacobian-based softmax backward, you would
    // compute: grad_input = softmax * (grad_output - sum(grad_output * softmax))
    // But this is rarely needed in practice.
    
    return grad_output;  // Pass-through (actual gradient computed in loss)
}

}  // namespace cuda_crawl
