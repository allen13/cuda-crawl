#include "cuda_crawl/nn/dropout.cuh"
#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/kernels/utils.cuh"

namespace cuda_crawl {

Dropout::Dropout(float drop_prob)
    : drop_prob_(drop_prob)
    , call_count_(0)
{
    if (drop_prob < 0.0f || drop_prob >= 1.0f) {
        throw std::runtime_error("Dropout probability must be in [0, 1)");
    }
}

Tensor Dropout::forward(const Tensor& input) {
    // During inference, dropout is disabled
    if (!is_training_) {
        return input;  // Return copy
    }
    
    // During training, apply dropout
    Tensor output(input.shape());
    
    // Resize mask if needed
    if (mask_.size() != input.size()) {
        mask_ = Tensor(input.shape());
    }
    
    // Generate unique seed based on call count
    unsigned long long seed = 12345ULL + call_count_++;
    
    // Apply dropout
    dropoutForward(input.data(), output.data(), mask_.data(),
                   drop_prob_, seed, input.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return output;
}

Tensor Dropout::backward(const Tensor& grad_output) {
    // During inference, no gradient needed (but shouldn't be called)
    if (!is_training_) {
        return grad_output;
    }
    
    // Apply same mask to gradient
    Tensor grad_input(grad_output.shape());
    
    dropoutBackward(grad_output.data(), mask_.data(),
                    grad_input.data(), grad_output.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return grad_input;
}

}  // namespace cuda_crawl
