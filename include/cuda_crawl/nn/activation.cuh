#pragma once

#include "cuda_crawl/nn/layer.cuh"
#include "cuda_crawl/nn/tensor.cuh"

namespace cuda_crawl {

/**
 * @brief ReLU activation layer
 * 
 * Forward: output = max(0, input)
 * Backward: grad_input = grad_output * (input > 0)
 */
class ReLU : public Layer {
public:
    ReLU() = default;
    ~ReLU() override = default;
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& grad_output) override;
    
    std::string name() const override { return "ReLU"; }
    
private:
    Tensor input_cache_;  // Saved input for backward pass
};

/**
 * @brief Softmax activation layer
 * 
 * Computes softmax along the last dimension (typically num_classes).
 * Numerically stable: subtracts max before exp.
 * 
 * Note: The backward pass for softmax is typically combined with
 * cross-entropy loss for numerical stability. This layer's backward
 * assumes it's the final layer before loss computation.
 */
class Softmax : public Layer {
public:
    Softmax() = default;
    ~Softmax() override = default;
    
    Tensor forward(const Tensor& input) override;
    
    /**
     * @brief Backward pass
     * 
     * When used with cross-entropy loss, the gradient is computed in
     * the loss backward pass using the combined softmax-CE gradient.
     * This backward simply passes through the gradient.
     */
    Tensor backward(const Tensor& grad_output) override;
    
    std::string name() const override { return "Softmax"; }
    
    /**
     * @brief Get cached softmax output (for loss computation)
     */
    const Tensor& output() const { return output_cache_; }
    
private:
    Tensor output_cache_;  // Saved output for backward pass
};

}  // namespace cuda_crawl
