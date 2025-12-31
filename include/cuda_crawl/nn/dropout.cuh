#pragma once

#include "cuda_crawl/nn/layer.cuh"
#include "cuda_crawl/nn/tensor.cuh"

namespace cuda_crawl {

/**
 * @brief Dropout layer for regularization
 * 
 * During training: randomly zeros elements with probability p,
 * and scales remaining elements by 1/(1-p) (inverted dropout).
 * 
 * During inference: identity function (no dropout applied).
 */
class Dropout : public Layer {
public:
    /**
     * @brief Construct dropout layer
     * 
     * @param drop_prob Probability of dropping a neuron (e.g., 0.2 for 20%)
     */
    explicit Dropout(float drop_prob = 0.5f);
    
    ~Dropout() override = default;
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& grad_output) override;
    
    std::string name() const override { return "Dropout"; }
    
    float dropProbability() const { return drop_prob_; }
    
private:
    float drop_prob_;
    Tensor mask_;  // Saved mask for backward pass
    unsigned long long call_count_;  // For varying random seed
};

}  // namespace cuda_crawl
