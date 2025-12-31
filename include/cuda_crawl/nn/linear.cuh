#pragma once

#include "cuda_crawl/nn/layer.cuh"
#include "cuda_crawl/nn/tensor.cuh"

namespace cuda_crawl {

/**
 * @brief Fully connected (dense) layer
 * 
 * Computes: output = input @ weights^T + bias
 * 
 * Weights shape: [out_features, in_features]
 * Bias shape: [out_features]
 */
class Linear : public Layer {
public:
    /**
     * @brief Construct linear layer
     * 
     * @param in_features Number of input features
     * @param out_features Number of output features
     * @param use_bias Whether to use bias (default: true)
     * @param seed Random seed for weight initialization
     */
    Linear(int in_features, int out_features, bool use_bias = true,
           unsigned long long seed = 0);
    
    ~Linear() override = default;
    
    /**
     * @brief Forward pass: output = input @ weights^T + bias
     */
    Tensor forward(const Tensor& input) override;
    
    /**
     * @brief Backward pass: compute gradients for weights, bias, and input
     */
    Tensor backward(const Tensor& grad_output) override;
    
    /**
     * @brief Update weights using SGD with momentum
     */
    void updateWeights(float learning_rate, float momentum) override;
    
    std::string name() const override { return "Linear"; }
    
    int numParameters() const override {
        return weights_.size() + (use_bias_ ? bias_.size() : 0);
    }
    
    /**
     * @brief Serialize layer parameters to output stream
     */
    void serialize(std::ostream& os) const override;
    
    /**
     * @brief Deserialize layer parameters from input stream
     */
    void deserialize(std::istream& is) override;
    
    // Accessors for weights (useful for debugging/testing)
    const Tensor& weights() const { return weights_; }
    const Tensor& bias() const { return bias_; }
    
    int inFeatures() const { return in_features_; }
    int outFeatures() const { return out_features_; }
    
private:
    int in_features_;
    int out_features_;
    bool use_bias_;
    
    // Parameters
    Tensor weights_;      // [out_features, in_features]
    Tensor bias_;         // [out_features]
    
    // Gradients
    Tensor weights_grad_; // [out_features, in_features]
    Tensor bias_grad_;    // [out_features]
    
    // Momentum velocities
    Tensor weights_velocity_; // [out_features, in_features]
    Tensor bias_velocity_;    // [out_features]
    
    // Cache for backward pass
    Tensor input_cache_;  // Saved input from forward pass
    int cached_batch_size_;
};

}  // namespace cuda_crawl
