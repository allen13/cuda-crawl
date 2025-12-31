#pragma once

#include "cuda_crawl/nn/tensor.cuh"
#include <vector>
#include <memory>
#include <iostream>

namespace cuda_crawl {

/**
 * @brief Abstract base class for neural network layers
 * 
 * All layers implement forward and backward passes.
 * Layers with parameters (like Linear) also implement weight updates.
 */
class Layer {
public:
    virtual ~Layer() = default;
    
    /**
     * @brief Forward pass
     * 
     * @param input Input tensor
     * @return Output tensor
     */
    virtual Tensor forward(const Tensor& input) = 0;
    
    /**
     * @brief Backward pass
     * 
     * @param grad_output Gradient from next layer
     * @return Gradient to pass to previous layer
     */
    virtual Tensor backward(const Tensor& grad_output) = 0;
    
    /**
     * @brief Update weights using computed gradients
     * 
     * @param learning_rate Learning rate
     * @param momentum Momentum coefficient
     */
    virtual void updateWeights(float learning_rate, float momentum) {
        // Default: no-op for layers without parameters
    }
    
    /**
     * @brief Set training mode
     * 
     * @param training If true, layer is in training mode
     */
    virtual void setTraining(bool training) {
        is_training_ = training;
    }
    
    /**
     * @brief Get training mode
     */
    bool isTraining() const { return is_training_; }
    
    /**
     * @brief Get layer name for debugging
     */
    virtual std::string name() const = 0;
    
    /**
     * @brief Get number of trainable parameters
     */
    virtual int numParameters() const { return 0; }
    
    /**
     * @brief Serialize layer parameters to output stream
     * 
     * @param os Output stream (binary mode)
     */
    virtual void serialize(std::ostream& os) const {
        // Default: no-op for layers without parameters
    }
    
    /**
     * @brief Deserialize layer parameters from input stream
     * 
     * @param is Input stream (binary mode)
     */
    virtual void deserialize(std::istream& is) {
        // Default: no-op for layers without parameters
    }
    
protected:
    bool is_training_ = true;
};

}  // namespace cuda_crawl
