#pragma once

#include "cuda_crawl/nn/layer.cuh"
#include "cuda_crawl/nn/tensor.cuh"
#include <vector>
#include <memory>
#include <string>

namespace cuda_crawl {

/**
 * @brief Neural network container
 * 
 * Manages a sequence of layers and provides training/inference functionality.
 */
class Network {
public:
    Network() = default;
    ~Network() = default;
    
    // Disable copy (layers use unique_ptr)
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;
    
    // Enable move
    Network(Network&&) = default;
    Network& operator=(Network&&) = default;
    
    // =========================================================================
    // Building the Network
    // =========================================================================
    
    /**
     * @brief Add a layer to the network
     * 
     * @param layer Layer to add (ownership transferred)
     */
    void addLayer(std::unique_ptr<Layer> layer);
    
    /**
     * @brief Convenience method to add layer
     */
    template<typename LayerType, typename... Args>
    void add(Args&&... args) {
        addLayer(std::make_unique<LayerType>(std::forward<Args>(args)...));
    }
    
    // =========================================================================
    // Forward and Backward Passes
    // =========================================================================
    
    /**
     * @brief Forward pass through all layers
     * 
     * @param input Input tensor
     * @return Output tensor from final layer
     */
    Tensor forward(const Tensor& input);
    
    /**
     * @brief Backward pass through all layers
     * 
     * @param grad_output Gradient from loss function
     */
    void backward(const Tensor& grad_output);
    
    // =========================================================================
    // Training
    // =========================================================================
    
    /**
     * @brief Update weights in all layers
     * 
     * @param learning_rate Learning rate
     * @param momentum Momentum coefficient
     */
    void updateWeights(float learning_rate, float momentum = 0.9f);
    
    /**
     * @brief Set training mode for all layers
     * 
     * @param training If true, enables training mode (e.g., dropout active)
     */
    void setTraining(bool training);
    
    /**
     * @brief Zero gradients in all layers
     */
    void zeroGrad();
    
    // =========================================================================
    // Loss and Accuracy
    // =========================================================================
    
    /**
     * @brief Compute cross-entropy loss
     * 
     * @param predictions Softmax output [batch_size x num_classes]
     * @param labels Ground truth labels [batch_size]
     * @return Mean loss value
     */
    float computeLoss(const Tensor& predictions, const int* d_labels, 
                      int batch_size, int num_classes);
    
    /**
     * @brief Compute gradient of softmax + cross-entropy loss
     * 
     * @param predictions Softmax output [batch_size x num_classes]
     * @param labels Ground truth labels [batch_size]
     * @param grad_output Output gradient [batch_size x num_classes]
     */
    void computeLossGradient(const Tensor& predictions, const int* d_labels,
                             Tensor& grad_output, int batch_size, int num_classes);
    
    /**
     * @brief Compute accuracy
     * 
     * @param predictions Softmax output [batch_size x num_classes]
     * @param labels Ground truth labels [batch_size]
     * @param batch_size Number of samples
     * @param num_classes Number of classes
     * @return Accuracy as fraction [0, 1]
     */
    float computeAccuracy(const Tensor& predictions, const int* d_labels,
                          int batch_size, int num_classes);
    
    // =========================================================================
    // Persistence
    // =========================================================================
    
    /**
     * @brief Save network weights to file
     * 
     * @param path File path
     */
    void save(const std::string& path);
    
    /**
     * @brief Load network weights from file
     * 
     * @param path File path
     */
    void load(const std::string& path);
    
    // =========================================================================
    // Info
    // =========================================================================
    
    /**
     * @brief Get total number of trainable parameters
     */
    int numParameters() const;
    
    /**
     * @brief Get number of layers
     */
    size_t numLayers() const { return layers_.size(); }
    
    /**
     * @brief Print network summary
     */
    void summary() const;
    
private:
    std::vector<std::unique_ptr<Layer>> layers_;
    std::vector<Tensor> activations_;  // Cached activations for backward
    
    // Temporary buffers for loss computation
    Tensor loss_buffer_;
    Tensor predictions_buffer_;
};

}  // namespace cuda_crawl
