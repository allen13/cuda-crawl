#include "cuda_crawl/nn/network.cuh"
#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/kernels/loss.cuh"
#include "cuda_crawl/kernels/utils.cuh"
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace cuda_crawl {

// =============================================================================
// Building the Network
// =============================================================================

void Network::addLayer(std::unique_ptr<Layer> layer) {
    layers_.push_back(std::move(layer));
}

// =============================================================================
// Forward and Backward Passes
// =============================================================================

Tensor Network::forward(const Tensor& input) {
    if (layers_.empty()) {
        throw std::runtime_error("Network has no layers");
    }
    
    // Clear activation cache
    activations_.clear();
    activations_.push_back(input);  // Store input
    
    // Forward through each layer
    Tensor current = input;
    for (auto& layer : layers_) {
        current = layer->forward(current);
        activations_.push_back(current);
    }
    
    return current;
}

void Network::backward(const Tensor& grad_output) {
    if (layers_.empty()) {
        throw std::runtime_error("Network has no layers");
    }
    
    // Backward through each layer in reverse
    Tensor current_grad = grad_output;
    for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; i--) {
        current_grad = layers_[i]->backward(current_grad);
    }
}

// =============================================================================
// Training
// =============================================================================

void Network::updateWeights(float learning_rate, float momentum) {
    for (auto& layer : layers_) {
        layer->updateWeights(learning_rate, momentum);
    }
}

void Network::setTraining(bool training) {
    for (auto& layer : layers_) {
        layer->setTraining(training);
    }
}

void Network::zeroGrad() {
    // Note: Gradients are recomputed each backward pass,
    // so this is mainly for safety/clarity
    for (auto& activation : activations_) {
        if (activation.requiresGrad()) {
            activation.zeroGrad();
        }
    }
}

// =============================================================================
// Loss and Accuracy
// =============================================================================

float Network::computeLoss(const Tensor& predictions, const int* d_labels,
                           int batch_size, int num_classes) {
    // Resize loss buffer if needed
    if (loss_buffer_.size() != batch_size) {
        loss_buffer_ = Tensor({batch_size});
    }
    
    // Compute per-sample cross-entropy loss
    crossEntropyLoss(predictions.data(), d_labels, loss_buffer_.data(),
                     batch_size, num_classes);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Compute mean loss
    float mean_loss = computeMean(loss_buffer_.data(), batch_size);
    
    return mean_loss;
}

void Network::computeLossGradient(const Tensor& predictions, const int* d_labels,
                                   Tensor& grad_output, int batch_size, 
                                   int num_classes) {
    // Resize gradient buffer if needed
    if (grad_output.size() != batch_size * num_classes) {
        grad_output = Tensor({batch_size, num_classes});
    }
    
    // Compute combined softmax + cross-entropy gradient
    softmaxCrossEntropyBackward(predictions.data(), d_labels, grad_output.data(),
                                 batch_size, num_classes);
    CUDA_CHECK(cudaDeviceSynchronize());
}

float Network::computeAccuracy(const Tensor& predictions, const int* d_labels,
                               int batch_size, int num_classes) {
    // Allocate buffer for predicted indices
    int* d_predicted;
    CUDA_CHECK(cudaMalloc(&d_predicted, batch_size * sizeof(int)));
    
    // Compute argmax
    argmax(predictions.data(), d_predicted, batch_size, num_classes);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Count correct predictions
    int correct = countCorrect(d_predicted, d_labels, batch_size);
    
    CUDA_CHECK(cudaFree(d_predicted));
    
    return static_cast<float>(correct) / static_cast<float>(batch_size);
}

// =============================================================================
// Persistence
// =============================================================================

void Network::save(const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + path);
    }
    
    // Write magic number and version
    uint32_t magic = 0x4D444C31;  // "MDL1"
    uint32_t version = 1;
    file.write(reinterpret_cast<char*>(&magic), sizeof(magic));
    file.write(reinterpret_cast<char*>(&version), sizeof(version));
    
    // Write number of layers
    uint32_t num_layers = static_cast<uint32_t>(layers_.size());
    file.write(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));
    
    // Write total parameters
    uint32_t total_params = static_cast<uint32_t>(numParameters());
    file.write(reinterpret_cast<char*>(&total_params), sizeof(total_params));
    
    // Write each layer's metadata and parameters
    for (auto& layer : layers_) {
        // Write layer name
        std::string name = layer->name();
        uint32_t name_len = static_cast<uint32_t>(name.size());
        file.write(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        file.write(name.c_str(), name_len);
        
        // Write number of parameters for this layer
        uint32_t num_params = static_cast<uint32_t>(layer->numParameters());
        file.write(reinterpret_cast<char*>(&num_params), sizeof(num_params));
        
        // Serialize layer parameters
        layer->serialize(file);
    }
    
    file.close();
    printf("Saved model to %s (%d parameters)\n", path.c_str(), numParameters());
}

void Network::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for reading: " + path);
    }
    
    // Read and verify magic number
    uint32_t magic;
    file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (magic != 0x4D444C31) {
        throw std::runtime_error("Invalid model file format");
    }
    
    // Read version
    uint32_t version;
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (version != 1) {
        throw std::runtime_error("Unsupported model version");
    }
    
    // Read number of layers
    uint32_t num_layers;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));
    
    if (num_layers != layers_.size()) {
        throw std::runtime_error("Network::load: layer count mismatch (expected " +
                                 std::to_string(layers_.size()) + ", got " +
                                 std::to_string(num_layers) + ")");
    }
    
    // Read total parameters (for verification)
    uint32_t total_params;
    file.read(reinterpret_cast<char*>(&total_params), sizeof(total_params));
    
    // Read each layer's metadata and parameters
    for (size_t i = 0; i < layers_.size(); i++) {
        // Read layer name
        uint32_t name_len;
        file.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        std::string saved_name(name_len, '\0');
        file.read(&saved_name[0], name_len);
        
        // Verify layer name matches
        std::string expected_name = layers_[i]->name();
        if (saved_name != expected_name) {
            throw std::runtime_error("Network::load: layer type mismatch at index " +
                                     std::to_string(i) + " (expected " + expected_name +
                                     ", got " + saved_name + ")");
        }
        
        // Read number of parameters (for verification)
        uint32_t num_params;
        file.read(reinterpret_cast<char*>(&num_params), sizeof(num_params));
        
        if (static_cast<int>(num_params) != layers_[i]->numParameters()) {
            throw std::runtime_error("Network::load: parameter count mismatch at layer " +
                                     std::to_string(i));
        }
        
        // Deserialize layer parameters
        layers_[i]->deserialize(file);
    }
    
    file.close();
    printf("Loaded model from %s (%d parameters)\n", path.c_str(), numParameters());
}

// =============================================================================
// Info
// =============================================================================

int Network::numParameters() const {
    int total = 0;
    for (const auto& layer : layers_) {
        total += layer->numParameters();
    }
    return total;
}

void Network::summary() const {
    printf("============================================================\n");
    printf("                     Network Summary                        \n");
    printf("============================================================\n");
    printf("%-20s %-20s %15s\n", "Layer", "Type", "Parameters");
    printf("------------------------------------------------------------\n");
    
    int total_params = 0;
    for (size_t i = 0; i < layers_.size(); i++) {
        const auto& layer = layers_[i];
        int params = layer->numParameters();
        total_params += params;
        
        char layer_name[32];
        snprintf(layer_name, sizeof(layer_name), "Layer %zu", i);
        
        printf("%-20s %-20s %15d\n", layer_name, layer->name().c_str(), params);
    }
    
    printf("------------------------------------------------------------\n");
    printf("%-20s %-20s %15d\n", "Total", "", total_params);
    printf("============================================================\n");
    printf("Total trainable parameters: %d (%.2f MB)\n", 
           total_params, total_params * sizeof(float) / (1024.0f * 1024.0f));
    printf("============================================================\n");
}

}  // namespace cuda_crawl
