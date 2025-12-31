#include "cuda_crawl/nn/linear.cuh"
#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/kernels/matmul.cuh"
#include "cuda_crawl/kernels/utils.cuh"
#include "cuda_crawl/kernels/optimizer.cuh"

namespace cuda_crawl {

Linear::Linear(int in_features, int out_features, bool use_bias,
               unsigned long long seed)
    : in_features_(in_features)
    , out_features_(out_features)
    , use_bias_(use_bias)
    , weights_({out_features, in_features}, true)
    , bias_({out_features}, true)
    , weights_grad_({out_features, in_features})
    , bias_grad_({out_features})
    , weights_velocity_({out_features, in_features})
    , bias_velocity_({out_features})
    , cached_batch_size_(0)
{
    // He initialization for weights
    heInit(weights_.data(), in_features, seed, weights_.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Zero initialization for bias
    bias_.fill(0.0f);
    
    // Zero velocities
    weights_velocity_.fill(0.0f);
    bias_velocity_.fill(0.0f);
}

Tensor Linear::forward(const Tensor& input) {
    // Input shape: [batch_size, in_features]
    // Output shape: [batch_size, out_features]
    
    if (input.ndim() != 2) {
        throw std::runtime_error("Linear layer expects 2D input [batch, features]");
    }
    
    int batch_size = input.shape()[0];
    int input_features = input.shape()[1];
    
    if (input_features != in_features_) {
        throw std::runtime_error("Linear: input features mismatch");
    }
    
    // Cache input for backward pass
    input_cache_ = input;  // Deep copy
    cached_batch_size_ = batch_size;
    
    // Allocate output
    Tensor output({batch_size, out_features_});
    
    // Compute: output = input @ weights^T
    // input: [batch, in_features]
    // weights: [out_features, in_features]
    // output: [batch, out_features]
    matmulABT(input.data(), weights_.data(), output.data(),
              batch_size, out_features_, in_features_);
    
    // Add bias: output += bias
    if (use_bias_) {
        biasAdd(output.data(), bias_.data(), batch_size, out_features_);
    }
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return output;
}

Tensor Linear::backward(const Tensor& grad_output) {
    // grad_output shape: [batch_size, out_features]
    // grad_input shape: [batch_size, in_features]
    
    if (grad_output.ndim() != 2) {
        throw std::runtime_error("Linear backward expects 2D gradient");
    }
    
    int batch_size = grad_output.shape()[0];
    
    if (batch_size != cached_batch_size_) {
        throw std::runtime_error("Linear: batch size mismatch in backward");
    }
    
    // Compute gradient for weights: grad_W = grad_output^T @ input_cache
    // grad_output: [batch, out_features]
    // input_cache: [batch, in_features]
    // grad_W: [out_features, in_features]
    matmulATB(grad_output.data(), input_cache_.data(), weights_grad_.data(),
              out_features_, in_features_, batch_size);
    
    // Compute gradient for bias: grad_b = sum(grad_output, axis=0)
    if (use_bias_) {
        biasGrad(grad_output.data(), bias_grad_.data(), batch_size, out_features_);
    }
    
    // Compute gradient for input: grad_input = grad_output @ weights
    // grad_output: [batch, out_features]
    // weights: [out_features, in_features]
    // grad_input: [batch, in_features]
    Tensor grad_input({batch_size, in_features_});
    matmul(grad_output.data(), weights_.data(), grad_input.data(),
           batch_size, in_features_, out_features_);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return grad_input;
}

void Linear::updateWeights(float learning_rate, float momentum) {
    // Update weights with SGD + momentum
    sgdMomentumUpdate(weights_.data(), weights_grad_.data(),
                      weights_velocity_.data(), learning_rate, momentum,
                      weights_.size());
    
    // Update bias
    if (use_bias_) {
        sgdMomentumUpdate(bias_.data(), bias_grad_.data(),
                          bias_velocity_.data(), learning_rate, momentum,
                          bias_.size());
    }
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

void Linear::serialize(std::ostream& os) const {
    // Write layer dimensions
    int32_t in_f = static_cast<int32_t>(in_features_);
    int32_t out_f = static_cast<int32_t>(out_features_);
    uint8_t bias_flag = use_bias_ ? 1 : 0;
    
    os.write(reinterpret_cast<const char*>(&in_f), sizeof(in_f));
    os.write(reinterpret_cast<const char*>(&out_f), sizeof(out_f));
    os.write(reinterpret_cast<const char*>(&bias_flag), sizeof(bias_flag));
    
    // Allocate host buffer and copy weights from device
    std::vector<float> host_buffer(weights_.size());
    weights_.copyToHost(host_buffer.data());
    
    // Write weights data
    os.write(reinterpret_cast<const char*>(host_buffer.data()),
             weights_.size() * sizeof(float));
    
    // Write bias if present
    if (use_bias_) {
        host_buffer.resize(bias_.size());
        bias_.copyToHost(host_buffer.data());
        os.write(reinterpret_cast<const char*>(host_buffer.data()),
                 bias_.size() * sizeof(float));
    }
}

void Linear::deserialize(std::istream& is) {
    // Read and verify layer dimensions
    int32_t in_f, out_f;
    uint8_t bias_flag;
    
    is.read(reinterpret_cast<char*>(&in_f), sizeof(in_f));
    is.read(reinterpret_cast<char*>(&out_f), sizeof(out_f));
    is.read(reinterpret_cast<char*>(&bias_flag), sizeof(bias_flag));
    
    if (in_f != in_features_ || out_f != out_features_) {
        throw std::runtime_error("Linear::deserialize: dimension mismatch");
    }
    
    if ((bias_flag != 0) != use_bias_) {
        throw std::runtime_error("Linear::deserialize: bias flag mismatch");
    }
    
    // Read weights data
    std::vector<float> host_buffer(weights_.size());
    is.read(reinterpret_cast<char*>(host_buffer.data()),
            weights_.size() * sizeof(float));
    weights_.copyFromHost(host_buffer.data());
    
    // Read bias if present
    if (use_bias_) {
        host_buffer.resize(bias_.size());
        is.read(reinterpret_cast<char*>(host_buffer.data()),
                bias_.size() * sizeof(float));
        bias_.copyFromHost(host_buffer.data());
    }
    
    // Reset velocities when loading new weights
    weights_velocity_.fill(0.0f);
    bias_velocity_.fill(0.0f);
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace cuda_crawl
