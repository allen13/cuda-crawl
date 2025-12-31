#include "cuda_crawl/nn/tensor.cuh"
#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/kernels/utils.cuh"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <numeric>

namespace cuda_crawl {

// =============================================================================
// Constructors and Destructor
// =============================================================================

Tensor::Tensor()
    : data_(nullptr)
    , grad_(nullptr)
    , size_(0)
    , requires_grad_(false)
    , owns_data_(true)
{
}

Tensor::Tensor(const std::vector<int>& shape, bool requires_grad)
    : data_(nullptr)
    , grad_(nullptr)
    , shape_(shape)
    , size_(computeSize(shape))
    , requires_grad_(requires_grad)
    , owns_data_(true)
{
    allocate();
}

Tensor::Tensor(const Tensor& other)
    : data_(nullptr)
    , grad_(nullptr)
    , shape_(other.shape_)
    , size_(other.size_)
    , requires_grad_(other.requires_grad_)
    , owns_data_(true)
{
    if (other.data_ != nullptr) {
        allocate();
        CUDA_CHECK(cudaMemcpy(data_, other.data_, size_ * sizeof(float), 
                              cudaMemcpyDeviceToDevice));
        if (requires_grad_ && other.grad_ != nullptr) {
            CUDA_CHECK(cudaMemcpy(grad_, other.grad_, size_ * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        }
    }
}

Tensor::Tensor(Tensor&& other) noexcept
    : data_(other.data_)
    , grad_(other.grad_)
    , shape_(std::move(other.shape_))
    , size_(other.size_)
    , requires_grad_(other.requires_grad_)
    , owns_data_(other.owns_data_)
{
    other.data_ = nullptr;
    other.grad_ = nullptr;
    other.size_ = 0;
    other.owns_data_ = true;
}

Tensor::~Tensor() {
    deallocate();
}

// =============================================================================
// Assignment Operators
// =============================================================================

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        deallocate();
        
        shape_ = other.shape_;
        size_ = other.size_;
        requires_grad_ = other.requires_grad_;
        owns_data_ = true;
        
        if (other.data_ != nullptr) {
            allocate();
            CUDA_CHECK(cudaMemcpy(data_, other.data_, size_ * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            if (requires_grad_ && other.grad_ != nullptr) {
                CUDA_CHECK(cudaMemcpy(grad_, other.grad_, size_ * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
            }
        }
    }
    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        deallocate();
        
        data_ = other.data_;
        grad_ = other.grad_;
        shape_ = std::move(other.shape_);
        size_ = other.size_;
        requires_grad_ = other.requires_grad_;
        owns_data_ = other.owns_data_;
        
        other.data_ = nullptr;
        other.grad_ = nullptr;
        other.size_ = 0;
        other.owns_data_ = true;
    }
    return *this;
}

// =============================================================================
// Memory Operations
// =============================================================================

void Tensor::copyFromHost(const float* host_data) {
    if (data_ == nullptr) {
        throw std::runtime_error("Cannot copy to unallocated tensor");
    }
    CUDA_CHECK(cudaMemcpy(data_, host_data, size_ * sizeof(float),
                          cudaMemcpyHostToDevice));
}

void Tensor::copyToHost(float* host_data) const {
    if (data_ == nullptr) {
        throw std::runtime_error("Cannot copy from unallocated tensor");
    }
    CUDA_CHECK(cudaMemcpy(host_data, data_, size_ * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void Tensor::fill(float value) {
    if (data_ == nullptr) {
        throw std::runtime_error("Cannot fill unallocated tensor");
    }
    cuda_crawl::fill(data_, value, size_);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void Tensor::zeroGrad() {
    if (grad_ != nullptr) {
        CUDA_CHECK(cudaMemset(grad_, 0, size_ * sizeof(float)));
    }
}

void Tensor::setExternalData(float* external_data) {
    if (owns_data_ && data_ != nullptr) {
        deallocate();
    }
    data_ = external_data;
    owns_data_ = false;
}

// =============================================================================
// Shape Operations
// =============================================================================

Tensor Tensor::view(const std::vector<int>& new_shape) const {
    int new_size = computeSize(new_shape);
    if (new_size != size_) {
        throw std::runtime_error("View size mismatch");
    }
    
    Tensor result;
    result.data_ = data_;
    result.grad_ = grad_;
    result.shape_ = new_shape;
    result.size_ = size_;
    result.requires_grad_ = requires_grad_;
    result.owns_data_ = false;  // Shallow copy, don't own data
    
    return result;
}

Tensor Tensor::flatten() const {
    return view({size_});
}

void Tensor::resize(const std::vector<int>& new_shape) {
    int new_size = computeSize(new_shape);
    
    if (new_size != size_) {
        deallocate();
        shape_ = new_shape;
        size_ = new_size;
        allocate();
    } else {
        shape_ = new_shape;
    }
}

// =============================================================================
// Static Factory Methods
// =============================================================================

Tensor Tensor::zeros(const std::vector<int>& shape, bool requires_grad) {
    Tensor t(shape, requires_grad);
    t.fill(0.0f);
    if (requires_grad) {
        t.zeroGrad();
    }
    return t;
}

Tensor Tensor::ones(const std::vector<int>& shape, bool requires_grad) {
    Tensor t(shape, requires_grad);
    t.fill(1.0f);
    if (requires_grad) {
        t.zeroGrad();
    }
    return t;
}

Tensor Tensor::randn(const std::vector<int>& shape, bool requires_grad,
                     unsigned long long seed) {
    Tensor t(shape, requires_grad);
    
    // Use He initialization with fan_in = 1 for standard normal
    heInit(t.data(), 2, seed, t.size());  // sqrt(2/2) = 1
    CUDA_CHECK(cudaDeviceSynchronize());
    
    if (requires_grad) {
        t.zeroGrad();
    }
    return t;
}

// =============================================================================
// Utility
// =============================================================================

void Tensor::print(const std::string& name) const {
    printf("%s: shape=[", name.c_str());
    for (size_t i = 0; i < shape_.size(); i++) {
        printf("%d%s", shape_[i], (i < shape_.size() - 1) ? ", " : "");
    }
    printf("], size=%d, requires_grad=%s\n", size_, 
           requires_grad_ ? "true" : "false");
    
    if (data_ != nullptr && size_ > 0) {
        // Print first few values
        int print_count = std::min(size_, 5);
        std::vector<float> host_data(print_count);
        CUDA_CHECK(cudaMemcpy(host_data.data(), data_, 
                              print_count * sizeof(float),
                              cudaMemcpyDeviceToHost));
        
        printf("  data: [");
        for (int i = 0; i < print_count; i++) {
            printf("%.4f%s", host_data[i], (i < print_count - 1) ? ", " : "");
        }
        if (size_ > print_count) {
            printf(", ...");
        }
        printf("]\n");
    }
}

// =============================================================================
// Private Methods
// =============================================================================

void Tensor::allocate() {
    if (size_ > 0) {
        CUDA_CHECK(cudaMalloc(&data_, size_ * sizeof(float)));
        
        if (requires_grad_) {
            CUDA_CHECK(cudaMalloc(&grad_, size_ * sizeof(float)));
            CUDA_CHECK(cudaMemset(grad_, 0, size_ * sizeof(float)));
        }
    }
}

void Tensor::deallocate() {
    if (owns_data_) {
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
        }
        if (grad_ != nullptr) {
            cudaFree(grad_);
            grad_ = nullptr;
        }
    }
    data_ = nullptr;
    grad_ = nullptr;
}

int Tensor::computeSize(const std::vector<int>& shape) {
    if (shape.empty()) {
        return 0;
    }
    return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

}  // namespace cuda_crawl
