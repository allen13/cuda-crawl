#pragma once

#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <memory>

namespace cuda_crawl {

/**
 * @brief GPU Tensor class for neural network computations
 * 
 * Manages device memory for tensors with optional gradient tracking.
 * All data is stored in row-major (C-style) order.
 */
class Tensor {
public:
    // =========================================================================
    // Constructors and Destructor
    // =========================================================================
    
    /**
     * @brief Default constructor (empty tensor)
     */
    Tensor();
    
    /**
     * @brief Create tensor with given shape
     * 
     * @param shape Dimensions of the tensor
     * @param requires_grad If true, allocate gradient storage
     */
    explicit Tensor(const std::vector<int>& shape, bool requires_grad = false);
    
    /**
     * @brief Copy constructor (deep copy)
     */
    Tensor(const Tensor& other);
    
    /**
     * @brief Move constructor
     */
    Tensor(Tensor&& other) noexcept;
    
    /**
     * @brief Destructor - frees device memory
     */
    ~Tensor();
    
    // =========================================================================
    // Assignment Operators
    // =========================================================================
    
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    
    // =========================================================================
    // Accessors
    // =========================================================================
    
    /**
     * @brief Get device pointer to data
     */
    float* data() { return data_; }
    const float* data() const { return data_; }
    
    /**
     * @brief Get device pointer to gradient
     */
    float* grad() { return grad_; }
    const float* grad() const { return grad_; }
    
    /**
     * @brief Get tensor shape
     */
    const std::vector<int>& shape() const { return shape_; }
    
    /**
     * @brief Get total number of elements
     */
    int size() const { return size_; }
    
    /**
     * @brief Get number of dimensions
     */
    int ndim() const { return static_cast<int>(shape_.size()); }
    
    /**
     * @brief Check if tensor tracks gradients
     */
    bool requiresGrad() const { return requires_grad_; }
    
    /**
     * @brief Check if tensor has been allocated
     */
    bool empty() const { return data_ == nullptr; }
    
    // =========================================================================
    // Memory Operations
    // =========================================================================
    
    /**
     * @brief Copy data from host to device
     * 
     * @param host_data Pointer to host data (must have size() elements)
     */
    void copyFromHost(const float* host_data);
    
    /**
     * @brief Copy data from device to host
     * 
     * @param host_data Pointer to host buffer (must have size() elements)
     */
    void copyToHost(float* host_data) const;
    
    /**
     * @brief Fill tensor with constant value
     */
    void fill(float value);
    
    /**
     * @brief Zero out gradients
     */
    void zeroGrad();
    
    /**
     * @brief Set external device pointer (does not take ownership)
     * 
     * Used for wrapping existing device memory without copying.
     * Call with nullptr to release the reference.
     */
    void setExternalData(float* external_data);
    
    // =========================================================================
    // Shape Operations
    // =========================================================================
    
    /**
     * @brief Reshape tensor (must have same total size)
     * 
     * @param new_shape New dimensions
     * @return New tensor with same data but different shape
     */
    Tensor view(const std::vector<int>& new_shape) const;
    
    /**
     * @brief Flatten to 1D tensor
     */
    Tensor flatten() const;
    
    /**
     * @brief Resize tensor (reallocates if necessary)
     */
    void resize(const std::vector<int>& new_shape);
    
    // =========================================================================
    // Static Factory Methods
    // =========================================================================
    
    /**
     * @brief Create tensor filled with zeros
     */
    static Tensor zeros(const std::vector<int>& shape, bool requires_grad = false);
    
    /**
     * @brief Create tensor filled with ones
     */
    static Tensor ones(const std::vector<int>& shape, bool requires_grad = false);
    
    /**
     * @brief Create tensor with random normal values
     */
    static Tensor randn(const std::vector<int>& shape, bool requires_grad = false,
                        unsigned long long seed = 0);
    
    // =========================================================================
    // Utility
    // =========================================================================
    
    /**
     * @brief Print tensor info (shape, size, sample values)
     */
    void print(const std::string& name = "Tensor") const;
    
private:
    float* data_;           // Device pointer to data
    float* grad_;           // Device pointer to gradient
    std::vector<int> shape_; // Tensor dimensions
    int size_;              // Total number of elements
    bool requires_grad_;    // Whether to track gradients
    bool owns_data_;        // Whether we own the data pointer
    
    /**
     * @brief Allocate device memory
     */
    void allocate();
    
    /**
     * @brief Free device memory
     */
    void deallocate();
    
    /**
     * @brief Compute total size from shape
     */
    static int computeSize(const std::vector<int>& shape);
};

}  // namespace cuda_crawl
