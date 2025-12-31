/**
 * @file test_activations.cpp
 * @brief Unit tests for activation function kernels
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <numeric>

#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/kernels/activations.cuh"

using namespace cuda_crawl;

class ActivationsTest : public ::testing::Test {
protected:
    void SetUp() override {
        int device_count;
        cudaGetDeviceCount(&device_count);
        if (device_count == 0) {
            GTEST_SKIP() << "No CUDA device available";
        }
    }
    
    void compareResults(const std::vector<float>& expected,
                        const std::vector<float>& actual,
                        float tolerance = 1e-5f) {
        ASSERT_EQ(expected.size(), actual.size());
        for (size_t i = 0; i < expected.size(); i++) {
            EXPECT_NEAR(expected[i], actual[i], tolerance)
                << "Mismatch at index " << i;
        }
    }
};

// =============================================================================
// ReLU Tests
// =============================================================================

TEST_F(ActivationsTest, ReLUForwardPositive) {
    std::vector<float> h_input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<float> h_output(5);
    std::vector<float> h_expected = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 5 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 5 * sizeof(float), cudaMemcpyHostToDevice));
    
    reluForward(d_input, d_output, 5);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 5 * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_expected, h_output);
    
    cudaFree(d_input);
    cudaFree(d_output);
}

TEST_F(ActivationsTest, ReLUForwardNegative) {
    std::vector<float> h_input = {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f};
    std::vector<float> h_output(5);
    std::vector<float> h_expected = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 5 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 5 * sizeof(float), cudaMemcpyHostToDevice));
    
    reluForward(d_input, d_output, 5);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 5 * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_expected, h_output);
    
    cudaFree(d_input);
    cudaFree(d_output);
}

TEST_F(ActivationsTest, ReLUForwardMixed) {
    std::vector<float> h_input = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    std::vector<float> h_output(5);
    std::vector<float> h_expected = {0.0f, 0.0f, 0.0f, 1.0f, 2.0f};
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 5 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 5 * sizeof(float), cudaMemcpyHostToDevice));
    
    reluForward(d_input, d_output, 5);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 5 * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_expected, h_output);
    
    cudaFree(d_input);
    cudaFree(d_output);
}

TEST_F(ActivationsTest, ReLUBackward) {
    std::vector<float> h_input = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    std::vector<float> h_grad_output = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> h_grad_input(5);
    std::vector<float> h_expected = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f};
    
    float *d_input, *d_grad_output, *d_grad_input;
    CUDA_CHECK(cudaMalloc(&d_input, 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_output, 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_input, 5 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 5 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grad_output, h_grad_output.data(), 5 * sizeof(float), cudaMemcpyHostToDevice));
    
    reluBackward(d_grad_output, d_input, d_grad_input, 5);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_grad_input.data(), d_grad_input, 5 * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_expected, h_grad_input);
    
    cudaFree(d_input);
    cudaFree(d_grad_output);
    cudaFree(d_grad_input);
}

// =============================================================================
// Softmax Tests
// =============================================================================

TEST_F(ActivationsTest, SoftmaxForwardSimple) {
    // Single sample, 3 classes
    std::vector<float> h_input = {1.0f, 2.0f, 3.0f};
    std::vector<float> h_output(3);
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 3 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    
    softmaxForward(d_input, d_output, 1, 3);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 3 * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Check that output sums to 1
    float sum = h_output[0] + h_output[1] + h_output[2];
    EXPECT_NEAR(sum, 1.0f, 1e-5f);
    
    // Check that values are in correct order (larger input = larger output)
    EXPECT_LT(h_output[0], h_output[1]);
    EXPECT_LT(h_output[1], h_output[2]);
    
    // Check expected values (computed manually)
    float exp_sum = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
    EXPECT_NEAR(h_output[0], std::exp(1.0f) / exp_sum, 1e-5f);
    EXPECT_NEAR(h_output[1], std::exp(2.0f) / exp_sum, 1e-5f);
    EXPECT_NEAR(h_output[2], std::exp(3.0f) / exp_sum, 1e-5f);
    
    cudaFree(d_input);
    cudaFree(d_output);
}

TEST_F(ActivationsTest, SoftmaxForwardBatch) {
    // 2 samples, 4 classes
    std::vector<float> h_input = {
        1.0f, 2.0f, 3.0f, 4.0f,  // Sample 0
        4.0f, 3.0f, 2.0f, 1.0f   // Sample 1
    };
    std::vector<float> h_output(8);
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 8 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 8 * sizeof(float), cudaMemcpyHostToDevice));
    
    softmaxForward(d_input, d_output, 2, 4);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 8 * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Check that each row sums to 1
    float sum0 = h_output[0] + h_output[1] + h_output[2] + h_output[3];
    float sum1 = h_output[4] + h_output[5] + h_output[6] + h_output[7];
    EXPECT_NEAR(sum0, 1.0f, 1e-5f);
    EXPECT_NEAR(sum1, 1.0f, 1e-5f);
    
    // Sample 0: largest at index 3
    EXPECT_GT(h_output[3], h_output[2]);
    EXPECT_GT(h_output[2], h_output[1]);
    EXPECT_GT(h_output[1], h_output[0]);
    
    // Sample 1: largest at index 4 (first element of second row)
    EXPECT_GT(h_output[4], h_output[5]);
    EXPECT_GT(h_output[5], h_output[6]);
    EXPECT_GT(h_output[6], h_output[7]);
    
    cudaFree(d_input);
    cudaFree(d_output);
}

TEST_F(ActivationsTest, SoftmaxNumericalStability) {
    // Test with large values that could cause overflow without max subtraction
    std::vector<float> h_input = {1000.0f, 1001.0f, 1002.0f};
    std::vector<float> h_output(3);
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 3 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    
    softmaxForward(d_input, d_output, 1, 3);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 3 * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Check that outputs are valid (not NaN or Inf)
    for (int i = 0; i < 3; i++) {
        EXPECT_FALSE(std::isnan(h_output[i])) << "NaN at index " << i;
        EXPECT_FALSE(std::isinf(h_output[i])) << "Inf at index " << i;
    }
    
    // Check sum
    float sum = h_output[0] + h_output[1] + h_output[2];
    EXPECT_NEAR(sum, 1.0f, 1e-5f);
    
    cudaFree(d_input);
    cudaFree(d_output);
}

TEST_F(ActivationsTest, SoftmaxUniform) {
    // Equal inputs should give equal outputs
    std::vector<float> h_input = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> h_output(4);
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 4 * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 4 * sizeof(float), cudaMemcpyHostToDevice));
    
    softmaxForward(d_input, d_output, 1, 4);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 4 * sizeof(float), cudaMemcpyDeviceToHost));
    
    // All outputs should be equal to 0.25
    for (int i = 0; i < 4; i++) {
        EXPECT_NEAR(h_output[i], 0.25f, 1e-5f);
    }
    
    cudaFree(d_input);
    cudaFree(d_output);
}
