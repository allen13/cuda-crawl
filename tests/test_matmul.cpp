/**
 * @file test_matmul.cpp
 * @brief Unit tests for matrix multiplication kernels
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <random>

#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/kernels/matmul.cuh"

using namespace cuda_crawl;

class MatmulTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Check CUDA availability
        int device_count;
        cudaGetDeviceCount(&device_count);
        if (device_count == 0) {
            GTEST_SKIP() << "No CUDA device available";
        }
    }
    
    // CPU reference implementation for validation
    void cpuMatmul(const std::vector<float>& A, const std::vector<float>& B,
                   std::vector<float>& C, int M, int N, int K) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += A[i * K + k] * B[k * N + j];
                }
                C[i * N + j] = sum;
            }
        }
    }
    
    // CPU reference for A^T * B
    void cpuMatmulATB(const std::vector<float>& A, const std::vector<float>& B,
                      std::vector<float>& C, int M, int N, int K) {
        // A is [K x M], we compute A^T [M x K] * B [K x N] = C [M x N]
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += A[k * M + i] * B[k * N + j];  // A^T access
                }
                C[i * N + j] = sum;
            }
        }
    }
    
    // CPU reference for A * B^T
    void cpuMatmulABT(const std::vector<float>& A, const std::vector<float>& B,
                      std::vector<float>& C, int M, int N, int K) {
        // B is [N x K], we compute A [M x K] * B^T [K x N] = C [M x N]
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += A[i * K + k] * B[j * K + k];  // B^T access
                }
                C[i * N + j] = sum;
            }
        }
    }
    
    void compareResults(const std::vector<float>& expected,
                        const std::vector<float>& actual,
                        float tolerance = 1e-4f) {
        ASSERT_EQ(expected.size(), actual.size());
        for (size_t i = 0; i < expected.size(); i++) {
            EXPECT_NEAR(expected[i], actual[i], tolerance)
                << "Mismatch at index " << i;
        }
    }
};

TEST_F(MatmulTest, NaiveSmall) {
    const int M = 4, N = 4, K = 4;
    
    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N), h_C_ref(M * N);
    
    // Initialize with simple values
    for (int i = 0; i < M * K; i++) h_A[i] = static_cast<float>(i % 5);
    for (int i = 0; i < K * N; i++) h_B[i] = static_cast<float>(i % 3);
    
    // CPU reference
    cpuMatmul(h_A, h_B, h_C_ref, M, N, K);
    
    // GPU computation
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    matmul(d_A, d_B, d_C, M, N, K, false);  // Naive
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_C_ref, h_C);
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

TEST_F(MatmulTest, TiledSmall) {
    const int M = 4, N = 4, K = 4;
    
    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N), h_C_ref(M * N);
    
    for (int i = 0; i < M * K; i++) h_A[i] = static_cast<float>(i % 5);
    for (int i = 0; i < K * N; i++) h_B[i] = static_cast<float>(i % 3);
    
    cpuMatmul(h_A, h_B, h_C_ref, M, N, K);
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    matmul(d_A, d_B, d_C, M, N, K, true);  // Tiled
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_C_ref, h_C);
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

TEST_F(MatmulTest, TiledLarge) {
    const int M = 128, N = 64, K = 256;
    
    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N), h_C_ref(M * N);
    
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (int i = 0; i < M * K; i++) h_A[i] = dist(rng);
    for (int i = 0; i < K * N; i++) h_B[i] = dist(rng);
    
    cpuMatmul(h_A, h_B, h_C_ref, M, N, K);
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    matmul(d_A, d_B, d_C, M, N, K, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_C_ref, h_C, 1e-3f);  // Slightly larger tolerance for large matrices
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

TEST_F(MatmulTest, NonAlignedDimensions) {
    // Test with dimensions that don't align with tile size (16)
    const int M = 17, N = 23, K = 31;
    
    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N), h_C_ref(M * N);
    
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (int i = 0; i < M * K; i++) h_A[i] = dist(rng);
    for (int i = 0; i < K * N; i++) h_B[i] = dist(rng);
    
    cpuMatmul(h_A, h_B, h_C_ref, M, N, K);
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    matmul(d_A, d_B, d_C, M, N, K, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_C_ref, h_C);
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

TEST_F(MatmulTest, ATB) {
    const int M = 32, N = 64, K = 48;
    
    // A is [K x M], B is [K x N], C is [M x N]
    std::vector<float> h_A(K * M), h_B(K * N), h_C(M * N), h_C_ref(M * N);
    
    std::mt19937 rng(456);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (int i = 0; i < K * M; i++) h_A[i] = dist(rng);
    for (int i = 0; i < K * N; i++) h_B[i] = dist(rng);
    
    cpuMatmulATB(h_A, h_B, h_C_ref, M, N, K);
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, K * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), K * M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    matmulATB(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_C_ref, h_C, 1e-3f);
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

TEST_F(MatmulTest, ABT) {
    const int M = 32, N = 64, K = 48;
    
    // A is [M x K], B is [N x K], C is [M x N]
    std::vector<float> h_A(M * K), h_B(N * K), h_C(M * N), h_C_ref(M * N);
    
    std::mt19937 rng(789);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (int i = 0; i < M * K; i++) h_A[i] = dist(rng);
    for (int i = 0; i < N * K; i++) h_B[i] = dist(rng);
    
    cpuMatmulABT(h_A, h_B, h_C_ref, M, N, K);
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, N * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * K * sizeof(float), cudaMemcpyHostToDevice));
    
    matmulABT(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    compareResults(h_C_ref, h_C, 1e-3f);
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}
