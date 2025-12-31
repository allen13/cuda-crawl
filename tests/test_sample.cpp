#include <gtest/gtest.h>
#include "cuda_crawl/kernels.cuh"
#include <vector>
#include <cmath>

class CudaCrawlTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!cuda_crawl::checkCudaAvailable()) {
            GTEST_SKIP() << "No CUDA device available";
        }
    }
};

TEST_F(CudaCrawlTest, CudaDeviceAvailable) {
    EXPECT_TRUE(cuda_crawl::checkCudaAvailable());
}

TEST_F(CudaCrawlTest, VectorAddSmall) {
    const size_t N = 10;
    std::vector<float> a(N), b(N), c(N);

    for (size_t i = 0; i < N; i++) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i * 2);
    }

    cuda_crawl::vectorAdd(a.data(), b.data(), c.data(), N);

    for (size_t i = 0; i < N; i++) {
        EXPECT_FLOAT_EQ(c[i], a[i] + b[i]) << "Mismatch at index " << i;
    }
}

TEST_F(CudaCrawlTest, VectorAddLarge) {
    const size_t N = 1000000;
    std::vector<float> a(N), b(N), c(N);

    for (size_t i = 0; i < N; i++) {
        a[i] = static_cast<float>(i % 1000);
        b[i] = static_cast<float>((i * 2) % 1000);
    }

    cuda_crawl::vectorAdd(a.data(), b.data(), c.data(), N);

    for (size_t i = 0; i < N; i++) {
        EXPECT_FLOAT_EQ(c[i], a[i] + b[i]) << "Mismatch at index " << i;
    }
}

TEST_F(CudaCrawlTest, VectorAddZeros) {
    const size_t N = 100;
    std::vector<float> a(N, 0.0f), b(N, 0.0f), c(N);

    cuda_crawl::vectorAdd(a.data(), b.data(), c.data(), N);

    for (size_t i = 0; i < N; i++) {
        EXPECT_FLOAT_EQ(c[i], 0.0f) << "Expected zero at index " << i;
    }
}

TEST_F(CudaCrawlTest, VectorAddNegative) {
    const size_t N = 100;
    std::vector<float> a(N), b(N), c(N);

    for (size_t i = 0; i < N; i++) {
        a[i] = static_cast<float>(i);
        b[i] = -static_cast<float>(i);
    }

    cuda_crawl::vectorAdd(a.data(), b.data(), c.data(), N);

    for (size_t i = 0; i < N; i++) {
        EXPECT_FLOAT_EQ(c[i], 0.0f) << "Expected zero at index " << i;
    }
}
