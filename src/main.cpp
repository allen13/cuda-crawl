#include "cuda_crawl/kernels.cuh"
#include <iostream>
#include <vector>
#include <cmath>

int main() {
    std::cout << "CUDA Crawl - Development Environment Test\n";
    std::cout << "==========================================\n\n";

    // Check CUDA availability
    if (!cuda_crawl::checkCudaAvailable()) {
        std::cerr << "Error: No CUDA-capable device found!\n";
        return 1;
    }

    // Print device information
    cuda_crawl::printDeviceInfo();

    // Vector addition test
    const size_t N = 1000000;
    std::cout << "Running vector addition test with " << N << " elements...\n";

    std::vector<float> a(N), b(N), c(N);

    // Initialize input vectors
    for (size_t i = 0; i < N; i++) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i * 2);
    }

    // Perform vector addition on GPU
    cuda_crawl::vectorAdd(a.data(), b.data(), c.data(), N);

    // Verify results
    bool passed = true;
    for (size_t i = 0; i < N; i++) {
        float expected = a[i] + b[i];
        if (std::fabs(c[i] - expected) > 1e-5f) {
            std::cerr << "Mismatch at index " << i << ": expected " << expected 
                      << ", got " << c[i] << "\n";
            passed = false;
            break;
        }
    }

    if (passed) {
        std::cout << "Vector addition test PASSED!\n";
    } else {
        std::cout << "Vector addition test FAILED!\n";
        return 1;
    }

    std::cout << "\nCUDA development environment is working correctly!\n";
    return 0;
}
