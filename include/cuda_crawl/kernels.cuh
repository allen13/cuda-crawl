#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace cuda_crawl {

// Error checking macro
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t error = call;                                              \
        if (error != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(error));                                \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Vector addition kernel declaration
__global__ void vectorAddKernel(const float* a, const float* b, float* c, size_t n);

// Host wrapper for vector addition
void vectorAdd(const float* a, const float* b, float* c, size_t n);

// Device info utilities
void printDeviceInfo();
bool checkCudaAvailable();

} // namespace cuda_crawl
