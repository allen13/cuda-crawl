#pragma once

#include <cuda_runtime.h>

namespace cuda_crawl {

// Tile size for shared memory optimization
constexpr int TILE_SIZE = 16;

// =============================================================================
// Naive Matrix Multiplication
// =============================================================================

/**
 * @brief Naive matrix multiplication kernel: C = A * B
 * 
 * @param A Input matrix A [M x K] (row-major)
 * @param B Input matrix B [K x N] (row-major)
 * @param C Output matrix C [M x N] (row-major)
 * @param M Number of rows in A and C
 * @param N Number of columns in B and C
 * @param K Number of columns in A / rows in B
 */
__global__ void matmulNaiveKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
);

// =============================================================================
// Tiled Matrix Multiplication with Shared Memory
// =============================================================================

/**
 * @brief Tiled matrix multiplication kernel using shared memory: C = A * B
 * 
 * Uses TILE_SIZE x TILE_SIZE tiles loaded into shared memory to reduce
 * global memory accesses by a factor of TILE_SIZE.
 * 
 * @param A Input matrix A [M x K] (row-major)
 * @param B Input matrix B [K x N] (row-major)
 * @param C Output matrix C [M x N] (row-major)
 * @param M Number of rows in A and C
 * @param N Number of columns in B and C
 * @param K Number of columns in A / rows in B
 */
__global__ void matmulTiledKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
);

// =============================================================================
// Transposed Matrix Multiplications (for backpropagation)
// =============================================================================

/**
 * @brief Matrix multiplication with A transposed: C = A^T * B
 * 
 * @param A Input matrix A [K x M] accessed as A^T [M x K]
 * @param B Input matrix B [K x N]
 * @param C Output matrix C [M x N]
 * @param M Number of rows in output C
 * @param N Number of columns in output C
 * @param K Shared dimension
 */
__global__ void matmulATBKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
);

/**
 * @brief Matrix multiplication with B transposed: C = A * B^T
 * 
 * @param A Input matrix A [M x K]
 * @param B Input matrix B [N x K] accessed as B^T [K x N]
 * @param C Output matrix C [M x N]
 * @param M Number of rows in A and C
 * @param N Number of rows in B (columns after transpose)
 * @param K Number of columns in A and B
 */
__global__ void matmulABTKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
);

// =============================================================================
// Host Wrapper Functions
// =============================================================================

/**
 * @brief Perform matrix multiplication C = A * B on GPU
 * 
 * Automatically selects tiled kernel for better performance.
 * All pointers must be device pointers.
 * 
 * @param A Device pointer to matrix A [M x K]
 * @param B Device pointer to matrix B [K x N]
 * @param C Device pointer to output matrix C [M x N]
 * @param M Number of rows in A and C
 * @param N Number of columns in B and C
 * @param K Number of columns in A / rows in B
 * @param use_tiled If true, use tiled kernel (default: true)
 */
void matmul(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    bool use_tiled = true
);

/**
 * @brief Perform C = A^T * B on GPU
 */
void matmulATB(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
);

/**
 * @brief Perform C = A * B^T on GPU
 */
void matmulABT(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
);

}  // namespace cuda_crawl
