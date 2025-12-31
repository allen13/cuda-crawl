#include "cuda_crawl/kernels/matmul.cuh"
#include "cuda_crawl/kernels.cuh"

namespace cuda_crawl {

// =============================================================================
// Naive Matrix Multiplication Kernel
// =============================================================================

__global__ void matmulNaiveKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// =============================================================================
// Tiled Matrix Multiplication with Shared Memory
// =============================================================================

__global__ void matmulTiledKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // Shared memory for tiles
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // Row and column of C element to compute
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    // Number of tiles to iterate over
    int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < numTiles; t++) {
        // Collaborative loading of tiles into shared memory
        int a_col = t * TILE_SIZE + tx;
        int b_row = t * TILE_SIZE + ty;
        
        // Load A tile (with boundary check)
        if (row < M && a_col < K) {
            As[ty][tx] = A[row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        // Load B tile (with boundary check)
        if (b_row < K && col < N) {
            Bs[ty][tx] = B[b_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        // Compute partial dot product for this tile
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    // Write result
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// =============================================================================
// A^T * B Kernel (for gradient computation: dW = X^T * dY)
// =============================================================================

__global__ void matmulATBKernel(
    const float* __restrict__ A,  // [K x M] accessed as A^T [M x K]
    const float* __restrict__ B,  // [K x N]
    float* __restrict__ C,        // [M x N]
    int M, int N, int K
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;  // Row in C (and column in A before transpose)
    int col = bx * TILE_SIZE + tx;  // Column in C (and B)
    
    float sum = 0.0f;
    
    int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < numTiles; t++) {
        // For A^T: element at (row, k) in A^T is at (k, row) in A
        int a_k = t * TILE_SIZE + tx;  // k index
        int b_k = t * TILE_SIZE + ty;  // k index
        
        // Load A^T tile: As[ty][tx] = A^T[row][a_k] = A[a_k][row]
        if (row < M && a_k < K) {
            As[ty][tx] = A[a_k * M + row];  // Transposed access
        } else {
            As[ty][tx] = 0.0f;
        }
        
        // Load B tile normally
        if (b_k < K && col < N) {
            Bs[ty][tx] = B[b_k * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// =============================================================================
// A * B^T Kernel (for gradient computation: dX = dY * W^T)
// =============================================================================

__global__ void matmulABTKernel(
    const float* __restrict__ A,  // [M x K]
    const float* __restrict__ B,  // [N x K] accessed as B^T [K x N]
    float* __restrict__ C,        // [M x N]
    int M, int N, int K
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;  // Row in A and C
    int col = bx * TILE_SIZE + tx;  // Column in C (row in B before transpose)
    
    float sum = 0.0f;
    
    int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < numTiles; t++) {
        int a_k = t * TILE_SIZE + tx;  // k index for A
        int b_k = t * TILE_SIZE + ty;  // k index for B
        
        // Load A tile normally
        if (row < M && a_k < K) {
            As[ty][tx] = A[row * K + a_k];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        // Load B^T tile: Bs[ty][tx] = B^T[b_k][col] = B[col][b_k]
        if (col < N && b_k < K) {
            Bs[ty][tx] = B[col * K + b_k];  // Transposed access
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// =============================================================================
// Host Wrapper Functions
// =============================================================================

void matmul(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    bool use_tiled
) {
    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );
    
    if (use_tiled) {
        matmulTiledKernel<<<gridDim, blockDim>>>(A, B, C, M, N, K);
    } else {
        matmulNaiveKernel<<<gridDim, blockDim>>>(A, B, C, M, N, K);
    }
    
    CUDA_CHECK(cudaGetLastError());
}

void matmulATB(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );
    
    matmulATBKernel<<<gridDim, blockDim>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void matmulABT(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );
    
    matmulABTKernel<<<gridDim, blockDim>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_crawl
