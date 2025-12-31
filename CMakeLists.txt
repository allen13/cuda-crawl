cmake_minimum_required(VERSION 3.25)

# Project configuration
project(cuda_crawl
    VERSION 0.1.0
    LANGUAGES CXX CUDA
    DESCRIPTION "CUDA Neural Network for Quick, Draw! Doodle Classification"
)

# C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Include CUDA configuration
include(cmake/CUDAConfig.cmake)

# Output directories
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# =============================================================================
# Original library (sample kernels)
# =============================================================================
add_library(cuda_crawl_lib
    src/kernels/sample.cu
)

target_include_directories(cuda_crawl_lib PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(cuda_crawl_lib PUBLIC
    CUDA::cudart
)

set_target_properties(cuda_crawl_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# =============================================================================
# Neural Network Library
# =============================================================================
add_library(cuda_nn_lib
    # Kernel implementations
    src/kernels/matmul.cu
    src/kernels/activations.cu
    src/kernels/loss.cu
    src/kernels/optimizer.cu
    src/kernels/utils.cu

    # Neural network layers
    src/nn/tensor.cu
    src/nn/linear.cu
    src/nn/activation.cu
    src/nn/dropout.cu
    src/nn/network.cu

    # Data loading
    src/data/dataloader.cu
)

target_include_directories(cuda_nn_lib PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(cuda_nn_lib PUBLIC
    CUDA::cudart
    CUDA::curand
)

set_target_properties(cuda_nn_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# =============================================================================
# Executables
# =============================================================================

# Original demo executable
add_executable(cuda_crawl
    src/main.cpp
)
target_link_libraries(cuda_crawl PRIVATE cuda_crawl_lib)

# Training executable for doodle classifier
add_executable(train_doodles
    src/train_doodles.cpp
)
target_link_libraries(train_doodles PRIVATE
    cuda_nn_lib
    cuda_crawl_lib  # For printDeviceInfo, checkCudaAvailable
)

# =============================================================================
# Testing
# =============================================================================
option(BUILD_TESTS "Build unit tests" ON)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# =============================================================================
# Print configuration summary
# =============================================================================
message(STATUS "")
message(STATUS "=== CUDA Neural Network Configuration ===")
message(STATUS "CUDA Version: ${CMAKE_CUDA_COMPILER_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "")
message(STATUS "Targets:")
message(STATUS "  - cuda_crawl_lib    : Original CUDA library")
message(STATUS "  - cuda_nn_lib       : Neural network library")
message(STATUS "  - cuda_crawl        : Demo executable")
message(STATUS "  - train_doodles     : Doodle classifier training")
message(STATUS "  - cuda_crawl_tests  : Unit tests")
message(STATUS "==========================================")
message(STATUS "")
