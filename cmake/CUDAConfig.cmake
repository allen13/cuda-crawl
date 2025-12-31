# CUDA Configuration for cuda-crawl project

# Find CUDA package
find_package(CUDAToolkit REQUIRED)

# Set CUDA architectures
# sm_50 - Maxwell (GTX 900 series)
# sm_60 - Pascal (GTX 1000 series)
# sm_70 - Volta (Tesla V100)
# sm_75 - Turing (RTX 2000 series)
# sm_80 - Ampere (RTX 3000 series, A100)
# sm_86 - Ampere (RTX 3000 series desktop)
# sm_89 - Ada Lovelace (RTX 4000 series)
# sm_90 - Hopper (H100)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "50;60;70;75;80;86;89;90")
endif()

# CUDA compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

# Debug flags
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g -G -O0")

# Release flags
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 --use_fast_math")

# RelWithDebInfo flags
set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO} -O2 -g -lineinfo")

# Enable separable compilation for the project
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Helper function to add CUDA executable with proper settings
function(add_cuda_executable target)
    add_executable(${target} ${ARGN})
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
endfunction()

# Helper function to add CUDA library with proper settings
function(add_cuda_library target)
    add_library(${target} ${ARGN})
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
endfunction()
