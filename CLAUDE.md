# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build Commands

On Windows, use the provided PowerShell scripts which set up the VS and CUDA environment:

```powershell
.\configure.ps1                       # Configure CMake with Ninja
.\build.ps1                           # Build the project
.\build\bin\cuda_crawl.exe            # Run main executable
.\build\bin\cuda_crawl_tests.exe      # Run all tests
.\build\bin\cuda_crawl_tests.exe --gtest_filter=CudaCrawlTest.VectorAddSmall  # Run single test
```

Or using CMake directly (requires CUDA_PATH and VS environment):

```bash
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Architecture

This is a CUDA C++ project using CMake with Ninja generator and Google Test.

**Build targets:**
- `cuda_crawl_lib` - Static library containing CUDA kernels
- `cuda_crawl` - Main executable that links against the library
- `cuda_crawl_tests` - Google Test executable

**Key patterns:**
- CUDA kernels are declared in `.cuh` headers with `__global__` functions
- Host wrapper functions handle memory allocation, kernel launch, and cleanup
- Use `CUDA_CHECK()` macro for all CUDA API calls
- All code is in the `cuda_crawl` namespace

**CMake helpers in `cmake/CUDAConfig.cmake`:**
- `add_cuda_executable(target sources...)` - Creates executable with proper CUDA settings
- `add_cuda_library(target sources...)` - Creates library with proper CUDA settings

## GPU Architecture Targeting

Default builds for sm_50-sm_90. Override with:

```bash
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES=86
```
