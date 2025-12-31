# CUDA Crawl

A CUDA development project template with CMake build system.

## Requirements

- CUDA Toolkit 13.1.0+
- CMake 3.25+
- Visual Studio 2022 with C++ workload (Windows)
- GCC/Clang (Linux)

## Building

### Configure

```bash
cmake -B build -S .
```

For specific build type:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
```

### Build

```bash
cmake --build build
```

Or for a specific configuration on Windows:

```bash
cmake --build build --config Release
```

### Run

```bash
./build/bin/cuda_crawl      # Linux
.\build\bin\Release\cuda_crawl.exe  # Windows
```

### Test

```bash
cd build
ctest --output-on-failure
```

## Project Structure

```
cuda-crawl/
├── CMakeLists.txt          # Main CMake configuration
├── cmake/
│   └── CUDAConfig.cmake    # CUDA-specific settings
├── src/
│   ├── main.cpp            # Application entry point
│   └── kernels/
│       └── sample.cu       # CUDA kernels
├── include/
│   └── cuda_crawl/
│       └── kernels.cuh     # Kernel declarations
├── tests/
│   ├── CMakeLists.txt      # Test configuration
│   └── test_sample.cpp     # Unit tests
├── .clang-format           # Code formatting rules
└── .gitignore              # Git ignore patterns
```

## GPU Architectures

The project is configured to build for multiple GPU architectures (sm_50 through sm_90). To target a specific architecture:

```bash
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES=86
```
