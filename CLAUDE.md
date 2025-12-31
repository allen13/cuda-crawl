# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build Commands

On Windows, use the provided PowerShell scripts which set up the VS and CUDA environment:

```powershell
.\configure.ps1                       # Configure CMake with Ninja
.\build.ps1                           # Build the project
.\build\bin\cuda_crawl.exe            # Run main executable
.\build\bin\train_doodles.exe         # Train the doodle classifier
.\build\bin\cuda_crawl_tests.exe      # Run sample kernel tests
.\build\bin\cuda_nn_tests.exe         # Run neural network tests
```

Or using CMake directly (requires CUDA_PATH and VS environment):

```bash
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

**Important**: Always use `.\build.ps1` for building, not `cmake --build` directly from bash. The PowerShell script sets up the Visual Studio environment needed for CUDA compilation.

## Dataset

Download the Quick, Draw! dataset before training:

```powershell
python scripts/download_quickdraw.py  # Downloads ~1.5GB, creates ~90MB binary files
```

This creates `data/quickdraw/{train,val,test}/data.bin` with 120,000 doodle samples across 10 categories.

## Architecture

This is a CUDA C++ neural network implementation using CMake with Ninja generator and Google Test.

**Build targets:**
- `cuda_crawl_lib` - Static library with sample CUDA kernels
- `cuda_nn_lib` - Neural network library (kernels + layers + data loading)
- `cuda_crawl` - Demo executable
- `train_doodles` - Main training executable for doodle classifier
- `cuda_crawl_tests` - Sample kernel tests
- `cuda_nn_tests` - Neural network tests (matmul, activations)

**Project structure:**
```
src/
  kernels/          # CUDA kernel implementations
    matmul.cu       # Matrix multiplication (naive, tiled, transposed)
    activations.cu  # ReLU, Softmax
    loss.cu         # Cross-entropy loss
    optimizer.cu    # SGD with momentum, Adam
    utils.cu        # Bias add, dropout, initialization, argmax
  nn/               # Neural network layers
    tensor.cu       # GPU tensor with memory management
    linear.cu       # Fully connected layer
    activation.cu   # ReLU, Softmax layers
    dropout.cu      # Dropout regularization
    network.cu      # Network container with save/load
  data/
    dataloader.cu   # Binary dataset loading
  train_doodles.cpp # Main training application
```

**Key patterns:**
- CUDA kernels are declared in `.cuh` headers with `__global__` functions
- Host wrapper functions handle memory allocation, kernel launch, and cleanup
- Use `CUDA_CHECK()` macro for all CUDA API calls
- All code is in the `cuda_crawl` namespace
- Layers implement `forward()`, `backward()`, and optionally `serialize()`/`deserialize()`

## GPU Architecture Targeting

Default builds for sm_75. Override with:

```bash
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES=86
```

## Lessons Learned & Best Practices

### Build System

1. **Always use PowerShell scripts for building** - The `build.ps1` script sets up the VS Developer Command Prompt environment which provides `cl.exe` in PATH. Running `cmake --build` directly from bash/MSYS2 will fail with "Cannot find compiler 'cl.exe' in PATH".

2. **Avoid `gtest_discover_tests()`** - This CMake function can cause infinite CMake re-run loops on Windows with Ninja. Use `add_test(NAME test_name COMMAND executable)` instead.

3. **Watch for timestamp issues** - If CMake keeps re-running in a loop, check for files with future timestamps using `ninja -d explain`. Fix with `touch <file>` to reset timestamps.

4. **Clean build on generator changes** - If switching generators (e.g., NMake to Ninja), delete the entire `build/` directory first.

### CUDA Development

5. **Tiled matrix multiplication** - Use shared memory tiles (16x16 works well) for significant speedup over naive implementation. Always include `__syncthreads()` after loading tiles.

6. **Numerically stable softmax** - Always subtract the max value before exponentiation: `exp(x - max(x))` to prevent overflow.

7. **Inverted dropout** - Scale by `1/(1-p)` during training so no scaling is needed at inference time.

8. **He initialization** - Use `N(0, sqrt(2/fan_in))` for ReLU networks to maintain variance through layers.

9. **Combined softmax-CE gradient** - The gradient of softmax + cross-entropy loss simplifies to `softmax_output - one_hot_label`, avoiding complex Jacobian computation.

### Serialization

10. **Layer serialization interface** - Add `serialize(std::ostream&)` and `deserialize(std::istream&)` virtual methods to the Layer base class. Default to no-op for layers without parameters.

11. **Verify architecture on load** - When loading a model, verify layer types and parameter counts match the current network architecture before deserializing weights.

12. **Reset momentum on load** - When loading weights, reset optimizer momentum/velocity tensors to zero.

### Testing

13. **CPU reference implementations** - For kernel tests, implement simple CPU versions to verify GPU results against known-correct values.

14. **Test edge cases** - Test non-aligned dimensions (not multiples of tile size) for matrix operations.
