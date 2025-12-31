# Google Test integration
include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)

# Prevent overriding the parent project's compiler/linker settings on Windows
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

# Include Google Test's CMake functions
include(GoogleTest)

# =============================================================================
# Original tests (sample kernels)
# =============================================================================
add_executable(cuda_crawl_tests
    test_sample.cpp
)

target_link_libraries(cuda_crawl_tests PRIVATE
    cuda_crawl_lib
    GTest::gtest_main
)

# Use add_test instead of gtest_discover_tests to avoid CMake re-run loop
add_test(NAME cuda_crawl_tests COMMAND cuda_crawl_tests)

# =============================================================================
# Neural Network tests
# =============================================================================
add_executable(cuda_nn_tests
    test_matmul.cpp
    test_activations.cpp
)

target_link_libraries(cuda_nn_tests PRIVATE
    cuda_nn_lib
    cuda_crawl_lib
    GTest::gtest_main
)

# Use add_test instead of gtest_discover_tests to avoid CMake re-run loop
add_test(NAME cuda_nn_tests COMMAND cuda_nn_tests)
