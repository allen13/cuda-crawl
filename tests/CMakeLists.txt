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

# Test executable
add_executable(cuda_crawl_tests
    test_sample.cpp
)

target_link_libraries(cuda_crawl_tests PRIVATE
    cuda_crawl_lib
    GTest::gtest_main
)

# Include Google Test's CMake functions
include(GoogleTest)
gtest_discover_tests(cuda_crawl_tests)
