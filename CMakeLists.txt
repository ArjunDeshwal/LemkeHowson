cmake_minimum_required(VERSION 3.14)
project(LemkeHowsonSolver VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optimization flags for release
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -fsanitize=address -fno-omit-frame-pointer")

# Core library
add_library(lcp_core STATIC
    src/dense_matrix.cpp
    src/sparse_matrix.cpp
    src/tableau.cpp
    src/lemke_howson.cpp
    src/game.cpp
)
target_include_directories(lcp_core PUBLIC include)

# Main executable
add_executable(lcp_solver src/main.cpp)
target_link_libraries(lcp_solver PRIVATE lcp_core)

# Test executable
add_executable(test_solver tests/test_solver.cpp)
target_link_libraries(test_solver PRIVATE lcp_core)

# Benchmark executable
add_executable(bench_pivot benchmarks/bench_pivot.cpp)
target_link_libraries(bench_pivot PRIVATE lcp_core)
