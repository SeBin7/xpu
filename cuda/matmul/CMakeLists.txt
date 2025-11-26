cmake_minimum_required(VERSION 3.20)
project(cuda_matmul LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 61)  # GTX 1060 (sm_61)

add_executable(matmul_bench matmul_bench.cu)

# Optional: more aggressive optimization
target_compile_options(matmul_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
