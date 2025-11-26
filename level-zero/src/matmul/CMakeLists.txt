cmake_minimum_required(VERSION 3.20)

project(xpu_matmul LANGUAGES CXX)

# C++ 표준 설정
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 컴파일러 안내 메시지 (선택)
if(NOT CMAKE_CXX_COMPILER)
    message(WARNING "CMAKE_CXX_COMPILER가 설정되지 않았습니다. cmake 호출 시 -DCMAKE_CXX_COMPILER=icpx 옵션을 주는 것을 추천합니다.")
endif()

# GEMM 커널 라이브러리
add_library(matmul_kernels
    gemm_kernels.cpp
)

target_include_directories(matmul_kernels
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# matmul_kernels 컴파일 옵션 (SYCL + 최적화)
target_compile_options(matmul_kernels
    PRIVATE
        -fsycl
        -O3
)

# 벤치마크 실행 파일
add_executable(sycl_slm_matmul
    matmul_bench.cpp
)

target_link_libraries(sycl_slm_matmul
    PRIVATE
        matmul_kernels
)

# 실행 파일 컴파일/링크 옵션에 SYCL 플래그 추가
target_compile_options(sycl_slm_matmul
    PRIVATE
        -fsycl
        -O3
)

target_link_options(sycl_slm_matmul
    PRIVATE
        -fsycl
)
