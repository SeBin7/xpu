#pragma once

#include <sycl/sycl.hpp>

// GEMM 설정 값
struct GemmConfig {
    int N;    // 행렬 한 변 크기
    int tile; // 타일 크기
};

// naive GEMM 커널
void gemm_naive(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// 글로벌 메모리만 사용하는 타일링 GEMM 커널
void gemm_tiled_global(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// SLM(local memory)을 사용하는 타일링 GEMM 커널
void gemm_tiled_slm(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// SLM + 레지스터 마이크로커널 버전 GEMM 커널
void gemm_tiled_slm_reg_microkernel(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// SLM + 레지스터 마이크로커널 + vec<float,4> 벡터화 버전
void gemm_tiled_slm_reg_vec4(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// 새로 추가할 K 블로킹 + 언롤 버전
void gemm_naive_kblocked_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

void gemm_tiled_slm_reg_kblocked_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

void gemm_tiled_slm_reg_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

void gemm_naive_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// SLM + 레지스터 마이크로커널 + 더블 버퍼링 버전
void gemm_tiled_slm_reg_double_buffer(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// SLM + 레지스터 마이크로커널 + 더블 버퍼링 + 언롤 버전
void gemm_tiled_slm_reg_double_buffer_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);

// 서브그룹 + SLM + 레지스터 마이크로커널 + 언롤 버전
void gemm_tiled_slm_reg_u_sg(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg);