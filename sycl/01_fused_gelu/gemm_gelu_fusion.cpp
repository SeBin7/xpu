#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>   // 시간 측정을 위한 헤더
#include <cmath>    // std::abs 등

int main() {
    namespace sycl = ::sycl;

    // ============================================================
    // 0) 행렬 크기 설정
    //    C[M, N] = A[M, K] * B[K, N]
    // ============================================================
    const int M = 1024;
    const int K = 1024;
    const int N = 1024;

    const size_t size_A = static_cast<size_t>(M) * K;
    const size_t size_B = static_cast<size_t>(K) * N;
    const size_t size_C = static_cast<size_t>(M) * N;

    // ------------------------------------------------------------
    // 1) 호스트(CPU) 쪽 버퍼
    //    - hA, hB : 입력 행렬
    //    - hC_separate : 분리 버전 (matmul + GELU 두 번에 나눠서)
    //    - hC_fused    : 퓨전 버전 (matmul + GELU 한 번에)
    // ------------------------------------------------------------
    std::vector<float> hA(size_A);
    std::vector<float> hB(size_B);
    std::vector<float> hC_separate(size_C, 0.0f);
    std::vector<float> hC_fused(size_C, 0.0f);

    // 간단한 패턴으로 초기화 (완전 랜덤 말고, 재현 가능한 값)
    for (size_t i = 0; i < size_A; ++i) {
        hA[i] = static_cast<float>((i % 13) - 6) * 0.1f;
    }
    for (size_t i = 0; i < size_B; ++i) {
        hB[i] = static_cast<float>((i % 17) - 8) * 0.1f;
    }

    // ------------------------------------------------------------
    // 2) SYCL 큐 생성 (GPU 선택)
    //    - gpu_selector_v : 사용 가능한 GPU 디바이스를 골라줌
    //    - queue q : 이 큐로 커널, memcpy 등을 제출
    // ------------------------------------------------------------
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;

    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    // ------------------------------------------------------------
    // 3) 디바이스 메모리 할당 (USM device)
    //    - dA, dB, dC_* : GPU 전용 메모리
    //    - 호스트에서는 직접 접근 불가, 커널에서만 사용 가능
    // ------------------------------------------------------------
    float* dA = sycl::malloc_device<float>(size_A, q);
    float* dB = sycl::malloc_device<float>(size_B, q);
    float* dC_separate = sycl::malloc_device<float>(size_C, q);
    float* dC_fused = sycl::malloc_device<float>(size_C, q);

    // ------------------------------------------------------------
    // 4) H2D 복사
    //    - hA, hB → dA, dB
    //    - 여기서는 시간 측정 대상이 아님 (연산 성능만 보고 싶어서)
    // ------------------------------------------------------------
    q.memcpy(dA, hA.data(), size_A * sizeof(float));
    q.memcpy(dB, hB.data(), size_B * sizeof(float));
    q.wait();

    // ============================================================
    // 5) 분리 버전: (1) matmul 커널 → (2) GELU 커널
    // ============================================================

    // -----------------------------
    // 5-0) 워밍업 (JIT/초기 오버헤드 제거용, 시간 측정 X)
    // -----------------------------
    q.parallel_for(
        sycl::range<2>(M, N),
        [=](sycl::id<2> idx) {
            int i = idx[0];
            int j = idx[1];
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += dA[i * K + k] * dB[k * N + j];
            }
            dC_separate[i * N + j] = sum;
        }
    );
    q.parallel_for(
        sycl::range<2>(M, N),
        [=](sycl::id<2> idx) {
            int i = idx[0];
            int j = idx[1];
            size_t index = static_cast<size_t>(i) * N + j;
            float x = dC_separate[index];

            // GELU 근사식:
            // 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 x^3)))
            const float sqrt_2_over_pi = 0.7978845608028654f;
            float x3 = x * x * x;
            float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
            float t = sycl::tanh(inner);
            float y = 0.5f * x * (1.0f + t);

            dC_separate[index] = y;
        }
    );
    q.wait();

    // -----------------------------
    // 5-1) chrono로 시간 측정 시작
    //
    // std::chrono::high_resolution_clock::now():
    //   - "지금 시각"을 고해상도 타임스탬프로 반환
    //   - 나중에 end - start 해서 경과 시간을 구함
    // -----------------------------
    auto start_sep = std::chrono::high_resolution_clock::now();

    // (1) matmul 커널: C = A * B
    q.parallel_for(
        sycl::range<2>(M, N),
        [=](sycl::id<2> idx) {
            int i = idx[0];
            int j = idx[1];
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += dA[i * K + k] * dB[k * N + j];
            }
            dC_separate[i * N + j] = sum;
        }
    );

    // (2) GELU 커널: C = GELU(C)
    q.parallel_for(
        sycl::range<2>(M, N),
        [=](sycl::id<2> idx) {
            int i = idx[0];
            int j = idx[1];
            size_t index = static_cast<size_t>(i) * N + j;
            float x = dC_separate[index];

            const float sqrt_2_over_pi = 0.7978845608028654f;
            float x3 = x * x * x;
            float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
            float t = sycl::tanh(inner);
            float y = 0.5f * x * (1.0f + t);

            dC_separate[index] = y;
        }
    );
    q.wait();  // 두 커널이 모두 끝날 때까지 대기

    // -----------------------------
    // 5-2) chrono로 시간 측정 종료 + ms 단위로 변환
    //
    // end - start : duration (시간 차이)
    // duration<double, milli> : "몇 ms(ms 단위)"로 캐스팅
    // .count() : double 값으로 꺼내기
    // -----------------------------
    auto end_sep = std::chrono::high_resolution_clock::now();
    double ms_sep = std::chrono::duration<double, std::milli>(end_sep - start_sep).count();

    // 결과를 호스트로 복사 (검증용)
    q.memcpy(hC_separate.data(), dC_separate, size_C * sizeof(float)).wait();

    // ============================================================
    // 6) 퓨전 버전: matmul + GELU 한 번에
    // ============================================================

    // -----------------------------
    // 6-0) 워밍업 (JIT/초기 오버헤드 제거용)
    // -----------------------------
    q.parallel_for(
        sycl::range<2>(M, N),
        [=](sycl::id<2> idx) {
            int i = idx[0];
            int j = idx[1];

            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += dA[i * K + k] * dB[k * N + j];
            }

            const float sqrt_2_over_pi = 0.7978845608028654f;
            float x = sum;
            float x3 = x * x * x;
            float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
            float t = sycl::tanh(inner);
            float y = 0.5f * x * (1.0f + t);

            dC_fused[i * N + j] = y;
        }
    );
    q.wait();

    // -----------------------------
    // 6-1) 퓨전 커널 시간 측정 시작
    // -----------------------------
    auto start_fused = std::chrono::high_resolution_clock::now();

    // matmul + GELU 를 한 커널 안에서 처리
    q.parallel_for(
        sycl::range<2>(M, N),
        [=](sycl::id<2> idx) {
            int i = idx[0];
            int j = idx[1];

            // (1) matmul 부분
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += dA[i * K + k] * dB[k * N + j];
            }

            // (2) 바로 GELU 적용 (중간 결과를 VRAM에 안 찍고 레지스터에서 처리)
            const float sqrt_2_over_pi = 0.7978845608028654f;
            float x = sum;
            float x3 = x * x * x;
            float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
            float t = sycl::tanh(inner);
            float y = 0.5f * x * (1.0f + t);

            // 최종 결과만 VRAM(dC_fused)에 기록
            dC_fused[i * N + j] = y;
        }
    );
    q.wait();

    // -----------------------------
    // 6-2) 시간 측정 종료 + ms 변환
    // -----------------------------
    auto end_fused = std::chrono::high_resolution_clock::now();
    double ms_fused = std::chrono::duration<double, std::milli>(end_fused - start_fused).count();

    // 결과를 호스트로 복사
    q.memcpy(hC_fused.data(), dC_fused, size_C * sizeof(float)).wait();

    // ============================================================
    // 7) 결과 비교 + 시간 출력
    // ============================================================
    double max_diff = 0.0;
    for (size_t i = 0; i < size_C; ++i) {
        double diff = std::abs(static_cast<double>(hC_separate[i]) -
                               static_cast<double>(hC_fused[i]));
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    std::cout << "Max |C_separate - C_fused| = " << max_diff << std::endl;
    std::cout << "Separate (matmul + GELU): " << ms_sep   << " ms" << std::endl;
    std::cout << "Fused matmul+GELU      : " << ms_fused << " ms" << std::endl;

    // ------------------------------------------------------------
    // 8) 디바이스 메모리 해제
    // ------------------------------------------------------------
    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC_separate, q);
    sycl::free(dC_fused, q);

    return 0;
}
