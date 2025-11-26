#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>

int main() {
    namespace sycl = ::sycl;

    // ============================================================
    // 0) 벡터 크기 설정
    //    N = 2^23 ≈ 8.3M 원소
    //    - 너무 키우면 메모리 부족 위험, 너무 줄이면 성능 차이가 안 보임
    // ============================================================
    const size_t N = 1u << 23;

    // ------------------------------------------------------------
    // 1) 호스트(CPU) 버퍼
    //    - h_x     : 입력 벡터
    //    - h_mask  : 마스크 (0 또는 1)
    //    - h_y_sep : 분리 버전 결과
    //    - h_y_fus : 퓨전 버전 결과
    // ------------------------------------------------------------
    std::vector<float> h_x(N);
    std::vector<float> h_mask(N);
    std::vector<float> h_y_sep(N, 0.0f);
    std::vector<float> h_y_fus(N, 0.0f);

    // 간단한 패턴으로 초기화
    for (size_t i = 0; i < N; ++i) {
        h_x[i] = static_cast<float>((int(i % 31) - 15) * 0.1f); // -1.5 ~ 1.5 정도
        h_mask[i] = (i % 2 == 0) ? 1.0f : 0.0f;                 // 0 또는 1
    }

    // elementwise 연산에 사용할 상수들
    const float alpha = 1.1f;
    const float beta  = -0.3f;
    const float bias  = 0.5f;

    // ------------------------------------------------------------
    // 2) SYCL 큐 생성 (GPU 선택)
    // ------------------------------------------------------------
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;
    std::cout << "N = " << N << " elements\n";

    // ------------------------------------------------------------
    // 3) 디바이스 메모리 할당 (USM device)
    //    분리 버전은 중간 결과가 여러 단계라 버퍼가 더 필요함.
    // ------------------------------------------------------------
    float* d_x      = sycl::malloc_device<float>(N, q);
    float* d_mask   = sycl::malloc_device<float>(N, q);
    float* d_y_sep  = sycl::malloc_device<float>(N, q);
    float* d_y_fus  = sycl::malloc_device<float>(N, q);

    // 분리 버전 중간 버퍼 4개 (y1, y2, y3, y4)
    float* d_y1 = sycl::malloc_device<float>(N, q);
    float* d_y2 = sycl::malloc_device<float>(N, q);
    float* d_y3 = sycl::malloc_device<float>(N, q);
    float* d_y4 = sycl::malloc_device<float>(N, q);

    // ------------------------------------------------------------
    // 4) H2D 복사 (시간 측정 대상 X)
    // ------------------------------------------------------------
    q.memcpy(d_x,    h_x.data(),    N * sizeof(float));
    q.memcpy(d_mask, h_mask.data(), N * sizeof(float));
    q.wait();

    // ============================================================
    // 5) 분리 버전: 5개의 커널 체인
    //
    //    1) y1 = x * alpha
    //    2) y2 = y1 + beta
    //    3) y3 = tanh(y2)
    //    4) y4 = y3 * mask
    //    5) y_sep = y4 + bias
    //
    //    각 단계마다:
    //      - 입력 벡터 1번 read
    //      - 출력 벡터 1번 write
    //
    //    → 글로벌 메모리 전체를 최소 5번 왕복
    // ============================================================

    // -----------------------------
    // 5-0) 워밍업 (JIT/초기 오버헤드 제거용)
    // -----------------------------
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y1[i] = d_x[i] * alpha;
        }
    );
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y2[i] = d_y1[i] + beta;
        }
    );
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            float v = d_y2[i];
            d_y3[i] = sycl::tanh(v);
        }
    );
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y4[i] = d_y3[i] * d_mask[i];
        }
    );
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y_sep[i] = d_y4[i] + bias;
        }
    );
    q.wait();

    // -----------------------------
    // 5-1) chrono로 시간 측정 시작
    //
    // std::chrono::high_resolution_clock::now() 는
    //   "현재 시각"을 고해상도 타임스탬프로 리턴.
    // 나중에 end - start 해서 경과 시간을 구함.
    // -----------------------------
    auto start_sep = std::chrono::high_resolution_clock::now();

    // (1) y1 = x * alpha
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y1[i] = d_x[i] * alpha;
        }
    );
    // (2) y2 = y1 + beta
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y2[i] = d_y1[i] + beta;
        }
    );
    // (3) y3 = tanh(y2)
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            float v = d_y2[i];
            d_y3[i] = sycl::tanh(v);
        }
    );
    // (4) y4 = y3 * mask
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y4[i] = d_y3[i] * d_mask[i];
        }
    );
    // (5) y_sep = y4 + bias
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_y_sep[i] = d_y4[i] + bias;
        }
    );
    q.wait(); // 모든 커널 완료 대기

    // -----------------------------
    // 5-2) 시간 측정 종료 + ms 단위로 변환
    //
    // end - start     : duration (시간 차이)
    // duration<double, milli> : 밀리초 단위의 double 표현
    // .count()        : 실제 숫자 꺼내기
    // -----------------------------
    auto end_sep = std::chrono::high_resolution_clock::now();
    double ms_sep =
        std::chrono::duration<double, std::milli>(end_sep - start_sep).count();

    // 결과를 호스트로 복사 (검증용)
    q.memcpy(h_y_sep.data(), d_y_sep, N * sizeof(float)).wait();

    // ============================================================
    // 6) 퓨전 버전: 1개의 커널에서 전체 연산
    //
    //    y = ((tanh(x * alpha + beta)) * mask) + bias
    //
    //    - x 한 번 read
    //    - mask 한 번 read
    //    - y 한 번 write
    //
    //    → 글로벌 메모리 전체를 1번만 왕복
    // ============================================================

    // -----------------------------
    // 6-0) 워밍업
    // -----------------------------
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            float x = d_x[i];

            float y1 = x * alpha;
            float y2 = y1 + beta;
            float y3 = sycl::tanh(y2);
            float y4 = y3 * d_mask[i];
            float y  = y4 + bias;

            d_y_fus[i] = y;
        }
    );
    q.wait();

    // -----------------------------
    // 6-1) 퓨전 버전 시간 측정 시작
    // -----------------------------
    auto start_fus = std::chrono::high_resolution_clock::now();

    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            float x = d_x[i];

            // 모든 연산을 한 커널 안에서, 레지스터 수준에서 처리
            float y1 = x * alpha;
            float y2 = y1 + beta;
            float y3 = sycl::tanh(y2);
            float y4 = y3 * d_mask[i];
            float y  = y4 + bias;

            d_y_fus[i] = y; // 최종 결과만 글로벌 메모리에 기록
        }
    );
    q.wait();

    auto end_fus = std::chrono::high_resolution_clock::now();
    double ms_fus =
        std::chrono::duration<double, std::milli>(end_fus - start_fus).count();

    // 결과를 호스트로 복사
    q.memcpy(h_y_fus.data(), d_y_fus, N * sizeof(float)).wait();

    // ============================================================
    // 7) 결과 비교 + 시간 출력
    // ============================================================
    double max_diff = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double diff = std::abs(
            static_cast<double>(h_y_sep[i]) -
            static_cast<double>(h_y_fus[i])
        );
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    std::cout << "Max |y_sep - y_fus|      : " << max_diff << std::endl;
    std::cout << "Separate (5 kernels)    : " << ms_sep << " ms" << std::endl;
    std::cout << "Fused (1 kernel)        : " << ms_fus << " ms" << std::endl;

    // ============================================================
    // 8) 디바이스 메모리 해제
    // ============================================================
    sycl::free(d_x, q);
    sycl::free(d_mask, q);
    sycl::free(d_y_sep, q);
    sycl::free(d_y_fus, q);
    sycl::free(d_y1, q);
    sycl::free(d_y2, q);
    sycl::free(d_y3, q);
    sycl::free(d_y4, q);

    return 0;
}
