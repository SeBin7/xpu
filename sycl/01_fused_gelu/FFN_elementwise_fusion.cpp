#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>

int main() {
    namespace sycl = ::sycl;

    // ============================================================
    // 0) "실제" FFN 스타일 크기 설정
    //    hidden_out: [B, H]
    //    residual  : [B, H]
    //    bias      : [H]
    //    N = B * H 개의 hidden 원소
    // ============================================================
    const int B = 2048;   // (batch * sequence) 정도로 이해
    const int H = 4096;   // hidden size
    const size_t N = static_cast<size_t>(B) * H;

    // dropout 설정 (p=0.2 → keep_prob=0.8)
    const float dropout_p      = 0.2f;
    const float keep_prob      = 1.0f - dropout_p;
    const float dropout_scale  = 1.0f / keep_prob;  // 통상 1/(1-p)

    // ------------------------------------------------------------
    // 1) 호스트 버퍼
    //    - h_hidden   : GEMM(Wx+b) 결과라고 생각하면 됨
    //    - h_residual : residual 연결 (입력 x 같은 것)
    //    - h_bias     : hidden dimension별 bias
    //    - h_mask     : dropout mask (0 또는 1)
    //    - h_out_sep  : 분리 버전 결과
    //    - h_out_fus  : 퓨전 버전 결과
    // ------------------------------------------------------------
    std::vector<float> h_hidden(N);
    std::vector<float> h_residual(N);
    std::vector<float> h_bias(H);
    std::vector<float> h_mask(N);
    std::vector<float> h_out_sep(N, 0.0f);
    std::vector<float> h_out_fus(N, 0.0f);

    // 간단한 패턴으로 초기화 (실제론 GEMM 결과/난수겠지만, 여기선 재현성 위주)
    for (size_t i = 0; i < N; ++i) {
        h_hidden[i]   = static_cast<float>((int(i % 37) - 18) * 0.05f);  // 대략 -1 ~ 1 근처
        h_residual[i] = static_cast<float>((int(i % 19) - 9)  * 0.03f);
        // dropout mask: "실제로는 난수"지만 여기선 i%5 패턴으로 0/1 생성
        h_mask[i] = (i % 5 == 0) ? 0.0f : 1.0f; // 약 80% keep
    }
    for (int j = 0; j < H; ++j) {
        h_bias[j] = static_cast<float>((j % 11) - 5) * 0.02f;
    }

    // ------------------------------------------------------------
    // 2) SYCL 큐 (GPU)
    // ------------------------------------------------------------
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;
    std::cout << "B = " << B << ", H = " << H
              << "  → N = " << N << " elements\n";

    // ------------------------------------------------------------
    // 3) 디바이스 메모리 (USM device)
    //    FFN-style 체인용으로 "실제처럼" 버퍼 구성
    // ------------------------------------------------------------
    float* d_hidden   = sycl::malloc_device<float>(N, q);
    float* d_residual = sycl::malloc_device<float>(N, q);
    float* d_bias     = sycl::malloc_device<float>(H, q);
    float* d_mask     = sycl::malloc_device<float>(N, q);

    float* d_out_sep  = sycl::malloc_device<float>(N, q);
    float* d_out_fus  = sycl::malloc_device<float>(N, q);

    // 분리 버전 중간 버퍼: t1, t2, t3
    float* d_t1 = sycl::malloc_device<float>(N, q);
    float* d_t2 = sycl::malloc_device<float>(N, q);
    float* d_t3 = sycl::malloc_device<float>(N, q);

    // ------------------------------------------------------------
    // 4) H2D 복사
    // ------------------------------------------------------------
    q.memcpy(d_hidden,   h_hidden.data(),   N * sizeof(float));
    q.memcpy(d_residual, h_residual.data(), N * sizeof(float));
    q.memcpy(d_bias,     h_bias.data(),     H * sizeof(float));
    q.memcpy(d_mask,     h_mask.data(),     N * sizeof(float));
    q.wait();

    // ============================================================
    // 5) 분리 버전: 4개의 커널
    //
    //    (실제 Transformer FFN post-GEMM와 동일한 형태)
    //
    //    1) t1[i] = hidden[i] + bias[i % H]
    //    2) t2[i] = GELU(t1[i])
    //    3) t3[i] = t2[i] * mask[i] * dropout_scale
    //    4) out_sep[i] = t3[i] + residual[i]
    //
    //    각 kernel마다:
    //      - N 원소 read
    //      - N 원소 write
    //    → 글로벌 메모리 전체를 4번 왕복
    // ============================================================

    // GELU 상수
    const float sqrt_2_over_pi = 0.7978845608028654f;

    // -----------------------------
    // 5-0) 워밍업 (JIT / 초기 오버헤드 제거)
    // -----------------------------
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            int h = static_cast<int>(i % H); // hidden dimension index
            d_t1[i] = d_hidden[i] + d_bias[h];
        }
    );
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            float x = d_t1[i];
            float x3 = x * x * x;
            float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
            float t = sycl::tanh(inner);
            d_t2[i] = 0.5f * x * (1.0f + t); // GELU(x)
        }
    );
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_t3[i] = d_t2[i] * d_mask[i] * dropout_scale;
        }
    );
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_out_sep[i] = d_t3[i] + d_residual[i];
        }
    );
    q.wait();

    // -----------------------------
    // 5-1) 시간 측정 시작 (분리 버전)
    // -----------------------------
    auto start_sep = std::chrono::high_resolution_clock::now();

    // (1) hidden + bias
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            int h = static_cast<int>(i % H);
            d_t1[i] = d_hidden[i] + d_bias[h];
        }
    );

    // (2) GELU
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            float x = d_t1[i];
            float x3 = x * x * x;
            float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
            float t = sycl::tanh(inner);
            d_t2[i] = 0.5f * x * (1.0f + t);
        }
    );

    // (3) dropout (mask * scale)
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_t3[i] = d_t2[i] * d_mask[i] * dropout_scale;
        }
    );

    // (4) residual add
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_out_sep[i] = d_t3[i] + d_residual[i];
        }
    );
    q.wait();

    auto end_sep = std::chrono::high_resolution_clock::now();
    double ms_sep =
        std::chrono::duration<double, std::milli>(end_sep - start_sep).count();

    // 결과 복사
    q.memcpy(h_out_sep.data(), d_out_sep, N * sizeof(float)).wait();

    // ============================================================
    // 6) 퓨전 버전: 1개의 커널
    //
    //    y[i] = Dropout(GELU(hidden[i] + bias[i%H])) + residual[i]
    //
    //    - hidden[i], residual[i], mask[i], bias[h] 읽기
    //    - 레지스터에서 연산 다 하고
    //    - out_fus[i] 한 번 write
    //
    //    → 같은 계산이지만 글로벌 메모리 왕복은 1번
    // ============================================================

    // 워밍업
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            int h = static_cast<int>(i % H);

            float x   = d_hidden[i];
            float res = d_residual[i];
            float b   = d_bias[h];
            float m   = d_mask[i];

            float z = x + b;
            float z3 = z * z * z;
            float inner = sqrt_2_over_pi * (z + 0.044715f * z3);
            float t = sycl::tanh(inner);
            float a = 0.5f * z * (1.0f + t); // GELU(z)

            float d = a * m * dropout_scale;
            float y = d + res;

            d_out_fus[i] = y;
        }
    );
    q.wait();

    auto start_fus = std::chrono::high_resolution_clock::now();

    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            int h = static_cast<int>(i % H);

            float x   = d_hidden[i];
            float res = d_residual[i];
            float b   = d_bias[h];
            float m   = d_mask[i];

            float z = x + b;
            float z3 = z * z * z;
            float inner = sqrt_2_over_pi * (z + 0.044715f * z3);
            float t = sycl::tanh(inner);
            float a = 0.5f * z * (1.0f + t); // GELU(z)

            float d = a * m * dropout_scale;
            float y = d + res;

            d_out_fus[i] = y;
        }
    );
    q.wait();

    auto end_fus = std::chrono::high_resolution_clock::now();
    double ms_fus =
        std::chrono::duration<double, std::milli>(end_fus - start_fus).count();

    q.memcpy(h_out_fus.data(), d_out_fus, N * sizeof(float)).wait();

    // ============================================================
    // 7) 결과 비교 + 시간 출력
    // ============================================================
    double max_diff = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double diff = std::abs(
            static_cast<double>(h_out_sep[i]) -
            static_cast<double>(h_out_fus[i])
        );
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    std::cout << "Max |out_sep - out_fus| : " << max_diff << std::endl;
    std::cout << "Separate (4 kernels)   : " << ms_sep << " ms" << std::endl;
    std::cout << "Fused (1 kernel)       : " << ms_fus << " ms" << std::endl;

    // ============================================================
    // 8) 메모리 해제
    // ============================================================
    sycl::free(d_hidden,   q);
    sycl::free(d_residual, q);
    sycl::free(d_bias,     q);
    sycl::free(d_mask,     q);
    sycl::free(d_out_sep,  q);
    sycl::free(d_out_fus,  q);
    sycl::free(d_t1,       q);
    sycl::free(d_t2,       q);
    sycl::free(d_t3,       q);

    return 0;
}
