#include <sycl/sycl.hpp>
#include <vector>
#include <iostream>
#include <chrono>

// -----------------------------------------------------------------------------
// 간단한 GELU 근사 함수
//   y = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3 )))
// PyTorch, Transformer 논문 등에서 자주 쓰이는 근사식.
// -----------------------------------------------------------------------------
inline float gelu_approx(float x) {
    const float c1 = 0.79788456f;  // sqrt(2/pi)
    const float c2 = 0.044715f;
    float t = c1 * (x + c2 * x * x * x);
    float th = sycl::tanh(t);
    return 0.5f * x * (1.0f + th);
}

int main() {
    namespace sycl_ns = sycl;

    // -------------------------------------------------------------------------
    // 1) 디바이스/큐 선택
    //    - gpu_selector_v : 가능한 GPU 하나를 골라서 queue 생성
    //    - 이 queue를 통해 커널 제출, memcpy 등 모든 SYCL 작업 수행
    // -------------------------------------------------------------------------
    sycl_ns::queue q{ sycl_ns::gpu_selector_v };
    std::cout << "Using device: "
              << q.get_device().get_info<sycl_ns::info::device::name>()
              << std::endl;

    // -------------------------------------------------------------------------
    // 2) 텐서/모델 파라미터 설정 (CIFAR10 스케일과 비슷하게)
    //    - 입력 x: (B, C, H, W)
    //    - 각 (b,c,h,w)에 대해 3x3 패치를 뽑아서 MLP(9 -> hidden -> 1) 적용
    // -------------------------------------------------------------------------
    constexpr int B = 64;
    constexpr int C = 64;
    constexpr int H = 32;
    constexpr int W = 32;

    constexpr int ks         = 3;              // 3x3 local patch
    constexpr int patch_dim  = ks * ks;        // 9
    constexpr int hidden_dim = 16;             // MLP hidden 차원

    const size_t num_elems = static_cast<size_t>(B) * C * H * W;
    
    // -------------------------------------------------------------------------
    // 3) Host 메모리 준비
    //    - x_host: 입력 feature map
    //    - y_host: 출력 feature map (local MLP 결과)
    //    - w1, b1: 첫 번째 Linear (patch_dim -> hidden_dim)
    //    - w2, b2: 두 번째 Linear (hidden_dim -> 1)
    // -------------------------------------------------------------------------
    std::vector<float> x_host(num_elems);
    std::vector<float> y_host(num_elems);

    std::vector<float> w1_host(hidden_dim * patch_dim);
    std::vector<float> b1_host(hidden_dim);
    std::vector<float> w2_host(hidden_dim);
    std::vector<float> b2_host(1);

    // 입력/가중치 초기화 (여기서는 그냥 더미 값)
    for (size_t i = 0; i < num_elems; ++i) {
        // 대충 0~1 사이 값이 반복되도록
        x_host[i] = 0.01f * static_cast<float>(i % 100);
    }
    for (int j = 0; j < hidden_dim; ++j) {
        b1_host[j] = 0.0f;
        for (int i = 0; i < patch_dim; ++i) {
            w1_host[j * patch_dim + i] = 0.01f;  // 모든 weight를 0.01로
        }
    }
    b2_host[0] = 0.0f;
    for (int j = 0; j < hidden_dim; ++j) {
        w2_host[j] = 0.01f;
    }

    // -------------------------------------------------------------------------
    // 4) Device 메모리 할당
    //    - malloc_device: SYCL USM(통합 공유 메모리 개념) 기반 디바이스 메모리
    //    - x_dev, y_dev: 입력/출력 텐서
    // -------------------------------------------------------------------------
    float* x_dev = sycl_ns::malloc_device<float>(num_elems, q);
    float* y_dev = sycl_ns::malloc_device<float>(num_elems, q);

    float* w1_dev = sycl_ns::malloc_device<float>(hidden_dim * patch_dim, q);
    float* b1_dev = sycl_ns::malloc_device<float>(hidden_dim, q);
    float* w2_dev = sycl_ns::malloc_device<float>(hidden_dim, q);
    float* b2_dev = sycl_ns::malloc_device<float>(1, q);

    // Host → Device 복사 (H2D)
    q.memcpy(x_dev,  x_host.data(), num_elems * sizeof(float));
    q.memcpy(w1_dev, w1_host.data(), w1_host.size() * sizeof(float));
    q.memcpy(b1_dev, b1_host.data(), b1_host.size() * sizeof(float));
    q.memcpy(w2_dev, w2_host.data(), w2_host.size() * sizeof(float));
    q.memcpy(b2_dev, b2_host.data(), b2_host.size() * sizeof(float));
    q.wait();

    // -------------------------------------------------------------------------
    // 5) fused "unfold + local MLP" 커널 설정
    //
    //    index 매핑:
    //      - idx[0] = b (batch index)
    //      - idx[1] = c (channel index)
    //      - idx[2] = hw (H*W 공간 위치 통합 인덱스)
    //
    //    즉, 각 (b, c, h, w)에 대해:
    //      - 3x3 패치를 직접 global memory에서 읽고
    //      - patch_dim -> hidden_dim -> 1 MLP를 계산
    //      - 결과를 (B, C, H, W) 형태 y_dev에 저장
    // -------------------------------------------------------------------------
    sycl_ns::range<3> global_range(B, C, H * W);
    
    // -------------------------------------------------------------------------
    // 6) 워밍업: 한 번 먼저 실행해서 JIT, 캐시, 초기화 비용 제거
    // -------------------------------------------------------------------------
    q.submit([&](sycl_ns::handler& h) {
        h.parallel_for(global_range, [=](sycl_ns::id<3> idx) {
            int b  = idx[0];
            int c  = idx[1];
            int hw = idx[2];

            int h0 = hw / W;
            int w0 = hw % W;

            // (1) 3x3 patch 수집
            //     - 패딩은 zero padding으로 처리
            //     - patch[k] = 해당 위치의 입력 픽셀 값
            float patch[patch_dim];
            int pidx = 0;
            for (int dh = -1; dh <= 1; ++dh) {
                int ih = h0 + dh;
                for (int dw = -1; dw <= 1; ++dw) {
                    int iw = w0 + dw;
                    float v = 0.0f;
                    // 이미지 범위를 벗어나면 0 처리 (padding)
                    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                        size_t offset =
                            ((size_t)b * C + c) * H * W +
                            (size_t)ih * W + iw;
                        v = x_dev[offset];
                    }
                    patch[pidx++] = v;
                }
            }

            // (2) MLP: patch_dim -> hidden_dim -> 1, GELU 삽입
            float hvec[hidden_dim];
            for (int j = 0; j < hidden_dim; ++j) {
                float s = b1_dev[j];
                const float* w1_row = &w1_dev[j * patch_dim];
                for (int i = 0; i < patch_dim; ++i) {
                    s += w1_row[i] * patch[i];
                }
                hvec[j] = gelu_approx(s);
            }

            float y = b2_dev[0];
            for (int j = 0; j < hidden_dim; ++j) {
                y += w2_dev[j] * hvec[j];
            }

            // (3) 결과를 (B, C, H, W) 위치에 저장
            size_t out_off =
                ((size_t)b * C + c) * H * W +
                (size_t)h0 * W + w0;
            y_dev[out_off] = y;
        });
    }).wait();

    // -------------------------------------------------------------------------
    // 7) 성능 측정
    //    - chrono를 이용해서 반복 실행 평균 시간을 ms 단위로 계산
    //
    //    흐름:
    //      - t0 = now
    //      - 커널 iters번 실행
    //      - t1 = now
    //      - (t1 - t0) / iters → 평균 실행 시간(ms)
    // -------------------------------------------------------------------------
    const int iters = 10;

    q.wait();
    auto t0 = std::chrono::high_resolution_clock::now();

    for (int it = 0; it < iters; ++it) {
        q.submit([&](sycl_ns::handler& h) {
            h.parallel_for(global_range, [=](sycl_ns::id<3> idx) {
                int b  = idx[0];
                int c  = idx[1];
                int hw = idx[2];

                int h0 = hw / W;
                int w0 = hw % W;

                // (1) 3x3 patch 수집
                float patch[patch_dim];
                int pidx = 0;
                for (int dh = -1; dh <= 1; ++dh) {
                    int ih = h0 + dh;
                    for (int dw = -1; dw <= 1; ++dw) {
                        int iw = w0 + dw;
                        float v = 0.0f;
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                            size_t offset =
                                ((size_t)b * C + c) * H * W +
                                (size_t)ih * W + iw;
                            v = x_dev[offset];
                        }
                        patch[pidx++] = v;
                    }
                }

                // (2) local MLP (Linear + GELU + Linear)
                float hvec[hidden_dim];
                for (int j = 0; j < hidden_dim; ++j) {
                    float s = b1_dev[j];
                    const float* w1_row = &w1_dev[j * patch_dim];
                    for (int i = 0; i < patch_dim; ++i) {
                        s += w1_row[i] * patch[i];
                    }
                    hvec[j] = gelu_approx(s);
                }

                float y = b2_dev[0];
                for (int j = 0; j < hidden_dim; ++j) {
                    y += w2_dev[j] * hvec[j];
                }

                size_t out_off =
                    ((size_t)b * C + c) * H * W +
                    (size_t)h0 * W + w0;
                y_dev[out_off] = y;
            });
        });
    }

    q.wait();
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count()
                / iters;

    std::cout << "Fused local MLP (unfold+MLP) time: "
              << ms << " ms (avg per run)" << std::endl;

    // -------------------------------------------------------------------------
    // 8) 결과 일부 확인 (값이 잘 나오는지만 맛보기)
    // -------------------------------------------------------------------------
    q.memcpy(y_host.data(), y_dev, num_elems * sizeof(float)).wait();

    std::cout << "y[0] = " << y_host[0]
              << ", y[last] = " << y_host[num_elems - 1] << std::endl;

    // -------------------------------------------------------------------------
    // 9) 디바이스 메모리 해제
    // -------------------------------------------------------------------------
    sycl_ns::free(x_dev, q);
    sycl_ns::free(y_dev, q);
    sycl_ns::free(w1_dev, q);
    sycl_ns::free(b1_dev, q);
    sycl_ns::free(w2_dev, q);
    sycl_ns::free(b2_dev, q);

    return 0;
}