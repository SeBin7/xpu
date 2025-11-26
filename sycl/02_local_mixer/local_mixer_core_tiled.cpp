#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>

// ------------------------------------------------------------
// GELU 활성화 함수 (tanh 버전, CPU 스칼라용)
// ------------------------------------------------------------
inline float gelu_scalar(float x) {
    const float kAlpha = 0.7978845608028654f;   // sqrt(2/pi)
    const float kBeta  = 0.044715f;
    float x3    = x * x * x;
    float inner = kAlpha * (x + kBeta * x3);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// 간단 랜덤 초기화용
float frand() {
    return static_cast<float>(rand()) / static_cast<float>(RAND_MAX) - 0.5f;
}

// ------------------------------------------------------------
// 전역 파라미터 (CIFAR10 비슷한 크기)
// ------------------------------------------------------------
static constexpr int B = 64;
static constexpr int C = 64;
static constexpr int H = 32;
static constexpr int W = 32;

static constexpr int K  = 3;
static constexpr int R  = K / 2;
static constexpr int PATCH_DIM  = K * K;   // 9
static constexpr int HIDDEN_DIM = 32;

// ============================================================
// naive fused 커널: 각 (bc, h, w) 에 대해
//  - 3x3 패치: global 메모리에서 바로 9개 load
//  - MLP: patch_dim -> hidden_dim -> 1
// ============================================================
double run_naive_fused(
    sycl::queue& q,
    float* d_x,
    float* d_y,
    float* d_w1,
    float* d_b1,
    float* d_w2,
    float* d_b2,
    int iters = 10
) {
    sycl::range<3> global_range(B * C, H, W);
    sycl::range<3> local_range(1, 8, 8); // 대충 8x8 써줌

    auto t0 = std::chrono::high_resolution_clock::now();

    for (int it = 0; it < iters; ++it) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<3>(global_range, local_range),
                [=](sycl::nd_item<3> item) {
                    int bc    = item.get_global_id(0);
                    int h_idx = item.get_global_id(1);
                    int w_idx = item.get_global_id(2);

                    if (h_idx >= H || w_idx >= W) return;

                    // (1) 3x3 패치: global에서 바로 읽기 (zero padding)
                    float patch[PATCH_DIM];
                    int idx = 0;
                    for (int kh = -R; kh <= R; ++kh) {
                        int hh = h_idx + kh;
                        for (int kw = -R; kw <= R; ++kw) {
                            int ww = w_idx + kw;
                            float v = 0.0f;
                            if (hh >= 0 && hh < H && ww >= 0 && ww < W) {
                                size_t offset =
                                    ((size_t)bc * H + hh) * W + ww;
                                v = d_x[offset];
                            }
                            patch[idx++] = v;
                        }
                    }

                    // (2) 작은 MLP: 9 -> 32 -> 1
                    float out_val = 0.0f;

                    for (int j = 0; j < HIDDEN_DIM; ++j) {
                        float acc = d_b1[j];
                        int base = j * PATCH_DIM;
                        for (int p = 0; p < PATCH_DIM; ++p) {
                            acc += d_w1[base + p] * patch[p];
                        }
                        acc = gelu_scalar(acc);
                        out_val += d_w2[j] * acc;
                    }
                    out_val += d_b2[0];

                    size_t out_offset =
                        ((size_t)bc * H + h_idx) * W + w_idx;
                    d_y[out_offset] = out_val;
                }
            );
        });
    }

    q.wait();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count()
                / iters;

    return ms;
}

// ============================================================
// Tiled + local memory 버전 (템플릿으로 TILE_H, TILE_W 조합 바꿔가며 테스트)
//  - 한 워크그룹이 (TILE_H x TILE_W) 타일 하나 담당
//  - (타일 + halo)를 local memory에 올려두고 3x3 패치를 그 안에서 읽음
// ============================================================
template<int TILE_H, int TILE_W>
double run_tiled_fused(
    sycl::queue& q,
    float* d_x,
    float* d_y,
    float* d_w1,
    float* d_b1,
    float* d_w2,
    float* d_b2,
    int iters = 10
) {
    int tilesH = (H + TILE_H - 1) / TILE_H;
    int tilesW = (W + TILE_W - 1) / TILE_W;

    sycl::range<3> global_range(B * C,
                                tilesH * TILE_H,
                                tilesW * TILE_W);
    sycl::range<3> local_range(1, TILE_H, TILE_W);

    auto t0 = std::chrono::high_resolution_clock::now();

    for (int it = 0; it < iters; ++it) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 2> tile(
                sycl::range<2>(TILE_H + 2 * R,
                               TILE_W + 2 * R),
                h);

            h.parallel_for(
                sycl::nd_range<3>(global_range, local_range),
                [=](sycl::nd_item<3> item) {
                    int bc = item.get_group(0);

                    int group_h = item.get_group(1);
                    int group_w = item.get_group(2);

                    int lh = item.get_local_id(1);   // [0, TILE_H)
                    int lw = item.get_local_id(2);   // [0, TILE_W)

                    int tile_h_start = group_h * TILE_H;
                    int tile_w_start = group_w * TILE_W;

                    // (1) (타일 + halo)를 local memory에 복사
                    for (int dh = lh; dh < TILE_H + 2 * R; dh += TILE_H) {
                        for (int dw = lw; dw < TILE_W + 2 * R; dw += TILE_W) {
                            int gh = tile_h_start + dh - R;
                            int gw = tile_w_start + dw - R;

                            float v = 0.0f;
                            if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
                                size_t offset =
                                    ((size_t)bc * H + gh) * W + gw;
                                v = d_x[offset];
                            }
                            tile[dh][dw] = v;
                        }
                    }

                    // 워크그룹 내 모든 스레드가 tile을 채울 때까지 대기
                    item.barrier(sycl::access::fence_space::local_space);

                    // (2) 이 워크아이템이 담당하는 실제 출력 위치
                    int gh = tile_h_start + lh;
                    int gw = tile_w_start + lw;

                    if (gh < H && gw < W) {
                        // (3) 3x3 패치를 local tile에서 9개 읽기
                        float patch[PATCH_DIM];
                        int idx = 0;
                        for (int kh = 0; kh < K; ++kh) {
                            for (int kw = 0; kw < K; ++kw) {
                                patch[idx++] = tile[lh + kh][lw + kw];
                            }
                        }

                        // (4) MLP 수행: 9 -> 32 -> 1
                        float out_val = 0.0f;
                        for (int j = 0; j < HIDDEN_DIM; ++j) {
                            float acc = d_b1[j];
                            int base = j * PATCH_DIM;
                            for (int p = 0; p < PATCH_DIM; ++p) {
                                acc += d_w1[base + p] * patch[p];
                            }
                            acc = gelu_scalar(acc);
                            out_val += d_w2[j] * acc;
                        }
                        out_val += d_b2[0];

                        size_t out_offset =
                            ((size_t)bc * H + gh) * W + gw;
                        d_y[out_offset] = out_val;
                    }
                }
            );
        });
    }

    q.wait();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count()
                / iters;

    return ms;
}

// ============================================================
// 메인: naive + 여러 TILE 조합 시간 비교 + 정확도 검증
// ============================================================
int main() {
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;

    const size_t N_spatial = static_cast<size_t>(B) * C * H * W;

    // 호스트 메모리
    std::vector<float> h_x(N_spatial);
    std::vector<float> h_y_naive(N_spatial);
    std::vector<float> h_y_tiled(N_spatial);

    std::vector<float> h_w1(HIDDEN_DIM * PATCH_DIM);
    std::vector<float> h_b1(HIDDEN_DIM);
    std::vector<float> h_w2(HIDDEN_DIM);
    float h_b2 = 0.0f;

    srand(0);
    for (size_t i = 0; i < N_spatial; ++i) {
        h_x[i] = frand();
    }
    for (int j = 0; j < HIDDEN_DIM; ++j) {
        for (int p = 0; p < PATCH_DIM; ++p) {
            h_w1[j * PATCH_DIM + p] = frand() * 0.1f;
        }
        h_b1[j] = frand() * 0.1f;
        h_w2[j] = frand() * 0.1f;
    }
    h_b2 = frand() * 0.1f;

    // 디바이스 메모리
    float* d_x       = sycl::malloc_device<float>(N_spatial, q);
    float* d_y_naive = sycl::malloc_device<float>(N_spatial, q);
    float* d_y_tiled = sycl::malloc_device<float>(N_spatial, q);
    float* d_w1      = sycl::malloc_device<float>(HIDDEN_DIM * PATCH_DIM, q);
    float* d_b1      = sycl::malloc_device<float>(HIDDEN_DIM, q);
    float* d_w2      = sycl::malloc_device<float>(HIDDEN_DIM, q);
    float* d_b2      = sycl::malloc_device<float>(1, q);

    // H2D
    q.memcpy(d_x,  h_x.data(),  N_spatial * sizeof(float));
    q.memcpy(d_w1, h_w1.data(), HIDDEN_DIM * PATCH_DIM * sizeof(float));
    q.memcpy(d_b1, h_b1.data(), HIDDEN_DIM * sizeof(float));
    q.memcpy(d_w2, h_w2.data(), HIDDEN_DIM * sizeof(float));
    q.memcpy(d_b2, &h_b2,       sizeof(float));
    q.wait();

    // --------------------------------------------------------
    // 1) naive fused 시간 측정
    // --------------------------------------------------------
    double naive_ms = run_naive_fused(q, d_x, d_y_naive, d_w1, d_b1, d_w2, d_b2);
    std::cout << "Naive fused local MLP time           : "
              << naive_ms << " ms\n";

    // --------------------------------------------------------
    // 2) 여러 타일 조합 시간 측정
    // --------------------------------------------------------
    double t8x8_ms   = run_tiled_fused<8, 8>(q, d_x, d_y_tiled, d_w1, d_b1, d_w2, d_b2);
    double t16x16_ms = run_tiled_fused<16, 16>(q, d_x, d_y_tiled, d_w1, d_b1, d_w2, d_b2);
    double t32x8_ms  = run_tiled_fused<32, 8>(q, d_x, d_y_tiled, d_w1, d_b1, d_w2, d_b2);

    std::cout << "Tiled ( 8 x  8) fused local MLP time : " << t8x8_ms   << " ms\n";
    std::cout << "Tiled (16 x 16) fused local MLP time : " << t16x16_ms << " ms\n";
    std::cout << "Tiled (32 x  8) fused local MLP time : " << t32x8_ms  << " ms\n";

    // --------------------------------------------------------
    // 3) 정확도 확인: naive vs TILE(16x16) 결과 차이
    // --------------------------------------------------------
    q.memcpy(h_y_naive.data(), d_y_naive, N_spatial * sizeof(float)).wait();
    q.memcpy(h_y_tiled.data(), d_y_tiled, N_spatial * sizeof(float)).wait();

    double max_diff = 0.0;
    for (size_t i = 0; i < N_spatial; ++i) {
        double diff = std::abs(h_y_naive[i] - h_y_tiled[i]);
        if (diff > max_diff) max_diff = diff;
    }

    std::cout << "Max |naive - tiled(16x16 마지막)| = "
              << max_diff << std::endl;
    std::cout << "y_naive[0] = " << h_y_naive[0]
              << ", y_tiled[0] = " << h_y_tiled[0] << std::endl;

    // free
    sycl::free(d_x, q);
    sycl::free(d_y_naive, q);
    sycl::free(d_y_tiled, q);
    sycl::free(d_w1, q);
    sycl::free(d_b1, q);
    sycl::free(d_w2, q);
    sycl::free(d_b2, q);

    return 0;
}
