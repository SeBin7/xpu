// src/cpp/local_mixer_sycl.cpp

#include <torch/extension.h>
#include <sycl/sycl.hpp>
#include <vector>
#include <cmath>

// ----------------------
// 작은 GELU 근사 함수
// ----------------------
inline float gelu_approx(float x) {
    const float kAlpha = 0.7978845608f;  // sqrt(2/pi)
    const float kGamma = 0.044715f;
    float x3   = x * x * x;
    float inner = kAlpha * (x + kGamma * x3);
    float th    = std::tanh(inner);
    return 0.5f * x * (1.0f + th);
}

// =====================================================
// 1) 나이브 fused 커널: 지금까지 쓰던 버전 (참고용 / fallback)
// =====================================================
static void fused_local_mixer_naive(
    sycl::queue& q,
    const float* x_ptr,
    const float* w1_ptr,
    const float* b1_ptr,
    const float* w2_ptr,
    const float* b2_ptr,
    float* out_ptr,
    int64_t B, int64_t C, int64_t H, int64_t W,
    int64_t hidden_dim, int64_t patch_dim
) {
    const int64_t Nsites = B * C * H * W;

    q.submit([&](sycl::handler& h) {
        const int64_t B_ = B;
        const int64_t C_ = C;
        const int64_t H_ = H;
        const int64_t W_ = W;
        const int64_t hidden_dim_ = hidden_dim;
        const int64_t patch_dim_  = patch_dim;

        h.parallel_for(
            sycl::range<1>(static_cast<size_t>(Nsites)),
            [=](sycl::id<1> idx) {
                int64_t linear = static_cast<int64_t>(idx[0]);

                // (b, c, h, w) 복원
                int64_t w = linear % W_;
                int64_t tmp = linear / W_;
                int64_t h = tmp % H_;
                tmp /= H_;
                int64_t c = tmp % C_;
                int64_t b = tmp / C_;

                // 1) 3x3 패치 모으기 (경계는 0 패딩)
                float patch[9];
                int pi = 0;
                for (int dh = -1; dh <= 1; ++dh) {
                    int64_t ih = h + dh;
                    bool valid_h = (ih >= 0 && ih < H_);
                    for (int dw = -1; dw <= 1; ++dw) {
                        int64_t iw = w + dw;
                        bool valid_w = (iw >= 0 && iw < W_);

                        if (valid_h && valid_w) {
                            // NCHW 연속 메모리 인덱싱
                            int64_t idx_x =
                                ((b * C_ + c) * H_ + ih) * W_ + iw;
                            patch[pi++] = x_ptr[idx_x];
                        } else {
                            patch[pi++] = 0.0f;
                        }
                    }
                }

                // 2) 첫 번째 Linear: patch_dim -> hidden_dim
                //    hidden[j] = GELU( b1[j] + sum_k patch[k]*w1[j,k] )
                constexpr int MAX_HIDDEN = 64;
                float hidden[MAX_HIDDEN];

                if (hidden_dim_ <= MAX_HIDDEN) {
                    for (int64_t j = 0; j < hidden_dim_; ++j) {
                        float acc = b1_ptr[j];
                        int64_t w1_row_offset = j * patch_dim_;
                        for (int64_t k = 0; k < patch_dim_; ++k) {
                            acc += patch[k] * w1_ptr[w1_row_offset + k];
                        }
                        hidden[j] = gelu_approx(acc);
                    }

                    // 3) 두 번째 Linear: hidden_dim -> 1
                    //    out_val = b2 + sum_j hidden[j] * w2[0,j]
                    float out_val = b2_ptr[0];
                    for (int64_t j = 0; j < hidden_dim_; ++j) {
                        // w2: (1, hidden_dim), row-major → w2[0,j]
                        out_val += hidden[j] * w2_ptr[j];
                    }

                    // 4) 결과 저장
                    out_ptr[linear] = out_val;
                } else {
                    // hidden_dim 이 MAX_HIDDEN 보다 큰 경우는 아직 미지원
                    out_ptr[linear] = 0.0f;
                }
            }
        );
    });

    q.wait();
}

// =====================================================
// 2) 타일링 + local memory 사용 fused 커널
//    - (b, c) 평면별로 타일 단위로 로드해서 패치 연산 공유
// =====================================================
static void fused_local_mixer_tiled(
    sycl::queue& q,
    const float* x_ptr,
    const float* w1_ptr,
    const float* b1_ptr,
    const float* w2_ptr,
    const float* b2_ptr,
    float* out_ptr,
    int64_t B, int64_t C, int64_t H, int64_t W,
    int64_t hidden_dim, int64_t patch_dim
) {
    const int64_t planes = B * C;  // (b, c) 평면 수

    // 타일 크기 (로컬 메모리에서 공유할 블록 크기)
    constexpr int TILE_H = 8;
    constexpr int TILE_W = 8;
    constexpr int K = 3;
    constexpr int R = K / 2;

    // H, W 를 타일 크기 배수로 ceil
    const int64_t tilesH = (H + TILE_H - 1) / TILE_H;
    const int64_t tilesW = (W + TILE_W - 1) / TILE_W;

    const size_t gH = static_cast<size_t>(tilesH * TILE_H);
    const size_t gW = static_cast<size_t>(tilesW * TILE_W);

    sycl::range<3> global_range(
        static_cast<size_t>(planes),
        gH,
        gW
    );
    sycl::range<3> local_range(
        1,
        TILE_H,
        TILE_W
    );
    sycl::nd_range<3> nd_range(global_range, local_range);

    q.submit([&](sycl::handler& h) {
        const int64_t B_ = B;
        const int64_t C_ = C;
        const int64_t H_ = H;
        const int64_t W_ = W;
        const int64_t hidden_dim_ = hidden_dim;
        const int64_t patch_dim_  = patch_dim;

        // 타일 + halo 를 로컬 메모리에 저장
        sycl::local_accessor<float, 2> tile(
            sycl::range<2>(TILE_H + 2 * R, TILE_W + 2 * R),
            h
        );

        h.parallel_for(
            nd_range,
            [=](sycl::nd_item<3> it) {
                // 3D 인덱스:
                //  - group(0): plane = b*C + c
                //  - group(1), group(2): H,W 방향 타일 인덱스
                const int64_t plane = static_cast<int64_t>(it.get_group(0));
                const int64_t b = plane / C_;
                const int64_t c = plane % C_;

                const int64_t tileH0 =
                    static_cast<int64_t>(it.get_group(1)) * TILE_H;
                const int64_t tileW0 =
                    static_cast<int64_t>(it.get_group(2)) * TILE_W;

                const int64_t lH = static_cast<int64_t>(it.get_local_id(1));
                const int64_t lW = static_cast<int64_t>(it.get_local_id(2));

                const int64_t h_idx = tileH0 + lH;
                const int64_t w_idx = tileW0 + lW;

                // 1) cooperative load: (타일 + halo)를 로컬 메모리에 채움
                for (int dh = static_cast<int>(lH);
                     dh < TILE_H + 2 * R;
                     dh += TILE_H) {
                    for (int dw = static_cast<int>(lW);
                         dw < TILE_W + 2 * R;
                         dw += TILE_W) {
                        int gh = static_cast<int>(tileH0 + dh - R);
                        int gw = static_cast<int>(tileW0 + dw - R);

                        float v = 0.0f;
                        if (gh >= 0 && gh < static_cast<int>(H_) &&
                            gw >= 0 && gw < static_cast<int>(W_)) {
                            int64_t idx_x =
                                ((b * C_ + c) * H_ + gh) * W_ + gw;
                            v = x_ptr[idx_x];
                        }
                        tile[dh][dw] = v;
                    }
                }

                // 타일 전체 로딩이 끝날 때까지 동기화
                it.barrier(sycl::access::fence_space::local_space);

                // 범위 밖(패딩 영역)에 해당하는 쓰레드는 여기서 종료
                if (h_idx >= H_ || w_idx >= W_) {
                    return;
                }

                float patch[9];
                int pi = 0;

                // 2) 3x3 패치를 로컬 메모리에서 바로 읽음
                for (int dh = 0; dh < K; ++dh) {
                    for (int dw = 0; dw < K; ++dw) {
                        patch[pi++] = tile[lH + dh][lW + dw];
                    }
                }

                // 3) 첫 번째 Linear + GELU (patch_dim -> hidden_dim)
                constexpr int MAX_HIDDEN = 64;
                float hidden[MAX_HIDDEN];

                if (hidden_dim_ <= MAX_HIDDEN) {
                    for (int64_t j = 0; j < hidden_dim_; ++j) {
                        float acc = b1_ptr[j];
                        int64_t w1_row_offset = j * patch_dim_;
                        for (int64_t k = 0; k < patch_dim_; ++k) {
                            acc += patch[k] * w1_ptr[w1_row_offset + k];
                        }
                        hidden[j] = gelu_approx(acc);
                    }

                    // 4) 두 번째 Linear: hidden_dim -> 1
                    float out_val = b2_ptr[0];
                    for (int64_t j = 0; j < hidden_dim_; ++j) {
                        out_val += hidden[j] * w2_ptr[j];
                    }

                    // 5) (b,c,h_idx,w_idx) → linear index 로 결과 저장
                    int64_t linear =
                        ((b * C_ + c) * H_ + h_idx) * W_ + w_idx;
                    out_ptr[linear] = out_val;
                } else {
                    int64_t linear =
                        ((b * C_ + c) * H_ + h_idx) * W_ + w_idx;
                    out_ptr[linear] = 0.0f;
                }
            }
        );
    });

    q.wait();
}

// =====================================================
// 3) PyTorch 에서 호출되는 진입 함수
//    - 입력 텐서 검증
//    - 포인터 추출
//    - SYCL 큐 생성
//    - 타일링 커널 호출 (필요하면 나이브로 fallback 가능)
// =====================================================
torch::Tensor local_mixer_sycl_forward(
    torch::Tensor x,   // (B, C, H, W)
    torch::Tensor w1,  // (hidden_dim, patch_dim=9)
    torch::Tensor b1,  // (hidden_dim)
    torch::Tensor w2,  // (1, hidden_dim)
    torch::Tensor b2   // (1)
) {
    TORCH_CHECK(x.is_xpu(), "local_mixer_sycl_forward: x must be on XPU");
    TORCH_CHECK(w1.is_xpu() && b1.is_xpu() && w2.is_xpu() && b2.is_xpu(),
                "local_mixer_sycl_forward: all weights must be on XPU");

    TORCH_CHECK(x.dim() == 4, "x must be 4D (B, C, H, W)");

    TORCH_CHECK(w1.dim() == 2 && b1.dim() == 1,
                "w1/b1 must be Linear(patch_dim -> hidden_dim)");
    TORCH_CHECK(w2.dim() == 2 && b2.dim() == 1,
                "w2/b2 must be Linear(hidden_dim -> 1)");

    // shape 추출
    const int64_t B = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);

    const int64_t hidden_dim = w1.size(0);
    const int64_t patch_dim  = w1.size(1);

    TORCH_CHECK(patch_dim == 9,
                "local_mixer_sycl_forward: 현재 구현은 kernel_size=3 (patch_dim=9)에만 대응");

    // XPU 텐서들을 연속 메모리로 맞춰줌
    x  = x.contiguous();
    w1 = w1.contiguous();
    b1 = b1.contiguous();
    w2 = w2.contiguous();
    b2 = b2.contiguous();

    // 출력 텐서 (x와 동일 디바이스/shape)
    auto out = torch::empty_like(x);

    // 데이터 포인터 (XPU USM 포인터처럼 취급)
    float* x_ptr   = x.data_ptr<float>();
    float* w1_ptr  = w1.data_ptr<float>();
    float* b1_ptr  = b1.data_ptr<float>();
    float* w2_ptr  = w2.data_ptr<float>();
    float* b2_ptr  = b2.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    // -------------------------------------------------
    // SYCL 큐 생성
    //   - SYCL_DEVICE_FILTER=level_zero:gpu 설정해두면
    //     Arc XPU(내장/외장)에 자동 매핑됨
    // -------------------------------------------------
    sycl::queue q{ sycl::gpu_selector_v };

    // 여기서 naive / tiled를 스위치할 수 있음
    constexpr bool USE_TILED = true;

    if (USE_TILED) {
        fused_local_mixer_tiled(
            q, x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
            B, C, H, W, hidden_dim, patch_dim
        );
    } else {
        fused_local_mixer_naive(
            q, x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
            B, C, H, W, hidden_dim, patch_dim
        );
    }

    return out;
}

// PyTorch 확장 모듈 등록
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "local_mixer_sycl_forward",
        &local_mixer_sycl_forward,
        "SYCL fused local mixer on XPU (tiled + local memory)"
    );
}
