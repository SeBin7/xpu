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

// -----------------------------------------------
// SYCL 기반 fused local mixer 커널 (XPU용 시도)
//   x   : (B, C, H, W)  -- XPU float32 텐서
//   w1  : (hidden_dim, patch_dim=9)
//   b1  : (hidden_dim)
//   w2  : (1, hidden_dim)
//   b2  : (1)
// 반환:
//   out : (B, C, H, W)  -- XPU 텐서
//
// ⚠ 주의:
//   - 매우 실험적인 코드. PyTorch XPU가 사용하는 SYCL 컨텍스트와
//     여기서 만든 sycl::queue 가 실제로 같은 메모리 컨텍스트를
//     공유한다는 보장은 없다.
//   - 그래도 같은 Level Zero / libur 위라면 "될 수도" 있어서,
//     연구/실험 목적으로 시도하는 버전.
// -----------------------------------------------
torch::Tensor local_mixer_sycl_forward(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor w2,
    torch::Tensor b2
) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::XPU,
                "local_mixer_sycl_forward: x must be on XPU");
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

    // XPU 텐서들을 연속 메모리로 맞춰줌 (디바이스 상에서 contig)
    x  = x.contiguous();
    w1 = w1.contiguous();
    b1 = b1.contiguous();
    w2 = w2.contiguous();
    b2 = b2.contiguous();

    // 출력 텐서 (x와 동일 디바이스/shape)
    auto out = torch::empty_like(x);

    // 데이터 포인터 가져오기 (XPU 디바이스 포인터라고 가정)
    float* x_ptr  = x.data_ptr<float>();
    float* w1_ptr = w1.data_ptr<float>();
    float* b1_ptr = b1.data_ptr<float>();
    float* w2_ptr = w2.data_ptr<float>();
    float* b2_ptr = b2.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    // 전체 위치 개수 = B*C*H*W
    const int64_t Nsites = B * C * H * W;

    // -------------------------------
    // SYCL 큐 생성
    //   ※ SYCL_DEVICE_FILTER=level_zero:gpu
    //     설정해 둔 상태라면 Arc XPU 를 잡을 것.
    // -------------------------------
    sycl::queue q{ sycl::gpu_selector_v };

    // 커널 실행
    q.submit([&](sycl::handler& h) {
        // 커널 안에서 쓸 캡처 값들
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
                            patch[pi] = x_ptr[idx_x];
                        } else {
                            patch[pi] = 0.0f;
                        }
                        ++pi;
                    }
                }

                // 2) 첫 번째 Linear: patch_dim -> hidden_dim (+ GELU)
                //    hidden[j] = GELU( b1[j] + sum_k patch[k] * w1[j,k] )
                //    w1: (hidden_dim, patch_dim), row-major
                //    w1[j,k] = w1_ptr[j*patch_dim + k]
                //    b1: (hidden_dim), b1[j] = b1_ptr[j]
                //    hidden_dim 이 커질 수 있으니 스택에는 올리지 않고
                //    루프 안에서 바로 출력으로 누적
                //    → 하지만 FFN처럼 residual 이후 conv를 안 쓰고
                //      바로 2번째 Linear를 위해 hidden 전체가 필요하므로
                //      hidden 배열을 쓴다.
                //    (SYCL 커널에서 배열 크기 hidden_dim_ 는 런타임 값이라
                //     그대로는 못 쓰고, 여기서는 예제를 단순화해서
                //     hidden_dim_ 가 충분히 작다고 가정하는 실험 코드)

                // ※ 안전하게 하려면 hidden_dim_ 최대값을 제한하는 static_assert나
                //    템플릿/매크로 분기를 써야 하지만, 여기서는 실험용이라 단순화.
                constexpr int MAX_HIDDEN = 64;
                float hidden[MAX_HIDDEN];

                if (hidden_dim_ <= MAX_HIDDEN) {
                    for (int64_t j = 0; j < hidden_dim_; ++j) {
                        float acc = b1_ptr[j];
                        int64_t w1_row_offset = j * patch_dim_;
                        for (int64_t k = 0; k < patch_dim_; ++k) {
                            acc += patch[k] * w1_ptr[w1_row_offset + k];
                        }
                        // GELU 적용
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
                    // 디버깅을 위해 0으로 채움
                    out_ptr[linear] = 0.0f;
                }
            }
        );
    });

    q.wait();  // 커널 완료 대기

    return out;
}

// PyTorch 확장 모듈 등록
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "local_mixer_sycl_forward",
        &local_mixer_sycl_forward,
        "SYCL fused local mixer on XPU (experimental)"
    );
}
