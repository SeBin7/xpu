#include <torch/extension.h>
#include <vector>
#include <cmath>

// =============================================================
// 1) 기존: 작은 MLP (patch_dim -> hidden_dim -> 1) 를 C++로 구현
//    - patches_flat : (N, patch_dim)
//    - w1, b1       : 1번째 Linear (hidden_dim, patch_dim), (hidden_dim)
//    - w2, b2       : 2번째 Linear (1, hidden_dim), (1)
//    - 반환 out     : (N, 1)
//    → 내부는 ATen linear + gelu 사용 (XPU/CPU 공통)
// =============================================================

torch::Tensor local_mlp_forward(
    torch::Tensor patches_flat,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor w2,
    torch::Tensor b2
) {
    TORCH_CHECK(patches_flat.dim() == 2, "patches_flat must be 2D (N, patch_dim)");
    TORCH_CHECK(w1.dim() == 2, "w1 must be 2D");
    TORCH_CHECK(w2.dim() == 2, "w2 must be 2D");

    // 1) 첫 번째 Linear: (N, patch_dim) -> (N, hidden_dim)
    auto h = at::linear(patches_flat, w1, b1);

    // 2) GELU 활성화
    h = at::gelu(h);

    // 3) 두 번째 Linear: (N, hidden_dim) -> (N, 1)
    auto out = at::linear(h, w2, b2);

    return out;
}

// =============================================================
// 2) 새로 추가: unfold + MLP 전체를 fused 하는 CPU 커널
//
//    입력:
//      x   : (B, C, H, W)  -- CPU float32 텐서
//      w1, b1 : 1번째 Linear (patch_dim -> hidden_dim)
//      w2, b2 : 2번째 Linear (hidden_dim -> 1)
//
//    동작:
//      각 위치 (b, c, h, w)마다 3x3 패치를 직접 모아서 patch[9] 구성
//        → patch_dim = 9 (kernel_size=3 고정 가정)
//      patch[9] -> hidden_dim -> 1 로 MLP 수행 (GELU 포함)
//      결과를 out[b, c, h, w] 에 바로 저장
//
//    특징:
//      - 중간 unfold 텐서, hidden 텐서(전체 크기) 없음
//      - SYCL 튜닝 예제(local_mixer_core.cpp)를 CPU로 옮긴 느낌
//      - 현재는 CPU 전용 (x.device() 가 CPU 아니면 에러)
// =============================================================

torch::Tensor local_mixer_fused_cpu(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor w2,
    torch::Tensor b2
) {
    TORCH_CHECK(x.device().is_cpu(), "local_mixer_fused_cpu: x must be on CPU");
    TORCH_CHECK(x.dim() == 4, "x must be 4D (B, C, H, W)");
    TORCH_CHECK(w1.dim() == 2 && b1.dim() == 1,
                "w1/b1 must be Linear(patch_dim -> hidden_dim)");
    TORCH_CHECK(w2.dim() == 2 && b2.dim() == 1,
                "w2/b2 must be Linear(hidden_dim -> 1)");

    const int64_t B = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);

    const int64_t patch_dim  = w1.size(1);  // 예: 9 (3x3)
    const int64_t hidden_dim = w1.size(0);  // 예: 16
    TORCH_CHECK(patch_dim == 9,
                "local_mixer_fused_cpu: 현재 구현은 kernel_size=3 (patch_dim=9)에만 대응");

    // float32 + 연속 메모리 보장
    x  = x.contiguous();
    w1 = w1.contiguous();
    b1 = b1.contiguous();
    w2 = w2.contiguous();
    b2 = b2.contiguous();

    // 출력 텐서: 입력과 같은 shape
    auto out = torch::empty_like(x);

    // accessor 준비 (4차원, 2차원 등)
    auto x_a   = x.accessor<float, 4>();   // (B, C, H, W)
    auto out_a = out.accessor<float, 4>(); // (B, C, H, W)

    auto w1_a = w1.accessor<float, 2>();   // (hidden_dim, patch_dim)
    auto b1_a = b1.accessor<float, 1>();   // (hidden_dim)
    auto w2_a = w2.accessor<float, 2>();   // (1, hidden_dim)
    auto b2_a = b2.accessor<float, 1>();   // (1)

    // GELU 근사 함수 (tanh 기반, SYCL 예제와 동일한 형태)
    auto gelu_approx = [](float x) -> float {
        const float kAlpha = 0.7978845608f;   // sqrt(2/pi)
        const float kGamma = 0.044715f;
        float x3   = x * x * x;
        float inner = kAlpha * (x + kGamma * x3);
        float th    = std::tanh(inner);
        return 0.5f * x * (1.0f + th);
    };

    // hidden 벡터: 각 위치에서 재사용 (힙 할당 1번만)
    std::vector<float> hidden(hidden_dim);

    // 메인 중첩 루프: (b, c, h, w)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {

                    // 1) 3x3 패치 구성 (경계는 0 패딩)
                    float patch[9];
                    int pi = 0;
                    for (int dh = -1; dh <= 1; ++dh) {
                        int64_t ih = h + dh;
                        bool valid_h = (ih >= 0 && ih < H);

                        for (int dw = -1; dw <= 1; ++dw) {
                            int64_t iw = w + dw;
                            bool valid_w = (iw >= 0 && iw < W);

                            if (valid_h && valid_w) {
                                patch[pi] = x_a[b][c][ih][iw];
                            } else {
                                patch[pi] = 0.0f; // zero padding
                            }
                            ++pi;
                        }
                    }

                    // 2) 첫 번째 Linear: patch_dim -> hidden_dim (+ GELU)
                    for (int64_t j = 0; j < hidden_dim; ++j) {
                        float acc = b1_a[j];
                        for (int64_t k = 0; k < patch_dim; ++k) {
                            acc += patch[k] * w1_a[j][k];
                        }
                        hidden[j] = gelu_approx(acc);
                    }

                    // 3) 두 번째 Linear: hidden_dim -> 1
                    float out_val = b2_a[0];
                    for (int64_t j = 0; j < hidden_dim; ++j) {
                        out_val += hidden[j] * w2_a[0][j];
                    }

                    // 4) 결과 저장
                    out_a[b][c][h][w] = out_val;
                }
            }
        }
    }

    return out;
}

// =============================================================
// 3) 파이썬에서 import 했을 때 노출할 함수들 등록
// =============================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "local_mlp_forward",
        &local_mlp_forward,
        "Local patch MLP forward (Linear -> GELU -> Linear)"
    );

    m.def(
        "local_mixer_fused_cpu",
        &local_mixer_fused_cpu,
        "Fused local mixer (unfold + 2-layer MLP) on CPU"
    );
}
