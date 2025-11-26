// 빌드 예시 (환경에 따라 라이브러리 옵션은 조정 필요):
//   icpx -fsycl -O2 FFN_onednn_graph.cpp -o FFN_onednn_graph -ldnnl
//
// 실행 예시:
//   export SYCL_DEVICE_FILTER=level_zero:gpu   // Intel GPU만 사용하고 싶을 때
//   ./FFN_onednn_graph
//
// 역할:
//   out = Dropout(GELU(hidden + bias)) + residual
//   같은 패턴을 oneDNN Graph로 fused partition으로 실행하고,
//   CPU에서 계산한 레퍼런스와 비교 + 성능(ms) 출력.

#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>

int main() {
    namespace sycl  = ::sycl;
    namespace dnnl  = ::dnnl;
    namespace graph = ::dnnl::graph;

    // ============================================
    // 1) 문제 크기 정의 + Dropout 설정
    // ============================================
    const int  B = 2048;          // (batch * sequence)
    const int  H = 4096;          // hidden size
    const size_t N = static_cast<size_t>(B) * H;

    const float dropout_p     = 0.2f;
    const float keep_prob     = 1.0f - dropout_p;
    const float dropout_scale = 1.0f / keep_prob;

    std::cout << "B = " << B << ", H = " << H
              << "  -> N = " << N << " elements\n";

    // ============================================
    // 2) 호스트 버퍼 준비
    // ============================================
    std::vector<float> h_hidden(N);
    std::vector<float> h_residual(N);
    std::vector<float> h_bias(H);
    std::vector<float> h_mask_scaled(N);
    std::vector<float> h_out_graph(N, 0.0f);
    std::vector<float> h_out_ref(N,   0.0f);

    // 간단한 패턴으로 초기화 (재현 가능)
    for (size_t i = 0; i < N; ++i) {
        h_hidden[i]   = static_cast<float>((int(i % 37) - 18) * 0.05f);
        h_residual[i] = static_cast<float>((int(i % 19) - 9)  * 0.03f);

        // dropout mask: 약 80% keep, 여기서 scale까지 곱해둠
        float m = (i % 5 == 0) ? 0.0f : 1.0f;
        h_mask_scaled[i] = m * dropout_scale;
    }
    for (int j = 0; j < H; ++j) {
        h_bias[j] = static_cast<float>((j % 11) - 5) * 0.02f;
    }

    // ============================================
    // 3) CPU 레퍼런스 계산
    //    out_ref = Dropout(GELU(hidden + bias)) + residual
    // ============================================
    const float sqrt_2_over_pi = 0.7978845608028654f;

    auto gelu_scalar = [&](float x) -> float {
        float x3    = x * x * x;
        float inner = sqrt_2_over_pi * (x + 0.044715f * x3);
        float t     = std::tanh(inner);
        return 0.5f * x * (1.0f + t);
    };

    {
        auto start = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N; ++i) {
            int h = static_cast<int>(i % H);

            float x   = h_hidden[i];
            float res = h_residual[i];
            float b   = h_bias[h];
            float m   = h_mask_scaled[i]; // 이미 dropout_scale 포함

            float z     = x + b;
            float a     = gelu_scalar(z);
            float after = a * m;
            float y     = after + res;

            h_out_ref[i] = y;
        }

        auto end = std::chrono::high_resolution_clock::now();
        double ms =
            std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "CPU reference time       : " << ms << " ms\n";
    }

    // ============================================
    // 4) SYCL 큐 + oneDNN 엔진/스트림 생성
    // ============================================
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;

    dnnl::engine eng = dnnl::sycl_interop::make_engine(
        q.get_device(), q.get_context());
    dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);

    // ============================================
    // 5) 디바이스 메모리 할당 (USM device)
    // ============================================
    float* d_hidden      = sycl::malloc_device<float>(N, q);
    float* d_residual    = sycl::malloc_device<float>(N, q);
    float* d_bias        = sycl::malloc_device<float>(H, q);
    float* d_mask_scaled = sycl::malloc_device<float>(N, q);
    float* d_out         = sycl::malloc_device<float>(N, q);

    q.memcpy(d_hidden,      h_hidden.data(),      N * sizeof(float));
    q.memcpy(d_residual,    h_residual.data(),    N * sizeof(float));
    q.memcpy(d_bias,        h_bias.data(),        H * sizeof(float));
    q.memcpy(d_mask_scaled, h_mask_scaled.data(), N * sizeof(float));
    q.wait();

    // ============================================
    // 6) oneDNN Graph 논리 텐서/연산 정의
    //
    //   hidden[B,H] + bias[H] -> t1[B,H]
    //   GELU(t1)              -> t2[B,H]
    //   t2 * mask_scaled      -> t3[B,H]
    //   t3 + residual         -> out[B,H]
    // ============================================
    using data_type   = graph::logical_tensor::data_type;
    using layout_type = graph::logical_tensor::layout_type;
    using dims        = graph::logical_tensor::dims;  // std::vector<int64_t>

    dims shapeBH{ static_cast<int64_t>(B), static_cast<int64_t>(H) };
    dims shapeH { static_cast<int64_t>(H) };

    graph::logical_tensor lt_hidden(
        0, data_type::f32, shapeBH, layout_type::strided);
    graph::logical_tensor lt_bias(
        1, data_type::f32, shapeH,  layout_type::strided);
    graph::logical_tensor lt_residual(
        2, data_type::f32, shapeBH, layout_type::strided);
    graph::logical_tensor lt_mask_scaled(
        3, data_type::f32, shapeBH, layout_type::strided);

    graph::logical_tensor lt_t1(
        4, data_type::f32, shapeBH, layout_type::strided);
    graph::logical_tensor lt_t2(
        5, data_type::f32, shapeBH, layout_type::strided);
    graph::logical_tensor lt_t3(
        6, data_type::f32, shapeBH, layout_type::strided);
    graph::logical_tensor lt_out(
        7, data_type::f32, shapeBH, layout_type::strided);

    // op: add_bias (hidden + bias)
    graph::op add_bias_op(
        0, graph::op::kind::Add,
        {lt_hidden, lt_bias}, {lt_t1}, "add_bias");

    // op: GELU
    graph::op gelu_op(
        1, graph::op::kind::GELU,
        {lt_t1}, {lt_t2}, "gelu");
    // 필요하면 approx="tanh" 속성 설정 가능

    // op: mul_mask (dropout mask * scale)
    graph::op mul_mask_op(
        2, graph::op::kind::Multiply,
        {lt_t2, lt_mask_scaled}, {lt_t3}, "mul_mask");

    // op: add_residual
    graph::op add_residual_op(
        3, graph::op::kind::Add,
        {lt_t3, lt_residual}, {lt_out}, "add_residual");

    graph::graph g(dnnl::engine::kind::gpu);
    g.add_op(add_bias_op);
    g.add_op(gelu_op);
    g.add_op(mul_mask_op);
    g.add_op(add_residual_op);
    g.finalize();

    // ============================================
    // 7) 파티션 얻기 (fusion 정책)
    // ============================================
    auto partitions = g.get_partitions(graph::partition::policy::fusion);
    if (partitions.empty()) {
        std::cerr << "No partitions found (Graph backend not available?).\n";
        return 1;
    }

    graph::partition part;
    bool found = false;
    for (auto &p : partitions) {
        if (p.is_supported()) {
            part  = p;
            found = true;
            break;
        }
    }
    if (!found) {
        std::cerr << "No supported partition found.\n";
        return 1;
    }

    auto in_ports  = part.get_input_ports();
    auto out_ports = part.get_output_ports();

    std::vector<graph::logical_tensor> in_lts;
    std::vector<graph::logical_tensor> out_lts;
    in_lts.reserve(in_ports.size());
    out_lts.reserve(out_ports.size());

    for (auto &lt : in_ports)  in_lts.push_back(lt);
    for (auto &lt : out_ports) out_lts.push_back(lt);

    graph::compiled_partition cp = part.compile(in_lts, out_lts, eng);

    // ============================================
    // 8) 실행용 tensor 생성 (논리 텐서 ↔ 실제 포인터 매핑)
    // ============================================
    std::vector<graph::tensor> inputs;
    std::vector<graph::tensor> outputs;

    inputs.reserve(in_ports.size());
    outputs.reserve(out_ports.size());

    for (auto &lt : in_ports) {
        switch (lt.get_id()) {
            case 0: // hidden
                inputs.emplace_back(lt, eng, d_hidden);
                break;
            case 1: // bias
                inputs.emplace_back(lt, eng, d_bias);
                break;
            case 2: // residual
                inputs.emplace_back(lt, eng, d_residual);
                break;
            case 3: // mask_scaled
                inputs.emplace_back(lt, eng, d_mask_scaled);
                break;
            default:
                std::cerr << "Unexpected input logical tensor id: "
                          << lt.get_id() << "\n";
                return 1;
        }
    }

    for (auto &lt : out_ports) {
        if (lt.get_id() == 7) {
            outputs.emplace_back(lt, eng, d_out);
        } else {
            std::cerr << "Unexpected output logical tensor id: "
                      << lt.get_id() << "\n";
            return 1;
        }
    }

    // ============================================
    // 9) 워밍업 + 성능 측정
    // ============================================
    cp.execute(strm, inputs, outputs);
    strm.wait();

    auto start_g = std::chrono::high_resolution_clock::now();
    cp.execute(strm, inputs, outputs);
    strm.wait();
    auto end_g = std::chrono::high_resolution_clock::now();

    double ms_graph = std::chrono::duration<double, std::milli>(
        end_g - start_g).count();

    q.memcpy(h_out_graph.data(), d_out, N * sizeof(float)).wait();

    // ============================================
    // 10) CPU 레퍼런스와 결과 비교
    // ============================================
    double max_diff = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double diff = std::abs(
            static_cast<double>(h_out_ref[i]) -
            static_cast<double>(h_out_graph[i]));
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    std::cout << "Max |out_ref - out_graph| : " << max_diff << "\n";
    std::cout << "oneDNN Graph time        : " << ms_graph << " ms\n";

    // ============================================
    // 11) 디바이스 메모리 해제
    // ============================================
    sycl::free(d_hidden,      q);
    sycl::free(d_residual,    q);
    sycl::free(d_bias,        q);
    sycl::free(d_mask_scaled, q);
    sycl::free(d_out,         q);

    return 0;
}
