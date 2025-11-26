// 빌드 예시 (환경에 따라 다를 수 있음):
//   icpx -fsycl -O2 FFN_compare.cpp -o FFN_compare -ldnnl
//
// 실행 예시:
//   export SYCL_DEVICE_FILTER=level_zero:gpu
//   ./FFN_compare
//
// 역할:
//   out = Dropout(GELU(hidden + bias)) + residual
//   같은 패턴을
//     1) CPU 루프
//     2) 커스텀 SYCL fused 커널
//     3) oneDNN Graph fused partition
//   세 가지 방식으로 돌려서
//   - 각자 시간(ms)
//   - CPU ref와의 최대 오차
//   를 출력한다.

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

    using Clock = std::chrono::high_resolution_clock;

    // ============================================
    // 1) 문제 크기 + Dropout 설정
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
    std::vector<float> h_out_ref(N,    0.0f);
    std::vector<float> h_out_custom(N, 0.0f);
    std::vector<float> h_out_graph(N,  0.0f);

    // 재현 가능한 패턴으로 초기화
    for (size_t i = 0; i < N; ++i) {
        h_hidden[i]   = static_cast<float>((int(i % 37) - 18) * 0.05f);
        h_residual[i] = static_cast<float>((int(i % 19) - 9)  * 0.03f);

        // dropout mask: 약 80% keep
        float m = (i % 5 == 0) ? 0.0f : 1.0f;
        h_mask_scaled[i] = m * dropout_scale; // 여기서 scale까지 곱해둠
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

    double cpu_ms = 0.0;
    {
        auto start = Clock::now();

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

        auto end = Clock::now();
        cpu_ms =
            std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "CPU reference time       : " << cpu_ms << " ms\n";
    }

    // ============================================
    // 4) SYCL 큐 생성 + oneDNN 엔진/스트림 생성
    // ============================================
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;

    dnnl::engine eng = dnnl::sycl_interop::make_engine(
        q.get_device(), q.get_context());
    dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);

    // ============================================
    // 5) 디바이스 메모리 (USM) 할당
    //    - 같은 입력을 커스텀 커널/Graph 둘 다에서 사용
    //    - 출력만 out_custom / out_graph로 분리
    // ============================================
    float* d_hidden      = sycl::malloc_device<float>(N, q);
    float* d_residual    = sycl::malloc_device<float>(N, q);
    float* d_bias        = sycl::malloc_device<float>(H, q);
    float* d_mask_scaled = sycl::malloc_device<float>(N, q);
    float* d_out_custom  = sycl::malloc_device<float>(N, q);
    float* d_out_graph   = sycl::malloc_device<float>(N, q);

    q.memcpy(d_hidden,      h_hidden.data(),      N * sizeof(float));
    q.memcpy(d_residual,    h_residual.data(),    N * sizeof(float));
    q.memcpy(d_bias,        h_bias.data(),        H * sizeof(float));
    q.memcpy(d_mask_scaled, h_mask_scaled.data(), N * sizeof(float));
    q.wait();

    // ============================================
    // 6) 커스텀 SYCL fused FFN 커널
    //
    //    for i in [0, N):
    //      h = i % H
    //      x   = hidden[i]
    //      res = residual[i]
    //      b   = bias[h]
    //      m   = mask_scaled[i]
    //      z   = x + b
    //      a   = GELU(z)            (tanh 근사)
    //      out = a * m + res
    // ============================================
    double custom_ms = 0.0;

    // 1) 워밍업: JIT/드라이버 준비 비용은 버린다
    q.submit([&](sycl::handler& h) {
        const int H_local = H;
        h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
            size_t i   = idx[0];
            int h_idx  = static_cast<int>(i % H_local);

            float x   = d_hidden[i];
            float res = d_residual[i];
            float b   = d_bias[h_idx];
            float m   = d_mask_scaled[i];

            float z = x + b;

            float x3    = z * z * z;
            float inner = sqrt_2_over_pi * (z + 0.044715f * x3);
            float t     = sycl::tanh(inner);
            float a     = 0.5f * z * (1.0f + t);

            float y = a * m + res;
            d_out_custom[i] = y;
        });
    });
    q.wait();

    // 2) 실제 측정: 두 번째 실행만 잰다
    {
        auto start = Clock::now();

        q.submit([&](sycl::handler& h) {
            const int H_local = H;
            h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
                size_t i   = idx[0];
                int h_idx  = static_cast<int>(i % H_local);

                float x   = d_hidden[i];
                float res = d_residual[i];
                float b   = d_bias[h_idx];
                float m   = d_mask_scaled[i];

                float z = x + b;

                float x3    = z * z * z;
                float inner = sqrt_2_over_pi * (z + 0.044715f * x3);
                float t     = sycl::tanh(inner);
                float a     = 0.5f * z * (1.0f + t);

                float y = a * m + res;
                d_out_custom[i] = y;
            });
        });
        q.wait();

        auto end = Clock::now();
        custom_ms =
            std::chrono::duration<double, std::milli>(end - start).count();
    }

    q.memcpy(h_out_custom.data(), d_out_custom, N * sizeof(float)).wait();

    // 커스텀 커널 vs CPU 레퍼런스 오차 체크
    double max_diff_custom = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double diff = std::abs(
            static_cast<double>(h_out_ref[i]) -
            static_cast<double>(h_out_custom[i]));
        if (diff > max_diff_custom) {
            max_diff_custom = diff;
        }
    }

    std::cout << "Custom SYCL fused time   : " << custom_ms << " ms\n";
    std::cout << "Max |ref - custom|       : " << max_diff_custom << "\n";

    // ============================================
    // 7) oneDNN Graph: 같은 FFN 패턴으로 그래프 구성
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

    graph::op add_bias_op(
        0, graph::op::kind::Add,
        {lt_hidden, lt_bias}, {lt_t1}, "add_bias");

    graph::op gelu_op(
        1, graph::op::kind::GELU,
        {lt_t1}, {lt_t2}, "gelu");
    // 필요한 경우 approx="tanh" 속성 설정 가능

    graph::op mul_mask_op(
        2, graph::op::kind::Multiply,
        {lt_t2, lt_mask_scaled}, {lt_t3}, "mul_mask");

    graph::op add_residual_op(
        3, graph::op::kind::Add,
        {lt_t3, lt_residual}, {lt_out}, "add_residual");

    graph::graph g(dnnl::engine::kind::gpu);
    g.add_op(add_bias_op);
    g.add_op(gelu_op);
    g.add_op(mul_mask_op);
    g.add_op(add_residual_op);
    g.finalize();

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

    // 실행용 tensor (실제 포인터 붙이기)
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
            outputs.emplace_back(lt, eng, d_out_graph);
        } else {
            std::cerr << "Unexpected output logical tensor id: "
                      << lt.get_id() << "\n";
            return 1;
        }
    }

    // ============================================
    // 8) oneDNN Graph 실행 + 시간 측정
    // ============================================
    // 워밍업
    cp.execute(strm, inputs, outputs);
    strm.wait();

    double graph_ms = 0.0;
    {
        auto start = Clock::now();
        cp.execute(strm, inputs, outputs);
        strm.wait();
        auto end = Clock::now();
        graph_ms =
            std::chrono::duration<double, std::milli>(end - start).count();
    }

    q.memcpy(h_out_graph.data(), d_out_graph, N * sizeof(float)).wait();

    double max_diff_graph = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double diff = std::abs(
            static_cast<double>(h_out_ref[i]) -
            static_cast<double>(h_out_graph[i]));
        if (diff > max_diff_graph) {
            max_diff_graph = diff;
        }
    }

    std::cout << "oneDNN Graph time        : " << graph_ms << " ms\n";
    std::cout << "Max |ref - graph|        : " << max_diff_graph << "\n";

    // ============================================
    // 9) 디바이스 메모리 해제
    // ============================================
    sycl::free(d_hidden,      q);
    sycl::free(d_residual,    q);
    sycl::free(d_bias,        q);
    sycl::free(d_mask_scaled, q);
    sycl::free(d_out_custom,  q);
    sycl::free(d_out_graph,   q);

    return 0;
}
