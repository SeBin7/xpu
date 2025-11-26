#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <string>

#include "gemm_kernels.hpp"

// 행렬을 난수로 채우는 함수
static void fill_random(std::vector<float> &v) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto &x : v) {
        x = dist(rng);
    }
}

// 두 행렬의 L2 제곱 오차를 계산하는 함수
static double l2_diff_sq(
    const std::vector<float> &x,
    const std::vector<float> &y)
{
    double acc = 0.0;
    std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(x[i]) -
                   static_cast<double>(y[i]);
        acc += d * d;
    }
    return acc;
}

// 커널 벤치마크 결과 구조체
struct BenchResult {
    double kernel_ms; // 커널 평균 실행 시간
    double total_ms;  // 커널 + D2H 복사 평균 실행 시간
};

// 하나의 GEMM 커널을 워밍업 1회 + 반복 iters회 실행하며 평균 시간 측정
template <typename KernelFunc>
BenchResult run_bench(
    KernelFunc kernel,
    sycl::queue &q,
    float *dA,
    float *dB,
    float *dC,
    std::vector<float> &host_out,
    const GemmConfig &cfg,
    int iters)
{
    using clock = std::chrono::high_resolution_clock;

    double kernel_sum = 0.0;
    double total_sum  = 0.0;

    // 0번째 반복은 워밍업, 1~iters 까지 평균
    for (int it = 0; it < iters + 1; ++it) {
        auto t0 = clock::now();
        kernel(q, dA, dB, dC, cfg);
        auto t1 = clock::now();
        q.memcpy(host_out.data(),
                 dC,
                 sizeof(float) * cfg.N * cfg.N).wait();
        auto t2 = clock::now();

        if (it > 0) {
            kernel_sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
            total_sum  += std::chrono::duration<double, std::milli>(t2 - t0).count();
        }
    }

    BenchResult r;
    r.kernel_ms = kernel_sum / iters;
    r.total_ms  = total_sum  / iters;
    return r;
}

// 간단한 인자 파서 (--N=, --tile=, --iters= 지원)
static void parse_args(int argc, char **argv,
                       int &N, int &tile, int &iters)
{
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto pos = arg.find('=');
        if (pos == std::string::npos) continue;

        std::string key = arg.substr(0, pos);
        std::string val = arg.substr(pos + 1);

        try {
            int v = std::stoi(val);
            if (key == "--N" || key == "--n") {
                N = v;
            } else if (key == "--tile") {
                tile = v;
            } else if (key == "--iters") {
                iters = v;
            }
        } catch (...) {
            std::cerr << "[WARN] 잘못된 인자: " << arg << "\n";
        }
    }
}

int main(int argc, char **argv) {
    // 기본값
    int N     = 1024;
    int tile  = 16;
    int iters = 5;

    parse_args(argc, argv, N, tile, iters);

    if (iters <= 0) {
        std::cerr << "[ERROR] iters 는 1 이상이어야 합니다.\n";
        return 1;
    }

    // 레지스터 마이크로커널이 안전하게 돌기 위한 제약
    constexpr int WM = 4;
    constexpr int WN = 4;

    if (N % tile != 0) {
        std::cerr << "[ERROR] N 은 tile 의 배수여야 합니다. (N=" << N
                  << ", tile=" << tile << ")\n";
        return 1;
    }
    if (tile % WM != 0 || tile % WN != 0) {
        std::cerr << "[ERROR] tile 은 " << WM << " 과 " << WN
                  << " 의 배수여야 합니다. (tile=" << tile << ")\n";
        return 1;
    }

    GemmConfig cfg;
    cfg.N    = N;
    cfg.tile = tile;

    std::cout << "[INFO] N = " << cfg.N
              << ", TILE = " << cfg.tile
              << ", iters = " << iters << "\n";

    const int NN = cfg.N * cfg.N;

    std::vector<float> A(NN);
    std::vector<float> B(NN);
    std::vector<float> C_naive(NN);
    std::vector<float> C_naive_kb(NN);
    std::vector<float> C_tiled(NN);
    std::vector<float> C_slm(NN);
    std::vector<float> C_reg(NN);
    std::vector<float> C_vec(NN);
    std::vector<float> C_reg_kb(NN); 
    std::vector<float> C_reg_u(NN);
    std::vector<float> C_naive_u(NN); 
    std::vector<float> C_reg_db(NN);
    std::vector<float> C_reg_u_db(NN);
    std::vector<float> C_reg_u_sg(NN);

    fill_random(A);
    fill_random(B);

    sycl::queue q{sycl::gpu_selector_v};

    std::cout << "[INFO] Using device: "
              << q.get_device()
                     .get_info<sycl::info::device::name>()
              << "\n";

    float *dA = sycl::malloc_device<float>(NN, q);
    float *dB = sycl::malloc_device<float>(NN, q);
    float *dC = sycl::malloc_device<float>(NN, q);

    q.memcpy(dA, A.data(), sizeof(float) * NN).wait();
    q.memcpy(dB, B.data(), sizeof(float) * NN).wait();

    // naive
    BenchResult r_naive = run_bench(
        gemm_naive, q, dA, dB, dC, C_naive, cfg, iters);

    // tiled-global
    BenchResult r_tiled = run_bench(
        gemm_tiled_global, q, dA, dB, dC, C_tiled, cfg, iters);

    // tiled+SLM
    BenchResult r_slm = run_bench(
        gemm_tiled_slm, q, dA, dB, dC, C_slm, cfg, iters);

    // SLM + 레지스터 마이크로커널
    BenchResult r_reg = run_bench(
        gemm_tiled_slm_reg_microkernel, q, dA, dB, dC, C_reg, cfg, iters);

    // SLM + 레지스터 마이크로커널
    BenchResult r_vec = run_bench(
        gemm_tiled_slm_reg_vec4, q, dA, dB, dC, C_vec, cfg, iters);

    // naive + K 블로킹 + 언롤 버전
    BenchResult r_kb = run_bench(
        gemm_naive_kblocked_unrolled, q, dA, dB, dC, C_naive_kb, cfg, iters);

    // SLM + 레지스터 마이크로커널 + K 블로킹 + 언롤 버전
    BenchResult r_reg_kb = run_bench(
        gemm_tiled_slm_reg_kblocked_unrolled, q, dA, dB, dC, C_reg_kb, cfg, iters);

    // naive + 언롤 버전
    BenchResult r_naive_u = run_bench(
        gemm_naive_unrolled, q, dA, dB, dC, C_naive_u, cfg, iters);

    // SLM + 레지스터 마이크로커널 + 언롤 버전
    BenchResult r_reg_u = run_bench(
        gemm_tiled_slm_reg_unrolled, q, dA, dB, dC, C_reg_u, cfg, iters);

    // SLM + 레지스터 마이크로커널 + 더블버퍼 버전
    BenchResult r_reg_db = run_bench(
        gemm_tiled_slm_reg_double_buffer, q, dA, dB, dC, C_reg_db, cfg, iters);

    // SLM + 레지스터 마이크로커널 + 언롤 + 더블버퍼 버전
    BenchResult r_reg_u_db = run_bench(
        gemm_tiled_slm_reg_double_buffer_unrolled, q, dA, dB, dC, C_reg_u_db, cfg, iters);
    
    // SLM + 레지스터 마이크로커널 + 언롤 + 서브그룹 버전
    BenchResult r_reg_u_sg = run_bench(
        gemm_tiled_slm_reg_u_sg, q, dA, dB, dC, C_reg_u_sg, cfg, iters);

    double diff_tiled = l2_diff_sq(C_naive, C_tiled);
    double diff_slm   = l2_diff_sq(C_naive, C_slm);
    double diff_reg   = l2_diff_sq(C_naive, C_reg);
    double diff_vec   = l2_diff_sq(C_naive, C_vec);
    double diff_naive_kb = l2_diff_sq(C_naive, C_naive_kb);
    double diff_reg_kb   = l2_diff_sq(C_naive, C_reg_kb);
    double diff_naive_u = l2_diff_sq(C_naive, C_naive_u);
    double diff_reg_u   = l2_diff_sq(C_naive, C_reg_u);
    double diff_reg_db   = l2_diff_sq(C_naive, C_reg_db);
    double diff_reg_u_db   = l2_diff_sq(C_naive, C_reg_u_db);
    double diff_reg_u_sg   = l2_diff_sq(C_naive, C_reg_u_sg);

    std::cout << std::fixed;
    std::cout << "[naive       ] kernel ms = " << r_naive.kernel_ms
              << ", total ms = " << r_naive.total_ms << "\n";
    std::cout << "[tiled-global] kernel ms = " << r_tiled.kernel_ms
              << ", total ms = " << r_tiled.total_ms << "\n";
    std::cout << "[tiled+SLM   ] kernel ms = " << r_slm.kernel_ms
              << ", total ms = " << r_slm.total_ms << "\n";
    std::cout << "[slm+reg     ] kernel ms = " << r_reg.kernel_ms
              << ", total ms = " << r_reg.total_ms << "\n";
    std::cout << "[slm+reg+vec4] kernel ms = " << r_vec.kernel_ms
              << ", total ms = " << r_vec.total_ms << "\n";
    std::cout << "[naive+kb    ] kernel ms = " << r_kb.kernel_ms
              << ", total ms = " << r_kb.total_ms << "\n";
    std::cout << "[slm+reg+kb  ] kernel ms = " << r_reg_kb.kernel_ms
              << ", total ms = " << r_reg_kb.total_ms << "\n";
    std::cout << "[naive+u     ] kernel ms = " << r_naive_u.kernel_ms
              << ", total ms = " << r_naive_u.total_ms << "\n";
    std::cout << "[slm+reg+u   ] kernel ms = " << r_reg_u.kernel_ms
              << ", total ms = " << r_reg_u.total_ms << "\n";
    std::cout << "[slm+reg+db   ] kernel ms = " << r_reg_db.kernel_ms
              << ", total ms = " << r_reg_db.total_ms << "\n";
    std::cout << "[slm+reg+u+db ] kernel ms = " << r_reg_u_db.kernel_ms
              << ", total ms = " << r_reg_u_db.total_ms << "\n";
    std::cout << "[slm+reg+u+sg ] kernel ms = " << r_reg_u_sg.kernel_ms
              << ", total ms = " << r_reg_u_sg.total_ms << "\n";

    std::cout << "[L2 diff^2 naive vs tiled-global] = "
              << diff_tiled << "\n";
    std::cout << "[L2 diff^2 naive vs tiled+SLM   ] = "
              << diff_slm   << "\n";
    std::cout << "[L2 diff^2 naive vs slm+reg     ] = "
              << diff_reg   << "\n";
    std::cout << "[L2 diff^2 naive vs slm+reg+vec4] = "
              << diff_vec   << "\n";
    std::cout << "[L2 diff^2 naive vs naive+kb    ] = "
              << diff_naive_kb   << "\n";
    std::cout << "[L2 diff^2 naive vs slm+reg+kb  ] = "
              << diff_reg_kb   << "\n";
    std::cout << "[L2 diff^2 naive vs naive+u     ] = "
              << diff_naive_u   << "\n";
    std::cout << "[L2 diff^2 naive vs slm+reg+u   ] = "
              << diff_reg_u   << "\n";
    std::cout << "[L2 diff^2 naive vs slm+reg+db  ] = "
              << diff_reg_db   << "\n";
    std::cout << "[L2 diff^2 naive vs slm+reg+u+db] = "
              << diff_reg_u_db   << "\n";
    std::cout << "[L2 diff^2 naive vs slm+reg+u+sg] = "
              << diff_reg_u_sg   << "\n";
              
    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);

    return 0;
}
