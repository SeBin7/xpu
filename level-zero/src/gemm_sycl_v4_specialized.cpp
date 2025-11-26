#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>

using steady_clock_t = std::chrono::steady_clock;

// Fixed sizes: C[M x N] = A[M x K] * B[K x N]
static constexpr std::size_t M = 1024;
static constexpr std::size_t N = 1024;
static constexpr std::size_t K = 1024;

// Micro-tile per thread: 2 rows x 4 columns
static constexpr std::size_t MR = 2;   // rows per thread
static constexpr std::size_t NR = 4;   // columns per thread (vec<float,4>)

// Work-group layout
static constexpr std::size_t WG_LY = 8;   // local rows (thread grid)
static constexpr std::size_t WG_LX = 16;  // local "column-vector" dim

int main(int argc, char** argv) {
    using namespace sycl;

    int repeats = 5;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--repeats") {
            repeats = std::stoi(argv[i + 1]);
        }
    }
    if (repeats < 1) repeats = 1;

    try {
        queue q{gpu_selector_v};

        auto dev = q.get_device();
        std::cout << "Device: "
                  << dev.get_info<info::device::name>()
                  << std::endl;

        auto max_wg = dev.get_info<info::device::max_work_group_size>();
        std::cout << "max_work_group_size = " << max_wg << std::endl;

        std::cout << "=== GEMM v4 specialized ===\n";
        std::cout << "M=N=K=" << M << "\n";
        std::cout << "Micro-tile per thread: MR=" << MR
                  << " rows, NR=" << NR << " cols (vec<float,4>)\n";
        std::cout << "Work-group (WG_LY=" << WG_LY
                  << ", WG_LX=" << WG_LX << ")\n";

        // Sanity: N must be multiple of NR (4)
        if (N % NR != 0) {
            std::cerr << "Error: N must be multiple of NR=" << NR << "\n";
            return 1;
        }

        // Each thread computes MR rows, so total "row-thread slots" is M / MR
        if (M % MR != 0) {
            std::cerr << "Error: M must be multiple of MR=" << MR << "\n";
            return 1;
        }
        std::size_t row_thread_slots = M / MR;   // 1024 / 2 = 512

        // Each group has WG_LY row-threads => number of groups in Y
        if (row_thread_slots % WG_LY != 0) {
            std::cerr << "Error: row_thread_slots must be multiple of WG_LY\n";
            return 1;
        }

        std::size_t cols_vec = N / NR; // number of vec<float,4> per row

        // Host buffers (row-major)
        std::vector<float> hA(M * K);
        std::vector<float> hB(K * N);
        std::vector<float> hC(M * N);

        // Simple deterministic init
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t k = 0; k < K; ++k) {
                hA[i * K + k] = static_cast<float>((i + k) % 13) * 0.1f;
            }
        }
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t j = 0; j < N; ++j) {
                hB[k * N + j] = static_cast<float>((k + j) % 17) * 0.05f;
            }
        }

        // Device allocations
        float* dA = malloc_device<float>(M * K, q);
        float* dB = malloc_device<float>(K * N, q);
        float* dC = malloc_device<float>(M * N, q);

        if (!dA || !dB || !dC) {
            std::cerr << "Device allocation failed" << std::endl;
            return 1;
        }

        std::size_t bytesA = M * K * sizeof(float);
        std::size_t bytesB = K * N * sizeof(float);
        std::size_t bytesC = M * N * sizeof(float);

        // H2D once
        auto t0 = steady_clock_t::now();
        q.memcpy(dA, hA.data(), bytesA);
        q.memcpy(dB, hB.data(), bytesB);
        q.wait();
        auto t1 = steady_clock_t::now();
        double h2d_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[H2D once] " << h2d_ms << " ms\n";

        // Launch config:
        // - global[0] = row_thread_slots (512), each thread covers MR rows
        // - global[1] = cols_vec (256), each thread covers NR columns
        range<2> local{WG_LY, WG_LX};                 // (8,16)
        range<2> global{row_thread_slots, cols_vec};  // (512,256)
        nd_range<2> launch{global, local};

        std::size_t groups_y = global[0] / local[0];  // 512 / 8 = 64
        std::size_t groups_x = global[1] / local[1];  // 256 / 16 = 16;

        std::cout << "global=(" << global[0] << "," << global[1] << ")"
                  << " local=(" << local[0] << "," << local[1] << ")"
                  << " groups=(" << groups_y << "," << groups_x << ")"
                  << " (cols_vec=" << cols_vec << ")\n";

        // FLOPs per GEMM: 2 * M * N * K
        double flops_per_gemm = 2.0 *
                                static_cast<double>(M) *
                                static_cast<double>(N) *
                                static_cast<double>(K);

        // Timed runs
        auto t2_start = steady_clock_t::now();

        for (int r = 0; r < repeats; ++r) {
            q.submit([&](handler& h) {
                h.parallel_for(launch, [=](nd_item<2> item) {
                    std::size_t grp_row     = item.get_group(0);
                    std::size_t grp_col_vec = item.get_group(1);

                    std::size_t lid_row     = item.get_local_id(0);    // 0..WG_LY-1
                    std::size_t lid_col_vec = item.get_local_id(1);    // 0..WG_LX-1

                    // Row-thread index: each thread owns MR rows
                    std::size_t row_thread_idx = grp_row * WG_LY + lid_row; // 0..(row_thread_slots-1)
                    std::size_t base_row0 = row_thread_idx * MR;            // 0..M-2
                    std::size_t base_row1 = base_row0 + 1;                  // 1..M-1

                    std::size_t base_col_vec = grp_col_vec * WG_LX + lid_col_vec; // 0..cols_vec-1
                    std::size_t base_col0    = base_col_vec * NR;                 // scalar col index

                    if (base_row1 >= M || base_col0 + (NR - 1) >= N) {
                        return;
                    }

                    // Two rows x NR columns accumulators
                    sycl::vec<float, NR> acc0(0.0f);
                    sycl::vec<float, NR> acc1(0.0f);

                    // Main K loop (K is compile-time constant)
                    #pragma unroll 8
                    for (std::size_t kk = 0; kk < K; ++kk) {
                        float a0 = dA[base_row0 * K + kk];
                        float a1 = dA[base_row1 * K + kk];

                        const sycl::vec<float, NR>* bvec_ptr =
                            reinterpret_cast<const sycl::vec<float, NR>*>(
                                &dB[kk * N + base_col0]);

                        sycl::vec<float, NR> b = *bvec_ptr;

                        sycl::vec<float, NR> avec0(a0);
                        sycl::vec<float, NR> avec1(a1);

                        acc0 += avec0 * b;
                        acc1 += avec1 * b;
                    }

                    // Store results to C
                    sycl::vec<float, NR>* cvec0_ptr =
                        reinterpret_cast<sycl::vec<float, NR>*>(
                            &dC[base_row0 * N + base_col0]);
                    sycl::vec<float, NR>* cvec1_ptr =
                        reinterpret_cast<sycl::vec<float, NR>*>(
                            &dC[base_row1 * N + base_col0]);

                    *cvec0_ptr = acc0;
                    *cvec1_ptr = acc1;
                });
            });
            q.wait();
        }

        auto t2_end = steady_clock_t::now();
        double compute_ms_total =
            std::chrono::duration<double, std::milli>(t2_end - t2_start).count();
        double compute_ms_avg = compute_ms_total / repeats;

        // D2H once for validation
        auto t3 = steady_clock_t::now();
        q.memcpy(hC.data(), dC, bytesC).wait();
        auto t4 = steady_clock_t::now();
        double d2h_ms =
            std::chrono::duration<double, std::milli>(t4 - t3).count();

        double gflops =
            (flops_per_gemm / (compute_ms_avg / 1e3)) / 1e9;

        // Validate on a small block
        bool ok = true;
        for (std::size_t i = 0; i < 4; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                float ref = 0.0f;
                for (std::size_t kk = 0; kk < K; ++kk) {
                    ref += hA[i * K + kk] * hB[kk * N + j];
                }
                float val = hC[i * N + j];
                if (std::fabs(ref - val) > 1e-2f) {
                    ok = false;
                    std::cerr << "Mismatch at (" << i << "," << j
                              << "): got " << val << ", ref " << ref << "\n";
                    break;
                }
            }
            if (!ok) break;
        }

        std::cout << "\n[RESULT]"
                  << " ok=" << (ok ? "true" : "false")
                  << " | M=" << M << " N=" << N << " K=" << K
                  << " | local=(" << WG_LY << "," << WG_LX << ")"
                  << " | Compute_avg=" << compute_ms_avg << " ms"
                  << " | GFLOPs=" << gflops
                  << " | H2D=" << h2d_ms << " ms"
                  << " | D2H=" << d2h_ms << " ms"
                  << std::endl;

        free(dA, q);
        free(dB, q);
        free(dC, q);

    } catch (const sycl::exception& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
