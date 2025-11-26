#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>

using steady_clock_t = std::chrono::steady_clock;

static std::size_t round_up(std::size_t x, std::size_t m) {
    return ((x + m - 1) / m) * m;
}

int main(int argc, char** argv) {
    using namespace sycl;

    // C[M x N] = A[M x K] * B[K x N]
    std::size_t M = 1024;
    std::size_t N = 1024;
    std::size_t K = 1024;

    // Work-group shape: local = (ly, lx)
    std::size_t lx = 16; // along "column-vector index" dimension
    std::size_t ly = 16; // along row dimension

    int repeats = 5;

    // CLI parsing
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--M") == 0 && i + 1 < argc) {
            M = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--N") == 0 && i + 1 < argc) {
            N = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--K") == 0 && i + 1 < argc) {
            K = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--lx") == 0 && i + 1 < argc) {
            lx = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--ly") == 0 && i + 1 < argc) {
            ly = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            repeats = std::stoi(argv[++i]);
        }
    }
    if (repeats < 1) repeats = 1;

    // For simplicity, require N % 4 == 0 so that we can process 4 columns/thread
    if (N % 4 != 0) {
        std::cerr << "Error: N must be a multiple of 4 for vec<float,4> layout.\n";
        return 1;
    }

    try {
        queue q{gpu_selector_v};

        auto dev = q.get_device();
        std::cout << "Device: "
                  << dev.get_info<info::device::name>()
                  << std::endl;

        auto max_wg = dev.get_info<info::device::max_work_group_size>();
        std::cout << "max_work_group_size = " << max_wg << std::endl;

        std::cout << "M=" << M << " N=" << N << " K=" << K << std::endl;
        std::cout << "local=(ly=" << ly << ", lx=" << lx << ")"
                  << " (each thread computes 4 columns)" << std::endl;

        // Work-group size check
        std::size_t local_total = lx * ly;
        if (local_total == 0 || local_total > max_wg) {
            std::cerr << "Error: ly*lx = " << local_total
                      << " exceeds max_work_group_size=" << max_wg << std::endl;
            return 1;
        }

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
        std::cout << "[H2D once] " << h2d_ms << " ms" << std::endl;

        // Each thread computes one row and 4 consecutive columns.
        // Let cols_vec = N / 4  (number of "column vectors")
        std::size_t cols_vec = N / 4;

        sycl::range<2> local{ly, lx}; // (rows, column-vectors) per group
        sycl::range<2> global{
            round_up(M, ly),
            round_up(cols_vec, lx)
        };
        sycl::nd_range<2> launch{global, local};

        std::size_t groups_y = global[0] / ly;
        std::size_t groups_x = global[1] / lx;

        std::cout << "global=(" << global[0] << "," << global[1] << ")"
                  << " local=(" << local[0] << "," << local[1] << ")"
                  << " groups=(" << groups_y << "," << groups_x << ")"
                  << " (cols_vec=" << cols_vec << ")"
                  << std::endl;

        // FLOPs per GEMM: 2 * M * N * K
        double flops_per_gemm = 2.0 *
                                static_cast<double>(M) *
                                static_cast<double>(N) *
                                static_cast<double>(K);

        // Timed runs
        auto t2_start = steady_clock_t::now();

        for (int r = 0; r < repeats; ++r) {
            q.submit([&](sycl::handler& h) {
                h.parallel_for(launch, [=](sycl::nd_item<2> item) {
                    std::size_t gid_row = item.get_global_id(0);
                    std::size_t gid_col_vec = item.get_global_id(1);

                    if (gid_row >= M || gid_col_vec >= cols_vec) {
                        return;
                    }

                    std::size_t row = gid_row;
                    std::size_t col0 = gid_col_vec * 4;  // base column index

                    // acc holds 4 outputs: C[row, col0..col0+3]
                    sycl::vec<float, 4> acc(0.0f);

                    // Main K loop: vectorized load on B across 4 cols
                    #pragma unroll 4
                    for (std::size_t kk = 0; kk < K; ++kk) {
                        float a = dA[row * K + kk];

                        // Pointer to 4 consecutive floats in B: [kk, col0..col0+3]
                        const sycl::vec<float, 4>* bvec_ptr =
                            reinterpret_cast<const sycl::vec<float, 4>*>(
                                &dB[kk * N + col0]);

                        sycl::vec<float, 4> b = *bvec_ptr;

                        // Broadcast 'a' to a vec and FMA-style accumulate
                        sycl::vec<float, 4> avec(a);
                        acc += avec * b;
                    }

                    // Store 4 outputs back to C
                    sycl::vec<float, 4>* cvec_ptr =
                        reinterpret_cast<sycl::vec<float, 4>*>(
                            &dC[row * N + col0]);

                    *cvec_ptr = acc;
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
        for (std::size_t i = 0; i < std::min<std::size_t>(M, 4); ++i) {
            for (std::size_t j = 0; j < std::min<std::size_t>(N, 4); ++j) {
                float ref = 0.0f;
                for (std::size_t kk = 0; kk < K; ++kk) {
                    ref += hA[i * K + kk] * hB[kk * N + j];
                }
                float val = hC[i * N + j];
                if (std::fabs(ref - val) > 1e-2f) {
                    ok = false;
                    std::cerr << "Mismatch at (" << i << "," << j
                              << "): got " << val << ", ref " << ref
                              << std::endl;
                    break;
                }
            }
            if (!ok) break;
        }

        std::cout << "\n[RESULT]"
                  << " ok=" << (ok ? "true" : "false")
                  << " | M=" << M << " N=" << N << " K=" << K
                  << " | local=(" << ly << "," << lx << ")"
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
