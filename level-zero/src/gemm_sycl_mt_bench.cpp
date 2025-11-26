#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <string>

using steady_clock_t = std::chrono::steady_clock;

// Simple config struct for GEMM
struct GemmConfig {
    std::size_t M = 1024;
    std::size_t N = 1024;
    std::size_t K = 1024;
    int repeats = 5;
    std::size_t mr = 4;      // rows per thread
    std::size_t nr = 4;      // cols per thread
    std::size_t wg_ly = 8;   // work-group dim Y
    std::size_t wg_lx = 16;  // work-group dim X
    std::size_t tile_k = 32; // K blocking size
};

// Very small CLI parser
GemmConfig parse_args(int argc, char** argv) {
    GemmConfig cfg;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string key(argv[i]);
        std::string val(argv[i + 1]);

        auto to_size = [](const std::string& s) {
            return static_cast<std::size_t>(std::stoll(s));
        };
        auto to_int = [](const std::string& s) {
            return std::stoi(s);
        };

        if (key == "--M")        cfg.M = to_size(val);
        else if (key == "--N")   cfg.N = to_size(val);
        else if (key == "--K")   cfg.K = to_size(val);
        else if (key == "--repeats") cfg.repeats = to_int(val);
        else if (key == "--mr")  cfg.mr = to_size(val);
        else if (key == "--nr")  cfg.nr = to_size(val);
        else if (key == "--wgly") cfg.wg_ly = to_size(val);
        else if (key == "--wglx") cfg.wg_lx = to_size(val);
        else if (key == "--tilek") cfg.tile_k = to_size(val);
    }
    if (cfg.repeats < 1) cfg.repeats = 1;
    return cfg;
}

// Template micro-tiled GEMM kernel (MR x NR per thread, with SLM and K-blocking)
template<int MR, int NR>
double run_gemm_micro_tiled(sycl::queue& q, const GemmConfig& cfg) {
    using namespace sycl;

    const std::size_t M = cfg.M;
    const std::size_t N = cfg.N;
    const std::size_t K = cfg.K;
    const std::size_t WG_LY = cfg.wg_ly;
    const std::size_t WG_LX = cfg.wg_lx;
    const std::size_t TILE_K = cfg.tile_k;
    const int repeats = cfg.repeats;

    // Derived tile sizes
    const std::size_t TILE_M = MR * WG_LY;
    const std::size_t TILE_N = NR * WG_LX;

    if (M % TILE_M != 0 || N % TILE_N != 0 || K % TILE_K != 0) {
        std::cerr << "[ERROR] M,N,K must be multiples of TILE_M="
                  << TILE_M << ", TILE_N=" << TILE_N
                  << ", TILE_K=" << TILE_K << "\n";
        return 0.0;
    }

    std::size_t groups_y = M / TILE_M;
    std::size_t groups_x = N / TILE_N;

    // Host buffers
    std::vector<float> hA(M * K);
    std::vector<float> hB(K * N);
    std::vector<float> hC(M * N);

    // Deterministic init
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
        std::cerr << "[ERROR] Device allocation failed\n";
        return 0.0;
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
    double h2d_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[H2D once] " << h2d_ms << " ms\n";

    range<2> local{WG_LY, WG_LX};
    range<2> global{groups_y * WG_LY, groups_x * WG_LX};
    nd_range<2> launch{global, local};

    std::cout << "global=(" << global[0] << "," << global[1] << ")"
              << " local=(" << local[0] << "," << local[1] << ")"
              << " groups=(" << groups_y << "," << groups_x << ")\n";

    // FLOPs
    double flops_per_gemm =
        2.0 * static_cast<double>(M) *
              static_cast<double>(N) *
              static_cast<double>(K);

    using vec_t = sycl::vec<float, NR>;

    auto t2_start = steady_clock_t::now();

    for (int r = 0; r < repeats; ++r) {
        q.submit([&](sycl::handler& h) {
            // Shared local memory tiles
            sycl::local_accessor<float, 1> a_tile(
                sycl::range<1>(TILE_M * TILE_K), h);
            sycl::local_accessor<float, 1> b_tile(
                sycl::range<1>(TILE_K * TILE_N), h);

            h.parallel_for(launch, [=](sycl::nd_item<2> item) {
                // Group indices
                std::size_t grp_y = item.get_group(0);
                std::size_t grp_x = item.get_group(1);

                // Local indices
                std::size_t lid_y = item.get_local_id(0);
                std::size_t lid_x = item.get_local_id(1);

                // Tile origin in C
                std::size_t tile_row0 = grp_y * TILE_M;
                std::size_t tile_col0 = grp_x * TILE_N;

                // Thread micro-tile origin (MR rows x NR cols)
                std::size_t row0 = tile_row0 + lid_y * MR;
                std::size_t col0 = tile_col0 + lid_x * NR;

                // Boundary guard (assuming perfect tiling, this is just safety)
                if (row0 + (MR - 1) >= M || col0 + (NR - 1) >= N) {
                    return;
                }

                // Prepare row indices (0..MR-1)
                std::size_t row_idx[MR];
                for (int i = 0; i < MR; ++i) {
                    row_idx[i] = row0 + i;
                }

                // Accumulators for MR x NR block
                vec_t acc[MR];
                for (int i = 0; i < MR; ++i) {
                    acc[i] = vec_t(0.0f);
                }

                std::size_t local_size =
                    item.get_local_range(0) * item.get_local_range(1);
                std::size_t lid_linear = item.get_local_linear_id();

                // K blocking loop
                for (std::size_t k0 = 0; k0 < K; k0 += TILE_K) {
                    // Load A_tile[TILE_M x TILE_K]
                    for (std::size_t idx = lid_linear;
                         idx < TILE_M * TILE_K;
                         idx += local_size) {
                        std::size_t r2 = idx / TILE_K;
                        std::size_t c2 = idx % TILE_K;

                        std::size_t a_row = tile_row0 + r2;
                        std::size_t a_col = k0 + c2;

                        float val = 0.0f;
                        if (a_row < M && a_col < K) {
                            val = dA[a_row * K + a_col];
                        }
                        a_tile[idx] = val;
                    }

                    // Load B_tile[TILE_K x TILE_N]
                    for (std::size_t idx = lid_linear;
                         idx < TILE_K * TILE_N;
                         idx += local_size) {
                        std::size_t r2 = idx / TILE_N;
                        std::size_t c2 = idx % TILE_N;

                        std::size_t b_row = k0 + r2;
                        std::size_t b_col = tile_col0 + c2;

                        float val = 0.0f;
                        if (b_row < K && b_col < N) {
                            val = dB[b_row * N + b_col];
                        }
                        b_tile[idx] = val;
                    }

                    item.barrier(sycl::access::fence_space::local_space);

                    std::size_t lr0 = lid_y * MR; // local row offset
                    std::size_t lc0 = lid_x * NR; // local col offset

                    // Compute over this K block
                    #pragma unroll 4
                    for (std::size_t kk = 0; kk < TILE_K; ++kk) {
                        // Load A values for MR rows
                        float a_vals[MR];
                        for (int i = 0; i < MR; ++i) {
                            a_vals[i] = a_tile[(lr0 + i) * TILE_K + kk];
                        }

                        std::size_t b_row = kk;
                        std::size_t b_col0 = lc0;

                        const vec_t* bvec_ptr =
                            reinterpret_cast<const vec_t*>(
                                &b_tile[b_row * TILE_N + b_col0]);

                        vec_t b_vec = *bvec_ptr;

                        // FMA for each row
                        for (int i = 0; i < MR; ++i) {
                            vec_t avec(a_vals[i]);
                            acc[i] += avec * b_vec;
                        }
                    }

                    item.barrier(sycl::access::fence_space::local_space);
                } // k0

                // Store MR x NR block to C
                for (int i = 0; i < MR; ++i) {
                    vec_t* cvec_ptr = reinterpret_cast<vec_t*>(
                        &dC[row_idx[i] * N + col0]);
                    *cvec_ptr = acc[i];
                }
            });
        });
        q.wait();
    }

    auto t2_end = steady_clock_t::now();
    double compute_ms_total =
        std::chrono::duration<double, std::milli>(t2_end - t2_start).count();
    double compute_ms_avg = compute_ms_total / repeats;

    // D2H once
    auto t3 = steady_clock_t::now();
    q.memcpy(hC.data(), dC, bytesC).wait();
    auto t4 = steady_clock_t::now();
    double d2h_ms =
        std::chrono::duration<double, std::milli>(t4 - t3).count();

    double gflops =
        (flops_per_gemm / (compute_ms_avg / 1e3)) / 1e9;

    // Simple validation on 4x4 corner
    bool ok = true;
    for (std::size_t i = 0; i < 4 && i < M; ++i) {
        for (std::size_t j = 0; j < 4 && j < N; ++j) {
            float ref = 0.0f;
            for (std::size_t kk = 0; kk < K; ++kk) {
                ref += hA[i * K + kk] * hB[kk * N + j];
            }
            float val = hC[i * N + j];
            if (std::fabs(ref - val) > 1e-2f) {
                ok = false;
                std::cerr << "[VALIDATION] Mismatch at (" << i << "," << j
                          << "): got " << val << ", ref " << ref << "\n";
                break;
            }
        }
        if (!ok) break;
    }

    std::cout << "\n[RESULT]"
              << " ok=" << (ok ? "true" : "false")
              << " | M=" << M << " N=" << N << " K=" << K
              << " | MR=" << MR << " NR=" << NR
              << " | local=(" << WG_LY << "," << WG_LX << ")"
              << " | TILE_M=" << TILE_M
              << " TILE_N=" << TILE_N
              << " TILE_K=" << TILE_K
              << " | Compute_avg=" << compute_ms_avg << " ms"
              << " | GFLOPs=" << gflops
              << " | H2D=" << h2d_ms << " ms"
              << " | D2H=" << d2h_ms << " ms"
              << std::endl;

    free(dA, q);
    free(dB, q);
    free(dC, q);

    return gflops;
}

// Dispatch based on (mr, nr). You can extend this table as needed.
double dispatch_micro_kernel(sycl::queue& q, const GemmConfig& cfg) {
    const std::size_t mr = cfg.mr;
    const std::size_t nr = cfg.nr;

    if (mr == 2 && nr == 4) {
        return run_gemm_micro_tiled<2,4>(q, cfg);
    } else if (mr == 4 && nr == 4) {
        return run_gemm_micro_tiled<4,4>(q, cfg);
    } else if (mr == 2 && nr == 8) {
        return run_gemm_micro_tiled<2,8>(q, cfg);
    } else if (mr == 4 && nr == 8) {
        return run_gemm_micro_tiled<4,8>(q, cfg);
    } else if (mr == 8 && nr == 4) {
        return run_gemm_micro_tiled<8,4>(q, cfg);
    } else if (mr == 1 && nr == 4) {
        return run_gemm_micro_tiled<1,4>(q, cfg);
    } else if (mr == 4 && nr == 1) {
        return run_gemm_micro_tiled<4,1>(q, cfg);
    } else {
        std::cerr << "[ERROR] Unsupported (mr,nr)=("
                  << mr << "," << nr
                  << "). Extend dispatch_micro_kernel() to add more.\n";
        return 0.0;
    }
}

int main(int argc, char** argv) {
    GemmConfig cfg = parse_args(argc, argv);

    try {
        sycl::queue q{sycl::gpu_selector_v};
        auto dev = q.get_device();
        auto max_wg = dev.get_info<sycl::info::device::max_work_group_size>();
        auto local_mem_size =
            dev.get_info<sycl::info::device::local_mem_size>();

        std::cout << "Device: "
                  << dev.get_info<sycl::info::device::name>()
                  << "\n";
        std::cout << "max_work_group_size = " << max_wg << "\n";
        std::cout << "local_mem_size      = " << local_mem_size << " bytes\n";

        std::cout << "=== GEMM micro-tiled benchmark ===\n";
        std::cout << "M=" << cfg.M
                  << " N=" << cfg.N
                  << " K=" << cfg.K << "\n";
        std::cout << "MR=" << cfg.mr
                  << " NR=" << cfg.nr << "\n";
        std::cout << "WG_LY=" << cfg.wg_ly
                  << " WG_LX=" << cfg.wg_lx << "\n";
        std::cout << "TILE_K=" << cfg.tile_k
                  << " repeats=" << cfg.repeats << "\n";

        double gflops = dispatch_micro_kernel(q, cfg);
        (void)gflops;

    } catch (const sycl::exception& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
