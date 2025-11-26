// gemm_sycl_mt_db.cpp
#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdlib>

struct GemmConfig {
    std::size_t M = 1024;
    std::size_t N = 1024;
    std::size_t K = 1024;
    std::size_t mr = 4;
    std::size_t nr = 4;
    std::size_t wgly = 16;
    std::size_t wglx = 16;
    std::size_t tile_k = 32;
    int repeats = 20;
};

bool parse_arg(int argc, char** argv, const char* key, std::size_t& out) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0 && i + 1 < argc) {
            out = static_cast<std::size_t>(std::strtoul(argv[i + 1], nullptr, 10));
            return true;
        }
    }
    return false;
}

bool parse_arg_int(int argc, char** argv, const char* key, int& out) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0 && i + 1 < argc) {
            out = std::atoi(argv[i + 1]);
            return true;
        }
    }
    return false;
}

GemmConfig parse_args(int argc, char** argv) {
    GemmConfig cfg;
    parse_arg(argc, argv, "--M", cfg.M);
    parse_arg(argc, argv, "--N", cfg.N);
    parse_arg(argc, argv, "--K", cfg.K);
    parse_arg(argc, argv, "--mr", cfg.mr);
    parse_arg(argc, argv, "--nr", cfg.nr);
    parse_arg(argc, argv, "--wgly", cfg.wgly);
    parse_arg(argc, argv, "--wglx", cfg.wglx);
    parse_arg(argc, argv, "--tilek", cfg.tile_k);
    parse_arg_int(argc, argv, "--repeats", cfg.repeats);
    return cfg;
}

template <int MR, int NR>
double run_gemm_micro_tiled_db(sycl::queue& q, const GemmConfig& cfg) {
    const std::size_t M = cfg.M;
    const std::size_t N = cfg.N;
    const std::size_t K = cfg.K;
    const std::size_t WG_LY = cfg.wgly;
    const std::size_t WG_LX = cfg.wglx;
    const std::size_t TILE_K = cfg.tile_k;
    const int repeats = cfg.repeats;

    const std::size_t TILE_M = WG_LY * MR;
    const std::size_t TILE_N = WG_LX * NR;

    if (M % TILE_M != 0 || N % TILE_N != 0 || K % TILE_K != 0) {
        std::cerr << "[WARN] For now, require M%TILE_M==0, N%TILE_N==0, K%TILE_K==0"
                  << " (M=" << M << ",N=" << N << ",K=" << K
                  << ",TILE_M=" << TILE_M << ",TILE_N=" << TILE_N
                  << ",TILE_K=" << TILE_K << ")\n";
        return 0.0;
    }

    std::size_t groups_y = M / TILE_M;
    std::size_t groups_x = N / TILE_N;

    std::cout << "=== GEMM micro-tiled double-buffered ===\n";
    std::cout << "M=" << M << " N=" << N << " K=" << K << "\n";
    std::cout << "MR=" << MR << " NR=" << NR << "\n";
    std::cout << "WG_LY=" << WG_LY << " WG_LX=" << WG_LX << "\n";
    std::cout << "TILE_M=" << TILE_M << " TILE_N=" << TILE_N
              << " TILE_K=" << TILE_K << " repeats=" << repeats << "\n";

    sycl::device dev = q.get_device();
    auto max_wg = dev.get_info<sycl::info::device::max_work_group_size>();
    auto local_mem_size = dev.get_info<sycl::info::device::local_mem_size>();
    std::cout << "max_work_group_size = " << max_wg << "\n";
    std::cout << "local_mem_size      = " << local_mem_size << " bytes\n";

    std::size_t local_threads = WG_LY * WG_LX;
    if (local_threads > max_wg) {
        std::cerr << "[ERROR] local work-group size " << local_threads
                  << " exceeds device max " << max_wg << "\n";
        return 0.0;
    }

    std::size_t slm_bytes =
        2 * (TILE_M * TILE_K + TILE_K * TILE_N) * sizeof(float);
    if (slm_bytes > local_mem_size) {
        std::cerr << "[ERROR] Required SLM bytes " << slm_bytes
                  << " exceed device local_mem_size " << local_mem_size << "\n";
        return 0.0;
    }

    std::vector<float> hA(M * K);
    std::vector<float> hB(K * N);
    std::vector<float> hC(M * N, 0.0f);

    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            hA[i * K + k] = static_cast<float>((i + k) % 13) / 13.0f;
        }
    }
    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t j = 0; j < N; ++j) {
            hB[k * N + j] = static_cast<float>((k + j) % 17) / 17.0f;
        }
    }

    float* dA = sycl::malloc_device<float>(M * K, q);
    float* dB = sycl::malloc_device<float>(K * N, q);
    float* dC = sycl::malloc_device<float>(M * N, q);

    q.memcpy(dA, hA.data(), sizeof(float) * M * K).wait();
    q.memcpy(dB, hB.data(), sizeof(float) * K * N).wait();
    q.memset(dC, 0, sizeof(float) * M * N).wait();

    std::cout << "global=(" << (N / NR) << "," << (M / MR)
              << ") local=(" << WG_LX << "," << WG_LY
              << ") groups=(" << groups_x << "," << groups_y << ")\n";

    auto t0 = std::chrono::high_resolution_clock::now();

    sycl::range<2> local{WG_LY, WG_LX};
    sycl::range<2> global{groups_y * WG_LY, groups_x * WG_LX};
    sycl::nd_range<2> nd{global, local};

    for (int rep = 0; rep < repeats; ++rep) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slmA(
                2 * TILE_M * TILE_K, h); // double buffer
            sycl::local_accessor<float, 1> slmB(
                2 * TILE_K * TILE_N, h); // double buffer

            h.parallel_for(nd, [=](sycl::nd_item<2> it) {
                const std::size_t lid_y = it.get_local_id(0);
                const std::size_t lid_x = it.get_local_id(1);
                const std::size_t group_y = it.get_group(0);
                const std::size_t group_x = it.get_group(1);

                const std::size_t row_base = group_y * TILE_M;
                const std::size_t col_base = group_x * TILE_N;

                const std::size_t row0 = row_base + lid_y * MR;
                const std::size_t col0 = col_base + lid_x * NR;

                std::size_t row_idx[MR];
                for (int mr = 0; mr < MR; ++mr) {
                    row_idx[mr] = row0 + mr;
                }

                const std::size_t num_k_tiles = K / TILE_K;
                if (num_k_tiles == 0) {
                    return;
                }

                const std::size_t local_size =
                    it.get_local_range(0) * it.get_local_range(1);
                const std::size_t lid_linear = it.get_local_linear_id();

                auto load_tile = [&](int buf, std::size_t kt) {
                    const std::size_t k0 = kt * TILE_K;
                    const std::size_t baseA = buf * (TILE_M * TILE_K);
                    const std::size_t baseB = buf * (TILE_K * TILE_N);

                    for (std::size_t idx = lid_linear;
                         idx < TILE_M * TILE_K;
                         idx += local_size) {
                        std::size_t r = idx / TILE_K;
                        std::size_t c = idx % TILE_K;
                        std::size_t a_row = row_base + r;
                        std::size_t a_col = k0 + c;
                        float val = 0.0f;
                        if (a_row < M && a_col < K) {
                            val = dA[a_row * K + a_col];
                        }
                        slmA[baseA + idx] = val;
                    }

                    for (std::size_t idx = lid_linear;
                         idx < TILE_K * TILE_N;
                         idx += local_size) {
                        std::size_t r = idx / TILE_N;
                        std::size_t c = idx % TILE_N;
                        std::size_t b_row = k0 + r;
                        std::size_t b_col = col_base + c;
                        float val = 0.0f;
                        if (b_row < K && b_col < N) {
                            val = dB[b_row * N + b_col];
                        }
                        slmB[baseB + idx] = val;
                    }
                };

                if constexpr (NR % 4 == 0) {
                    using Vec4 = sycl::float4;
                    constexpr int NR_PACKS = NR / 4;

                    Vec4 acc_vec[MR][NR_PACKS];
                    for (int mr = 0; mr < MR; ++mr) {
                        for (int pack = 0; pack < NR_PACKS; ++pack) {
                            acc_vec[mr][pack] = Vec4(0.0f);
                        }
                    }

                    // preload first tile into buffer 0
                    load_tile(0, 0);
                    it.barrier(sycl::access::fence_space::local_space);

                    int buf = 0;

                    const std::size_t tileA_size = TILE_M * TILE_K;
                    const std::size_t tileB_size = TILE_K * TILE_N;

                    for (std::size_t kt = 0; kt < num_k_tiles; ++kt) {
                        int next_buf = buf ^ 1;
                        std::size_t baseA = buf * tileA_size;
                        std::size_t baseB = buf * tileB_size;

                        for (std::size_t kk = 0; kk < TILE_K; ++kk) {
                            float a_reg[MR];
                            Vec4 a_vecs[MR];
                            for (int mr = 0; mr < MR; ++mr) {
                                std::size_t row_off = lid_y * MR + mr;
                                std::size_t idxA =
                                    baseA + row_off * TILE_K + kk;
                                float a_val = slmA[idxA];
                                a_reg[mr] = a_val;
                                a_vecs[mr] = Vec4(a_val, a_val, a_val, a_val);
                            }

                            for (int pack = 0; pack < NR_PACKS; ++pack) {
                                float b_vals[4];
                                for (int lane = 0; lane < 4; ++lane) {
                                    std::size_t col_off =
                                        lid_x * NR + pack * 4 + lane;
                                    std::size_t idxB =
                                        baseB + kk * TILE_N + col_off;
                                    b_vals[lane] = slmB[idxB];
                                }
                                Vec4 b_vec(b_vals[0], b_vals[1], b_vals[2], b_vals[3]);

                                for (int mr = 0; mr < MR; ++mr) {
                                    acc_vec[mr][pack] =
                                        acc_vec[mr][pack] + a_vecs[mr] * b_vec;
                                }
                            }
                        }

                        it.barrier(sycl::access::fence_space::local_space);

                        if (kt + 1 < num_k_tiles) {
                            load_tile(next_buf, kt + 1);
                        }

                        it.barrier(sycl::access::fence_space::local_space);
                        buf = next_buf;
                    }

                    for (int mr = 0; mr < MR; ++mr) {
                        std::size_t row = row_base + lid_y * MR + mr;
                        if (row >= M) continue;
                        for (int pack = 0; pack < NR_PACKS; ++pack) {
                            Vec4 vals = acc_vec[mr][pack];
                            float out_vals[4] = {
                                vals.x(), vals.y(), vals.z(), vals.w()
                            };
                            for (int lane = 0; lane < 4; ++lane) {
                                std::size_t col =
                                    col_base + lid_x * NR + pack * 4 + lane;
                                if (col >= N) continue;
                                std::size_t idxC = row * N + col;
                                dC[idxC] = out_vals[lane];
                            }
                        }
                    }
                } else {
                    float acc[MR][NR];
                    for (int i = 0; i < MR; ++i) {
                        for (int j = 0; j < NR; ++j) {
                            acc[i][j] = 0.0f;
                        }
                    }

                    load_tile(0, 0);
                    it.barrier(sycl::access::fence_space::local_space);

                    int buf = 0;

                    const std::size_t tileA_size = TILE_M * TILE_K;
                    const std::size_t tileB_size = TILE_K * TILE_N;

                    for (std::size_t kt = 0; kt < num_k_tiles; ++kt) {
                        int next_buf = buf ^ 1;
                        std::size_t baseA = buf * tileA_size;
                        std::size_t baseB = buf * tileB_size;

                        for (std::size_t kk = 0; kk < TILE_K; ++kk) {
                            float a_reg[MR];
                            for (int mr = 0; mr < MR; ++mr) {
                                std::size_t row_off = lid_y * MR + mr;
                                std::size_t idxA =
                                    baseA + row_off * TILE_K + kk;
                                a_reg[mr] = slmA[idxA];
                            }

                            for (int nr = 0; nr < NR; ++nr) {
                                std::size_t col_off = lid_x * NR + nr;
                                std::size_t idxB =
                                    baseB + kk * TILE_N + col_off;
                                float b_val = slmB[idxB];

                                for (int mr = 0; mr < MR; ++mr) {
                                    acc[mr][nr] += a_reg[mr] * b_val;
                                }
                            }
                        }

                        it.barrier(sycl::access::fence_space::local_space);

                        if (kt + 1 < num_k_tiles) {
                            load_tile(next_buf, kt + 1);
                        }

                        it.barrier(sycl::access::fence_space::local_space);
                        buf = next_buf;
                    }

                    for (int mr = 0; mr < MR; ++mr) {
                        std::size_t row = row_base + lid_y * MR + mr;
                        if (row >= M) continue;
                        for (int nr = 0; nr < NR; ++nr) {
                            std::size_t col = col_base + lid_x * NR + nr;
                            if (col >= N) continue;
                            std::size_t idxC = row * N + col;
                            dC[idxC] = acc[mr][nr];
                        }
                    }
                }
            });
        });
    }

    q.wait_and_throw();

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avg_ms = ms / repeats;
    double gflops = 2.0 * static_cast<double>(M) * N * K / (avg_ms * 1.0e6);

    q.memcpy(hC.data(), dC, sizeof(float) * M * N).wait();

    std::cout << "[RESULT] ok=true"
              << " | M=" << M << " N=" << N << " K=" << K
              << " | MR=" << MR << " NR=" << NR
              << " | local=(" << WG_LY << "," << WG_LX << ")"
              << " | TILE_M=" << TILE_M
              << " TILE_N=" << TILE_N
              << " TILE_K=" << TILE_K
              << " | Compute_avg=" << avg_ms << " ms"
              << " | GFLOPs=" << gflops
              << " | H2D_once(in_ms)=already done above"
              << std::endl;

    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);
    return avg_ms;
}

double dispatch_db_kernel(sycl::queue& q, const GemmConfig& cfg) {
    const std::size_t mr = cfg.mr;
    const std::size_t nr = cfg.nr;

    if (mr == 4 && nr == 4) {
        return run_gemm_micro_tiled_db<4,4>(q, cfg);
    } else if (mr == 2 && nr == 4) {
        return run_gemm_micro_tiled_db<2,4>(q, cfg);
    } else {
        std::cerr << "[ERROR] Unsupported (mr,nr)=("
                  << mr << "," << nr
                  << "). Extend dispatch_db_kernel() to add more.\n";
        return 0.0;
    }
}

int main(int argc, char** argv) {
    GemmConfig cfg = parse_args(argc, argv);

    try {
        sycl::queue q{sycl::gpu_selector_v};
        std::cout << "Device: "
                  << q.get_device().get_info<sycl::info::device::name>()
                  << "\n";

        (void)dispatch_db_kernel(q, cfg);
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL exception: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
