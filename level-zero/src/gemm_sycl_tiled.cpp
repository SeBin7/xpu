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

    // Default matrix sizes: C[M x N] = A[M x K] * B[K x N]
    std::size_t M = 1024;
    std::size_t N = 1024;
    std::size_t K = 1024;

    // Tile sizes: tileM x tileN output per work-group, tileK along K
    std::size_t tileM = 16;
    std::size_t tileN = 16;
    std::size_t tileK = 16;

    int repeats = 5;

    // CLI parsing
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--M") == 0 && i + 1 < argc) {
            M = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--N") == 0 && i + 1 < argc) {
            N = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--K") == 0 && i + 1 < argc) {
            K = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--tm") == 0 && i + 1 < argc) {
            tileM = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--tn") == 0 && i + 1 < argc) {
            tileN = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--tk") == 0 && i + 1 < argc) {
            tileK = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            repeats = std::stoi(argv[++i]);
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
        auto local_mem_size = dev.get_info<info::device::local_mem_size>();

        std::cout << "max_work_group_size = " << max_wg << std::endl;
        std::cout << "local_mem_size      = " << local_mem_size << " bytes" << std::endl;
        std::cout << "M=" << M << " N=" << N << " K=" << K << std::endl;
        std::cout << "tileM=" << tileM << " tileN=" << tileN << " tileK=" << tileK << std::endl;

        // Check work-group size and local memory usage
        std::size_t local_total = tileM * tileN;
        if (local_total == 0 || local_total > max_wg) {
            std::cerr << "Error: tileM*tileN = " << local_total
                      << " exceeds max_work_group_size=" << max_wg << std::endl;
            return 1;
        }

        // Local memory usage: A_tile[tileM][tileK] + B_tile[tileK][tileN]
        std::size_t bytes_local =
            (tileM * tileK + tileK * tileN) * sizeof(float);
        if (bytes_local > local_mem_size) {
            std::cerr << "Error: local memory needed = " << bytes_local
                      << " bytes > local_mem_size=" << local_mem_size << std::endl;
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

        // Global and local ranges
        range<2> local{tileM, tileN}; // (rows, cols) per work-group
        range<2> global{
            round_up(M, tileM),
            round_up(N, tileN)
        };
        nd_range<2> launch{global, local};

        std::size_t groups_y = global[0] / tileM;
        std::size_t groups_x = global[1] / tileN;

        std::cout << "global=(" << global[0] << "," << global[1] << ")"
                  << " local=(" << local[0] << "," << local[1] << ")"
                  << " groups=(" << groups_y << "," << groups_x << ")"
                  << std::endl;

        // FLOPs per GEMM: 2 * M * N * K
        double flops_per_gemm = 2.0 *
                                static_cast<double>(M) *
                                static_cast<double>(N) *
                                static_cast<double>(K);

        // Timed runs
        auto t2_start = steady_clock_t::now();

        for (int r = 0; r < repeats; ++r) {
            q.submit([&](handler& h) {
                // Local (shared) memory tiles
                local_accessor<float, 2> A_tile{{tileM, tileK}, h};
                local_accessor<float, 2> B_tile{{tileK, tileN}, h};

                h.parallel_for(launch, [=](nd_item<2> item) {
                    std::size_t lid_row = item.get_local_id(0);  // 0..tileM-1
                    std::size_t lid_col = item.get_local_id(1);  // 0..tileN-1
                    std::size_t grp_row = item.get_group(0);
                    std::size_t grp_col = item.get_group(1);

                    std::size_t row = grp_row * tileM + lid_row;
                    std::size_t col = grp_col * tileN + lid_col;

                    float acc = 0.0f;

                    // Sweep along K dimension in chunks of tileK
                    for (std::size_t k0 = 0; k0 < K; k0 += tileK) {
                        // 1) Load A_tile[row, k0 + kk] into local memory
                        //    Each thread loads multiple kk with stride tileN
                        for (std::size_t kk = lid_col; kk < tileK; kk += tileN) {
                            std::size_t gk = k0 + kk;
                            if (row < M && gk < K) {
                                A_tile[lid_row][kk] = dA[row * K + gk];
                            } else {
                                A_tile[lid_row][kk] = 0.0f;
                            }
                        }

                        // 2) Load B_tile[k0 + kk, col] into local memory
                        //    Each thread loads multiple kk with stride tileM
                        for (std::size_t kk = lid_row; kk < tileK; kk += tileM) {
                            std::size_t gk = k0 + kk;
                            if (gk < K && col < N) {
                                B_tile[kk][lid_col] = dB[gk * N + col];
                            } else {
                                B_tile[kk][lid_col] = 0.0f;
                            }
                        }

                        // Make sure all threads finished loading tiles
                        item.barrier(access::fence_space::local_space);

                        // 3) Compute partial product for this K-tile
                        for (std::size_t kk = 0; kk < tileK; ++kk) {
                            acc += A_tile[lid_row][kk] * B_tile[kk][lid_col];
                        }

                        // Ensure all threads are done using this tile
                        item.barrier(access::fence_space::local_space);
                    }

                    // Write back
                    if (row < M && col < N) {
                        dC[row * N + col] = acc;
                    }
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
        double d2h_ms = std::chrono::duration<double, std::milli>(t3 - t4).count();
        d2h_ms = std::fabs(d2h_ms); // just in case ordering issue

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
                  << " | tileM=" << tileM << " tileN=" << tileN << " tileK=" << tileK
                  << " | Compute_avg=" << compute_ms_avg << " ms"
                  << " | GFLOPs=" << gflops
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
