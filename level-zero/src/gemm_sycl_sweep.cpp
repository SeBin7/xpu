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

    int repeats = 5;

    // CLI: --M, --N, --K, --repeats
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--M") == 0 && i + 1 < argc) {
            M = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--N") == 0 && i + 1 < argc) {
            N = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--K") == 0 && i + 1 < argc) {
            K = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            repeats = std::stoi(argv[++i]);
        }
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

        // Host buffers (row-major)
        std::vector<float> hA(M * K);
        std::vector<float> hB(K * N);
        std::vector<float> hC(M * N);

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
        auto h2d_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "[H2D once] " << h2d_ms << " ms" << std::endl;

        // Candidate tile shapes (lx = x-dim, ly = y-dim)
        std::vector<std::pair<std::size_t, std::size_t>> tile_shapes = {
            {8, 8},
            {16, 8}, {8, 16},
            {16, 16},
            {32, 8}, {8, 32},
            {32, 16},
            {64, 4}, {4, 64}
        };

        // For FLOPs: one GEMM does 2 * M * N * K operations
        double flops_per_gemm = 2.0 * static_cast<double>(M) *
                                static_cast<double>(N) *
                                static_cast<double>(K);

        std::cout << "\n=== Tile sweep ===" << std::endl;

        // We validate once on the first valid tile
        bool validated = false;

        for (auto [lx, ly] : tile_shapes) {
            std::size_t local_total = lx * ly;
            if (local_total == 0 || local_total > max_wg) {
                std::cout << "Skip tile (" << lx << "," << ly
                          << ") (local_total=" << local_total
                          << " > max_wg)\n";
                continue;
            }

            // 2D local & global
            sycl::range<2> local{ly, lx};  // (rows, cols) per group
            sycl::range<2> global{
                round_up(M, ly),
                round_up(N, lx)
            };

            std::size_t groups_y = global[0] / ly;
            std::size_t groups_x = global[1] / lx;

            sycl::nd_range<2> launch{global, local};

            auto t2_start = steady_clock_t::now();

            for (int r = 0; r < repeats; ++r) {
                q.submit([&](handler& h) {
                    h.parallel_for(launch, [=](nd_item<2> item) {
                        auto gid = item.get_global_id();
                        std::size_t row = gid[0];
                        std::size_t col = gid[1];

                        if (row >= M || col >= N) {
                            return;
                        }

                        float acc = 0.0f;
                        for (std::size_t kk = 0; kk < K; ++kk) {
                            float a = dA[row * K + kk];
                            float b = dB[kk * N + col];
                            acc += a * b;
                        }
                        dC[row * N + col] = acc;
                    });
                });
                q.wait();
            }

            auto t2_end = steady_clock_t::now();
            auto compute_ms_total =
                std::chrono::duration<double, std::milli>(t2_end - t2_start).count();
            double compute_ms_avg = compute_ms_total / repeats;

            double gflops =
                (flops_per_gemm / (compute_ms_avg / 1e3)) / 1e9;

            bool ok = true;
            if (!validated) {
                // Copy back and validate once
                q.memcpy(hC.data(), dC, bytesC).wait();

                // Tiny CPU check on a small block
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
                validated = ok;
            }

            std::cout << "tile=(" << lx << "," << ly << ")"
                      << " | local_total=" << local_total
                      << " | groups=(" << groups_y << "," << groups_x << ")"
                      << " | Compute_avg=" << compute_ms_avg << " ms"
                      << " | GFLOPs=" << gflops
                      << " | ok=" << (validated && ok ? "true" : "false")
                      << std::endl;
        }

        free(dA, q);
        free(dB, q);
        free(dC, q);
    } catch (const sycl::exception& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
