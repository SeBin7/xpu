#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>

int main(int argc, char** argv) {
    using namespace sycl;
    using clock_t = std::chrono::steady_clock;

    // Default matrix sizes: C[M x N] = A[M x K] * B[K x N]
    std::size_t M = 1024;
    std::size_t N = 1024;
    std::size_t K = 1024;

    // Work-group (local) size: (ly, lx) == (Y, X)
    std::size_t lx = 16;  // local x (columns)
    std::size_t ly = 16;  // local y (rows)

    int repeats = 10;

    // Simple CLI: --M, --N, --K, --lx, --ly, --repeats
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

    if (lx == 0 || ly == 0) {
        std::cerr << "Invalid local size (zero)" << std::endl;
        return 1;
    }

    try {
        queue q{gpu_selector_v};

        std::cout << "Device: "
                  << q.get_device().get_info<info::device::name>()
                  << std::endl;

        // 2D work-group: (ly, lx)
        range<2> local{ly, lx};  // (rows, cols) per group

        // Global range rounded up to multiple of local
        auto round_up = [](std::size_t x, std::size_t m) {
            return ((x + m - 1) / m) * m;
        };

        range<2> global{
            round_up(M, ly),
            round_up(N, lx)
        };

        std::size_t groups_y = global[0] / ly;
        std::size_t groups_x = global[1] / lx;

        std::cout << "M=" << M << " N=" << N << " K=" << K << std::endl;
        std::cout << "local=(" << lx << "," << ly << ")"
                  << " | groups=(" << groups_y << "," << groups_x << ")"
                  << std::endl;

        // Host buffers (row-major)
        std::vector<float> hA(M * K);
        std::vector<float> hB(K * N);
        std::vector<float> hC(M * N);

        // Initialize A, B with some values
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

        // USM device allocations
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

        // ------------ H2D ------------
        auto t0 = clock_t::now();
        q.memcpy(dA, hA.data(), bytesA);
        q.memcpy(dB, hB.data(), bytesB);
        q.wait();
        auto t1 = clock_t::now();

        // ------------ Compute (repeats) ------------
        auto t2_start = clock_t::now();

        nd_range<2> launch{global, local};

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
                        float a = dA[row * K + kk];   // row-major A
                        float b = dB[kk * N + col];   // row-major B
                        acc += a * b;
                    }
                    dC[row * N + col] = acc;
                });
            });
            q.wait();
        }

        auto t2_end = clock_t::now();

        // ------------ D2H ------------
        auto t3 = clock_t::now();
        q.memcpy(hC.data(), dC, bytesC);
        q.wait();
        auto t4 = clock_t::now();

        // Validate with a tiny CPU check (partial)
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
                    goto done_check;
                }
            }
        }
    done_check:;

        auto h2d_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        auto compute_ms_total =
            std::chrono::duration<double, std::milli>(t2_end - t2_start).count();
        auto d2h_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();

        double compute_ms_avg = compute_ms_total / repeats;

        std::cout << "[RESULT] ok=" << (ok ? "true" : "false")
                  << " | M=" << M << " N=" << N << " K=" << K
                  << " | local=(" << lx << "," << ly << ")"
                  << " | groups=(" << groups_y << "," << groups_x << ")"
                  << " | H2D=" << h2d_ms << " ms"
                  << " | Compute_avg=" << compute_ms_avg << " ms"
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
