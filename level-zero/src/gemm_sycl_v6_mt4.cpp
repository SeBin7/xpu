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

// Micro-tile per thread: 4 rows x 4 columns
static constexpr std::size_t MR = 4;   // rows per thread
static constexpr std::size_t NR = 4;   // columns per thread (vec<float,4>)

// Work-group layout
static constexpr std::size_t WG_LY = 8;   // local rows (thread grid)
static constexpr std::size_t WG_LX = 16;  // local "column-vector" dim

// Work-group tile in output C
static constexpr std::size_t TILE_M = MR * WG_LY;  // 4 * 8  = 32
static constexpr std::size_t TILE_N = NR * WG_LX;  // 4 * 16 = 64

// K blocking size
static constexpr std::size_t TILE_K = 32;          // can try 32 or 64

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

        std::cout << "=== GEMM v6 experimental (SLM + K-block + 4x4 micro-tile) ===\n";
        std::cout << "M=N=K=" << M << "\n";
        std::cout << "Micro-tile per thread: MR=" << MR
                  << " rows, NR=" << NR << " cols (vec<float,4>)\n";
        std::cout << "Work-group (WG_LY=" << WG_LY
                  << ", WG_LX=" << WG_LX << ")\n";
        std::cout << "TILE_M=" << TILE_M
                  << " TILE_N=" << TILE_N
                  << " TILE_K=" << TILE_K << "\n";

        // Sanity checks
        if (N % NR != 0) {
            std::cerr << "Error: N must be multiple of NR=" << NR << "\n";
            return 1;
        }
        if (M % TILE_M != 0 || N % TILE_N != 0 || K % TILE_K != 0) {
            std::cerr << "Error: M,N,K must be multiples of TILE_M,TILE_N,TILE_K\n";
            return 1;
        }

        std::size_t groups_y = M / TILE_M; // 1024 / 32 = 32
        std::size_t groups_x = N / TILE_N; // 1024 / 64 = 16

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
        // group (gy,gx) covers TILE_M x TILE_N output tile in C
        // local (ly,lx) is (WG_LY, WG_LX)
        sycl::range<2> local{WG_LY, WG_LX};                          // (8,16)
        sycl::range<2> global{groups_y * WG_LY, groups_x * WG_LX};   // (256,256)
        sycl::nd_range<2> launch{global, local};

        std::cout << "global=(" << global[0] << "," << global[1] << ")"
                  << " local=(" << local[0] << "," << local[1] << ")"
                  << " groups=(" << groups_y << "," << groups_x << ")\n";

        // FLOPs per GEMM: 2 * M * N * K
        double flops_per_gemm = 2.0 *
                                static_cast<double>(M) *
                                static_cast<double>(N) *
                                static_cast<double>(K);

        // Timed runs
        auto t2_start = steady_clock_t::now();

        for (int r = 0; r < repeats; ++r) {
            q.submit([&](sycl::handler& h) {
                // SLM tiles: A_tile[TILE_M x TILE_K], B_tile[TILE_K x TILE_N]
                sycl::local_accessor<float, 1> a_tile(
                    sycl::range<1>(TILE_M * TILE_K), h);
                sycl::local_accessor<float, 1> b_tile(
                    sycl::range<1>(TILE_K * TILE_N), h);

                h.parallel_for(launch, [=](sycl::nd_item<2> item) {
                    // Group indices
                    std::size_t grp_y = item.get_group(0); // 0..groups_y-1
                    std::size_t grp_x = item.get_group(1); // 0..groups_x-1

                    // Local indices
                    std::size_t lid_y = item.get_local_id(0); // 0..WG_LY-1
                    std::size_t lid_x = item.get_local_id(1); // 0..WG_LX-1

                    // Origin of this tile in C
                    std::size_t tile_row0 = grp_y * TILE_M; // starting row
                    std::size_t tile_col0 = grp_x * TILE_N; // starting col

                    // Thread's micro-tile origin in C
                    std::size_t row0 = tile_row0 + lid_y * MR;
                    std::size_t row1 = row0 + 1;
                    std::size_t row2 = row0 + 2;
                    std::size_t row3 = row0 + 3;

                    std::size_t col0 = tile_col0 + lid_x * NR;

                    if (row3 >= M || col0 + (NR - 1) >= N) {
                        return;
                    }

                    // Accumulators for 4x4 block
                    sycl::vec<float, NR> acc0(0.0f);
                    sycl::vec<float, NR> acc1(0.0f);
                    sycl::vec<float, NR> acc2(0.0f);
                    sycl::vec<float, NR> acc3(0.0f);

                    // K-blocking loop
                    for (std::size_t k0 = 0; k0 < K; k0 += TILE_K) {
                        // Cooperative load A_tile and B_tile into SLM
                        std::size_t local_size =
                            item.get_local_range(0) * item.get_local_range(1);
                        std::size_t lid_linear = item.get_local_linear_id();

                        // Load A_tile[TILE_M x TILE_K]
                            for (std::size_t idx = lid_linear;
                             idx < TILE_M * TILE_K;
                             idx += local_size) {
                            std::size_t r = idx / TILE_K;
                            std::size_t c = idx % TILE_K;

                            std::size_t a_row = tile_row0 + r;
                            std::size_t a_col = k0 + c;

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
                            std::size_t r = idx / TILE_N;
                            std::size_t c = idx % TILE_N;

                            std::size_t b_row = k0 + r;
                            std::size_t b_col = tile_col0 + c;

                            float val = 0.0f;
                            if (b_row < K && b_col < N) {
                                val = dB[b_row * N + b_col];
                            }
                            b_tile[idx] = val;
                        }

                        item.barrier(sycl::access::fence_space::local_space);

                        // Local row/col offsets inside the tile
                        std::size_t lr0 = lid_y * MR;       // 0..TILE_M-1
                        std::size_t lc0 = lid_x * NR;       // 0..TILE_N-1

                        // Compute on this K-block
                        #pragma unroll 4
                        for (std::size_t kk = 0; kk < TILE_K; ++kk) {
                            float a0 = a_tile[(lr0 + 0) * TILE_K + kk];
                            float a1 = a_tile[(lr0 + 1) * TILE_K + kk];
                            float a2 = a_tile[(lr0 + 2) * TILE_K + kk];
                            float a3 = a_tile[(lr0 + 3) * TILE_K + kk];

                            std::size_t b_row = kk;
                            std::size_t b_col0 = lc0;

                            const sycl::vec<float, NR>* bvec_ptr =
                                reinterpret_cast<const sycl::vec<float, NR>*>(
                                    &b_tile[b_row * TILE_N + b_col0]);

                            sycl::vec<float, NR> b = *bvec_ptr;

                            sycl::vec<float, NR> avec0(a0);
                            sycl::vec<float, NR> avec1(a1);
                            sycl::vec<float, NR> avec2(a2);
                            sycl::vec<float, NR> avec3(a3);

                            acc0 += avec0 * b;
                            acc1 += avec1 * b;
                            acc2 += avec2 * b;
                            acc3 += avec3 * b;
                        }

                        item.barrier(sycl::access::fence_space::local_space);
                    } // end for k0

                    // Store final 4x4 block to C
                    sycl::vec<float, NR>* cvec0_ptr =
                        reinterpret_cast<sycl::vec<float, NR>*>(
                            &dC[row0 * N + col0]);
                    sycl::vec<float, NR>* cvec1_ptr =
                        reinterpret_cast<sycl::vec<float, NR>*>(
                            &dC[row1 * N + col0]);
                    sycl::vec<float, NR>* cvec2_ptr =
                        reinterpret_cast<sycl::vec<float, NR>*>(
                            &dC[row2 * N + col0]);
                    sycl::vec<float, NR>* cvec3_ptr =
                        reinterpret_cast<sycl::vec<float, NR>*>(
                            &dC[row3 * N + col0]);

                    *cvec0_ptr = acc0;
                    *cvec1_ptr = acc1;
                    *cvec2_ptr = acc2;
                    *cvec3_ptr = acc3;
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
                  << " | TILE_M=" << TILE_M << " TILE_N=" << TILE_N
                  << " TILE_K=" << TILE_K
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
