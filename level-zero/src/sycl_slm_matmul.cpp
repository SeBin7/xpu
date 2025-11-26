// sycl_slm_matmul.cpp
// Build (oneAPI):
//   dpcpp -O3 -std=c++17 sycl_slm_matmul.cpp -o sycl_slm_matmul -fsycl
// Run:
//   ./sycl_slm_matmul

#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>

using namespace sycl;

// Fill matrix with random values
void fill_random(std::vector<float>& v) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : v) x = dist(rng);
}

// ------------------------------------
// 1) Naive SYCL matmul (no tiling)
// ------------------------------------
// Each work-item computes one C(row, col).
// For each k, it loads A(row, k) and B(k, col) directly from global memory.
void matmul_naive_sycl(queue& q,
                       float* A, float* B, float* C,
                       int N) {
    range<2> global{(size_t)N, (size_t)N};
    range<2> local{16, 16};  // arbitrary

    q.submit([&](handler& h) {
        h.parallel_for(
            nd_range<2>{global, local},
            [=](nd_item<2> it) {
                int row = it.get_global_id(0);
                int col = it.get_global_id(1);

                if (row >= N || col >= N) return;

                float acc = 0.0f;
                for (int k = 0; k < N; ++k) {
                    float a = A[row * N + k];  // global load
                    float b = B[k * N + col];  // global load
                    acc += a * b;
                }
                C[row * N + col] = acc;
            });
    }).wait();
}

// ------------------------------------------------------
// 2) Global-only tiled matmul (no SLM, cache-friendly)
// ------------------------------------------------------
// Idea:
//  - Still only uses global memory (no local_accessor).
//  - Reorders loops in "kk tiles" to make accesses more cache-friendly.
//  - Threads are grouped in tiles (work-groups) but rely on global + caches.
void matmul_tiled_global_sycl(queue& q,
                              float* A, float* B, float* C,
                              int N, int TILE) {
    range<2> global{(size_t)N, (size_t)N};
    range<2> local{(size_t)TILE, (size_t)TILE};

    q.submit([&](handler& h) {
        h.parallel_for(
            nd_range<2>{global, local},
            [=](nd_item<2> it) {
                int row = it.get_global_id(0);
                int col = it.get_global_id(1);

                if (row >= N || col >= N) return;

                float acc = 0.0f;

                // k-dimension is processed in tiles [kk, kk+TILE)
                // This is similar to DRAM tiling on CPU:
                //  - better spatial locality
                //  - hardware caches can reuse loaded data
                for (int kk = 0; kk < N; kk += TILE) {
                    int k_end = kk + TILE;
                    if (k_end > N) k_end = N;

                    for (int k = kk; k < k_end; ++k) {
                        float a = A[row * N + k];  // still global load
                        float b = B[k * N + col];  // still global load
                        acc += a * b;
                    }
                }

                C[row * N + col] = acc;
            });
    }).wait();
}

// ---------------------------------------------
// 3) SLM (local memory) tiled matmul
// ---------------------------------------------
//  - Uses local_accessor as an explicit on-chip scratchpad.
//  - Each work-group loads a TILE x TILE block of A and B into SLM,
//    then reuses it multiple times before going back to global memory.
void matmul_slm_sycl(queue& q,
                     float* A, float* B, float* C,
                     int N, int TILE) {
    range<2> global{(size_t)N, (size_t)N};
    range<2> local{(size_t)TILE, (size_t)TILE};

    q.submit([&](handler& h) {
        // Shared Local Memory tiles (SLM)
        local_accessor<float, 2> A_tile{{(size_t)TILE, (size_t)TILE}, h};
        local_accessor<float, 2> B_tile{{(size_t)TILE, (size_t)TILE}, h};

        h.parallel_for(
            nd_range<2>{global, local},
            [=](nd_item<2> it) {
                int global_row = it.get_global_id(0);
                int global_col = it.get_global_id(1);
                int local_row  = it.get_local_id(0);
                int local_col  = it.get_local_id(1);

                if (global_row >= N || global_col >= N) return;

                float acc = 0.0f;

                // k dimension is processed in tiles [kk, kk+TILE)
                for (int kk = 0; kk < N; kk += TILE) {
                    // 1) Load one TILE x TILE block of A and B into SLM
                    int a_row = global_row;
                    int a_col = kk + local_col;

                    int b_row = kk + local_row;
                    int b_col = global_col;

                    if (a_row < N && a_col < N) {
                        A_tile[local_row][local_col] = A[a_row * N + a_col];
                    } else {
                        A_tile[local_row][local_col] = 0.0f;
                    }

                    if (b_row < N && b_col < N) {
                        B_tile[local_row][local_col] = B[b_row * N + b_col];
                    } else {
                        B_tile[local_row][local_col] = 0.0f;
                    }

                    // Synchronize all work-items in the group
                    it.barrier(access::fence_space::local_space);

                    // 2) Compute using SLM tiles (no more global loads here)
                    for (int k = 0; k < TILE; ++k) {
                        acc += A_tile[local_row][k] * B_tile[k][local_col];
                    }

                    // Ensure all threads finish using current tile before overwriting it
                    it.barrier(access::fence_space::local_space);
                }

                C[global_row * N + global_col] = acc;
            });
    }).wait();
}

int main() {
    const int N    = 1024;
    const int TILE = 16;

    std::cout << "[INFO] N = " << N << ", TILE = " << TILE << "\n";

    std::vector<float> A(N * N);
    std::vector<float> B(N * N);
    std::vector<float> C_naive(N * N);
    std::vector<float> C_tiled(N * N);
    std::vector<float> C_slm(N * N);

    fill_random(A);
    fill_random(B);

    queue q{gpu_selector_v};
    std::cout << "[INFO] Using device: "
              << q.get_device().get_info<info::device::name>() << "\n";

    float* dA = malloc_device<float>(N * N, q);
    float* dB = malloc_device<float>(N * N, q);
    float* dC = malloc_device<float>(N * N, q);

    q.memcpy(dA, A.data(), sizeof(float) * N * N).wait();
    q.memcpy(dB, B.data(), sizeof(float) * N * N).wait();

    // 1) naive
    auto t0 = std::chrono::high_resolution_clock::now();
    matmul_naive_sycl(q, dA, dB, dC, N);
    auto t1 = std::chrono::high_resolution_clock::now();
    q.memcpy(C_naive.data(), dC, sizeof(float) * N * N).wait();
    auto t2 = std::chrono::high_resolution_clock::now();

    // 2) global-only tiled
    auto t3 = std::chrono::high_resolution_clock::now();
    matmul_tiled_global_sycl(q, dA, dB, dC, N, TILE);
    auto t4 = std::chrono::high_resolution_clock::now();
    q.memcpy(C_tiled.data(), dC, sizeof(float) * N * N).wait();
    auto t5 = std::chrono::high_resolution_clock::now();

    // 3) SLM tiled
    auto t6 = std::chrono::high_resolution_clock::now();
    matmul_slm_sycl(q, dA, dB, dC, N, TILE);
    auto t7 = std::chrono::high_resolution_clock::now();
    q.memcpy(C_slm.data(), dC, sizeof(float) * N * N).wait();
    auto t8 = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> naive_kernel = t1 - t0;
    std::chrono::duration<double, std::milli> naive_total  = t2 - t0;

    std::chrono::duration<double, std::milli> tiled_kernel = t4 - t3;
    std::chrono::duration<double, std::milli> tiled_total  = t5 - t3;

    std::chrono::duration<double, std::milli> slm_kernel   = t7 - t6;
    std::chrono::duration<double, std::milli> slm_total    = t8 - t6;

    // Compare results
    double diff_tiled = 0.0;
    double diff_slm   = 0.0;
    for (int i = 0; i < N * N; ++i) {
        double d1 = (double)C_naive[i] - (double)C_tiled[i];
        double d2 = (double)C_naive[i] - (double)C_slm[i];
        diff_tiled += d1 * d1;
        diff_slm   += d2 * d2;
    }

    std::cout << std::fixed;
    std::cout << "[naive       ] kernel ms = " << naive_kernel.count()
              << ", total ms = " << naive_total.count() << "\n";
    std::cout << "[tiled-global] kernel ms = " << tiled_kernel.count()
              << ", total ms = " << tiled_total.count() << "\n";
    std::cout << "[tiled+SLM   ] kernel ms = " << slm_kernel.count()
              << ", total ms = " << slm_total.count() << "\n";

    std::cout << "[L2 diff^2 naive vs tiled-global] = " << diff_tiled << "\n";
    std::cout << "[L2 diff^2 naive vs tiled+SLM   ] = " << diff_slm   << "\n";

    free(dA, q);
    free(dB, q);
    free(dC, q);

    return 0;
}
