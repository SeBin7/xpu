// matmul_bench.cu
// Compile: nvcc -O3 -arch=sm_61 matmul_bench.cu -o matmul_bench

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#ifndef TILE
#define TILE 48
#endif

// Simple error check macro
#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Naive kernel: one thread computes one C element, no tiling
__global__ void matmul_naive(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < N; ++k) {
        acc += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

// Tiled shared-memory + unrolled k-loop
// (각 블록이 TILE x TILE 타일을 계산, shared 메모리로 A,B 타일을 캐시)
__global__ void matmul_smem_unroll(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;

    int numTiles = (N + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;

        // Load tiles into shared memory (with bounds check)
        As[threadIdx.y][threadIdx.x] =
            (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        __syncthreads();

        // Unroll k-loop over the tile dimension
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

// Host reference for verification
void matmul_host(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < N; ++k) {
                acc += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

float l2_diff_sq(const float* X, const float* Y, int N) {
    double acc = 0.0;
    int size = N * N;
    for (int i = 0; i < size; ++i) {
        double d = static_cast<double>(X[i]) - static_cast<double>(Y[i]);
        acc += d * d;
    }
    return static_cast<float>(acc);
}

float run_kernel(dim3 grid, dim3 block,
                 int iters,
                 void (*kernel)(const float*, const float*, float*, int),
                 const float* dA, const float* dB, float* dC,
                 int N) {
    // This wrapper is only for function pointer type compatibility,
    // but kernels have different types in CUDA. Instead, we will
    // use lambdas below (with cudaLaunchKernel).
    (void)grid; (void)block; (void)iters; (void)kernel;
    (void)dA; (void)dB; (void)dC; (void)N;
    return 0.0f;
}

template <typename Kernel>
float benchmark_kernel(const char* name,
                       Kernel k,
                       dim3 grid, dim3 block,
                       float* dA, float* dB, float* dC,
                       int N, int iters) {
    // Warm-up
    for (int i = 0; i < 3; ++i) {
        k<<<grid, block>>>(dA, dB, dC, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        k<<<grid, block>>>(dA, dB, dC, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    float avg = ms / iters;
    std::printf("[%s] kernel avg = %.6f ms (iters=%d)\n", name, avg, iters);
    return avg;
}

int main(int argc, char** argv) {
    int N = 1024;
    int iters = 10;

    for (int i = 1; i < argc; ++i) {
        if (std::sscanf(argv[i], "--N=%d", &N) == 1) continue;
        if (std::sscanf(argv[i], "--iters=%d", &iters) == 1) continue;
    }

    std::printf("[INFO] N = %d, iters = %d, TILE = %d\n", N, iters, TILE);

    size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
    float* hA = (float*)std::malloc(bytes);
    float* hB = (float*)std::malloc(bytes);
    float* hC_ref = (float*)std::malloc(bytes);
    float* hC_naive = (float*)std::malloc(bytes);
    float* hC_opt = (float*)std::malloc(bytes);

    if (!hA || !hB || !hC_ref || !hC_naive || !hC_opt) {
        std::fprintf(stderr, "Host malloc failed\n");
        return EXIT_FAILURE;
    }

    // Initialize matrices with simple values
    for (int i = 0; i < N * N; ++i) {
        hA[i] = static_cast<float>((i % 17) - 8);
        hB[i] = static_cast<float>(((i * 3) % 13) - 6);
    }

    // Host reference
    std::puts("[INFO] Computing host reference...");
    matmul_host(hA, hB, hC_ref, N);

    float *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, bytes));
    CHECK_CUDA(cudaMalloc(&dB, bytes));
    CHECK_CUDA(cudaMalloc(&dC, bytes));

    CHECK_CUDA(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    std::puts("[INFO] Running kernels...");

    float t_naive = benchmark_kernel("naive",
                                     matmul_naive,
                                     grid, block,
                                     dA, dB, dC,
                                     N, iters);

    CHECK_CUDA(cudaMemcpy(hC_naive, dC, bytes, cudaMemcpyDeviceToHost));

    float t_opt = benchmark_kernel("smem+unroll",
                                   matmul_smem_unroll,
                                   grid, block,
                                   dA, dB, dC,
                                   N, iters);

    CHECK_CUDA(cudaMemcpy(hC_opt, dC, bytes, cudaMemcpyDeviceToHost));

    // Verify
    float diff_naive = l2_diff_sq(hC_ref, hC_naive, N);
    float diff_opt   = l2_diff_sq(hC_ref, hC_opt, N);

    std::printf("[L2 diff^2 host vs naive] = %.6f\n", diff_naive);
    std::printf("[L2 diff^2 host vs opt  ] = %.6f\n", diff_opt);

    std::printf("[speedup opt vs naive] = %.3fx\n", t_naive / t_opt);

    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dC));

    std::free(hA);
    std::free(hB);
    std::free(hC_ref);
    std::free(hC_naive);
    std::free(hC_opt);

    return 0;
}
