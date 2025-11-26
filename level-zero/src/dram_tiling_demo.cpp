// dram_tiling_demo.cpp
// g++ -O3 -std=c++17 dram_tiling_demo.cpp -o dram_tiling_demo
// ./dram_tiling_demo

#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>

// 행렬을 1차원 배열로 저장한다고 가정 (row-major)
// A: (M x K), B: (K x N), C: (M x N)

// ---------------------------
// 타일링 안 한 버전 (naive)
// ---------------------------
void matmul_naive(const float* A, const float* B, float* C,
                  int M, int K, int N)
{
    // 단순 삼중 for 루프
    // DRAM(메인 메모리) 관점에서 보면:
    //  - A는 row 순서로 접근해서 꽤 괜찮지만
    //  - B는 열(column) 방향으로 점프하면서 접근 → 캐시 미스 증가
    //  - C는 row 순서로 쓰이긴 하지만, A/B를 자주 다시 DRAM에서 끌어옴
    // 즉, 캐시 재사용이 거의 안 되는 구조
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                // A(i,k), B(k,j)
                float a = A[i * K + k];
                float b = B[k * N + j];
                acc += a * b;
            }
            C[i * N + j] = acc;
        }
    }
}

// ---------------------------------
// 타일링 한 버전 (cache blocking)
// ---------------------------------
// BLOCK_SIZE(=타일 크기)를 기준으로
//  - A, B, C를 작은 블록(타일) 단위로 잘라서 연산
//  - 한 블록 안의 데이터는 L1/L2 캐시에 들어갈 확률이 높아서
//    DRAM 왕복을 줄이고 캐시 재사용을 극대화
void matmul_tiled(const float* A, const float* B, float* C,
                  int M, int K, int N, int BLOCK)
{
    // C 전체를 0으로 초기화 (부분 합을 쌓아갈 예정)
    for (int i = 0; i < M * N; ++i) {
        C[i] = 0.0f;
    }

    // i, j, k 세 방향 모두를 타일 단위로 순회
    // 바깥 루프: 큰 타일 단위로 이동 → DRAM에서 한 번 가져온 데이터를
    //            같은 타일 안에서 여러 번 재사용
    for (int ii = 0; ii < M; ii += BLOCK) {
        for (int jj = 0; jj < N; jj += BLOCK) {
            for (int kk = 0; kk < K; kk += BLOCK) {

                // 안쪽 루프: 실제 타일 내부 원소들을 곱셈
                // 이 구간에서 같은 A,B 타일이 계속 쓰이기 때문에
                //  - DRAM → 캐시로 올라온 데이터가
                //  - 캐시에서 여러 번 재사용됨
                int i_max = std::min(ii + BLOCK, M);
                int j_max = std::min(jj + BLOCK, N);
                int k_max = std::min(kk + BLOCK, K);

                for (int i = ii; i < i_max; ++i) {
                    for (int k = kk; k < k_max; ++k) {
                        float a = A[i * K + k]; // A(i,k) 한 번 읽어서
                        for (int j = jj; j < j_max; ++j) {
                            // 같은 a를 여러 C(i, j~j_max)에서 재사용
                            float b = B[k * N + j];      // B(k,j)
                            C[i * N + j] += a * b;
                        }
                    }
                }
            }
        }
    }
}

// 랜덤 행렬 채우기
void fill_random(std::vector<float>& v)
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : v) x = dist(rng);
}

// 시간 측정 도우미
template <typename F>
double measure_ms(F&& func)
{
    auto t0 = std::chrono::high_resolution_clock::now();
    func();
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> diff = t1 - t0;
    return diff.count();
}

int main(int argc, char** argv)
{
    const int M = 1024;
    const int K = 1024;
    const int N = 1024;
    const int BLOCK = 64;

    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C_naive(M * N);
    std::vector<float> C_tiled(M * N);

    fill_random(A);
    fill_random(B);

    bool run_naive = false;
    bool run_tiled = false;

    // 인자 없으면 둘 다 실행, "naive" or "tiled" 주면 하나만 실행
    if (argc < 2) {
        run_naive = true;
        run_tiled = true;
    } else {
        std::string mode = argv[1];
        if (mode == "naive") {
            run_naive = true;
        } else if (mode == "tiled") {
            run_tiled = true;
        } else {
            std::cerr << "Usage: " << argv[0] << " [naive|tiled]\n";
            return 1;
        }
    }

    if (run_naive) {
        double t_naive = measure_ms([&]() {
            matmul_naive(A.data(), B.data(), C_naive.data(), M, K, N);
        });
        std::cout << "[naive ] 시간: " << std::fixed << std::setprecision(3)
                  << t_naive << " ms\n";
    }

    if (run_tiled) {
        double t_tiled = measure_ms([&]() {
            matmul_tiled(A.data(), B.data(), C_tiled.data(), M, K, N, BLOCK);
        });
        std::cout << "[tiled ] 시간: " << std::fixed << std::setprecision(3)
                  << t_tiled << " ms (BLOCK=" << BLOCK << ")\n";
    }

    // 둘 다 돌렸을 때만 결과 차이 체크
    if (run_naive && run_tiled) {
        double diff = 0.0;
        for (int i = 0; i < M * N; ++i) {
            double d = static_cast<double>(C_naive[i]) - static_cast<double>(C_tiled[i]);
            diff += d * d;
        }
        std::cout << std::fixed << std::setprecision(10);
        std::cout << "[결과 L2 제곱차] " << diff << "\n";
        std::cout << "[결과 L2 노름 ] " << std::sqrt(diff) << "\n";
    }

    return 0;
}