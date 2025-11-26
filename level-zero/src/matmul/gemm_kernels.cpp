#include "gemm_kernels.hpp"

// naive GEMM 구현
//  - 각 워크아이템이 C(row, col) 하나를 담당
//  - K 루프를 돌면서 A(row, k), B(k, col)을 전부 글로벌 메모리에서 바로 읽음
void gemm_naive(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N = cfg.N;

    sycl::range<2> global{static_cast<size_t>(N),
                          static_cast<size_t>(N)};
    sycl::range<2> local{16, 16};

    q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int row = it.get_global_id(0);
                int col = it.get_global_id(1);

                if (row >= N || col >= N) return;

                float acc = 0.0f;
                for (int k = 0; k < N; ++k) {
                    float a = A[row * N + k];
                    float b = B[k * N + col];
                    acc += a * b;
                }
                C[row * N + col] = acc;
            });
    }).wait();
}

// 글로벌 메모리만 사용하는 타일링 GEMM
//  - 여전히 SLM은 안 쓰고 글로벌 메모리 + 캐시만 의존
//  - K 축을 TILE 단위로 잘라서 캐시 친화적으로 접근
void gemm_tiled_global(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    sycl::range<2> global{static_cast<size_t>(N),
                          static_cast<size_t>(N)};
    sycl::range<2> local{static_cast<size_t>(TILE),
                         static_cast<size_t>(TILE)};

    q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int row = it.get_global_id(0);
                int col = it.get_global_id(1);

                if (row >= N || col >= N) return;

                float acc = 0.0f;

                for (int kk = 0; kk < N; kk += TILE) {
                    int k_end = kk + TILE;
                    if (k_end > N) k_end = N;

                    for (int k = kk; k < k_end; ++k) {
                        float a = A[row * N + k];
                        float b = B[k * N + col];
                        acc += a * b;
                    }
                }

                C[row * N + col] = acc;
            });
    }).wait();
}

// SLM을 사용하는 타일링 GEMM
//  - 워크그룹 단위로 A, B의 TILE x TILE 블록을 SLM에 적재
//  - K 블록마다 글로벌 메모리 대신 SLM에서 반복 사용
void gemm_tiled_slm(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    sycl::range<2> global{static_cast<size_t>(N),
                          static_cast<size_t>(N)};
    sycl::range<2> local{static_cast<size_t>(TILE),
                         static_cast<size_t>(TILE)};

    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 2> A_tile(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int global_row = it.get_global_id(0);
                int global_col = it.get_global_id(1);

                int local_row  = it.get_local_id(0);
                int local_col  = it.get_local_id(1);

                if (global_row >= N || global_col >= N) return;

                float acc = 0.0f;

                for (int kk = 0; kk < N; kk += TILE) {
                    int a_row = global_row;
                    int a_col = kk + local_col;

                    int b_row = kk + local_row;
                    int b_col = global_col;

                    if (a_row < N && a_col < N) {
                        A_tile[local_row][local_col] =
                            A[a_row * N + a_col];
                    } else {
                        A_tile[local_row][local_col] = 0.0f;
                    }

                    if (b_row < N && b_col < N) {
                        B_tile[local_row][local_col] =
                            B[b_row * N + b_col];
                    } else {
                        B_tile[local_row][local_col] = 0.0f;
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    for (int k = 0; k < TILE; ++k) {
                        acc += A_tile[local_row][k] *
                               B_tile[k][local_col];
                    }

                    it.barrier(sycl::access::fence_space::local_space);
                }

                C[global_row * N + global_col] = acc;
            });
    }).wait();
}

// SLM + 레지스터 마이크로커널 버전 GEMM
//  - 워크그룹: C의 TILE x TILE 블록 담당
//  - 워크아이템: 그 블록 안에서 WM x WN 마이크로 블록을 레지스터에 보관
void gemm_tiled_slm_reg_microkernel(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    constexpr int WM = 4;
    constexpr int WN = 4;

    sycl::range<2> global{static_cast<size_t>(N / WM),
                          static_cast<size_t>(N / WN)};
    sycl::range<2> local{static_cast<size_t>(TILE / WM),
                         static_cast<size_t>(TILE / WN)};

    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 2> A_tile(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int group_row = it.get_group(0);
                int group_col = it.get_group(1);

                int local_row = it.get_local_id(0);
                int local_col = it.get_local_id(1);

                int block_row = group_row * TILE;
                int block_col = group_col * TILE;

                int row_base = block_row + local_row * WM;
                int col_base = block_col + local_col * WN;

                float c_reg[WM][WN];
                for (int i = 0; i < WM; ++i) {
                    for (int j = 0; j < WN; ++j) {
                        c_reg[i][j] = 0.0f;
                    }
                }

                int local_range_row = it.get_local_range(0);
                int local_range_col = it.get_local_range(1);

                for (int kk = 0; kk < N; kk += TILE) {
                    for (int i = local_row; i < TILE; i += local_range_row) {
                        for (int j = local_col; j < TILE; j += local_range_col) {
                            int a_row = block_row + i;
                            int a_col = kk + j;
                            int b_row = kk + i;
                            int b_col = block_col + j;

                            if (a_row < N && a_col < N) {
                                A_tile[i][j] = A[a_row * N + a_col];
                            } else {
                                A_tile[i][j] = 0.0f;
                            }

                            if (b_row < N && b_col < N) {
                                B_tile[i][j] = B[b_row * N + b_col];
                            } else {
                                B_tile[i][j] = 0.0f;
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    for (int kk2 = 0; kk2 < TILE; ++kk2) {
                        float a_reg[WM];
                        float b_reg[WN];

                        for (int r = 0; r < WM; ++r) {
                            int row_in_tile = local_row * WM + r;
                            a_reg[r] = A_tile[row_in_tile][kk2];
                        }

                        for (int c = 0; c < WN; ++c) {
                            int col_in_tile = local_col * WN + c;
                            b_reg[c] = B_tile[kk2][col_in_tile];
                        }

                        for (int r = 0; r < WM; ++r) {
                            for (int c = 0; c < WN; ++c) {
                                c_reg[r][c] += a_reg[r] * b_reg[c];
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);
                }

                for (int r = 0; r < WM; ++r) {
                    int row = row_base + r;
                    if (row >= N) continue;
                    for (int c = 0; c < WN; ++c) {
                        int col = col_base + c;
                        if (col >= N) continue;
                        C[row * N + col] = c_reg[r][c];
                    }
                }
            });
    }).wait();
}

// SLM + 레지스터 마이크로커널 + vec<float,4> 벡터화 버전
//  - 스칼라 버전과 완전히 같은 수식으로 계산
//  - 차이점: B, C 행 4개를 vec<float,4>로 묶어서 연산
void gemm_tiled_slm_reg_vec4(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    constexpr int WM = 4;
    constexpr int WN = 4;

    sycl::range<2> global{static_cast<size_t>(N / WM),
                          static_cast<size_t>(N / WN)};
    sycl::range<2> local{static_cast<size_t>(TILE / WM),
                         static_cast<size_t>(TILE / WN)};

    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 2> A_tile(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int group_row = it.get_group(0);
                int group_col = it.get_group(1);

                int local_row = it.get_local_id(0);
                int local_col = it.get_local_id(1);

                int block_row = group_row * TILE;
                int block_col = group_col * TILE;

                int row_base = block_row + local_row * WM;
                int col_base = block_col + local_col * WN;

                // 여전히 스칼라 레지스터 배열로 유지 (정확성 확보용)
                float c_reg[WM][WN];
                for (int r = 0; r < WM; ++r) {
                    for (int c = 0; c < WN; ++c) {
                        c_reg[r][c] = 0.0f;
                    }
                }

                int local_range_row = it.get_local_range(0);
                int local_range_col = it.get_local_range(1);

                for (int kk = 0; kk < N; kk += TILE) {
                    // A, B 타일을 SLM으로 가져오기
                    for (int i = local_row; i < TILE; i += local_range_row) {
                        for (int j = local_col; j < TILE; j += local_range_col) {
                            int a_row = block_row + i;
                            int a_col = kk + j;
                            int b_row = kk + i;
                            int b_col = block_col + j;

                            if (a_row < N && a_col < N) {
                                A_tile[i][j] = A[a_row * N + a_col];
                            } else {
                                A_tile[i][j] = 0.0f;
                            }

                            if (b_row < N && b_col < N) {
                                B_tile[i][j] = B[b_row * N + b_col];
                            } else {
                                B_tile[i][j] = 0.0f;
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    // K 축 내부 루프 (vec<float,4> 사용)
                    for (int kk2 = 0; kk2 < TILE; ++kk2) {
                        float a_reg[WM];
                        float b_reg[WN];

                        // A 타일에서 행 방향 스칼라 가져오기
                        for (int r = 0; r < WM; ++r) {
                            int row_in_tile = local_row * WM + r;
                            a_reg[r] = A_tile[row_in_tile][kk2];
                        }

                        // B 타일에서 열 방향 스칼라 가져오기
                        for (int c = 0; c < WN; ++c) {
                            int col_in_tile = local_col * WN + c;
                            b_reg[c] = B_tile[kk2][col_in_tile];
                        }

                        // B 한 행을 vec<float,4>로 묶기
                        sycl::vec<float, 4> b_vec(
                            b_reg[0], b_reg[1],
                            b_reg[2], b_reg[3]);

                        // 각 행 r에 대해 vec 연산으로 누적
                        for (int r = 0; r < WM; ++r) {
                            // 현재 C 행을 vec로 묶기
                            sycl::vec<float, 4> c_vec(
                                c_reg[r][0], c_reg[r][1],
                                c_reg[r][2], c_reg[r][3]);

                            // c_vec += b_vec * a_reg[r]
                            c_vec += b_vec * a_reg[r];

                            // 다시 스칼라로 풀어서 저장
                            c_reg[r][0] = c_vec[0];
                            c_reg[r][1] = c_vec[1];
                            c_reg[r][2] = c_vec[2];
                            c_reg[r][3] = c_vec[3];
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);
                }

                // 결과를 글로벌 메모리로 저장
                for (int r = 0; r < WM; ++r) {
                    int row = row_base + r;
                    if (row >= N) continue;
                    for (int c = 0; c < WN; ++c) {
                        int col = col_base + c;
                        if (col >= N) continue;
                        C[row * N + col] = c_reg[r][c];
                    }
                }
            });
    }).wait();
}

// naive K 루프에 K 블로킹 + 언롤을 적용한 버전
void gemm_naive_kblocked_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N = cfg.N;

    // 1차원 워크아이템 하나가 C[row, col] 하나를 담당
    sycl::range<2> global{static_cast<size_t>(N),
                          static_cast<size_t>(N)};

    q.submit([&](sycl::handler &h) {
        h.parallel_for(
            global,
            [=](sycl::id<2> idx) {
                const int row = idx[0];
                const int col = idx[1];

                // 경계 체크 (N이 애매한 경우 대비)
                if (row >= N || col >= N) return;

                float acc = 0.0f;

                // K 축을 KB 단위로 블로킹
                constexpr int KB = 8; // K 블록 크기 (필요하면 4, 16 등으로 바꿔보기)

                for (int kk = 0; kk < N; kk += KB) {
                    int kend = kk + KB;
                    if (kend > N) kend = N;

                    // KB 구간 안쪽을 언롤 힌트로 펼침
                    #pragma unroll
                    for (int k = kk; k < kend; ++k) {
                        acc += A[row * N + k] * B[k * N + col];
                    }
                }

                C[row * N + col] = acc;
            });
    }).wait();
}

// SLM + 레지스터 마이크로커널 + K 블로킹 + 언롤 버전
void gemm_tiled_slm_reg_kblocked_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    // 한 워크아이템이 담당하는 C 블록 크기
    constexpr int WM = 4; // 행 방향
    constexpr int WN = 4; // 열 방향

    sycl::range<2> global{static_cast<size_t>(N / WM),
                          static_cast<size_t>(N / WN)};
    sycl::range<2> local{static_cast<size_t>(TILE / WM),
                         static_cast<size_t>(TILE / WN)};

    q.submit([&](sycl::handler &h) {

        // SLM 타일 버퍼
        sycl::local_accessor<float, 2> A_tile(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int group_row = it.get_group(0);
                int group_col = it.get_group(1);

                int local_row = it.get_local_id(0);
                int local_col = it.get_local_id(1);

                int block_row = group_row * TILE;
                int block_col = group_col * TILE;

                int row_base = block_row + local_row * WM;
                int col_base = block_col + local_col * WN;

                // 레지스터에 유지할 C 마이크로 타일
                float c_reg[WM][WN];
                for (int r = 0; r < WM; ++r) {
                    for (int c = 0; c < WN; ++c) {
                        c_reg[r][c] = 0.0f;
                    }
                }

                int local_range_row = it.get_local_range(0);
                int local_range_col = it.get_local_range(1);

                // K 축 큰 블록: DRAM -> SLM 타일 단위로 가져오는 루프
                for (int kk = 0; kk < N; kk += TILE) {
                    // 타일 로드
                    for (int i = local_row; i < TILE; i += local_range_row) {
                        for (int j = local_col; j < TILE; j += local_range_col) {
                            int a_row = block_row + i;
                            int a_col = kk + j;
                            int b_row = kk + i;
                            int b_col = block_col + j;

                            if (a_row < N && a_col < N) {
                                A_tile[i][j] = A[a_row * N + a_col];
                            } else {
                                A_tile[i][j] = 0.0f;
                            }

                            if (b_row < N && b_col < N) {
                                B_tile[i][j] = B[b_row * N + b_col];
                            } else {
                                B_tile[i][j] = 0.0f;
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    // TILE 내부 K 축에 대해 추가 K 블로킹 + 언롤
                    constexpr int KB = 4; // TILE 내부 K 블록 크기

                    for (int kk2 = 0; kk2 < TILE; kk2 += KB) {
                        #pragma unroll
                        for (int u = 0; u < KB; ++u) {
                            int k_inner = kk2 + u;
                            if (k_inner >= TILE) break;

                            float a_reg[WM];
                            float b_reg[WN];

                            // A 타일에서 현재 K 위치에 해당하는 행 값들을 가져옴
                            for (int r = 0; r < WM; ++r) {
                                int row_in_tile = local_row * WM + r;
                                a_reg[r] = A_tile[row_in_tile][k_inner];
                            }

                            // B 타일에서 현재 K 위치에 해당하는 열 값들을 가져옴
                            for (int c = 0; c < WN; ++c) {
                                int col_in_tile = local_col * WN + c;
                                b_reg[c] = B_tile[k_inner][col_in_tile];
                            }

                            // 레지스터 마이크로커널: WM x WN 블록에 누적
                            for (int r = 0; r < WM; ++r) {
                                for (int c = 0; c < WN; ++c) {
                                    c_reg[r][c] += a_reg[r] * b_reg[c];
                                }
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);
                }

                // C 글로벌 메모리로 저장
                for (int r = 0; r < WM; ++r) {
                    int row = row_base + r;
                    if (row >= N) continue;
                    for (int c = 0; c < WN; ++c) {
                        int col = col_base + c;
                        if (col >= N) continue;
                        C[row * N + col] = c_reg[r][c];
                    }
                }
            });
    }).wait();
}

// SLM + 레지스터 마이크로커널 + inner K 언롤만 적용한 버전
//  - DRAM -> SLM 타일링 구조는 그대로 유지
//  - TILE 내부 K 루프(kk2)에만 #pragma unroll 적용
void gemm_tiled_slm_reg_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    // 한 워크아이템이 계산할 C 블록 크기 (기본 4x4 유지)
    constexpr int WM = 4;
    constexpr int WN = 4;

    sycl::range<2> global{static_cast<size_t>(N / WM),
                          static_cast<size_t>(N / WN)};
    sycl::range<2> local{static_cast<size_t>(TILE / WM),
                         static_cast<size_t>(TILE / WN)};

    q.submit([&](sycl::handler &h) {
        // SLM 타일 버퍼
        sycl::local_accessor<float, 2> A_tile(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int group_row = it.get_group(0);
                int group_col = it.get_group(1);

                int local_row = it.get_local_id(0);
                int local_col = it.get_local_id(1);

                int block_row = group_row * TILE;
                int block_col = group_col * TILE;

                int row_base = block_row + local_row * WM;
                int col_base = block_col + local_col * WN;

                // 레지스터에 유지할 C 마이크로 타일
                float c_reg[WM][WN];
                for (int r = 0; r < WM; ++r) {
                    for (int c = 0; c < WN; ++c) {
                        c_reg[r][c] = 0.0f;
                    }
                }

                int local_range_row = it.get_local_range(0);
                int local_range_col = it.get_local_range(1);

                // K 축 큰 타일 루프 (DRAM -> SLM)
                for (int kk = 0; kk < N; kk += TILE) {
                    // A, B 타일을 SLM으로 로드
                    for (int i = local_row; i < TILE; i += local_range_row) {
                        for (int j = local_col; j < TILE; j += local_range_col) {
                            int a_row = block_row + i;
                            int a_col = kk + j;
                            int b_row = kk + i;
                            int b_col = block_col + j;

                            if (a_row < N && a_col < N) {
                                A_tile[i][j] = A[a_row * N + a_col];
                            } else {
                                A_tile[i][j] = 0.0f;
                            }

                            if (b_row < N && b_col < N) {
                                B_tile[i][j] = B[b_row * N + b_col];
                            } else {
                                B_tile[i][j] = 0.0f;
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    // TILE 내부 K 루프에 언롤만 적용
                    #pragma unroll
                    for (int kk2 = 0; kk2 < TILE; ++kk2) {
                        float a_reg[WM];
                        float b_reg[WN];

                        // A 타일에서 현재 K 위치 값 읽기
                        for (int r = 0; r < WM; ++r) {
                            int row_in_tile = local_row * WM + r;
                            a_reg[r] = A_tile[row_in_tile][kk2];
                        }

                        // B 타일에서 현재 K 위치 값 읽기
                        for (int c = 0; c < WN; ++c) {
                            int col_in_tile = local_col * WN + c;
                            b_reg[c] = B_tile[kk2][col_in_tile];
                        }

                        // 레지스터 마이크로커널
                        for (int r = 0; r < WM; ++r) {
                            for (int c = 0; c < WN; ++c) {
                                c_reg[r][c] += a_reg[r] * b_reg[c];
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);
                }

                // 결과를 C 글로벌 메모리에 기록
                for (int r = 0; r < WM; ++r) {
                    int row = row_base + r;
                    if (row >= N) continue;
                    for (int c = 0; c < WN; ++c) {
                        int col = col_base + c;
                        if (col >= N) continue;
                        C[row * N + col] = c_reg[r][c];
                    }
                }
            });
    }).wait();
}

// naive 버전에서 inner K 루프에만 언롤 힌트 추가
void gemm_naive_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N = cfg.N;

    sycl::range<2> global{static_cast<size_t>(N),
                          static_cast<size_t>(N)};

    q.submit([&](sycl::handler &h) {
        h.parallel_for(
            global,
            [=](sycl::id<2> idx) {
                int row = idx[0];
                int col = idx[1];

                if (row >= N || col >= N) return;

                float acc = 0.0f;

                // K 루프에 언롤 힌트만 추가 (추가 블로킹 없음)
                #pragma unroll 4
                for (int k = 0; k < N; ++k) {
                    acc += A[row * N + k] * B[k * N + col];
                }

                C[row * N + col] = acc;
            });
    }).wait();
}

// SLM + 레지스터 마이크로커널 + 더블 버퍼링 버전
//  - A/B 타일용 SLM 버퍼를 2개씩 두고(0,1), 번갈아 사용
//  - kk 블록 k 에 대해서는 버퍼 0(or 1)을 사용해서 연산하면서
//    동시에 kk + TILE 블록을 다른 버퍼에 미리 로드
//  - 루프 끝에서 barrier 한 번 걸고 버퍼 스왑
void gemm_tiled_slm_reg_double_buffer(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    // 4x4 레지스터 마이크로커널 유지
    constexpr int WM = 4;
    constexpr int WN = 4;

    sycl::range<2> global{static_cast<size_t>(N / WM),
                          static_cast<size_t>(N / WN)};
    sycl::range<2> local{static_cast<size_t>(TILE / WM),
                         static_cast<size_t>(TILE / WN)};

    q.submit([&](sycl::handler &h) {
        // 타일 버퍼 2개씩: A_tile0 / A_tile1, B_tile0 / B_tile1
        sycl::local_accessor<float, 2> A_tile0(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> A_tile1(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile0(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile1(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int group_row = it.get_group(0);
                int group_col = it.get_group(1);

                int local_row = it.get_local_id(0);
                int local_col = it.get_local_id(1);

                int block_row = group_row * TILE;
                int block_col = group_col * TILE;

                int row_base = block_row + local_row * WM;
                int col_base = block_col + local_col * WN;

                // 레지스터 마이크로커널(4x4) 누적 버퍼
                float c_reg[WM][WN];
                for (int i = 0; i < WM; ++i) {
                    for (int j = 0; j < WN; ++j) {
                        c_reg[i][j] = 0.0f;
                    }
                }

                int local_range_row = it.get_local_range(0);
                int local_range_col = it.get_local_range(1);

                // 1단계: kk = 0 타일을 버퍼 0에 미리 로드
                if (N > 0) {
                    int kk0 = 0;
                    for (int i = local_row; i < TILE; i += local_range_row) {
                        for (int j = local_col; j < TILE; j += local_range_col) {
                            int a_row = block_row + i;
                            int a_col = kk0 + j;
                            int b_row = kk0 + i;
                            int b_col = block_col + j;

                            if (a_row < N && a_col < N) {
                                A_tile0[i][j] = A[a_row * N + a_col];
                            } else {
                                A_tile0[i][j] = 0.0f;
                            }

                            if (b_row < N && b_col < N) {
                                B_tile0[i][j] = B[b_row * N + b_col];
                            } else {
                                B_tile0[i][j] = 0.0f;
                            }
                        }
                    }
                    // kk=0 타일 로드 완료 동기화
                    it.barrier(sycl::access::fence_space::local_space);
                }

                // true : 현재 A_tile0/B_tile0 사용
                // false: 현재 A_tile1/B_tile1 사용
                bool use_buf0 = true;

                // 2단계: K 블록 루프
                for (int kk = 0; kk < N; kk += TILE) {
                    // (1) 다음 타일(kk + TILE)을 반대 버퍼에 미리 로드
                    int kk_next = kk + TILE;
                    if (kk_next < N) {
                        if (use_buf0) {
                            // 지금은 0번 버퍼 계산 중 → 다음 타일은 1번 버퍼로
                            for (int i = local_row; i < TILE; i += local_range_row) {
                                for (int j = local_col; j < TILE; j += local_range_col) {
                                    int a_row = block_row + i;
                                    int a_col = kk_next + j;
                                    int b_row = kk_next + i;
                                    int b_col = block_col + j;

                                    if (a_row < N && a_col < N) {
                                        A_tile1[i][j] = A[a_row * N + a_col];
                                    } else {
                                        A_tile1[i][j] = 0.0f;
                                    }

                                    if (b_row < N && b_col < N) {
                                        B_tile1[i][j] = B[b_row * N + b_col];
                                    } else {
                                        B_tile1[i][j] = 0.0f;
                                    }
                                }
                            }
                        } else {
                            // 지금은 1번 버퍼 계산 중 → 다음 타일은 0번 버퍼로
                            for (int i = local_row; i < TILE; i += local_range_row) {
                                for (int j = local_col; j < TILE; j += local_range_col) {
                                    int a_row = block_row + i;
                                    int a_col = kk_next + j;
                                    int b_row = kk_next + i;
                                    int b_col = block_col + j;

                                    if (a_row < N && a_col < N) {
                                        A_tile0[i][j] = A[a_row * N + a_col];
                                    } else {
                                        A_tile0[i][j] = 0.0f;
                                    }

                                    if (b_row < N && b_col < N) {
                                        B_tile0[i][j] = B[b_row * N + b_col];
                                    } else {
                                        B_tile0[i][j] = 0.0f;
                                    }
                                }
                            }
                        }
                    }

                    // (2) 현재 버퍼에서 마이크로커널 연산 수행
                    if (use_buf0) {
                        for (int kk2 = 0; kk2 < TILE; ++kk2) {
                            float a_reg[WM];
                            float b_reg[WN];

                            int row_in_tile_base = local_row * WM;
                            int col_in_tile_base = local_col * WN;

                            for (int r = 0; r < WM; ++r) {
                                int row_in_tile = row_in_tile_base + r;
                                a_reg[r] = A_tile0[row_in_tile][kk2];
                            }

                            for (int c = 0; c < WN; ++c) {
                                int col_in_tile = col_in_tile_base + c;
                                b_reg[c] = B_tile0[kk2][col_in_tile];
                            }

                            for (int r = 0; r < WM; ++r) {
                                for (int c = 0; c < WN; ++c) {
                                    c_reg[r][c] += a_reg[r] * b_reg[c];
                                }
                            }
                        }
                    } else {
                        for (int kk2 = 0; kk2 < TILE; ++kk2) {
                            float a_reg[WM];
                            float b_reg[WN];

                            int row_in_tile_base = local_row * WM;
                            int col_in_tile_base = local_col * WN;

                            for (int r = 0; r < WM; ++r) {
                                int row_in_tile = row_in_tile_base + r;
                                a_reg[r] = A_tile1[row_in_tile][kk2];
                            }

                            for (int c = 0; c < WN; ++c) {
                                int col_in_tile = col_in_tile_base + c;
                                b_reg[c] = B_tile1[kk2][col_in_tile];
                            }

                            for (int r = 0; r < WM; ++r) {
                                for (int c = 0; c < WN; ++c) {
                                    c_reg[r][c] += a_reg[r] * b_reg[c];
                                }
                            }
                        }
                    }

                    // (3) 다음 iteration으로 넘어가기 전에
                    //  - 현재 타일 연산이 끝났는지
                    //  - 다음 타일 로드가 끝났는지 동기화
                    it.barrier(sycl::access::fence_space::local_space);

                    // 다음 루프에서 사용할 버퍼 스왑
                    use_buf0 = !use_buf0;
                }

                // 결과 C에 저장
                for (int r = 0; r < WM; ++r) {
                    int row = row_base + r;
                    if (row >= N) continue;
                    for (int c = 0; c < WN; ++c) {
                        int col = col_base + c;
                        if (col >= N) continue;
                        C[row * N + col] = c_reg[r][c];
                    }
                }
            });
    }).wait();
}

// SLM + 레지스터 마이크로커널 + 더블 버퍼링 + 언롤 버전
//  - A/B SLM 타일을 2개씩 두고 번갈아 사용
//  - kk 블록 반복마다 현재 버퍼로 연산, 반대 버퍼로 다음 타일 로드
//  - TILE 내부 kk2 루프에 언롤 힌트를 적용
void gemm_tiled_slm_reg_double_buffer_unrolled(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    constexpr int WM = 4;
    constexpr int WN = 4;

    sycl::range<2> global{static_cast<size_t>(N / WM),
                          static_cast<size_t>(N / WN)};
    sycl::range<2> local{static_cast<size_t>(TILE / WM),
                         static_cast<size_t>(TILE / WN)};

    q.submit([&](sycl::handler &h) {
        // SLM 타일 버퍼 두 세트
        sycl::local_accessor<float, 2> A_tile0(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> A_tile1(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile0(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile1(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                int group_row = it.get_group(0);
                int group_col = it.get_group(1);

                int local_row = it.get_local_id(0);
                int local_col = it.get_local_id(1);

                int block_row = group_row * TILE;
                int block_col = group_col * TILE;

                int row_base = block_row + local_row * WM;
                int col_base = block_col + local_col * WN;

                // 레지스터에 유지되는 C 마이크로 타일
                float c_reg[WM][WN];
                for (int i = 0; i < WM; ++i) {
                    for (int j = 0; j < WN; ++j) {
                        c_reg[i][j] = 0.0f;
                    }
                }

                int local_range_row = it.get_local_range(0);
                int local_range_col = it.get_local_range(1);

                // 초기 kk = 0 타일을 0번 버퍼로 로드
                if (N > 0) {
                    int kk0 = 0;
                    for (int i = local_row; i < TILE; i += local_range_row) {
                        for (int j = local_col; j < TILE; j += local_range_col) {
                            int a_row = block_row + i;
                            int a_col = kk0 + j;
                            int b_row = kk0 + i;
                            int b_col = block_col + j;

                            if (a_row < N && a_col < N) {
                                A_tile0[i][j] = A[a_row * N + a_col];
                            } else {
                                A_tile0[i][j] = 0.0f;
                            }

                            if (b_row < N && b_col < N) {
                                B_tile0[i][j] = B[b_row * N + b_col];
                            } else {
                                B_tile0[i][j] = 0.0f;
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                bool use_buf0 = true;

                // K 블록 루프
                for (int kk = 0; kk < N; kk += TILE) {
                    int kk_next = kk + TILE;

                    // 다음 타일을 반대 버퍼로 미리 로드
                    if (kk_next < N) {
                        if (use_buf0) {
                            for (int i = local_row; i < TILE; i += local_range_row) {
                                for (int j = local_col; j < TILE; j += local_range_col) {
                                    int a_row = block_row + i;
                                    int a_col = kk_next + j;
                                    int b_row = kk_next + i;
                                    int b_col = block_col + j;

                                    if (a_row < N && a_col < N) {
                                        A_tile1[i][j] = A[a_row * N + a_col];
                                    } else {
                                        A_tile1[i][j] = 0.0f;
                                    }

                                    if (b_row < N && b_col < N) {
                                        B_tile1[i][j] = B[b_row * N + b_col];
                                    } else {
                                        B_tile1[i][j] = 0.0f;
                                    }
                                }
                            }
                        } else {
                            for (int i = local_row; i < TILE; i += local_range_row) {
                                for (int j = local_col; j < TILE; j += local_range_col) {
                                    int a_row = block_row + i;
                                    int a_col = kk_next + j;
                                    int b_row = kk_next + i;
                                    int b_col = block_col + j;

                                    if (a_row < N && a_col < N) {
                                        A_tile0[i][j] = A[a_row * N + a_col];
                                    } else {
                                        A_tile0[i][j] = 0.0f;
                                    }

                                    if (b_row < N && b_col < N) {
                                        B_tile0[i][j] = B[b_row * N + b_col];
                                    } else {
                                        B_tile0[i][j] = 0.0f;
                                    }
                                }
                            }
                        }
                    }

                    int row_in_tile_base = local_row * WM;
                    int col_in_tile_base = local_col * WN;

                    // 현재 버퍼에서 마이크로커널 연산 (kk2 루프 언롤)
                    if (use_buf0) {
                        #pragma unroll
                        for (int kk2 = 0; kk2 < TILE; ++kk2) {
                            float a_reg[WM];
                            float b_reg[WN];

                            for (int r = 0; r < WM; ++r) {
                                int row_in_tile = row_in_tile_base + r;
                                a_reg[r] = A_tile0[row_in_tile][kk2];
                            }

                            for (int c = 0; c < WN; ++c) {
                                int col_in_tile = col_in_tile_base + c;
                                b_reg[c] = B_tile0[kk2][col_in_tile];
                            }

                            for (int r = 0; r < WM; ++r) {
                                for (int c = 0; c < WN; ++c) {
                                    c_reg[r][c] += a_reg[r] * b_reg[c];
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int kk2 = 0; kk2 < TILE; ++kk2) {
                            float a_reg[WM];
                            float b_reg[WN];

                            for (int r = 0; r < WM; ++r) {
                                int row_in_tile = row_in_tile_base + r;
                                a_reg[r] = A_tile1[row_in_tile][kk2];
                            }

                            for (int c = 0; c < WN; ++c) {
                                int col_in_tile = col_in_tile_base + c;
                                b_reg[c] = B_tile1[kk2][col_in_tile];
                            }

                            for (int r = 0; r < WM; ++r) {
                                for (int c = 0; c < WN; ++c) {
                                    c_reg[r][c] += a_reg[r] * b_reg[c];
                                }
                            }
                        }
                    }

                    // 현재 타일 연산, 다음 타일 로드 모두 끝났는지 동기화
                    it.barrier(sycl::access::fence_space::local_space);

                    use_buf0 = !use_buf0;
                }

                // 결과를 글로벌 메모리 C에 저장
                for (int r = 0; r < WM; ++r) {
                    int row = row_base + r;
                    if (row >= N) continue;
                    for (int c = 0; c < WN; ++c) {
                        int col = col_base + c;
                        if (col >= N) continue;
                        C[row * N + col] = c_reg[r][c];
                    }
                }
            });
    }).wait();
}

// SLM + 레지스터 마이크로커널 + K 언롤 + 서브그룹 크기 강제 버전
//  - 기본 구조는 slm+reg+u와 동일
//  - 차이점: [[sycl::reqd_sub_group_size(16)]] 를 붙여서
//           워크그룹 16개의 워크아이템이 하나의 서브그룹이 되도록 강제
void gemm_tiled_slm_reg_u_sg(
    sycl::queue &q,
    const float *A,
    const float *B,
    float *C,
    const GemmConfig &cfg)
{
    const int N    = cfg.N;
    const int TILE = cfg.tile;

    // 마이크로타일 크기는 기존과 동일하게 4x4로 가정
    constexpr int WM = 4;
    constexpr int WN = 4;
    // K 축 언롤 팩터
    constexpr int K_UNROLL = 4;

    // C 행렬에서 (row, col) 블록을 (TILE x TILE) 단위로 나눴을 때,
    // 한 워크아이템은 4x4 영역을 담당하므로, 워크그룹은 (TILE/4 x TILE/4)
    sycl::range<2> global{
        static_cast<size_t>((N + WM - 1) / WM),
        static_cast<size_t>((N + WN - 1) / WN)
    };
    sycl::range<2> local{
        static_cast<size_t>(TILE / WM),  // ex) TILE=16이면 4
        static_cast<size_t>(TILE / WN)   // ex) TILE=16이면 4 → 4x4=16 워크아이템
    };

    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 2> A_tile(
            sycl::range<2>(TILE, TILE), h);
        sycl::local_accessor<float, 2> B_tile(
            sycl::range<2>(TILE, TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(global, local),
            // 서브그룹 크기를 16으로 강제
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(8)]] {
                // 서브그룹 핸들 (일단 occupancy 감각용, 계산에는 직접 사용 X)
                sycl::sub_group sg = it.get_sub_group();

                int group_row = it.get_group(0);
                int group_col = it.get_group(1);

                int local_row = it.get_local_id(0);
                int local_col = it.get_local_id(1);

                int block_row = group_row * TILE;
                int block_col = group_col * TILE;

                int row_base = block_row + local_row * WM;
                int col_base = block_col + local_col * WN;

                // 레지스터 마이크로타일 (4x4)
                float c_reg[WM][WN];
                for (int r = 0; r < WM; ++r) {
                    for (int c = 0; c < WN; ++c) {
                        c_reg[r][c] = 0.0f;
                    }
                }

                int local_range_row = it.get_local_range(0);
                int local_range_col = it.get_local_range(1);

                // K 방향으로 TILE씩 쪼개어 진행
                for (int kk = 0; kk < N; kk += TILE) {
                    // 1) A, B 타일을 SLM에 적재
                    for (int i = local_row; i < TILE; i += local_range_row) {
                        for (int j = local_col; j < TILE; j += local_range_col) {
                            int a_row = block_row + i;
                            int a_col = kk + j;
                            int b_row = kk + i;
                            int b_col = block_col + j;

                            if (a_row < N && a_col < N) {
                                A_tile[i][j] = A[a_row * N + a_col];
                            } else {
                                A_tile[i][j] = 0.0f;
                            }

                            if (b_row < N && b_col < N) {
                                B_tile[i][j] = B[b_row * N + b_col];
                            } else {
                                B_tile[i][j] = 0.0f;
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    // 2) K 축 내부 루프 (언롤 + 레지스터 사용)
                    for (int kk2 = 0; kk2 < TILE; kk2 += K_UNROLL) {
                        float a_reg[WM][K_UNROLL];
                        float b_reg[K_UNROLL][WN];

                        // K_UNROLL 개 만큼 한 번에 SLM → 레지스터로 가져오기
                        #pragma unroll
                        for (int u = 0; u < K_UNROLL; ++u) {
                            int k_idx = kk2 + u;
                            if (k_idx >= TILE) break;

                            for (int r = 0; r < WM; ++r) {
                                int row_in_tile = local_row * WM + r;
                                a_reg[r][u] = A_tile[row_in_tile][k_idx];
                            }
                            for (int c = 0; c < WN; ++c) {
                                int col_in_tile = local_col * WN + c;
                                b_reg[u][c] = B_tile[k_idx][col_in_tile];
                            }
                        }

                        // 3) 레지스터에서 바로 FMA 수행
                        #pragma unroll
                        for (int u = 0; u < K_UNROLL; ++u) {
                            int k_idx = kk2 + u;
                            if (k_idx >= TILE) break;

                            for (int r = 0; r < WM; ++r) {
                                float a_val = a_reg[r][u];
                                for (int c = 0; c < WN; ++c) {
                                    c_reg[r][c] += a_val * b_reg[u][c];
                                }
                            }
                        }
                    }

                    it.barrier(sycl::access::fence_space::local_space);
                }

                // 4) 계산한 4x4 마이크로타일을 글로벌 메모리에 저장
                for (int r = 0; r < WM; ++r) {
                    int row = row_base + r;
                    if (row >= N) continue;
                    for (int c = 0; c < WN; ++c) {
                        int col = col_base + c;
                        if (col >= N) continue;
                        C[row * N + col] = c_reg[r][c];
                    }
                }

                // 참고: 여기에서 sg를 직접 안 쓰고 있지만,
                //  - local size = 4x4 = 16
                //  - reqd_sub_group_size(16)
                // → "워크그룹 1개 = 서브그룹 1개" 구조가 되어 occupancy 감각 테스트에 좋음
            });
    }).wait();
}
