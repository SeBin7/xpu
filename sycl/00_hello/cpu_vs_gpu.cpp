#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>

int main() {
    namespace sycl = ::sycl;

    // --------------------------------------------------------
    // 0) 문제 크기 설정: N = 2^20 ≈ 1M 원소
    // --------------------------------------------------------
    const size_t N = 1 << 25;

    // 호스트(CPU) 쪽 벡터
    std::vector<float> a(N, 1.0f);   // 모든 원소 1.0
    std::vector<float> b(N, 2.0f);   // 모든 원소 2.0
    std::vector<float> c_cpu(N, 0.0f);
    std::vector<float> c_gpu(N, 0.0f);

    // --------------------------------------------------------
    // 1) 순수 CPU 연산 시간 측정
    //    - for 루프 하나로 c_cpu[i] = a[i] + b[i]
    // --------------------------------------------------------
    auto cpu_start = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < N; ++i) {
        c_cpu[i] = a[i] + b[i];
    }

    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    // --------------------------------------------------------
    // 2) SYCL 큐 생성 (GPU 선택)
    // --------------------------------------------------------
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;

    // --------------------------------------------------------
    // 3) 디바이스 메모리 할당 (USM device)
    // --------------------------------------------------------
    float* d_a = sycl::malloc_device<float>(N, q);
    float* d_b = sycl::malloc_device<float>(N, q);
    float* d_c = sycl::malloc_device<float>(N, q);

    // --------------------------------------------------------
    // 4) H2D 복사 (연산 시간 비교에서 제외)
    //    - 여기서는 순수 커널 시간만 보려고 타이머 안 끼움
    // --------------------------------------------------------
    q.memcpy(d_a, a.data(), N * sizeof(float));
    q.memcpy(d_b, b.data(), N * sizeof(float));
    q.wait();

    // --------------------------------------------------------
    // 5) 워밍업 커널 (JIT/초기 오버헤드 제거용, 시간 측정 X)
    //    - 첫 실행은 JIT 컴파일/셋업 때문에 느리므로 한 번 버림
    // --------------------------------------------------------
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_c[i] = d_a[i] + d_b[i];
        }
    );
    q.wait();

    // --------------------------------------------------------
    // 6) 순수 GPU 커널 시간 측정 (워밍업 이후)
    //    - H2D / D2H 제외, parallel_for + q.wait()만 타이머로 감쌈
    // --------------------------------------------------------
    auto gpu_start = std::chrono::high_resolution_clock::now();

    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_c[i] = d_a[i] + d_b[i];
        }
    );
    q.wait();

    auto gpu_end = std::chrono::high_resolution_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

    // --------------------------------------------------------
    // 7) D2H 복사 (결과 검증용, 시간 측정에서 제외)
    // --------------------------------------------------------
    q.memcpy(c_gpu.data(), d_c, N * sizeof(float)).wait();

    // --------------------------------------------------------
    // 8) 결과 검증 + 시간 출력
    // --------------------------------------------------------
    std::cout << "N : " << N << std::endl;
    std::cout << "CPU c[0] = " << c_cpu[0]
              << ", c[N-1] = " << c_cpu[N - 1] << std::endl;

    std::cout << "GPU c[0] = " << c_gpu[0]
              << ", c[N-1] = " << c_gpu[N - 1] << std::endl;

    std::cout << "CPU time (loop only)      : " << cpu_ms << " ms" << std::endl;
    std::cout << "GPU kernel time (warm)    : " << gpu_ms << " ms" << std::endl;

    // --------------------------------------------------------
    // 9) 디바이스 메모리 해제
    // --------------------------------------------------------
    sycl::free(d_a, q);
    sycl::free(d_b, q);
    sycl::free(d_c, q);

    return 0;
}
