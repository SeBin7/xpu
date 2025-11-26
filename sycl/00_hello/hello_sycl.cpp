#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>

int main() {
    // sycl 이름공간에 별칭 부여
    namespace sycl = ::sycl;

    // --------------------------------------------------------
    // 1) GPU 디바이스를 사용하는 큐(queue) 생성
    //    - gpu_selector_v: 가능한 GPU 중 하나를 자동 선택
    //    - 이 큐를 통해 커널 실행, 메모리 복사 등을 제출함
    // --------------------------------------------------------
    sycl::queue q{ sycl::gpu_selector_v };

    std::cout << "Using device: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;

    // 처리할 원소 개수 (1M = 2^20)
    const size_t N = 1 << 20;

    // --------------------------------------------------------
    // 2) 호스트(Host) 측 데이터 준비 (std::vector)
    //    - a, b: 입력 벡터
    //    - c   : 출력 벡터
    // --------------------------------------------------------
    std::vector<float> a(N, 1.0f);
    std::vector<float> b(N, 2.0f);
    std::vector<float> c(N, 0.0f);

    // --------------------------------------------------------
    // 3) 디바이스(Device) 메모리 할당 (USM: Unified Shared Memory)
    //    - malloc_device: GPU 전용 메모리 할당
    //    - 커널 안에서는 직접 접근 가능하지만
    //      호스트에서는 포인터만 가지고 있고 직접 읽지는 않음
    // --------------------------------------------------------
    float* d_a = sycl::malloc_device<float>(N, q);
    float* d_b = sycl::malloc_device<float>(N, q);
    float* d_c = sycl::malloc_device<float>(N, q);

    // --------------------------------------------------------
    // 4) 호스트 → 디바이스 복사 (H2D)
    //    - q.memcpy: 비동기 복사 요청
    //    - q.wait(): 복사가 끝날 때까지 대기
    // --------------------------------------------------------
    q.memcpy(d_a, a.data(), N * sizeof(float));
    q.memcpy(d_b, b.data(), N * sizeof(float));
    q.wait();

    // 커널 실행 시간 측정을 위한 타이머 시작
    auto start = std::chrono::high_resolution_clock::now();

    // --------------------------------------------------------
    // 5) 커널 실행: c[i] = a[i] + b[i]
    //    - parallel_for(range<1>(N)):
    //      1차원으로 N개의 work-item 실행
    //    - 각 work-item은 자신의 인덱스 i에 대해 한 원소 계산
    // --------------------------------------------------------
    q.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t i = idx[0];
            d_c[i] = d_a[i] + d_b[i];
        }
    );
    q.wait(); // 커널이 끝날 때까지 대기

    // 타이머 종료
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    // --------------------------------------------------------
    // 6) 디바이스 → 호스트 복사 (D2H)
    //    - 결과 벡터 c에 GPU에서 계산한 d_c 내용을 복사
    // --------------------------------------------------------
    q.memcpy(c.data(), d_c, N * sizeof(float)).wait();

    std::cout << "c[0] = " << c[0] << ", c[N-1] = " << c[N-1] << std::endl;
    std::cout << "kernel time: " << ms << " ms" << std::endl;

    // --------------------------------------------------------
    // 7) 디바이스 메모리 해제
    //    - USM으로 할당한 메모리는 sycl::free로 정리
    // --------------------------------------------------------
    sycl::free(d_a, q);
    sycl::free(d_b, q);
    sycl::free(d_c, q);

    return 0;
}