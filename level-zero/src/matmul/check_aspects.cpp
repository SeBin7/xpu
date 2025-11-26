#include <sycl/sycl.hpp>
#include <iostream>

int main() {
    // GPU 우선 선택 (실패하면 예외)
    sycl::queue q{sycl::gpu_selector_v};
    sycl::device dev = q.get_device();

    std::cout << "=== SYCL 디바이스 정보 ===\n";
    std::cout << "이름          : "
              << dev.get_info<sycl::info::device::name>() << "\n";
    std::cout << "벤더          : "
              << dev.get_info<sycl::info::device::vendor>() << "\n";
    std::cout << "드라이버 버전 : "
              << dev.get_info<sycl::info::device::driver_version>() << "\n\n";

    std::cout << "[aspect 지원 여부]\n";
    std::cout << "  fp16                 : "
              << dev.has(sycl::aspect::fp16) << "\n";
    std::cout << "  fp64                 : "
              << dev.has(sycl::aspect::fp64) << "\n";
    std::cout << "  atomic64             : "
              << dev.has(sycl::aspect::atomic64) << "\n";
    std::cout << "  usm_device_alloc     : "
              << dev.has(sycl::aspect::usm_device_allocations) << "\n";
    std::cout << "  usm_shared_alloc     : "
              << dev.has(sycl::aspect::usm_shared_allocations) << "\n";
    std::cout << "  usm_restricted_shared: "
              << dev.has(sycl::aspect::usm_restricted_shared_allocations) << "\n";

    // 서브그룹은 aspect 대신, 실제 지원되는 크기 목록을 보는 게 더 실용적
    auto sg_sizes =
        dev.get_info<sycl::info::device::sub_group_sizes>();

    std::cout << "\n[서브그룹 크기들]\n  ";
    for (auto s : sg_sizes) {
        std::cout << s << " ";
    }
    std::cout << "\n";

    return 0;
}
