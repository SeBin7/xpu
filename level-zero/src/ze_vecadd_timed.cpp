// ze_vecadd_timed.cpp
//
// Level Zero 기반 벡터 덧셈(vec_add) + H2D / Kernel / D2H 타이밍 분리 예제.
//
// 전제:
//   - 같은 디렉토리에 vecadd.spv 존재 (SPIR-V 모듈)
//   - 그 안에 커널 이름 "vec_add" 이고, 시그니처는 대략:
//
//       __kernel void vec_add(__global const float* A,
//                             __global const float* B,
//                             __global float* C,
//                             uint32_t N);
//
// 빌드 예시 (WSL, libze_loader 설치되어 있음):
//   icpx -fsycl -O2 ze_vecadd_timed.cpp -lze_loader -o ze_vecadd_timed
//
// 실행 예시:
//   ./ze_vecadd_timed --N 1048576 --lx 256 --repeats 20
//
// 출력:
//   Using device: Intel(R) Graphics [0xa780]
//   N = 1048576, bytes = 4194304
//   local_size_x = 256, groups_x = 4096
//   Validation: OK
//   [RESULT] N=1048576 | local_x=256 | groups_x=4096
//            H2D_ms=... | Kernel_avg_ms=... | D2H_ms=...

#include <level_zero/ze_api.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define ZE_CHECK(stmt)                                                           \
    do {                                                                         \
        ze_result_t _res = (stmt);                                               \
        if (_res != ZE_RESULT_SUCCESS) {                                         \
            std::cerr << "ZE error: " << static_cast<int>(_res)                  \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;     \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                        \
    } while (0)

using SteadyClock = std::chrono::steady_clock;

double ms_since(const SteadyClock::time_point &t0, const SteadyClock::time_point &t1) {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(t1 - t0).count();
}

// Simple CLI helper
std::uint64_t get_arg_u64(int argc, char **argv, const std::string &flag, std::uint64_t default_val) {
    for (int i = 1; i < argc; ++i) {
        if (flag == argv[i] && i + 1 < argc) {
            return std::strtoull(argv[i + 1], nullptr, 10);
        }
    }
    return default_val;
}

int get_arg_int(int argc, char **argv, const std::string &flag, int default_val) {
    for (int i = 1; i < argc; ++i) {
        if (flag == argv[i] && i + 1 < argc) {
            return std::atoi(argv[i + 1]);
        }
    }
    return default_val;
}

std::string get_arg_str(int argc, char **argv, const std::string &flag, const std::string &default_val) {
    for (int i = 1; i < argc; ++i) {
        if (flag == argv[i] && i + 1 < argc) {
            return std::string(argv[i + 1]);
        }
    }
    return default_val;
}

// Load a binary file (SPIR-V or native) into memory
std::vector<std::uint8_t> load_binary_file(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);

    std::vector<std::uint8_t> data(size);
    if (!ifs.read(reinterpret_cast<char *>(data.data()), size)) {
        throw std::runtime_error("Failed to read file: " + path);
    }
    return data;
}

int main(int argc, char **argv) {
    // -------------------------------------------------------------------------
    // 1. Parse arguments
    // -------------------------------------------------------------------------
    std::uint64_t N        = get_arg_u64(argc, argv, "--N", 1ull << 20);  // default: 1,048,576
    std::uint32_t local_x  = static_cast<std::uint32_t>(get_arg_u64(argc, argv, "--lx", 256));
    int repeats            = get_arg_int(argc, argv, "--repeats", 20);
    std::string modulePath = get_arg_str(argc, argv, "--module", "vecadd.spv");
    std::string kernelName = get_arg_str(argc, argv, "--kernel", "vec_add");

    if (local_x == 0) {
        std::cerr << "local_x must be > 0\n";
        return EXIT_FAILURE;
    }
    if (repeats <= 0) {
        std::cerr << "repeats must be > 0\n";
        return EXIT_FAILURE;
    }

    std::size_t bytes = N * sizeof(float);

    // -------------------------------------------------------------------------
    // 2. Init Level Zero, pick first GPU device
    // -------------------------------------------------------------------------
    ZE_CHECK(zeInit(0));

    uint32_t driverCount = 0;
    ZE_CHECK(zeDriverGet(&driverCount, nullptr));
    if (driverCount == 0) {
        std::cerr << "No Level Zero drivers found.\n";
        return EXIT_FAILURE;
    }
    std::vector<ze_driver_handle_t> drivers(driverCount);
    ZE_CHECK(zeDriverGet(&driverCount, drivers.data()));

    ze_driver_handle_t driver = drivers[0];

    uint32_t deviceCount = 0;
    ZE_CHECK(zeDeviceGet(driver, &deviceCount, nullptr));
    if (deviceCount == 0) {
        std::cerr << "No Level Zero devices found.\n";
        return EXIT_FAILURE;
    }
    std::vector<ze_device_handle_t> devices(deviceCount);
    ZE_CHECK(zeDeviceGet(driver, &deviceCount, devices.data()));

    ze_device_handle_t device = devices[0];

    ze_device_properties_t devProps{};
    devProps.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ZE_CHECK(zeDeviceGetProperties(device, &devProps));

    std::cout << "Using device: " << devProps.name << "\n";

    // -------------------------------------------------------------------------
    // 3. Create context, command queue, command list
    // -------------------------------------------------------------------------
    ze_context_handle_t context = nullptr;
    {
        ze_context_desc_t ctxDesc{};
        ctxDesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        ZE_CHECK(zeContextCreate(driver, &ctxDesc, &context));
    }

    ze_command_queue_handle_t cmdQueue = nullptr;
    {
        ze_command_queue_desc_t qDesc{};
        qDesc.stype    = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qDesc.ordinal  = 0;
        qDesc.index    = 0;
        qDesc.mode     = ZE_COMMAND_QUEUE_MODE_DEFAULT;
        qDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        ZE_CHECK(zeCommandQueueCreate(context, device, &qDesc, &cmdQueue));
    }

    ze_command_list_handle_t cmdList = nullptr;
    {
        ze_command_list_desc_t clDesc{};
        clDesc.stype  = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        clDesc.commandQueueGroupOrdinal = 0;
        ZE_CHECK(zeCommandListCreate(context, device, &clDesc, &cmdList));
    }

    // -------------------------------------------------------------------------
    // 4. Load module (SPIR-V or native) and create kernel
    // -------------------------------------------------------------------------
    std::vector<std::uint8_t> moduleBin;
    try {
        moduleBin = load_binary_file(modulePath);
    } catch (const std::exception &e) {
        std::cerr << "Error loading module: " << e.what() << "\n";
        return EXIT_FAILURE;
    }

    ze_module_handle_t module = nullptr;
    ze_module_build_log_handle_t buildLog = nullptr;
    {
        ze_module_desc_t mDesc{};
        mDesc.stype        = ZE_STRUCTURE_TYPE_MODULE_DESC;
        // SPIR-V 모듈이라고 가정. 만약 ocloc로 만든 native bin이면
        // ZE_MODULE_FORMAT_NATIVE 로 바꾸면 됨.
        mDesc.format       = ZE_MODULE_FORMAT_IL_SPIRV;
        mDesc.pInputModule = moduleBin.data();
        mDesc.inputSize    = moduleBin.size();
        mDesc.pBuildFlags  = "";

        ze_result_t mRes = zeModuleCreate(context, device, &mDesc, &module, &buildLog);
        if (mRes != ZE_RESULT_SUCCESS) {
            std::cerr << "zeModuleCreate failed: " << static_cast<int>(mRes) << "\n";

            // Optional: print build log if available
            if (buildLog) {
                size_t logSize = 0;
                zeModuleBuildLogGetString(buildLog, &logSize, nullptr);
                std::string log(logSize, '\0');
                zeModuleBuildLogGetString(buildLog, &logSize, log.data());
                std::cerr << "Build log:\n" << log << "\n";
            }
            return EXIT_FAILURE;
        }
        if (buildLog) {
            zeModuleBuildLogDestroy(buildLog);
            buildLog = nullptr;
        }
    }

    ze_kernel_handle_t kernel = nullptr;
    {
        ze_kernel_desc_t kDesc{};
        kDesc.stype       = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kDesc.pKernelName = kernelName.c_str();
        ZE_CHECK(zeKernelCreate(module, &kDesc, &kernel));
    }

    // -------------------------------------------------------------------------
    // 5. Allocate host/device buffers
    // -------------------------------------------------------------------------
    std::vector<float> hA(N), hB(N), hC(N);

    for (std::uint64_t i = 0; i < N; ++i) {
        hA[i] = static_cast<float>(i);
        hB[i] = static_cast<float>(2.0 * i);
    }

    void *dA = nullptr;
    void *dB = nullptr;
    void *dC = nullptr;

    ze_device_mem_alloc_desc_t devAllocDesc{};
    devAllocDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    devAllocDesc.ordinal = 0;
    devAllocDesc.flags = 0;

    ZE_CHECK(zeMemAllocDevice(context, &devAllocDesc, bytes, /*alignment*/ 64, device, &dA));
    ZE_CHECK(zeMemAllocDevice(context, &devAllocDesc, bytes, /*alignment*/ 64, device, &dB));
    ZE_CHECK(zeMemAllocDevice(context, &devAllocDesc, bytes, /*alignment*/ 64, device, &dC));

    std::cout << "N = " << N << ", bytes = " << bytes << "\n";

    // -------------------------------------------------------------------------
    // 6. H2D: 한번만 측정
    // -------------------------------------------------------------------------
    std::uint32_t groupSizeX = local_x;
    std::uint32_t groupSizeY = 1;
    std::uint32_t groupSizeZ = 1;

    ZE_CHECK(zeKernelSetGroupSize(kernel, groupSizeX, groupSizeY, groupSizeZ));

    std::uint32_t groupsX = static_cast<std::uint32_t>((N + groupSizeX - 1) / groupSizeX);
    std::uint32_t groupsY = 1;
    std::uint32_t groupsZ = 1;

    std::cout << "local_size_x = " << groupSizeX
              << ", groups_x = " << groupsX << "\n";

    // H2D
    ZE_CHECK(zeCommandListReset(cmdList));
    ZE_CHECK(zeCommandListAppendMemoryCopy(cmdList, dA, hA.data(), bytes, nullptr, 0, nullptr));
    ZE_CHECK(zeCommandListAppendMemoryCopy(cmdList, dB, hB.data(), bytes, nullptr, 0, nullptr));
    ZE_CHECK(zeCommandListClose(cmdList));

    auto t_h2d_start = SteadyClock::now();
    ZE_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue, 1, &cmdList, nullptr));
    ZE_CHECK(zeCommandQueueSynchronize(cmdQueue, UINT64_MAX));
    auto t_h2d_end = SteadyClock::now();

    double h2d_ms = ms_since(t_h2d_start, t_h2d_end);

    // -------------------------------------------------------------------------
    // 7. Kernel: repeats 번 돌려서 평균
    // -------------------------------------------------------------------------
    // Kernel arguments 고정 세팅
    ZE_CHECK(zeKernelSetArgumentValue(kernel, 0, sizeof(dA), &dA));
    ZE_CHECK(zeKernelSetArgumentValue(kernel, 1, sizeof(dB), &dB));
    ZE_CHECK(zeKernelSetArgumentValue(kernel, 2, sizeof(dC), &dC));
    std::uint32_t N_u32 = static_cast<std::uint32_t>(N);
    ZE_CHECK(zeKernelSetArgumentValue(kernel, 3, sizeof(N_u32), &N_u32));

    ze_group_count_t dispatch{};
    dispatch.groupCountX = groupsX;
    dispatch.groupCountY = groupsY;
    dispatch.groupCountZ = groupsZ;

    double kernel_ms_acc = 0.0;

    for (int r = 0; r < repeats; ++r) {
        ZE_CHECK(zeCommandListReset(cmdList));
        ZE_CHECK(zeCommandListAppendLaunchKernel(cmdList, kernel, &dispatch, nullptr, 0, nullptr));
        ZE_CHECK(zeCommandListClose(cmdList));

        auto t0 = SteadyClock::now();
        ZE_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue, 1, &cmdList, nullptr));
        ZE_CHECK(zeCommandQueueSynchronize(cmdQueue, UINT64_MAX));
        auto t1 = SteadyClock::now();

        kernel_ms_acc += ms_since(t0, t1);
    }

    double kernel_ms_avg = kernel_ms_acc / static_cast<double>(repeats);

    // -------------------------------------------------------------------------
    // 8. D2H: 한번만 측정
    // -------------------------------------------------------------------------
    ZE_CHECK(zeCommandListReset(cmdList));
    ZE_CHECK(zeCommandListAppendMemoryCopy(cmdList, hC.data(), dC, bytes, nullptr, 0, nullptr));
    ZE_CHECK(zeCommandListClose(cmdList));

    auto t_d2h_start = SteadyClock::now();
    ZE_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue, 1, &cmdList, nullptr));
    ZE_CHECK(zeCommandQueueSynchronize(cmdQueue, UINT64_MAX));
    auto t_d2h_end = SteadyClock::now();

    double d2h_ms = ms_since(t_d2h_start, t_d2h_end);

    // -------------------------------------------------------------------------
    // 9. Validation
    // -------------------------------------------------------------------------
    bool ok = true;
    for (std::uint64_t i = 0; i < N; ++i) {
        float expected = hA[i] + hB[i];
        float got      = hC[i];
        if (std::abs(expected - got) > 1e-5f) {
            std::cerr << "Validation failed at i=" << i
                      << " expected=" << expected << " got=" << got << "\n";
            ok = false;
            break;
        }
    }

    std::cout << "Validation: " << (ok ? "OK" : "FAIL") << "\n";

    // -------------------------------------------------------------------------
    // 10. Print result (human + CSV)
    // -------------------------------------------------------------------------
    std::cout << "[RESULT] N=" << N
              << " | local_x=" << groupSizeX
              << " | groups_x=" << groupsX
              << " | H2D_ms=" << h2d_ms
              << " | Kernel_avg_ms=" << kernel_ms_avg
              << " | D2H_ms=" << d2h_ms
              << " | repeats=" << repeats
              << "\n";

    std::cout << "CSV,N,bytes,local_x,groups_x,h2d_ms,kernel_avg_ms,d2h_ms,repeats\n";
    std::cout << "CSV," << N << "," << bytes << ","
              << groupSizeX << "," << groupsX << ","
              << h2d_ms << "," << kernel_ms_avg << ","
              << d2h_ms << "," << repeats << "\n";

    // -------------------------------------------------------------------------
    // 11. Cleanup
    // -------------------------------------------------------------------------
    ZE_CHECK(zeMemFree(context, dA));
    ZE_CHECK(zeMemFree(context, dB));
    ZE_CHECK(zeMemFree(context, dC));

    ZE_CHECK(zeKernelDestroy(kernel));
    ZE_CHECK(zeModuleDestroy(module));
    ZE_CHECK(zeCommandListDestroy(cmdList));
    ZE_CHECK(zeCommandQueueDestroy(cmdQueue));
    ZE_CHECK(zeContextDestroy(context));

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
