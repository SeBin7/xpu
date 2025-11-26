// ze_memcopy_timed.cpp
// Level Zero H2D / D2H memcpy benchmark using events + host chrono timing.
// Output (CSV):
//   CSV,N,bytes,h2d_ms,d2h_ms
//
// Build example:
//   g++ -std=c++17 ze_memcopy_timed.cpp -lze_loader -o ze_memcopy_timed
// or:
//   icpx -fsycl -O2 ze_memcopy_timed.cpp -lze_loader -o ze_memcopy_timed

#include <level_zero/ze_api.h>

#include <iostream>
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>

#define ZE_CHECK(call)                                                         \
    do {                                                                       \
        ze_result_t _status = (call);                                          \
        if (_status != ZE_RESULT_SUCCESS) {                                    \
            std::cerr << "ZE error " << _status                                \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";        \
            std::terminate();                                                  \
        }                                                                      \
    } while (0)

// Simple CLI parser: --N <value> (number of floats)
std::size_t parse_N(int argc, char** argv) {
    std::size_t N = (1ull << 20); // default: 1M floats
    for (int i = 1; i + 1 < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--N" || arg == "--n") {
            N = static_cast<std::size_t>(std::stoull(argv[i + 1]));
        }
    }
    return N;
}

int main(int argc, char** argv) {
    using clock_t = std::chrono::steady_clock;

    // ------------------------------------------------------------------
    // 0) Parse N from CLI
    // ------------------------------------------------------------------
    std::size_t N = parse_N(argc, argv);
    std::size_t bytes = N * sizeof(float);

    // ------------------------------------------------------------------
    // 1) Initialize Level Zero
    // ------------------------------------------------------------------
    ZE_CHECK(zeInit(0));

    // ------------------------------------------------------------------
    // 2) Pick driver 0, device 0
    // ------------------------------------------------------------------
    uint32_t driverCount = 0;
    ZE_CHECK(zeDriverGet(&driverCount, nullptr));
    if (driverCount == 0) {
        std::cerr << "No Level Zero drivers found.\n";
        return 1;
    }
    std::vector<ze_driver_handle_t> drivers(driverCount);
    ZE_CHECK(zeDriverGet(&driverCount, drivers.data()));
    ze_driver_handle_t driver = drivers[0];

    uint32_t deviceCount = 0;
    ZE_CHECK(zeDeviceGet(driver, &deviceCount, nullptr));
    if (deviceCount == 0) {
        std::cerr << "No devices found on driver 0.\n";
        return 1;
    }
    std::vector<ze_device_handle_t> devices(deviceCount);
    ZE_CHECK(zeDeviceGet(driver, &deviceCount, devices.data()));
    ze_device_handle_t device = devices[0];

    ze_device_properties_t devProps{};
    devProps.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    devProps.pNext = nullptr;
    ZE_CHECK(zeDeviceGetProperties(device, &devProps));

    std::cout << "Using device: " << devProps.name << "\n";
    std::cout << "N = " << N << " floats, bytes = " << bytes << "\n";

    // ------------------------------------------------------------------
    // 3) Create context
    // ------------------------------------------------------------------
    ze_context_handle_t context = nullptr;
    ze_context_desc_t ctxDesc{};
    ctxDesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
    ctxDesc.pNext = nullptr;
    ctxDesc.flags = 0;
    ZE_CHECK(zeContextCreate(driver, &ctxDesc, &context));

    // ------------------------------------------------------------------
    // 4) Create command queue
    // ------------------------------------------------------------------
    ze_command_queue_desc_t cqDesc{};
    cqDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    cqDesc.pNext = nullptr;
    cqDesc.ordinal = 0;
    cqDesc.index = 0;
    cqDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    cqDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

    ze_command_queue_handle_t cmdQueue = nullptr;
    ZE_CHECK(zeCommandQueueCreate(context, device, &cqDesc, &cmdQueue));

    // ------------------------------------------------------------------
    // 5) Create command list
    // ------------------------------------------------------------------
    ze_command_list_desc_t clDesc{};
    clDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    clDesc.pNext = nullptr;
    clDesc.commandQueueGroupOrdinal = 0;

    ze_command_list_handle_t cmdList = nullptr;
    ZE_CHECK(zeCommandListCreate(context, device, &clDesc, &cmdList));

    // ------------------------------------------------------------------
    // 6) Create event pool + events (H2D / D2H)
    // ------------------------------------------------------------------
    ze_event_pool_desc_t poolDesc{};
    poolDesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    poolDesc.pNext = nullptr;
    poolDesc.flags = 0;          // no timestamp flag (not using zeEventQueryKernelTimestamp)
    poolDesc.count = 2;          // H2D, D2H

    ze_event_pool_handle_t eventPool = nullptr;
    ZE_CHECK(zeEventPoolCreate(context, &poolDesc, 1, &device, &eventPool));

    ze_event_desc_t evDesc{};
    evDesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    evDesc.pNext = nullptr;
    evDesc.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
    evDesc.wait = ZE_EVENT_SCOPE_FLAG_DEVICE;

    ze_event_handle_t evH2D = nullptr;
    ze_event_handle_t evD2H = nullptr;

    evDesc.index = 0;
    ZE_CHECK(zeEventCreate(eventPool, &evDesc, &evH2D));
    evDesc.index = 1;
    ZE_CHECK(zeEventCreate(eventPool, &evDesc, &evD2H));

    // ------------------------------------------------------------------
    // 7) Prepare host buffers
    // ------------------------------------------------------------------
    std::vector<float> hostSrc(N), hostDst(N, 0.0f);
    for (std::size_t i = 0; i < N; ++i) {
        hostSrc[i] = static_cast<float>(i % 1000);
    }

    // ------------------------------------------------------------------
    // 8) Allocate device memory
    // ------------------------------------------------------------------
    ze_device_mem_alloc_desc_t devAllocDesc{};
    devAllocDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    devAllocDesc.pNext = nullptr;
    devAllocDesc.flags = 0;
    devAllocDesc.ordinal = 0;

    void* devPtr = nullptr;
    ZE_CHECK(zeMemAllocDevice(
        context,
        &devAllocDesc,
        bytes,
        4096,
        device,
        &devPtr
    ));

    // ------------------------------------------------------------------
    // 9) H2D copy with event + host timing
    // ------------------------------------------------------------------
    ZE_CHECK(zeEventHostReset(evH2D));
    ZE_CHECK(zeCommandListReset(cmdList));

    auto t_h2d_start = clock_t::now();

    ZE_CHECK(zeCommandListAppendMemoryCopy(
        cmdList,
        devPtr,             // dst
        hostSrc.data(),     // src
        bytes,
        evH2D,              // signal event when done
        0, nullptr          // no wait events
    ));

    ZE_CHECK(zeCommandListClose(cmdList));
    ZE_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue, 1, &cmdList, nullptr));

    // Wait for event => copy finished
    ZE_CHECK(zeEventHostSynchronize(evH2D, UINT64_MAX));

    auto t_h2d_end = clock_t::now();
    double h2d_ms = std::chrono::duration<double, std::milli>(t_h2d_end - t_h2d_start).count();

    // ------------------------------------------------------------------
    // 10) D2H copy with event + host timing
    // ------------------------------------------------------------------
    ZE_CHECK(zeEventHostReset(evD2H));
    ZE_CHECK(zeCommandListReset(cmdList));

    auto t_d2h_start = clock_t::now();

    ZE_CHECK(zeCommandListAppendMemoryCopy(
        cmdList,
        hostDst.data(),     // dst
        devPtr,             // src
        bytes,
        evD2H,              // signal event
        0, nullptr
    ));

    ZE_CHECK(zeCommandListClose(cmdList));
    ZE_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue, 1, &cmdList, nullptr));

    ZE_CHECK(zeEventHostSynchronize(evD2H, UINT64_MAX));

    auto t_d2h_end = clock_t::now();
    double d2h_ms = std::chrono::duration<double, std::milli>(t_d2h_end - t_d2h_start).count();

    // ------------------------------------------------------------------
    // 11) Validate data
    // ------------------------------------------------------------------
    bool ok = (std::memcmp(hostSrc.data(), hostDst.data(), bytes) == 0);
    std::cout << "Validation: " << (ok ? "OK" : "MISMATCH") << "\n";

    // ------------------------------------------------------------------
    // 12) Print human summary + CSV
    // ------------------------------------------------------------------
    std::cout << "H2D: " << h2d_ms << " ms\n";
    std::cout << "D2H: " << d2h_ms << " ms\n";

    std::cout << "CSV,N,bytes,h2d_ms,d2h_ms\n";
    std::cout << "CSV,"
              << N << ","
              << bytes << ","
              << h2d_ms << ","
              << d2h_ms << "\n";

    // ------------------------------------------------------------------
    // 13) Cleanup
    // ------------------------------------------------------------------
    ZE_CHECK(zeMemFree(context, devPtr));
    ZE_CHECK(zeEventDestroy(evH2D));
    ZE_CHECK(zeEventDestroy(evD2H));
    ZE_CHECK(zeEventPoolDestroy(eventPool));
    ZE_CHECK(zeCommandListDestroy(cmdList));
    ZE_CHECK(zeCommandQueueDestroy(cmdQueue));
    ZE_CHECK(zeContextDestroy(context));

    return ok ? 0 : 1;
}
