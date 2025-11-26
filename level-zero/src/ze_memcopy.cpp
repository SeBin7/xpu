// ze_memcopy.cpp
// Simple Level Zero H2D / D2H memcpy benchmark with verification.

#include <level_zero/ze_api.h>

#include <iostream>
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <stdexcept>

#define ZE_CHECK(call)                                                         \
    do {                                                                       \
        ze_result_t _status = (call);                                          \
        if (_status != ZE_RESULT_SUCCESS) {                                    \
            std::cerr << "ZE error " << _status                                \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";        \
            std::terminate();                                                  \
        }                                                                      \
    } while (0)

int main(int argc, char** argv) {
    // ------------------------------------------------------------------
    // 0) Initialize Level Zero
    // ------------------------------------------------------------------
    ZE_CHECK(zeInit(0));

    // ------------------------------------------------------------------
    // 1) Pick driver 0, device 0 (your Arc GPU)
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

    // ------------------------------------------------------------------
    // 2) Create context
    // ------------------------------------------------------------------
    ze_context_handle_t context = nullptr;
    ze_context_desc_t ctxDesc{};
    ctxDesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
    ctxDesc.pNext = nullptr;
    ctxDesc.flags = 0;
    ZE_CHECK(zeContextCreate(driver, &ctxDesc, &context));

    // ------------------------------------------------------------------
    // 3) Create command queue (ordinal 0, index 0)
    // ------------------------------------------------------------------
    ze_command_queue_desc_t cqDesc{};
    cqDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    cqDesc.pNext = nullptr;
    cqDesc.ordinal = 0; // Usually 0 is a valid compute queue group
    cqDesc.index = 0;
    cqDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    cqDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

    ze_command_queue_handle_t cmdQueue = nullptr;
    ZE_CHECK(zeCommandQueueCreate(context, device, &cqDesc, &cmdQueue));

    // ------------------------------------------------------------------
    // 4) Create command list
    // ------------------------------------------------------------------
    ze_command_list_desc_t clDesc{};
    clDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    clDesc.pNext = nullptr;
    clDesc.commandQueueGroupOrdinal = 0; // same group as queue

    ze_command_list_handle_t cmdList = nullptr;
    ZE_CHECK(zeCommandListCreate(context, device, &clDesc, &cmdList));

    // ------------------------------------------------------------------
    // 5) Prepare host buffers
    // ------------------------------------------------------------------
    std::size_t N = 1 << 20; // 1M elements
    std::size_t bytes = N * sizeof(float);

    std::vector<float> hostSrc(N), hostDst(N, 0.0f);
    for (std::size_t i = 0; i < N; ++i) {
        hostSrc[i] = static_cast<float>(i % 1000);
    }

    // ------------------------------------------------------------------
    // 6) Allocate device memory
    // ------------------------------------------------------------------
    ze_device_mem_alloc_desc_t devAllocDesc{};
    devAllocDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    devAllocDesc.pNext = nullptr;
    devAllocDesc.flags = 0;
    devAllocDesc.ordinal = 0; // memory heap ordinal

    void* devPtr = nullptr;
    ZE_CHECK(zeMemAllocDevice(
        context,
        &devAllocDesc,
        bytes,
        4096,   // alignment
        device,
        &devPtr
    ));

    std::cout << "Allocated " << bytes / (1024.0 * 1024.0)
              << " MB on device.\n";

    // ------------------------------------------------------------------
    // 7) H2D copy: hostSrc -> devPtr
    // ------------------------------------------------------------------
    ZE_CHECK(zeCommandListReset(cmdList));

    auto tH2D_start = std::chrono::high_resolution_clock::now();

    ZE_CHECK(zeCommandListAppendMemoryCopy(
        cmdList,
        devPtr,                // dst
        hostSrc.data(),        // src
        bytes,
        nullptr, 0, nullptr    // no signal event, no wait list
    ));

    ZE_CHECK(zeCommandListClose(cmdList));
    ZE_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue, 1, &cmdList, nullptr));
    ZE_CHECK(zeCommandQueueSynchronize(cmdQueue, UINT64_MAX));

    auto tH2D_end = std::chrono::high_resolution_clock::now();

    // ------------------------------------------------------------------
    // 8) D2H copy: devPtr -> hostDst
    // ------------------------------------------------------------------
    ZE_CHECK(zeCommandListReset(cmdList));

    auto tD2H_start = std::chrono::high_resolution_clock::now();

    ZE_CHECK(zeCommandListAppendMemoryCopy(
        cmdList,
        hostDst.data(),   // dst
        devPtr,           // src
        bytes,
        nullptr, 0, nullptr
    ));

    ZE_CHECK(zeCommandListClose(cmdList));
    ZE_CHECK(zeCommandQueueExecuteCommandLists(cmdQueue, 1, &cmdList, nullptr));
    ZE_CHECK(zeCommandQueueSynchronize(cmdQueue, UINT64_MAX));

    auto tD2H_end = std::chrono::high_resolution_clock::now();

    // ------------------------------------------------------------------
    // 9) Validate data
    // ------------------------------------------------------------------
    bool ok = (std::memcmp(hostSrc.data(), hostDst.data(), bytes) == 0);
    std::cout << "Validation: " << (ok ? "OK" : "MISMATCH") << "\n";

    // ------------------------------------------------------------------
    // 10) Print timings & bandwidth
    // ------------------------------------------------------------------
    using ms_f = std::chrono::duration<double, std::milli>;
    double h2d_ms = std::chrono::duration_cast<ms_f>(tH2D_end - tH2D_start).count();
    double d2h_ms = std::chrono::duration_cast<ms_f>(tD2H_end - tD2H_start).count();

    double gb = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    double h2d_gbps = gb / (h2d_ms / 1000.0);
    double d2h_gbps = gb / (d2h_ms / 1000.0);

    std::cout << "N = " << N << " floats (" << gb << " GB)\n";
    std::cout << "[H2D] " << h2d_ms << " ms, " << h2d_gbps << " GB/s\n";
    std::cout << "[D2H] " << d2h_ms << " ms, " << d2h_gbps << " GB/s\n";

    // ------------------------------------------------------------------
    // 11) Cleanup
    // ------------------------------------------------------------------
    ZE_CHECK(zeMemFree(context, devPtr));
    ZE_CHECK(zeCommandListDestroy(cmdList));
    ZE_CHECK(zeCommandQueueDestroy(cmdQueue));
    ZE_CHECK(zeContextDestroy(context));

    return ok ? 0 : 1;
}
