#include <level_zero/ze_api.h>
#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdlib>

// Simple macro for error checking
#define ZE_CHECK(call)                                                         \
    do {                                                                       \
        ze_result_t _status = (call);                                          \
        if (_status != ZE_RESULT_SUCCESS) {                                    \
            std::cerr << "Error: " << #call << " failed with code "            \
                      << _status << std::endl;                                 \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

int main() {
    // 1) Initialize Level Zero for GPU devices only
    ZE_CHECK(zeInit(ZE_INIT_FLAG_GPU_ONLY));

    // 2) Enumerate drivers
    uint32_t driverCount = 0;
    ZE_CHECK(zeDriverGet(&driverCount, nullptr));
    if (driverCount == 0) {
        std::cerr << "No Level Zero drivers found." << std::endl;
        return 0;
    }

    std::vector<ze_driver_handle_t> drivers(driverCount);
    ZE_CHECK(zeDriverGet(&driverCount, drivers.data()));

    std::cout << "Found " << driverCount << " driver(s)\n";

    for (uint32_t d = 0; d < driverCount; ++d) {
        ze_driver_handle_t drv = drivers[d];

        ze_driver_properties_t drvProps{};
        drvProps.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
        drvProps.pNext = nullptr;
        ZE_CHECK(zeDriverGetProperties(drv, &drvProps));

        uint32_t ver = drvProps.driverVersion;

        std::cout << "\n=== Driver " << d << " ===\n";
        std::cout << "  Driver Version (드라이버 버전): 0x"
                  << std::hex << ver << std::dec
                  << " (" << ver << ")\n";

        // 3) Enumerate devices under this driver
        uint32_t deviceCount = 0;
        ZE_CHECK(zeDeviceGet(drv, &deviceCount, nullptr));
        if (deviceCount == 0) {
            std::cout << "  No devices for this driver.\n";
            continue;
        }

        std::vector<ze_device_handle_t> devices(deviceCount);
        ZE_CHECK(zeDeviceGet(drv, &deviceCount, devices.data()));

        for (uint32_t i = 0; i < deviceCount; ++i) {
            ze_device_handle_t dev = devices[i];

            ze_device_properties_t devProps{};
            devProps.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            devProps.pNext = nullptr;
            ZE_CHECK(zeDeviceGetProperties(dev, &devProps));

            std::cout << "\n  --- Device " << i << " ---\n";
            std::cout << "    Name (이름, Name)            : " << devProps.name << "\n";

            const char* type_en = "Other";
            const char* type_ko = "기타 장치";
            if (devProps.type == ZE_DEVICE_TYPE_GPU) {
                type_en = "GPU";
                type_ko = "그래픽 프로세서";
            }
            std::cout << "    Type (타입, Type)           : "
                      << type_en << " (" << type_ko << ")\n";

            uint32_t vendorId = devProps.vendorId;
            uint32_t deviceId = devProps.deviceId;

            std::cout << "    Vendor ID (제조사 ID, Vendor): 0x"
                      << std::hex << vendorId << std::dec
                      << " (" << vendorId << ")\n";

            std::cout << "    Device ID (장치 ID, Device) : 0x"
                      << std::hex << deviceId << std::dec
                      << " (" << deviceId << ")\n";

            // 4) Compute properties
            ze_device_compute_properties_t compProps{};
            compProps.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
            compProps.pNext = nullptr;
            ZE_CHECK(zeDeviceGetComputeProperties(dev, &compProps));

            std::cout << "    Max total group size (최대 워크그룹 크기 합): "
                      << compProps.maxTotalGroupSize << "\n";
            std::cout << "    Max group size (X,Y,Z) (축별 최대 워크그룹 크기): "
                      << compProps.maxGroupSizeX << ", "
                      << compProps.maxGroupSizeY << ", "
                      << compProps.maxGroupSizeZ << "\n";

            // 5) Memory properties (VRAM / memory modules)
            uint32_t memCount = 0;
            ZE_CHECK(zeDeviceGetMemoryProperties(dev, &memCount, nullptr));
            if (memCount == 0) {
                std::cout << "    Memory modules (메모리 모듈): 0\n";
                continue;
            }

            std::vector<ze_device_memory_properties_t> memProps(memCount);
            for (auto &m : memProps) {
                m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                m.pNext = nullptr;
            }
            ZE_CHECK(zeDeviceGetMemoryProperties(dev, &memCount, memProps.data()));

            std::cout << "    Memory modules (메모리 모듈 수): " << memCount << "\n";
            for (uint32_t m = 0; m < memCount; ++m) {
                auto &mp = memProps[m];
                double sizeGB =
                    static_cast<double>(mp.totalSize) /
                    (1024.0 * 1024.0 * 1024.0);

                uint32_t flags = mp.flags;

                std::cout << "      [Module " << m << "] "
                          << "Size (용량, Size): "
                          << std::fixed << std::setprecision(2)
                          << sizeGB << " GB"
                          << " | Flags (플래그, Flags): 0x"
                          << std::hex << flags << std::dec
                          << " (" << flags << ")"
                          << " | Name (이름, Name): " << mp.name
                          << "\n";
            }
        }
    }

    return 0;
}
