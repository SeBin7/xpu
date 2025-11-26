// ze_info_v2.cpp
// Level Zero device / compute / memory info dumper (Arc + 현재 헤더 버전 호환)

#include <level_zero/ze_api.h>

#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdint>
#include <stdexcept>

#define ZE_CHECK(call)                                                   \
    do {                                                                 \
        ze_result_t _status = (call);                                    \
        if (_status != ZE_RESULT_SUCCESS) {                              \
            std::cerr << "ZE error " << _status                          \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";  \
            std::terminate();                                            \
        }                                                                \
    } while (0)

static const char* deviceTypeToStr(ze_device_type_t type) {
    switch (type) {
        case ZE_DEVICE_TYPE_GPU: return "GPU";
        case ZE_DEVICE_TYPE_CPU: return "CPU";
        case ZE_DEVICE_TYPE_VPU: return "VPU";
        case ZE_DEVICE_TYPE_MCA: return "MCA";
        default:                 return "UNKNOWN";
    }
}

int main() {
    ZE_CHECK(zeInit(0));

    uint32_t driverCount = 0;
    ZE_CHECK(zeDriverGet(&driverCount, nullptr));
    if (driverCount == 0) {
        std::cout << "No Level Zero drivers found.\n";
        return 0;
    }

    std::vector<ze_driver_handle_t> drivers(driverCount);
    ZE_CHECK(zeDriverGet(&driverCount, drivers.data()));

    for (uint32_t di = 0; di < driverCount; ++di) {
        ze_driver_handle_t drv = drivers[di];

        ze_driver_properties_t drvProps{};
        drvProps.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
        drvProps.pNext = nullptr;
        ZE_CHECK(zeDriverGetProperties(drv, &drvProps));

        std::cout << "=== Driver " << di << " ===\n";
        std::cout << "  Driver UUID: ";
        for (int k = 0; k < ZE_MAX_DRIVER_UUID_SIZE; ++k) {
            std::cout << std::hex << std::setw(2) << std::setfill('0')
                      << static_cast<int>(drvProps.uuid.id[k]);
        }
        std::cout << std::dec << "\n";
        std::cout << "  Driver version (raw hex): 0x"
                  << std::hex << drvProps.driverVersion << std::dec << "\n\n";

        uint32_t deviceCount = 0;
        ZE_CHECK(zeDeviceGet(drv, &deviceCount, nullptr));
        if (deviceCount == 0) {
            std::cout << "  No devices on this driver.\n\n";
            continue;
        }

        std::vector<ze_device_handle_t> devices(deviceCount);
        ZE_CHECK(zeDeviceGet(drv, &deviceCount, devices.data()));

        for (uint32_t di2 = 0; di2 < deviceCount; ++di2) {
            ze_device_handle_t dev = devices[di2];

            // ---------------------------
            // 1) 기본 Device Properties
            // ---------------------------
            ze_device_properties_t devProps{};
            devProps.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            devProps.pNext = nullptr;
            ZE_CHECK(zeDeviceGetProperties(dev, &devProps));

            std::cout << "--- Device " << di2 << " ---\n";
            std::cout << "  Name      : " << devProps.name << "\n";
            std::cout << "  Type      : " << deviceTypeToStr(devProps.type) << "\n";
            std::cout << "  Vendor ID : 0x" << std::hex << devProps.vendorId
                      << " (" << std::dec << devProps.vendorId << ")\n";
            std::cout << "  Device ID : 0x" << std::hex << devProps.deviceId
                      << " (" << std::dec << devProps.deviceId << ")\n\n";

            // ---------------------------
            // 2) Compute Properties (워크그룹/SLM/서브그룹)
            // ---------------------------
            ze_device_compute_properties_t compProps{};
            compProps.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
            compProps.pNext = nullptr;
            ZE_CHECK(zeDeviceGetComputeProperties(dev, &compProps));

            std::cout << "  [Compute Properties]\n";
            std::cout << "    Max total group size    : "
                      << compProps.maxTotalGroupSize << "\n";
            std::cout << "    Max group size (X,Y,Z)  : "
                      << compProps.maxGroupSizeX << ", "
                      << compProps.maxGroupSizeY << ", "
                      << compProps.maxGroupSizeZ << "\n";
            std::cout << "    Max group count (X,Y,Z) : "
                      << compProps.maxGroupCountX << ", "
                      << compProps.maxGroupCountY << ", "
                      << compProps.maxGroupCountZ << "\n";
            std::cout << "    Max shared local memory : "
                      << compProps.maxSharedLocalMemory / 1024.0 << " KB\n";

            std::cout << "    Subgroup sizes (" << compProps.numSubGroupSizes << "): ";
            if (compProps.numSubGroupSizes == 0) {
                std::cout << "(none)";
            } else {
                for (uint32_t i = 0; i < compProps.numSubGroupSizes; ++i) {
                    std::cout << compProps.subGroupSizes[i];
                    if (i + 1 < compProps.numSubGroupSizes) std::cout << ", ";
                }
            }
            std::cout << "\n\n";

            // ---------------------------
            // 3) Memory Properties (VRAM/DRAM 모듈 뽑기)
            // ---------------------------
            uint32_t memCount = 0;
            ZE_CHECK(zeDeviceGetMemoryProperties(dev, &memCount, nullptr));

            std::vector<ze_device_memory_properties_t> memProps(memCount);
            for (uint32_t i = 0; i < memCount; ++i) {
                memProps[i].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                memProps[i].pNext = nullptr;
            }
            ZE_CHECK(zeDeviceGetMemoryProperties(dev, &memCount, memProps.data()));

            std::cout << "  [Memory Modules] count=" << memCount << "\n";
            for (uint32_t i = 0; i < memCount; ++i) {
                double sizeGB =
                    static_cast<double>(memProps[i].totalSize) /
                    (1024.0 * 1024.0 * 1024.0);

                std::cout << "    [Module " << i << "] "
                          << std::fixed << std::setprecision(2)
                          << "size = " << sizeGB << " GB"
                          << " | flags = 0x" << std::hex << memProps[i].flags << std::dec
                          << " | name = " << memProps[i].name
                          << "\n";
            }

            std::cout << "\n";
        }

        std::cout << std::endl;
    }

    return 0;
}
