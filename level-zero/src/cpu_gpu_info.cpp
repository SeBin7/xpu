// cpu_gpu_info.cpp
// CPU + 메모리 + Level Zero GPU 정보 출력 (호스트 vs 디바이스 비교용)

#include <level_zero/ze_api.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <filesystem>
#include <cctype>

#include <sys/utsname.h>
#include <unistd.h>

#define ZE_CHECK(call)                                                   \
    do {                                                                 \
        ze_result_t _status = (call);                                    \
        if (_status != ZE_RESULT_SUCCESS) {                              \
            std::cerr << "ZE error " << _status                          \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";  \
            std::terminate();                                            \
        }                                                                \
    } while (0)

namespace fs = std::filesystem;

// ----------------------------------------------------
// 문자열 양쪽 공백 제거 유틸
// ----------------------------------------------------
static inline std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// ----------------------------------------------------
// CPU / 캐시 / 메모리 정보 구조체
// ----------------------------------------------------
struct CpuInfo {
    std::string vendor;        // 벤더 (GenuineIntel, AuthenticAMD 등)
    std::string modelName;     // 모델명
    std::string arch;          // 아키텍처 (x86_64 등)
    int physicalCores = 0;     // 물리 코어 수
    int logicalCores  = 0;     // 논리 스레드 수
    double mhz        = 0.0;   // 대략적인 클럭 (MHz)
    std::string flags;         // ISA 플래그 (SSE, AVX 등)
};

struct CpuCacheInfo {
    int level = 0;             // 캐시 레벨 (1, 2, 3 ...)
    std::string type;          // Data / Instruction / Unified
    long sizeKB = 0;           // 용량 (KB 단위)
};

struct SysMemInfo {
    long memTotalKB      = 0;  // 전체 메모리
    long memFreeKB       = 0;  // 완전 free
    long memAvailableKB  = 0;  // 사용 가능 (캐시/버퍼 감안)
    long buffersKB       = 0;
    long cachedKB        = 0;
    long swapTotalKB     = 0;
    long swapFreeKB      = 0;
};

// "32K", "256K", "20M" 같은 문자열을 KB 단위 정수로 변환
static long parseSizeKB(const std::string& s) {
    std::string digits;
    for (char c : s) {
        if (std::isdigit(static_cast<unsigned char>(c)))
            digits.push_back(c);
    }
    if (digits.empty()) return 0;
    long val = std::stol(digits);
    if (s.find('M') != std::string::npos || s.find('m') != std::string::npos) {
        return val * 1024;
    }
    // 단위가 없거나 K 이면 그대로 KB 취급
    return val;
}

// ----------------------------------------------------
// CPU 정보 수집
// ----------------------------------------------------
CpuInfo readCpuInfo() {
    CpuInfo info;

    // /proc/cpuinfo 에서 첫 번째 프로세서 블록만 읽어서 기본 정보 추출
    std::ifstream in("/proc/cpuinfo");
    if (in) {
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) break;  // 첫 프로세서 블록 끝
            auto pos = line.find(':');
            if (pos == std::string::npos) continue;
            std::string key = trim(line.substr(0, pos));
            std::string val = trim(line.substr(pos + 1));

            if (key == "vendor_id") {
                info.vendor = val;
            } else if (key == "model name") {
                info.modelName = val;
            } else if (key == "cpu MHz") {
                try { info.mhz = std::stod(val); } catch (...) {}
            } else if (key == "cpu cores") {
                try { info.physicalCores = std::stoi(val); } catch (...) {}
            } else if (key == "siblings") {
                try { info.logicalCores = std::stoi(val); } catch (...) {}
            } else if (key == "flags") {
                info.flags = val;
                // 보통 첫 블록의 마지막에 flags 가 나오므로 여기서 끝내도 됨
                break;
            }
        }
    }

    // uname 으로 아키텍처 정보 획득
    struct utsname uts{};
    if (uname(&uts) == 0) {
        info.arch = uts.machine;
    }

    // 코어 수 fallback 처리
    if (info.logicalCores == 0) {
        unsigned int hc = std::thread::hardware_concurrency();
        info.logicalCores = static_cast<int>(hc);
    }
    if (info.physicalCores == 0) {
        // 물리 코어를 못 찾았으면 일단 논리 코어와 동일하게 설정
        info.physicalCores = info.logicalCores;
    }

    return info;
}

std::vector<CpuCacheInfo> readCpuCaches() {
    std::vector<CpuCacheInfo> caches;
    const fs::path base("/sys/devices/system/cpu/cpu0/cache");
    if (!fs::exists(base)) {
        return caches;
    }

    // cpu0 기준으로 캐시 정보 탐색 (보통 모든 코어가 동일 구조)
    for (const auto& entry : fs::directory_iterator(base)) {
        if (!entry.is_directory()) continue;

        CpuCacheInfo ci;
        {
            std::ifstream f_level(entry.path() / "level");
            if (!(f_level >> ci.level)) continue;
        }
        {
            std::ifstream f_type(entry.path() / "type");
            if (!(f_type >> ci.type)) continue;
        }
        {
            std::ifstream f_size(entry.path() / "size");
            std::string s;
            if (!(f_size >> s)) continue;
            ci.sizeKB = parseSizeKB(s);
        }

        caches.push_back(ci);
    }

    return caches;
}

// ----------------------------------------------------
// 시스템 메모리(/proc/meminfo) 수집
// ----------------------------------------------------
SysMemInfo readSysMemInfo() {
    SysMemInfo m;
    std::ifstream in("/proc/meminfo");
    if (!in) {
        return m;
    }

    std::string line;
    while (std::getline(in, line)) {
        auto pos = line.find(':');
        if (pos == std::string::npos) continue;
        std::string key = trim(line.substr(0, pos));
        std::string rest = trim(line.substr(pos + 1));

        long valueKB = 0;
        {
            std::istringstream iss(rest);
            iss >> valueKB;  // kB 단위 값
        }

        if (key == "MemTotal") {
            m.memTotalKB = valueKB;
        } else if (key == "MemFree") {
            m.memFreeKB = valueKB;
        } else if (key == "MemAvailable") {
            m.memAvailableKB = valueKB;
        } else if (key == "Buffers") {
            m.buffersKB = valueKB;
        } else if (key == "Cached") {
            m.cachedKB = valueKB;
        } else if (key == "SwapTotal") {
            m.swapTotalKB = valueKB;
        } else if (key == "SwapFree") {
            m.swapFreeKB = valueKB;
        }
    }

    return m;
}

// ----------------------------------------------------
// CPU + 메모리 출력
// ----------------------------------------------------
void printCpuInfo() {
    CpuInfo cpu = readCpuInfo();
    auto caches = readCpuCaches();
    SysMemInfo mem = readSysMemInfo();

    // CPU 정보
    std::cout << "=== Host CPU ===\n";
    std::cout << "  Model           : " << cpu.modelName << "\n";
    std::cout << "  Vendor          : " << cpu.vendor << "\n";
    std::cout << "  Arch            : " << cpu.arch << "\n";
    std::cout << "  Cores (phys/log): "
              << cpu.physicalCores << " / " << cpu.logicalCores << "\n";
    if (cpu.mhz > 0.0) {
        std::cout << "  Clock (MHz)     : "
                  << std::fixed << std::setprecision(2) << cpu.mhz << "\n";
    }

    // 캐시 정보
    std::cout << "\n  [Cache Levels]\n";
    if (caches.empty()) {
        std::cout << "    (sysfs 에서 캐시 정보를 찾지 못함)\n";
    } else {
        for (const auto& c : caches) {
            double sizeMB = c.sizeKB / 1024.0;
            std::cout << "    L" << c.level << " " << c.type
                      << " : " << std::fixed << std::setprecision(2)
                      << sizeMB << " MB (" << c.sizeKB << " KB)\n";
        }
    }

    // 메모리 정보
    std::cout << "\n=== Host Memory ===\n";
    auto kbToGB = [](long kb) {
        return static_cast<double>(kb) / (1024.0 * 1024.0);
    };

    if (mem.memTotalKB > 0) {
        std::cout << "  MemTotal      : "
                  << std::fixed << std::setprecision(2)
                  << kbToGB(mem.memTotalKB) << " GB ("
                  << mem.memTotalKB << " KB)\n";
    }
    if (mem.memAvailableKB > 0) {
        std::cout << "  MemAvailable  : "
                  << std::fixed << std::setprecision(2)
                  << kbToGB(mem.memAvailableKB) << " GB ("
                  << mem.memAvailableKB << " KB)\n";
    }
    if (mem.memFreeKB > 0) {
        std::cout << "  MemFree       : "
                  << std::fixed << std::setprecision(2)
                  << kbToGB(mem.memFreeKB) << " GB ("
                  << mem.memFreeKB << " KB)\n";
    }
    if (mem.buffersKB > 0 || mem.cachedKB > 0) {
        std::cout << "  Buffers       : "
                  << std::fixed << std::setprecision(2)
                  << kbToGB(mem.buffersKB) << " GB ("
                  << mem.buffersKB << " KB)\n";
        std::cout << "  Cached        : "
                  << std::fixed << std::setprecision(2)
                  << kbToGB(mem.cachedKB) << " GB ("
                  << mem.cachedKB << " KB)\n";
    }
    if (mem.swapTotalKB > 0) {
        std::cout << "  SwapTotal     : "
                  << std::fixed << std::setprecision(2)
                  << kbToGB(mem.swapTotalKB) << " GB ("
                  << mem.swapTotalKB << " KB)\n";
        std::cout << "  SwapFree      : "
                  << std::fixed << std::setprecision(2)
                  << kbToGB(mem.swapFreeKB) << " GB ("
                  << mem.swapFreeKB << " KB)\n";
    }

    if (!cpu.flags.empty()) {
        std::cout << "\n  [ISA Flags]\n";
        std::cout << "    " << cpu.flags << "\n";
    }

    std::cout << "\n";
}

// ----------------------------------------------------
// Level Zero 쪽 GPU/디바이스 정보
// ----------------------------------------------------

// 디바이스 타입 문자열 변환
static const char* deviceTypeToStr(ze_device_type_t type) {
    switch (type) {
        case ZE_DEVICE_TYPE_GPU: return "GPU";
        case ZE_DEVICE_TYPE_CPU: return "CPU";
        case ZE_DEVICE_TYPE_VPU: return "VPU";
        case ZE_DEVICE_TYPE_MCA: return "MCA";
        default:                 return "UNKNOWN";
    }
}

// 문자열 벡터를 "A | B | C" 형태로 합치는 유틸
static std::string joinStrings(const std::vector<std::string>& items,
                               const std::string& sep = " | ")
{
    if (items.empty()) return "0";
    std::ostringstream oss;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) oss << sep;
        oss << items[i];
    }
    return oss.str();
}

// 부동소수점 연산 플래그(fp16/fp32/fp64 공통) 디코딩
static std::string fpFlagsToStr(ze_device_fp_flags_t flags)
{
    using F = ze_device_fp_flag_t;
    std::vector<std::string> out;

    if (flags & ZE_DEVICE_FP_FLAG_DENORM)              out.emplace_back("DENORM");
    if (flags & ZE_DEVICE_FP_FLAG_INF_NAN)             out.emplace_back("INF_NAN");
    if (flags & ZE_DEVICE_FP_FLAG_ROUND_TO_NEAREST)    out.emplace_back("ROUND_TO_NEAREST");
    if (flags & ZE_DEVICE_FP_FLAG_ROUND_TO_ZERO)       out.emplace_back("ROUND_TO_ZERO");
    if (flags & ZE_DEVICE_FP_FLAG_ROUND_TO_INF)        out.emplace_back("ROUND_TO_INF");
    if (flags & ZE_DEVICE_FP_FLAG_FMA)                 out.emplace_back("FMA");
    if (flags & ZE_DEVICE_FP_FLAG_ROUNDED_DIVIDE_SQRT) out.emplace_back("ROUND_DIV_SQRT");
    if (flags & ZE_DEVICE_FP_FLAG_SOFT_FLOAT)          out.emplace_back("SOFT_FLOAT");

    return joinStrings(out);
}

// 모듈 기능 플래그 (FP16 / FP64 / INT64_ATOMICS / DP4A 등)
static std::string moduleFlagsToStr(ze_device_module_flags_t flags)
{
    using M = ze_device_module_flag_t;
    std::vector<std::string> out;

    if (flags & ZE_DEVICE_MODULE_FLAG_FP16)           out.emplace_back("FP16");
    if (flags & ZE_DEVICE_MODULE_FLAG_FP64)           out.emplace_back("FP64");
    if (flags & ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS) out.emplace_back("INT64_ATOMICS");
    if (flags & ZE_DEVICE_MODULE_FLAG_DP4A)          out.emplace_back("DP4A");

    return joinStrings(out);
}

// 커맨드 큐 그룹 플래그 (compute / copy / cooperative / metrics)
static std::string queueGroupFlagsToStr(ze_command_queue_group_property_flags_t flags)
{
    using Q = ze_command_queue_group_property_flag_t;
    std::vector<std::string> out;

    if (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)
        out.emplace_back("COMPUTE");
    if (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY)
        out.emplace_back("COPY");
    if (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE_KERNELS)
        out.emplace_back("COOPERATIVE_KERNELS");
    if (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_METRICS)
        out.emplace_back("METRICS");

    return joinStrings(out);
}

// GPU/디바이스 전체 정보 출력
void printGpuInfo()
{
    // Level Zero 초기화 (GPU만 대상)
    ZE_CHECK(zeInit(ZE_INIT_FLAG_GPU_ONLY));

    uint32_t driverCount = 0;
    ZE_CHECK(zeDriverGet(&driverCount, nullptr));
    if (driverCount == 0) {
        std::cout << "No Level Zero drivers found.\n";
        return;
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
        std::cout << std::hex << std::setfill('0');
        for (uint32_t i = 0; i < ZE_MAX_DRIVER_UUID_SIZE; ++i) {
            std::cout << std::setw(2)
                      << static_cast<unsigned int>(drvProps.uuid.id[i]);
        }
        std::cout << std::dec << std::setfill(' ') << "\n";
        std::cout << "  Driver version (raw hex): 0x"
                  << std::hex << drvProps.driverVersion << std::dec << "\n\n";

        uint32_t devCount = 0;
        ZE_CHECK(zeDeviceGet(drv, &devCount, nullptr));
        if (devCount == 0) {
            std::cout << "  No devices on this driver.\n\n";
            continue;
        }

        std::vector<ze_device_handle_t> devices(devCount);
        ZE_CHECK(zeDeviceGet(drv, &devCount, devices.data()));

        for (uint32_t di2 = 0; di2 < devCount; ++di2) {
            ze_device_handle_t dev = devices[di2];

            // 1) 기본 디바이스 정보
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

            // 2) HW Topology (EU/스레드/FP32 lane 수)
            std::cout << "  [HW Topology]\n";
            std::cout << "    Slices              : " << devProps.numSlices << "\n";
            std::cout << "    Subslices / slice   : " << devProps.numSubslicesPerSlice << "\n";
            std::cout << "    EUs / subslice      : " << devProps.numEUsPerSubslice << "\n";
            std::cout << "    Threads / EU        : " << devProps.numThreadsPerEU << "\n";
            std::cout << "    SIMD width / EU     : " << devProps.physicalEUSimdWidth << "\n";

            uint64_t totalEUs =
                static_cast<uint64_t>(devProps.numSlices) *
                static_cast<uint64_t>(devProps.numSubslicesPerSlice) *
                static_cast<uint64_t>(devProps.numEUsPerSubslice);

            uint64_t totalThreads =
                totalEUs * static_cast<uint64_t>(devProps.numThreadsPerEU);

            uint64_t totalFP32Lanes =
                totalThreads * static_cast<uint64_t>(devProps.physicalEUSimdWidth);

            std::cout << "    Total EUs           : " << totalEUs << "\n";
            std::cout << "    Total HW threads    : " << totalThreads << "\n";
            std::cout << "    Approx FP32 lanes   : " << totalFP32Lanes << "\n\n";

            // 3) Compute Properties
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
                      << std::fixed << std::setprecision(2)
                      << (compProps.maxSharedLocalMemory / 1024.0) << " KB\n";

            // 4) Timing Properties (커널 타이밍 해상도)
            std::cout << "\n  [Timing Properties]\n";
            std::cout << "    timerResolution (ns)        : "
                      << devProps.timerResolution << "\n";
            std::cout << "    timestampValidBits          : "
                      << devProps.timestampValidBits << "\n";
            std::cout << "    kernelTimestampValidBits    : "
                      << devProps.kernelTimestampValidBits << "\n";

            // 5) 메모리 모듈 정보
            uint32_t memCount = 0;
            ZE_CHECK(zeDeviceGetMemoryProperties(dev, &memCount, nullptr));
            std::vector<ze_device_memory_properties_t> memProps(memCount);
            for (uint32_t mi = 0; mi < memCount; ++mi) {
                memProps[mi].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                memProps[mi].pNext = nullptr;
            }
            ZE_CHECK(zeDeviceGetMemoryProperties(dev, &memCount, memProps.data()));

            std::cout << "\n  [Memory Modules] count=" << memCount << "\n";
            for (uint32_t mi = 0; mi < memCount; ++mi) {
                const auto& m = memProps[mi];
                double sizeGB =
                    static_cast<double>(m.totalSize) / (1024.0 * 1024.0 * 1024.0);
                std::cout << "    [" << mi << "] size = "
                          << std::fixed << std::setprecision(2)
                          << sizeGB << " GB"
                          << " | maxClock = " << m.maxClockRate << " MHz"
                          << " | maxBusWidth = " << m.maxBusWidth << " bits"
                          << " | name = " << m.name << "\n";
            }

            // 6) Module Properties (FP16/FP32/FP64 플래그 등)
            ze_device_module_properties_t modProps{};
            modProps.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
            modProps.pNext = nullptr;
            ZE_CHECK(zeDeviceGetModuleProperties(dev, &modProps));

            std::cout << "\n  [Module Properties]\n";
            std::cout << "    SPIR-V version supported   : "
                      << modProps.spirvVersionSupported << "\n";
            std::cout << "    Module flags               : "
                      << moduleFlagsToStr(modProps.flags)
                      << " (raw=0x" << std::hex << modProps.flags << std::dec << ")\n";
            std::cout << "    FP16 flags                 : "
                      << fpFlagsToStr(modProps.fp16flags)
                      << " (raw=0x" << std::hex << modProps.fp16flags << std::dec << ")\n";
            std::cout << "    FP32 flags                 : "
                      << fpFlagsToStr(modProps.fp32flags)
                      << " (raw=0x" << std::hex << modProps.fp32flags << std::dec << ")\n";
            std::cout << "    FP64 flags                 : "
                      << fpFlagsToStr(modProps.fp64flags)
                      << " (raw=0x" << std::hex << modProps.fp64flags << std::dec << ")\n";
            std::cout << "    Max arguments size (bytes) : "
                      << modProps.maxArgumentsSize << "\n";

            // 7) Command Queue Groups (compute/copy 엔진 개수)
            uint32_t qGroupCount = 0;
            ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(
                dev, &qGroupCount, nullptr));

            std::vector<ze_command_queue_group_properties_t> qProps(qGroupCount);
            for (uint32_t qi = 0; qi < qGroupCount; ++qi) {
                qProps[qi].stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
                qProps[qi].pNext = nullptr;
            }
            ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(
                dev, &qGroupCount, qProps.data()));

            std::cout << "\n  [Command Queue Groups] count=" << qGroupCount << "\n";
            for (uint32_t qi = 0; qi < qGroupCount; ++qi) {
                const auto& q = qProps[qi];
                std::cout << "    [Group " << qi << "]\n";
                std::cout << "      flags           : "
                          << queueGroupFlagsToStr(q.flags)
                          << " (raw=0x" << std::hex << q.flags << std::dec << ")\n";
                std::cout << "      numQueues       : " << q.numQueues << "\n";
                std::cout << "      maxFillPattern  : "
                          << q.maxMemoryFillPatternSize << " bytes\n";
            }

            std::cout << "\n";
        }

        std::cout << std::endl;
    }
}

int main() {
    // 1) 호스트 CPU + 메모리 정보 출력
    printCpuInfo();

    // 2) Level Zero 디바이스(GPU/CPU 등) 정보 출력
    printGpuInfo();

    return 0;
}
