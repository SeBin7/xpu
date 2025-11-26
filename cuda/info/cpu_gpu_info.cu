// cpu_gpu_info.cu
// Build: nvcc -O2 cpu_gpu_info.cu -o cpu_gpu_info
// Run  : ./cpu_gpu_info

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <cuda_runtime.h>

// Simple CUDA error check
#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n",                    \
                         __FILE__, __LINE__, cudaGetErrorString(err));        \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// ---------------- CPU info helpers ----------------

std::string read_cpu_model() {
    std::ifstream fin("/proc/cpuinfo");
    if (!fin.is_open()) return "Unknown CPU (cannot open /proc/cpuinfo)";

    std::string line;
    while (std::getline(fin, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                return std::string(line.begin() + pos + 2, line.end());
            }
        }
    }
    return "Unknown CPU model";
}

std::string read_cpu_vendor() {
    std::ifstream fin("/proc/cpuinfo");
    if (!fin.is_open()) return "Unknown vendor";

    std::string line;
    while (std::getline(fin, line)) {
        if (line.rfind("vendor_id", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                return std::string(line.begin() + pos + 2, line.end());
            }
        }
    }
    return "Unknown vendor";
}

int read_cpu_logical_cores() {
    std::ifstream fin("/proc/cpuinfo");
    if (!fin.is_open()) return -1;
    int cores = 0;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.rfind("processor", 0) == 0) {
            cores++;
        }
    }
    return cores;
}

int read_cpu_physical_cores() {
    std::ifstream fin("/proc/cpuinfo");
    if (!fin.is_open()) return -1;

    std::string line;
    int cores_per_socket = -1;
    int sockets = 0;
    bool first_proc = true;

    while (std::getline(fin, line)) {
        if (line.rfind("physical id", 0) == 0 && first_proc) {
            // Count sockets via unique physical id if needed
            // For most desktop cases, sockets = 1
            sockets = 1;
        }
        if (line.rfind("cpu cores", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                cores_per_socket = std::atoi(line.c_str() + pos + 1);
                break;
            }
        }
    }

    if (cores_per_socket <= 0) return -1;
    if (sockets <= 0) sockets = 1;
    return cores_per_socket * sockets;
}

double read_cpu_mhz() {
    std::ifstream fin("/proc/cpuinfo");
    if (!fin.is_open()) return -1.0;

    std::string line;
    while (std::getline(fin, line)) {
        if (line.rfind("cpu MHz", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                return std::atof(line.c_str() + pos + 1);
            }
        }
    }
    return -1.0;
}

int read_cpu_cache_kb() {
    std::ifstream fin("/proc/cpuinfo");
    if (!fin.is_open()) return -1;

    std::string line;
    while (std::getline(fin, line)) {
        if (line.rfind("cache size", 0) == 0) {
            std::istringstream iss(line);
            std::string key, unit;
            int value_kb = 0;
            iss >> key >> value_kb >> unit;
            return value_kb;
        }
    }
    return -1;
}

long long read_mem_total_kb() {
    std::ifstream fin("/proc/meminfo");
    if (!fin.is_open()) return -1;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::istringstream iss(line);
            std::string key, unit;
            long long value_kb = 0;
            iss >> key >> value_kb >> unit;
            return value_kb;
        }
    }
    return -1;
}

// ---------------- GPU info helpers ----------------

// Approximate cores per SM for some common architectures
int cores_per_sm(int major, int minor) {
    // This is an approximation table for typical NVIDIA GPUs
    if (major == 3) {          // Kepler
        if (minor == 0 || minor == 2) return 192;
        if (minor == 5 || minor == 7) return 192;
    } else if (major == 5) {   // Maxwell
        if (minor == 0 || minor == 2) return 128;
    } else if (major == 6) {   // Pascal
        if (minor == 0) return 64;   // P100
        if (minor == 1) return 128;  // GTX 1080, 1070, 1060 etc.
        if (minor == 2) return 128;  // Tegra X2
    } else if (major == 7) {   // Volta/Turing
        if (minor == 0) return 64;   // V100
        if (minor == 5) return 64;   // Turing
    } else if (major == 8) {   // Ampere
        if (minor == 0) return 64;   // A100
        if (minor == 6) return 128;  // RTX 30-series
    } else if (major == 9) {   // Hopper (approx)
        return 128;
    }
    return -1; // unknown
}

void print_gpu_info() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err == cudaErrorNoDevice) {
        std::printf("No CUDA-capable GPU found.\n");
        return;
    }
    CHECK_CUDA(err);

    std::printf("=== CUDA GPU Info ===\n");
    std::printf("Device count: %d\n\n", device_count);

    for (int dev = 0; dev < device_count; ++dev) {
        cudaDeviceProp prop{};
        CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

        int cpsm = cores_per_sm(prop.major, prop.minor);
        int total_cores = (cpsm > 0) ? cpsm * prop.multiProcessorCount : -1;

        double core_clock_ghz = prop.clockRate / 1e6;            // kHz -> GHz
        double core_clock_hz  = prop.clockRate * 1000.0;         // kHz -> Hz

        double peak_tflops = -1.0;
        if (total_cores > 0) {
            // Assuming 2 FLOPs per cycle (FMA)
            peak_tflops = (double)total_cores * core_clock_hz * 2.0 / 1e12;
        }

        double mem_bw_gbs = -1.0;
        if (prop.memoryClockRate > 0 && prop.memoryBusWidth > 0) {
            // memoryClockRate in kHz, DDR -> *2
            double mem_clock_hz = prop.memoryClockRate * 1000.0;
            double bytes_per_cycle = (prop.memoryBusWidth / 8.0);
            double bw_bytes_per_s = 2.0 * mem_clock_hz * bytes_per_cycle;
            mem_bw_gbs = bw_bytes_per_s / 1e9;
        }

        std::printf("[GPU %d]\n", dev);
        std::printf("  Name                 : %s\n", prop.name);
        std::printf("  Compute capability   : %d.%d (sm_%d%d)\n",
                    prop.major, prop.minor, prop.major, prop.minor);
        std::printf("  MultiProcessors      : %d\n", prop.multiProcessorCount);
        if (total_cores > 0) {
            std::printf("  CUDA cores / SM      : %d (approx)\n", cpsm);
            std::printf("  CUDA cores total     : %d (approx)\n", total_cores);
        } else {
            std::printf("  CUDA cores           : N/A (unknown mapping)\n");
        }
        std::printf("  Core clock           : %.3f GHz\n", core_clock_ghz);
        std::printf("  Global memory        : %.2f GB\n",
                    prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
        std::printf("  Shared mem / block   : %zu KB\n",
                    prop.sharedMemPerBlock / 1024);
        std::printf("  Registers / block    : %d\n", prop.regsPerBlock);
        std::printf("  Warp size            : %d\n", prop.warpSize);
        std::printf("  Max threads / block  : %d\n", prop.maxThreadsPerBlock);
        std::printf("  Max threads / SM     : %d\n", prop.maxThreadsPerMultiProcessor);
        std::printf("  Max threads dim      : (%d, %d, %d)\n",
                    prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        std::printf("  Max grid size        : (%d, %d, %d)\n",
                    prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
        std::printf("  Memory clock (kHz)   : %d\n", prop.memoryClockRate);
        std::printf("  Memory bus width     : %d bits\n", prop.memoryBusWidth);
        if (mem_bw_gbs > 0.0) {
            std::printf("  Theoretical mem BW   : %.2f GB/s\n", mem_bw_gbs);
        } else {
            std::printf("  Theoretical mem BW   : N/A\n");
        }
        std::printf("  L2 cache size        : %d KB\n",
                    prop.l2CacheSize / 1024);
        if (peak_tflops > 0.0) {
            std::printf("  Peak FP32 (FMA)      : %.2f TFLOPS (approx)\n", peak_tflops);
        } else {
            std::printf("  Peak FP32 (FMA)      : N/A\n");
        }
        std::printf("  PCI BusID            : %d:%d:%d\n",
                    prop.pciBusID, prop.pciDeviceID, prop.pciDomainID);
        std::printf("\n");
    }
}

int main() {
    // CPU info
    std::printf("=== CPU Info ===\n");
    std::string cpu_vendor = read_cpu_vendor();
    std::string cpu_model  = read_cpu_model();
    int logical_cores      = read_cpu_logical_cores();
    int physical_cores     = read_cpu_physical_cores();
    double cpu_mhz         = read_cpu_mhz();
    int cache_kb           = read_cpu_cache_kb();
    long long mem_kb       = read_mem_total_kb();

    std::printf("Vendor       : %s\n", cpu_vendor.c_str());
    std::printf("Model name   : %s\n", cpu_model.c_str());
    if (logical_cores > 0) {
        std::printf("Logical cores: %d\n", logical_cores);
    } else {
        std::printf("Logical cores: Unknown\n");
    }
    if (physical_cores > 0) {
        std::printf("Physical cores: %d\n", physical_cores);
    } else {
        std::printf("Physical cores: Unknown\n");
    }
    if (cpu_mhz > 0.0) {
        std::printf("CPU clock    : %.2f MHz (current)\n", cpu_mhz);
    } else {
        std::printf("CPU clock    : Unknown\n");
    }
    if (cache_kb > 0) {
        std::printf("L3 cache     : %d KB\n", cache_kb);
    } else {
        std::printf("L3 cache     : Unknown\n");
    }
    if (mem_kb > 0) {
        double mem_gb = mem_kb / (1024.0 * 1024.0);
        std::printf("Memory total : %.2f GB\n", mem_gb);
    } else {
        std::printf("Memory total : Unknown\n");
    }
    std::printf("\n");

    // GPU info
    print_gpu_info();

    return 0;
}
