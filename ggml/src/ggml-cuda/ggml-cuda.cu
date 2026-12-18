#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/ar-quant.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/mmvq-cache-policy.cuh"  // wave-2 lane A: cache-policy WEIGHT loads
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/gcn-q8-gemm.cuh"
#include "ggml-cuda/gcn-kq-matvec.cuh"
#include "ggml-cuda/mm-tile-f.cuh"
#include "ggml-cuda/gdn-fuse.cuh"
#include "ggml-cuda/she-fuse.cuh"
#include "ggml-cuda/add-norm-q8.cuh"
#include "ggml-cuda/moe-dec8.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/moe-vec.cuh"
#include "ggml-cuda/q8_repack/repack.cuh"
#include "ggml-cuda/mmq-few.cuh"

#include <atomic>

// Opt-in per-type per-width histogram of fused MoE up/gate mat-vec launches, host side only, no synchronization.
// GGML_CUDA_REPACK_MOE_FUSION_STATS=1 prints the non-zero cells every 8192 launches and at process exit.
static std::atomic<uint64_t> g_repack_moe_fusion_hist[GGML_TYPE_COUNT][65];

// The repack fused epilogue implements SWIGLU, GEGLU, and SWIGLU_OAI at its fixed alpha 1.702 and limit 7.0.
// Anything else keeps its own GLU node.
static bool ggml_cuda_repack_fusion_glu_ok(const ggml_tensor * glu) {
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:
        case GGML_GLU_OP_GEGLU:
            return true;
        case GGML_GLU_OP_SWIGLU_OAI:
            return ggml_get_op_params_f32(glu, 2) == 1.702f && ggml_get_op_params_f32(glu, 3) == 7.0f;
        default:
            return false;
    }
}

static void ggml_cuda_repack_moe_fusion_dump() {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        for (int c = 0; c <= 64; c++) {
            const uint64_t n = g_repack_moe_fusion_hist[t][c].load(std::memory_order_relaxed);
            if (n != 0) {
                GGML_LOG_WARN("[repack-moe-fusion-stats] type=%s cols=%d launches=%llu\n",
                              ggml_type_name((ggml_type) t), c, (unsigned long long) n);
            }
        }
    }
}

static void ggml_cuda_repack_moe_fusion_count(ggml_type type, int cols) {
    static std::atomic<uint64_t> total{0};
    static std::atomic<bool> registered{false};
    if (!registered.load(std::memory_order_relaxed) && !registered.exchange(true, std::memory_order_acq_rel)) {
        atexit(ggml_cuda_repack_moe_fusion_dump);
    }
    if ((int) type < GGML_TYPE_COUNT) {
        g_repack_moe_fusion_hist[type][cols < 0 ? 0 : (cols > 64 ? 64 : cols)].fetch_add(1, std::memory_order_relaxed);
    }
    if ((total.fetch_add(1, std::memory_order_relaxed) + 1) % 8192 == 0) {
        ggml_cuda_repack_moe_fusion_dump();
    }
}
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/gdn-conv-scatter.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/tp-allreduce.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

// fusion bisection, default inactive: GGML_CUDA_FUSION_ONLY / GGML_CUDA_FUSION_SKIP take comma-separated
// sites ("fork", "main") or site:op pairs ("main:CONCAT"); GGML_CUDA_FUSION_TRACE=1 logs each distinct fusion once
static bool ggml_cuda_fusion_site_enabled(const char * site, ggml_op op) {
    static const char * only = getenv("GGML_CUDA_FUSION_ONLY");
    static const char * skip = getenv("GGML_CUDA_FUSION_SKIP");
    if (!only && !skip) {
        return true;
    }
    const std::string pair = std::string(",") + site + ":" + ggml_op_name(op) + ",";
    const std::string bare = std::string(",") + site + ",";
    const auto listed = [&](const char * list) {
        const std::string l = std::string(",") + list + ",";
        return l.find(pair) != std::string::npos || l.find(bare) != std::string::npos;
    };
    return (!only || listed(only)) && (!skip || !listed(skip));
}

static void ggml_cuda_fusion_site_trace(const char * site, const ggml_cgraph * cgraph, int i, int n_skip) {
    static const bool on = ggml_cuda_env_flag("GGML_CUDA_FUSION_TRACE");
    if (!on) {
        return;
    }
    static std::mutex mtx;
    static std::set<std::string> seen;
    std::string ops;
    for (int k = i; k <= i + n_skip; ++k) {
        ops += std::string(k == i ? "" : "+") + ggml_op_name(cgraph->nodes[k]->op);
    }
    const std::string key = std::string(site) + ":" + ggml_op_name(cgraph->nodes[i]->op) + " " + ops;
    std::lock_guard<std::mutex> lock(mtx);
    if (seen.insert(key).second) {
        GGML_LOG_WARN("[fusion-site] %s (first: %s)\n", key.c_str(), cgraph->nodes[i]->name);
    }
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

// GGML_CUDA_MALLOC_TRACE=1: log every device allocation and free made here (address, size) - for matching a GPU
// memory-fault address to the buffer it belonged to
static bool ggml_cuda_malloc_trace() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MALLOC_TRACE"); return e && atoi(e) != 0; }();
    return on;
}
static cudaError_t ggml_cuda_device_malloc_impl(void ** ptr, size_t size, int device);
static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    const cudaError_t err = ggml_cuda_device_malloc_impl(ptr, size, device);
    if (ggml_cuda_malloc_trace()) {
        fprintf(stderr, "[malloc-trace] dev %d alloc %p .. %p (%zu)%s\n", device, err == cudaSuccess ? *ptr : nullptr,
            err == cudaSuccess ? (void *) ((char *) *ptr + size) : nullptr, size, err == cudaSuccess ? "" : " FAILED");
    }
    return err;
}
static cudaError_t ggml_cuda_traced_free(void * ptr) {
    if (ggml_cuda_malloc_trace()) {
        int dev = -1;
        (void) cudaGetDevice(&dev);
        fprintf(stderr, "[malloc-trace] dev %d free %p\n", dev, ptr);
    }
    return cudaFree(ptr);
}
static cudaError_t ggml_cuda_device_malloc_impl(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        bool freed = false;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(ggml_cuda_traced_free(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
                freed = true;
            }
        }
        if (freed) {
            // Every cached scratch pointer just died. Captured graphs may bake
            // these pointers with no tensor->data change, so bump the global
            // scratch generation: post-alloc uid hashes and meta token-graph
            // replays invalidate on it.
            ggml_scratch_gen_bump("cuda pool OOM flush");
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc_impl(size_t size, size_t * actual_size, bool fallible) {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            if (fallible) {
                *actual_size = 0;
                return nullptr;
            }
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void * alloc(size_t size, size_t * actual_size) override {
        return alloc_impl(size, actual_size, false);
    }

    void * try_alloc(size_t size, size_t * actual_size) override {
        return alloc_impl(size, actual_size, true);
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(ggml_cuda_traced_free(ptr));
        pool_size -= size;
        ggml_scratch_gen_bump("cuda pool full");  // see clear_pool
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc_impl(size_t size, size_t * actual_size, bool fallible) {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            if (fallible && pool_size + reserve_size > max_size) {
                *actual_size = 0;
                return nullptr;
            }
            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            const CUresult create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            if (fallible && create_result == (CUresult) cudaErrorMemoryAllocation) {
                *actual_size = 0;
                return nullptr;
            }
            CU_CHECK(create_result);

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void * alloc(size_t size, size_t * actual_size) override {
        return alloc_impl(size, actual_size, false);
    }

    void * try_alloc(size_t size, size_t * actual_size) override {
        return alloc_impl(size, actual_size, true);
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(ggml_cuda_traced_free(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device, bool copy_only) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    copy_only(copy_only),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    if (q8_1_cache_hits + q8_1_cache_misses > 0) {
        GGML_LOG_DEBUG(GGML_CUDA_NAME " q8_1 cache[%d]: %zu hits, %zu misses, "
                       "%zu entries at peak\n", device, q8_1_cache_hits,
                       q8_1_cache_misses, q8_1_cache_peak);
    }

    // Release the held pool allocations while the pools are still alive. Members
    // are destroyed in reverse declaration order, so leaving this to the implicit
    // destructor tears the pool down first and trips its pool_size == 0 assert.
    q8_1_cache_reset();

    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (pp_copy_event_a != nullptr) {
        CUDA_CHECK(cudaEventDestroy(pp_copy_event_a));
    }
    if (pp_copy_event_b != nullptr) {
        CUDA_CHECK(cudaEventDestroy(pp_copy_event_b));
    }
    if (pp_copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(pp_copy_stream));
    }
#if defined(GGML_USE_HIP)
    if (hip_set2d_scratch_ptr != nullptr) {
        CUDA_CHECK(cudaFreeHost(hip_set2d_scratch_ptr));
    }
#endif
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(ggml_cuda_traced_free(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(ggml_cuda_traced_free(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err == cudaErrorMemoryAllocation && ggml_cuda_repack_try_release_scratch(buft_ctx->device)) {
        // The repack upload scratch outlives the load until the first compute, so a compute reserve can find it still resident.
        (void)cudaGetLastError();
        err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
        if (err == cudaSuccess) {
            GGML_LOG_DEBUG("%s: allocation of %.2f MiB on device %d fit after releasing the repack upload scratch\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device);
        }
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    // Plan for the split custom-AR path. Filled by allreduce_prepare and
    // consumed by allreduce_launch_rank. One per communicator is enough: the
    // meta backend runs at most one AllReduce per stage at a time, and every
    // rank's launch happens before the next prepare on the same context.
    ggml_cuda_tp::CustomARPlan ar_plan;

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    // Custom PCIe-friendly AllReduce (GPU-barrier kernel, no NCCL proxy threads).
    // On by default and GGML_ENABLE_CUSTOM_AR=0 turns it off.
    // Without a peer-write coherent fabric it stays on the NCCL path by itself.
    ggml_cuda_tp::CustomARContext custom_ar;
    bool use_custom_ar = false;

    struct xfer_staging_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    struct xfer_staging_slot {
        void * ptr = nullptr;
        size_t size = 0;
        cudaEvent_t done = nullptr;
    };
    // One slot per in-flight scheduler copy. Slots advance per source rank so
    // the required depth is independent of how many stage boundaries exist.
    // Depth of the per-rank staging ring. Each live slot holds its own staging
    // buffer (power-of-two rounded, 512 MiB in the DSV4 production config), so
    // this bounds the resident staging footprint. Runtime-tunable to allow an
    // A/B against VRAM and throughput; default unchanged.
    // Ring depth actually used, set from the pipeline depth by the meta backend
    // (n_stages + 1, enough to keep every stage fed). The slot vectors are always
    // allocated at the compile-time maximum, so only the rotation modulus changes
    // and the slots past the depth never receive a buffer.
    size_t staging_depth = GGML_SCHED_MAX_COPIES;

    size_t xfer_staging_nslots_get() const {
        size_t n = staging_depth;
        if (n < 1) n = 1;
        if (n > (size_t) GGML_SCHED_MAX_COPIES) n = (size_t) GGML_SCHED_MAX_COPIES;
        return n;
    }
    static constexpr size_t xfer_staging_nslots = GGML_SCHED_MAX_COPIES;
    std::vector<std::vector<xfer_staging_slot>> xfer_staging;
    std::vector<std::vector<xfer_staging_buffer>> xfer_staging_free;
    std::vector<size_t> xfer_staging_next;

    static size_t xfer_staging_alloc_size(size_t size) {
        const size_t alignment = 1024 * 1024;
        size = alignment * ((size + alignment - 1) / alignment);
        size_t alloc_size = alignment;
        while (alloc_size < size) {
            alloc_size *= 2;
        }
        return alloc_size;
    }

    static void * xfer_staging_pop_free(
        std::vector<xfer_staging_buffer> & buffers, size_t size, size_t * actual_size) {
        size_t best      = buffers.size();
        size_t best_diff = (size_t) -1;
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (buffers[i].size >= size) {
                const size_t diff = buffers[i].size - size;
                if (diff < best_diff) {
                    best      = i;
                    best_diff = diff;
                    if (diff == 0) {
                        break;
                    }
                }
            }
        }
        if (best == buffers.size()) {
            return nullptr;
        }
        xfer_staging_buffer buffer = buffers[best];
        buffers[best] = buffers.back();
        buffers.pop_back();
        *actual_size = buffer.size;
        return buffer.ptr;
    }

    static void xfer_staging_free_buffers(std::vector<xfer_staging_buffer> & buffers) {
        for (xfer_staging_buffer & buffer : buffers) {
            if (buffer.ptr != nullptr) {
                CUDA_CHECK(ggml_cuda_traced_free(buffer.ptr));
            }
        }
        buffers.clear();
    }

    ~ggml_backend_cuda_comm_context() {
        ggml_cuda_tp::tp_custom_ar_destroy(&custom_ar);
        for (size_t i = 0; i < xfer_staging.size(); ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backends[i]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            for (xfer_staging_slot & slot : xfer_staging[i]) {
                if (slot.done != nullptr) {
                    CUDA_CHECK(cudaEventSynchronize(slot.done));
                    CUDA_CHECK(cudaEventDestroy(slot.done));
                }
                if (slot.ptr != nullptr) {
                    CUDA_CHECK(ggml_cuda_traced_free(slot.ptr));
                }
            }
            if (i < xfer_staging_free.size()) {
                xfer_staging_free_buffers(xfer_staging_free[i]);
            }
        }
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

// Shared setup + eligibility for the custom AR path. On success the per-rank
// kernels have NOT been issued yet - comm_ctx->ar_plan describes them.
// ar_plan.nranks == 0 means "eligible, but there is nothing to launch".
static bool ggml_backend_cuda_comm_allreduce_custom_prepare(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    comm_ctx->ar_plan.nranks = 0;
    if (!comm_ctx->use_custom_ar) {
        return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    if (tensors[0]->type != GGML_TYPE_F32) {
        if (getenv("GGML_TP_AR_DEBUG") != nullptr) {
            fprintf(stderr, "[ar-debug] refused: '%s' type %s ne=%lld (custom AR is F32 only)\n", tensors[0]->name,
                    ggml_type_name(tensors[0]->type), (long long) ne);
        }
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(tensors[i]->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // Custom AR path: supported for contiguous F32 tensors. On hardware with
    // coherent peer writes it routes small (TG-size) messages to the broadcast
    // kernel where the GPU-barrier path wins on launch overhead. Large
    // (PP-size) messages fall through to NCCL because the twoshot F32 kernel
    // pushes 2x the PCIe bytes of NCCL's BF16 ring and consistently loses
    // 5-10% PP across tested models on PCIe 3.0.
    // GGML_TP_AR_NO_GATE=1 disables the size gate as a diagnostic/dev path.
    // If peer-write broadcast is unavailable and NCCL/RCCL is available, fall
    // through to the backend allreduce unless one-shot was explicitly forced.
    static const bool s_have_nccl =
#ifdef GGML_USE_NCCL
        true;
#else
        false;
#endif
        ;
    static const bool s_gate_on = []{
        const char * e = getenv("GGML_TP_AR_NO_GATE");
        return !(e && e[0] != '\0' && e[0] != '0');
    }();
    static const bool s_force_oneshot = []{
        const char * e = getenv("GGML_TP_AR_ONESHOT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (!comm_ctx->custom_ar.broadcast_ok && s_have_nccl && !s_force_oneshot) {
        return false;
    }
    bool eligible = true;
    if (s_gate_on) {
        // Small-vs-large threshold from upstream's NCCL heuristic. Below this,
        // broadcast wins on TG by 14-30%; above this, NCCL BF16 ring is faster.
        eligible = (n_backends <= 2 && ne < 32768) ||
                   (n_backends == 3 && ne < 131072) ||
                   (n_backends >= 4 && ne < 262144);
    }
    if (getenv("GGML_TP_AR_DEBUG") != nullptr) {
        fprintf(stderr, "[ar-debug] gate: ne=%lld n_backends=%zu eligible=%d broadcast_ok=%d have_nccl=%d gate_on=%d\n",
                (long long) ne, n_backends, (int) eligible,
                (int) comm_ctx->custom_ar.broadcast_ok, (int) s_have_nccl, (int) s_gate_on);
    }
    // GGML_TP_AR_CHUNKED=1: the piece-looped peer-write kernel handles large
    // tensors with fixed staging, so the large-message size gate (which would
    // route prefill ARs to the backend fallback) is bypassed when requested.
    static const bool s_chunked_gate = []{
        const char * e = getenv("GGML_TP_AR_CHUNKED");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (!eligible && !s_chunked_gate) {
        return false;
    }


    // Both AR kernels read through per-rank fine-grained staging (allocated
    // inside tp_custom_ar_allreduce) and write the reduced result straight
    // into each rank's tensor->data. There is no intermediate output buffer
    // because the reads and writes do not alias: reads go via staging and the
    // write is the final result for this rank. Passing input_ptrs == output_ptrs
    // saves one D2D memcpy per rank per AR.
    float *      input_ptrs[GGML_CUDA_MAX_DEVICES];
    float *      output_ptrs[GGML_CUDA_MAX_DEVICES];
    cudaStream_t streams[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        input_ptrs[i]  = (float *) tensors[i]->data;
        output_ptrs[i] = (float *) tensors[i]->data;
        streams[i]     = cuda_ctx->stream();
    }

    // MTP lossless guard (GGML_TP_AR_MTP_SAFE=1/2): when speculative
    // decoding alternates batch widths, the custom AR staging/parity/signal
    // state is not lossless (see tp_custom_ar_mtp_safe_transition). On the
    // first width transition the guard locks the custom path off for this
    // context and we fall through to the regular AllReduce path. No-op
    // unless the env var is set.
    if (ggml_cuda_tp::tp_custom_ar_mtp_safe_transition(&comm_ctx->custom_ar, ne)) {
        return false;
    }

    if (!ggml_cuda_tp::tp_custom_ar_prepare(
            &comm_ctx->custom_ar, input_ptrs, output_ptrs, ne, (int)n_backends, streams,
            &comm_ctx->ar_plan)) {
        // Avoid retrying an allocation that already failed under a stable
        // model/context footprint. The configured regular path remains valid.
        // A CSAR capture-time refusal is transient (this call only): the custom
        // path stays enabled for the eager and per-subgraph-replay callers.
        if (!comm_ctx->ar_plan.transient_refusal) {
            comm_ctx->use_custom_ar = false;
        }
        return false;
    }

    // Deferred to launch_rank so it is ordered after that lane's subgraph even
    // when prepare runs ahead of the lanes (fused dispatch).
    for (size_t i = 0; i < n_backends; ++i) {
        comm_ctx->ar_plan.zero_ptr[i] =
            ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) ? tensors[i]->data : nullptr;
    }
    comm_ctx->ar_plan.zero_bytes = ggml_nbytes(tensors[0]);
    return true;
}

static bool ggml_backend_cuda_comm_allreduce_custom(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    if (!ggml_backend_cuda_comm_allreduce_custom_prepare(comm_ctx, tensors)) {
        return false;
    }
    for (int rank = 0; rank < comm_ctx->ar_plan.nranks; rank++) {
        ggml_cuda_tp::tp_custom_ar_launch_rank(&comm_ctx->ar_plan, rank);
    }
    return true;
}

// Split entry points for the meta backend's fused lane dispatch.
//   returns < 0 : not eligible, caller must use ggml_backend_comm_allreduce_tensor
//   returns   0 : eligible, nothing to launch
//   returns > 0 : number of ranks the caller must issue via launch_rank
static int ggml_backend_cuda_comm_allreduce_prepare(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return -1;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!ggml_backend_cuda_comm_allreduce_custom_prepare(comm_ctx, tensors)) {
        return -1;
    }
    // One-shot stages the input with an async copy issued during prepare, which
    // the fused caller runs before the lanes enqueue their subgraphs - that copy
    // would then read data the subgraph has not written yet. Only the
    // peer-write kernels (broadcast/twoshot) stage inside the kernel itself.
    if (comm_ctx->ar_plan.nranks > 0 && !comm_ctx->ar_plan.broadcast) {
        if (getenv("GGML_TP_AR_DEBUG") != nullptr) {
            fprintf(stderr, "[ar-debug] refused for capture: '%s' ne=%lld planned one-shot, not broadcast\n", tensors[0]->name,
                    (long long) ggml_nelements(tensors[0]));
        }
        return -1;
    }
    return comm_ctx->ar_plan.nranks;
}

static void ggml_backend_cuda_comm_allreduce_launch_rank(void * comm_ctx_v, int rank) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    ggml_cuda_tp::tp_custom_ar_launch_rank(&comm_ctx->ar_plan, rank);
}

#ifdef GGML_USE_NCCL
// GGML_TP_AR_QWIRE=1 (opt-in, default off): quantized all-reduce (GGML_NCCL_AR_WIRE=q4_K, the default, or
// q4_0 / q4_1 / q5_0 / q5_K / q8_0): a reduce-scatter and an all-gather that both move quantized blocks with
// their own scales. Rank i quantizes its partial sum and sends chunk j to rank j; rank j adds the others'
// dequantized chunks to its own exact chunk, quantizes the sum (as GGML_NCCL_AR_WIRE_AG, default the same type)
// and all-gathers it. Every rank, rank j too, dequantizes the gathered bytes, so all ranks hold the same
// values. Per rank that moves (N-1)/N of each quantized size (4.5 bits per value for q4_0) where the f16 ring
// moves 2 (N-1)/N x 16 bits.
static bool ggml_backend_cuda_comm_allreduce_nccl_quant(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, ggml_type wire, ggml_type wire_ag) {
    const int     n        = (int) comm_ctx->backends.size();
    const int64_t ne       = ggml_nelements(tensors[0]);
    const int64_t chunk_ne = ne/n;
    const size_t  rs_size  = ggml_row_size(wire,    chunk_ne);
    const size_t  ag_size  = ggml_row_size(wire_ag, chunk_ne);

    ggml_cuda_pool_alloc<char> qbuf[GGML_CUDA_MAX_DEVICES]; // this rank's quantized partial
    ggml_cuda_pool_alloc<char> rbuf[GGML_CUDA_MAX_DEVICES]; // slot r: rank r's quantized copy of this rank's chunk
    ggml_cuda_pool_alloc<char> gbuf[GGML_CUDA_MAX_DEVICES]; // the gathered, quantized sum
    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        qbuf[i].pool = &cuda_ctx->pool();
        qbuf[i].alloc(n*rs_size);
        rbuf[i].pool = &cuda_ctx->pool();
        rbuf[i].alloc(n*rs_size);
        gbuf[i].pool = &cuda_ctx->pool();
        gbuf[i].alloc(n*ag_size);
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
        }
        ggml_cuda_ar_quantize(wire, (const float *) tensors[i]->data, qbuf[i].get(), ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        for (int r = 0; r < n; ++r) {
            if (r == i) {
                continue;
            }
            NCCL_CHECK(ncclSend(qbuf[i].get() + r*rs_size, rs_size, ncclUint8, r, comm_ctx->comms[i], cuda_ctx->stream()));
            NCCL_CHECK(ncclRecv(rbuf[i].get() + r*rs_size, rs_size, ncclUint8, r, comm_ctx->comms[i], cuda_ctx->stream()));
        }
    }
    NCCL_CHECK(ncclGroupEnd());

    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        float * own = (float *) tensors[i]->data + i*chunk_ne;
        ggml_cuda_ar_reduce(wire, own, rbuf[i].get(), rs_size, n, i, chunk_ne, cuda_ctx->stream());
        ggml_cuda_ar_quantize(wire_ag, own, gbuf[i].get() + i*ag_size, chunk_ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllGather(gbuf[i].get() + i*ag_size, gbuf[i].get(), ag_size, ncclUint8, comm_ctx->comms[i],
                                 cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(wire_ag);
    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(gbuf[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

// GGML_NCCL_AR_ALGO=ag (the default at N = 2) / agq: one all-gather of every rank's whole quantized partial,
// summed on every rank. With ag a rank adds the others' dequantized partials to its own exact one (least error,
// but the ranks' copies differ slightly); with agq it sums all dequantized partials in rank order, so the ranks
// stay identical. At N = 2 this moves the bytes of the reduce-scatter + all-gather path in one collective; at
// N = 4 twice as many.
static bool ggml_backend_cuda_comm_allreduce_nccl_quant_ag(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, ggml_type wire, bool own_exact) {
    const int     n    = (int) comm_ctx->backends.size();
    const int64_t ne   = ggml_nelements(tensors[0]);
    const size_t  size = ggml_row_size(wire, ne);

    ggml_cuda_pool_alloc<char> qbuf[GGML_CUDA_MAX_DEVICES]; // slot r: rank r's quantized partial
    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        qbuf[i].pool = &cuda_ctx->pool();
        qbuf[i].alloc(n*size);
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
        }
        ggml_cuda_ar_quantize(wire, (const float *) tensors[i]->data, qbuf[i].get() + i*size, ne, cuda_ctx->stream());
        if (!own_exact) {
            CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllGather(qbuf[i].get() + i*size, qbuf[i].get(), size, ncclUint8, comm_ctx->comms[i],
                                 cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        ggml_cuda_ar_reduce(wire, (float *) tensors[i]->data, qbuf[i].get(), size, n, own_exact ? i : -1, ne,
                            cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // GGML_TP_AR_QWIRE=1 (opt-in, default off, byte-identical when unset): prefill-sized all-reduce payloads go
    // on a quantized wire. Tensors of at least GGML_NCCL_AR_QMIN elements (default 262144, ~51 tokens of a 5120
    // hidden, so decode and verify batches keep 16 bits) are quantized to GGML_NCCL_AR_WIRE blocks (q4_K, the
    // default, or q4_0 / q4_1 / q5_0 / q5_K / q8_0) before the AR and dequantized after; GGML_NCCL_AR_WIRE =
    // f16 / bf16 / f32 keeps them on the 16- or 32-bit path below.
    auto wire_type = [](const char * e, ggml_type def) {
        return e == nullptr ? def : strcmp(e, "q4_0") == 0 ? GGML_TYPE_Q4_0 : strcmp(e, "q4_1") == 0 ? GGML_TYPE_Q4_1 :
            strcmp(e, "q5_0") == 0 ? GGML_TYPE_Q5_0 : strcmp(e, "q8_0") == 0 ? GGML_TYPE_Q8_0 :
            strcmp(e, "q4_K") == 0 ? GGML_TYPE_Q4_K : strcmp(e, "q5_K") == 0 ? GGML_TYPE_Q5_K : def;
    };
    static const bool s_qwire_on = []{
        const char * e = getenv("GGML_TP_AR_QWIRE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    static const ggml_type s_qwire    = getenv("GGML_NCCL_AR_WIRE") == nullptr ? GGML_TYPE_Q4_K :
                                        wire_type(getenv("GGML_NCCL_AR_WIRE"), GGML_TYPE_COUNT);
    static const ggml_type s_qwire_ag = wire_type(getenv("GGML_NCCL_AR_WIRE_AG"), s_qwire);
    static const int64_t s_qmin = []{
        const char * e = getenv("GGML_NCCL_AR_QMIN");
        return e == nullptr ? (int64_t) 262144 : (int64_t) atoll(e);
    }();
    if (s_qwire_on && s_qwire != GGML_TYPE_COUNT && ne >= s_qmin &&
            ne % ((int64_t) n_backends*ggml_blck_size(s_qwire)) == 0 &&
            ne % ((int64_t) n_backends*ggml_blck_size(s_qwire_ag)) == 0) {
        // GGML_NCCL_AR_ALGO = rs (reduce-scatter + all-gather), ag or agq; by default ag at N = 2 (the same bytes
        // as rs with half the error), rs above (ag moves twice the bytes at N = 4)
        static const int s_qalgo = []{
            const char * e = getenv("GGML_NCCL_AR_ALGO");
            return e == nullptr ? -1 : strcmp(e, "ag") == 0 ? 1 : strcmp(e, "agq") == 0 ? 2 : 0;
        }();
        const int algo = s_qalgo >= 0 ? s_qalgo : n_backends == 2 ? 1 : 0;
        static bool s_logged = false;
        if (!s_logged) {
            s_logged = true;
            fprintf(stderr, "ggml_cuda: quantized AR wire ACTIVE (wire=%s algo=%s ne=%" PRId64 "\n",
                    ggml_type_name(s_qwire), algo == 1 ? "ag" : algo == 2 ? "agq" : "rs", ne);
        }
        if (algo != 0) {
            return ggml_backend_cuda_comm_allreduce_nccl_quant_ag(comm_ctx, tensors, s_qwire, algo == 1);
        }
        return ggml_backend_cuda_comm_allreduce_nccl_quant(comm_ctx, tensors, s_qwire, s_qwire_ag);
    }

    // For large tensors it's faster to compress them to 16 bits for the reduction. GGML_NCCL_AR_WIRE = f16,
    // bf16 (the default, upstream's choice) or f32: W4A4 models lost 4% KLD to bf16 layer outputs at TP = 4,
    // f16 nothing measurable (as on the custom all-reduce, GGML_TP_AR_WIRE).
    static const int s_wire = []{ // 0 f32, 1 bf16, 2 f16
        const char * e = getenv("GGML_NCCL_AR_WIRE");
        return e == nullptr ? 1 : strcmp(e, "f32") == 0 ? 0 : strcmp(e, "f16") == 0 ? 2 : 1;
    }();
    if (s_wire == 0) {
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }
    const bool f16 = s_wire == 2;
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<uint16_t> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            if (f16) {
                to_fp16(tensors[i]->data, (half *) tmp[i].get(), ne, cuda_ctx->stream());
            } else {
                to_bf16(tensors[i]->data, (nv_bfloat16 *) tmp[i].get(), ne, cuda_ctx->stream());
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(uint16_t), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, f16 ? ncclFloat16 : ncclBfloat16, ncclSum, comm_ctx->comms[i],
                                 cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
// Fork-local: let the meta backend size the staging ring from the pipeline
// depth. Optional - if the symbol is not looked up the compile-time default
// applies, which is the previous behaviour.
static void ggml_backend_cuda_comm_set_staging_depth(void * comm_ctx_v, size_t depth) {
    if (comm_ctx_v == nullptr || depth == 0) {
        return;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    comm_ctx->staging_depth = depth > (size_t) GGML_SCHED_MAX_COPIES
        ? (size_t) GGML_SCHED_MAX_COPIES : depth;
}

static void ggml_backend_cuda_comm_set_pipeline_stages(void * comm_ctx_v, size_t n_stages) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(comm_ctx != nullptr);
    comm_ctx->custom_ar.prefer_small_twoshot = n_stages > 1;
}

static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

// Internal AllReduce availability mirrors allreduce.cu: the MUSA build has a
// stub ggml_cuda_ar_pipeline_init() that always returns nullptr (see the #else
// branch at the end of ggml-cuda/allreduce.cu), so "internal" resolves to the
// meta-backend butterfly there.  The HIP build carries the full CV
// implementation (P2P + staging), so internal AllReduce is available on HIP.
#if defined(GGML_USE_MUSA)
static constexpr bool         ggml_cuda_has_internal_allreduce  = false;
static constexpr const char * ggml_cuda_internal_allreduce_name = "meta-backend butterfly AllReduce";
#else
static constexpr bool         ggml_cuda_has_internal_allreduce  = true;
static constexpr const char * ggml_cuda_internal_allreduce_name = "internal AllReduce";
#endif // defined(GGML_USE_MUSA)

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    if (ggml_cuda_has_internal_allreduce) {
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    } else {
        // Nothing failed -- this backend has no internal AllReduce to begin with.
        GGML_LOG_DEBUG("%s: internal AllReduce is not built for this backend; "
                       "using the meta-backend butterfly\n", __func__);
    }
    ggml_backend_cuda_comm_init_none(ret);
}

#ifdef GGML_USE_NCCL
// NCCL/RCCL can report a successful ncclCommInitAll -- P2P channels connected
// and all -- and then fail on the very first collective.  Seen on gfx906/MI50
// with PCIe peer access enabled and RCCL 2.30.4, where the first AllReduce
// dies with "unhandled cuda error"; on kernels without peer access the init
// itself fails instead and the clean fallback below is taken.  So run a tiny
// AllReduce here, check it without the aborting NCCL_CHECK macro, and verify
// the sum, while falling back is still possible.  GGML_CUDA_RCCL_PROBE=0 skips it.
static bool ggml_backend_cuda_comm_nccl_probe(ggml_backend_cuda_comm_context * ret, const char ** why) {
    *why = nullptr;

    const char * env_probe = getenv("GGML_CUDA_RCCL_PROBE");
    if (env_probe && env_probe[0] == '0') {
        return true;
    }

    const size_t n        = ret->comms.size();
    const int    ne       = 64;
    const float  expected = (float) (n * (n + 1) / 2); // rank i contributes i+1

    std::vector<float *> bufs(n, nullptr);
    std::vector<float>   host(ne);

    for (size_t i = 0; i < n && *why == nullptr; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) ret->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        for (int j = 0; j < ne; ++j) {
            host[j] = (float) (i + 1);
        }
        if (cudaMalloc(&bufs[i], ne*sizeof(float)) != cudaSuccess ||
            cudaMemcpy(bufs[i], host.data(), ne*sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            *why = "probe buffer setup failed";
        }
    }

    if (*why == nullptr) {
        ncclResult_t rc = ncclGroupStart();
        for (size_t i = 0; i < n && rc == ncclSuccess; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) ret->backends[i]->context;
            rc = ncclAllReduce(bufs[i], bufs[i], ne, ncclFloat, ncclSum, ret->comms[i], cuda_ctx->stream());
        }
        const ncclResult_t rc_end = ncclGroupEnd();
        rc = rc != ncclSuccess ? rc : rc_end;
        if (rc != ncclSuccess) {
            *why = ncclGetErrorString(rc);
        }
    }

    // The MI50 failure is asynchronous - the calls above all return ncclSuccess
    // and the error only surfaces on the stream sync and in ncclCommGetAsyncError,
    // so check both, then check the arithmetic in case it fails silently.
    for (size_t i = 0; i < n && *why == nullptr; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) ret->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        ncclResult_t async_rc = ncclSuccess;
        if (cudaStreamSynchronize(cuda_ctx->stream()) != cudaSuccess) {
            *why = "probe AllReduce failed on stream synchronize";
        } else if (ncclCommGetAsyncError(ret->comms[i], &async_rc) != ncclSuccess) {
            *why = "ncclCommGetAsyncError failed";
        } else if (async_rc != ncclSuccess) {
            *why = ncclGetErrorString(async_rc);
        } else if (cudaMemcpy(host.data(), bufs[i], ne*sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            *why = "probe result readback failed";
        } else {
            for (int j = 0; j < ne; ++j) {
                if (host[j] != expected) {
                    *why = "probe AllReduce returned a wrong sum";
                    break;
                }
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (bufs[i] != nullptr) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) ret->backends[i]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            (void) cudaFree(bufs[i]);
        }
    }
    (void) cudaGetLastError(); // clear any sticky error left by the failed probe
    return *why == nullptr;
}
#endif // GGML_USE_NCCL

// forced: GGML_CUDA_ALLREDUCE=nccl was asked for explicitly, so a failing probe
// is an error rather than a reason to fall back.
static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret, bool forced) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        const char * why = nullptr;
        if (ggml_backend_cuda_comm_nccl_probe(ret, &why)) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }
        for (ncclComm_t comm : ret->comms) {
            (void) ncclCommAbort(comm); // the comms are in an error state, Destroy can hang
        }
        ret->comms.clear();
        if (forced) {
            GGML_ABORT("NCCL init succeeded but the probe AllReduce failed (%s) and "
                       "GGML_CUDA_ALLREDUCE=nccl was requested; "
                       "use GGML_CUDA_ALLREDUCE=internal or unset it to fall back\n", why);
        }
        GGML_LOG_WARN("NCCL initialised but the probe AllReduce failed (%s); "
                      "falling back to the %s "
                      "(GGML_CUDA_ALLREDUCE=nccl|internal|none forces a mode, "
                      "GGML_CUDA_RCCL_PROBE=0 skips the probe)\n",
                      why, ggml_cuda_internal_allreduce_name);
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
    GGML_UNUSED(forced);
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    // Custom AR can coexist with NCCL/internal. The top-level dispatch tries it
    // first for eligible F32 tensors unless GGML_ENABLE_CUSTOM_AR=0 is set.
    const char * env_custom_ar = getenv("GGML_ENABLE_CUSTOM_AR");
    const bool enabled_via_env = env_custom_ar == nullptr || env_custom_ar[0] == '\0' || env_custom_ar[0] != '0';
    const bool supported_nranks = (n_backends >= 2 && n_backends <= ggml_cuda_tp::kMaxRanks);
    if (enabled_via_env && supported_nranks) {
        ggml_cuda_tp::tp_custom_ar_init(&ret->custom_ar, (int)n_backends, ret->dev_ids.data());
        ret->use_custom_ar = ret->custom_ar.initialized;
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(GGML_USE_HIP)
        // two ranks keep the internal peer pipeline, as in a build without RCCL (the two measure within 1%)
        if (n_backends == 2) {
            ggml_backend_cuda_comm_init_internal(ret);
        } else {
            ggml_backend_cuda_comm_init_nccl(ret, /*forced =*/ false);
        }
#elif defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret, /*forced =*/ false);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret, /*forced =*/ true);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- tries optional custom AR, then calls the function pointer
// chosen by comm_init. Returns false to let the meta-backend's butterfly run.
// The collectives of a token split (GGML_TP_TS_*), rank i owns chunk i of the tensor. join: all-gather of the chunks, otherwise a
// reduce-scatter. The reduce-scatter uses bf16, or q8_0 with GGML_TP_AR_QWIRE=1 GGML_NCCL_AR_WIRE=q8_0, as the all-reduce does.
// GGML_TP_TS_WIRE = f16 (default), q8_0 or f32: the wire of the all-gather; all ranks read the gathered bytes, so their copies are equal.
static bool ggml_backend_cuda_comm_ts_nccl(ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, const bool join) {
#ifdef GGML_USE_NCCL
    const int     n  = (int) comm_ctx->backends.size();
    const int64_t ne = ggml_nelements(tensors[0]);
    if ((int) comm_ctx->comms.size() < n || ne == 0 || tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }
    // rank i owns rows [i*cr, (i + 1)*cr) of the last dimension, the last rank may own fewer
    const int64_t nr = tensors[0]->ne[ggml_n_dims(tensors[0]) - 1];
    const int64_t cr = (nr + n - 1)/n;
    const int64_t re = ne/nr;
    if (re % 32 != 0 || nr <= (n - 1)*cr) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (comm_ctx->comms[i] == nullptr || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != ne ||
                (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    static const bool rs_q8 = [] {
        const char * q = getenv("GGML_TP_AR_QWIRE"), * w = getenv("GGML_NCCL_AR_WIRE");
        return q != nullptr && atoi(q) != 0 && w != nullptr && strcmp(w, "q8_0") == 0;
    }();
    static const ggml_type ag_type = [] {
        const char * e = getenv("GGML_TP_TS_WIRE");
        return e == nullptr ? GGML_TYPE_F16 : strcmp(e, "q8_0") == 0 ? GGML_TYPE_Q8_0 : strcmp(e, "f32") == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16;
    }();
    const int64_t chunk = cr*re;
    const auto count = [&](int i) { return std::min(cr, nr - i*cr)*re; };
    ggml_cuda_pool_alloc<char> sb[GGML_CUDA_MAX_DEVICES], rb[GGML_CUDA_MAX_DEVICES];
    const auto ctx_of = [&](int i) { return (ggml_backend_cuda_context *) comm_ctx->backends[i]->context; };

    if (join) {
        if (ag_type == GGML_TYPE_F32 && n*chunk != ne) {
            return false; // gathered in place, there is no room for the padding
        }
        const size_t cs = ggml_row_size(ag_type, chunk);
        for (int i = 0; i < n; ++i) {
            ggml_backend_cuda_context * c = ctx_of(i);
            ggml_cuda_set_device(c->device);
            const float * own = (const float *) tensors[i]->data + i*chunk;
            if (ag_type == GGML_TYPE_F32) {
                continue;
            }
            rb[i].pool = &c->pool();
            rb[i].alloc(n*cs);
            if (ag_type == GGML_TYPE_F16) {
                ggml_get_to_fp16_cuda(GGML_TYPE_F32)(own, (half *) (rb[i].get() + i*cs), count(i), c->stream());
            } else {
                ggml_cuda_ar_quantize(ag_type, own, rb[i].get() + i*cs, count(i), c->stream());
            }
            CUDA_CHECK(cudaGetLastError());
        }
        NCCL_CHECK(ncclGroupStart());
        for (int i = 0; i < n; ++i) {
            char * buf = ag_type == GGML_TYPE_F32 ? (char *) tensors[i]->data : rb[i].get();
            NCCL_CHECK(ncclAllGather(buf + i*cs, buf, cs, ncclUint8, comm_ctx->comms[i], ctx_of(i)->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        if (ag_type != GGML_TYPE_F32) {
            const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(ag_type);
            for (int i = 0; i < n; ++i) {
                ggml_cuda_set_device(ctx_of(i)->device);
                to_fp32(rb[i].get(), (float *) tensors[i]->data, ne, ctx_of(i)->stream());
                CUDA_CHECK(cudaGetLastError());
            }
        }
        return true;
    }

    if (rs_q8) {
        const size_t cs = ggml_row_size(GGML_TYPE_Q8_0, chunk);
        for (int i = 0; i < n; ++i) {
            ggml_backend_cuda_context * c = ctx_of(i);
            ggml_cuda_set_device(c->device);
            sb[i].pool = &c->pool();
            sb[i].alloc(n*cs);
            rb[i].pool = &c->pool();
            rb[i].alloc(n*cs);
            ggml_cuda_ar_quantize(GGML_TYPE_Q8_0, (const float *) tensors[i]->data, sb[i].get(), ne, c->stream());
            CUDA_CHECK(cudaGetLastError());
        }
        NCCL_CHECK(ncclGroupStart());
        for (int i = 0; i < n; ++i) {
            for (int r = 0; r < n; ++r) {
                if (r != i) {
                    NCCL_CHECK(ncclSend(sb[i].get() + r*cs, ggml_row_size(GGML_TYPE_Q8_0, count(r)), ncclUint8, r, comm_ctx->comms[i], ctx_of(i)->stream()));
                    NCCL_CHECK(ncclRecv(rb[i].get() + r*cs, ggml_row_size(GGML_TYPE_Q8_0, count(i)), ncclUint8, r, comm_ctx->comms[i], ctx_of(i)->stream()));
                }
            }
        }
        NCCL_CHECK(ncclGroupEnd());
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(ctx_of(i)->device);
            ggml_cuda_ar_reduce(GGML_TYPE_Q8_0, (float *) tensors[i]->data + i*chunk, rb[i].get(), cs, n, i, count(i), ctx_of(i)->stream());
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }

    for (int i = 0; i < n; ++i) {
        ggml_backend_cuda_context * c = ctx_of(i);
        ggml_cuda_set_device(c->device);
        sb[i].pool = &c->pool();
        sb[i].alloc(n*chunk*sizeof(uint16_t));
        rb[i].pool = &c->pool();
        rb[i].alloc(chunk*sizeof(uint16_t));
        if (n*chunk != ne) {
            CUDA_CHECK(cudaMemsetAsync(sb[i].get() + ne*sizeof(uint16_t), 0, (n*chunk - ne)*sizeof(uint16_t), c->stream()));
        }
        ggml_get_to_bf16_cuda(GGML_TYPE_F32)(tensors[i]->data, (nv_bfloat16 *) sb[i].get(), ne, c->stream());
        CUDA_CHECK(cudaGetLastError());
    }
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < n; ++i) {
        NCCL_CHECK(ncclReduceScatter(sb[i].get(), rb[i].get(), chunk, ncclBfloat16, ncclSum, comm_ctx->comms[i], ctx_of(i)->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(ctx_of(i)->device);
        ggml_get_to_fp32_cuda(GGML_TYPE_BF16)(rb[i].get(), (float *) tensors[i]->data + i*chunk, count(i), ctx_of(i)->stream());
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
#else
    GGML_UNUSED_VARS(comm_ctx, tensors, join);
    return false;
#endif
}

static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    const int32_t ts = tensors[0]->op_params[GGML_TP_TS_PARAM];
    const bool    ts_join = tensors[0]->op == GGML_OP_CONT && ts == GGML_TP_TS_JOIN;
    if (ts_join || ((tensors[0]->op == GGML_OP_ADD || tensors[0]->op == GGML_OP_MUL_MAT) && ts == GGML_TP_TS_REDUCE)) {
        if (ggml_backend_cuda_comm_ts_nccl(comm_ctx, tensors, ts_join)) {
            return true;
        }
        if (ts_join) {
            // as a sum: zeros where the other ranks' shares go
            const int     n   = (int) comm_ctx->backends.size();
            const int     dim = ggml_n_dims(tensors[0]) - 1;
            const int64_t nr  = tensors[0]->ne[dim];
            const int64_t cr  = (nr + n - 1)/n;
            const size_t  rb  = tensors[0]->nb[dim];
            for (int i = 0; i < n; ++i) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                for (int r = 0; r < n; ++r) {
                    if (r != i) {
                        CUDA_CHECK(cudaMemsetAsync((char *) tensors[i]->data + r*cr*rb, 0, std::min(cr, nr - r*cr)*rb, cuda_ctx->stream()));
                    }
                }
            }
        }
    }
    if (ggml_backend_cuda_comm_allreduce_custom(comm_ctx, tensors)) {
        return true;
    }
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

static int ggml_backend_cuda_comm_rank(const ggml_backend_cuda_comm_context * comm_ctx, ggml_backend_t backend) {
    for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
        if (comm_ctx->backends[i] == backend) {
            return (int) i;
        }
    }
    return -1;
}

static void ggml_backend_cuda_pp_copy_stream_init(ggml_backend_cuda_context * ctx);

static bool ggml_backend_cuda_comm_sendrecv_tensor(
        void * comm_ctx_v, size_t n_pairs,
        ggml_backend_t * backends_src, ggml_backend_t * backends_dst,
        const ggml_tensor ** srcs, ggml_tensor ** dsts) {
#ifdef GGML_USE_NCCL
    GGML_ASSERT(comm_ctx_v != nullptr);
    ggml_backend_cuda_comm_context * comm_ctx = (ggml_backend_cuda_comm_context *) comm_ctx_v;
    if (comm_ctx->comms.size() != comm_ctx->backends.size()) {
        return false;
    }
    if (n_pairs == 0) {
        return true;
    }
    if (comm_ctx->xfer_staging.empty()) {
        comm_ctx->xfer_staging.resize(comm_ctx->backends.size());
        comm_ctx->xfer_staging_free.resize(comm_ctx->backends.size());
        comm_ctx->xfer_staging_next.resize(comm_ctx->backends.size());
        for (std::vector<ggml_backend_cuda_comm_context::xfer_staging_slot> & slots : comm_ctx->xfer_staging) {
            slots.resize(ggml_backend_cuda_comm_context::xfer_staging_nslots);
        }
    }

    std::vector<int> src_ranks(n_pairs);
    std::vector<int> dst_ranks(n_pairs);
    std::vector<ggml_backend_cuda_context *> src_ctxs(n_pairs);
    std::vector<ggml_backend_cuda_context *> dst_ctxs(n_pairs);

    for (size_t i = 0; i < n_pairs; ++i) {
        ggml_backend_t backend_src = backends_src[i];
        ggml_backend_t backend_dst = backends_dst[i];
        const ggml_tensor * src = srcs[i];
        ggml_tensor * dst = dsts[i];

        if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
            return false;
        }

        ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
        ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;
        if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
            return false;
        }

        ggml_backend_cuda_context * src_ctx = (ggml_backend_cuda_context *) backend_src->context;
        ggml_backend_cuda_context * dst_ctx = (ggml_backend_cuda_context *) backend_dst->context;
        ggml_backend_cuda_buffer_context * src_buf_ctx = (ggml_backend_cuda_buffer_context *) buf_src->context;
        ggml_backend_cuda_buffer_context * dst_buf_ctx = (ggml_backend_cuda_buffer_context *) buf_dst->context;
        if (src_ctx->device != src_buf_ctx->device || dst_ctx->device != dst_buf_ctx->device) {
            return false;
        }
        if (ggml_nbytes(src) != ggml_nbytes(dst)) {
            return false;
        }

        const int src_rank = ggml_backend_cuda_comm_rank(comm_ctx, backend_src);
        const int dst_rank = ggml_backend_cuda_comm_rank(comm_ctx, backend_dst);
        if (src_rank < 0 || dst_rank < 0) {
            return false;
        }

        src_ranks[i] = src_rank;
        dst_ranks[i] = dst_rank;
        src_ctxs[i]  = src_ctx;
        dst_ctxs[i]  = dst_ctx;
    }

    // Stage source tensors into a per-rank ring before ncclSend. Directly sending
    // src->data is not safe here because the next subgraph may reuse that compute
    // buffer before the P2P send has completed on pp_copy_stream.
    std::vector<void *> send_ptrs(n_pairs, nullptr);
    std::vector<size_t> staging_offsets(n_pairs, 0);
    std::vector<size_t> staging_sizes(comm_ctx->backends.size(), 0);
    for (size_t i = 0; i < n_pairs; ++i) {
        const size_t nbytes = ggml_nbytes(dsts[i]);
        if (nbytes == 0) {
            continue;
        }
        staging_offsets[i] = staging_sizes[src_ranks[i]];
        staging_sizes[src_ranks[i]] += GGML_PAD(nbytes, 256);
    }

    std::vector<size_t> staging_slots(comm_ctx->backends.size(), 0);
    std::vector<std::pair<size_t, size_t>> new_staging_slots;
    std::vector<int> staged_src_ranks;
    staged_src_ranks.reserve(n_pairs);

    auto cleanup_new_staging_slots = [&]() {
        for (const auto & rank_slot : new_staging_slots) {
            ggml_backend_cuda_comm_context::xfer_staging_slot & slot =
                comm_ctx->xfer_staging[rank_slot.first][rank_slot.second];
            if (slot.ptr != nullptr) {
                ggml_cuda_set_device(((ggml_backend_cuda_context *) comm_ctx->backends[rank_slot.first]->context)->device);
                if (cudaFree(slot.ptr) != cudaSuccess) {
                    (void) cudaGetLastError();
                }
                slot.ptr  = nullptr;
                slot.size = 0;
            }
        }
    };

    for (size_t rank = 0; rank < staging_sizes.size(); ++rank) {
        if (staging_sizes[rank] == 0) {
            continue;
        }

        ggml_backend_cuda_context * src_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
        ggml_backend_cuda_pp_copy_stream_init(src_ctx);
        ggml_cuda_set_device(src_ctx->device);

        const size_t staging_slot = comm_ctx->xfer_staging_next[rank]++ %
            comm_ctx->xfer_staging_nslots_get();
        staging_slots[rank] = staging_slot;
        ggml_backend_cuda_comm_context::xfer_staging_slot & slot = comm_ctx->xfer_staging[rank][staging_slot];
        if (slot.done == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
        } else {
            CUDA_CHECK(cudaEventSynchronize(slot.done));
        }
        if (slot.size < staging_sizes[rank]) {
            std::vector<ggml_backend_cuda_comm_context::xfer_staging_buffer> & free_buffers =
                comm_ctx->xfer_staging_free[rank];

            // Return the too-small buffer to the free list before the new alloc so the
            // grow doesn't transiently double the staging footprint, and so the OOM
            // recovery path below can reclaim it too if everything else fails.
            // cudaFree is avoided here - the comm context destructor releases pooled
            // buffers, which keeps long-prompt grow off the synchronous-free path.
            if (slot.ptr != nullptr) {
                free_buffers.push_back({ slot.ptr, slot.size });
                slot.ptr  = nullptr;
                slot.size = 0;
            }

            const size_t alloc_size = ggml_backend_cuda_comm_context::xfer_staging_alloc_size(staging_sizes[rank]);
            size_t actual_size = 0;
            void * ptr = ggml_backend_cuda_comm_context::xfer_staging_pop_free(
                free_buffers, alloc_size, &actual_size);
            if (ptr == nullptr) {
                cudaError_t err = ggml_cuda_device_malloc(&ptr, alloc_size, src_ctx->device);
                if (err == cudaErrorMemoryAllocation && !free_buffers.empty()) {
                    (void)cudaGetLastError();
                    ggml_backend_cuda_comm_context::xfer_staging_free_buffers(free_buffers);
                    err = ggml_cuda_device_malloc(&ptr, alloc_size, src_ctx->device);
                }
                if (err != cudaSuccess) {
                    (void) cudaGetLastError();
                    cleanup_new_staging_slots();
                    return false;
                }
                actual_size = alloc_size;
                new_staging_slots.push_back({ rank, staging_slot });
            }
            slot.ptr  = ptr;
            slot.size = actual_size;
        }

        staged_src_ranks.push_back((int) rank);
    }

    for (size_t i = 0; i < n_pairs; ++i) {
        const size_t nbytes = ggml_nbytes(dsts[i]);
        if (nbytes == 0) {
            continue;
        }

        ggml_backend_cuda_context * src_ctx = src_ctxs[i];
        const size_t staging_slot = staging_slots[src_ranks[i]];
        ggml_backend_cuda_comm_context::xfer_staging_slot & slot =
            comm_ctx->xfer_staging[src_ranks[i]][staging_slot];
        send_ptrs[i] = (char *) slot.ptr + staging_offsets[i];

        ggml_cuda_set_device(src_ctx->device);
        CUDA_CHECK(cudaMemcpyAsync(send_ptrs[i], srcs[i]->data, nbytes,
                                   cudaMemcpyDeviceToDevice, src_ctx->stream()));
    }

    for (int rank : staged_src_ranks) {
        ggml_backend_cuda_context * src_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
        ggml_cuda_set_device(src_ctx->device);
        CUDA_CHECK(cudaEventRecord(src_ctx->pp_copy_event_a, src_ctx->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(src_ctx->pp_copy_stream, src_ctx->pp_copy_event_a, 0));
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_pairs; ++i) {
        const size_t nbytes = ggml_nbytes(dsts[i]);
        if (nbytes == 0) {
            continue;
        }
        NCCL_CHECK(ncclSend(send_ptrs[i], nbytes, ncclUint8, dst_ranks[i],
                            comm_ctx->comms[src_ranks[i]], src_ctxs[i]->pp_copy_stream));
        NCCL_CHECK(ncclRecv(dsts[i]->data, nbytes, ncclUint8, src_ranks[i],
                            comm_ctx->comms[dst_ranks[i]], dst_ctxs[i]->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (int rank : staged_src_ranks) {
        ggml_backend_cuda_context * src_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
        const size_t staging_slot = staging_slots[rank];
        ggml_backend_cuda_comm_context::xfer_staging_slot & slot =
            comm_ctx->xfer_staging[rank][staging_slot];
        ggml_cuda_set_device(src_ctx->device);
        CUDA_CHECK(cudaEventRecord(slot.done, src_ctx->pp_copy_stream));
    }

    return true;
#else
    GGML_UNUSED(comm_ctx_v);
    GGML_UNUSED(n_pairs);
    GGML_UNUSED(backends_src);
    GGML_UNUSED(backends_dst);
    GGML_UNUSED(srcs);
    GGML_UNUSED(dsts);
    return false;
#endif // GGML_USE_NCCL
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    auto alloc_with_cache_recovery = [&](auto & allocation, const size_t n_elements, const char * label) {
        if (allocation.try_alloc(n_elements) != nullptr) {
            return;
        }

        // Cached q8_1 activations are optional and their consuming kernels
        // precede this operation on the same stream. Release them before a
        // required BLAS conversion workspace is allowed to abort the graph.
        if (!ctx.q8_1_cache.empty()) {
            ctx.q8_1_cache.clear();
            if (!ctx.q8_1_cache_pressure_logged) {
                GGML_LOG_WARN("CUDA q8_1 cache[%d]: required BLAS %s workspace did not fit; releasing cached activations\n",
                              ctx.device, label);
                ctx.q8_1_cache_pressure_logged = true;
            }
            if (allocation.try_alloc(n_elements) != nullptr) {
                return;
            }
        }

        // Preserve the regular fail-fast diagnostic when no optional memory
        // remains to recover.
        allocation.alloc(n_elements);
    };

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // A large 2D weight (a BF16 output head is 2.5 GiB as F32) is converted and multiplied in row blocks, so the workspace stays bounded.
    // Each output row is the product of one weight row, so the blocks give the same rows as one call.
    static const size_t chunk_budget = [] {
        const char * e = getenv("GGML_CUDA_CUBLAS_CHUNK_MIB");
        const size_t mib = e ? size_t(std::max(0, atoi(e))) : 256;
        return mib ? mib << 20 : SIZE_MAX; // 0 keeps the whole weight in one conversion
    }();
    const bool    chunk_src0   = compute_type == GGML_TYPE_F32 && src0->type != compute_type && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                                 ggml_is_contiguously_allocated(src0) && ggml_nelements(src0)*sizeof(cuda_t) > chunk_budget;
    const int64_t chunk_rows   = chunk_src0 ? std::max<int64_t>(1, chunk_budget/(ne00*sizeof(cuda_t))) : ne01;

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else if (chunk_src0) {
        alloc_with_cache_recovery(src0_alloc, std::min(chunk_rows, ne01)*ne00, "source-0 conversion");
        s01 = ne00;
    } else {
        alloc_with_cache_recovery(src0_alloc, ggml_nelements(src0), "source-0 conversion");

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        alloc_with_cache_recovery(src1_alloc, ggml_nelements(src1), "source-1 conversion");

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            alloc_with_cache_recovery(dst_temp, ne_dst, "output conversion");
            dst_ptr = (char *) dst_temp.get();
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (chunk_src0) {
        const auto convert_func = traits::convert(src0->type);
        GGML_ASSERT(convert_func != nullptr);
        if (!ctx.cublas_chunk_logged) {
            GGML_LOG_DEBUG("CUDA cuBLAS[%d]: converting %s in blocks of %" PRId64 " rows (%" PRId64 " rows of %" PRId64 " elements)\n",
                           ctx.device, ggml_type_name(src0->type), chunk_rows, ne01, ne00);
            ctx.cublas_chunk_logged = true;
        }
        for (int64_t r0 = 0; r0 < ne01; r0 += chunk_rows) {
            const int64_t nr = std::min(chunk_rows, ne01 - r0);
            convert_func((const char *) src0->data + r0*nb01, src0_alloc.get(), nr*ne00, main_stream);
            CUBLAS_CHECK(
                cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        nr, ne11, ne10,
                        (const float *) alpha, (const float *) src0_alloc.get(), s01,
                                               (const float *) src1_ptr, s11,
                        (const float *) beta,  (float       *) dst_ptr + r0, ldc));
        }
    } else if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool());
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool());
        alloc_with_cache_recovery(ptrs_src, 2*ne23, "source pointer");
        alloc_with_cache_recovery(ptrs_dst, 1*ne23, "destination pointer");

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ggml_cuda_repack_mul_mat_should_fire(src0)) {
        return false;
    }

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t mmvf_ne11 = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // same MUL_MAT_ID rule as the canonical fusion.cu predicate
    const bool mmvf_mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, mmvf_ne11, mmvf_mul_mat_id_rule);

    // mx: the gate operand of a fused up/gate pair must satisfy mmvf criteria too,
    // else the fusion would run the gate matmul on a slow path (gfx906 dpp reductions)
    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, mmvf_ne11, mmvf_mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}


// One entry would do. Measured on Qwen3.6-35B-A3B and Qwen3-14B, the hit count is
// identical at a bound of 1, 2, 4, 8, 16 and 32: an activation is consumed by the
// matmuls immediately following it - q/k/v read one attn_norm back to back - so the
// reuse distance is one and further slots never serve a request. Decode throughput is
// flat across those bounds too, checked in both ascending and descending order because
// a single-direction sweep showed an ordering that turned out to be position in the run
// rather than the bound.
//
// So the bound is chosen on memory, the only thing that varies with it. It caps the
// entry COUNT while entry size scales with ubatch: eight entries reach 153 MiB per
// device at -ub 8192 against 9.7 MiB at -ub 512. Two keeps that at about 39 MiB while
// leaving a spare slot for a graph that interleaves two activations.
#define GGML_CUDA_Q8_1_CACHE_MAX_ENTRIES 2

// On by default. GGML_CUDA_Q8_1_CACHE=0 disables it, which restores the previous
// behaviour exactly: every matmul quantizes its own copy of src1.
static bool ggml_cuda_q8_1_cache_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_Q8_1_CACHE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// Hand back the quantized copy of src1 made earlier in this graph evaluation, or
// allocate a fresh buffer and report a miss so the caller quantizes into it. The
// variant separates layouts that are not interchangeable (mmvq row-wise vs each
// mmq ds layout), since only identical layouts may be shared.
//
// Reuse is sound because ggml-alloc keeps a tensor's buffer live until its last
// consumer has run, so while a pending matmul still names src1 nothing else can
// have written over it. Evicted buffers are likewise safe: the kernel consuming
// one is enqueued before the buffer returns to the pool, and the pool hands it
// out again only on the same stream, so any reuse is sequenced after that read.
char * ggml_cuda_q8_1_cache_acquire(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int variant,
        const int64_t ne_padded, const int64_t s11, const int64_t s12, const int64_t s13,
        const size_t nbytes, bool & hit, bool * pressure) {
    hit = false;
    if (pressure) {
        *pressure = false;
    }

    if (!ggml_cuda_q8_1_cache_enabled() || !src1) {
        return nullptr;
    }

    for (const ggml_backend_cuda_context::q8_1_cache_entry & e : ctx.q8_1_cache) {
        if (e.src1 == src1 && e.data == src1->data && e.variant == variant &&
            e.ne_padded == ne_padded && e.nbytes == nbytes &&
            e.stride[0] == s11 && e.stride[1] == s12 && e.stride[2] == s13 &&
            e.ne[0] == src1->ne[0] && e.ne[1] == src1->ne[1] &&
            e.ne[2] == src1->ne[2] && e.ne[3] == src1->ne[3]) {
            hit = true;
            ctx.q8_1_cache_hits++;
            return e.buf;
        }
    }

    ctx.q8_1_cache_misses++;

    // Drop the oldest entries first, which are the ones furthest from any node
    // still to be executed and so the least likely to be asked for again.
    while (ctx.q8_1_cache.size() >= GGML_CUDA_Q8_1_CACHE_MAX_ENTRIES) {
        ctx.q8_1_cache.erase(ctx.q8_1_cache.begin());
    }

    ggml_backend_cuda_context::q8_1_cache_entry e;
    e.alloc = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool());
    e.buf   = e.alloc->try_alloc(nbytes);

    // A second cached activation is optional. Under memory pressure, release the
    // least-recent entry and retry instead of turning this optimization into a
    // fail-fast allocation. Reusing the released pool buffer remains ordered on
    // the same stream, as described above.
    while (!e.buf && !ctx.q8_1_cache.empty()) {
        ctx.q8_1_cache.erase(ctx.q8_1_cache.begin());
        if (!ctx.q8_1_cache_pressure_logged) {
            GGML_LOG_WARN(GGML_CUDA_NAME " q8_1 cache[%d]: allocation did not fit; "
                    "evicting a cached activation and retrying\n", ctx.device);
            ctx.q8_1_cache_pressure_logged = true;
        }
        e.buf = e.alloc->try_alloc(nbytes);
    }

    if (!e.buf) {
        if (pressure) {
            *pressure = true;
        }
        return nullptr;
    }
    e.src1      = src1;
    e.data      = src1->data;
    e.ne[0]     = src1->ne[0];
    e.ne[1]     = src1->ne[1];
    e.ne[2]     = src1->ne[2];
    e.ne[3]     = src1->ne[3];
    e.stride[0] = s11;
    e.stride[1] = s12;
    e.stride[2] = s13;
    e.ne_padded = ne_padded;
    e.nbytes    = nbytes;
    e.variant   = variant;

    char * buf = e.buf;
    ctx.q8_1_cache.push_back(std::move(e));
    ctx.q8_1_cache_peak = std::max(ctx.q8_1_cache_peak, ctx.q8_1_cache.size());

    return buf;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue or cuBLASLt fp8 fold),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // CV mm-tile-f port: tiled F32/BF16 SGEMM for small-row projections at prefill batch (GDN alpha/beta).
    // CV places this at the top of ggml_cuda_mul_mat (before mmvf/mmf/cublas dispatch).
    // Env gate GGML_CUDA_MM_TILE_F, default OFF (CV auto-enables on GCN).
    if (ggml_cuda_mm_tile_f_supported(src0, src1, dst, ggml_cuda_info().devices[ctx.device].cc)) {
        static const bool s_mtf_witness = [] { fprintf(stderr, "[mm-tile-f] routing ACTIVE\n"); return true; }();
        (void) s_mtf_witness;
        ggml_cuda_mm_tile_f(ctx, src0, src1, dst);
        return false;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return false;
    }

    if (ggml_cuda_repack_mul_mat_should_fire(src0)) {
        ggml_cuda_mul_mat_repacked(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // CV port (gcn-f16-matvec.cu): GCN dense F32 matvec for router-class f32 weights (65..8192 rows, 1..4 tokens).
    // Env gate GGML_CUDA_SHE_FUSE, default ON since adoption (set =0 to disable).
    if (ggml_cuda_gcn_f32_matvec(ctx, src0, src1, dst)) {
        return false;
    }
    if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false)) {
        if (ggml_cuda_she_fuse_trace() && src0->type == GGML_TYPE_F32) {
            fprintf(stderr, "[she-fuse] mul_mat_vec_f f32 M=%d K=%d N=%d\n", (int) src0->ne[1], (int) src0->ne[0], (int) ne11);
        }
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // CV port: GCN q4_K/q5_K/q6_K/iq4_xs matvec for 1..4 tokens (env gate GGML_CUDA_GCN_KQ_MV=1, default off)
    if (ggml_cuda_gcn_kq_matvec_supported(cc, src0, src1, dst)) {
        ggml_cuda_gcn_kq_matvec(ctx, src0, src1, dst);
        return false;
    }
    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc);
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    return false;
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// CV moe-vec port master gate: GGML_CUDA_MOE_VEC=1 enables the ported row-lane MoE
// decode family (default OFF: stock dispatch). NOTE: moe-vec.cu also reads
// GGML_CUDA_MOE_VEC internally to opt into its grouped vec kernel for types the
// row-lane kernels do not cover; for q3_K/q4_K experts that sub-kernel is never
// selected, so this single variable gates the whole family.
static bool ggml_cuda_moe_vec_gate_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_VEC");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// Row-lane family admission is decode-shaped (CV semantics). In CV the fused gate/up pair check sits
// AFTER the grouped v4-tile check in the fusion chain, so prefill (avg tok/expert >= GGML_CUDA_GCN_KQ_MOE_MIN_AVG)
// is taken by the grouped tier and the row-lane pair only ever sees decode shapes. The port put the pair
// check first, so with GGML_CUDA_MOE_VEC=1 the pair kernel (which admits avg <= GGML_CUDA_MOE_VEC_MAX_AVG)
// preempted the grouped tier regardless of token count - pp840 ran on the decode-only row-lane kernel
// (rocprof: 168.2 ms vs 89.0 ms grouped). Gate the pair by token count exactly like CV's decode tier
// (GGML_CUDA_MOE_DEC_MAX_TOKENS, default 8, capped at 16) so prefill falls through to the grouped tier.
static bool ggml_cuda_moe_rowlane_decode_shape(const ggml_tensor * src1) {
    static const int dec_max = [] {
        const char * e = getenv("GGML_CUDA_MOE_DEC_MAX_TOKENS");
        return e ? atoi(e) : 8;
    }();
    return src1->ne[2] <= std::min(dec_max, 16);
}

// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_repack_mul_mat_should_fire(src0)) {
        ggml_cuda_mul_mat_id_repacked(ctx, src0, src1, ids, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // CV moe-vec port (env-gated, default OFF): GCN decode row-lane kernels, ahead of
    // MMVQ exactly where CV hooks them. Repacked (non-canonical) expert tensors already
    // returned above, so this only ever sees canonical-layout weights (repack_owned defer).
    if (ggml_cuda_moe_vec_gate_on()) {
        if (ggml_cuda_moe_vec_decode_supported(cc, src0, src1, ids, dst)) {
            ggml_cuda_moe_vec(ctx, src0, src1, ids, dst);
            return false;
        }
        if ((src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q2_K) &&
            ggml_cuda_moe_vec_supported(cc, src0, src1, ids, dst)) {
            ggml_cuda_moe_vec(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        // prefill: K-quant experts grouped by expert on the GCN v4 GEMM tiles (lever 2 wiring 2026-10-24;
        // GGML_CUDA_GCN_KQ_MOE=0 keeps MMQ; routing witness: GGML_CUDA_GCN_KQ_MOE_TRACE=1)
        if (ggml_cuda_gcn_kq_moe_supported(cc, src0, src1, ids, dst)) {
            ggml_cuda_gcn_kq_moe(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_moe_vec_gate_on() && ggml_cuda_moe_vec_supported(cc, src0, src1, ids, dst)) {
            ggml_cuda_moe_vec(ctx, src0, src1, ids, dst);
            return false;
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
static __global__ void mul_mat_scale_dense(float * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] *= *(const float *) ((const char *) scale + si);
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
static __global__ void mul_mat_scale_id(float * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] *= *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride);
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float       * dst_d   = (float       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (per_expert) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : scale->nb[0]);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            if (dst->op_params[GGML_TP_TS_PARAM] == GGML_TP_TS_JOIN && ggml_nelements(dst->src[0]) != ggml_nelements(dst)) {
                // the lane's share, the all-gather behind this node fetches the others
                GGML_ASSERT(dst->type == dst->src[0]->type && ggml_is_contiguous(dst) && ggml_is_contiguous(dst->src[0]));
                CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + dst->op_params[GGML_TP_TS_PARAM + 1]*dst->nb[ggml_n_dims(dst) - 1], dst->src[0]->data,
                    ggml_nbytes(dst->src[0]),
                    cudaMemcpyDeviceToDevice, ctx.stream()));
                break;
            }
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT: {
                // GGML_CUDA_W4A4_DRAFT_DEBUG=1: once per weight, where each MTP draft mat-mul is routed.
                static const bool draft_dbg = [] { const char * e = getenv("GGML_CUDA_W4A4_DRAFT_DEBUG"); return e != nullptr && atoi(e) != 0; }();
                if (draft_dbg && (ctx.cgraph_flags & GGML_CGRAPH_FLAG_MTP_DRAFT)) {
                    static std::mutex mu;
                    static std::set<std::string> seen;
                    std::lock_guard<std::mutex> lock(mu);
                    if (seen.insert(dst->src[0]->name).second) {
                        const ggml_tensor * w = dst->src[0];
                        fprintf(stderr, "[w4a4-draft] %s type=%s buft=%s ne11=%lld repack=%d u4=%d\n", w->name, ggml_type_name(w->type),
                            w->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)) : "none",
                            (long long) dst->src[1]->ne[1], (int) ggml_cuda_repack_mul_mat_should_fire(w),
                            (int) ggml_cuda_w4a4_draft_active(ctx, w));
                    }
                }
                const bool scale_folded = ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_MUL_MAT_ID: {
                const bool scale_folded = ggml_cuda_mul_mat_id(ctx, dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_buft_is_cuda_repack(buf->buft)) {
        // Chunked canonical bytes stage into device scratch; the repack kernel
        // fires on the same stream once the tensor is complete.
        // Tensors that share the buffer but are not repackable (e.g. the F32 expert
        // scales of a Q4_0 QAT MoE) are copied through unchanged, as in the sync path.
        if (ggml_cuda_repack_tensor_supported(tensor)) {
            ggml_cuda_repack_set_tensor_async(cuda_ctx->device, cuda_ctx->stream(), tensor, data, offset, size);
        } else {
            CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
        }
        return;
    }

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

#if defined(GGML_USE_HIP)
    // hipMemcpy2DAsync HtoD on ROCm requires 4-byte-aligned row pitch for the SDMA rect
    // path. The check lives in DmaBlitManager::copyBufferRect at rocclr/device/rocm/
    // rocblit.cpp L284-L287 (rocm-7.2.1) — when any pitch isn't a multiple of 4 the
    // runtime sets isSubwindowRectCopy=false and falls back to a line-by-line
    // hsa_memory_async_copy loop (one SDMA dispatch per row).
    // Measured on gfx906 / ROCm 7.2.1: aligned-to-4 rows ~13 GB/s vs ~230 MB/s for
    // misaligned (~60x penalty), independent of row size. mxfp4 (17 B / 32-elem block)
    // is the practical case: rows are 4-aligned only when columns divide by 128, and
    // gpt-oss-120b's 2880-column experts produce 1530 B rows (1530 % 4 = 2). Workaround:
    // gather the strided source into a pinned scratch and dispatch a single 1D
    // hipMemcpyAsync. CUDA path unchanged.
    if ((size & 3) != 0) {
        const size_t total = size * n_copies;
        if (cuda_ctx->hip_set2d_scratch_cap < total) {
            if (cuda_ctx->hip_set2d_scratch_ptr) {
                CUDA_CHECK(cudaFreeHost(cuda_ctx->hip_set2d_scratch_ptr));
                ggml_scratch_gen_bump("set2d pinned scratch grow");
            }
            CUDA_CHECK(cudaMallocHost(&cuda_ctx->hip_set2d_scratch_ptr, total));
            cuda_ctx->hip_set2d_scratch_cap = total;
        }
        // Wait for any prior DMA still reading the scratch before overwriting it.
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        char *       tmp = (char *) cuda_ctx->hip_set2d_scratch_ptr;
        const char * src = (const char *) data;
        for (size_t r = 0; r < n_copies; r++) {
            memcpy(tmp + r * size, src + r * stride_data, size);
        }
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, tmp, total,
                                   cudaMemcpyHostToDevice, cuda_ctx->stream()));
        return;
    }
#endif

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    // Enables async copies from CPU to CUDA, instead of only CUDA-to-CUDA.
    // Excluding this path for MUSA as a precaution; this can be revisited if enabling copy_from_host benefits MUSA.
#if defined(GGML_USE_MUSA)
    const bool copy_from_host = false;
#else
    const bool copy_from_host = ggml_backend_buffer_is_host(buf_src) && ggml_backend_dev_type(backend_src->device) == GGML_BACKEND_DEVICE_TYPE_CPU;
#endif

    if (!(copy_from_host || ggml_backend_is_cuda(backend_src)) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!(copy_from_host || ggml_backend_buffer_is_cuda(buf_src)) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if ((copy_from_host && cuda_ctx_dst->device != buf_ctx_dst->device) ||
        !copy_from_host && (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (copy_from_host) {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(cudaMemcpy(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyHostToDevice));
#else
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyHostToDevice, cuda_ctx_dst->stream()));
#endif // defined(GGML_USE_HIP)
    } else if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_pp_copy_stream_init(ggml_backend_cuda_context * ctx) {
    if (ctx->pp_copy_stream != nullptr) {
        return;
    }
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->pp_copy_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx->pp_copy_event_a, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx->pp_copy_event_b, cudaEventDisableTiming));
}

// Dedicated-stream cross-stage copy used by the meta backend's stage_transfer as a
// fallback when ggml_backend_comm_sendrecv_tensor is not available (NCCL not built or
// GGML_META_XFER_RCCL=0). Memcpy runs on a side stream so it doesn't serialize behind
// src->main compute. Split into queue + drain; drain conditionally host-syncs based on
// ggml_pp_drain_should_sync. See docs/hip-stage-transfer-event-race.md for background.
//
// Caller invariant: src must not be modified on src->main between this call and dst's
// observation of the result. The meta backend satisfies this trivially since stage_transfer
// only fires after stage_a's compute is fully submitted on src->main.
static bool ggml_backend_cuda_cpy_tensor_async_dedicated_queue(
        ggml_backend_t backend_src, ggml_backend_t backend_dst,
        const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    ggml_backend_cuda_context * src_ctx = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * dst_ctx = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * src_buf_ctx = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * dst_buf_ctx = (ggml_backend_cuda_buffer_context *) buf_dst->context;
    if (src_ctx->device != src_buf_ctx->device || dst_ctx->device != dst_buf_ctx->device) {
        return false;
    }

    // Lazy-init the dedicated stream and reusable events on the src ctx.
    ggml_backend_cuda_pp_copy_stream_init(src_ctx);

    ggml_cuda_set_device(src_ctx->device);

    // Wait for src's main stream to drain its current tail before issuing the memcpy.
    // Re-recording event_a across queue calls within one stage_transfer is safe because
    // src->main is idle during stage_transfer (sg_a's compute was submitted before the
    // first queue call and queue calls add no work to src->main), so each record places
    // event_a at the same end-of-queue position.
    CUDA_CHECK(cudaEventRecord(src_ctx->pp_copy_event_a, src_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(src_ctx->pp_copy_stream, src_ctx->pp_copy_event_a, 0));

    if (backend_src != backend_dst) {
        if (src_ctx->device == dst_ctx->device) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst),
                                       cudaMemcpyDeviceToDevice, src_ctx->pp_copy_stream));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_ctx->device, src->data, src_ctx->device,
                                           ggml_nbytes(dst), src_ctx->pp_copy_stream));
#endif
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst),
                                   cudaMemcpyDeviceToDevice, src_ctx->pp_copy_stream));
    }

    return true;
}

// Drain decision for the dedicated-cpy fallback path. Under HIP+ROCm with
// GPU_MAX_HW_QUEUES > 4, cudaEventRecord on a side stream after hipMemcpyPeerAsync
// does not reliably capture the SDMA completion signal, so dst->main can pass the
// event wait while peer-copy writes are still in flight. cudaStreamSynchronize on
// pp_copy_stream observes the signal via gpu().Barriers().WaitOnSignal and fixes
// the race at the cost of host-blocking the dispatch loop. We pay it only under
// HWQ > 4. The primary RCCL stage_transfer path bypasses all of this; this gate
// only matters when that path is unavailable. See
// docs/hip-stage-transfer-event-race.md for full background.
//
// GGML_PP_DRAIN_FORCE_SYNC=1 forces host-sync regardless of HWQ (escape hatch).
static bool ggml_pp_drain_should_sync() {
    static const int s_force_sync = []{
        const char * v = getenv("GGML_PP_DRAIN_FORCE_SYNC");
        return (v && atoi(v) != 0) ? 1 : 0;
    }();
    if (s_force_sync) {
        return true;
    }
    static const int s_hwq_sync = []{
        const char * v = getenv("GPU_MAX_HW_QUEUES");
        return (v && atoi(v) > 4) ? 1 : 0;
    }();
    return s_hwq_sync != 0;
}

// Drain pp_copy_stream and queue a wait on dst->main. Called exactly once per
// (src_backend, dst_backend) pair after all queue calls. See ggml_pp_drain_should_sync
// for the HWQ-conditional host-sync rationale.
static bool ggml_backend_cuda_cpy_tensor_async_dedicated_drain(
        ggml_backend_t backend_src, ggml_backend_t backend_dst) {
    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }
    ggml_backend_cuda_context * src_ctx = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * dst_ctx = (ggml_backend_cuda_context *) backend_dst->context;
    if (src_ctx->pp_copy_stream == nullptr) {
        // No queue call on this src ctx, nothing to drain.
        return true;
    }
    ggml_cuda_set_device(src_ctx->device);
    if (ggml_pp_drain_should_sync()) {
        CUDA_CHECK(cudaStreamSynchronize(src_ctx->pp_copy_stream));
    }
    CUDA_CHECK(cudaEventRecord(src_ctx->pp_copy_event_b, src_ctx->pp_copy_stream));
    CUDA_CHECK(cudaStreamWaitEvent(dst_ctx->stream(), src_ctx->pp_copy_event_b, 0));
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // Mix the shape into the key: alternating draft/verify shapes in spec
    // decode share nodes[0] via arena reuse and would thrash one cache entry
    // through warmup-reset/re-capture/re-instantiate cycles.
    uintptr_t h = (uintptr_t) cgraph->nodes[0];
    h ^= (uintptr_t) cgraph->n_nodes * (uintptr_t) 0x9E3779B97F4A7C15ull;
    h ^= (uintptr_t) cgraph->nodes[0]->ne[1] * (uintptr_t) 0xBF58476D1CE4E5B9ull;
    // the batch-type hint selects different kernels at the same shape (e.g. the
    // MoE coal mat-vec only runs on spec-decode verify batches), so it must be
    // part of the key: a capture made for a non-verify batch must never replay
    // for a verify batch of the same shape, or vice versa.
    h ^= (uintptr_t) ggml_cgraph_get_flags(cgraph) * (uintptr_t) 0x94D049BB133111EBull;
    return (const void *) h;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            // GGML_CUDA_GRAPH_DIFF=N (debug): the first changed node of the first N changed graphs
            static int diff_left = [] { const char * e = getenv("GGML_CUDA_GRAPH_DIFF"); return e ? atoi(e) : 0; }();
            if (!res && diff_left > 0) {
                --diff_left;
                const ggml_tensor & a = graph->node_props[i].node;
                const ggml_tensor & b = prop.node;
                const char * what = a.data != b.data ? "data" : memcmp(a.ne, b.ne, sizeof(a.ne)) ? "ne" :
                    memcmp(a.nb, b.nb, sizeof(a.nb)) ? "nb" : memcmp(a.op_params, b.op_params, sizeof(a.op_params)) ? "op_params" :
                    a.view_offs != b.view_offs ? "view_offs" : a.view_src != b.view_src ? "view_src" : a.op != b.op ? "op" : "";
                int js = -1;
                for (int j = 0; j < GGML_MAX_SRC && !*what; ++j) {
                    if (graph->node_props[i].node_src_data_ptrs[j] != prop.node_src_data_ptrs[j]) { what = "src data"; js = j; }
                    else if (memcmp(graph->node_props[i].node_src_ne[j], prop.node_src_ne[j], sizeof(prop.node_src_ne[j]))) { what = "src ne"; js = j; }
                    else if (memcmp(graph->node_props[i].node_src_nb[j], prop.node_src_nb[j], sizeof(prop.node_src_nb[j]))) { what = "src nb"; js = j; }
                }
                fprintf(stderr, "graph diff dev %d: %d nodes, node %d %s '%s' [%lld,%lld,%lld,%lld] changed: %s %d (src '%s')\n",
                        cuda_ctx->device, cgraph->n_nodes, i, ggml_op_desc(cgraph->nodes[i]), cgraph->nodes[i]->name,
                        (long long) b.ne[0], (long long) b.ne[1], (long long) b.ne[2], (long long) b.ne[3],
                        *what ? what : "other", js, js >= 0 && cgraph->nodes[i]->src[js] ? cgraph->nodes[i]->src[js]->name : "");
            }
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

// Instantiate a captured chunk, returning false when the executable does not fit in device memory.
static bool ggml_cuda_graph_try_instantiate(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
    const cudaError_t stat = cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0);
    if (stat == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        instance.handle = nullptr;
        return false;
    }
    CUDA_CHECK(stat);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    instance.clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    return true;
}

static bool ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, std::vector<const void *> & kernel_funcs, int device) {
#if defined(GGML_USE_HIP)
    // hipGraphExecUpdate applies a kernel-function change without validating launch geometry.
    // When the kernel choice shifts between captures (e.g. MUL_MAT_ID crossing the MMVQ batch threshold swaps quantize_mmq_q8_1 and quantize_q8_1<32>), the exec ends with block dims over the new kernel's launch bounds, which is undefined behavior at replay.
    // Pointer-only updates with an unchanged function set are safe and much cheaper than re-instantiating, so compare the chunk's kernel functions against its previous capture and only re-instantiate on a change.
    bool funcs_changed = false;
    {
        size_t n_nodes = 0;
        CUDA_CHECK(hipGraphGetNodes(cuda_graph, nullptr, &n_nodes));
        std::vector<hipGraphNode_t> nodes(n_nodes);
        if (n_nodes > 0) {
            CUDA_CHECK(hipGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
        }
        std::vector<const void *> funcs;
        funcs.reserve(n_nodes);
        for (size_t i = 0; i < n_nodes; ++i) {
            hipGraphNodeType type;
            CUDA_CHECK(hipGraphNodeGetType(nodes[i], &type));
            if (type != hipGraphNodeTypeKernel) {
                continue;
            }
            hipKernelNodeParams p;
            CUDA_CHECK(hipGraphKernelNodeGetParams(nodes[i], &p));
            funcs.push_back(p.func);
        }
        funcs_changed = funcs != kernel_funcs;
        kernel_funcs = std::move(funcs);
    }
    if (funcs_changed) {
        GGML_LOG_DEBUG("%s: HIP: kernel set changed, re-instantiating graph exec\n", __func__);
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        return ggml_cuda_graph_try_instantiate(instance, cuda_graph, device);
    }
    {
        hipGraphNode_t errorNode;
        hipGraphExecUpdateResult result_info;
        hipError_t stat = hipGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
        if (stat != hipSuccess) {
            (void)hipGetLastError();
            CUDA_CHECK(cudaGraphExecDestroy(instance));
            instance.handle = nullptr;
            return ggml_cuda_graph_try_instantiate(instance, cuda_graph, device);
        }
    }
    return true;
#else
    GGML_UNUSED(kernel_funcs);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        return ggml_cuda_graph_try_instantiate(instance, cuda_graph, device);
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        return ggml_cuda_graph_try_instantiate(instance, cuda_graph, device);
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
    return true;
#endif // defined(GGML_USE_HIP)
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
// returns false, with nothing launched, when the chunk's executable does not fit in device memory
static bool ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (graph->kernel_funcs.size() <= idx) {
        graph->kernel_funcs.resize(idx + 1);
    }
    bool ready;
    if (idx < graph->instances.size()) {
        ready = ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, graph->kernel_funcs[idx], cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        ready = ggml_cuda_graph_try_instantiate(graph->instances[idx], cuda_graph, cuda_ctx->device);
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    if (!ready) {
        return false;
    }
    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
    return true;
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// dflash width-8 staging fusion (fix #5): admits the width-8 GDN ring staging chains into the
// direct-scatter paths (conv-state gate relaxation + standalone state scatter). Default ON
// (perf flag: byte-identical output, measured verify-width win); GGML_CUDA_DFLASH_STAGE_FUSE=0
// is the kill switch. Even when ON it only engages graphs stamped GGML_CGRAPH_FLAG_SPEC_VERIFY
// (true verify batches), so prefill and plain-decode graphs keep their existing paths untouched.
static bool ggml_cuda_dflash_stage_fuse_enabled() {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_DFLASH_STAGE_FUSE"); return e == nullptr || atoi(e) != 0; }();
    return enabled;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// ring-mode counterpart of ggml_cuda_try_gdn_cache_fusion: the snapshot tail is scattered into ring
// planes via ggml_cont + SET_ROWS (ids from plan_snapshot_writes). Match that chain and let the GDN
// kernel scatter the slots straight into the cache rows (slot s of seq j -> row ids[j + n_seqs*s]),
// skipping the cont staging and the set_rows launch. Pure data movement: byte-identical contents,
// ring rollback semantics unchanged. Gate GGML_CUDA_GDN_SNAP_SCATTER, default ON (=0 disables).
// Admission mirrors the state direct-read gate (decode-sized, single-seq, non-KDA, S_v=128) so the
// in-place cache-write safety argument (warp stages its region into registers first) holds.
static int ggml_cuda_try_gdn_cache_scatter(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_GDN_SNAP_SCATTER"); return !e || atoi(e) != 0; }();
    static const bool dbg = [] { const char * e = getenv("GGML_TP1_DEBUG"); return e && atoi(e) != 0; }();
    if (!enabled) {
        return 0;
    }

    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v = gdn->src[2];
    const ggml_tensor * src_g = gdn->src[3];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0);
    const int64_t       n_written = std::min<int64_t>(n_tokens, K);

    // the stock decode kernel must run (not chunked/colthread): only it takes snap_ids, and only its
    // warp-staged (head, column) regions make the in-place cache write safe
    if (K < 2 || n_seqs != 1 || n_tokens >= 8 || S_v != 128 || src_g->ne[0] == S_v) {
        return 0;
    }

    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // find: VIEW(gdn tail) -> CONT -> [RESHAPE] -> SET_ROWS(cache, vals, ids)
    const ggml_tensor * tail = nullptr;
    const ggml_tensor * cont = nullptr;
    int j_set = -1;
    const int end = std::min(cgraph->n_nodes, node_idx + 64);
    for (int j = node_idx + 1; j < end; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_GATED_DELTA_NET) {
            break; // next layer: this gdn's chain is gone
        }
        if (!cont) {
            if (t->op == GGML_OP_VIEW && t->view_src == gdn && t->view_offs == tail_off &&
                t->ne[0] == D && t->ne[1] == n_seqs && t->ne[2] == n_written && ggml_is_contiguous(t)) {
                tail = t;
                continue;
            }
            if (t->op == GGML_OP_CONT && tail != nullptr && t->src[0] == tail) {
                cont = t;
                continue;
            }
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            return 0; // any other real node before the chain
        }
        if (t->op == GGML_OP_SET_ROWS) {
            j_set = j;
            break;
        }
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        return 0;
    }
    if (cont == nullptr || j_set < 0) {
        return 0;
    }

    // SET_ROWS src order (see ggml_set_rows): src[0]=values, src[1]=ids, src[2]=cache
    const ggml_tensor * srows = cgraph->nodes[j_set];
    const ggml_tensor * vals  = srows->src[0];
    const ggml_tensor * ids   = srows->src[1];
    const ggml_tensor * cache = srows->src[2];

    if (vals != cont && !(vals->op == GGML_OP_RESHAPE && vals->src[0] == cont)) {
        return 0;
    }
    if (ids->type != GGML_TYPE_I32 || ids->ne[0] != n_seqs * n_written || !ggml_is_contiguous(ids)) {
        return 0;
    }
    if (cache->type != GGML_TYPE_F32 || cache->ne[0] != D ||
        cache->nb[1] != (size_t) D * sizeof(float) || ((uintptr_t) cache->data) % 16 != 0) {
        return 0;
    }
    // the staged rows buffer must feed nothing but the matched SET_ROWS. When the values reach
    // SET_ROWS through a RESHAPE (vals != cont), that RESHAPE sits inside the fused range and is
    // never computed again, so it must have no consumer other than the matched SET_ROWS either
    // (reviewer-hygiene batch: the assumption is now checked, it used to be silent). A reject is
    // safe: the stock VIEW -> CONT -> [RESHAPE] -> SET_ROWS staging runs unchanged.
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == srows || t == vals) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == cont || (vals != cont && t->src[s] == vals)) {
                if (dbg) {
                    fprintf(stderr, "[gdn-scatter] node %d: reject, node %d (%s) also consumes the staged buffer\n",
                            node_idx, j, ggml_op_name(t->op));
                }
                return 0;
            }
        }
        if (t->op == GGML_OP_VIEW && (t->view_src == cont || (vals != cont && t->view_src == vals))) {
            return 0;
        }
    }

    static const bool s_scatter_witness = [] { GGML_LOG_WARN("[gdn-snap-scatter] ring snapshot direct scatter ACTIVE\n"); return true; }();
    (void) s_scatter_witness;
    fused_state_cpy.data        = (float *) cache->data;
    fused_state_cpy.slot_stride = 0;
    fused_state_cpy.ids         = (const int32_t *) ids->data;
    if (dbg) {
        fprintf(stderr, "[gdn-snap-scatter] node %d %s: fused direct scatter K=%d n_written=%lld ids=%s\n",
                node_idx, gdn->name, (int) K, (long long) n_written, ids->name);
    }
    return j_set - node_idx;
}

// ring-mode counterpart of ggml_cuda_try_gdn_cache_scatter for the conv state: build_conv_state stages
// each snapshot window of the concat (conv_input) via ggml_cont + ggml_set_rows into the ring conv
// cache. Match CONCAT -> [VIEW -> CONT -> [RESHAPE] -> SET_ROWS] x n_written and replace the staging
// chains with ONE kernel that scatters all snapshot rows straight from the concat buffer (the concat
// itself stays: ssm_conv consumes it). Pure data movement: same floats, same rows as the chain it
// replaces => byte-identical by construction, ring rollback semantics unchanged. Gate
// GGML_CUDA_GDN_CONV_SCATTER, default ON (=0 disables). Admission mirrors the snapshot
// scatter gate: single seq, decode size (n_new < 8), f32 cache with contiguous rows, per-snap i32
// ids graph inputs.
static int ggml_cuda_try_gdn_conv_scatter(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_conv_scatter_args & out) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_GDN_CONV_SCATTER"); return !e || atoi(e) != 0; }();
    static const bool dbg = [] { const char * e = getenv("GGML_TP1_DEBUG"); return e && atoi(e) != 0; }();
    if (!enabled) {
        return 0;
    }

    const ggml_tensor * cat = cgraph->nodes[node_idx];
    // conv_input: f32 contiguous [k1 + n_new, C, n_seqs, 1] (dim0 = time)
    if (cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(cat) || ((uintptr_t) cat->data) % 16 != 0) {
        return 0;
    }
    const int64_t C      = cat->ne[1];
    const int64_t n_seqs = cat->ne[2];
    if (n_seqs != 1 || C % 4 != 0 || cat->ne[3] != 1 || cat->ne[0] < 2) {
        return 0;
    }

    int64_t k1 = -1, n_new = -1;
    int   n_written = 0;
    int   last_set  = -1;
    const ggml_tensor *   cache = nullptr;
    const int32_t *       ids[GDN_CONV_SCATTER_MAX_SNAPS] = { nullptr };

    const int end = std::min(cgraph->n_nodes, node_idx + 64);
    int j = node_idx + 1;
    while (j < end && n_written < GDN_CONV_SCATTER_MAX_SNAPS) {
        // chain head: VIEW of the concat at the snap-th window offset
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_VIEW || t->view_src != cat) {
            break; // no (more) chains: span ends at the last matched SET_ROWS
        }
        const int64_t wk = t->ne[0];
        // the window is a strided slice of the time-major concat: nb = [4, T*4, C*T*4]
        if (wk < 1 || t->ne[1] != C || t->ne[2] != n_seqs ||
            t->nb[0] != (size_t) sizeof(float) ||
            t->nb[1] != (size_t) cat->ne[0] * sizeof(float) ||
            t->nb[2] != (size_t) cat->ne[1] * cat->ne[0] * sizeof(float)) {
            return 0;
        }
        if (k1 < 0) {
            k1    = wk;
            n_new = cat->ne[0] - k1;
            // decode-size only (mirrors the snapshot scatter admission). The dflash width-8
            // staging fusion lifts the cap to the snapshot limit on SPEC_VERIFY graphs: the
            // scatter kernel already supports up to GDN_CONV_SCATTER_MAX_SNAPS rows and the
            // copy is pure data movement (byte-identical by construction).
            const int64_t n_new_max = (ggml_cuda_dflash_stage_fuse_enabled() &&
                    (ggml_cgraph_get_flags(cgraph) & GGML_CGRAPH_FLAG_SPEC_VERIFY))
                ? GDN_CONV_SCATTER_MAX_SNAPS : 7;
            if (n_new < 1 || n_new > n_new_max) {
                return 0;
            }
        } else if (wk != k1) {
            return 0;
        }
        if (t->view_offs != (size_t) (n_new - n_written) * sizeof(float)) {
            return 0; // windows must be the consecutive snapshot tail, snap == chain index
        }
        const ggml_tensor * view = t;
        ++j;
        if (j >= end || cgraph->nodes[j]->op != GGML_OP_CONT || cgraph->nodes[j]->src[0] != view) {
            return 0;
        }
        const ggml_tensor * cont = cgraph->nodes[j];
        ++j;
        if (j < end && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == cont) {
            ++j;
        }
        if (j >= end || cgraph->nodes[j]->op != GGML_OP_SET_ROWS) {
            return 0;
        }
        const ggml_tensor * srows  = cgraph->nodes[j];
        const ggml_tensor * svals  = srows->src[0];
        const ggml_tensor * sids   = srows->src[1];
        const ggml_tensor * scache = srows->src[2];
        if (svals != cont && !(svals->op == GGML_OP_RESHAPE && svals->src[0] == cont)) {
            return 0;
        }
        if (sids->type != GGML_TYPE_I32 || sids->ne[0] != n_seqs || !ggml_is_contiguous(sids) ||
            sids->data == nullptr) {
            return 0;
        }
        const int64_t row_count = k1 * C;
        if (scache->type != GGML_TYPE_F32 || scache->ne[0] != row_count ||
            scache->nb[1] != (size_t) row_count * sizeof(float) || ((uintptr_t) scache->data) % 16 != 0) {
            return 0;
        }
        if (cache != nullptr && cache != scache) {
            return 0; // all snapshots of one layer must land in the same cache
        }
        cache = scache;
        // the staged rows buffer must feed nothing but the matched SET_ROWS. A RESHAPE between
        // cont and SET_ROWS (svals != cont) sits inside the fused range and is never computed
        // again, so it too must have no consumer other than the matched SET_ROWS (checked here;
        // reviewer-hygiene batch). A reject is safe: the stock staging runs unchanged.
        for (int x = node_idx + 1; x < cgraph->n_nodes; ++x) {
            const ggml_tensor * n = cgraph->nodes[x];
            if (n == srows || n == svals) {
                continue;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (n->src[s] == cont || (svals != cont && n->src[s] == svals)) {
                    if (dbg) {
                        fprintf(stderr, "[gdn-conv-scatter] node %d: reject, node %d (%s) also consumes the staged buffer\n",
                                node_idx, x, ggml_op_name(n->op));
                    }
                    return 0;
                }
            }
            if (n->op == GGML_OP_VIEW && (n->view_src == cont || (svals != cont && n->view_src == svals))) {
                return 0;
            }
        }
        ids[n_written] = (const int32_t *) sids->data;
        last_set = j;
        ++n_written;
        ++j;
    }
    if (n_written == 0) {
        return 0;
    }

    out.src       = (const float *) cat->data;
    out.dst       = (float *) cache->data;
    for (int s = 0; s < n_written; ++s) {
        out.ids[s] = ids[s];
    }
    out.n_written = n_written;
    out.n_seqs    = n_seqs;
    out.T         = cat->ne[0];
    out.k1        = k1;
    out.C         = C;
    out.n_new     = n_new;
    out.row_count = k1 * C;

    static const bool s_conv_scatter_witness = [] { GGML_LOG_WARN("[gdn-conv-scatter] conv-state direct scatter ACTIVE\n"); return true; }();
    (void) s_conv_scatter_witness;
    if (dbg) {
        fprintf(stderr, "[gdn-conv-scatter] node %d %s: fused conv-state direct scatter n_written=%d k1=%lld C=%lld n_new=%lld\n",
                node_idx, cat->name, n_written, (long long) k1, (long long) C, (long long) n_new);
    }
    return last_set - node_idx;
}

// dflash width-8 staging fusion (fix #5): at verify width 8 the colthread GDN kernel runs and the
// in-kernel snapshot scatter above cannot apply (only the stock decode kernel takes snap_ids).
// The snapshot tail is then staged by VIEW -> CONT -> [RESHAPE] -> SET_ROWS. This matcher replaces
// that chain with ONE standalone scatter kernel (mirror of the conv-state scatter): no dependency
// on which GDN kernel ran, the scatter launches on the same stream after the GDN kernel, reading
// the tail the GDN kernel just wrote. Pure data movement: same floats, same rows as the chain it
// replaces => byte-identical by construction, ring rollback semantics unchanged.
// Gate GGML_CUDA_DFLASH_STAGE_FUSE (default ON, =0 disables) + GGML_CGRAPH_FLAG_SPEC_VERIFY on the graph.
static int ggml_cuda_try_gdn_state_scatter(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_state_scatter_args & out) {
    static const bool dbg = [] { const char * e = getenv("GGML_TP1_DEBUG"); return e && atoi(e) != 0; }();
    if (!ggml_cuda_dflash_stage_fuse_enabled() ||
        !(ggml_cgraph_get_flags(cgraph) & GGML_CGRAPH_FLAG_SPEC_VERIFY)) {
        return 0;
    }

    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v = gdn->src[2];
    const ggml_tensor * src_g = gdn->src[3];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0);
    const int64_t       n_written = std::min<int64_t>(n_tokens, K);

    // colthread regime only: below width 8 the in-kernel snap scatter already fires (it is tried
    // first); non-KDA, S_v=128 mirrors the existing admissions. n_written is capped by the ids
    // tensor the conv scatter already handles (one i32 id per (slot, seq)).
    if (K < 2 || n_seqs != 1 || n_tokens < 8 || n_written > GDN_CONV_SCATTER_MAX_SNAPS ||
        S_v != 128 || src_g->ne[0] == S_v) {
        return 0;
    }

    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // find: VIEW(gdn tail) -> CONT -> [RESHAPE] -> SET_ROWS(cache, vals, ids)
    const ggml_tensor * tail = nullptr;
    const ggml_tensor * cont = nullptr;
    int j_set = -1;
    const int end = std::min(cgraph->n_nodes, node_idx + 64);
    for (int j = node_idx + 1; j < end; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_GATED_DELTA_NET) {
            break; // next layer: this gdn's chain is gone
        }
        if (!cont) {
            if (t->op == GGML_OP_VIEW && t->view_src == gdn && t->view_offs == tail_off &&
                t->ne[0] == D && t->ne[1] == n_seqs && t->ne[2] == n_written && ggml_is_contiguous(t)) {
                tail = t;
                continue;
            }
            if (t->op == GGML_OP_CONT && tail != nullptr && t->src[0] == tail) {
                cont = t;
                continue;
            }
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            return 0; // any other real node before the chain
        }
        if (t->op == GGML_OP_SET_ROWS) {
            j_set = j;
            break;
        }
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        return 0;
    }
    if (cont == nullptr || j_set < 0) {
        return 0;
    }

    // SET_ROWS src order (see ggml_set_rows): src[0]=values, src[1]=ids, src[2]=cache
    const ggml_tensor * srows = cgraph->nodes[j_set];
    const ggml_tensor * vals  = srows->src[0];
    const ggml_tensor * ids   = srows->src[1];
    const ggml_tensor * cache = srows->src[2];

    if (vals != cont && !(vals->op == GGML_OP_RESHAPE && vals->src[0] == cont)) {
        return 0;
    }
    if (ids->type != GGML_TYPE_I32 || ids->ne[0] != n_seqs * n_written || !ggml_is_contiguous(ids) ||
        ids->data == nullptr) {
        return 0;
    }
    if (cache->type != GGML_TYPE_F32 || cache->ne[0] != D ||
        cache->nb[1] != (size_t) D * sizeof(float) || ((uintptr_t) cache->data) % 16 != 0) {
        return 0;
    }
    if (((uintptr_t) tail->data) % 16 != 0) {
        return 0;
    }
    // the staged rows buffer must feed nothing but the matched SET_ROWS. When the values reach
    // SET_ROWS through a RESHAPE (vals != cont), that RESHAPE sits inside the fused range and is
    // never computed again, so it must have no consumer other than the matched SET_ROWS either
    // (reviewer-hygiene batch: the assumption is now checked, it used to be silent). A reject is
    // safe: the stock VIEW -> CONT -> [RESHAPE] -> SET_ROWS staging runs unchanged.
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == srows || t == vals) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == cont || (vals != cont && t->src[s] == vals)) {
                if (dbg) {
                    fprintf(stderr, "[gdn-scatter] node %d: reject, node %d (%s) also consumes the staged buffer\n",
                            node_idx, j, ggml_op_name(t->op));
                }
                return 0;
            }
        }
        if (t->op == GGML_OP_VIEW && (t->view_src == cont || (vals != cont && t->view_src == vals))) {
            return 0;
        }
    }

    out.src    = (const float *) tail->data;
    out.dst    = (float *) cache->data;
    out.ids    = (const int32_t *) ids->data;
    out.n_rows = (int) (n_seqs * n_written);
    out.n_seqs = (int) n_seqs;
    out.D      = D;

    static const bool s_state_scatter_witness = [] { GGML_LOG_WARN("[dflash-stage-fuse] gdn state direct scatter ACTIVE\n"); return true; }();
    (void) s_state_scatter_witness;
    if (dbg) {
        fprintf(stderr, "[dflash-stage-fuse] node %d %s: standalone state scatter K=%d n_written=%lld D=%lld\n",
                node_idx, gdn->name, (int) K, (long long) n_written, (long long) D);
    }
    return j_set - node_idx;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (node_idx < n_nodes && nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

// The last layer of a prefill micro-batch has no output rows, so its weighted reduction is empty.
// Dropping the dependency node there alternates the node count and costs the cached allocation layout.
static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match,
        bool for_alloc_deps = false) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens < 0) {
        return false;
    }
    if (n_tokens == 0 && !for_alloc_deps) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // The bias of the gate arrives through a VIEW node that the graph builder places between the MUL and the ADD.
    if (ops.size() == 5 && ops.begin()[0] == GGML_OP_MUL && ops.begin()[1] == GGML_OP_VIEW && ops.begin()[2] == GGML_OP_ADD &&
            ops.begin()[3] == GGML_OP_UNARY && ops.begin()[4] == GGML_OP_SCALE &&
            unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID) {
        if (node_idx + 4 >= cgraph->n_nodes) {
            return false;
        }
        // The VIEW of the bias weight is left out of the fused set: it computes nothing and its source is a weight the
        // lane buffers do not flag as constant, which would fail the subgraph check for no reason.
        const int          gate_idxs[4] = { node_idx, node_idx + 2, node_idx + 3, node_idx + 4 };
        const enum ggml_op gate_ops[4]  = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
        const int          gate_out[1]  = { node_idx + 4 };
        const bool sub_ok = ggml_can_fuse_subgraph_ext(cgraph, gate_idxs, 4, gate_ops, gate_out, 1);
        if (!sub_ok) {
            return false;
        }
        if (ggml_get_unary_op(cgraph->nodes[node_idx+3]) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        if (cgraph->nodes[node_idx+2]->src[1] != cgraph->nodes[node_idx+1]) {
            return false;
        }
        if (!ggml_cuda_should_fuse_mul_add_sigmoid_scale(cgraph->nodes[node_idx], cgraph->nodes[node_idx+2],
                                                         cgraph->nodes[node_idx+3], cgraph->nodes[node_idx+4])) {
            return false;
        }
        int out_nodes[] = { node_idx + 4 };
        return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int) ops.size(), out_nodes, 1);
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // it reads src and writes dst as dense: a strided src (a half of inkling2's merged gate_up) comes out
        // scrambled. Keep in step with the copy of this check in fusion.cu, which this one shadows.
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }


    return false;
}

// The fusion and its allocation dependencies are switched together, they are not sound apart.
// GGML_CUDA_MOE_WEIGHTED_REDUCTION=0 selects the unfused MUL and ADD chain.
static bool ggml_cuda_moe_weighted_reduction_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MOE_WEIGHTED_REDUCTION");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// try and fuse nodes and return the number of nodes to skip
// CV port (ggml-cuda.cu 5621-5668): recurrent-state gather deferral helpers
// A deferred GET_ROWS reads its row ids only when its consumer runs, but the allocator treats the GET_ROWS as their
// last reader: it may place the outputs of the nodes in between (or of the consumer) over the ids' memory (gfx1151
// server: q/k of the GDN over s_copy -> garbage row index -> aperture violation). A write over the ids by nodes
// i+1..j rejects the deferral. (Writes elsewhere in the cache tensor are not checked: other rows, e.g. the rollback
// snapshots, are written in between by design; a whole-tensor check rejected every MI50 deferral, -4% decode.)
static bool ggml_cuda_deferred_rows_intact(const ggml_cgraph * cgraph, int i, int j) {
    const ggml_tensor * g = cgraph->nodes[i];
    // F3: graph-shape assumptions this intact-check silently relies on:
    //  1. the row-ids buffer g->src[1] is materialized (non-null data) and I32 - the matcher
    //     captures the pointer at match time and the GDN kernel indexes it at run time
    //  2. every writer to the ids memory is a materialized node of THIS cgraph in (i, j]: nodes
    //     with t->data == nullptr are skipped (unmaterialized views write nothing), and nothing
    //     outside the graph (other streams, async copies) touches the ids between match and GDN
    //     execution
    //  3. ggml_nbytes(ids) covers the whole live region of the ids buffer
    //  4. writes to the ids before i are the producer (fine); writes after j happen after the GDN
    //     has consumed the ids (fine)
    GGML_ASSERT(g->src[1] != nullptr && g->src[1]->data != nullptr && g->src[1]->type == GGML_TYPE_I32);
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (int k = i + 1; k <= j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_op_is_empty(t->op) || t->data == nullptr) {
            continue;
        }
        if (overlap(t, g->src[1])) {
            // one-time diagnostic: a silent deferral rejection here is otherwise indistinguishable
            // from "no deferral possible" and hides allocator/graph-shape regressions (F3)
            static bool s_intact_warned = false;
            if (!s_intact_warned) {
                s_intact_warned = true;
                fprintf(stderr, "[gdn-state-rows] intact-check REJECT (first of possibly many): node %d ids %s [%p, +%lld) overlaps writer node %d %s [%p, +%lld)\n",
                    i, g->src[1]->name, (const void *) g->src[1]->data, (long long) ggml_nbytes(g->src[1]),
                    k, t->name, (const void *) t->data, (long long) ggml_nbytes(t));
            }
            static const bool dbg = [] { const char * e = getenv("GGML_TP1_DEBUG"); return e && atoi(e) != 0; }();
            if (dbg) fprintf(stderr, "[gdn-state-rows] intact-check reject: gather node %d, writer node %d %s\n", i, k, t->name);
            return false;
        }
    }
    return true;
}

// GET_ROWS of a recurrent state whose only consumer (through a RESHAPE) is a decode GDN that can read the cache row
// itself: registers the GDN and returns true (the gather is not run)
static bool ggml_cuda_defer_gdn_state_rows(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool dbg = [] { const char * e = getenv("GGML_TP1_DEBUG"); return e && atoi(e) != 0; }();
    const ggml_tensor * g = cgraph->nodes[i];
    if (g->op != GGML_OP_GET_ROWS || (g->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const auto consumes = [](const ggml_tensor * t, const ggml_tensor * x) {
        if (!x) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == x) {
                return true;
            }
        }
        return t->op == GGML_OP_VIEW && t->view_src == x;
    };
    const auto fwd = [](const ggml_tensor * t, const ggml_tensor * want) {
        return t && ((t->op == GGML_OP_VIEW && t->view_src == want && t->view_offs == 0) ||
                     (t->op == GGML_OP_RESHAPE && t->src[0] == want));
    };
    const int end = std::min(cgraph->n_nodes, i + 400);
    // pass 1: the decode GDN whose src[5] resolves to g through <= 2 VIEW(offs=0)/RESHAPE hops
    const ggml_tensor * gdn = nullptr, * m1 = nullptr, * m2 = nullptr;
    int j_gdn = -1;
    for (int j = i + 1; j < end; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const ggml_tensor * a = t->src[5];
        if (a == g) {
            gdn = t; j_gdn = j; break;
        }
        if (fwd(a, g)) {
            gdn = t; m1 = a; j_gdn = j; break;
        }
        if (a && fwd(a->src[0], g)) {
            gdn = t; m2 = a; m1 = a->src[0]; j_gdn = j; break;
        }
    }
    if (!gdn) {
        if (dbg) fprintf(stderr, "[gdn-state-rows] node %d %s: no GDN consumer in window\n", i, g->name);
        return false;
    }
    int j_m1 = -1, j_m2 = -1;
    for (int j = i + 1; j < j_gdn; ++j) {
        if (cgraph->nodes[j] == m1) { j_m1 = j; }
        if (cgraph->nodes[j] == m2) { j_m2 = j; }
    }
    // pass 2: every consumer of the gather / forwarders must be the chain or an empty node
    // (the fork's build_rs also feeds a zero-sized extra-state view when n_rs == n_seqs)
    for (int j = i + 1; j < end; ++j) {
        if (j == j_gdn || j == j_m1 || j == j_m2) {
            continue;
        }
        const ggml_tensor * t = cgraph->nodes[j];
        const bool bad = (consumes(t, g) || consumes(t, m1) || consumes(t, m2)) && !ggml_is_empty(t);
        if (bad) {
            if (dbg) fprintf(stderr, "[gdn-state-rows] node %d: extra consumer %d %s ne[%lld,%lld,%lld,%lld]\n",
                i, (int) t->op, t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
            return false;
        }
    }
    if (!ggml_cuda_gdn_state_rows_ok(g, gdn)) {
        if (dbg) fprintf(stderr, "[gdn-state-rows] node %d %s: rejected by gdn_state_rows_ok shape check\n", i, g->name);
        return false;
    }
    if (!ggml_cuda_deferred_rows_intact(cgraph, i, j_gdn)) {
        if (dbg) fprintf(stderr, "[gdn-state-rows] node %d %s: rejected by deferred-rows intact check\n", i, g->name);
        return false;
    }
    // F3: the deferral additionally assumes the captured cache/ids pointers stay valid and
    // unmodified until the GDN kernel runs: the intact check above keeps the ids buffer out of
    // allocator reuse until j_gdn (checked), and the state cache buffer is owned by llama-memory
    // for the whole graph (structural). The registration below is consumed by the GDN node's op
    // (matched by dst pointer in gated_delta_net.cu); if another fusion ever skips that op the
    // gather stays skipped and the direct read is lost - the witness line documents the contract.
    GGML_ASSERT(g->src[0]->data != nullptr && g->src[1]->data != nullptr);
    if (i + 400 < cgraph->n_nodes) {
        // the consumer scan above is windowed at 400 nodes; consumers beyond the window would
        // silently defeat the deferral. log once so a graph that outgrows the window is visible
        static bool s_window_warned = false;
        if (!s_window_warned) {
            s_window_warned = true;
            fprintf(stderr, "[gdn-state-rows] NOTE: consumer scan window (400 nodes) truncated at node %d of %d: consumers beyond the window are not checked\n",
                i + 400, cgraph->n_nodes);
        }
    }
    static const bool s_gdn_rows_witness = [] { fprintf(stderr,
        "[gdn-state-rows] recurrent-state gather direct-read ACTIVE (assumes: gather-not-output; GDN consumer within 400-node window; "
        "src[5] reachable via <=2 VIEW(offs=0)/RESHAPE hops; all other consumers empty or absent; ids I32, materialized and untouched "
        "between gather and GDN; cache/ids pointers stable until the GDN op runs; registered GDN node executes)\n"); return true; }();
    (void) s_gdn_rows_witness;
    if (dbg) {
        fprintf(stderr, "[gdn-state-rows] node %d %s: fused direct-read K=%d ids=%s\n",
            i, g->name, ggml_get_op_params_i32(gdn, 0), g->src[1]->name);
    }
    cuda_ctx->gdn_state_rows.push_back({gdn, (const float *) g->src[0]->data, (const int32_t *) g->src[1]->data});
    return true;
}

// single-token MoE FFN with a dense shared expert, MUL_MAT_ID(gate) .. ADD(shared expert), see ggml_cuda_moe_she. Returns the nodes to skip.
// Opt in with GGML_CUDA_MOE_SHE=1.
static int ggml_cuda_try_moe_she(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const auto noop = [](const ggml_tensor * n) {
        return n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_NONE;
    };
    const auto root = [](const ggml_tensor * t) {
        while (t->op == GGML_OP_RESHAPE && t->src[0]) {
            t = t->src[0];
        }
        return t;
    };
    int j = i;
    // the next computing node, which must be of this op and (when it is an intermediate) have a single reader
    const auto next = [&](enum ggml_op op) -> ggml_tensor * {
        while (j < cgraph->n_nodes && noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != op || (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return nullptr;
        }
        return cgraph->nodes[j++];
    };
    ggml_tensor * m0 = next(GGML_OP_MUL_MAT_ID);
    if (!m0 || m0->src[1]->ne[1] != 1 || m0->src[1]->ne[2] > 4) {
        return 0;
    }
    ggml_tensor * m1  = next(GGML_OP_MUL_MAT_ID);
    ggml_tensor * glu = m1 ? next(GGML_OP_GLU) : nullptr;
    if (!glu || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || !glu->src[1]) {
        return 0;
    }
    ggml_tensor * gate = glu->src[0], * up = glu->src[1];
    if (!((gate == m0 && up == m1) || (gate == m1 && up == m0)) || m0->src[1] != m1->src[1] || m0->src[2] != m1->src[2]) {
        return 0;
    }
    ggml_tensor * down = next(GGML_OP_MUL_MAT_ID);
    if (!down || root(down->src[1]) != glu || down->src[2] != m0->src[2]) {
        return 0;
    }
    while (j < cgraph->n_nodes && noop(cgraph->nodes[j])) {
        ++j;
    }
    ggml_cuda_moe_weighted_reduction_match wr;
    if (j >= cgraph->n_nodes || !ggml_cuda_match_moe_weighted_reduction(cgraph, j, wr) || wr.experts != down || wr.expert_scale != nullptr) {
        return 0;
    }
    j += wr.node_count;
    ggml_tensor * s0 = next(GGML_OP_MUL_MAT);
    ggml_tensor * s1 = s0 ? next(GGML_OP_MUL_MAT) : nullptr;
    ggml_tensor * sg = s1 ? next(GGML_OP_GLU) : nullptr;
    ggml_tensor * sd = sg ? next(GGML_OP_MUL_MAT) : nullptr;
    ggml_tensor * gm = sd ? next(GGML_OP_MUL_MAT) : nullptr;
    ggml_tensor * gs = gm ? next(GGML_OP_UNARY) : nullptr;
    ggml_tensor * gx = gs ? next(GGML_OP_MUL) : nullptr;
    if (!gx || j >= cgraph->n_nodes) {
        return 0;
    }
    while (j < cgraph->n_nodes && noop(cgraph->nodes[j])) {
        ++j;
    }
    ggml_tensor * add = j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_ADD ? cgraph->nodes[j] : nullptr;
    const ggml_tensor * x = s0->src[1];
    for (const ggml_tensor * mm : { m0, m1, down, s0, s1, sd, gm }) {
        if (ggml_get_src_scale(mm, 0)) {
            return 0;
        }
    }
    if (!add || ggml_get_glu_op(sg) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(sg, 1) != 0 ||
            !((sg->src[0] == s0 && sg->src[1] == s1) || (sg->src[0] == s1 && sg->src[1] == s0)) || s1->src[1] != x || sd->src[1] != sg ||
            gm->src[1] != x || ggml_get_unary_op(gs) != GGML_UNARY_OP_SIGMOID || gs->src[0] != gm ||
            !((gx->src[0] == sd && gx->src[1] == gs) || (gx->src[0] == gs && gx->src[1] == sd)) ||
            !((add->src[0] == wr.dst && add->src[1] == gx) || (add->src[0] == gx && add->src[1] == wr.dst)) ||
            m0->src[1]->data != x->data || root(m0->src[1]) != root(x)) {
        return 0;
    }
    // the results that are never written must have no reader outside of the fused nodes
    const ggml_tensor * gone[] = { m0, m1, wr.dst, s0, s1, sg, sd, gm, gs, gx, down, glu };
    for (int k = j + 1; k < cgraph->n_nodes; ++k) {
        for (const ggml_tensor * t : gone) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (n->view_src == t) {
                return 0;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (n->src[s] == t) {
                    return 0;
                }
            }
        }
    }
    ggml_cuda_moe_she_args a;
    a.x = x; a.ids = m0->src[2]; a.weights = wr.weights;
    a.gate_exps = gate->src[0]; a.up_exps = up->src[0]; a.down_exps = down->src[0];
    a.gate_sh = sg->src[0]->src[0]; a.up_sh = sg->src[1]->src[0]; a.down_sh = sd->src[0]; a.gate_inp = gm->src[0];
    a.glu = glu; a.down = down; a.dst = add;
    // gate/up both canonical or both repacked, down either (a Q4_1 down stays canonical next to repacked Q4_0); shared canonical
    const bool rg = ggml_cuda_repack_mul_mat_should_fire(a.gate_exps), ru = ggml_cuda_repack_mul_mat_should_fire(a.up_exps),
               rd = ggml_cuda_repack_mul_mat_should_fire(a.down_exps);
    if (rg != ru) {
        return 0;
    }
    a.gate_rp = rg;
    a.down_rp = rd;
    for (const ggml_tensor * w : { a.gate_sh, a.up_sh, a.down_sh }) {
        if (ggml_cuda_repack_mul_mat_should_fire(w)) {
            return 0;
        }
    }
    if (!ggml_cuda_moe_she_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, a)) {
        return 0;
    }
    ggml_cuda_moe_she(*cuda_ctx, a);
    return j - i;
}


// A producer that writes the q8_1 copy of its output for the next matvec, which then finds it in the q8_1 cache
// (GGML_CUDA_Q8_PRODUCE=1). Returns the buffer to fill, or null: no such consumer, a hit already, or no memory.
// Call it only once the producer kernel is certain to run.
// repacked: the repacked mat-vec quantizes through the same cache entry (repack_quantize_src1_q8_1, variant 0, plain
// row layout), so it may be the consumer too; a consumer with an unquantized weight (an f32 projection reading the same
// row) is skipped instead of ending the search
static void * ggml_cuda_q8_1_produce_impl(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_last, const ggml_tensor * out,
                                          const bool repacked, const int window = 8, const bool skip_unquantized = false) {
    for (int j = i_last + 1; j < cgraph->n_nodes && j <= i_last + window; ++j) {
        const ggml_tensor * mm = cgraph->nodes[j];
        if (mm->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_tensor * src1 = mm->src[1];
        const ggml_tensor * root = src1;
        while ((root->op == GGML_OP_RESHAPE || (root->op == GGML_OP_VIEW && root->view_offs == 0)) && root->src[0]) {
            root = root->src[0];
        }
        if (root != out) {
            continue;
        }
        if ((repacked || skip_unquantized) && !ggml_is_quantized(mm->src[0]->type)) {
            continue;
        }
        if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || !ggml_is_quantized(mm->src[0]->type) || ggml_get_src_scale(mm, 0) ||
                ggml_nrows(src1) > MMVQ_MAX_BATCH_SIZE || src1->ne[0] % MATRIX_ROW_PADDING != 0 || src1->data != out->data ||
                (!repacked && ggml_cuda_repack_mul_mat_should_fire(mm->src[0]))) {
            return nullptr;
        }
        const int64_t ne10 = src1->ne[0];
        const size_t nbytes = src1->ne[3]*src1->ne[2]*src1->ne[1]*ne10*sizeof(block_q8_1)/QK8_1;
        bool hit = false;
        char * buf = ggml_cuda_q8_1_cache_acquire(ctx, src1, /*variant =*/ 0, ne10, src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float),
            src1->nb[3]/sizeof(float), nbytes, hit);
        return hit ? nullptr : buf;
    }
    return nullptr;
}

static void * ggml_cuda_q8_1_produce(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_last, const ggml_tensor * out) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_Q8_PRODUCE");
    return enabled ? ggml_cuda_q8_1_produce_impl(ctx, cgraph, i_last, out, /*repacked =*/ false) : nullptr;
}


// E1/L3: hc_up_mix1 writes the q8_1 copy of its output for the next quantized matvec reading it (the router, an f32
// projection, is passed over; the shared expert sits further down the MoE block). Opt in with GGML_CUDA_HC_MIX_Q8=1.
static void * ggml_cuda_hc_mix_q8_produce(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_last, const ggml_tensor * mm,
                                          const ggml_tensor * pre) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_HC_MIX_Q8");
    if (!enabled || !ggml_cuda_hc_up_mix1_q8_ok(mm, pre)) {
        return nullptr;
    }
    return ggml_cuda_q8_1_produce_impl(ctx, cgraph, i_last, pre, /*repacked =*/ false, /*window =*/ 32, /*skip_unquantized =*/ true);
}

// one-token MoE down projection: MUL_MAT_ID(down) and the weighted reduction in one launch, see moe-dec8.cu
// (GGML_CUDA_MOE_DEC8=1). Returns the nodes to skip.
static int ggml_cuda_try_moe_dec8(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * down = cgraph->nodes[i];
    if (down->src[1]->ne[2] != 1 || (down->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_src_scale(down, 0) ||
            ggml_cuda_repack_mul_mat_should_fire(down->src[0])) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW ||
            cgraph->nodes[j]->op == GGML_OP_PERMUTE || cgraph->nodes[j]->op == GGML_OP_TRANSPOSE || cgraph->nodes[j]->op == GGML_OP_NONE)) {
        ++j;
    }
    ggml_cuda_moe_weighted_reduction_match wr;
    if (j >= cgraph->n_nodes || !ggml_cuda_match_moe_weighted_reduction(cgraph, j, wr) || wr.experts != down || wr.expert_scale != nullptr) {
        return 0;
    }
    const int last = j + wr.node_count - 1;
    // the down projection is never written: it must have no reader outside of the fused nodes
    for (int k = last + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->view_src == down) {
            return 0;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == down) {
                return 0;
            }
        }
    }
    ggml_cuda_moe_dec8_args a;
    a.glu = down->src[1]; a.ids = down->src[2]; a.weights = wr.weights; a.down_exps = down->src[0]; a.dst = const_cast<ggml_tensor *>(wr.dst);
    if (!ggml_cuda_moe_dec8_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, a)) {
        return 0;
    }
    ggml_cuda_moe_dec8(*cuda_ctx, a);
    return last - i;
}

// the expert-selection group (topk-moe) starting at node i: its node count, or 0 when it cannot be fused
struct ggml_cuda_fork_topk_match {
    const ggml_tensor * logits = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * ids = nullptr;
    const ggml_tensor * clamp = nullptr;
    const ggml_tensor * scale = nullptr;
    const ggml_tensor * bias = nullptr;
    ggml_cuda_topk_moe_args args;
};

static int ggml_cuda_fork_topk_group(ggml_cgraph * cgraph, int i, ggml_cuda_fork_topk_match & m) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    m.logits = logits; m.weights = weights; m.ids = ids; m.clamp = clamp; m.scale = scale; m.bias = bias; m.args = args;
                    return (int) ops.size();
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    m.logits = logits; m.weights = weights; m.ids = ids; m.clamp = clamp; m.scale = scale; m.bias = bias; m.args = args;
                    return (int) ops.size();
                }
            }
        }
    }

    return 0;
}

static int ggml_cuda_try_fuse_fork(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // The fusions here know nothing of the weight scale of ggml_mul_mat_ext (src[2], read as the ids of a MUL_MAT_ID).
    // Scaled matmuls are left to ggml_cuda_try_fuse.
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0)) {
        return 0;
    }

    // MUL_MAT -> SCALE (no bias) of one token on a quantized weight: the scale in the matvec's write (GGML_CUDA_MM_SCALE=1)
    static const bool mm_scale = ggml_cuda_env_flag("GGML_CUDA_MM_SCALE");
    if (mm_scale && node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SCALE) {
        ggml_tensor * sc = cgraph->nodes[i + 1];
        const ggml_tensor * x = node->src[0], * y = node->src[1];
        if (sc->src[0] == node && ggml_get_op_params_f32(sc, 1) == 0.0f && ggml_is_quantized(x->type) && y->type == GGML_TYPE_F32 &&
                ggml_nrows(y) == 1 && ggml_is_contiguous(node) && ggml_is_contiguous(sc) && ggml_get_op_params_i32(node, 1) == GGML_HINT_NONE &&
                !ggml_cuda_repack_mul_mat_should_fire(x) && ggml_cuda_should_fuse_mul_mat_vec_q(node) &&
                ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_SCALE })) {
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.out_scale = ggml_get_op_params_f32(sc, 0);
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, x, y, nullptr, sc, &fusion);
            return 1;
        }
    }

    // qwen4exp hyper-connection entry. Opt in with GGML_CUDA_HC_FUSE=1.
    static const bool hc_fuse = ggml_cuda_env_flag("GGML_CUDA_HC_FUSE");
    if (hc_fuse && node->op == GGML_OP_SCALE && i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_DSV4_HC_PRE) {
        // decode: SCALE -> SILU -> MUL_MAT(hc_up) -> RESHAPE -> HC_PRE
        static const enum ggml_op hc1_ops[5] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
        const int hc1_outs[1] = { i + 4 };
        if (ggml_can_fuse_subgraph(cgraph, i, 5, hc1_ops, hc1_outs, 1) && cgraph->nodes[i + 3]->src[0] == cgraph->nodes[i + 2] &&
                cgraph->nodes[i + 4]->src[1] == cgraph->nodes[i + 3] && !ggml_cuda_repack_mul_mat_should_fire(cgraph->nodes[i + 2]->src[0]) &&
                ggml_cuda_hc_up_mix1_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4])) {
            ggml_cuda_hc_up_mix1(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4],
                ggml_cuda_hc_mix_q8_produce(*cuda_ctx, cgraph, i + 4, cgraph->nodes[i + 2], cgraph->nodes[i + 4]));
            return 4;
        }
    }
    if (hc_fuse && node->op == GGML_OP_UNARY && i + 4 < cgraph->n_nodes) {
        // the same with merged hc_down_inject weights, the scale is further up: SILU -> MUL_MAT(hc_up) -> RESHAPE -> HC_PRE
        static const enum ggml_op hcm_ops[4] = { GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
        ggml_tensor ** n = cgraph->nodes + i;
        const int hcm_outs[1] = { i + 3 };
        if (n[3]->op == GGML_OP_DSV4_HC_PRE && ggml_can_fuse_subgraph(cgraph, i, 4, hcm_ops, hcm_outs, 1) && n[2]->src[0] == n[1] &&
                n[3]->src[1] == n[2] && !ggml_cuda_repack_mul_mat_should_fire(n[1]->src[0]) &&
                ggml_cuda_hc_up_mix1_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, nullptr, n[0], n[1], n[3])) {
            ggml_cuda_hc_up_mix1(*cuda_ctx, nullptr, n[0], n[1], n[3], ggml_cuda_hc_mix_q8_produce(*cuda_ctx, cgraph, i + 3, n[1], n[3]));
            return 3;
        }
        // and the exit: SIGMOID -> SCALE -> HC_POST -> RMS_NORM -> MUL
        static const enum ggml_op hcs_ops[5] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int hcs_outs[2] = { i + 2, i + 4 };
        if (n[2]->op == GGML_OP_DSV4_HC_POST && ggml_can_fuse_subgraph(cgraph, i, 5, hcs_ops, hcs_outs, 2) && n[1]->src[0] == n[0] &&
                n[2]->src[2] == n[1] && ggml_get_unary_op(n[0]) == GGML_UNARY_OP_SIGMOID && ggml_get_op_params_f32(n[1], 1) == 0.0f &&
                ggml_cuda_hc_post_norm_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, n[0]->src[0], n[2], n[3], n[4])) {
            ggml_cuda_hc_post_norm(*cuda_ctx, nullptr, n[0]->src[0], n[1], n[2], n[3], n[4], ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, i + 4, n[4]));
            return 4;
        }
    }
    static const bool moe_dec8 = ggml_cuda_env_flag("GGML_CUDA_MOE_DEC8");
    if (moe_dec8 && node->op == GGML_OP_MUL_MAT_ID) {
        const int skip = ggml_cuda_try_moe_dec8(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }
    static const bool moe_she = ggml_cuda_env_flag("GGML_CUDA_MOE_SHE");
    if (moe_she && node->op == GGML_OP_MUL_MAT_ID) {
        const int skip = ggml_cuda_try_moe_she(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }
    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_gdn_conv_dec_match m;
        if (ggml_cuda_gdn_conv_dec_find(cgraph, i, m) && ggml_cuda_gdn_conv_dec_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, m)) {
            ggml_cuda_gdn_conv_dec(*cuda_ctx, m);
            return m.last - i;
        }
    }
    // decode: hc_down and hc_inject back to back (LLAMA_QWEN4_HC_EARLY=1), alone or behind the HC_POST of the previous sublayer
    if (hc_fuse && node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
            !ggml_cuda_repack_mul_mat_should_fire(node->src[0]) &&
            ggml_cuda_hc_down_inject_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, cgraph->nodes[i + 1])) {
        ggml_cuda_hc_down_inject(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }
    if (hc_fuse && node->op == GGML_OP_SCALE && i + 8 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_DSV4_HC_POST) {
        static const enum ggml_op hce_ops[9] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL,
            GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
        ggml_tensor ** n = cgraph->nodes + i;
        const int hce_outs[5] = { i + 3, i + 5, i + 6, i + 7, i + 8 };
        if (ggml_can_fuse_subgraph(cgraph, i, 9, hce_ops, hce_outs, 5) && n[1]->src[0] == n[0] && n[2]->src[0] == n[1] && n[3]->src[2] == n[2] &&
                ggml_get_unary_op(n[1]) == GGML_UNARY_OP_SIGMOID && ggml_get_op_params_f32(n[0], 1) == 0.0f && ggml_get_op_params_f32(n[2], 1) == 0.0f &&
                n[6]->src[0] == n[5] && n[7]->src[1] == n[6] && !ggml_cuda_repack_mul_mat_should_fire(n[7]->src[0]) &&
                ggml_cuda_hc_post_entry_supported(n[0]->src[0], n[3], n[4], n[5]) &&
                ggml_cuda_hc_down_inject_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, n[7], n[8])) {
            ggml_cuda_hc_post_entry(*cuda_ctx, n[0], n[2], n[3], n[4], n[5], n[7], n[8]);
            return 8;
        }
        const int hcp_outs[2] = { i + 3, i + 5 };
        if (ggml_can_fuse_subgraph(cgraph, i, 6, hce_ops, hcp_outs, 2) && n[1]->src[0] == n[0] && n[2]->src[0] == n[1] && n[3]->src[2] == n[2] &&
                ggml_get_unary_op(n[1]) == GGML_UNARY_OP_SIGMOID && ggml_get_op_params_f32(n[0], 1) == 0.0f && ggml_get_op_params_f32(n[2], 1) == 0.0f &&
                ggml_cuda_hc_post_norm_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, n[0]->src[0], n[3], n[4], n[5])) {
            ggml_cuda_hc_post_norm(*cuda_ctx, n[0], n[0]->src[0], n[2], n[3], n[4], n[5], ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, i + 5, n[5]));
            return 5;
        }
    }
    if (hc_fuse && node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_PRE) {
        // prefill: MUL_MAT(hc_up) -> RESHAPE -> HC_PRE. Slower than the separate nodes with 256 low-rank values.
        static const enum ggml_op hcn_ops[3] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
        const int hcn_outs[1] = { i + 2 };
        if (node->src[0]->ne[0] >= 320 && ggml_can_fuse_subgraph(cgraph, i, 3, hcn_ops, hcn_outs, 1) && cgraph->nodes[i + 1]->src[0] == node &&
                cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i + 1] && !ggml_cuda_repack_mul_mat_should_fire(node->src[0]) &&
                ggml_cuda_gcn_hc_up_mix_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, cgraph->nodes[i + 2])) {
            ggml_cuda_gcn_hc_up_mix(*cuda_ctx, node, cgraph->nodes[i + 2]);
            return 2;
        }
    }
    // GDN recurrent-state gather elimination (CV gdn_state_rows port): the decode GDN reads its state row from
    // the cache directly via the GET_ROWS ids; the gather node is skipped. Gate GGML_CUDA_GDN_STATE_ROWS_OK, default ON (=0 disables).
    if (node->op == GGML_OP_GET_ROWS && ggml_cuda_defer_gdn_state_rows(cuda_ctx, cgraph, i)) {
        return 1;
    }
    // decode attention q/k chain: q/k norm + rope + k/v cache rows in one kernel (CV attn_qk_fused port).
    // Gate GGML_CUDA_ATTN_QK_FUSED, default ON (=0 disables).
    if (node->op == GGML_OP_RMS_NORM && node->ne[0] == 256) {
        const int n = ggml_cuda_attn_qk_fused(*cuda_ctx, cgraph, i, ggml_cuda_compute_forward);
        if (n > 0) {
            return n;
        }
    }
    // GDN decode gate chain (CV hc-dec.cu port): MUL_MAT(alpha) -> RESHAPE -> ADD -> SOFTPLUS -> MUL -> RESHAPE and
    // MUL_MAT(beta) -> RESHAPE -> SIGMOID in one kernel. Env gate GGML_CUDA_GDN_AB_DEC, default OFF (CV default ON).
    if (node->op == GGML_OP_MUL_MAT && i + 8 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_UNARY &&
            cgraph->nodes[i + 8]->op == GGML_OP_UNARY) {
        static const enum ggml_op ab_ops[9] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
                                                GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY };
        const int ab_outs[2] = { i + 5, i + 8 };
        if (ggml_can_fuse_subgraph(cgraph, i, 9, ab_ops, ab_outs, 2) &&
                ggml_cuda_gdn_ab_dec_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, cgraph->nodes[i + 2],
                    cgraph->nodes[i + 3], cgraph->nodes[i + 4], cgraph->nodes[i + 6], cgraph->nodes[i + 8])) {
            static const bool s_ab_witness = [] { fprintf(stderr, "[gdn-ab-dec] gate-chain fusion ACTIVE\n"); return true; }();
            (void) s_ab_witness;
            ggml_cuda_gdn_ab_dec(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[i + 6], cgraph->nodes[i + 4], cgraph->nodes[i + 8]);
            return 8;
        }
    }

    // Shared-expert gate tail (CV hc-dec.cu port): MUL_MAT(1-row gate) -> SIGMOID -> MUL(shexp) -> ADD(moe) in one
    // kernel. Env gate GGML_CUDA_SHE_FUSE, default ON since adoption (set =0 to disable).
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes && node->src[0]->ne[1] == 1 &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i + 2]->op == GGML_OP_MUL && cgraph->nodes[i + 3]->op == GGML_OP_ADD) {
        static const enum ggml_op she_ops[4] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const int she_outs[1] = { i + 3 };
        if (ggml_can_fuse_subgraph(cgraph, i, 4, she_ops, she_outs, 1) &&
                ggml_cuda_shexp_gate_add_supported(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3])) {
            static const bool s_she_witness = [] { fprintf(stderr, "[she-fuse] shared-expert gate-tail fusion ACTIVE\n"); return true; }();
            (void) s_she_witness;
            ggml_cuda_shexp_gate_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
            return 3;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL && ggml_cuda_moe_weighted_reduction_enabled()) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
        // ring mode: gdn -> cont -> set_rows snapshot scatter, fused into the kernel (env-gated)
        const int nodes_to_skip_scatter = ggml_cuda_try_gdn_cache_scatter(cgraph, i, fused_state_cpy);
        if (nodes_to_skip_scatter > 0) {
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip_scatter;
        }
        // dflash width-8 staging fusion: colthread regime, standalone scatter after the GDN kernel
        ggml_cuda_gdn_state_scatter_args state_scatter_args{};
        const int nodes_to_skip_state = ggml_cuda_try_gdn_state_scatter(cgraph, i, state_scatter_args);
        if (nodes_to_skip_state > 0) {
            ggml_cuda_op_gated_delta_net(*cuda_ctx, node);
            ggml_cuda_gdn_state_scatter(*cuda_ctx, state_scatter_args);
            return nodes_to_skip_state;
        }
    }

    // ring mode: concat -> [view -> cont -> set_rows] x n_written conv-state scatter, replaced by
    // one kernel after the normal concat (env-gated, default ON; =0 disables)
    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_gdn_conv_scatter_args conv_scatter_args{};
        const int nodes_to_skip_conv = ggml_cuda_try_gdn_conv_scatter(cgraph, i, conv_scatter_args);
        if (nodes_to_skip_conv > 0) {
            ggml_cuda_op_concat(*cuda_ctx, node);
            ggml_cuda_gdn_conv_scatter(*cuda_ctx, conv_scatter_args);
            return nodes_to_skip_conv;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // router MUL_MAT -> expert selection (softmax gating, no bias) in one launch for one token: GGML_CUDA_ROUTER_TOPK=1
    static const bool router_topk = ggml_cuda_env_flag("GGML_CUDA_ROUTER_TOPK");
    if (router_topk && node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SOFT_MAX &&
            cgraph->nodes[i + 1]->src[0] == node && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        ggml_cuda_fork_topk_match m;
        const int n = ggml_cuda_fork_topk_group(cgraph, i + 1, m);
        const bool plain = n > 0 && m.logits == node && m.bias == nullptr && !m.args.sigmoid && !m.args.sqrt_softplus &&
            !m.args.delayed_softmax && (m.clamp == nullptr || m.clamp->op == GGML_OP_CLAMP);
        bool alone = plain;
        for (int q = i + 1 + n; alone && q < cgraph->n_nodes; ++q) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[q]->src[s] == node || cgraph->nodes[q]->view_src == node) {
                    alone = false;
                }
            }
        }
        if (alone) {
            const float clamp_val = m.clamp ? ggml_get_op_params_f32(m.clamp, 0) : -INFINITY;
            const float scale_val = m.scale ? ggml_get_op_params_f32(m.scale, 0) : 1.0f;
            if (ggml_cuda_gcn_f32_mv_topk(*cuda_ctx, node->src[0], node->src[1], node, m.weights, m.ids, clamp_val, scale_val,
                                          m.clamp != nullptr)) {
                return n;
            }
        }
    }
    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_fork_topk_match m;
        const int n = ggml_cuda_fork_topk_group(cgraph, i, m);
        if (n > 0) {
            ggml_cuda_op_topk_moe(*cuda_ctx, m.logits, m.weights, m.ids, m.clamp, m.scale, m.bias, m.args);
            return n - 1;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // decode sublayer prologue: ADD (residual) -> RMS_NORM -> MUL (weight), with the q8_1 copy of the result for the
    // next quantized mat-vec, in one launch (GGML_CUDA_ADD_NORM_Q8=1, default off). The residual sum stays an output.
    // Qwen3.8-27B TP2: rocprof shows -1 ms of work per token per card, but unprofiled decode is unchanged (50.2 vs 50.0
    // Q4_0, 37.1 vs 37.2 Q8_0): under graph replay the three small kernels cost about what this one-block kernel does.
    // GGML_CUDA_ADD_NORM_Q8_DEBUG=1 names the nodes after a prologue whose q8_1 copy found no consumer.
    static const bool add_norm_q8 = [] { const char * e = getenv("GGML_CUDA_ADD_NORM_Q8"); return e != nullptr && atoi(e) != 0; }();
    if (add_norm_q8 && node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
        static const enum ggml_op anq_ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int anq_outs[2] = { i, i + 2 };
        ggml_tensor * norm = cgraph->nodes[i + 1], * mul = cgraph->nodes[i + 2];
        if (ggml_can_fuse_subgraph(cgraph, i, 3, anq_ops, anq_outs, 2) && GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                ggml_cuda_add_norm_q8_supported(node, norm, mul)) {
            void * q8 = ggml_cuda_q8_1_produce_impl(*cuda_ctx, cgraph, i + 2, mul, /*repacked =*/ true);
            static const bool anq_dbg = getenv("GGML_CUDA_ADD_NORM_Q8_DEBUG") != nullptr;
            static int anq_n = 0;
            if (anq_dbg && !q8 && anq_n++ < 8) {
                // the nodes the q8_1 producer searched, to see why no consumer took the copy
                fprintf(stderr, "[anq] no q8 consumer after '%s':", mul->name);
                for (int j = i + 3; j < cgraph->n_nodes && j <= i + 10; ++j) {
                    const ggml_tensor * t = cgraph->nodes[j];
                    fprintf(stderr, " %s(%s%s%s)", ggml_op_desc(t), t->src[0] ? ggml_type_name(t->src[0]->type) : "-",
                            t->src[1] && t->src[1]->op != GGML_OP_NONE ? "," : "", t->src[1] ? ggml_op_desc(t->src[1]) : "");
                }
                fprintf(stderr, "\n");
            }
            ggml_cuda_add_norm_q8(*cuda_ctx, node, norm, mul, q8);
            return 2;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            // Repacked weights: fuse the up/gate dot products in the MMV kernel
            // (both lanes share the same quantized input, and for MoE the same
            // expert lookup). Every width the narrow mat-vec serves, dense and
            // MoE: prefill falls through to the repacked GEMM. Without this the
            // repacked path runs up, gate and the GLU as three launches where
            // the canonical path runs one, which is the whole of its decode
            // deficit - and a speculative verify step is 2 to 4 tokens wide, so
            // fusing only at one token never fired under MTP at all.
            // The dense fusion admits Q8_0 and MXFP4, the MoE fusion admits every repacked type.
            const bool fusion_types_ok = ids == nullptr
                ? ggml_cuda_repack_mmv_fusion_supported(src0) && ggml_cuda_repack_mmv_fusion_supported(gate->src[0])
                : ggml_cuda_repack_mmv_id_fusion_supported(src0) && ggml_cuda_repack_mmv_id_fusion_supported(gate->src[0]);
            // dense at 2-4 columns (MTP verify): the LDS-staged fused mat-vec, when the shape takes it
            const bool dense_nc = ids == nullptr && glu->ne[1] >= 2 && glu->ne[1] <= 4 &&
                ggml_cuda_repack_fused_nc_ok(src0, src1, glu) && ggml_cuda_repack_fused_nc_ok(gate->src[0], src1, glu);
            if (ggml_cuda_repack_mul_mat_should_fire(src0) &&
                ggml_cuda_repack_mul_mat_should_fire(gate->src[0]) &&
                !ggml_cuda_w4a4_draft_active(*cuda_ctx, src0) &&
                fusion_types_ok &&
                ggml_cuda_repack_fusion_glu_ok(glu) &&
                (dense_nc || ggml_cuda_repack_mmv_fusion_width_ok(
                    ids == nullptr ? glu->ne[1] : glu->ne[2], ids != nullptr, src0->type))) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);

                if (dense_nc) {
                    ggml_cuda_mul_mat_vec_repacked_fused_nc(*cuda_ctx, src0, src1, glu, &fusion_data);
                } else if (ids == nullptr) {
                    ggml_cuda_mul_mat_vec_repacked_fused(*cuda_ctx, src0, src1, glu, &fusion_data);
                } else {
                    // Activation witness for the K-quant expert fusion, once per type per process.
                    // Lane worker threads reach this under parallel meta dispatch, so the once flag is an atomic exchange.
                    static std::atomic<bool> witnessed[GGML_TYPE_COUNT];
                    // A relaxed load guards the exchange so the steady state is a read, not a cache-line ownership transfer per call.
                    if (src0->type < GGML_TYPE_COUNT && !witnessed[src0->type].load(std::memory_order_relaxed)
                            && !witnessed[src0->type].exchange(true, std::memory_order_acq_rel)) {
                        GGML_LOG_WARN("[repack-moe-fusion] type=%s cols=%d fused up/gate mat-vec engaged\n",
                                      ggml_type_name(src0->type), (int) glu->ne[2]);
                    }
                    static const bool fusion_stats = getenv("GGML_CUDA_REPACK_MOE_FUSION_STATS") != nullptr
                                                  && atoi(getenv("GGML_CUDA_REPACK_MOE_FUSION_STATS")) != 0;
                    if (fusion_stats) {
                        ggml_cuda_repack_moe_fusion_count(src0->type, (int) glu->ne[2]);
                    }
                    ggml_cuda_mul_mat_id_vec_repacked_fused(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                }
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            // CV moe-vec port: gate/up + SwiGLU in one row-lane pass (env-gated, default
            // OFF). Defer to the repack path: moe-vec reads canonical layouts only, so
            // neither expert tensor may be repack-claimed. Decode-shaped only (see
            // ggml_cuda_moe_rowlane_decode_shape): prefill falls through to the grouped tier.
            if (ggml_cuda_moe_vec_gate_on() &&
                ggml_cuda_moe_rowlane_decode_shape(gate->src[1]) &&
                !ggml_cuda_repack_mul_mat_should_fire(gate->src[0]) &&
                !ggml_cuda_repack_mul_mat_should_fire(up->src[0]) &&
                ggml_cuda_moe_vec_pair_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, gate, up, glu)) {
                static const bool pair_trace = [] { const char * e = getenv("GGML_CUDA_GCN_KQ_MOE_TRACE"); return e && atoi(e) != 0; }();
                static std::atomic<int> pair_hits{0};
                if (pair_trace && pair_hits.fetch_add(1, std::memory_order_relaxed) < 12) {
                    fprintf(stderr, "[MOE-VEC-PAIR] row-lane fused gate/up+GLU: type=%s K=%lld experts=%lld tokens=%lld\n",
                            ggml_type_name(gate->src[0]->type), (long long) gate->src[0]->ne[0],
                            (long long) gate->src[0]->ne[2], (long long) gate->src[1]->ne[2]);
                }
                ggml_cuda_moe_vec_pair(*cuda_ctx, gate, up, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            // CV-port prefill fusion (2026-10-24): MoE gate/up + SwiGLU(-clamp) on the expert-grouped GCN
            // v4 GEMM: one preparation (ids helper + src1 quantize + tile map) for both projections, the
            // up launch applies the GLU in its epilogue. Consumes 3 nodes. GGML_CUDA_MOE_FUSE=1 (default off).
            static const bool moe_fuse = [] { const char * e = getenv("GGML_CUDA_MOE_FUSE"); return e && atoi(e) != 0; }();
            if (moe_fuse) {
                const int cc_f = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool glu_ok = glu->op == GGML_OP_GLU && ggml_get_op_params_i32(glu, 1) == 0 &&
                    (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU || ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP);
                // The repack path owns K-quant expert tensors when enabled and has its own fused
                // epilogue; the gcn_kq_moe fusion must not consume repacked-layout bytes.
                const bool repack_owned = ggml_cuda_repack_mul_mat_should_fire(gate->src[0]) ||
                                          ggml_cuda_repack_mul_mat_should_fire(up->src[0]);
                if (!repack_owned && glu_ok && gate->op == GGML_OP_MUL_MAT_ID && up->op == GGML_OP_MUL_MAT_ID &&
                        glu->src[0] == gate && glu->src[1] == up && gate->src[1] == up->src[1] &&
                        gate->src[2] == up->src[2] && ggml_are_same_shape(gate->src[0], up->src[0]) &&
                        ggml_are_same_shape(gate, glu) && ggml_is_contiguous(glu) &&
                        ggml_cuda_gcn_kq_moe_supported(cc_f, gate->src[0], gate->src[1], gate->src[2], glu) &&
                        ggml_cuda_gcn_kq_moe_supported(cc_f, up->src[0], up->src[1], up->src[2], glu)) {
                    const float limit = ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP ?
                        ggml_get_op_params_f32(glu, 3) : INFINITY;
                    static std::atomic<int> moe_fuse_hits{0};
                    const int hits = moe_fuse_hits.fetch_add(1, std::memory_order_relaxed);
                    if (hits < 4) {
                        fprintf(stderr, "[MOE-FUSE] gate/up+GLU fused: type=%s K=%lld M=%lld experts=%lld tokens=%lld\n",
                                ggml_type_name(gate->src[0]->type), (long long) gate->src[0]->ne[0],
                                (long long) gate->src[0]->ne[1], (long long) gate->src[0]->ne[2],
                                (long long) gate->src[1]->ne[2]);
                    }
                    ggml_cuda_gcn_kq_moe(*cuda_ctx, gate->src[0], gate->src[1], gate->src[2], glu, up->src[0], limit);
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // Repacked weights: fold up + x_bias into the MMV kernel (bias-only fused
        // path, no gate lane). Dense single-token only; MoE (ids) and prefill
        // (ne[1] > 1) fall through to the repacked GEMM. The same-shape guard
        // above guarantees the bias matches the mm output layout the host expects.
        if (ggml_cuda_repack_mmv_fusion_supported(src0) &&
            ggml_cuda_repack_mmv_fusion_width_ok(mm_node->ne[1], false, src0->type) &&
            !ggml_cuda_w4a4_draft_active(*cuda_ctx, src0) &&
            ids == nullptr && mm_node->ne[1] == 1) {
            ggml_cuda_mul_mat_vec_repacked_fused(*cuda_ctx, src0, src1, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // The DeepSeek-V4 hyper-connection gates: sigmoid(x * s + b) * scale + bias, four elementwise launches per gate, four gates per layer.
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_mul_add_sigmoid_scale(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    return 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, bool use_cuda_graph, bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;
    // first node to evaluate, moved back to a chunk start when a chunk executable does not fit
    int first_node = 0;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    int               chunk_beg  = 0;
    size_t            n_chunks   = 0;

    // A chunk executable did not fit: the chunks before it already ran, so stop capturing,
    // drop every executable and evaluate the rest of the graph directly from that chunk's first node.
    const auto abandon_capture = [&]() {
        GGML_LOG_WARN("%s: device %d graph executable did not fit, using direct execution for this graph\n",
                __func__, cuda_ctx->device);
        for (cudaGraphExec_t instance : graph->instances) {
            if (instance != nullptr) {
                CUDA_CHECK(cudaGraphExecDestroy(instance));
            }
        }
        graph->instances.clear();
        graph->kernel_funcs.clear();
        graph->disable_due_to_memory = true;
        // the abandoned chunk's kernels did not run, drop the activation-cache entries they prepared
        cuda_ctx->q8_1_cache_reset();
        use_cuda_graph             = false;
        cuda_graph_update_required = false;
        first_node                 = chunk_beg;
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    };
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = first_node; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active) {
                    if (!ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++)) {
                        abandon_capture();
                        i = chunk_beg - 1;
                        continue;
                    }
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                    chunk_beg = i;
                }
#endif // USE_CUDA_GRAPH

        static const bool op_t_on = [] { const char * e = getenv("GGML_CUDA_OP_TIMING"); return e && atoi(e) != 0; }();
        const int64_t op_t0 = op_t_on ? ggml_time_us() : 0;
        struct op_t_guard {
            const ggml_tensor * node; int64_t t0; const bool on;
            ~op_t_guard() {
                if (on) {
                    static std::map<int, std::pair<int64_t,int64_t>> acc;
                    static int calls = 0;
                    acc[node->op].first += ggml_time_us() - t0;
                    acc[node->op].second++;
                    if (++calls % 4200 == 0) {
                        fprintf(stderr, "cuda op timing (us per op-type window):\n");
                        for (auto & kv : acc) if (kv.second.second) {
                            fprintf(stderr, "  %-24s %10lld us / %7lld = %.3f us\n",
                                ggml_op_name((enum ggml_op)kv.first), (long long)kv.second.first,
                                (long long)kv.second.second, (double)kv.second.first/kv.second.second);
                        }
                        for (auto & kv : acc) { kv.second = {}; }
                    }
                }
            }
        };
        op_t_guard op_t_guard{ node, op_t0, op_t_on };

                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                int nodes_to_skip = 0;
                if (!ggml_cuda_fusion_disabled()) {
                    const char * fuse_site = "fork";
                    if (ggml_cuda_fusion_site_enabled("fork", node->op)) {
                        nodes_to_skip = ggml_cuda_try_fuse_fork(cuda_ctx, cgraph, i);
                    }
                    if (nodes_to_skip == 0 && ggml_cuda_fusion_site_enabled("main", node->op)) {
                        fuse_site     = "main";
                        nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                    }
                    if (nodes_to_skip != 0) {
                        ggml_cuda_fusion_site_trace(fuse_site, cgraph, i, nodes_to_skip);
                    }
                }

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                // GGML_CUDA_NAN_CHECK=1 (debug, with GGML_CUDA_DISABLE_GRAPHS=1 and GGML_CUDA_DISABLE_FUSION=1): log the first
                // F32 node per device whose output holds a NaN (masked -inf is legitimate), with its sources' types and shapes
                {
                    static const bool nan_check = getenv("GGML_CUDA_NAN_CHECK") != nullptr;
                    static bool nan_seen[GGML_CUDA_MAX_DEVICES] = {};
                    if (nan_check && !nan_seen[cuda_ctx->device] && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
                        std::vector<float> h(ggml_nelements(node));
                        CUDA_CHECK(cudaMemcpyAsync(h.data(), node->data, ggml_nbytes(node), cudaMemcpyDeviceToHost, cuda_ctx->stream()));
                        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                        for (size_t k = 0; k < h.size(); ++k) {
                            if (std::isnan(h[k])) {
                                nan_seen[cuda_ctx->device] = true;
                                GGML_LOG_ERROR("NAN_CHECK dev %d: node %d '%s' op %s ne [%lld,%lld,%lld,%lld] first bad index %zu\n", cuda_ctx->device, i,
                                    node->name, ggml_op_desc(node), (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2],
                                    (long long) node->ne[3], k);
                                for (int j = 0; j < GGML_MAX_SRC && node->src[j]; ++j) {
                                    const ggml_tensor * s = node->src[j];
                                    float amax = -1.0f;
                                    if (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && s->data) {
                                        std::vector<float> hs(ggml_nelements(s));
                                        CUDA_CHECK(cudaMemcpy(hs.data(), s->data, ggml_nbytes(s), cudaMemcpyDeviceToHost));
                                        amax = 0.0f;
                                        for (float v : hs) {
                                            amax = std::isnan(v) || fabsf(v) > amax ? fabsf(v) : amax;
                                        }
                                    }
                                    GGML_LOG_ERROR("NAN_CHECK   src%d '%s' %s op %s ne [%lld,%lld,%lld,%lld] max|x| %g\n", j, s->name, ggml_type_name(s->type),
                                        ggml_op_desc(s), (long long) s->ne[0], (long long) s->ne[1], (long long) s->ne[2], (long long) s->ne[3], amax);
                                }
                                const ggml_tensor * w = node->src[0];
                                if (w && w->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(w)) {
                                    // the weight as the card holds it: non-finite scales point at the upload, finite ones at the kernel
                                    std::vector<block_q8_0> wb(ggml_nbytes(w)/sizeof(block_q8_0));
                                    CUDA_CHECK(cudaMemcpy(wb.data(), w->data, ggml_nbytes(w), cudaMemcpyDeviceToHost));
                                    const int64_t nbr = w->ne[0]/QK8_0;
                                    int64_t nbad = 0, first = -1;
                                    for (size_t q = 0; q < wb.size(); ++q) {
                                        if (!std::isfinite(__half2float(wb[q].d))) {
                                            nbad++;
                                            first = first < 0 ? (int64_t) q : first;
                                        }
                                    }
                                    GGML_LOG_ERROR("NAN_CHECK   src0 on device: %lld non-finite scales of %zu, first at row %lld; buffer %s\n", (long long) nbad,
                                        wb.size(), (long long) (first < 0 ? -1 : first/nbr), w->buffer ? ggml_backend_buffer_name(w->buffer) : "?");
                                }
                                break;
                            }
                        }
                    }
                }

                // GGML_CUDA_OP_SYNC=1: synchronize after every op so an
                // asynchronously-detected fault is attributed to the node that
                // caused it. Only the graph exec loop pays - unlike
                // AMD_SERIALIZE_KERNEL this leaves the model load fast.
                {
                    static const bool op_sync = getenv("GGML_CUDA_OP_SYNC") != nullptr;
                    if (op_sync) {
                        const cudaError_t err = cudaStreamSynchronize(cuda_ctx->stream());
                        if (err != cudaSuccess) {
                            GGML_LOG_ERROR("op-sync fault at node %s (%s) src0=%s [%ld,%ld,%ld,%ld]: %s\n",
                                    node->name, ggml_op_name(node->op),
                                    node->src[0] ? node->src[0]->name : "-",
                                    node->ne[0], node->ne[1], node->ne[2], node->ne[3],
                                    cudaGetErrorString(err));
                        }
                        CUDA_CHECK(err);
                    }
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (!ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++)) {
                // the last chunk did not run, evaluate it directly on the next pass
                abandon_capture();
                continue;
            }

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// Set while an OUTER capture (a whole-token graph) is recording this stream.
// The per-subgraph graph path must not run then: nested capture is illegal, and
// the outer graph already captures every kernel the direct path emits.
#if defined(GGML_USE_HIP)
#define AR_CAPTURE_MODE_TL hipStreamCaptureModeThreadLocal
#else
#define AR_CAPTURE_MODE_TL cudaStreamCaptureModeThreadLocal
#endif

static thread_local bool g_cuda_outer_capture = false;

// GGML_CUDA_GRAPH_STATS=1 (debug): per device, how often a cgraph ran as a captured graph replay,
// was (re)captured, ran directly (warm-up, incompatible or disabled), plus warmup resets and unstable-disables.
struct ggml_cuda_graph_stats {
    bool on = getenv("GGML_CUDA_GRAPH_STATS") != nullptr && atoi(getenv("GGML_CUDA_GRAPH_STATS")) != 0;
    std::atomic<int64_t> replay[GGML_CUDA_MAX_DEVICES] = {}, capture[GGML_CUDA_MAX_DEVICES] = {},
        direct[GGML_CUDA_MAX_DEVICES] = {}, reset[GGML_CUDA_MAX_DEVICES] = {}, incompat[GGML_CUDA_MAX_DEVICES] = {},
        unstable[GGML_CUDA_MAX_DEVICES] = {}, owner_off[GGML_CUDA_MAX_DEVICES] = {}, outer[GGML_CUDA_MAX_DEVICES] = {};
    ~ggml_cuda_graph_stats() {
        if (!on) {
            return;
        }
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (replay[d] + capture[d] + direct[d] > 0) {
                fprintf(stderr, "graph_stats dev %d: replay %lld capture %lld direct %lld (incompat %lld) resets %lld unstable_off %lld owner_off %lld outer %lld\n", d,
                    (long long) replay[d], (long long) capture[d], (long long) direct[d], (long long) incompat[d],
                    (long long) reset[d], (long long) unstable[d], (long long) owner_off[d], (long long) outer[d]);
            }
        }
    }
};
static ggml_cuda_graph_stats g_graph_stats;

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    {
        // The repack upload scratch lives only between model load and the first
        // compute; once released this is a single pointer test.
        ggml_backend_cuda_context * ctx0 = (ggml_backend_cuda_context *) backend->context;
        // crashfix-2ac3590102: skip the release while an OUTER token capture
        // (whole-token graph, ThreadLocal mode - ggml_backend_cuda_token_capture_begin)
        // is recording on this thread. The review-20261207 S6 barrier inside
        // ggml_cuda_repack_async_release issues blocking cudaEventSynchronize /
        // cudaStreamSynchronize, which are illegal during capture: the first
        // --spec-type draft-mtp completion aborted with "ROCm error: operation
        // not permitted when stream is capturing" (q8_repack/buffer.cu:651
        // hipStreamSynchronize(s_upl_stream[device])) from a nested subgraph
        // graph_compute under the fast-draft token capture. Skipping is safe
        // and preserves the S6 guarantee: staged uploads are load-time only,
        // the first (uncaptured, warmup-first) compute already drained them
        // and freed the scratch, and no free can run while the call is
        // skipped. The barrier itself is unchanged - still explicit, still
        // drains the stage events and syncs the upload stream before the
        // early return, at every uncaptured compute.
        if (!g_cuda_outer_capture) {
            ggml_cuda_repack_async_release(ctx0->device);
        }
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    cuda_ctx->cgraph_flags = ggml_cgraph_get_flags(cgraph);

    ggml_cuda_set_device(cuda_ctx->device);

    // entries are only valid within one graph evaluation
    cuda_ctx->q8_1_cache_reset();
    cuda_ctx->gdn_state_rows.clear();

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

    // GGML_DFLASH_PROF=1: one line per graph_compute call per device. TP lanes interleave
    // on this function, so the call counter is PER DEVICE (group per device when reading:
    // interleaved lanes offset each other by one call). mode: replay | capture | outer |
    // owner-off | direct. ne11: ne[1] of the first mul_mat src1 == token width of this
    // forward (the verify width on spec-decode steps). Timers live behind the static
    // getenv check: unset env costs one branch and changes no behavior.
    static const bool dprof = [] () { const char * e = getenv("GGML_DFLASH_PROF"); return e != nullptr && atoi(e) != 0; }();
    const int64_t dprof_t0 = dprof ? ggml_time_us() : 0;

    // GGML_GRAPH_DIAG=1 (debug): one line per graph_compute call with the decision
    // and the reason it was taken (owner-off / outer / incompat / warmup-first /
    // warmup-change / reset / unstable-disable / capture / replay / mem-fit / gpu-arch).
    // Default off: one cached bool and a branch, no behavior change.
    static const bool g_graph_diag = [] () { const char * e = getenv("GGML_GRAPH_DIAG"); return e != nullptr && atoi(e) != 0; }();
    const char * diag_reason = nullptr;
    int diag_resets = -1, diag_checks = -1;
#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (g_graph_stats.on) {
        if (g_cuda_outer_capture) { g_graph_stats.outer[cuda_ctx->device]++; }
        else if (cuda_ctx->graphs_owner_disabled) { g_graph_stats.owner_off[cuda_ctx->device]++; }
    }
    if (g_graph_diag) {
        diag_resets = graph->n_prop_resets;
        diag_checks = graph->n_prop_checks;
        if (g_cuda_outer_capture) { diag_reason = "outer"; }
        else if (cuda_ctx->graphs_owner_disabled) { diag_reason = "owner-off"; }
        else if (!graph->is_enabled()) {
            diag_reason = graph->unstable_disabled ? "unstable" :
                (graph->disable_due_to_memory ? "mem-fit" : "gpu-arch");
        }
    }
    if (graph->is_enabled() && !g_cuda_outer_capture && !cuda_ctx->graphs_owner_disabled) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (!graph_compatible) {
            if (g_graph_stats.on) { g_graph_stats.incompat[cuda_ctx->device]++; }
            if (g_graph_diag) { diag_reason = "incompat"; }
        }
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            graph->n_prop_checks++;
            if (properties_changed) {
                graph->n_prop_resets++;
                if (g_graph_stats.on) { g_graph_stats.reset[cuda_ctx->device]++; }
                if (graph->n_prop_resets >= 4 && graph->n_prop_resets * 10 > graph->n_prop_checks) {
                    graph->unstable_disabled = true;
                    if (g_graph_stats.on) { g_graph_stats.unstable[cuda_ctx->device]++; }
                    if (dprof) { fprintf(stderr, "[DFLASH-PROF] cuda-graph-unstable dev=%d key=%p resets=%d checks=%d\n", cuda_ctx->device, (void *) graph_key, graph->n_prop_resets, graph->n_prop_checks); }
                    GGML_LOG_DEBUG("%s: disabling CUDA graph for unstable entry (%d resets / %d checks)\n",
                        __func__, graph->n_prop_resets, graph->n_prop_checks);
                }
                if (g_graph_diag) {
                    diag_reason = graph->unstable_disabled ? "unstable-disable" :
                        (graph->warmup_complete ? "reset" :
                         (graph->n_prop_checks == 1 ? "warmup-first" : "warmup-change"));
                }
            }

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (g_graph_diag) {
        int64_t diag_ne11 = -1;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->src[1]) {
                diag_ne11 = cgraph->nodes[i]->src[1]->ne[1];
                break;
            }
        }
        if (!diag_reason) {
            diag_reason = use_cuda_graph ? (cuda_graph_update_required ? "capture" : "replay") : "direct-other";
        }
        fprintf(stderr, "[GRAPH-DIAG] dev=%d uid=%llu ne11=%lld nodes=%d mode=%s reason=%s resets=%d checks=%d\n",
            cuda_ctx->device, (unsigned long long) cgraph->uid, (long long) diag_ne11, cgraph->n_nodes,
            use_cuda_graph ? (cuda_graph_update_required ? "capture" : "replay") : "direct",
            diag_reason, diag_resets, diag_checks);
    }
    if (g_graph_stats.on) {
        (use_cuda_graph ? (cuda_graph_update_required ? g_graph_stats.capture : g_graph_stats.replay)
                        : g_graph_stats.direct)[cuda_ctx->device]++;
        // periodic print: legs SIGTERM the server, static destructors never run
        static std::atomic<int64_t> calls{0};
        if ((++calls % 1000) == 0) {
            for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
                if (g_graph_stats.replay[d] + g_graph_stats.capture[d] + g_graph_stats.direct[d] > 0) {
                    fprintf(stderr, "graph_stats dev %d: replay %lld capture %lld direct %lld (incompat %lld) resets %lld unstable_off %lld owner_off %lld outer %lld\n", d,
                        (long long) g_graph_stats.replay[d], (long long) g_graph_stats.capture[d], (long long) g_graph_stats.direct[d],
                        (long long) g_graph_stats.incompat[d], (long long) g_graph_stats.reset[d], (long long) g_graph_stats.unstable[d],
                        (long long) g_graph_stats.owner_off[d], (long long) g_graph_stats.outer[d]);
                }
            }
        }
    }

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    if (dprof) {
        static std::atomic<unsigned long long> dprof_calls[GGML_CUDA_MAX_DEVICES] = {};
        int64_t dprof_ne11 = -1;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->src[1]) {
                dprof_ne11 = cgraph->nodes[i]->src[1]->ne[1];
                break;
            }
        }
        fprintf(stderr, "[DFLASH-PROF] cuda-graph dev=%d call=%llu ne11=%lld mode=%s nodes=%d us=%lld\n",
            cuda_ctx->device,
            (unsigned long long) dprof_calls[cuda_ctx->device].fetch_add(1) + 1,
            (long long) dprof_ne11,
            use_cuda_graph ? (cuda_graph_update_required ? "capture" : "replay")
                           : (g_cuda_outer_capture ? "outer" : (cuda_ctx->graphs_owner_disabled ? "owner-off" : "direct")),
            cgraph->n_nodes, (long long) (ggml_time_us() - dprof_t0));
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// keep the inputs of the MoE weighted reduction and top-k fusions alive up to their last node, so whether they
// fuse does not depend on where the allocator placed them. Shape-only, also used by the meta (tensor parallel) backend.
static void ggml_backend_cuda_fusion_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (ggml_cuda_fusion_disabled()) {
        return;
    }
    // GGML_CUDA_MOE_DEC8: the weighted sum is written while the down projection's inputs are read, which the layout must
    // allow (it falls back to the stock kernels where the output overlaps them: 11 of 40 Qwen4 layers without these deps)
    static const bool moe_dec8 = ggml_cuda_env_flag("GGML_CUDA_MOE_DEC8");
    for (int i = 0; moe_dec8 && i < cgraph->n_nodes; ++i) {
        ggml_tensor * down = cgraph->nodes[i];
        if (down->op != GGML_OP_MUL_MAT_ID || down->src[1]->ne[2] != 1) {
            continue;
        }
        int j = i + 1;
        while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW ||
                cgraph->nodes[j]->op == GGML_OP_PERMUTE || cgraph->nodes[j]->op == GGML_OP_TRANSPOSE || cgraph->nodes[j]->op == GGML_OP_NONE)) {
            ++j;
        }
        ggml_cuda_moe_weighted_reduction_match wr;
        if (j >= cgraph->n_nodes || !ggml_cuda_match_moe_weighted_reduction(cgraph, j, wr, /* for_alloc_deps = */ true) || wr.experts != down) {
            continue;
        }
        for (ggml_tensor * t : { down->src[1], down->src[2], const_cast<ggml_tensor *>(wr.weights) }) {
            for (; t != nullptr; t = t->view_src) {
                params->add_alloc_dep(params->user_data, t, wr.dst);
            }
        }
        i = j + wr.node_count - 1;
    }
    // GGML_CUDA_FA_QSA: the sparse QSA attention reads the TOP_K_MASK inputs (picks, scores, pool cells, tail cells) at the
    // FLASH_ATTN_EXT, which may come several nodes later: keep them alive up to it
    static const bool fa_qsa = ggml_cuda_env_flag("GGML_CUDA_FA_QSA");
    for (int i = 0; fa_qsa && i < cgraph->n_nodes; ++i) {
        ggml_tensor * fa = cgraph->nodes[i];
        ggml_tensor * sel = fa->op == GGML_OP_FLASH_ATTN_EXT ? fa->src[3] : nullptr;
        while (sel != nullptr && (sel->op == GGML_OP_RESHAPE || sel->op == GGML_OP_VIEW) && sel->src[0] != nullptr) {
            sel = sel->src[0];
        }
        if (sel == nullptr || sel->op != GGML_OP_TOP_K_MASK) {
            continue;
        }
        for (int k = 1; k <= 4; ++k) {
            for (ggml_tensor * t = sel->src[k]; t != nullptr; t = t->view_src) {
                params->add_alloc_dep(params->user_data, t, fa);
            }
        }
    }
    // the fused GDN convolution reads the new column while it writes the normalized q and k
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gdn_conv_dec_match m;
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT && ggml_cuda_gdn_conv_dec_find(cgraph, i, m)) {
            ggml_tensor * x = cgraph->nodes[i]->src[1];
            while ((x->op == GGML_OP_TRANSPOSE || x->op == GGML_OP_RESHAPE || x->op == GGML_OP_VIEW) && x->src[0]) {
                x = x->src[0];
            }
            params->add_alloc_dep(params->user_data, x, cgraph->nodes[m.last]);
        }
    }
    static const bool hc_fuse = ggml_cuda_env_flag("GGML_CUDA_HC_FUSE");
    if (hc_fuse) {
        // the fused hyper-connection exit and entry: keep the inputs of HC_POST alive until the next sublayer's down projections are done
        for (int i = 0; i + 8 < cgraph->n_nodes; ++i) {
            ggml_tensor ** n = cgraph->nodes + i;
            if (n[0]->op == GGML_OP_SCALE && n[1]->op == GGML_OP_UNARY && n[2]->op == GGML_OP_SCALE && n[3]->op == GGML_OP_DSV4_HC_POST &&
                    n[4]->op == GGML_OP_RMS_NORM && n[5]->op == GGML_OP_MUL && n[7]->op == GGML_OP_MUL_MAT && n[8]->op == GGML_OP_MUL_MAT) {
                params->add_alloc_dep(params->user_data, n[0]->src[0], n[8]);
                params->add_alloc_dep(params->user_data, n[3]->src[0], n[8]);
                params->add_alloc_dep(params->user_data, n[3]->src[1], n[8]);
            }
            // merged hc_down_inject weights: the exit alone, its gates are a view
            if (n[0]->op == GGML_OP_UNARY && n[1]->op == GGML_OP_SCALE && n[2]->op == GGML_OP_DSV4_HC_POST && n[3]->op == GGML_OP_RMS_NORM &&
                    n[4]->op == GGML_OP_MUL) {
                ggml_tensor * w = n[0]->src[0];
                params->add_alloc_dep(params->user_data, w->view_src ? w->view_src : w, n[4]);
                params->add_alloc_dep(params->user_data, n[2]->src[0], n[4]);
                params->add_alloc_dep(params->user_data, n[2]->src[1], n[4]);
            }
        }
        // the fused hyper-connection entry reads the low-rank row and the streams while it writes the mixed stream
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * pre = cgraph->nodes[i];
            if (pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0 || pre->src[1] == nullptr) {
                continue;
            }
            const ggml_tensor * mm = pre->src[1]->op == GGML_OP_RESHAPE ? pre->src[1]->src[0] : nullptr;
            if (mm == nullptr || mm->op != GGML_OP_MUL_MAT) {
                continue;
            }
            params->add_alloc_dep(params->user_data, pre->src[0], pre);
            for (ggml_tensor * t = mm->src[1]; t != nullptr && (t->op == GGML_OP_UNARY || t->op == GGML_OP_SCALE || t->op == GGML_OP_MUL_MAT); t = t->src[0]) {
                params->add_alloc_dep(params->user_data, t, pre);
                if (t->op == GGML_OP_MUL_MAT) {
                    break;
                }
                if (t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src) {
                    params->add_alloc_dep(params->user_data, t->src[0]->view_src, pre);
                }
            }
        }
    }
    auto add_alloc_deps = [&](size_t start, size_t last_node) {
        if (last_node >= (size_t) cgraph->n_nodes) {
            return;
        }

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_moe_weighted_reduction_enabled() &&
                ggml_cuda_match_moe_weighted_reduction(cgraph, i, match, /* for_alloc_deps = */ true)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(),
                                   { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        ggml_backend_cuda_fusion_alloc_deps(cgraph, params);
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

static ggml_backend_t ggml_backend_cuda_init_impl(int device, bool copy_only);

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    const bool copy_only = params != nullptr && strcmp(params, "copy-only") == 0;
    return ggml_backend_cuda_init_impl(ctx->device, copy_only);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    // GCN repacked weights are stored in a non-canonical two-plane layout and can only be
    // consumed as src0 of MUL_MAT / MUL_MAT_ID by the repacked dispatch. Reject every other
    // use so the model loader never places a repacked weight where a canonical-layout op
    // (e.g. GET_ROWS on a Q8_0 embedding) would misread it. Direct (non-meta) repack bufts
    // only: a meta-wrapped repack buft is handled authoritatively by the gate in
    // ggml_backend_meta_device_supports_op before delegation, and dispatch sees the lane's
    // direct buft.
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer &&
            ggml_backend_buft_is_cuda_repack(op->src[i]->buffer->buft)) {
            if (i != 0) {
                return false;   // a repacked weight can only be src0
            }
            if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
                return false;
            }
            // Views of repacked weights are re-packed on the fly by the dispatch, so
            // accept a view whose base is supported too.
            if (!ggml_cuda_repack_mul_mat_should_fire(op->src[0])) {
                return false;
            }
            if (op->src[1] == nullptr || op->src[1]->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, b->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks. get_rows has a bounded path for a row that
                        // is whole native blocks but not whole QK_K super-blocks, so the
                        // requirement is the native block, not the super-block.
                        return op->src[0]->ne[0] % 32 == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return true;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev)
        || (integrated && ggml_backend_buft_is_cuda_host(buft))
        || (ggml_backend_buft_is_cuda_repack(buft) && buft->device == dev);
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static bool ggml_backend_cuda_device_event_query(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    cudaError_t err = cudaEventQuery((cudaEvent_t)event->context);
    if (err == cudaErrorNotReady) {
        // clear the sticky error so the next CUDA_CHECK does not trip on it
        (void) cudaGetLastError();
        return false;
    }
    CUDA_CHECK(err);
    return true;
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
    /* .event_query             = */ ggml_backend_cuda_device_event_query,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// Turn this backend's own graph cache off for good.
// An owner that records and replays a whole token per lane calls it, because the per-subgraph captures underneath cover the same kernels and never amortize.
static void ggml_backend_cuda_graph_cache_disable(ggml_backend_t backend) {
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->graphs_owner_disabled = true;
#else
    GGML_UNUSED(backend);
#endif
}

// Undo graph_cache_disable: called by the meta backend when the token graph turned out
// unable to own this shape, so the per-subgraph caches replay instead of direct dispatch.
static void ggml_backend_cuda_graph_cache_enable(ggml_backend_t backend) {
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->graphs_owner_disabled = false;
#else
    GGML_UNUSED(backend);
#endif
}

// Begin recording every kernel this thread issues on `backend`'s stream.
// ThreadLocal mode so the N lanes can capture their own streams concurrently.
static bool ggml_backend_cuda_token_capture_begin(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    g_cuda_outer_capture = true;
    if (cudaStreamBeginCapture(cuda_ctx->stream(), AR_CAPTURE_MODE_TL) != cudaSuccess) {
        g_cuda_outer_capture = false;
        return false;
    }
    return true;
}

// Finish the recording and instantiate it. Returns nullptr on failure, in which
// case the caller must fall back to ordinary per-subgraph dispatch.
static void * ggml_backend_cuda_token_capture_end(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cudaGraph_t captured = nullptr;
    const cudaError_t e = cudaStreamEndCapture(cuda_ctx->stream(), &captured);
    g_cuda_outer_capture = false;
    if (e != cudaSuccess || captured == nullptr) {
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, captured, nullptr, nullptr, 0) != cudaSuccess) {
        CUDA_CHECK(cudaGraphDestroy(captured));
        return nullptr;
    }
    CUDA_CHECK(cudaGraphDestroy(captured));
    return (void *) exec;
}

static void ggml_backend_cuda_token_graph_launch(ggml_backend_t backend, void * exec) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t) exec, cuda_ctx->stream()));
}

static void ggml_backend_cuda_token_graph_free(ggml_backend_t backend, void * exec) {
    GGML_UNUSED(backend);
    if (exec != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy((cudaGraphExec_t) exec));
    }
}

// GGML_TP_AR_OVERLAP (meta backend): run a prefill allreduce on a side stream while the compute stream keeps going.
// mode 1 = fork: the side stream waits for the compute stream's work so far and becomes the current stream;
// mode 0 = back to the compute stream (no wait); mode 2 = join: back to the compute stream, which waits for the side.
// Step 2 (row pipelining) marks: mode 16+k = record mark k (0..3) on the side stream; mode 32+k = the compute stream
// waits for mark k (a partial join: only the work on the side stream up to that mark).
static void ggml_backend_cuda_side_stream(ggml_backend_t backend, int mode) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    static cudaEvent_t ev_fork[GGML_CUDA_MAX_DEVICES] = {};
    static cudaEvent_t ev_join[GGML_CUDA_MAX_DEVICES] = {};
    static cudaEvent_t ev_mark[GGML_CUDA_MAX_DEVICES][4] = {};
    const int dev = ctx->device;
    ggml_cuda_set_device(dev);
    if (ev_fork[dev] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork[dev], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join[dev], cudaEventDisableTiming));
        for (int k = 0; k < 4; k++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_mark[dev][k], cudaEventDisableTiming));
        }
    }
    cudaStream_t s0 = ctx->stream(dev, 0);
    cudaStream_t s1 = ctx->stream(dev, 1);
    if (mode >= 16 && mode < 20) {
        CUDA_CHECK(cudaEventRecord(ev_mark[dev][mode - 16], s1));
        return;
    }
    if (mode >= 32 && mode < 36) {
        CUDA_CHECK(cudaStreamWaitEvent(s0, ev_mark[dev][mode - 32], 0));
        return;
    }
    if (mode == 1) {
        CUDA_CHECK(cudaEventRecord(ev_fork[dev], s0));
        CUDA_CHECK(cudaStreamWaitEvent(s1, ev_fork[dev], 0));
        ctx->curr_stream_no = 1;
    } else if (mode == 2) {
        CUDA_CHECK(cudaEventRecord(ev_join[dev], s1));
        ctx->curr_stream_no = 0;
        CUDA_CHECK(cudaStreamWaitEvent(s0, ev_join[dev], 0));
    } else {
        ctx->curr_stream_no = 0;
    }
}

// GGML_CUDA_AR_P2P_FUSED: meta-backend proc that arms one lane's producing op for the
// fused-epilogue wire before the lane subgraph dispatches. dst == nullptr disarms (and
// synchronizes the pipeline state); a false return leaves the normal AllReduce in charge.
static bool ggml_backend_cuda_comm_ar_fuse_arm(void * comm_ctx_v, ggml_backend_t backend, void * dst, int64_t ne) {
    auto * comm_ctx = (ggml_backend_cuda_comm_context *) comm_ctx_v;
    auto * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->ar_fuse_dst     = nullptr;
    cuda_ctx->ar_fuse_part    = nullptr;
    cuda_ctx->ar_fuse_peer    = nullptr;
    cuda_ctx->ar_fuse_ne      = 0;
    cuda_ctx->ar_fuse_engaged = false;
    if (dst == nullptr) {
        if (comm_ctx != nullptr && comm_ctx->ar_pipeline != nullptr) {
            ggml_cuda_ar_fuse_disarm(comm_ctx->ar_pipeline);
        }
        return true;
    }
    if (comm_ctx == nullptr || comm_ctx->ar_pipeline == nullptr) {
        return false;
    }
    int lane = -1;
    for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
        if (comm_ctx->backends[i] == backend) {
            lane = (int) i;
            break;
        }
    }
    if (lane != 0 && lane != 1) {
        return false;
    }
    void * part = nullptr, * inbox = nullptr;
    if (!ggml_cuda_ar_fuse_arm(comm_ctx->ar_pipeline, lane, cuda_ctx->stream(), dst, ne, &part, &inbox)) {
        return false;
    }
    cuda_ctx->ar_fuse_dst  = dst;
    cuda_ctx->ar_fuse_part = part;
    cuda_ctx->ar_fuse_peer = inbox;
    cuda_ctx->ar_fuse_ne   = ne;
    return true;
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_allreduce_prepare") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_prepare;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_launch_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_launch_rank;
    }
    if (strcmp(name, "ggml_backend_comm_ar_fuse_arm") == 0) {
        return (void *)ggml_backend_cuda_comm_ar_fuse_arm;
    }
    if (strcmp(name, "ggml_backend_graph_cache_disable") == 0) {
        return (void *) ggml_backend_cuda_graph_cache_disable;
    }
    if (strcmp(name, "ggml_backend_graph_cache_enable") == 0) {
        return (void *) ggml_backend_cuda_graph_cache_enable;
    }
    if (strcmp(name, "ggml_backend_token_capture_begin") == 0) {
        return (void *)ggml_backend_cuda_token_capture_begin;
    }
    if (strcmp(name, "ggml_backend_token_capture_end") == 0) {
        return (void *)ggml_backend_cuda_token_capture_end;
    }
    if (strcmp(name, "ggml_backend_token_graph_launch") == 0) {
        return (void *)ggml_backend_cuda_token_graph_launch;
    }
    if (strcmp(name, "ggml_backend_token_graph_free") == 0) {
        return (void *)ggml_backend_cuda_token_graph_free;
    }
    if (strcmp(name, "ggml_backend_side_stream") == 0) {
        return (void *)ggml_backend_cuda_side_stream;
    }
    if (strcmp(name, "ggml_backend_comm_set_pipeline_stages") == 0) {
        return (void *) ggml_backend_cuda_comm_set_pipeline_stages;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_set_staging_depth") == 0) {
        return (void *) ggml_backend_cuda_comm_set_staging_depth;
    }
    if (strcmp(name, "ggml_backend_comm_sendrecv_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_sendrecv_tensor;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_cpy_tensor_async_dedicated_queue") == 0) {
        return (void *)ggml_backend_cuda_cpy_tensor_async_dedicated_queue;
    }
    if (strcmp(name, "ggml_backend_cpy_tensor_async_dedicated_drain") == 0) {
        return (void *)ggml_backend_cuda_cpy_tensor_async_dedicated_drain;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_fusion_alloc_deps") == 0) {
        return (void *) ggml_backend_cuda_fusion_alloc_deps;
    }
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        static ggml_backend_dev_get_extra_bufts_t fct =
            [](ggml_backend_dev_t dev) -> ggml_backend_buffer_type_t * {
                ggml_backend_cuda_device_context * dev_ctx =
                    (ggml_backend_cuda_device_context *) dev->context;
                static std::mutex mutex;
                static std::unordered_map<int, std::vector<ggml_backend_buffer_type_t>> buft_cache;
                std::lock_guard<std::mutex> lock(mutex);
                auto & extra_bufts = buft_cache[dev_ctx->device];
                if (extra_bufts.empty()) {
                    ggml_backend_buffer_type_t buft =
                        ggml_backend_cuda_repack_buffer_type(dev_ctx->device);
                    if (buft) {
                        extra_bufts.push_back(buft);
                    }
                    extra_bufts.push_back(nullptr);
                }
                return extra_bufts.data();
            };
        return (void *)fct;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

// ---- wave-2 lane A: cache-policy WEIGHT loads (GGML_CUDA_MMVQ_CACHEPOLICY) ----
// Device symbol defined here (single TU); uploaded per device at backend init,
// before any graph capture. Mode contract: see mmvq-cache-policy.cuh.
__device__ int g_mmvq_cp_mode = 0;

static int ggml_cuda_mmvq_cp_mode_resolve() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_CACHEPOLICY");
        int m = e ? atoi(e) : 0;
        // Visible load-time banners on stderr, following the w4a4-profile.h
        // precedent: GGML_LOG_WARN is swallowed at backend-init time in the
        // server (verified live 2026-12-08: the mode upload runs, the ggml-log
        // banner does not surface, fprintf-stderr does).
        if (m != 0 && m != 1 && m != 2) {
            fprintf(stderr, "CUDA mmvq: GGML_CUDA_MMVQ_CACHEPOLICY=%d unrecognized; treating as OFF\n", m);
            m = 0;
        }
        if (m == 1) {
            fprintf(stderr, "CUDA mmvq: GGML_CUDA_MMVQ_CACHEPOLICY=1 ACTIVE: WEIGHT loads (MMVQ iq4_xs qs lanes + q8_repack rp_ldcs_u4/u4 traits) use non-temporal loads; value-neutral cache-hint probe, default OFF otherwise\n");
        } else if (m == 2) {
            fprintf(stderr, "CUDA mmvq: GGML_CUDA_MMVQ_CACHEPOLICY=2 ACTIVE: WEIGHT loads routed through the explicit cached-load wrapper (SLC bit not exposed by this toolchain; control arm, expected bit+perf neutral vs OFF)\n");
        }
        return m;
    }();
    return mode;
}

static ggml_backend_t ggml_backend_cuda_init_impl(int device, bool copy_only) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device, copy_only);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    // The BLAS handle and its library state take device memory on first use, which is after the compute buffers were sized.
    // Creating it here lets the reserve see that memory, so a layout that leaves no room for it fails at reserve instead of at the first prompt.
    static const bool eager_blas_handle = [] {
        const char * s = getenv("GGML_CUDA_EAGER_BLAS_HANDLE");
        return s == nullptr || atoi(s) != 0;
    }();
    if (eager_blas_handle && !copy_only) {
        ctx->cublas_handle();
    }

    // wave-2 lane A: the cache-policy mode must reach the device symbol before any
    // graph capture (a symbol memcpy inside a capture aborts); backend init is capture-free.
    if (!copy_only) {
        const int cp_mode = ggml_cuda_mmvq_cp_mode_resolve();
        if (cp_mode != 0) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(GGML_CUDA_CP_MEMCPY_TO_SYMBOL(g_mmvq_cp_mode, &cp_mode, sizeof(int)));
        }
    }

    return cuda_backend;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    return ggml_backend_cuda_init_impl(device, false);
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
