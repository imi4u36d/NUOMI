#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nuomi {

struct MetalDeviceInfo {
    std::string name;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t max_buffer_length = 0;
    uint32_t max_threadgroup_memory = 0;
    bool has_unified_memory = false;
    bool supports_apple9 = false;
    bool supports_metal4 = false;
};

struct MetalBuffer {
    void* impl = nullptr; // id<MTLBuffer> retained via CFBridgingRetain / manual bridge
    void* cpu_ptr = nullptr;
    size_t length = 0;
    bool is_nocopy = false;
};

struct MetalBufferView {
    const MetalBuffer* buf = nullptr;
    size_t offset = 0;
};

struct BlitCopy {
    MetalBufferView src{};
    MetalBufferView dst{};
    size_t bytes = 0;
};

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    static std::unique_ptr<MetalContext> create(const std::string& shader_dir = "");

    const MetalDeviceInfo& device_info() const { return info_; }
    const std::string& shader_dir() const { return shader_dir_; }
    uint64_t instance_id() const { return instance_id_; }

    // Buffer management (all StorageModeShared on Apple Silicon UMA)
    std::shared_ptr<MetalBuffer> alloc_shared(size_t bytes, bool zero_init = false);
    std::shared_ptr<MetalBuffer> wrap_nocopy(const void* page_aligned_ptr, size_t aligned_bytes);
    void free_buffer(MetalBuffer& buf);

    // Pre-compile / lookup pipeline state by kernel name
    void* get_pipeline(const std::string& kernel_name);

    // Command batching (single command buffer + serial or concurrent compute encoder per token/pass)
    void begin_batch(bool concurrent = false);
    void begin_batch_with_blits(bool concurrent, const std::vector<BlitCopy>& pre_blits);
    // Commit the current command buffer without waiting, then start a fresh one that
    // waits (via MTLEvent) on the just-committed buffer. Lets CPU encoding of later
    // chunks overlap GPU execution of earlier ones.
    void commit_and_continue(bool concurrent = false);
    void memory_barrier();
    void end_batch_and_wait();
    double last_gpu_ms() const { return last_gpu_ms_; }

    // Access active encoder (Obj-C id<MTLComputeCommandEncoder> as void*)
    void* active_encoder();
    void ensure_encoder();

    // Zero-allocation hot dispatch using pre-resolved pipeline state
    void dispatch_grid_pso(void* pso_ptr,
                           uint64_t gx, uint64_t gy, uint64_t gz,
                           uint64_t tx, uint64_t ty, uint64_t tz,
                           const MetalBufferView* bufs, uint32_t n_bufs,
                           const void* push_bytes = nullptr, size_t push_len = 0, uint32_t push_idx = 0);

    // High-level dispatch helpers
    void dispatch_1d(const std::string& kernel, uint64_t n_threads, uint64_t tg_size,
                     const std::vector<MetalBufferView>& bufs,
                     const void* push_bytes = nullptr, size_t push_len = 0, uint32_t push_idx = 0);

    void dispatch_grid(const std::string& kernel,
                       uint64_t gx, uint64_t gy, uint64_t gz,
                       uint64_t tx, uint64_t ty, uint64_t tz,
                       const std::vector<MetalBufferView>& bufs,
                       const void* push_bytes = nullptr, size_t push_len = 0, uint32_t push_idx = 0);

    // Batched GPU blit copies
    void blit_copies(const std::vector<BlitCopy>& copies);

    // Raw UMA bandwidth microbenchmark
    double measure_uma_bandwidth_gbps(size_t bytes = 512ULL * 1024ULL * 1024ULL, int iters = 10);

    // Parallel CPU dispatch via macOS GCD (used for concurrent NVMe PLE mmap reads)
    static void parallel_for(size_t count, const std::function<void(size_t)>& fn);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    MetalDeviceInfo info_;
    std::string shader_dir_;
    uint64_t instance_id_ = 0;
    double last_gpu_ms_ = 0.0;
};

} // namespace nuomi
