#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "nuomi/metal_context.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <mach-o/dyld.h>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace fs = std::filesystem;

namespace nuomi {

namespace {

std::string find_shader_dir(const std::string& explicit_dir) {
    auto has_shaders = [](const fs::path& p) {
        return fs::exists(p / "nuomi_common.metal") && fs::exists(p / "nuomi_quant_gemv.metal");
    };
    if (!explicit_dir.empty() && has_shaders(explicit_dir)) {
        return fs::canonical(explicit_dir).string();
    }
    if (const char* env = std::getenv("NUOMI_SHADER_DIR")) {
        if (has_shaders(env)) return fs::canonical(env).string();
    }
    if (has_shaders("shaders")) return fs::canonical("shaders").string();
    if (has_shaders("../shaders")) return fs::canonical("../shaders").string();

    char exe_buf[4096];
    uint32_t sz = sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &sz) == 0) {
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        if (has_shaders(exe_dir / "shaders")) return fs::canonical(exe_dir / "shaders").string();
        if (has_shaders(exe_dir / "../shaders")) return fs::canonical(exe_dir / "../shaders").string();
    }
    throw std::runtime_error("Could not locate NUOMI shaders directory (set NUOMI_SHADER_DIR)");
}

std::string preprocess_metal_includes(const fs::path& file_path,
                                      const fs::path& base_dir,
                                      std::unordered_set<std::string>& included_once) {
    std::string canon = fs::weakly_canonical(file_path).string();
    std::ifstream ifs(canon);
    if (!ifs) {
        throw std::runtime_error("Failed to open Metal shader file: " + canon);
    }
    std::ostringstream out;
    std::string line;
    bool has_pragma_once = false;
    while (std::getline(ifs, line)) {
        if (line.rfind("#pragma once", 0) == 0) {
            has_pragma_once = true;
            if (included_once.count(canon)) {
                return "";
            }
            included_once.insert(canon);
            continue;
        }
        if (line.rfind("#include \"", 0) == 0) {
            size_t q1 = line.find('"');
            size_t q2 = line.find('"', q1 + 1);
            if (q1 != std::string::npos && q2 != std::string::npos) {
                std::string inc_name = line.substr(q1 + 1, q2 - q1 - 1);
                out << preprocess_metal_includes(base_dir / inc_name, base_dir, included_once) << "\n";
                continue;
            }
        }
        out << line << "\n";
    }
    if (has_pragma_once) included_once.insert(canon);
    return out.str();
}

// Process-wide Metal backend. Multiple MetalContexts (one per inference slot)
// share the device, runtime-compiled shader libraries and pipeline states, so
// starting N slots does not recompile every shader N times. Each context keeps
// its own command queue, event and encoder state.
struct SharedGpu {
    std::mutex mu;
    void* device = nullptr;                                  // retained id<MTLDevice>
    std::vector<void*> libraries;                            // retained id<MTLLibrary>
    std::unordered_map<std::string, void*> pipelines;        // retained id<MTLComputePipelineState>
    std::string shader_dir;
};

SharedGpu& shared_gpu() {
    // Intentionally leaked: lazily created once per process and needed until exit.
    static SharedGpu* g = new SharedGpu();
    return *g;
}

} // namespace

struct MetalContext::Impl {
    id<MTLDevice> device = nil;

    void waitOnPrevious() {
        if (event && event_value > 0 && active_cmd) {
            [active_cmd encodeWaitForEvent:event value:event_value];
        }
    }

    void finishAndCommit() {
        if (!active_cmd) return;
        if (active_enc) {
            [active_enc endEncoding];
            active_enc = nil;
        }
        last_pso = nil;
        is_concurrent = false;
        if (event) {
            event_value += 1;
            [active_cmd encodeSignalEvent:event value:event_value];
        }
        [active_cmd commit];
        pending_cmds.push_back((void*)CFBridgingRetain(active_cmd));
        active_cmd = nil;
    }

    // Wait for the oldest committed buffer (back-pressure so CPU can't run away).
    void waitOne() {
        if (pending_cmds.empty()) return;
        void* p = pending_cmds.front();
        pending_cmds.erase(pending_cmds.begin());
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)p;
        [cmd waitUntilCompleted];
        double start = cmd.GPUStartTime, end = cmd.GPUEndTime;
        if (end > start) pass_gpu_ms += (end - start) * 1000.0;
        if (cmd.status == MTLCommandBufferStatusError) {
            std::string msg = cmd.error ? cmd.error.localizedDescription.UTF8String : "GPU command error";
            CFRelease(p);
            throw std::runtime_error("Metal command buffer error: " + msg);
        }
        CFRelease(p);
    }

    void waitAll() {
        while (!pending_cmds.empty()) waitOne();
    }
    id<MTLCommandQueue> queue = nil;

    id<MTLCommandBuffer> newCmdBuffer() { return [queue commandBuffer]; }

    id<MTLCommandBuffer> active_cmd = nil;
    id<MTLComputeCommandEncoder> active_enc = nil;
    id<MTLEvent> event = nil;
    uint64_t event_value = 0;
    std::vector<void*> pending_cmds;   // retained MTLCommandBuffer refs, commit order
    double pass_gpu_ms = 0.0;          // accumulated GPU time for the current pass
    bool is_concurrent = false;
    id<MTLComputePipelineState> last_pso = nil;
    std::vector<std::shared_ptr<MetalBuffer>> owned_buffers;
};

MetalContext::MetalContext() : impl_(std::make_unique<Impl>()) {
    static std::atomic<uint64_t> next_id{1};
    instance_id_ = next_id.fetch_add(1, std::memory_order_relaxed);
}

MetalContext::~MetalContext() {
    @autoreleasepool {
        if (impl_) {
            for (void* p : impl_->pending_cmds) {
                id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)p;
                [cmd waitUntilCompleted];
                CFRelease(p);
            }
            impl_->pending_cmds.clear();
            impl_->event = nil;
            impl_->last_pso = nil;
            impl_->active_enc = nil;
            impl_->active_cmd = nil;
            impl_->queue = nil;
            impl_->device = nil;
        }
    }
}

std::unique_ptr<MetalContext> MetalContext::create(const std::string& shader_dir) {
    @autoreleasepool {
        const std::string sdir_str = find_shader_dir(shader_dir);
        SharedGpu& g = shared_gpu();
        id<MTLDevice> dev = nil;
        {
            std::lock_guard<std::mutex> lk(g.mu);
            if (!g.device) {
                dev = MTLCreateSystemDefaultDevice();
                if (!dev) {
                    throw std::runtime_error("MTLCreateSystemDefaultDevice() returned nil (no Metal GPU accessible)");
                }
                g.device = (void*)CFBridgingRetain(dev);
                g.shader_dir = sdir_str;

                fs::path sdir(sdir_str);
                MTLCompileOptions* opts = [MTLCompileOptions new];
                opts.languageVersion = MTLLanguageVersion4_0;
                opts.mathMode = MTLMathModeFast;

                const std::vector<std::string> shader_files = {
                    "nuomi_quant_gemv.metal",
                    "nuomi_mpp_gemm.metal",
                    "nuomi_qwen4_ops.metal"
                };
                for (const auto& fname : shader_files) {
                    std::unordered_set<std::string> inc_once;
                    std::string src = preprocess_metal_includes(sdir / fname, sdir, inc_once);
                    NSString* nsrc = [NSString stringWithUTF8String:src.c_str()];
                    NSError* err = nil;
                    id<MTLLibrary> lib = [dev newLibraryWithSource:nsrc options:opts error:&err];
                    if (!lib) {
                        std::string msg = err ? err.localizedDescription.UTF8String : "unknown Metal compile error";
                        throw std::runtime_error("Metal 4 compile failed for " + fname + ": " + msg);
                    }
                    g.libraries.push_back((void*)CFBridgingRetain(lib));
                }
            } else {
                dev = (__bridge id<MTLDevice>)g.device;
            }
        }

        auto ctx = std::unique_ptr<MetalContext>(new MetalContext());
        ctx->impl_->device = dev;
        ctx->impl_->queue = [dev newCommandQueue];
        if (!ctx->impl_->queue) {
            throw std::runtime_error("Failed to create MTLCommandQueue");
        }
        ctx->impl_->event = [dev newEvent];

        ctx->info_.name = dev.name ? dev.name.UTF8String : "Apple GPU";
        ctx->info_.recommended_max_working_set_bytes = dev.recommendedMaxWorkingSetSize;
        ctx->info_.max_buffer_length = dev.maxBufferLength;
        ctx->info_.max_threadgroup_memory = static_cast<uint32_t>(dev.maxThreadgroupMemoryLength);
        ctx->info_.has_unified_memory = dev.hasUnifiedMemory;
        ctx->info_.supports_apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
        ctx->info_.supports_metal4 = true;
        ctx->shader_dir_ = sdir_str;

        return ctx;
    }
}

std::shared_ptr<MetalBuffer> MetalContext::alloc_shared(size_t bytes, bool zero_init) {
    @autoreleasepool {
        size_t alloc_bytes = bytes == 0 ? 16 : bytes;
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            throw std::runtime_error("Metal alloc_shared failed for " + std::to_string(alloc_bytes) + " bytes");
        }
        if (zero_init) {
            std::memset(buf.contents, 0, alloc_bytes);
        }
        auto mb = std::shared_ptr<MetalBuffer>(new MetalBuffer(), [](MetalBuffer* p) {
            if (p->impl) {
                CFRelease(p->impl);
                p->impl = nullptr;
            }
            delete p;
        });
        mb->impl = (void*)CFBridgingRetain(buf);
        mb->cpu_ptr = buf.contents;
        mb->length = alloc_bytes;
        mb->is_nocopy = false;
        return mb;
    }
}

std::shared_ptr<MetalBuffer> MetalContext::wrap_nocopy(const void* page_aligned_ptr, size_t aligned_bytes) {
    @autoreleasepool {
        id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:const_cast<void*>(page_aligned_ptr)
                                                             length:aligned_bytes
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        if (!buf) {
            throw std::runtime_error("Metal newBufferWithBytesNoCopy failed for length=" + std::to_string(aligned_bytes));
        }
        auto mb = std::shared_ptr<MetalBuffer>(new MetalBuffer(), [](MetalBuffer* p) {
            if (p->impl) {
                CFRelease(p->impl);
                p->impl = nullptr;
            }
            delete p;
        });
        mb->impl = (void*)CFBridgingRetain(buf);
        mb->cpu_ptr = const_cast<void*>(page_aligned_ptr);
        mb->length = aligned_bytes;
        mb->is_nocopy = true;
        return mb;
    }
}

void MetalContext::free_buffer(MetalBuffer& buf) {
    if (buf.impl) {
        CFRelease(buf.impl);
        buf.impl = nullptr;
    }
    buf.cpu_ptr = nullptr;
    buf.length = 0;
}

void* MetalContext::get_pipeline(const std::string& kernel_name) {
    SharedGpu& g = shared_gpu();
    std::lock_guard<std::mutex> lk(g.mu);
    auto it = g.pipelines.find(kernel_name);
    if (it != g.pipelines.end()) {
        return it->second;
    }
    @autoreleasepool {
        NSString* kname = [NSString stringWithUTF8String:kernel_name.c_str()];
        id<MTLFunction> fn = nil;
        for (void* lp : g.libraries) {
            id<MTLLibrary> lib = (__bridge id<MTLLibrary>)lp;
            fn = [lib newFunctionWithName:kname];
            if (fn) break;
        }
        if (!fn) {
            throw std::runtime_error("Metal kernel not found: " + kernel_name);
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)g.device;
        MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                             options:MTLPipelineOptionNone
                                                                          reflection:nil
                                                                               error:&err];
        if (!pso) {
            std::string msg = err ? err.localizedDescription.UTF8String : "unknown PSO error";
            throw std::runtime_error("Failed to create pipeline for " + kernel_name + ": " + msg);
        }
        void* ret = (void*)CFBridgingRetain(pso);
        g.pipelines.emplace(kernel_name, ret);
        return ret;
    }
}

void MetalContext::begin_batch(bool concurrent) {
    @autoreleasepool {
        if (impl_->active_cmd) {
            end_batch_and_wait();
        }
        impl_->is_concurrent = concurrent;
        impl_->last_pso = nil;
        impl_->active_cmd = impl_->newCmdBuffer();
        impl_->waitOnPrevious();
        impl_->active_enc = concurrent
            ? [impl_->active_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [impl_->active_cmd computeCommandEncoder];
    }
}

void MetalContext::begin_batch_with_blits(bool concurrent, const std::vector<BlitCopy>& pre_blits) {
    if (pre_blits.empty()) {
        begin_batch(concurrent);
        return;
    }
    @autoreleasepool {
        if (impl_->active_cmd) {
            end_batch_and_wait();
        }
        impl_->active_cmd = impl_->newCmdBuffer();
        impl_->waitOnPrevious();
        id<MTLBlitCommandEncoder> blit = [impl_->active_cmd blitCommandEncoder];
        for (const auto& c : pre_blits) {
            if (c.bytes == 0 || !c.src.buf || !c.dst.buf || !c.src.buf->impl || !c.dst.buf->impl) continue;
            id<MTLBuffer> sb = (__bridge id<MTLBuffer>)c.src.buf->impl;
            id<MTLBuffer> db = (__bridge id<MTLBuffer>)c.dst.buf->impl;
            [blit copyFromBuffer:sb sourceOffset:c.src.offset toBuffer:db destinationOffset:c.dst.offset size:c.bytes];
        }
        [blit endEncoding];
        impl_->is_concurrent = concurrent;
        impl_->last_pso = nil;
        impl_->active_enc = concurrent
            ? [impl_->active_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [impl_->active_cmd computeCommandEncoder];
    }
}

void MetalContext::commit_and_continue(bool concurrent) {
    @autoreleasepool {
        if (!impl_->active_cmd) {
            begin_batch(concurrent);
            return;
        }
        impl_->finishAndCommit();
        // Back-pressure: keep at most a few chunks in flight.
        while (impl_->pending_cmds.size() > 3) impl_->waitOne();
        impl_->is_concurrent = concurrent;
        impl_->last_pso = nil;
        impl_->active_cmd = impl_->newCmdBuffer();
        impl_->waitOnPrevious();
        impl_->active_enc = concurrent
            ? [impl_->active_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [impl_->active_cmd computeCommandEncoder];
    }
}

void MetalContext::memory_barrier() {
    if (impl_->active_enc && impl_->is_concurrent) {
        [impl_->active_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void MetalContext::ensure_encoder() {
    if (!impl_->active_cmd) {
        begin_batch(false);
    } else if (!impl_->active_enc) {
        impl_->active_enc = impl_->is_concurrent
            ? [impl_->active_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [impl_->active_cmd computeCommandEncoder];
        impl_->last_pso = nil;
    }
}

void* MetalContext::active_encoder() {
    ensure_encoder();
    return (__bridge void*)impl_->active_enc;
}

void MetalContext::end_batch_and_wait() {
    @autoreleasepool {
        if (impl_->active_cmd) {
            impl_->finishAndCommit();
        }
        while (!impl_->pending_cmds.empty()) impl_->waitOne();
        last_gpu_ms_ = impl_->pass_gpu_ms;
        impl_->pass_gpu_ms = 0.0;
    }
}

void MetalContext::dispatch_grid_pso(void* pso_ptr,
                                     uint64_t gx, uint64_t gy, uint64_t gz,
                                     uint64_t tx, uint64_t ty, uint64_t tz,
                                     const MetalBufferView* bufs, uint32_t n_bufs,
                                     const void* push_bytes, size_t push_len, uint32_t push_idx) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    auto encode = [&]() {
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
        if (pso != impl_->last_pso) {
            [impl_->active_enc setComputePipelineState:pso];
            impl_->last_pso = pso;
        }
        for (uint32_t i = 0; i < n_bufs; ++i) {
            if (bufs[i].buf && bufs[i].buf->impl) {
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)bufs[i].buf->impl;
                [impl_->active_enc setBuffer:mb offset:bufs[i].offset atIndex:i];
            }
        }
        if (push_bytes && push_len > 0) {
            [impl_->active_enc setBytes:push_bytes length:push_len atIndex:push_idx];
        }
        [impl_->active_enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                          threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    };

    if (impl_->active_cmd == nil) {
        @autoreleasepool {
            begin_batch(false);
            encode();
            end_batch_and_wait();
        }
    } else {
        ensure_encoder();
        encode();
    }
}

void MetalContext::dispatch_1d(const std::string& kernel, uint64_t n_threads, uint64_t tg_size,
                               const std::vector<MetalBufferView>& bufs,
                               const void* push_bytes, size_t push_len, uint32_t push_idx) {
    if (n_threads == 0) return;
    uint64_t gx = (n_threads + tg_size - 1) / tg_size;
    dispatch_grid(kernel, gx, 1, 1, tg_size, 1, 1, bufs, push_bytes, push_len, push_idx);
}

void MetalContext::dispatch_grid(const std::string& kernel,
                                 uint64_t gx, uint64_t gy, uint64_t gz,
                                 uint64_t tx, uint64_t ty, uint64_t tz,
                                 const std::vector<MetalBufferView>& bufs,
                                 const void* push_bytes, size_t push_len, uint32_t push_idx) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    dispatch_grid_pso(get_pipeline(kernel), gx, gy, gz, tx, ty, tz,
                      bufs.data(), static_cast<uint32_t>(bufs.size()),
                      push_bytes, push_len, push_idx);
}

void MetalContext::blit_copies(const std::vector<BlitCopy>& copies) {
    if (copies.empty()) return;
    @autoreleasepool {
        if (impl_->active_cmd) {
            end_batch_and_wait();
        }
        id<MTLCommandBuffer> cmd = impl_->newCmdBuffer();
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        for (const auto& c : copies) {
            if (c.bytes == 0 || !c.src.buf || !c.dst.buf || !c.src.buf->impl || !c.dst.buf->impl) continue;
            id<MTLBuffer> sb = (__bridge id<MTLBuffer>)c.src.buf->impl;
            id<MTLBuffer> db = (__bridge id<MTLBuffer>)c.dst.buf->impl;
            [blit copyFromBuffer:sb sourceOffset:c.src.offset toBuffer:db destinationOffset:c.dst.offset size:c.bytes];
        }
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status == MTLCommandBufferStatusError) {
            std::string msg = cmd.error ? cmd.error.localizedDescription.UTF8String : "GPU blit error";
            throw std::runtime_error("Metal blit command buffer error: " + msg);
        }
    }
}

double MetalContext::measure_uma_bandwidth_gbps(size_t bytes, int iters) {
    auto src = alloc_shared(bytes, false);
    auto dst = alloc_shared(bytes, false);
    std::memset(src->cpu_ptr, 0x3F, bytes);
    std::memset(dst->cpu_ptr, 0, bytes);

    uint32_t n_vec4 = static_cast<uint32_t>(bytes / 16);
    // Warmup
    dispatch_1d("uma_copy_vec4", n_vec4, 256, {{src.get(), 0}, {dst.get(), 0}}, &n_vec4, sizeof(n_vec4), 2);

    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        begin_batch();
        dispatch_1d("uma_copy_vec4", n_vec4, 256, {{src.get(), 0}, {dst.get(), 0}}, &n_vec4, sizeof(n_vec4), 2);
        end_batch_and_wait();
        total_ms += last_gpu_ms_;
    }
    double avg_sec = (total_ms / iters) / 1000.0;
    // Read + Write = 2 * bytes
    return avg_sec > 0 ? (2.0 * static_cast<double>(bytes) / 1e9) / avg_sec : 0.0;
}

void MetalContext::parallel_for(size_t count, const std::function<void(size_t)>& fn) {
    if (count == 0) return;
    if (count == 1) {
        fn(0);
        return;
    }
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        fn(i);
    });
}

} // namespace nuomi
