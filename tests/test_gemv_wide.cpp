// A/B harness for the 16-rows-per-threadgroup verify GEMV (k_gemv_m8_16r).
//
// Measures, at the three real T=8 verify shapes, the current k_matmul path
// against the new kernel: cold-cache medians of single dispatches, GB/s
// counting weights only and lane-level traffic per threadgroup, a paired
// old/new ratio that cancels machine-load drift, and numeric error against the
// other path and against a double-precision CPU reference.
// A cold-cache M sweep on the Out shape reports where the current kernels stop
// being DRAM-bound.
//
// Not wired into k_matmul: the kernel loses at the T=8 verify width (see the
// numbers it prints), so the model still uses gemv_m8_2r.
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace nuomi;

namespace {

uint64_t rng_state = 0x9e3779b97f4a7c15ull;
float next_f() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return static_cast<int32_t>(rng_state >> 40) / 8388608.0f;
}

struct Shape { GGMLType t; uint32_t N, K; const char* name; };

constexpr uint32_t kM = 8;

// Streams a 768 MB working set so the repeatedly measured weights are evicted;
// a real decode step streams ~20 GB of weights per token and never finds them
// resident.
struct Flusher {
    std::shared_ptr<MetalBuffer> a, b;
    void init(MetalContext& ctx, size_t bytes) {
        a = ctx.alloc_shared(bytes, false);
        b = ctx.alloc_shared(bytes, false);
        std::memset(a->cpu_ptr, 0x11, bytes);
        std::memset(b->cpu_ptr, 0x22, bytes);
    }
    void operator()(MetalContext& ctx) {
        k_add(ctx, {a.get(), 0}, {b.get(), 0}, {a.get(), 0}, a->length / sizeof(float));
    }
};

template <typename F>
double bench_cold(MetalContext& ctx, Flusher& flush, F&& fn) {
    for (int i = 0; i < 2; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); fn(); ctx.end_batch_and_wait();
    }
    std::vector<double> reps;
    reps.reserve(9);
    for (int i = 0; i < 9; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); fn(); ctx.end_batch_and_wait();
        reps.push_back(ctx.last_gpu_ms());
    }
    std::sort(reps.begin(), reps.end());
    return reps[reps.size() / 2];
}

// Paired ratio: alternate the two kernels inside one batch so GPU clock and
// machine load drift cancel. Returns the median of the 9 per-rep b/a time
// ratios (>1 means b is slower).
template <typename A, typename B>
double paired_ratio(MetalContext& ctx, Flusher& flush, A&& a, B&& b) {
    for (int i = 0; i < 2; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); a(); ctx.end_batch_and_wait();
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); b(); ctx.end_batch_and_wait();
    }
    std::vector<double> ratios;
    ratios.reserve(9);
    for (int i = 0; i < 9; ++i) {
        const bool ab = (i & 1) != 0;
        double ta = 0.0, tb = 0.0;
        for (int k = 0; k < 2; ++k) {
            // ab: a then b; !ab: b then a
            if (ab) {
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); a(); ctx.end_batch_and_wait(); ta = ctx.last_gpu_ms();
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); b(); ctx.end_batch_and_wait(); tb = ctx.last_gpu_ms();
            } else {
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); b(); ctx.end_batch_and_wait(); tb = ctx.last_gpu_ms();
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); a(); ctx.end_batch_and_wait(); ta = ctx.last_gpu_ms();
            }
        }
        ratios.push_back(tb / ta);
    }
    std::sort(ratios.begin(), ratios.end());
    return ratios[ratios.size() / 2];
}

double rel_err(double ref, double got) {
    return std::fabs(ref - got) / std::max(std::fabs(ref), 1e-6);
}

} // namespace

int main() {
    auto ctx = MetalContext::create();
    GPUScratch scratch;
    Flusher flush;
    flush.init(*ctx, 128ULL << 20);
    const Shape shapes[] = {
        {GGMLType::Q8_0, 12288, 2048, "q8_0 N=12288 K=2048 (GDN qkvz)"},
        {GGMLType::Q8_0, 2048, 2048, "q8_0 N=2048  K=2048 (ssm_out)"},
        {GGMLType::Q6_K, 248320, 2048, "q6_k N=248320 K=2048 (Out)"},
    };

    std::printf("UMA copy %.1f GB/s\n\n", ctx->measure_uma_bandwidth_gbps(512ULL << 20, 10));
    int failures = 0;
    for (const auto& s : shapes) {
        const size_t rb = static_cast<size_t>(ggml_row_size(s.t, static_cast<int64_t>(s.K)));
        const size_t w_bytes = rb * s.N;
        auto W = ctx->alloc_shared(w_bytes);
        auto X = ctx->alloc_shared(size_t(kM) * s.K * sizeof(float));
        auto Y_old = ctx->alloc_shared(size_t(kM) * s.N * sizeof(float));
        auto Y_new = ctx->alloc_shared(size_t(kM) * s.N * sizeof(float));

        std::vector<float> row(s.K);
        auto* wdst = static_cast<uint8_t*>(W->cpu_ptr);
        for (uint32_t n = 0; n < s.N; ++n) {
            for (uint32_t k = 0; k < s.K; ++k) row[k] = next_f();
            quantize_row(s.t, row.data(), wdst + size_t(n) * rb, s.K);
        }
        auto* xp = static_cast<float*>(X->cpu_ptr);
        for (size_t i = 0; i < size_t(kM) * s.K; ++i) xp[i] = next_f();

        const MetalBufferView Xv{X.get(), 0}, Wv{W.get(), 0},
                              Yold{Y_old.get(), 0}, Ynew{Y_new.get(), 0};

        ctx->begin_batch(false);
        k_matmul(*ctx, scratch, s.t, Xv, Wv, Yold, kM, s.N, s.K, true);
        k_gemv_m8_16r(*ctx, s.t, Xv, Wv, Ynew, kM, s.N, s.K);
        ctx->end_batch_and_wait();

        const auto* yo = static_cast<const float*>(Y_old->cpu_ptr);
        const auto* yn = static_cast<const float*>(Y_new->cpu_ptr);
        double d_on = 0.0, r_on = 0.0;
        for (size_t i = 0; i < size_t(kM) * s.N; ++i) {
            d_on = std::max(d_on, double(std::fabs(yo[i] - yn[i])));
            r_on = std::max(r_on, rel_err(yo[i], yn[i]));
        }

        // CPU double-precision reference on rows spread over the whole N range.
        double max_abs_cpu = 0.0, max_rel_cpu = 0.0;
        const uint32_t rows[] = {0u, 1u, 7u, 31u, s.N / 3u, s.N / 2u,
                                 s.N - 33u, s.N - 9u, s.N - 2u, s.N - 1u};
        std::vector<float> wf(s.K);
        for (uint32_t n : rows) {
            if (n >= s.N) continue;
            dequantize_row(s.t, wdst + size_t(n) * rb, wf.data(), s.K);
            for (uint32_t m = 0; m < kM; ++m) {
                const float* xm = xp + size_t(m) * s.K;
                double acc = 0.0;
                for (uint32_t k = 0; k < s.K; ++k) acc += double(wf[k]) * double(xm[k]);
                const double got = yn[size_t(m) * s.N + n];
                max_abs_cpu = std::max(max_abs_cpu, std::fabs(acc - got));
                max_rel_cpu = std::max(max_rel_cpu, rel_err(acc, got));
            }
        }

        // Lane-level traffic: both kernels give each of the 4 simdgroups its own
        // copy of the M rows of X (4 * M * K * 4 per threadgroup); the new kernel
        // halves the threadgroup count, so it halves the X re-reads.
        const uint32_t old_tgs = (s.N + 7u) / 8u;
        const uint32_t new_tgs = (s.N + 15u) / 16u;
        const double x_old = double(old_tgs) * 4.0 * kM * s.K * 4.0;
        const double x_new = double(new_tgs) * 4.0 * kM * s.K * 4.0;

        auto old_ms = bench_cold(*ctx, flush, [&] {
            k_matmul(*ctx, scratch, s.t, Xv, Wv, Yold, kM, s.N, s.K, true);
        });
        const double n16_ms = bench_cold(*ctx, flush, [&] {
            k_gemv_m8_16r(*ctx, s.t, Xv, Wv, Ynew, kM, s.N, s.K);
        });
        const double pr_n16 = paired_ratio(*ctx, flush,
            [&] { k_matmul(*ctx, scratch, s.t, Xv, Wv, Yold, kM, s.N, s.K, true); },
            [&] { k_gemv_m8_16r(*ctx, s.t, Xv, Wv, Ynew, kM, s.N, s.K); });

        std::printf("=== %s ===\n", s.name);
        std::printf("  old k_matmul : %7.4f ms  weights %6.1f GB/s  lane %6.1f GB/s  (%u TG, %.1f MB X)\n",
                    old_ms, w_bytes / old_ms / 1e6, (w_bytes + x_old) / old_ms / 1e6,
                    old_tgs, x_old / 1e6);
        std::printf("  new (16r)    : %7.4f ms  weights %6.1f GB/s  lane %6.1f GB/s  (%u TG, %.1f MB X)\n",
                    n16_ms, w_bytes / n16_ms / 1e6, (w_bytes + x_new) / n16_ms / 1e6,
                    new_tgs, x_new / 1e6);
        std::printf("  paired ratio (new/old) %.3f  -> %.3fx speedup   old-vs-new max abs %.3g max rel %.3g\n",
                    pr_n16, 1.0 / pr_n16, d_on, r_on);
        std::printf("  new vs CPU   : max abs %.3g  max rel %.3g\n", max_abs_cpu, max_rel_cpu);
        const bool ok = (r_on <= 1e-5) && (max_rel_cpu <= 1e-5);
        std::printf("  %s\n\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;

        if (s.N == 248320) {
            std::printf("=== Out M sweep (cold, one dispatch) ===\n");
            for (uint32_t mm = 1; mm <= 8; ++mm) {
                double t_old = bench_cold(*ctx, flush, [&] {
                    k_matmul(*ctx, scratch, s.t, Xv, Wv, Yold, mm, s.N, s.K, true);
                });
                double t_new = bench_cold(*ctx, flush, [&] {
                    k_gemv_m8_16r(*ctx, s.t, Xv, Wv, Ynew, mm, s.N, s.K);
                });
                std::printf("  M=%u  old %7.4f (%6.1f GB/s)   new %7.4f (%6.1f GB/s)\n",
                            mm, t_old, w_bytes / t_old / 1e6, t_new, w_bytes / t_new / 1e6);
            }
            std::printf("\n");
        }
    }
    std::printf(failures ? "FAILED\n" : "ALL GEMV WIDE CHECKS PASSED\n");
    return failures ? 1 : 0;
}
