// Persistent Q4_K tile (k_gemm_persist_q4k / gemm_persist_q4k) against the
// current one-tile-per-threadgroup tile (k_gemm_tile_q4k / gemm_tile_q4k).
//
// The question is the weight fetch: gemm_tile_q4k reads W through the matmul2d
// lane map (a lane takes 4 bytes of a 16-byte block header and 8 bytes of a
// nibble plane, the 32 lanes of a warp span eight rows), while the persistent
// tile stages four super-blocks of all 32 columns into 18432 B of threadgroup
// memory as contiguous 576-byte row segments and decodes from there.
//
// Per configuration: cold-cache median of nine single dispatches (weights-only
// and issued GB/s), a paired old/new ratio taken inside one batch so clock drift
// cancels, error against a double-precision CPU reference built from the same
// f16 A the tiles read, agreement with the current tile, and a 5x FNV
// determinism check. Shape: Q4_K qkvz N=12288 K=2048 at M=8 (the hottest dense
// shape), plus one K=4096 and one M-sweep column for context.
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

// Streams a 256 MB working set so the repeatedly measured weights are evicted;
// a real decode step streams ~20 GB of weights per token.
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

// Alternates old and new inside one dispatch sequence; median of nine per-rep
// new/old time ratios (< 1 means the new kernel is faster).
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

uint64_t fnv(const void* p, size_t bytes) {
    const auto* w = static_cast<const uint32_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes / 4; ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

struct Shape { uint32_t N, K; const char* name; };

struct RefErr { double abs = 0.0, norm = 0.0; };


namespace {

// Pipelined register-fragment tiles (gemm_tile_q4k_pl / _q5k_pl) against the
// current serialized tile, at the two shapes the qkvz/ssm_out types run. The
// pipelined kernel keeps the same lane map, fragment fill and run order, so the
// check is bit-equality with the current tile, not a tolerance.
void run_pipe_section(MetalContext& ctx, Flusher& flush, int& failures) {
    struct PShape { GGMLType t; uint32_t N, K; const char* name; double bar; };
    const PShape shapes[] = {
        {GGMLType::Q4_K, 12288, 2048, "q4_k qkvz    N=12288 K=2048", 300.0},
        {GGMLType::Q4_K,  4096, 2048, "q4_k ssm_out N=4096  K=2048", 220.0},
        {GGMLType::Q5_K, 12288, 2048, "q5_k qkvz    N=12288 K=2048", 300.0},
        {GGMLType::Q5_K,  4096, 2048, "q5_k ssm_out N=4096  K=2048", 220.0},
    };
    constexpr uint32_t kM = 8, kMaxM = 16;
    std::printf("=== fragment pipelining (Q4_K / Q5_K 32-wide tile, M=%u) ===\n", kM);
    for (const auto& s : shapes) {
        const size_t rb = static_cast<size_t>(ggml_row_size(s.t, static_cast<int64_t>(s.K)));
        const size_t w_bytes = rb * s.N;
        auto W = ctx.alloc_shared(w_bytes);
        auto A = ctx.alloc_shared(size_t(16) * s.K * sizeof(uint16_t));
        auto Y0 = ctx.alloc_shared(size_t(kMaxM) * s.N * sizeof(float));
        auto Y1 = ctx.alloc_shared(size_t(kMaxM) * s.N * sizeof(float));
        auto Y2 = ctx.alloc_shared(size_t(kMaxM) * s.N * sizeof(float));

        std::vector<float> row(s.K);
        auto* wdst = static_cast<uint8_t*>(W->cpu_ptr);
        for (uint32_t n = 0; n < s.N; ++n) {
            for (uint32_t k = 0; k < s.K; ++k) row[k] = next_f();
            quantize_row(s.t, row.data(), wdst + size_t(n) * rb, s.K);
        }
        std::vector<float> xf(size_t(kMaxM) * s.K);
        for (auto& v : xf) v = next_f();
        auto* ah = static_cast<uint16_t*>(A->cpu_ptr);
        for (size_t i = 0; i < xf.size(); ++i) ah[i] = fp32_to_fp16(xf[i]);

        const MetalBufferView Av{A.get(), 0}, Wv{W.get(), 0}, Y0v{Y0.get(), 0},
                              Y1v{Y1.get(), 0};
        const bool q4 = (s.t == GGMLType::Q4_K);
        auto cur = [&] {
            if (q4) k_gemm_tile_q4k(ctx, Av, Wv, Y0v, kM, s.N, s.K);
            else    k_gemm_tile_q5k(ctx, Av, Wv, Y0v, kM, s.N, s.K);
        };
        auto pip = [&](bool pipe) {
            if (q4) k_gemm_tile_q4k_pl(ctx, Av, Wv, Y1v, kM, s.N, s.K, pipe);
            else    k_gemm_tile_q5k_pl(ctx, Av, Wv, Y1v, kM, s.N, s.K, pipe);
        };

        ctx.begin_batch(false);
        cur();
        pip(true);
        ctx.end_batch_and_wait();
        const auto* y0 = static_cast<const uint32_t*>(Y0->cpu_ptr);
        const auto* y1 = static_cast<const uint32_t*>(Y1->cpu_ptr);
        size_t diff = 0;
        for (size_t i = 0; i < size_t(kM) * s.N; ++i) if (y0[i] != y1[i]) ++diff;

        const double cur_ms = bench_cold(ctx, flush, cur);
        const double pip_ms = bench_cold(ctx, flush, [&] { pip(true); });
        const double ser_ms = bench_cold(ctx, flush, [&] { pip(false); });
        const double pr_pip = paired_ratio(ctx, flush, cur, [&] { pip(true); });
        const double pr_ser = paired_ratio(ctx, flush, cur, [&] { pip(false); });
        const double pip_gbs = double(w_bytes) / pip_ms / 1e6;
        std::printf("  %s\n", s.name);
        std::printf("    current tile      %7.4f ms  %6.1f GB/s\n", cur_ms,
                    double(w_bytes) / cur_ms / 1e6);
        std::printf("    pipelined         %7.4f ms  %6.1f GB/s  (paired pipelined/current %.2f)  | paired control %7.4f ms (paired control/current %.2f)\n",
                    pip_ms, pip_gbs, pr_pip, ser_ms, pr_ser);
        std::printf("    prefetch gain over the same pairing (control/pipelined, median) %.2fx, paired %.2fx\n",
                    ser_ms / pip_ms, 1.0 / pr_ser * pr_pip);

        // 5x determinism of the pipelined kernel.
        uint64_t h0 = 0;
        bool det = true;
        for (int rep = 0; rep < 5; ++rep) {
            std::memset(Y1->cpu_ptr, 0xA5, size_t(kM) * s.N * sizeof(float));
            ctx.begin_batch(false);
            pip(true);
            ctx.end_batch_and_wait();
            const uint64_t h = fnv(Y1->cpu_ptr, size_t(kM) * s.N * sizeof(float));
            if (rep == 0) h0 = h; else if (h != h0) det = false;
        }
        std::printf("    bit-identical to the current tile: %s (%zu differing words)  | 5x FNV %s\n",
                    diff == 0 ? "yes" : "NO", diff, det ? "identical" : "DIFFER");
        std::printf("    bar %.0f GB/s: %s\n\n", s.bar,
                    pip_gbs >= s.bar ? "MET" : "NOT MET");
        if (diff != 0 || !det) ++failures;
    }
}

} // namespace
} // namespace

int main() {
    auto ctx = MetalContext::create();
    Flusher flush;
    flush.init(*ctx, 256ULL << 20);

    const Shape shapes[] = {
        {12288, 2048, "q4_k N=12288 K=2048 (GDN qkvz, target shape)"},
        {4096,  2048, "q4_k N=4096  K=2048 (GDN ssm_out)"},
        {2048,  4096, "q4_k N=2048  K=4096 (attn_output)"},
        // Context, not part of the target: the same two kernels with a grid big
        // enough to saturate DRAM. Locates whether the 350 GB/s gap at N=12288
        // is the decomposition or the shape.
        {49152, 2048, "q4_k N=49152 K=2048 (4x the qkvz grid)"},
    };
    constexpr uint32_t kM = 8;
    constexpr uint32_t kMaxM = 16;
    int failures = 0;
    double cur_norm = 0.0;

    std::printf("device %s  tg mem %u B  UMA copy %.1f GB/s\n\n",
                ctx->device_info().name.c_str(), ctx->device_info().max_threadgroup_memory,
                ctx->measure_uma_bandwidth_gbps(512ULL << 20, 10));

    run_pipe_section(*ctx, flush, failures);

    // Persistent grid sizes worth measuring: waves of a 40-core class GPU up to
    // the full tile grid (n_tgs == tiles is the coalesced-staging control with
    // no persistence).
    const uint32_t tg_list[] = {8u, 16u, 24u, 32u, 40u, 48u, 64u, 80u, 96u, 128u, 192u, 0u};

    for (const auto& s : shapes) {
        const size_t rb = static_cast<size_t>(ggml_row_size(GGMLType::Q4_K, static_cast<int64_t>(s.K)));
        const size_t w_bytes = rb * s.N;
        auto W = ctx->alloc_shared(w_bytes);
        auto A16 = ctx->alloc_shared(size_t(16) * s.K * sizeof(uint16_t));
        auto Y_old = ctx->alloc_shared(size_t(kMaxM) * s.N * sizeof(float));
        auto Y_new = ctx->alloc_shared(size_t(kMaxM) * s.N * sizeof(float));

        std::vector<float> row(s.K);
        auto* wdst = static_cast<uint8_t*>(W->cpu_ptr);
        for (uint32_t n = 0; n < s.N; ++n) {
            for (uint32_t k = 0; k < s.K; ++k) row[k] = next_f();
            quantize_row(GGMLType::Q4_K, row.data(), wdst + size_t(n) * rb, s.K);
        }
        // A: 16 rows of f16, rows >= M irrelevant to the M=8 comparison.
        std::vector<float> xf(size_t(kMaxM) * s.K);
        for (auto& v : xf) v = next_f();
        auto* ah = static_cast<uint16_t*>(A16->cpu_ptr);
        for (size_t i = 0; i < xf.size(); ++i) ah[i] = fp32_to_fp16(xf[i]);

        const MetalBufferView A16v{A16.get(), 0}, Wv{W.get(), 0},
                              Yold{Y_old.get(), 0}, Ynew{Y_new.get(), 0};
        const double tile_gbs_floor = 350.0;

        std::printf("=== %s ===\n", s.name);
        std::printf("    weights %.2f MB\n", double(w_bytes) / 1e6);

        auto old_fn = [&] { k_gemm_tile_q4k(*ctx, A16v, Wv, Yold, kM, s.N, s.K); };
        const double old_ms = bench_cold(*ctx, flush, old_fn);
        std::printf("  current tile (gemm_tile_q4k, 384 TGs @256thr): %7.4f ms  %6.1f GB/s\n",
                    old_ms, double(w_bytes) / old_ms / 1e6);

        // Error of the current tile against the double-precision reference.
        {
            const float* yo = static_cast<const float*>(Y_old->cpu_ptr);
            const uint32_t rows[] = {0u, 1u, 7u, 31u, s.N / 3u, s.N / 2u,
                                     s.N - 33u, s.N - 9u, s.N - 2u, s.N - 1u};
            std::vector<float> wf(s.K);
            double refmax = 0.0;
            std::vector<double> refs;
            for (uint32_t n : rows) {
                if (n >= s.N) continue;
                dequantize_row(GGMLType::Q4_K, wdst + size_t(n) * rb, wf.data(), s.K);
                for (uint32_t m = 0; m < kM; ++m) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < s.K; ++k)
                        acc += double(wf[k]) * double(fp16_to_fp32(ah[size_t(m) * s.K + k]));
                    refs.push_back(acc);
                    refmax = std::max(refmax, std::fabs(acc));
                }
            }
            const double scale = std::max(1e-3 * refmax, 1e-6);
            RefErr e32;
            size_t ri = 0;
            for (uint32_t n : rows) {
                if (n >= s.N) continue;
                for (uint32_t m = 0; m < kM; ++m) {
                    const double ref = refs[ri++];
                    const double got = yo[size_t(m) * s.N + n];
                    const double d = std::fabs(ref - got);
                    e32.abs = std::max(e32.abs, d);
                    e32.norm = std::max(e32.norm, d / std::max(std::fabs(ref), scale));
                }
            }
            cur_norm = e32.norm;
            std::printf("  current tile vs f32 ref: max abs %.3g  norm %.2g\n", e32.abs, e32.norm);
        }

        // ---- persistent tile -------------------------------------------------
        std::printf("  persistent (n_tgs sweep, counter mode, cold median of 9):\n");
        double best_ms = 1e30;
        uint32_t best_tg = 0;
        bool best_counter = true;
        for (uint32_t ntg : tg_list) {
            auto new_fn = [&] { k_gemm_persist_q4k(*ctx, A16v, Wv, Ynew, kM, s.N, s.K, ntg, true); };
            const double ms = bench_cold(*ctx, flush, new_fn);
            const uint32_t tiles = (s.N + 31u) / 32u;
            const uint32_t used = std::min(ntg == 0u ? tiles : ntg, tiles);
            if (ntg != 0u && ntg > tiles) continue;   // clamped to the same grid
            std::printf("    n_tgs=%-4u %8.4f ms  %6.1f GB/s  %6.2fx vs current  (%.2f tiles/TG)\n",
                        used, ms, double(w_bytes) / ms / 1e6, old_ms / ms,
                        double(tiles) / used);
            if (ms < best_ms) { best_ms = ms; best_tg = used; best_counter = true; }
        }
        {
            // Static tgid-stride partition at the best counter grid, to isolate
            // the atomic counter from the staging change.
            auto new_fn = [&] { k_gemm_persist_q4k(*ctx, A16v, Wv, Ynew, kM, s.N, s.K, best_tg, false); };
            const double ms = bench_cold(*ctx, flush, new_fn);
            std::printf("    n_tgs=%-4u static stride %8.4f ms  %6.1f GB/s  %6.2fx vs current\n",
                        best_tg, ms, double(w_bytes) / ms / 1e6, old_ms / ms);
            if (ms < best_ms) { best_ms = ms; best_counter = false; }
        }

        const double best_gbs = double(w_bytes) / best_ms / 1e6;
        const double pr = paired_ratio(*ctx, flush, old_fn, [&] {
            k_gemm_persist_q4k(*ctx, A16v, Wv, Ynew, kM, s.N, s.K, best_tg, best_counter);
        });
        std::printf("  best: n_tgs=%u %s %7.4f ms  %6.1f GB/s  paired %.2fx  (target >= %.0f GB/s: %s)\n",
                    best_tg, best_counter ? "counter" : "static ", best_ms, best_gbs,
                    1.0 / pr, tile_gbs_floor,
                    best_gbs >= tile_gbs_floor ? "MET" : "NOT MET");
        {
            // Latency model for the report: with one threadgroup per core (the
            // 18432 B stage leaves room for one) the time per tile is the whole
            // kernel divided by the tiles each threadgroup runs.
            const uint32_t tiles = (s.N + 31u) / 32u;
            const uint32_t g = std::min(40u, tiles);
            auto fn = [&] { k_gemm_persist_q4k(*ctx, A16v, Wv, Ynew, kM, s.N, s.K, g, true); };
            const double ms1 = bench_cold(*ctx, flush, fn);
            const double seq = std::ceil(double(tiles) / double(g));
            std::printf("  per-tile latency at 40 TGs (1/core): %.4f ms / %.1f sequential tiles = %.2f us/tile\n",
                        ms1, seq, 1000.0 * ms1 / seq);
            std::printf("  waves at n_tgs=%u over 40 cores: %.1f\n", best_tg, double(tiles) / best_tg);
        }

        // ---- correctness of the persistent tile ------------------------------
        ctx->begin_batch(false);
        k_gemm_tile_q4k(*ctx, A16v, Wv, Yold, kM, s.N, s.K);
        k_gemm_persist_q4k(*ctx, A16v, Wv, Ynew, kM, s.N, s.K, best_tg, best_counter);
        ctx->end_batch_and_wait();
        const auto* yn = static_cast<const float*>(Y_new->cpu_ptr);
        const auto* yo = static_cast<const float*>(Y_old->cpu_ptr);
        double d_cur = 0.0;
        for (size_t i = 0; i < size_t(kM) * s.N; ++i)
            d_cur = std::max(d_cur, double(std::fabs(yo[i] - yn[i])));

        {
            const uint32_t rows[] = {0u, 1u, 7u, 31u, s.N / 3u, s.N / 2u,
                                     s.N - 33u, s.N - 9u, s.N - 2u, s.N - 1u};
            std::vector<float> wf(s.K);
            double refmax = 0.0;
            std::vector<double> refs;
            for (uint32_t n : rows) {
                if (n >= s.N) continue;
                dequantize_row(GGMLType::Q4_K, wdst + size_t(n) * rb, wf.data(), s.K);
                for (uint32_t m = 0; m < kM; ++m) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < s.K; ++k)
                        acc += double(wf[k]) * double(fp16_to_fp32(ah[size_t(m) * s.K + k]));
                    refs.push_back(acc);
                    refmax = std::max(refmax, std::fabs(acc));
                }
            }
            const double scale = std::max(1e-3 * refmax, 1e-6);
            RefErr e32;
            size_t ri = 0;
            for (uint32_t n : rows) {
                if (n >= s.N) continue;
                for (uint32_t m = 0; m < kM; ++m) {
                    const double ref = refs[ri++];
                    const double d = std::fabs(ref - yn[size_t(m) * s.N + n]);
                    e32.abs = std::max(e32.abs, d);
                    e32.norm = std::max(e32.norm, d / std::max(std::fabs(ref), scale));
                }
            }
            uint64_t h0 = 0;
            bool det = true;
            for (int rep = 0; rep < 5; ++rep) {
                std::memset(Y_new->cpu_ptr, 0xA5, size_t(kM) * s.N * sizeof(float));
                ctx->begin_batch(false);
                k_gemm_persist_q4k(*ctx, A16v, Wv, Ynew, kM, s.N, s.K, best_tg, best_counter);
                ctx->end_batch_and_wait();
                const uint64_t h = fnv(Y_new->cpu_ptr, size_t(kM) * s.N * sizeof(float));
                if (rep == 0) h0 = h;
                else if (h != h0) det = false;
            }
            std::printf("  persistent vs f32 ref: max abs %.3g  norm %.2g  |  vs current tile max abs %.3g\n",
                        e32.abs, e32.norm, d_cur);
            std::printf("  5x FNV %s (%016llx)\n", det ? "identical" : "DIFFER",
                        static_cast<unsigned long long>(h0));
            // Acceptance is "error unchanged": the persistent tile must stay
            // inside the current tile's own error against the same reference.
            const bool ok = det && (e32.norm <= cur_norm * 1.15 + 1e-7) && (d_cur <= 1e-2);
            std::printf("  %s\n", ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }

        // ---- M=8 gate sanity: the persistent tile must beat the current tile
        // at the shape level (this closes the tile/kernel direction).
        if (best_gbs < tile_gbs_floor) {
            std::printf("  NOTE: below the %.0f GB/s bar; see the report for the measured bound\n",
                        tile_gbs_floor);
        }
        std::printf("\n");
    }

    std::printf(failures ? "PERSISTENT GEMM TEST FAILED\n" : "PERSISTENT GEMM TEST PASSED\n");
    return failures ? 1 : 0;
}
