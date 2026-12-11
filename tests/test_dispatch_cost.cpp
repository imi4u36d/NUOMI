// Measures the real per-dispatch launch cost on this GPU and ranks the T=6
// decode step's dispatch groups by how much fixed launch cost they carry.
//
// The number this resolves: analysts counted ~980 dispatches/step and assumed
// ~9 us each; bench_m5 suggested 2.5-3 us for a tiny call. That 4x gap decides
// whether merging matters. We measure it three ways:
//   1. N identical tiny add_f32 dispatches (1 threadgroup, 32 elements) in one
//      command buffer, N = 1..5000. Marginal slope = per-dispatch cost; the
//      small-N t/N values are inflated by command-buffer/startup overhead.
//   2. N k_add(1024) dispatches over disjoint slices of one big buffer, versus
//      one dispatch over N*1024 elements: identical total work, so the delta is
//      pure launch overhead. This also gives the merge crossover.
//   3. Work scaling: per-dispatch time at fixed N=1000 for 1024..65536
//      elements. The intercept is the GPU-side launch cost free of CPU encode
//      stalls (the bigger kernels make the GPU the bottleneck).
//
// Group counts below are read off src/qwen4_model.cpp:forward_gpu_core for
// T=6 with the shipped config (E=2048, HC=4, LR=256, 40 layers, 30 GDN + 10
// QSA, MoE 256 experts top-8, plain non-mm/non-iq3s-fused MoE path). The
// k_matmul M=6 M4-split (2 dispatches of 3 rows) is the dominant multiplier.
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace nuomi;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

// Least-squares slope of y vs x.
double slope(const std::vector<double>& x, const std::vector<double>& y) {
    const size_t n = std::min(x.size(), y.size());
    if (n < 2) return 0.0;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (size_t i = 0; i < n; ++i) {
        sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i];
    }
    const double den = static_cast<double>(n) * sxx - sx * sx;
    return std::fabs(den) < 1e-12 ? 0.0 : (static_cast<double>(n) * sxy - sx * sy) / den;
}

struct BatchStat {
    double gpu_us = 0.0;   // GPUStart..GPUEnd of the whole batch (median)
    double enc_us = 0.0;   // CPU time to encode the dispatches only (median)
    double wall_us = 0.0;  // encode + finish + wait (median)
};

// One measured batch: begin, let the caller encode `n` dispatches, then
// end+wait. The encode lambda decides what each dispatch writes.
template <typename EncodeFn>
BatchStat measure_batch(MetalContext& ctx, int n, bool concurrent, int reps, EncodeFn&& encode) {
    std::vector<double> gpu, enc, wall;
    gpu.reserve(reps); enc.reserve(reps); wall.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        ctx.begin_batch(concurrent);
        auto t0 = Clock::now();
        encode(n);
        const double e = us_since(t0);
        ctx.end_batch_and_wait();
        const double w = us_since(t0);
        gpu.push_back(ctx.last_gpu_ms() * 1000.0);
        enc.push_back(e);
        wall.push_back(w);
    }
    BatchStat s;
    s.gpu_us = median(gpu);
    s.enc_us = median(enc);
    s.wall_us = median(wall);
    return s;
}

int reps_for(int n) {
    if (n >= 5000) return 9;
    if (n >= 1000) return 11;
    return 15;
}

struct TinyCurveRow {
    int n;
    BatchStat s;
};

// T=6 profile, one row per dispatch group (see the header comment for the
// source). count is dispatches per step; gx/gy are the per-dispatch grid;
// out_bytes is the bytes the group's dispatches write per step. `removable`
// is how many of those dispatches a shape-level merge can delete, and why.
struct GroupRow {
    const char* name;
    int count;
    const char* grid;
    const char* tg;
    double out_bytes;      // per step
    int removable;
    const char* merge_note;
};

const GroupRow kGroups[] = {
    // HC: post-combine 2/layer, down 2/layer, up 2/layer, plus one grouped
    // RMSNorm at layer 0 (every later attention mix reuses the post-combine's
    // fused norm; the final head mix is fused by all_logits=T at verify).
    {"HC post-combine fused", 80, "4x6x1", "256", 80 * 245760.0, 0,
     "already fused add_shared+norm; two per layer sit on either side of the block"},
    {"HC down_inject_silu",   80, "130x6x1", "512", 80 * 6240.0,   0,
     "consumer of post-combine xn; fusing into the post-combine prologue costs more L2 than it saves"},
    {"HC up_pre_gated_mean",  80, "256x6x1", "128", 80 * 49152.0,  0,
     "consumer of down output; one dependent dispatch chain"},
    {"HC grouped RMSNorm",     1, "4x6x1", "256", 49152.0,         0,
     "only layer 0 pays this; norm for later mixes is fused into post-combine"},
    // GDN (30 recurrent layers).
    {"GDN wqkv_z (gemv_m8)",  30, "1536x1x1", "128", 30 * 294912.0, 0,
     "single dispatch, 12k outputs; already the wide path"},
    {"GDN beta_alpha (M4 split)", 60, "32x1x1", "128", 30 * 1536.0, 30,
     "M=6 split into 2xM=3: one merged M6 GEMV removes 30 launches; the second weight read is L2-resident"},
    {"GDN conv1d+silu+l2norm", 30, "64x1x1", "128", 30 * 196608.0, 0,
     "consumer of wqkv; writes q/k/v, output feeds recurrent"},
    {"GDN recurrent r16",     30, "32x1x1", "512", 30 * 98304.0,  0,
     "depends on conv output and updates state; kernel already fuses gates+norm+gate"},
    {"GDN ssm_out (M4 split)", 60, "256x1x1", "128", 30 * 49152.0, 30,
     "M=6 split into 2xM=3: one merged M6 GEMV removes 30 launches; the second weight read is L2-resident"},
    // QSA (10 full-attention layers, dense path at n_kv <= top_k+kpool).
    {"QSA idx_k_proj (M4 split)", 20, "64x1x1", "128", 10 * 3072.0, 10,
     "same X and K as wq; fold into the wq dispatch or an M6 kernel"},
    {"QSA wq (gemv_m8)",      10, "1024x1x1", "128", 10 * 196608.0, 0,
     "single dispatch"},
    {"QSA wk (M4 split)",     20, "64x1x1", "128", 10 * 12288.0,  10,
     "M=6 split; merged M6 removes 10 launches"},
    {"QSA wv (M4 split)",     20, "64x1x1", "128", 10 * 12288.0,  10,
     "M=6 split; merged M6 removes 10 launches"},
    {"QSA prepare_qkv_rope",  10, "18x6x1", "256", 10 * 208896.0, 0,
     "depends on q/k/v projections"},
    {"QSA idx store_k",       10, "1x6x1", "128", 10 * 3400.0,    10,
     "both index ops depend on q/k/v; store_k can fold into prepare's per-token loop"},
    {"QSA idx pool_blocks",   10, "(n_pool-first)x1x1", "128", 10 * 1024.0, 10,
     "fold the pool update into store_k (same index cache, one barrier saved)"},
    {"QSA flash_attn_gate",   10, "16x6x1", "128", 10 * 98304.0,  0,
     "depends on prepare + selection"},
    {"QSA wo (M4 split)",     20, "256x1x1", "128", 10 * 49152.0, 10,
     "M=6 split; merged M6 removes 10 launches"},
    // MoE FFN (all 40 layers, plain per-(token,slot) path, sh_fused on).
    {"MoE router gate_inp (M4 split)", 80, "128x1x1", "128", 40 * 6144.0, 40,
     "same M=6 split; merged M6 router GEMV removes 40 launches (its 2 MB weight is L2-resident)"},
    {"MoE sh_gate_inp (8 KB vec)",     80, "1x1x1", "128", 40 * 24.0,   40,
     "N=1, 8 KB weight, split into 2 one-threadgroup dispatches; fold as an extra lane in sh gate_up"},
    {"MoE router topk_softmax",        40, "6x1x1", "32", 40 * 384.0,   0,
     "one threadgroup per token"},
    {"MoE sh gate_up_swiglu",          40, "64x6x1", "128", 40 * 12288.0, 0,
     "already fused gate+up+silu"},
    {"MoE expert gate_up_swiglu",      40, "64x8x6", "128", 40 * 98304.0, 0,
     "single dispatch over all (token,slot) pairs"},
    {"MoE sh_down (M4 split)",         80, "256x1x1", "128", 40 * 49152.0, 40,
     "M=6 split; merged M6 removes 40 launches. Can also sum into the MoE down output in one kernel"},
    {"MoE down_weighted",              40, "512x6x1", "256", 40 * 49152.0, 0,
     "single dispatch; sums the 8 expert slots"},
    // Output.
    {"Output projection (gemv_m8)",     1, "31040x1x1", "128", 5959680.0, 0,
     "single dispatch, 248k vocab"},
    {"Argmax stage1+stage2",            2, "256x6 / 6", "256", 96.0, 0,
     "two dispatches; a cross-threadgroup argmax would need a grid-wide sync"},
};

constexpr int kGroupCount = static_cast<int>(sizeof(kGroups) / sizeof(kGroups[0]));

// Merge candidates that are not a single group (shape-level changes).
struct MergeCandidate {
    const char* name;
    int removable_dispatches;
    const char* note;
};

const MergeCandidate kMerges[] = {
    {"M5..M8 single-dispatch GEMV instead of 2xM3 split", 220,
     "beta_alpha 30 + ssm_out 30 + idx_k 10 + wk 10 + wv 10 + wo 10 + router 40 + sh_down 40 + sh_gate_inp 40. "
     "L2 already absorbs the split's second weight read, so this buys launches, not DRAM"},
    {"Fold router/shared-expert scalar GEMV into sh gate_up", 40,
     "80 total, 40 beyond the M6 fix (N=1, K=2048 = 8 KB); it re-reads the same X as the sh GEMV"},
    {"Fold MoE sh_down into the expert down reduction", 40,
     "80 total, 40 beyond the M6 fix; both write T*E and are summed by the caller"},
    {"Fold GDN beta_alpha into the wqkv projection epilogue", 30,
     "60 total, 30 beyond the M6 fix; same X, K=2048, 64 extra rows on a 12288-row GEMV"},
    {"Fold QSA idx_k_proj into the wq dispatch / indexer prologue", 10,
     "20 total, 10 beyond the M6 fix; same X and K=2048, 128 extra rows on an 8192-row GEMV"},
    {"Fold QSA index store_k + pool into prepare_qkv_rope", 20,
     "one per-token pass writes both caches; removes one launch and one inter-op barrier per QSA layer"},
};

} // namespace

int main() {
    auto ctx_ptr = MetalContext::create();
    MetalContext& ctx = *ctx_ptr;
    const auto& info = ctx.device_info();
    std::printf("device: %s  (max working set %.1f GB)\n",
                info.name.c_str(), static_cast<double>(info.recommended_max_working_set_bytes) / 1e9);

    // ---- Buffers and pipelines ------------------------------------------------
    auto tiny_a = ctx.alloc_shared(32 * sizeof(float), true);
    auto tiny_b = ctx.alloc_shared(32 * sizeof(float), true);
    auto tiny_d = ctx.alloc_shared(32 * sizeof(float), true);
    auto hot_a = ctx.alloc_shared(65536 * sizeof(float), true);
    auto hot_b = ctx.alloc_shared(65536 * sizeof(float), true);
    auto hot_d = ctx.alloc_shared(65536 * sizeof(float), true);
    constexpr int kMaxN = 5000;
    constexpr uint32_t kElemsPerDispatch = 1024;
    const size_t big_elems = static_cast<size_t>(kMaxN) * kElemsPerDispatch;
    auto big_a = ctx.alloc_shared(big_elems * sizeof(float), false);
    auto big_b = ctx.alloc_shared(big_elems * sizeof(float), false);
    auto big_d = ctx.alloc_shared(big_elems * sizeof(float), false);
    std::memset(big_a->cpu_ptr, 0x3c, big_a->length);
    std::memset(big_b->cpu_ptr, 0x3d, big_b->length);

    void* pso_add = ctx.get_pipeline("add_f32");
    void* pso_silu = ctx.get_pipeline("silu_mul_f32");

    // A tiny dispatch: one 256-thread threadgroup, 32 live elements.
    auto dispatch_tiny = [&](MetalContext& c) {
        uint32_t count = 32;
        MetalBufferView b[3] = {{tiny_a.get(), 0}, {tiny_b.get(), 0}, {tiny_d.get(), 0}};
        c.dispatch_grid_pso(pso_add, 1, 1, 1, 256, 1, 1, b, 3, &count, sizeof(count), 3);
    };
    // k_add(1024) over the given buffer-relative element offset.
    auto dispatch_add = [&](MetalContext& c, uint32_t count, size_t elem_off) {
        MetalBufferView b[3] = {
            {hot_a.get(), elem_off * sizeof(float)},
            {hot_b.get(), elem_off * sizeof(float)},
            {hot_d.get(), elem_off * sizeof(float)}};
        c.dispatch_grid_pso(pso_add, (count + 255u) / 256u, 1, 1, 256, 1, 1,
                            b, 3, &count, sizeof(count), 3);
    };

    // ---- Warm-up: lock GPU clocks and compile/prime pipelines -----------------
    for (int w = 0; w < 8; ++w) {
        ctx.begin_batch(false);
        for (int i = 0; i < 2000; ++i) dispatch_tiny(ctx);
        ctx.end_batch_and_wait();
    }
    for (int w = 0; w < 6; ++w) {
        ctx.begin_batch(false);
        for (int i = 0; i < 256; ++i) dispatch_add(ctx, 65536, 0);
        ctx.end_batch_and_wait();
    }

    // ---- 1. Tiny-dispatch curve ----------------------------------------------
    const int kSweep[] = {1, 2, 4, 8, 10, 16, 32, 64, 128, 256, 512, 1000, 2000, 5000};
    auto tiny_sweep = [&](int reps) {
        std::vector<TinyCurveRow> out;
        for (int n : kSweep) {
            BatchStat s = measure_batch(ctx, n, false, reps, [&](int nn) {
                for (int i = 0; i < nn; ++i) dispatch_tiny(ctx);
            });
            out.push_back({n, s});
        }
        return out;
    };
    // DVFS: the GPU boosts after sustained work, and the early, short batches
    // would otherwise report 1.0-1.2 us/disp while the steady-state slope is
    // 0.84. Probe the same 1000-dispatch batch until two measurements agree
    // within 3% (each probe is ~3 ms of GPU work), then throw away one full
    // sweep so the measured pass starts on a boosted clock.
    double clock_probe_us = 0.0;
    for (int attempt = 0; attempt < 40; ++attempt) {
        BatchStat probe = measure_batch(ctx, 1000, false, 3, [&](int nn) {
            for (int i = 0; i < nn; ++i) dispatch_tiny(ctx);
        });
        const double v = probe.gpu_us;
        if (clock_probe_us > 0.0 && std::fabs(v - clock_probe_us) <= 0.03 * clock_probe_us) {
            clock_probe_us = v;
            break;
        }
        clock_probe_us = v;
    }
    (void)tiny_sweep(2);  // discarded warm sweep (including the 5000-dispatch point)

    std::vector<TinyCurveRow> tiny_curve;
    std::printf("\n[1] tiny add_f32, 1 threadgroup x 256 threads (32 live elements), serial encoder\n");
    std::printf("    clock probe (N=1000 batch): %.1f us\n", clock_probe_us);
    std::printf("    N      GPU us/batch   us/disp(t/N)   marginal us/disp   CPU-encode us/disp\n");
    int prev_n = 0;
    double prev_gpu = 0.0;
    for (int n : kSweep) {
        BatchStat s = measure_batch(ctx, n, false, reps_for(n), [&](int nn) {
            for (int i = 0; i < nn; ++i) dispatch_tiny(ctx);
        });
        tiny_curve.push_back({n, s});
        const double mean = s.gpu_us / n;
        const double marginal = (n > prev_n) ? (s.gpu_us - prev_gpu) / (n - prev_n) : 0.0;
        std::printf("  %5d   %10.1f   %12.3f   %16.3f   %16.3f\n",
                    n, s.gpu_us, mean, marginal, s.enc_us / n);
        prev_n = n;
        prev_gpu = s.gpu_us;
    }

    // Slope over the launch-dominated N=100..5000 range (excludes intercept).
    std::vector<double> sx, sy;
    for (const auto& r : tiny_curve) {
        if (r.n >= 100) { sx.push_back(r.n); sy.push_back(r.s.gpu_us); }
    }
    const double tiny_slope_us = slope(sx, sy);
    std::vector<double> sx_enc, sy_enc, sx_wall, sy_wall;
    for (const auto& r : tiny_curve) {
        if (r.n >= 100) {
            sx_enc.push_back(r.n); sy_enc.push_back(r.s.enc_us);
            sx_wall.push_back(r.n); sy_wall.push_back(r.s.wall_us);
        }
    }
    const double tiny_encode_us = slope(sx_enc, sy_enc);
    const double tiny_wall_us = slope(sx_wall, sy_wall);
    const double tiny_n1000 = [&] {
        for (const auto& r : tiny_curve) if (r.n == 1000) return r.s.gpu_us / 1000.0;
        return 0.0;
    }();
    std::printf("  fine: GPU slope(100..5000) = %.3f us/disp, CPU-encode slope = %.3f us/disp, "
                "wall slope = %.3f us/disp, t(1000)/1000 = %.3f us/disp\n",
                tiny_slope_us, tiny_encode_us, tiny_wall_us, tiny_n1000);

    // Same N=1000 with the concurrent encoder the T=6 path actually uses.
    BatchStat tiny_conc = measure_batch(ctx, 1000, true, 11, [&](int nn) {
        for (int i = 0; i < nn; ++i) dispatch_tiny(ctx);
    });
    const double tiny_conc_us = tiny_conc.gpu_us / 1000.0;
    std::printf("  concurrent encoder, N=1000: %.3f us/disp GPU, %.3f us/disp CPU-encode (barrier-free chain)\n",
                tiny_conc_us, tiny_conc.enc_us / 1000.0);
    // The T=6 path is concurrent but every dependency edge gets memory_barrier.
    // That is the configuration the step actually pays for.
    BatchStat tiny_bar = measure_batch(ctx, 1000, true, 11, [&](int nn) {
        for (int i = 0; i < nn; ++i) {
            dispatch_tiny(ctx);
            ctx.memory_barrier();
        }
    });
    std::printf("  concurrent + memory_barrier per dispatch, N=1000: %.3f us/disp GPU, %.3f us/disp CPU-encode\n",
                tiny_bar.gpu_us / 1000.0, tiny_bar.enc_us / 1000.0);

    // Pipeline-switch cost: alternate two different PSOs (the engine never
    // issues two identical pipelines in a row on this path).
    BatchStat alt = measure_batch(ctx, 1000, false, 11, [&](int nn) {
        uint32_t count = 32;
        MetalBufferView b[3] = {{tiny_a.get(), 0}, {tiny_b.get(), 0}, {tiny_d.get(), 0}};
        for (int i = 0; i < nn; ++i) {
            void* pso = (i & 1) ? pso_silu : pso_add;
            ctx.dispatch_grid_pso(pso, 1, 1, 1, 256, 1, 1, b, 3, &count, sizeof(count), 3);
        }
    });
    std::printf("  alternating 2 pipelines, N=1000: %.3f us/disp GPU, %.3f us/disp CPU-encode "
                "(vs same-pipeline %.3f)\n",
                alt.gpu_us / 1000.0, alt.enc_us / 1000.0, tiny_encode_us);

    // ---- 2. k_add(1024) chain vs one merged dispatch --------------------------
    std::printf("\n[2] k_add on 1024 floats over disjoint slices vs one dispatch over N*1024\n");
    std::printf("    N    chain GPU us   merged GPU us   chain/t/N   merged/t/N   GPU saved us   chain CPU us/disp\n");
    struct Pair { int n; double chain_gpu, merged_gpu; };
    std::vector<Pair> pairs;
    for (int n : kSweep) {
        BatchStat chain = measure_batch(ctx, n, false, reps_for(n), [&](int nn) {
            for (int i = 0; i < nn; ++i) {
                MetalBufferView b[3] = {
                    {big_a.get(), static_cast<size_t>(i) * kElemsPerDispatch * sizeof(float)},
                    {big_b.get(), static_cast<size_t>(i) * kElemsPerDispatch * sizeof(float)},
                    {big_d.get(), static_cast<size_t>(i) * kElemsPerDispatch * sizeof(float)}};
                uint32_t count = kElemsPerDispatch;
                ctx.dispatch_grid_pso(pso_add, (count + 255u) / 256u, 1, 1, 256, 1, 1,
                                      b, 3, &count, sizeof(count), 3);
            }
        });
        const uint32_t total = static_cast<uint32_t>(static_cast<size_t>(n) * kElemsPerDispatch);
        BatchStat merged = measure_batch(ctx, n, false, reps_for(n), [&](int) {
            MetalBufferView b[3] = {{big_a.get(), 0}, {big_b.get(), 0}, {big_d.get(), 0}};
            ctx.dispatch_grid_pso(pso_add, (total + 255u) / 256u, 1, 1, 256, 1, 1,
                                  b, 3, &total, sizeof(total), 3);
        });
        pairs.push_back({n, chain.gpu_us, merged.gpu_us});
        std::printf("  %5d   %10.1f   %12.1f   %10.3f   %11.3f   %12.1f   %16.3f\n",
                    n, chain.gpu_us, merged.gpu_us, chain.gpu_us / n, merged.gpu_us / n,
                    chain.gpu_us - merged.gpu_us, chain.enc_us / n);
    }
    // Crossover: first N where one merged kernel beats the chain by >=5% and
    // >=2 us (below that both are timer/queue noise for a single launch).
    int crossover = -1;
    for (const auto& p : pairs) {
        if (p.n <= 1) continue;
        const double saved = p.chain_gpu - p.merged_gpu;
        if (saved >= 2.0 && saved >= 0.05 * p.chain_gpu) { crossover = p.n; break; }
    }
    std::printf("  crossover: N=%d (merged beats the split chain by >=5%% and >=2 us)\n", crossover);

    // ---- 3. Work-scaling intercept -------------------------------------------
    // Same hot buffers, N=1000 per point; per-dispatch GPU time = launch +
    // bandwidth * count. The C->0 intercept is the GPU launch cost unmasked by
    // CPU encode stalls (at 64K elements the GPU is the bottleneck).
    std::printf("\n[3] work scaling at N=1000, serial encoder (per-dispatch GPU us)\n");
    const uint32_t kCounts[] = {1024, 4096, 16384, 65536};
    std::vector<double> wx, wy;
    for (uint32_t count : kCounts) {
        BatchStat s = measure_batch(ctx, 1000, false, 9, [&](int nn) {
            uint32_t c = count;
            MetalBufferView b[3] = {{hot_a.get(), 0}, {hot_b.get(), 0}, {hot_d.get(), 0}};
            for (int i = 0; i < nn; ++i)
                ctx.dispatch_grid_pso(pso_add, (c + 255u) / 256u, 1, 1, 256, 1, 1,
                                      b, 3, &c, sizeof(c), 3);
        });
        const double per = s.gpu_us / 1000.0;
        wx.push_back(count); wy.push_back(per);
        std::printf("  count=%6u (grid %4u TG): %8.3f us/disp GPU, %7.3f us/disp CPU-encode\n",
                    count, (count + 255u) / 256u, per, s.enc_us / 1000.0);
    }
    // Fit per = launch + b*count, anchored on the two largest counts (GPU-bound).
    double launch_gpu_us = 0.0;
    if (wx.size() >= 2) {
        const double dx = wx.back() - wx[wx.size() - 2];
        const double dy = wy.back() - wy[wy.size() - 2];
        const double b = dx > 0 ? dy / dx : 0.0;
        launch_gpu_us = std::max(0.0, wy.back() - b * wx.back());
    }
    std::printf("  fitted GPU launch intercept: %.3f us/dispatch\n", launch_gpu_us);

    // Effective per-dispatch cost the step pays: GPU launch is what serializes;
    // CPU encode is hidden behind commit_and_continue every 8 layers as long as
    // one chunk's encode fits under its GPU time. Report both.
    const double gpu_launch_us = launch_gpu_us > 0.0 ? launch_gpu_us : tiny_slope_us;
    const double cpu_launch_us = tiny_encode_us;
    const double effective_us = std::max(gpu_launch_us, cpu_launch_us);

    // ---- 4. Ranked T=6 step table --------------------------------------------
    int total_dispatches = 0;
    double total_out_bytes = 0.0;
    for (const auto& g : kGroups) { total_dispatches += g.count; total_out_bytes += g.out_bytes; }

    std::printf("\n[4] T=6 step dispatch groups (40 layers: 30 GDN + 10 QSA, plain MoE path)\n");
    std::printf("    %d dispatches/step, %.1f MB written/step\n", total_dispatches,
                total_out_bytes / 1e6);
    std::printf("    dense QSA path (n_kv <= idx_top_k+kpool=2052). Past that it adds idx_q_proj (2),\n"
                "    score_pools (1) and select_cells (1) per QSA layer: +40 => %d dispatches/step.\n",
                total_dispatches + 40);
    std::printf("    fixed cost: %d x %.3f us = %.3f ms GPU launch; %.3f ms CPU encode\n",
                total_dispatches, gpu_launch_us,
                total_dispatches * gpu_launch_us / 1000.0,
                total_dispatches * cpu_launch_us / 1000.0);
    std::printf("    worst-case serialization (concurrent encoder + a memory_barrier before every\n"
                "    dispatch): %d x %.3f us = %.3f ms. Independent dispatches overlap (%.3f us),\n"
                "    so the real step sits between the two.\n",
                total_dispatches, tiny_bar.gpu_us / 1000.0,
                total_dispatches * (tiny_bar.gpu_us / 1000.0) / 1000.0, tiny_conc_us);

    std::vector<const GroupRow*> ranked;
    ranked.reserve(kGroupCount);
    for (const auto& g : kGroups) ranked.push_back(&g);
    std::sort(ranked.begin(), ranked.end(), [](const GroupRow* a, const GroupRow* b) {
        if (a->count != b->count) return a->count > b->count;   // count x same launch us
        return a->out_bytes > b->out_bytes;                     // deterministic ties
    });
    std::printf("\n    rank  group                              count   grid              tg   out/step  us/step merge removable\n");
    for (size_t i = 0; i < ranked.size(); ++i) {
        const GroupRow& g = *ranked[i];
        std::printf("    %4zu  %-34s %5d   %-16s %4s %8.0f KB %8.1f %5s %8d\n",
                    i + 1, g.name, g.count, g.grid, g.tg, g.out_bytes / 1024.0,
                    g.count * gpu_launch_us, g.removable > 0 ? "YES" : "-", g.removable);
    }
    std::printf("\n    mergeable by shape/type (removable launches):\n");
    for (const GroupRow& g : kGroups) {
        if (g.removable > 0)
            std::printf("      %-34s %3d -> %3d   %s\n", g.name, g.count, g.count - g.removable, g.merge_note);
    }
    std::printf("    not mergeable (dependency order or already fused), >25 dispatches/step:\n");
    for (const GroupRow& g : kGroups) {
        if (g.removable == 0 && g.count > 25)
            std::printf("      %-34s %s\n", g.name, g.merge_note);
    }

    // ---- 5. Merge plan -------------------------------------------------------
    struct MergeEst { const char* name; int removable; const char* note; double us; };
    std::vector<MergeEst> merges;
    for (const auto& m : kMerges) {
        merges.push_back({m.name, m.removable_dispatches, m.note,
                          m.removable_dispatches * effective_us});
    }
    std::sort(merges.begin(), merges.end(),
              [](const MergeEst& a, const MergeEst& b) { return a.us > b.us; });
    std::printf("\n[5] merge candidates (ranked by removed fixed cost at %.3f us/dispatch)\n",
                effective_us);
    for (size_t i = 0; i < merges.size(); ++i) {
        std::printf("  %zu. %-58s -%3d disp  %6.1f us  %5.1f%% of fixed\n     %s\n",
                    i + 1, merges[i].name, merges[i].removable, merges[i].us,
                    100.0 * merges[i].us / (total_dispatches * effective_us), merges[i].note);
    }
    int union_removable = 0;
    for (const auto& m : kMerges) union_removable += m.removable_dispatches;
    std::printf("  union (candidates above are already disjoint, baseline = M6 merge): "
                "%d dispatches, %.3f ms/step\n",
                union_removable, union_removable * effective_us / 1000.0);

    // ---- 6. ICB assessment (printed so the report is reproducible) -----------
    std::printf("\n[6] Metal Indirect Command Buffers\n");
    std::printf("  Blocker: every dispatch binds per-step state (kv_start, cache slot offsets,\n"
                "  T, n_pool, gemv push constants) and changes grid size. MTLIndirectComputeCommand\n"
                "  has no setBytes, so those values must live in argument buffers that are patched\n"
                "  on the CPU each step; grid dimensions are baked in unless indirect ranges are\n"
                "  used. Re-recording ~%d argument entries per step costs the same order as the\n"
                "  current encode path, so an ICB removes only the GPU-side command decode, which\n"
                "  this benchmark measures directly. ICB pays only if the whole 40-layer graph and\n"
                "  its buffers become step-invariant (fixed KV slots/positions), which the\n"
                "  sliding-window slot rotation prevents.\n", total_dispatches);

    const double step_ms = 17.6;  // measured T=6 verify step on this machine
    std::printf("\nsummary: GPU launch %.3f us/disp, CPU encode %.3f us/disp; "
                "%d dispatches/step => %.2f ms GPU (%.1f%% of the %.1f ms step) / %.2f ms CPU\n",
                gpu_launch_us, cpu_launch_us, total_dispatches,
                total_dispatches * gpu_launch_us / 1000.0,
                100.0 * total_dispatches * gpu_launch_us / 1000.0 / step_ms,
                step_ms, total_dispatches * cpu_launch_us / 1000.0);
    return 0;
}
