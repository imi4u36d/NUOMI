// MoE decode/verify kernels at M=8, top_k=8: fused in-kernel-dequant gate+up+
// SwiGLU and down+weighted, measured against the path the model runs today.
//
// IQ3_S is the dominant expert type in this model (27 of the layer census's
// gate/up tensors, 37 of its down tensors), so both stages use IQ3_S here
// (110 B / 256 values): 256 experts, ff 512, hidden 2048 — the shapes
// forward_gpu_core dispatches for T=8.
//
// Paths, all producing Y_act [M*top_k, ff] and Y [M, hidden]:
//   current  k_moe_gate_up_swiglu + k_moe_down_weighted        (macro GEMV)
//   fused    k_moe_iq3s_gate_up_swiglu + k_moe_iq3s_down_weighted
//            (shaders/nuomi_iq3s_moe.metal: warp dot8, 2x K unroll, SwiGLU and
//            the weighted slot reduce folded in)
//   c16      k_moe_iq3s_gu_c16 + k_moe_iq3s_dn_c16
//            (shaders/nuomi_iq3s_gemm.metal: four output columns per warp with
//            the activation row kept in registers, 16 columns per threadgroup)
//
// Diagnostics that pin down where the time goes:
//   fused_gu/dn, c16_gu/dn   the two stages measured separately
//   probe_gu                 the same gate+up weight bytes streamed with uint4
//                            loads and no decode: the memory ceiling
//   same                     every selection hits one expert, so the weights
//                            stay in cache: the decode floor with no DRAM cost
//
// Every path is checked against a double-precision CPU reference that
// dequantizes the same blocks, timed cold (512 MB streamed between reps so the
// expert weights are evicted, as in a real step over 2.6 GB of experts) with a
// paired new/current ratio inside one run, and run five times with an FNV hash
// over both outputs to prove the result is deterministic.
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace nuomi;

namespace {

constexpr uint32_t E    = 256;  // experts
constexpr uint32_t TOPK = 8;
constexpr uint32_t FF   = 512;  // n_ff_exp  (gate/up output, down input)
constexpr uint32_t H    = 2048; // n_embd    (gate/up input, down output)
constexpr uint32_t MAXM = 8;
constexpr uint32_t POOL = 57;   // realistic pool of popular experts

struct Rng {
    uint64_t s;
    float operator()() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (static_cast<int32_t>(s >> 40) - 8388608) / 8388608.0f;
    }
    uint32_t below(uint32_t n) {
        return static_cast<uint32_t>((operator()() + 1.0f) * 0.5f * double(n)) % n;
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

float silu(float g) { return g / (1.0f + std::exp(-g)); }

// Streams 512 MB so the repeatedly measured expert weights are evicted; a real
// decode step streams ~2.6 GB of experts and never finds them warm.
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
    for (int i = 0; i < 9; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); fn(); ctx.end_batch_and_wait();
        reps.push_back(ctx.last_gpu_ms());
    }
    return median(reps);
}

// Alternates two paths inside one run; returns median(new/current) (< 1 faster).
template <typename A, typename B>
double paired_ratio(MetalContext& ctx, Flusher& flush, A&& a, B&& b) {
    for (int i = 0; i < 2; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); a(); ctx.end_batch_and_wait();
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); b(); ctx.end_batch_and_wait();
    }
    std::vector<double> ratios;
    for (int i = 0; i < 9; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); a(); ctx.end_batch_and_wait();
        const double ta = ctx.last_gpu_ms();
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); b(); ctx.end_batch_and_wait();
        ratios.push_back(ctx.last_gpu_ms() / ta);
    }
    return median(ratios);
}

struct AlignedMax {
    double abs = 0.0, rel = 0.0, diff2 = 0.0, ref2 = 0.0;
    void add(const float* got, const std::vector<float>& ref, double floor) {
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs(double(got[i]) - double(ref[i]));
            abs = std::max(abs, d);
            rel = std::max(rel, d / (std::fabs(double(ref[i])) + floor));
            diff2 += d * d;
            ref2 += double(ref[i]) * double(ref[i]);
        }
    }
    double norm() const { return ref2 > 0 ? std::sqrt(diff2 / ref2) : 0.0; }
};

uint64_t hash_floats(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, p + i, 4);
        h = (h ^ u) * 1099511628211ull;
    }
    return h;
}

struct Case {
    const char* name;
    bool check = true;
    std::vector<uint32_t> ids;
    std::vector<float> wts;
    size_t n_uniq = 0;
};

} // namespace

int main() {
    const size_t rb_gu = ggml_row_size(GGMLType::IQ3_S, H); // 880 B
    const size_t rb_dn = ggml_row_size(GGMLType::IQ3_S, FF); // 220 B
    const size_t stride_gu = rb_gu * FF;                     // expert stride
    const size_t stride_dn = rb_dn * H;

    // ---- weights: random floats quantized into the real block layouts ----
    std::vector<uint8_t> wg(E * stride_gu), wu(E * stride_gu), wd(E * stride_dn);
    {
        const uint32_t nth = std::max(2u, std::thread::hardware_concurrency());
        std::vector<std::thread> th;
        for (uint32_t t = 0; t < nth; ++t) {
            th.emplace_back([&, t] {
                Rng rng{0x9E3779B97F4A7C15ull + 0xD1342548C66A3B45ull * (t + 1)};
                std::vector<float> wf(H);
                const size_t total = size_t(E) * FF;
                for (size_t i = total * t / nth; i < total * (t + 1) / nth; ++i) {
                    const uint32_t e = uint32_t(i / FF), n = uint32_t(i % FF);
                    for (uint32_t k = 0; k < H; ++k) wf[k] = rng();
                    quantize_row(GGMLType::IQ3_S, wf.data(),
                                 wg.data() + size_t(e) * stride_gu + size_t(n) * rb_gu, H);
                    for (uint32_t k = 0; k < H; ++k) wf[k] = rng();
                    quantize_row(GGMLType::IQ3_S, wf.data(),
                                 wu.data() + size_t(e) * stride_gu + size_t(n) * rb_gu, H);
                }
            });
            th.emplace_back([&, t] {
                Rng rng{0x243F6A8885A308D3ull + 0x106C485A9AB7C3D1ull * (t + 1)};
                std::vector<float> wf(FF);
                const size_t total = size_t(E) * H;
                for (size_t i = total * t / nth; i < total * (t + 1) / nth; ++i) {
                    const uint32_t e = uint32_t(i / H), n = uint32_t(i % H);
                    for (uint32_t k = 0; k < FF; ++k) wf[k] = rng();
                    quantize_row(GGMLType::IQ3_S, wf.data(),
                                 wd.data() + size_t(e) * stride_dn + size_t(n) * rb_dn, FF);
                }
            });
        }
        for (auto& j : th) j.join();
    }

    auto ctx = MetalContext::create();
    std::printf("device: %s  peak ~%.0f GB/s\n", ctx->device_info().name.c_str(),
                ctx->measure_uma_bandwidth_gbps());
    auto mk = [&](const std::vector<uint8_t>& h) {
        auto b = ctx->alloc_shared(h.size());
        std::memcpy(b->cpu_ptr, h.data(), h.size());
        return b;
    };
    auto dev_wg = mk(wg), dev_wu = mk(wu), dev_wd = mk(wd);
    std::vector<float> xh(size_t(MAXM) * H);
    {
        Rng rng{0x5BF03635CEC4F823ull};
        for (float& v : xh) v = rng();
    }
    auto dev_x = ctx->alloc_shared(xh.size() * 4);
    std::memcpy(dev_x->cpu_ptr, xh.data(), xh.size() * 4);
    auto dev_ids = ctx->alloc_shared(size_t(MAXM) * TOPK * 4, true);
    auto dev_wts = ctx->alloc_shared(size_t(MAXM) * TOPK * 4, true);
    auto dev_yact = ctx->alloc_shared(size_t(MAXM) * TOPK * FF * 4);
    auto dev_y = ctx->alloc_shared(size_t(MAXM) * H * 4);
    auto dev_probe = ctx->alloc_shared(size_t(MAXM) * TOPK * 4);
    auto V = [](const std::shared_ptr<MetalBuffer>& b) { return MetalBufferView{b.get(), 0}; };
    Flusher flush;
    flush.init(*ctx, 512ull << 20);

    const uint32_t stride_gu_u = uint32_t(stride_gu), stride_dn_u = uint32_t(stride_dn);
    const uint32_t M = MAXM;

    // ---- cases: real pool, spread, and the all-cache decode floor ----
    std::vector<Case> cases;
    for (bool real : {true, false}) {
        Case c;
        c.name = real ? "real" : "spread";
        c.ids.resize(size_t(M) * TOPK);
        c.wts.resize(size_t(M) * TOPK);
        std::vector<uint32_t> pool(E);
        std::iota(pool.begin(), pool.end(), 0u);
        std::shuffle(pool.begin(), pool.end(), std::default_random_engine(real ? 7u : 11u));
        if (real) pool.resize(POOL);
        Rng rng{real ? 0xA5A5F00D1234567ull : 0xBEEF5EED0BADF00Dull};
        std::vector<char> taken(E, 0);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<uint32_t> pick;
            while (pick.size() < TOPK) {
                const uint32_t e = pool[rng.below(uint32_t(pool.size()))];
                if (!real) {
                    if (taken[e]) continue;
                    taken[e] = 1;
                }
                if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
            }
            for (uint32_t s = 0; s < TOPK; ++s) {
                c.ids[size_t(m) * TOPK + s] = pick[s];
                c.wts[size_t(m) * TOPK + s] = std::fabs(rng()) + 0.05f;
            }
        }
        std::vector<uint32_t> sorted = c.ids;
        std::sort(sorted.begin(), sorted.end());
        c.n_uniq = size_t(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
        cases.push_back(std::move(c));
    }
    {
        Case c;
        c.name = "same";
        c.check = false;
        c.ids.assign(size_t(M) * TOPK, 17u);
        c.wts.assign(size_t(M) * TOPK, 1.0f / float(TOPK));
        c.n_uniq = 1;
        cases.push_back(std::move(c));
    }

    int failures = 0;
    struct Row {
        const char* case_name;
        size_t n_uniq;
        double cur, fused, c16;
        double cur_gu, cur_dn, fused_gu, fused_dn, c16_gu, c16_dn, probe_gu;
    };
    std::vector<Row> rows;

    const double bytes_gu = double(M) * TOPK * 2.0 * double(stride_gu);
    const double bytes_dn = double(M) * TOPK * double(stride_dn);

    for (Case& c : cases) {
        std::memcpy(dev_ids->cpu_ptr, c.ids.data(), c.ids.size() * 4);
        std::memcpy(dev_wts->cpu_ptr, c.wts.data(), c.wts.size() * 4);

        // ---- CPU reference: same blocks dequantized, double accumulation ----
        std::vector<float> ref_act(size_t(M) * TOPK * FF), ref_y(size_t(M) * H, 0.f);
        {
            std::vector<std::thread> th;
            for (uint32_t m = 0; m < M; ++m) {
                th.emplace_back([&, m] {
                    std::vector<float> rowbuf(H), g(FF), u(FF), dnbuf(FF);
                    for (uint32_t s = 0; s < TOPK; ++s) {
                        const uint32_t e = c.ids[size_t(m) * TOPK + s];
                        for (uint32_t n = 0; n < FF; ++n) {
                            dequantize_row(GGMLType::IQ3_S,
                                           wg.data() + size_t(e) * stride_gu + size_t(n) * rb_gu,
                                           rowbuf.data(), H);
                            double acc = 0;
                            for (uint32_t k = 0; k < H; ++k) acc += double(rowbuf[k]) * xh[size_t(m) * H + k];
                            g[n] = float(acc);
                        }
                        for (uint32_t n = 0; n < FF; ++n) {
                            dequantize_row(GGMLType::IQ3_S,
                                           wu.data() + size_t(e) * stride_gu + size_t(n) * rb_gu,
                                           rowbuf.data(), H);
                            double acc = 0;
                            for (uint32_t k = 0; k < H; ++k) acc += double(rowbuf[k]) * xh[size_t(m) * H + k];
                            u[n] = float(acc);
                        }
                        for (uint32_t n = 0; n < FF; ++n)
                            ref_act[(size_t(m) * TOPK + s) * FF + n] = silu(g[n]) * u[n];
                    }
                    float* y = ref_y.data() + size_t(m) * H;
                    for (uint32_t s = 0; s < TOPK; ++s) {
                        const uint32_t e = c.ids[size_t(m) * TOPK + s];
                        const float* xa = ref_act.data() + (size_t(m) * TOPK + s) * FF;
                        for (uint32_t n = 0; n < H; ++n) {
                            dequantize_row(GGMLType::IQ3_S,
                                           wd.data() + size_t(e) * stride_dn + size_t(n) * rb_dn,
                                           dnbuf.data(), FF);
                            double acc = 0;
                            for (uint32_t k = 0; k < FF; ++k) acc += double(dnbuf[k]) * xa[k];
                            y[n] += float(double(c.wts[size_t(m) * TOPK + s]) * acc);
                        }
                    }
                });
            }
            for (auto& j : th) j.join();
        }
        double rms_act = 0, rms_y = 0;
        for (float v : ref_act) rms_act += double(v) * v;
        for (float v : ref_y) rms_y += double(v) * v;
        rms_act = std::sqrt(rms_act / ref_act.size());
        rms_y = std::sqrt(rms_y / ref_y.size());

        // ---- paths ----
        auto cur_gu = [&](uint32_t m) {
            k_moe_gate_up_swiglu(*ctx, GGMLType::IQ3_S, V(dev_x), V(dev_wg), V(dev_wu), V(dev_ids),
                                 V(dev_yact), m, FF, H, TOPK, stride_gu_u);
        };
        auto cur_dn = [&](uint32_t m) {
            k_moe_down_weighted(*ctx, GGMLType::IQ3_S, V(dev_yact), V(dev_wd), V(dev_ids), V(dev_wts),
                                V(dev_y), m, H, FF, TOPK, stride_dn_u);
        };
        auto cur = [&](uint32_t m) { cur_gu(m); ctx->memory_barrier(); cur_dn(m); };
        auto fused_gu = [&](uint32_t m) {
            k_moe_iq3s_gate_up_swiglu(*ctx, V(dev_x), V(dev_wg), V(dev_wu), V(dev_ids), V(dev_yact),
                                      m, FF, H, TOPK, E, stride_gu_u);
        };
        auto fused_dn = [&](uint32_t m) {
            k_moe_iq3s_down_weighted(*ctx, V(dev_yact), V(dev_wd), V(dev_ids), V(dev_wts), V(dev_y),
                                     m, H, FF, TOPK, stride_dn_u);
        };
        auto fused = [&](uint32_t m) { fused_gu(m); ctx->memory_barrier(); fused_dn(m); };
        auto c16_gu = [&](uint32_t m) {
            k_moe_iq3s_gu_c16(*ctx, V(dev_x), V(dev_wg), V(dev_wu), V(dev_ids), V(dev_yact),
                              m, FF, H, TOPK, stride_gu_u);
        };
        auto c16_dn = [&](uint32_t m) {
            k_moe_iq3s_dn_c16(*ctx, V(dev_yact), V(dev_wd), V(dev_ids), V(dev_wts), V(dev_y),
                              m, H, FF, TOPK, stride_dn_u);
        };
        auto c16 = [&](uint32_t m) { c16_gu(m); ctx->memory_barrier(); c16_dn(m); };
        auto probe = [&](uint32_t m) {
            k_moe_probe_stream(*ctx, V(dev_wg), V(dev_wu), V(dev_ids), V(dev_probe), m, FF, H, TOPK,
                               stride_gu_u);
        };

        struct Path {
            const char* name;
            std::function<void(uint32_t)> fn;
            bool check;
            double bytes;
        };
        std::vector<Path> paths = {
            {"current", cur, true, bytes_gu + bytes_dn},
            {"fused", fused, true, bytes_gu + bytes_dn},
            {"c16", c16, true, bytes_gu + bytes_dn},
            {"cur_gu", cur_gu, false, bytes_gu},
            {"cur_dn", cur_dn, false, bytes_dn},
            {"fused_gu", fused_gu, false, bytes_gu},
            {"fused_dn", fused_dn, false, bytes_dn},
            {"c16_gu", c16_gu, false, bytes_gu},
            {"c16_dn", c16_dn, false, bytes_dn},
            {"probe_gu", probe, false, bytes_gu},
        };

        const double floor_act = 0.02 * rms_act, floor_y = 0.02 * rms_y;
        std::printf("\nrows=%u %-6s n_uniq=%2zu/%u  gate+up %.1f MB  down %.1f MB\n", M, c.name, c.n_uniq,
                    M * TOPK, double(M * TOPK) * double(stride_gu) * 2 / 1e6,
                    double(M * TOPK) * double(stride_dn) / 1e6);
        for (Path& p : paths) {
            std::vector<uint64_t> hashes;
            AlignedMax err_act, err_y;
            for (int rep = 0; rep < 5; ++rep) {
                ctx->begin_batch(true);
                p.fn(M);
                ctx->end_batch_and_wait();
                hashes.push_back(hash_floats(static_cast<const float*>(dev_yact->cpu_ptr),
                                             size_t(M) * TOPK * FF) ^
                                 hash_floats(static_cast<const float*>(dev_y->cpu_ptr), size_t(M) * H));
                if (rep == 0 && p.check) {
                    err_act.add(static_cast<const float*>(dev_yact->cpu_ptr), ref_act, floor_act);
                    err_y.add(static_cast<const float*>(dev_y->cpu_ptr), ref_y, floor_y);
                }
            }
            const bool stable = std::all_of(hashes.begin(), hashes.end(),
                                            [&](uint64_t h) { return h == hashes[0]; });
            if (!stable) failures++;
            if (p.check) {
                std::printf("  %-8s act max %.2e norm %.1e | y max %.2e norm %.1e | hash %016llx %s\n", p.name,
                            err_act.abs, err_act.norm(), err_y.abs, err_y.norm(),
                            (unsigned long long)hashes[0], stable ? "stable" : "UNSTABLE");
                if (err_act.norm() >= 1e-3 || err_y.norm() >= 1e-3) {
                    std::printf("  FAIL %s: normalized error above 1e-3\n", p.name);
                    failures++;
                }
            } else {
                std::printf("  %-8s hash %016llx %s\n", p.name, (unsigned long long)hashes[0],
                            stable ? "stable" : "UNSTABLE");
            }
        }

        double ms[10] = {};
        for (size_t i = 0; i < paths.size(); ++i) {
            ms[i] = bench_cold(*ctx, flush, [&] { paths[i].fn(M); });
            double ratio = 1.0;
            if (paths[i].name != std::string("current"))
                ratio = paired_ratio(*ctx, flush, [&] { cur(M); }, [&] { paths[i].fn(M); });
            std::printf("  %-8s %.4f ms  %4.0f GB/s  ratio-vs-current %.3f\n", paths[i].name, ms[i],
                        paths[i].bytes / ms[i] / 1e6, ratio);
        }
        rows.push_back(Row{c.name, c.n_uniq, ms[0], ms[1], ms[2],
                           ms[3], ms[4], ms[5], ms[6], ms[7], ms[8], ms[9]});
    }

    std::printf("\n== summary (cold medians, ms per MoE layer) ==\n");
    for (const Row& r : rows)
        std::printf("%-6s n_uniq=%2zu/%u | current %.4f  fused %.4f (%.2fx)  c16 %.4f (%.2fx)\n",
                    r.case_name, r.n_uniq, M * TOPK, r.cur, r.fused, r.cur / r.fused, r.c16, r.cur / r.c16);
    const Row& same = rows.back();
    std::printf("\nstage split (ms) and the two floors that bound each path\n");
    for (const Row& r : rows) {
        const double mem = r.probe_gu + r.fused_dn;   // pure uint4 stream + the down stage
        const double dec = same.fused;                // the whole pair with the weights in cache
        std::printf("%-6s gu %.4f/%.4f/%.4f  dn %.4f/%.4f/%.4f (cur/fused/c16)"
                    "  | decode floor %.4f  memory floor %.4f  -> best possible %.2fx\n",
                    r.case_name, r.cur_gu, r.fused_gu, r.c16_gu, r.cur_dn, r.fused_dn, r.c16_dn, dec, mem,
                    r.cur / std::max(dec, mem));
    }
    std::printf("\n%s\n", failures ? "MOE TILE TEST FAILED" : "MOE TILE TEST PASSED");
    return failures ? 1 : 0;
}
