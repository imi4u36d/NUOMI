// MoE decode-path vs expert-grouped-path microbenchmark on Qwen4 expert shapes
// (256 experts, top-8, ff 512, hidden 2048, IQ3_S weights).
//
// Paths (all produce Y_act [M*top_k, ff] and Y [M, hidden]):
//   swiglu   k_moe_gate_up_swiglu + k_moe_down_weighted      (forward_gpu_core at T=5..7)
//   gemv     k_moe_expert_gemv(fused gate_up) + k_split_2 + k_silu_mul + k_moe_down_weighted
//   gemv_r   gemv gate_up + split + silu + k_moe_expert_gemv(down, x_per_k) + k_moe_slots_reduce_weighted
//   grouped  k_moe_build_expert_groups + k_moe_gate_up_swiglu_grouped_x
//            + k_moe_down_slots_grouped_x + k_moe_slots_reduce_weighted
//
// Expert selections: "real" draws every (row, slot) from a pool of 57 popular
// experts (weights reused across rows); "worst" gives every (row, slot) a
// distinct expert spread over all 256. Both paths are checked against a CPU
// reference that dequantizes the same IQ3_S blocks (double accumulation).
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

constexpr uint32_t E    = 256;  // expert count
constexpr uint32_t TOPK = 8;
constexpr uint32_t FF   = 512;  // n_ff_exp
constexpr uint32_t H    = 2048; // n_embd
constexpr uint32_t KG   = H;    // gate/up input dim
constexpr uint32_t KD   = FF;   // down input dim
constexpr uint32_t ND   = H;    // down output dim
constexpr uint32_t MAXM = 8;
constexpr uint32_t POOL = 57;   // realistic "popular experts" pool

struct Rng {
    uint64_t s;
    float operator()() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (static_cast<int32_t>(s >> 40) - 8388608) / 8388608.0f;
    }
    uint32_t below(uint32_t n) { // uniform [0, n)
        return static_cast<uint32_t>((operator()() + 1.0f) * 0.5f * double(n)) % n;
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

float silu(float g) { return g / (1.0f + std::exp(-g)); }

} // namespace

int main() {
    const size_t rb_gu = ggml_row_size(GGMLType::IQ3_S, KG);
    const size_t rb_dn = ggml_row_size(GGMLType::IQ3_S, KD);
    const size_t stride_gu = rb_gu * FF;
    const size_t stride_gu2 = rb_gu * 2 * FF;
    const size_t stride_dn = rb_dn * ND;

    // ---- IQ3_S weights: random floats quantized with quantize_row ----
    std::vector<uint8_t> wg(E * stride_gu), wu(E * stride_gu), wgu(E * stride_gu2), wd(E * stride_dn);
    {
        const uint32_t nth = std::max(2u, std::thread::hardware_concurrency());
        std::vector<std::thread> th;
        for (uint32_t t = 0; t < nth; ++t) {
            th.emplace_back([&, t] {
                Rng rng{0x9E3779B97F4A7C15ull + 0xD1342548C66A3B45ull * (t + 1)};
                std::vector<float> wf(KG);
                const size_t total = size_t(E) * FF;
                for (size_t i = total * t / nth; i < total * (t + 1) / nth; ++i) {
                    const uint32_t e = static_cast<uint32_t>(i / FF), n = static_cast<uint32_t>(i % FF);
                    for (uint32_t k = 0; k < KG; ++k) wf[k] = rng();
                    uint8_t* dg = wg.data() + size_t(e) * stride_gu + size_t(n) * rb_gu;
                    quantize_row(GGMLType::IQ3_S, wf.data(), dg, KG);
                    std::memcpy(wgu.data() + size_t(e) * stride_gu2 + size_t(n) * rb_gu, dg, rb_gu);
                    for (uint32_t k = 0; k < KG; ++k) wf[k] = rng();
                    uint8_t* du = wu.data() + size_t(e) * stride_gu + size_t(n) * rb_gu;
                    quantize_row(GGMLType::IQ3_S, wf.data(), du, KG);
                    std::memcpy(wgu.data() + size_t(e) * stride_gu2 + size_t(FF + n) * rb_gu, du, rb_gu);
                }
            });
        }
        for (uint32_t t = 0; t < nth; ++t) {
            th.emplace_back([&, t] {
                Rng rng{0x243f6a8885a308d3ull + 0x106c485a9ab7c3d1ull * (t + 1)};
                std::vector<float> wf(KD);
                const size_t total = size_t(E) * ND;
                for (size_t i = total * t / nth; i < total * (t + 1) / nth; ++i) {
                    const uint32_t e = static_cast<uint32_t>(i / ND), n = static_cast<uint32_t>(i % ND);
                    for (uint32_t k = 0; k < KD; ++k) wf[k] = rng();
                    quantize_row(GGMLType::IQ3_S, wf.data(), wd.data() + size_t(e) * stride_dn + size_t(n) * rb_dn, KD);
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
    auto dev_wg = mk(wg), dev_wu = mk(wu), dev_wgu = mk(wgu), dev_wd = mk(wd);
    std::vector<float> xh(size_t(MAXM) * KG);
    {
        Rng rng{0x5bf03635cec4f823ull};
        for (float& v : xh) v = rng();
    }
    auto dev_x = ctx->alloc_shared(xh.size() * 4);
    std::memcpy(dev_x->cpu_ptr, xh.data(), xh.size() * 4);
    auto dev_ids = ctx->alloc_shared(size_t(MAXM) * TOPK * 4, true);
    auto dev_wts = ctx->alloc_shared(size_t(MAXM) * TOPK * 4, true);
    auto dev_yact = ctx->alloc_shared(size_t(MAXM) * TOPK * FF * 4);
    auto dev_ygu = ctx->alloc_shared(size_t(MAXM) * TOPK * 2 * FF * 4);
    auto dev_gate = ctx->alloc_shared(size_t(MAXM) * TOPK * FF * 4);
    auto dev_up = ctx->alloc_shared(size_t(MAXM) * TOPK * FF * 4);
    auto dev_yslot = ctx->alloc_shared(size_t(MAXM) * TOPK * ND * 4);
    auto dev_y = ctx->alloc_shared(size_t(MAXM) * ND * 4);
    auto dev_meta = ctx->alloc_shared((4 + 4 * E + MAXM * TOPK) * 4, true);
    auto V = [](const std::shared_ptr<MetalBuffer>& b) { return MetalBufferView{b.get(), 0}; };

    const uint32_t stride_gu_u = static_cast<uint32_t>(stride_gu);
    const uint32_t stride_gu2_u = static_cast<uint32_t>(stride_gu2);
    const uint32_t stride_dn_u = static_cast<uint32_t>(stride_dn);

    // ---- Path runners (mirror forward_gpu_core's batch/barrier structure) ----
    auto gu_fused = [&](uint32_t M) { // expert_gemv on fused [gate|up] + split + silu
        k_moe_expert_gemv(*ctx, GGMLType::IQ3_S, V(dev_x), V(dev_wgu), V(dev_ids), V(dev_ygu),
                          M, 2 * FF, KG, TOPK, stride_gu2_u, false);
        ctx->memory_barrier();
        k_split_2(*ctx, V(dev_ygu), V(dev_gate), V(dev_up), FF, FF, M * TOPK);
        ctx->memory_barrier();
        k_silu_mul(*ctx, V(dev_gate), V(dev_up), V(dev_yact), M * TOPK * FF);
    };
    auto dn_weighted = [&](uint32_t M) {
        k_moe_down_weighted(*ctx, GGMLType::IQ3_S, V(dev_yact), V(dev_wd), V(dev_ids), V(dev_wts),
                            V(dev_y), M, ND, KD, TOPK, stride_dn_u);
    };
    auto dn_gemv_reduce = [&](uint32_t M) {
        k_moe_expert_gemv(*ctx, GGMLType::IQ3_S, V(dev_yact), V(dev_wd), V(dev_ids), V(dev_yslot),
                          M, ND, KD, TOPK, stride_dn_u, true);
        ctx->memory_barrier();
        k_moe_slots_reduce_weighted(*ctx, V(dev_yslot), V(dev_wts), V(dev_y), ND, TOPK, M);
    };
    auto gu_swiglu = [&](uint32_t M) {
        k_moe_gate_up_swiglu(*ctx, GGMLType::IQ3_S, V(dev_x), V(dev_wg), V(dev_wu), V(dev_ids),
                             V(dev_yact), M, FF, KG, TOPK, stride_gu_u);
    };
    auto gu_grouped = [&](uint32_t M) {
        k_moe_build_expert_groups(*ctx, V(dev_ids), V(dev_meta), E, TOPK, M);
        ctx->memory_barrier();
        k_moe_gate_up_swiglu_grouped_x(*ctx, GGMLType::IQ3_S, V(dev_x), V(dev_wg), V(dev_wu),
                                       V(dev_meta), V(dev_yact), M, FF, KG, TOPK, E, stride_gu_u);
    };
    auto dn_grouped = [&](uint32_t M) {
        k_moe_down_slots_grouped_x(*ctx, GGMLType::IQ3_S, V(dev_yact), V(dev_wd), V(dev_meta),
                                   V(dev_yslot), M, ND, KD, TOPK, stride_dn_u);
        ctx->memory_barrier();
        k_moe_slots_reduce_weighted(*ctx, V(dev_yslot), V(dev_wts), V(dev_y), ND, TOPK, M);
    };

    // New expert-major fused IQ3_S pair (shaders/nuomi_iq3s_moe.metal).
    auto gu_fused_moe = [&](uint32_t M) { // PROBE: entry-mode gu, no build
        k_moe_iq3s_gate_up_swiglu(*ctx, V(dev_x), V(dev_wg), V(dev_wu), V(dev_ids), V(dev_yact),
                                  M, FF, KG, TOPK, M * TOPK, stride_gu_u);
    };
    auto dn_fused_moe = [&](uint32_t M) {
        k_moe_iq3s_down_weighted(*ctx, V(dev_yact), V(dev_wd), V(dev_ids), V(dev_wts), V(dev_y),
                                 M, ND, KD, TOPK, stride_dn_u);
    };

    using Fn = std::function<void(uint32_t)>;
    const std::vector<std::pair<const char*, Fn>> paths = {
        {"swiglu", [&](uint32_t M) { gu_swiglu(M); ctx->memory_barrier(); dn_weighted(M); }},
        {"gemv", [&](uint32_t M) { gu_fused(M); ctx->memory_barrier(); dn_weighted(M); }},
        {"gemv_r", [&](uint32_t M) { gu_fused(M); ctx->memory_barrier(); dn_gemv_reduce(M); }},
        {"grouped", [&](uint32_t M) { gu_grouped(M); ctx->memory_barrier(); dn_grouped(M); }},
        {"fused", [&](uint32_t M) { gu_fused_moe(M); ctx->memory_barrier(); dn_fused_moe(M); }},
    };
    // gu/dn stage split for the two contenders.
    const std::vector<std::pair<const char*, Fn>> stages = {
        {"swiglu_gu", [&](uint32_t M) { gu_swiglu(M); }},
        {"swiglu_dn", [&](uint32_t M) { dn_weighted(M); }},
        {"fused_gu", [&](uint32_t M) { gu_fused_moe(M); }},
        {"fused_dn", [&](uint32_t M) { dn_fused_moe(M); }},
    };

    // Paired timing: round-robin reps across all paths/stages in one run, so
    // GPU contention hits every candidate equally (median of 10 samples each).
    auto time_all = [&](uint32_t M, std::vector<double>& path_ms, std::vector<double>& stage_ms,
                        double& pair_ratio) {
        std::vector<std::vector<double>> psamples(paths.size()), ssamples(stages.size());
        for (int rep = 0; rep < 21; ++rep) {
            for (size_t pi = 0; pi < paths.size(); ++pi) {
                ctx->begin_batch(true);
                paths[pi].second(M);
                ctx->end_batch_and_wait();
                if (rep) psamples[pi].push_back(ctx->last_gpu_ms());
            }
            for (size_t si = 0; si < stages.size(); ++si) {
                ctx->begin_batch(true);
                stages[si].second(M);
                ctx->end_batch_and_wait();
                if (rep) ssamples[si].push_back(ctx->last_gpu_ms());
            }
        }
        path_ms.assign(paths.size(), 0);
        stage_ms.assign(stages.size(), 0);
        for (size_t i = 0; i < paths.size(); ++i) path_ms[i] = median(psamples[i]);
        for (size_t i = 0; i < stages.size(); ++i) stage_ms[i] = median(ssamples[i]);
        std::vector<double> rr;
        for (size_t i = 0; i < psamples[4].size(); ++i) rr.push_back(psamples[4][i] / psamples[0][i]);
        pair_ratio = median(rr);
    };

    // ---- Case loop ----
    int failures = 0;
    struct Row { uint32_t M; bool real; size_t n_uniq; double swiglu, gemv, gemv_r, grouped, fused; double sw_gu, sw_dn, fu_gu, fu_dn; };
    std::vector<Row> rows;
    for (bool real : {false, true}) {
        for (uint32_t M : {5u, 6u, 8u}) {
            // Expert selections.
            std::vector<uint32_t> ids(size_t(M) * TOPK);
            std::vector<float> wts(size_t(M) * TOPK);
            std::vector<uint32_t> pool(E);
            std::iota(pool.begin(), pool.end(), 0u);
            std::shuffle(pool.begin(), pool.end(), std::default_random_engine(uint64_t(M) * 7919 + (real ? 1 : 0)));
            if (real) pool.resize(POOL);
            Rng rng{real ? 0xa5a5f00d1234567ull : 0xbeef5eed0badf00dull ^ uint64_t(M)};
            std::vector<char> taken(E, 0);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<uint32_t> pick;
                while (pick.size() < TOPK) {
                    const uint32_t e = pool[rng.below(static_cast<uint32_t>(pool.size()))];
                    if (!real) {
                        if (taken[e]) continue;
                        taken[e] = 1;
                    }
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (uint32_t s = 0; s < TOPK; ++s) {
                    ids[size_t(m) * TOPK + s] = pick[s];
                    wts[size_t(m) * TOPK + s] = std::fabs(rng()) + 0.05f;
                }
            }
            std::vector<uint32_t> sorted = ids;
            std::sort(sorted.begin(), sorted.end());
            const size_t n_uniq = std::unique(sorted.begin(), sorted.end()) - sorted.begin();
            std::memcpy(dev_ids->cpu_ptr, ids.data(), ids.size() * 4);
            std::memcpy(dev_wts->cpu_ptr, wts.data(), wts.size() * 4);

            // CPU reference: dequantize the same blocks, double accumulation.
            std::vector<float> ref_act(size_t(M) * TOPK * FF), ref_yslot(size_t(M) * TOPK * ND),
                ref_y(size_t(M) * ND, 0.f);
            {
                std::vector<std::thread> th;
                for (uint32_t m = 0; m < M; ++m) {
                    th.emplace_back([&, m] {
                        std::vector<float> rowbuf(KG), g(FF), u(FF);
                        for (uint32_t s = 0; s < TOPK; ++s) {
                            const uint32_t e = ids[size_t(m) * TOPK + s];
                            for (uint32_t n = 0; n < FF; ++n) {
                                dequantize_row(GGMLType::IQ3_S, wg.data() + size_t(e) * stride_gu + size_t(n) * rb_gu,
                                               rowbuf.data(), KG);
                                double acc = 0;
                                for (uint32_t k = 0; k < KG; ++k) acc += double(rowbuf[k]) * xh[size_t(m) * KG + k];
                                g[n] = float(acc);
                            }
                            for (uint32_t n = 0; n < FF; ++n) {
                                dequantize_row(GGMLType::IQ3_S, wu.data() + size_t(e) * stride_gu + size_t(n) * rb_gu,
                                               rowbuf.data(), KG);
                                double acc = 0;
                                for (uint32_t k = 0; k < KG; ++k) acc += double(rowbuf[k]) * xh[size_t(m) * KG + k];
                                u[n] = float(acc);
                            }
                            for (uint32_t n = 0; n < FF; ++n)
                                ref_act[(size_t(m) * TOPK + s) * FF + n] = silu(g[n]) * u[n];
                        }
                        for (uint32_t s = 0; s < TOPK; ++s) {
                            const uint32_t e = ids[size_t(m) * TOPK + s];
                            const float* xa = ref_act.data() + (size_t(m) * TOPK + s) * FF;
                            for (uint32_t n = 0; n < ND; ++n) {
                                dequantize_row(GGMLType::IQ3_S, wd.data() + size_t(e) * stride_dn + size_t(n) * rb_dn,
                                               rowbuf.data(), KD);
                                double acc = 0;
                                for (uint32_t k = 0; k < KD; ++k) acc += double(rowbuf[k]) * xa[k];
                                const float v = float(acc);
                                ref_yslot[(size_t(m) * TOPK + s) * ND + n] = v;
                                ref_y[size_t(m) * ND + n] += wts[size_t(m) * TOPK + s] * v;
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

            auto cmp = [](const float* dev, const std::vector<float>& ref, double floor, double& worst) {
                for (size_t i = 0; i < ref.size(); ++i)
                    worst = std::max(worst, std::fabs(double(dev[i]) - double(ref[i])) / (std::fabs(ref[i]) + floor));
            };

            // Correctness: run each path once and compare its outputs.
            double worst = 0;
            for (size_t pi = 0; pi < paths.size(); ++pi) {
                const std::string& name = paths[pi].first;
                ctx->begin_batch(true);
                paths[pi].second(M);
                ctx->end_batch_and_wait();
                double w_act = 0, w_y = 0;
                cmp(static_cast<const float*>(dev_yact->cpu_ptr), ref_act, 0.05 * rms_act, w_act);
                cmp(static_cast<const float*>(dev_y->cpu_ptr), ref_y, 0.05 * rms_y, w_y);
                if (name == "gemv_r" || name == "grouped")
                    cmp(static_cast<const float*>(dev_yslot->cpu_ptr), ref_yslot, 0.05 * rms_y, w_act);
                worst = std::max(worst, std::max(w_act, w_y));
                if (std::max(w_act, w_y) >= 5e-3) {
                    std::printf("  FAIL %s rows=%u %s: act %.3g y %.3g\n", name.c_str(), M, real ? "real" : "worst",
                                w_act, w_y);
                    failures++;
                }
            }
            { // metadata sanity: n_uniq and entry counts must match the host ids
                const uint32_t* meta = static_cast<const uint32_t*>(dev_meta->cpu_ptr);
                uint32_t total = 0;
                for (uint32_t u = 0; u < meta[0]; ++u) total += meta[4 + u * 4 + 1];
                if (meta[0] != n_uniq || meta[1] != M * TOPK || total != M * TOPK || meta[2] != 4 + 4 * E) {
                    std::printf("  FAIL meta rows=%u %s: n_uniq %u/%zu entries %u/%u total %u base %u\n", M,
                                real ? "real" : "worst", meta[0], n_uniq, meta[1], M * TOPK, total, meta[2]);
                    failures++;
                }
            }

            // Timing (paired round-robin).
            std::vector<double> path_ms, stage_ms;
            double pair_ratio;
            time_all(M, path_ms, stage_ms, pair_ratio);
            Row row{M, real, n_uniq, path_ms[0], path_ms[1], path_ms[2], path_ms[3], path_ms[4],
                    stage_ms[0], stage_ms[1], stage_ms[2], stage_ms[3]};
            std::printf("rows=%u %-5s n_uniq=%2zu/%2u | swiglu %.3f gemv %.3f gemv_r %.3f grouped %.3f fused %.3f ms"
                        " | f-vs-s %+5.1f%% (ratio %.3f) | gu %.3f/%.3f dn %.3f/%.3f  %s\n",
                        M, real ? "real" : "worst", n_uniq, M * TOPK, row.swiglu, row.gemv, row.gemv_r, row.grouped,
                        row.fused, 100.0 * (row.fused / row.swiglu - 1.0), pair_ratio, row.sw_gu, row.fu_gu,
                        row.sw_dn, row.fu_dn, worst < 5e-3 ? "PASS" : "FAIL");
            rows.push_back(row);
        }
    }

    std::printf("\n== summary (median ms) ==\n");
    for (const Row& r : rows) {
        const double best_cur = std::min({r.swiglu, r.gemv, r.gemv_r});
        std::printf("rows=%u %-5s fused %.3f | vs swiglu %.3f (%+.1f%%) | vs best-cur %.3f (%+.1f%%) | grouped %.3f (%+.1f%%)\n",
                    r.M, r.real ? "real" : "worst", r.fused, r.swiglu, 100.0 * (r.fused / r.swiglu - 1.0),
                    best_cur, 100.0 * (r.fused / best_cur - 1.0), r.grouped, 100.0 * (r.grouped / best_cur - 1.0));
    }
    std::printf("%s\n", failures ? "MOE PATHS TEST FAILED" : "MOE PATHS TEST PASSED");
    return failures ? 1 : 0;
}