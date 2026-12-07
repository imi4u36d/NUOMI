// Focused, low-noise kernel benchmark for decode-path GEMV hot spots.
// Uses 40 distinct "layer" weight copies per kernel type so the SLC cannot hide
// DRAM traffic, and normalizes against raw UMA copy bandwidth measured in the
// same run (GPU clocks drift between long runs).
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace nuomi;

namespace {

struct Ctx {
    MetalContext* ctx = nullptr;
    GPUScratch scratch;
    std::vector<std::shared_ptr<MetalBuffer>> keep;

    std::shared_ptr<MetalBuffer> alloc(size_t bytes, bool zero = false) {
        auto b = ctx->alloc_shared(bytes, zero);
        keep.push_back(b);
        return b;
    }
};

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Random byte fill: defeats Apple Silicon lossless memory compression so measured
// bandwidth reflects real (incompressible) model weights.
void fill_random(void* ptr, size_t bytes, uint64_t seed) {
    uint64_t* p = static_cast<uint64_t*>(ptr);
    size_t n = bytes / 8;
    uint64_t s = seed | 1;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        p[i] = s;
    }
    uint8_t* rest = reinterpret_cast<uint8_t*>(p + n);
    for (size_t i = n * 8; i < bytes; ++i) rest[i - n * 8] = (uint8_t)(seed >> (i & 7));
}

} // namespace

int main(int argc, char** argv) {
    const bool quick = (argc > 1 && std::string(argv[1]) == "--quick");
    auto ctx = MetalContext::create();
    Ctx C{};
    C.ctx = ctx.get();

    const uint32_t E = 2048, HC = 4, HCD = E * HC, LR = 256;
    const uint32_t nh = 16, nhkv = 2, hd = 256;
    const uint32_t d_state = 128, n_k_h = 16, n_v_h = 32, d_inner = 4096, conv_dim = 8192;
    const uint32_t n_exp = 256, top_k = 8, ff_exp = 512, ff_sh = 512, n_vocab = 248320;
    const uint32_t NL = 40;
    (void)nhkv; (void)d_state; (void)n_k_h; (void)n_v_h;

    // Raw copy reference (same-run clock normalization)
    auto copy_src = C.alloc(256u << 20, false);
    auto copy_dst = C.alloc(256u << 20, false);
    fill_random(copy_src->cpu_ptr, copy_src->length, 0xC0FFEE);
    auto bench_copy = [&]() {
        std::vector<double> t;
        uint32_t n_vec = (uint32_t)(copy_src->length / 16);
        for (int i = 0; i < 7; ++i) {
            ctx->begin_batch();
            ctx->dispatch_1d("uma_copy_vec4", n_vec, 256, {{copy_src.get(), 0}, {copy_dst.get(), 0}},
                             &n_vec, sizeof(n_vec), 2);
            ctx->end_batch_and_wait();
            t.push_back(ctx->last_gpu_ms());
        }
        return median(t);
    };
    for (int w = 0; w < 12; ++w) bench_copy(); // clock warm-up
    double copy_ms = bench_copy();
    double copy_gbps = (2.0 * (double)copy_src->length / 1e9) / (copy_ms / 1000.0);
    std::printf("copy: %.2f ms  %.1f GB/s\n", copy_ms, copy_gbps);

    // Per-layer distinct weights
    size_t di_sz = ggml_nbytes(GGMLType::Q8_0, HCD, LR + HC);
    size_t up_sz = ggml_nbytes(GGMLType::Q8_0, LR, HCD);
    auto w_hc_di = C.alloc(di_sz * NL, false);
    auto w_hc_up = C.alloc(up_sz * NL, false);
    auto w_qkvz  = C.alloc(ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner) * NL, false);
    auto w_sout  = C.alloc(ggml_nbytes(GGMLType::Q5_K, d_inner, E) * NL, false);
    auto w_wq    = C.alloc(ggml_nbytes(GGMLType::IQ4_XS, E, 2 * nh * hd) * NL, false);
    auto w_wo    = C.alloc(ggml_nbytes(GGMLType::Q5_K, nh * hd, E) * NL, false);
    auto w_router = C.alloc(ggml_nbytes(GGMLType::F32, E, n_exp) * NL, false);
    auto w_sg    = C.alloc(ggml_nbytes(GGMLType::Q8_0, E, ff_sh) * NL, false);
    auto w_su    = C.alloc(ggml_nbytes(GGMLType::Q8_0, E, ff_sh) * NL, false);
    auto w_sd    = C.alloc(ggml_nbytes(GGMLType::Q8_0, ff_sh, E) * NL, false);
    auto w_eg    = C.alloc(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8) * NL, false);
    auto w_eu    = C.alloc(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8) * NL, false);
    auto w_ed    = C.alloc(ggml_nbytes(GGMLType::IQ3_S, ff_exp, E, 8) * NL, false);
    auto w_out   = C.alloc(ggml_nbytes(GGMLType::Q6_K, E, n_vocab), false);
    fill_random(w_hc_di->cpu_ptr, w_hc_di->length, 0xA1);
    fill_random(w_hc_up->cpu_ptr, w_hc_up->length, 0xA2);
    fill_random(w_qkvz->cpu_ptr, w_qkvz->length, 0xA3);
    fill_random(w_sout->cpu_ptr, w_sout->length, 0xA4);
    fill_random(w_wq->cpu_ptr, w_wq->length, 0xA5);
    fill_random(w_wo->cpu_ptr, w_wo->length, 0xA6);
    fill_random(w_router->cpu_ptr, w_router->length, 0xA7);
    fill_random(w_sg->cpu_ptr, w_sg->length, 0xA8);
    fill_random(w_su->cpu_ptr, w_su->length, 0xA9);
    fill_random(w_sd->cpu_ptr, w_sd->length, 0xAA);
    fill_random(w_eg->cpu_ptr, w_eg->length, 0xAB);
    fill_random(w_eu->cpu_ptr, w_eu->length, 0xAC);
    fill_random(w_ed->cpu_ptr, w_ed->length, 0xAD);
    fill_random(w_out->cpu_ptr, w_out->length, 0xAE);

    auto mixed = C.alloc(E * 4, true);
    auto xn    = C.alloc(HCD * 4, true);
    auto lo    = C.alloc(LR * 4, true);
    auto inj   = C.alloc(HC * 4, true);
    auto qkvz  = C.alloc((conv_dim + d_inner) * 4, true);
    auto gnorm = C.alloc(d_inner * 4, true);
    auto bout  = C.alloc(E * 4, true);
    auto q_full = C.alloc(2 * nh * hd * 4, true);
    auto a_out = C.alloc(nh * hd * 4, true);
    auto sact  = C.alloc(ff_sh * 4, true);
    auto sout  = C.alloc(E * 4, true);
    auto rlog  = C.alloc(n_exp * 4, true);
    auto eids  = C.alloc(top_k * 4, true);
    auto ewts  = C.alloc(top_k * 4, true);
    auto mact  = C.alloc(top_k * ff_exp * 4, true);
    auto logits = C.alloc(n_vocab * 4, true);
    auto w_norm = C.alloc(HCD * 4, true);
    auto w_shift = C.alloc(4 * 4, true);
    for (uint32_t k = 0; k < top_k; ++k) {
        static_cast<uint32_t*>(eids->cpu_ptr)[k] = k;
        static_cast<float*>(ewts->cpu_ptr)[k] = 0.125f;
    }

    const uint32_t stride_gu = (uint32_t)ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp);
    const uint32_t stride_dn = (uint32_t)ggml_nbytes(GGMLType::IQ3_S, ff_exp, E);
    const uint64_t gu_bytes = 2ull * ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp) * top_k;
    const uint64_t dn_bytes = 1ull * ggml_nbytes(GGMLType::IQ3_S, ff_exp, E) * top_k;

    struct Row {
        std::string name;
        double bytes = 0;
        std::vector<double> ms;
    };
    std::vector<Row> rows;

    auto add_row_mode = [&](const char* name, double bytes, auto fn, int iters, bool concurrent) {
        Row r;
        r.name = name;
        r.bytes = bytes;
        fn(); // warm
        for (int i = 0; i < iters; ++i) {
            ctx->begin_batch(concurrent);
            fn();
            ctx->end_batch_and_wait();
            r.ms.push_back(ctx->last_gpu_ms());
        }
        rows.push_back(r);
    };
    auto add_row = [&](const char* name, double bytes, auto fn, int iters) {
        add_row_mode(name, bytes, fn, iters, true);
    };

    const int iters = quick ? 5 : 9;

    add_row("HC down_inject x40", 40.0 * di_sz, [&]() {
        for (uint32_t il = 0; il < NL; ++il) {
            k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), di_sz * il},
                                  {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
            ctx->memory_barrier();
        }
    }, iters);

    // Same work, independent outputs: exposes launch/descriptor overhead vs bandwidth.
    auto lo40 = C.alloc(LR * 4 * NL, true);
    auto inj40 = C.alloc(HC * 4 * NL, true);
    add_row("HC down x40 nobar", 40.0 * di_sz, [&]() {
        for (uint32_t il = 0; il < NL; ++il) {
            k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), di_sz * il},
                                  {lo40.get(), (size_t)LR * 4 * il}, {inj40.get(), (size_t)HC * 4 * il},
                                  1, HCD, HC, LR, true);
        }
    }, iters);

    add_row("HC down x1", 1.0 * di_sz, [&]() {
        k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0},
                              {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
    }, iters);
    add_row("HC down x2 bar", 2.0 * di_sz, [&]() {
        k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0},
                              {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
        ctx->memory_barrier();
        k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), di_sz},
                              {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
    }, iters);

    // Serial compute encoder: implicit ordering, no explicit buffer barriers.
    add_row_mode("HC down x40 serial", 40.0 * di_sz, [&]() {
        for (uint32_t il = 0; il < NL; ++il) {
            k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), di_sz * il},
                                  {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
        }
    }, iters, false);
    add_row_mode("HC down x2 serial", 2.0 * di_sz, [&]() {
        k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0},
                              {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
        k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), di_sz},
                              {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
    }, iters, false);

    add_row("HC up_pre_gated x40", 40.0 * up_sz, [&]() {
        for (uint32_t il = 0; il < NL; ++il) {
            k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {w_hc_up.get(), up_sz * il},
                                   {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("GDN qkvz x40", 40.0 * ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner), [&]() {
        size_t sz = ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner);
        for (uint32_t il = 0; il < NL; ++il) {
            k_matmul(*ctx, C.scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {w_qkvz.get(), sz * il},
                     {qkvz.get(), 0}, 1, conv_dim + d_inner, E);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("GDN sout x40", 40.0 * ggml_nbytes(GGMLType::Q5_K, d_inner, E), [&]() {
        size_t sz = ggml_nbytes(GGMLType::Q5_K, d_inner, E);
        for (uint32_t il = 0; il < NL; ++il) {
            k_matmul(*ctx, C.scratch, GGMLType::Q5_K, {gnorm.get(), 0}, {w_sout.get(), sz * il},
                     {bout.get(), 0}, 1, E, d_inner);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("QSA wq x40", 40.0 * ggml_nbytes(GGMLType::IQ4_XS, E, 2 * nh * hd), [&]() {
        size_t sz = ggml_nbytes(GGMLType::IQ4_XS, E, 2 * nh * hd);
        for (uint32_t il = 0; il < NL; ++il) {
            k_matmul(*ctx, C.scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {w_wq.get(), sz * il},
                     {q_full.get(), 0}, 1, 2 * nh * hd, E);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("QSA wo x40", 40.0 * ggml_nbytes(GGMLType::Q5_K, nh * hd, E), [&]() {
        size_t sz = ggml_nbytes(GGMLType::Q5_K, nh * hd, E);
        for (uint32_t il = 0; il < NL; ++il) {
            k_matmul(*ctx, C.scratch, GGMLType::Q5_K, {a_out.get(), 0}, {w_wo.get(), sz * il},
                     {bout.get(), 0}, 1, E, nh * hd);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("Router F32 x40", 40.0 * ggml_nbytes(GGMLType::F32, E, n_exp), [&]() {
        size_t sz = ggml_nbytes(GGMLType::F32, E, n_exp);
        for (uint32_t il = 0; il < NL; ++il) {
            k_matmul(*ctx, C.scratch, GGMLType::F32, {mixed.get(), 0}, {w_router.get(), sz * il},
                     {rlog.get(), 0}, 1, n_exp, E);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("Shared gate_up x40", 80.0 * ggml_nbytes(GGMLType::Q8_0, E, ff_sh), [&]() {
        size_t sz = ggml_nbytes(GGMLType::Q8_0, E, ff_sh);
        for (uint32_t il = 0; il < NL; ++il) {
            k_gemv_gate_up_swiglu(*ctx, GGMLType::Q8_0, {mixed.get(), 0}, {w_sg.get(), sz * il},
                                  {w_su.get(), sz * il}, {sact.get(), 0}, 1, ff_sh, E);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("Shared down x40", 40.0 * ggml_nbytes(GGMLType::Q8_0, ff_sh, E), [&]() {
        size_t sz = ggml_nbytes(GGMLType::Q8_0, ff_sh, E);
        for (uint32_t il = 0; il < NL; ++il) {
            k_matmul(*ctx, C.scratch, GGMLType::Q8_0, {sact.get(), 0}, {w_sd.get(), sz * il},
                     {sout.get(), 0}, 1, E, ff_sh);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("MoE gate_up x40", 40.0 * gu_bytes, [&]() {
        size_t sz = ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8);
        for (uint32_t il = 0; il < NL; ++il) {
            k_moe_gate_up_swiglu(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0},
                                 {w_eg.get(), sz * il}, {w_eu.get(), sz * il},
                                 {eids.get(), 0}, {mact.get(), 0}, 1, ff_exp, E, top_k, stride_gu);
            ctx->memory_barrier();
        }
    }, iters);

    add_row("MoE down x40", 40.0 * dn_bytes, [&]() {
        size_t sz = ggml_nbytes(GGMLType::IQ3_S, ff_exp, E, 8);
        for (uint32_t il = 0; il < NL; ++il) {
            k_moe_down_weighted(*ctx, GGMLType::IQ3_S, {mact.get(), 0}, {w_ed.get(), sz * il},
                                {eids.get(), 0}, {ewts.get(), 0}, {bout.get(), 0},
                                1, E, ff_exp, top_k, stride_dn);
            ctx->memory_barrier();
        }
    }, iters);

    // M sweep: same weight bytes re-used for more dot work. If time barely grows with M,
    // time is dominated by per-weight unpack/load; if it grows ~linearly, by the dot.
    auto xm4 = C.alloc(4ull * E * 4, true);
    auto ybig = C.alloc(4ull * (conv_dim + d_inner) * 4, true);
    auto mact4 = C.alloc(4ull * top_k * ff_exp * 4, true);
    for (uint32_t m : {1u, 2u, 4u}) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "GDN qkvz M=%u x40", m);
        add_row(nm, 40.0 * ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner), [&, m]() {
            size_t sz = ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner);
            for (uint32_t il = 0; il < NL; ++il) {
                k_matmul(*ctx, C.scratch, GGMLType::IQ4_XS, {xm4.get(), 0}, {w_qkvz.get(), sz * il},
                         {ybig.get(), 0}, m, conv_dim + d_inner, E);
                ctx->memory_barrier();
            }
        }, iters);
    }
    for (uint32_t m : {1u, 2u, 4u}) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "MoE gate_up M=%u x40", m);
        add_row(nm, 40.0 * gu_bytes, [&, m]() {
            size_t sz = ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8);
            for (uint32_t il = 0; il < NL; ++il) {
                k_moe_gate_up_swiglu(*ctx, GGMLType::IQ2_XXS, {xm4.get(), 0},
                                     {w_eg.get(), sz * il}, {w_eu.get(), sz * il},
                                     {eids.get(), 0}, {mact4.get(), 0}, m, ff_exp, E, top_k, stride_gu);
                ctx->memory_barrier();
            }
        }, iters);
    }

    // MoE gate/up parallelization A/B: fused 2 rows/simdgroup vs 1 row/simdgroup (two GEMVs + silu).
    {
        auto mgate = C.alloc((size_t)top_k * ff_exp * 4, true);
        auto mup   = C.alloc((size_t)top_k * ff_exp * 4, true);
        add_row("MoE gu 1r x2+silu", 40.0 * gu_bytes, [&]() {
            size_t sz = ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8);
            for (uint32_t il = 0; il < NL; ++il) {
                k_moe_expert_gemv(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0}, {w_eg.get(), sz * il},
                                  {eids.get(), 0}, {mgate.get(), 0}, 1, ff_exp, E, top_k, stride_gu, false);
                k_moe_expert_gemv(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0}, {w_eu.get(), sz * il},
                                  {eids.get(), 0}, {mup.get(), 0}, 1, ff_exp, E, top_k, stride_gu, false);
                ctx->memory_barrier();
                k_silu_mul(*ctx, {mgate.get(), 0}, {mup.get(), 0}, {mact.get(), 0}, top_k * ff_exp);
                ctx->memory_barrier();
            }
        }, iters);
    }

    // MoE kernel A/B: threadgroup-cached grids (current) vs constant-memory grids.
    {
        auto moe_raw = [&](const char* kern, MetalBufferView X, MetalBufferView Wg, MetalBufferView Wu,
                           MetalBufferView Y, uint32_t N, uint32_t K) {
            uint32_t p[6] = {1u, N, K, top_k, stride_gu, 0u};
            void* pso = ctx->get_pipeline(kern);
            uint32_t gx = (N + 7u) / 8u;
            const size_t sz = ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8);
            for (uint32_t il = 0; il < NL; ++il) {
                MetalBufferView b[5] = {X, {Wg.buf, Wg.offset + sz * il}, {Wu.buf, Wu.offset + sz * il},
                                        {eids.get(), 0}, Y};
                ctx->dispatch_grid_pso(pso, gx, top_k, 1, 128, 1, 1, b, 5, p, sizeof(p), 5);
                ctx->memory_barrier();
            }
        };
        add_row("MoE gu TG-grid", 40.0 * gu_bytes, [&]() {
            moe_raw("moe_gate_up_swiglu_iq2_xxs", {mixed.get(), 0}, {w_eg.get(), 0}, {w_eu.get(), 0},
                    {mact.get(), 0}, ff_exp, E);
        }, iters);

        auto down_raw = [&](const char* kern) {
            size_t sz = ggml_nbytes(GGMLType::IQ3_S, ff_exp, E, 8);
            uint32_t p[6] = {1u, E, ff_exp, top_k, stride_dn, 1u};
            void* pso = ctx->get_pipeline(kern);
            for (uint32_t il = 0; il < NL; ++il) {
                MetalBufferView b[5] = {{mact.get(), 0}, {w_ed.get(), sz * il}, {eids.get(), 0},
                                        {ewts.get(), 0}, {bout.get(), 0}};
                ctx->dispatch_grid_pso(pso, (E + 3u) / 4u, 1, 1, 256, 1, 1, b, 5, p, sizeof(p), 5);
                ctx->memory_barrier();
            }
        };
        add_row("MoE dn TG-grid", 40.0 * dn_bytes, [&]() { down_raw("moe_down_iq3_s"); }, iters);
    }

    // GEMV kernel-variant sweep on the exact GDN qkvz shape (N=12288, K=2048, IQ4_XS).
    {
        const uint32_t N = conv_dim + d_inner, K = E;
        const size_t sz = ggml_nbytes(GGMLType::IQ4_XS, K, N);
        auto raw = [&](const char* kern, uint32_t gx, uint32_t tg) {
            uint32_t p[3] = {1u, N, K};
            void* pso = ctx->get_pipeline(kern);
            for (uint32_t il = 0; il < NL; ++il) {
                MetalBufferView b[3] = {{mixed.get(), 0}, {w_qkvz.get(), sz * il}, {ybig.get(), 0}};
                ctx->dispatch_grid_pso(pso, gx, 1, 1, tg, 1, 1, b, 3, p, sizeof(p), 3);
                ctx->memory_barrier();
            }
        };
        add_row("qkvz gemv1_4r", 40.0 * sz, [&]() { raw("gemv1_iq4_xs_4r", (N + 15u) / 16u, 128); }, iters);
        add_row("qkvz gemv1_2r", 40.0 * sz, [&]() { raw("gemv1_iq4_xs_2r", (N + 7u) / 8u, 128); }, iters);
        add_row("qkvz gemv1", 40.0 * sz, [&]() { raw("gemv1_iq4_xs", (N + 3u) / 4u, 128); }, iters);
        add_row("qkvz gemv1_sk4", 40.0 * sz, [&]() { raw("gemv1_iq4_xs_sk4", (N + 1u) / 2u, 128); }, iters);
    }

    // Same sweep for the other large shapes: sout (Q5_K), output (Q6_K), router (F32).
    {
        auto raw = [&](const char* prefix, const char* suffix, MetalBufferView X, MetalBufferView W,
                       MetalBufferView Y, uint32_t N, uint32_t K, size_t wbytes, uint32_t gx, uint32_t tg) {
            uint32_t p[3] = {1u, N, K};
            std::string kern = std::string(prefix) + suffix;
            void* pso = ctx->get_pipeline(kern);
            for (uint32_t il = 0; il < NL; ++il) {
                MetalBufferView b[3] = {X, {W.buf, W.offset + wbytes * il}, Y};
                ctx->dispatch_grid_pso(pso, gx, 1, 1, tg, 1, 1, b, 3, p, sizeof(p), 3);
                ctx->memory_barrier();
            }
        };
        const uint32_t Ns = E, Ks = d_inner;
        const size_t szs = ggml_nbytes(GGMLType::Q5_K, d_inner, E);
        add_row("sout 4r", 40.0 * szs, [&]() { raw("gemv1_q5_k_4r", "", {gnorm.get(), 0}, {w_sout.get(), 0}, {bout.get(), 0}, Ns, Ks, szs, (Ns + 15u) / 16u, 128); }, iters);
        add_row("sout 2r", 40.0 * szs, [&]() { raw("gemv1_q5_k_2r", "", {gnorm.get(), 0}, {w_sout.get(), 0}, {bout.get(), 0}, Ns, Ks, szs, (Ns + 7u) / 8u, 128); }, iters);
        add_row("sout sk4", 40.0 * szs, [&]() { raw("gemv1_q5_k_sk4", "", {gnorm.get(), 0}, {w_sout.get(), 0}, {bout.get(), 0}, Ns, Ks, szs, (Ns + 1u) / 2u, 128); }, iters);

        const uint32_t No = n_vocab, Ko = E;
        const size_t szo = ggml_nbytes(GGMLType::Q6_K, E, n_vocab);
        auto raw_out = [&](const char* kern, uint32_t gx) {
            uint32_t p[3] = {1u, No, Ko};
            void* pso = ctx->get_pipeline(kern);
            MetalBufferView b[3] = {{mixed.get(), 0}, {w_out.get(), 0}, {logits.get(), 0}};
            ctx->dispatch_grid_pso(pso, gx, 1, 1, 128, 1, 1, b, 3, p, sizeof(p), 3);
            ctx->memory_barrier();
        };
        add_row("out 4r", (double)szo, [&]() { raw_out("gemv1_q6_k_4r", (No + 15u) / 16u); }, quick ? 3 : 5);
        add_row("out 2r", (double)szo, [&]() { raw_out("gemv1_q6_k_2r", (No + 7u) / 8u); }, quick ? 3 : 5);
        add_row("out sk4", (double)szo, [&]() { raw_out("gemv1_q6_k_sk4", (No + 1u) / 2u); }, quick ? 3 : 5);

        const uint32_t Nr = n_exp, Kr = E;
        const size_t szr = ggml_nbytes(GGMLType::F32, E, n_exp);
        add_row("router 2r", 40.0 * szr, [&]() { raw("gemv1_f32_2r", "", {mixed.get(), 0}, {w_router.get(), 0}, {rlog.get(), 0}, Nr, Kr, szr, (Nr + 7u) / 8u, 128); }, iters);
        add_row("router sk4", 40.0 * szr, [&]() { raw("gemv1_f32_sk4", "", {mixed.get(), 0}, {w_router.get(), 0}, {rlog.get(), 0}, Nr, Kr, szr, (Nr + 1u) / 2u, 128); }, iters);
        add_row("router base", 40.0 * szr, [&]() { raw("gemv1_f32", "", {mixed.get(), 0}, {w_router.get(), 0}, {rlog.get(), 0}, Nr, Kr, szr, (Nr + 3u) / 4u, 128); }, iters);
    }

    {
        size_t sz = ggml_nbytes(GGMLType::Q6_K, E, n_vocab);
        add_row("Output Q6_K", (double)sz, [&]() {
            k_matmul(*ctx, C.scratch, GGMLType::Q6_K, {mixed.get(), 0}, {w_out.get(), 0},
                     {logits.get(), 0}, 1, n_vocab, E);
            ctx->memory_barrier();
        }, quick ? 3 : 5);
    }

    double copy_ms2 = bench_copy();
    std::printf("copy2: %.2f ms  %.1f GB/s\n", copy_ms2,
                (2.0 * (double)copy_src->length / 1e9) / (copy_ms2 / 1000.0));
    std::printf("%-22s %9s %9s %9s %9s %8s\n", "kernel", "med(ms)", "min(ms)", "GB/s", "%copy", "x count");
    double total = 0.0;
    for (auto& r : rows) {
        double med = median(r.ms);
        double mn = *std::min_element(r.ms.begin(), r.ms.end());
        double gbps = r.bytes / 1e6 / med;
        total += med;
        std::printf("%-22s %9.3f %9.3f %9.1f %8.1f%% %6zu\n",
                    r.name.c_str(), med, mn, gbps, 100.0 * gbps / copy_gbps, r.ms.size());
    }
    std::printf("sum(med) = %.3f ms\n", total);
    return 0;
}
