#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace nuomi;

int main() {
    auto ctx = MetalContext::create();
    const auto& info = ctx->device_info();
    std::printf("================================================================\n");
    std::printf("NUOMI Apple Silicon Metal 4 Benchmark\n");
    std::printf("Device: %s | MaxWorkingSet: %llu MB | UMA: %s | Apple9: %s\n",
                info.name.c_str(),
                static_cast<unsigned long long>(info.recommended_max_working_set_bytes / (1024ULL * 1024ULL)),
                info.has_unified_memory ? "YES" : "NO",
                info.supports_apple9 ? "YES" : "NO");
    std::printf("================================================================\n\n");

    // 1. Raw UMA Copy Bandwidth (512 MB)
    double raw_gbps = ctx->measure_uma_bandwidth_gbps(512ULL * 1024ULL * 1024ULL, 10);
    std::printf("[1] Raw UMA Memory Bandwidth (512 MB vec4 copy): %.2f GB/s\n\n", raw_gbps);

    // 2. Per-Quant GEMV Bandwidth (M=1, N=4096, K=2048 -> 8M weights, repeated across large buffer to bust L2)
    // Use 4 slots of [4096, 2048] to exceed SLC/L2 cache!
    const uint32_t N_gv = 4096, K_gv = 2048;
    const uint32_t slots = 8;
    auto bx = ctx->alloc_shared(K_gv * sizeof(float), true);
    auto by = ctx->alloc_shared(N_gv * sizeof(float), true);
    GPUScratch scratch;

    const std::vector<GGMLType> qtypes = {
        GGMLType::IQ1_M, GGMLType::IQ2_XXS, GGMLType::IQ2_S,
        GGMLType::IQ3_XXS, GGMLType::IQ3_S, GGMLType::IQ4_XS,
        GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0, GGMLType::BF16
    };

    std::printf("[2] Decode GEMV Throughput (M=1, 4096x2048, cache-busting x%u):\n", slots);
    for (GGMLType t : qtypes) {
        size_t w_bytes = ggml_nbytes(t, K_gv, N_gv);
        std::vector<std::shared_ptr<MetalBuffer>> bufs;
        for (uint32_t s = 0; s < slots; ++s) {
            bufs.push_back(ctx->alloc_shared(w_bytes, false));
            std::memset(bufs.back()->cpu_ptr, 0x11 + s, w_bytes);
        }
        // Warmup
        k_matmul(*ctx, scratch, t, {bx.get(), 0}, {bufs[0].get(), 0}, {by.get(), 0}, 1, N_gv, K_gv, true);

        double total_ms = 0.0;
        const int iters = 16;
        for (int i = 0; i < iters; ++i) {
            ctx->begin_batch();
            k_matmul(*ctx, scratch, t, {bx.get(), 0}, {bufs[i % slots].get(), 0}, {by.get(), 0}, 1, N_gv, K_gv, true);
            ctx->end_batch_and_wait();
            total_ms += ctx->last_gpu_ms();
        }
        double avg_ms = total_ms / iters;
        double gbps = (static_cast<double>(w_bytes) / 1e9) / (avg_ms / 1000.0);
        std::printf("  %-8s | size=%6.2f MB | time=%6.3f ms | bw=%7.2f GB/s (%.1f%% of copy BW)\n",
                    ggml_type_name(t), w_bytes / 1e6, avg_ms, gbps,
                    raw_gbps > 0 ? (gbps / raw_gbps) * 100.0 : 0.0);
    }
    std::printf("\n");

    // 3. Metal 4 MPP matmul2d Prefill TFLOPS
    std::printf("[3] Metal 4 MPP TensorOps (matmul2d FP16->F32) Prefill Compute:\n");
    const uint32_t N_m = 4096, K_m = 2048;
    auto bB = ctx->alloc_shared(N_m * K_m * sizeof(uint16_t), false);
    for (uint32_t M_m : {128u, 512u, 1024u}) {
        auto bA = ctx->alloc_shared(M_m * K_m * sizeof(uint16_t), false);
        auto bC = ctx->alloc_shared(M_m * N_m * sizeof(float), false);
        k_mpp_gemm_nt(*ctx, {bA.get(), 0}, {bB.get(), 0}, {bC.get(), 0}, M_m, N_m, K_m);
        double total_ms = 0.0;
        const int iters = 10;
        for (int i = 0; i < iters; ++i) {
            ctx->begin_batch();
            k_mpp_gemm_nt(*ctx, {bA.get(), 0}, {bB.get(), 0}, {bC.get(), 0}, M_m, N_m, K_m);
            ctx->end_batch_and_wait();
            total_ms += ctx->last_gpu_ms();
        }
        double avg_ms = total_ms / iters;
        double tflops = (2.0 * M_m * N_m * K_m) / (avg_ms * 1e9);
        std::printf("  M=%4u, N=%u, K=%u | time=%6.3f ms | %.2f TFLOPS\n", M_m, N_m, K_m, avg_ms, tflops);
    }
    std::printf("\n");

    // 4. Full-Dimension Qwen4-35B-A3B IQ3_XXS Exact-Shape Token Pass Benchmark (1-layer weights repeated x30 GDN + x10 QSA + PLE + Vocab)
    std::printf("[4] Exact-Dimension Qwen4-35B-A3B (IQ3_XXS) Full 40-Layer Decode & Prefill Benchmark:\n");
    const uint32_t E = 2048, HC = 4, HCD = E * HC, LR = 256;
    const uint32_t nh = 16, nhkv = 2, hd = 256, idx_nh = 4, idx_hd = 128;
    const uint32_t d_state = 128, n_k_h = 16, n_v_h = 32, d_inner = 4096, conv_dim = 8192;
    const uint32_t n_exp = 256, top_k = 8, ff_exp = 512, ff_sh = 512, n_vocab = 248320;

    // Exact-dimension layer weight buffers
    auto w_hc_norm = ctx->alloc_shared(HCD * 4, false);
    auto w_hc_di   = ctx->alloc_shared(ggml_nbytes(GGMLType::Q8_0, HCD, LR + HC), false);
    auto w_hc_up   = ctx->alloc_shared(ggml_nbytes(GGMLType::Q8_0, LR, HCD), false);

    auto w_qkvz    = ctx->alloc_shared(ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner), false);
    auto w_conv    = ctx->alloc_shared(4 * conv_dim * 4, false);
    auto w_dt      = ctx->alloc_shared(n_v_h * 4, true);
    auto w_a       = ctx->alloc_shared(n_v_h * 4, true);
    auto w_ba      = ctx->alloc_shared(ggml_nbytes(GGMLType::BF16, E, 2 * n_v_h), false);
    auto w_snorm   = ctx->alloc_shared(d_state * 4, false);
    auto w_sout    = ctx->alloc_shared(ggml_nbytes(GGMLType::Q5_K, d_inner, E), false);

    auto w_wq      = ctx->alloc_shared(ggml_nbytes(GGMLType::IQ4_XS, E, 2 * nh * hd), false);
    auto w_wk      = ctx->alloc_shared(ggml_nbytes(GGMLType::BF16, E, nhkv * hd), false);
    auto w_wv      = ctx->alloc_shared(ggml_nbytes(GGMLType::BF16, E, nhkv * hd), false);
    auto w_wo      = ctx->alloc_shared(ggml_nbytes(GGMLType::Q5_K, nh * hd, E), false);
    auto w_qn      = ctx->alloc_shared(hd * 4, false);
    auto w_kn      = ctx->alloc_shared(hd * 4, false);
    auto w_iq      = ctx->alloc_shared(ggml_nbytes(GGMLType::BF16, E, idx_nh * idx_hd), false);
    auto w_ik      = ctx->alloc_shared(ggml_nbytes(GGMLType::BF16, E, idx_hd), false);
    auto w_iqn     = ctx->alloc_shared(idx_hd * 4, false);
    auto w_ikn     = ctx->alloc_shared(idx_hd * 4, false);

    auto w_router  = ctx->alloc_shared(ggml_nbytes(GGMLType::F32, E, n_exp), false);
    auto w_egate   = ctx->alloc_shared(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, n_exp), false);
    auto w_eup     = ctx->alloc_shared(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, n_exp), false);
    auto w_edn     = ctx->alloc_shared(ggml_nbytes(GGMLType::IQ3_S, ff_exp, E, n_exp), false);
    auto w_sgate   = ctx->alloc_shared(ggml_nbytes(GGMLType::Q8_0, E, ff_sh), false);
    auto w_sup     = ctx->alloc_shared(ggml_nbytes(GGMLType::Q8_0, E, ff_sh), false);
    auto w_sdn     = ctx->alloc_shared(ggml_nbytes(GGMLType::Q8_0, ff_sh, E), false);
    auto w_sinp    = ctx->alloc_shared(ggml_nbytes(GGMLType::F32, E, 1), false);
    auto w_out     = ctx->alloc_shared(ggml_nbytes(GGMLType::Q6_K, E, n_vocab), false);

    // Zero-fill so router/softmax/norms produce clean finite values
    std::memset(w_router->cpu_ptr, 0, w_router->length);
    std::memset(w_egate->cpu_ptr, 0, w_egate->length);
    std::memset(w_eup->cpu_ptr, 0, w_eup->length);
    std::memset(w_edn->cpu_ptr, 0, w_edn->length);
    std::memset(w_out->cpu_ptr, 0, w_out->length);

    static const bool serial_enc = (std::getenv("NUOMI_SERIAL") != nullptr);
    static const uint32_t chunk_layers = []() {
        const char* e = std::getenv("NUOMI_CHUNK");
        return e ? (uint32_t)std::max(1, std::atoi(e)) : 4u;
    }();
    auto run_full_pass = [&](uint32_t T, uint32_t ctx_len) {
        auto res_hc = ctx->alloc_shared(T * HCD * 4, true);
        auto xn     = ctx->alloc_shared(T * HCD * 4, true);
        auto lo_inj = ctx->alloc_shared(T * (LR + HC) * 4, true);
        auto lo     = ctx->alloc_shared(T * LR * 4, true);
        auto inj    = ctx->alloc_shared(T * HC * 4, true);
        auto gate   = ctx->alloc_shared(T * HCD * 4, true);
        auto mixed  = ctx->alloc_shared(T * E * 4, true);
        auto bout   = ctx->alloc_shared(T * E * 4, true);

        auto qkvz   = ctx->alloc_shared(T * (conv_dim + d_inner) * 4, true);
        auto qkv_sp = ctx->alloc_shared(T * conv_dim * 4, true);
        auto z_sp   = ctx->alloc_shared(T * d_inner * 4, true);
        auto q_gdn  = ctx->alloc_shared(T * n_k_h * d_state * 4, true);
        auto k_gdn  = ctx->alloc_shared(T * n_k_h * d_state * 4, true);
        auto v_gdn  = ctx->alloc_shared(T * d_inner * 4, true);
        auto ba     = ctx->alloc_shared(T * 2 * n_v_h * 4, true);
        auto beta   = ctx->alloc_shared(T * n_v_h * 4, true);
        auto g_buf  = ctx->alloc_shared(T * n_v_h * 4, true);
        auto g_out  = ctx->alloc_shared(T * d_inner * 4, true);
        auto g_norm = ctx->alloc_shared(T * d_inner * 4, true);
        auto cstate = ctx->alloc_shared(3 * conv_dim * 4, true);
        auto sstate = ctx->alloc_shared(d_state * d_state * n_v_h * 4, true);

        auto q_full = ctx->alloc_shared(T * 2 * nh * hd * 4, true);
        auto k_qsa  = ctx->alloc_shared(T * nhkv * hd * 4, true);
        auto v_qsa  = ctx->alloc_shared(T * nhkv * hd * 4, true);
        auto q_r    = ctx->alloc_shared(T * nh * hd * 4, true);
        auto q_g    = ctx->alloc_shared(T * nh * hd * 4, true);
        auto a_out  = ctx->alloc_shared(T * nh * hd * 4, true);
        auto pos4   = ctx->alloc_shared(T * 4 * 4, true);
        auto kv_k   = ctx->alloc_shared((ctx_len + T) * nhkv * hd * 2, true);
        auto kv_v   = ctx->alloc_shared((ctx_len + T) * nhkv * hd * 2, true);
        auto sel_c  = ctx->alloc_shared(T * 2052 * 4, true);
        auto sel_n  = ctx->alloc_shared(T * 4, true);

        auto rlog   = ctx->alloc_shared(T * n_exp * 4, true);
        auto eids   = ctx->alloc_shared(T * top_k * 4, true);
        auto ewts   = ctx->alloc_shared(T * top_k * 4, true);
        auto moe_meta  = ctx->alloc_shared((4 + 4 * (size_t)n_exp + (size_t)T * top_k) * 4, true);
        auto moe_slots = ctx->alloc_shared((size_t)T * top_k * E * 4, true);
        {
            // Realistic (uniform-random) expert routing: with all-zero bench weights the
            // router logits collapse to a tie and only experts 0..7 are ever read, which
            // drastically understates prefill MoE weight traffic.
            auto* id = static_cast<uint32_t*>(eids->cpu_ptr);
            auto* wt = static_cast<float*>(ewts->cpu_ptr);
            uint64_t s = 0x9E3779B97F4A7C15ull;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                    id[t * top_k + k] = static_cast<uint32_t>((s >> 17) % n_exp);
                    wt[t * top_k + k] = 1.0f / top_k;
                }
                for (uint32_t k = 0; k < top_k; ++k) {
                    for (uint32_t j = 0; j < k; ++j) {
                        if (id[t * top_k + k] == id[t * top_k + j]) {
                            id[t * top_k + k] = (id[t * top_k + k] + 37u) % n_exp;
                        }
                    }
                }
            }
        }
        auto mg     = ctx->alloc_shared(T * top_k * ff_exp * 4, true);
        auto mu     = ctx->alloc_shared(T * top_k * ff_exp * 4, true);
        auto mact   = ctx->alloc_shared(T * top_k * ff_exp * 4, true);
        auto sg     = ctx->alloc_shared(T * ff_sh * 4, true);
        auto su     = ctx->alloc_shared(T * ff_sh * 4, true);
        auto sact   = ctx->alloc_shared(T * ff_sh * 4, true);
        auto sout   = ctx->alloc_shared(T * E * 4, true);
        auto ssc    = ctx->alloc_shared(T * 4, true);
        auto logits = ctx->alloc_shared(n_vocab * 4, true);

        const uint32_t stride_gu = static_cast<uint32_t>(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp));
        const uint32_t stride_dn = static_cast<uint32_t>(ggml_nbytes(GGMLType::IQ3_S, ff_exp, E));

        const bool concurrent = (T < 8u);
        ctx->begin_batch(concurrent && !serial_enc);
        for (uint32_t il = 0; il < 40; ++il) {
            if (il == 0) {
                k_hc_grouped_rmsnorm(*ctx, {res_hc.get(), 0}, {w_hc_norm.get(), 0}, {xn.get(), 0}, E, HC, T, 1e-6f);
                ctx->memory_barrier();
            }
            if (concurrent) {
                k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0},
                                      {lo.get(), 0}, {inj.get(), 0}, T, HCD, HC, LR, true);
                ctx->memory_barrier();
                k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {w_hc_up.get(), 0},
                                       {xn.get(), 0}, {mixed.get(), 0}, T, E, HC, LR);
            } else {
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0}, {lo_inj.get(), 0}, T, LR + HC, HCD);
                k_hc_split_down_inject_silu(*ctx, {lo_inj.get(), 0}, {lo.get(), 0}, {inj.get(), 0}, HC, LR, T);
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {lo.get(), 0}, {w_hc_up.get(), 0}, {gate.get(), 0}, T, HCD, LR);
                k_hc_pre_gated_mean(*ctx, {xn.get(), 0}, {gate.get(), 0}, {mixed.get(), 0}, E, HC, T);
            }
            ctx->memory_barrier();

            if ((il + 1) % 4 != 0) {
                k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {w_qkvz.get(), 0}, {qkvz.get(), 0}, T, conv_dim + d_inner, E);
                k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {w_ba.get(), 0}, {ba.get(), 0}, T, 2 * n_v_h, E);
                ctx->memory_barrier();
                if (T > 1) {
                    k_split_2(*ctx, {qkvz.get(), 0}, {qkv_sp.get(), 0}, {z_sp.get(), 0}, conv_dim, d_inner, T);
                    ctx->memory_barrier();
                }
                k_gdn_conv1d_silu_l2norm_fused(*ctx, T == 1 ? MetalBufferView{qkvz.get(), 0} : MetalBufferView{qkv_sp.get(), 0},
                                               {w_conv.get(), 0}, {cstate.get(), 0},
                                               {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                               conv_dim, T, 4, d_state, n_k_h, d_state, n_v_h, 1e-6f);
                ctx->memory_barrier();
                k_gdn_recurrent_step_fused(*ctx, {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                           {ba.get(), 0}, {w_dt.get(), 0}, {w_a.get(), 0},
                                           {w_snorm.get(), 0},
                                           T == 1 ? MetalBufferView{qkvz.get(), conv_dim * 4} : MetalBufferView{z_sp.get(), 0},
                                           {sstate.get(), 0}, {g_norm.get(), 0},
                                           d_state, n_k_h, n_v_h, T, 1e-6f);
                ctx->memory_barrier();
                k_matmul(*ctx, scratch, GGMLType::Q5_K, {g_norm.get(), 0}, {w_sout.get(), 0}, {bout.get(), 0}, T, E, d_inner);
            } else {
                k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {w_wq.get(), 0}, {q_full.get(), 0}, T, 2 * nh * hd, E);
                k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {w_wk.get(), 0}, {k_qsa.get(), 0}, T, nhkv * hd, E);
                k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {w_wv.get(), 0}, {v_qsa.get(), 0}, T, nhkv * hd, E);
                ctx->memory_barrier();
                k_qsa_prepare_qkv_rope(*ctx, {q_full.get(), 0}, {k_qsa.get(), 0}, {v_qsa.get(), 0},
                                       {w_qn.get(), 0}, {w_kn.get(), 0}, {pos4.get(), 0},
                                       {q_r.get(), 0}, {q_g.get(), 0}, {kv_k.get(), 0}, {kv_v.get(), 0},
                                       hd, nh, nhkv, T, ctx_len, ctx_len + T, 64, 11, 11, 10, 1e7f, 1e-6f);
                ctx->memory_barrier();
                k_qsa_flash_attn_gate(*ctx, {q_r.get(), 0}, {q_g.get(), 0}, {kv_k.get(), 0}, {kv_v.get(), 0},
                                      {sel_c.get(), 0}, {sel_n.get(), 0}, {a_out.get(), 0},
                                      hd, nh, nhkv, T, ctx_len, ctx_len + T, 2052, false, 1.0f / 16.0f);
                ctx->memory_barrier();
                k_matmul(*ctx, scratch, GGMLType::Q5_K, {a_out.get(), 0}, {w_wo.get(), 0}, {bout.get(), 0}, T, E, nh * hd);
            }
            ctx->memory_barrier();
            MetalBufferView wn_v{w_hc_norm.get(), 0};
            MetalBufferView xn_v{xn.get(), 0};
            k_hc_post_combine_fused(*ctx, {res_hc.get(), 0}, {bout.get(), 0}, {inj.get(), 0},
                                    nullptr, nullptr, &wn_v, &xn_v, E, HC, T, 1e-6f);
            ctx->memory_barrier();

            if (concurrent) {
                k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0},
                                      {lo.get(), 0}, {inj.get(), 0}, T, HCD, HC, LR, true);
                ctx->memory_barrier();
                k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {w_hc_up.get(), 0},
                                       {xn.get(), 0}, {mixed.get(), 0}, T, E, HC, LR);
            } else {
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0}, {lo_inj.get(), 0}, T, LR + HC, HCD);
                k_hc_split_down_inject_silu(*ctx, {lo_inj.get(), 0}, {lo.get(), 0}, {inj.get(), 0}, HC, LR, T);
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {lo.get(), 0}, {w_hc_up.get(), 0}, {gate.get(), 0}, T, HCD, LR);
                k_hc_pre_gated_mean(*ctx, {xn.get(), 0}, {gate.get(), 0}, {mixed.get(), 0}, E, HC, T);
            }
            ctx->memory_barrier();

            k_matmul(*ctx, scratch, GGMLType::F32, {mixed.get(), 0}, {w_router.get(), 0}, {rlog.get(), 0}, T, n_exp, E);
            if (concurrent) {
                k_gemv_gate_up_swiglu(*ctx, GGMLType::Q8_0, {mixed.get(), 0}, {w_sgate.get(), 0}, {w_sup.get(), 0},
                                      {sact.get(), 0}, T, ff_sh, E);
            } else {
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {mixed.get(), 0}, {w_sgate.get(), 0}, {sg.get(), 0}, T, ff_sh, E);
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {mixed.get(), 0}, {w_sup.get(), 0}, {su.get(), 0}, T, ff_sh, E);
            }
            k_matmul(*ctx, scratch, GGMLType::F32, {mixed.get(), 0}, {w_sinp.get(), 0}, {ssc.get(), 0}, T, 1, E);
            ctx->memory_barrier();

            const bool grouped_prefill = !concurrent;
            if (grouped_prefill) {
                k_moe_build_expert_groups(*ctx, {eids.get(), 0}, {moe_meta.get(), 0}, n_exp, top_k, T);
            } else {
                k_moe_router_topk(*ctx, {rlog.get(), 0}, {eids.get(), 0}, {ewts.get(), 0}, n_exp, top_k, T);
            }
            if (concurrent) {
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {sact.get(), 0}, {w_sdn.get(), 0}, {sout.get(), 0}, T, E, ff_sh);
            } else {
                k_silu_mul(*ctx, {sg.get(), 0}, {su.get(), 0}, {sact.get(), 0}, T * ff_sh);
            }
            ctx->memory_barrier();

            if (grouped_prefill) {
                k_moe_gate_up_swiglu_grouped_x(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0},
                                               {w_egate.get(), 0}, {w_eup.get(), 0}, {moe_meta.get(), 0},
                                               {mact.get(), 0}, T, ff_exp, E, top_k, n_exp, stride_gu);
            } else {
                k_moe_gate_up_swiglu(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0}, {w_egate.get(), 0}, {w_eup.get(), 0},
                                     {eids.get(), 0}, {mact.get(), 0}, T, ff_exp, E, top_k, stride_gu);
            }
            if (!concurrent) {
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {sact.get(), 0}, {w_sdn.get(), 0}, {sout.get(), 0}, T, E, ff_sh);
            }
            ctx->memory_barrier();

            if (grouped_prefill) {
                k_moe_down_slots_grouped_x(*ctx, GGMLType::IQ3_S, {mact.get(), 0}, {w_edn.get(), 0},
                                           {moe_meta.get(), 0}, {moe_slots.get(), 0},
                                           T, E, ff_exp, top_k, stride_dn);
                ctx->memory_barrier();
                k_moe_slots_reduce_weighted(*ctx, {moe_slots.get(), 0}, {ewts.get(), 0},
                                            {bout.get(), 0}, E, top_k, T);
            } else {
                k_moe_down_weighted(*ctx, GGMLType::IQ3_S, {mact.get(), 0}, {w_edn.get(), 0}, {eids.get(), 0}, {ewts.get(), 0},
                                    {bout.get(), 0}, T, E, ff_exp, top_k, stride_dn);
            }
            ctx->memory_barrier();

            MetalBufferView sh_o{sout.get(), 0}, sh_s{ssc.get(), 0};
            k_hc_post_combine_fused(*ctx, {res_hc.get(), 0}, {bout.get(), 0}, {inj.get(), 0},
                                    &sh_o, &sh_s, &wn_v, &xn_v, E, HC, T, 1e-6f);
            ctx->memory_barrier();
            if (il + 1u < 40u && (il + 1u) % chunk_layers == 0u) ctx->commit_and_continue(concurrent && !serial_enc);
        }
        if (concurrent) {
            k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0},
                                  {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, false);
            ctx->memory_barrier();
            k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {w_hc_up.get(), 0},
                                   {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
            ctx->memory_barrier();
        }
        k_matmul(*ctx, scratch, GGMLType::Q6_K, {mixed.get(), 0}, {w_out.get(), 0}, {logits.get(), 0}, 1, n_vocab, E);
        ctx->end_batch_and_wait();
        return ctx->last_gpu_ms();
    };

    // Warmup
    run_full_pass(1, 64);

    double dec_ms = 0.0;
    auto wall0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; ++i) dec_ms += run_full_pass(1, 128);
    auto wall1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count() / 5.0;
    dec_ms /= 5.0;
    std::printf("  Full 40-Layer Decode (T=1, ctx=128):  %6.2f ms/tok -> %.2f tok/s (GPU) | wall %.2f ms -> %.2f tok/s\n",
                dec_ms, 1000.0 / dec_ms, wall_ms, 1000.0 / wall_ms);

    double v3_ms = 0.0;
    for (int i = 0; i < 3; ++i) v3_ms += run_full_pass(3, 128);
    v3_ms /= 3.0;
    std::printf("  Full 40-Layer Verify (T=3, ctx=128):  %6.2f ms/step -> %.2f tok/s (@2.6 tok/step w/ MTP)\n",
                v3_ms, 2.6 * 1000.0 / v3_ms);

    double active_gb_per_tok = 2.39;
    std::printf("  Active-DRAM-BW analytical ceiling (~2.39 GB/tok @ %.0f GB/s): %.1f tok/s\n",
                raw_gbps, raw_gbps / active_gb_per_tok);

    double pre_ms = run_full_pass(128, 0);
    std::printf("  Full 40-Layer Prefill (T=128, MPP):     %6.2f ms (TTFT) -> %.2f tok/s\n\n",
                pre_ms, 128.0 * 1000.0 / pre_ms);

    // [5] Cold-DRAM 40-Layer Per-Component & Distinct-Weight Benchmark
    std::printf("[5] Cold-DRAM 40-Layer Distinct-Weight Benchmark (T=1 Decode & Component Breakdown):\n");
    {
        struct ColdLayer {
            std::shared_ptr<MetalBuffer> hc_di, hc_up, qkvz, ba, sout, wq, wk, wv, wo;
            std::shared_ptr<MetalBuffer> router, egate, eup, edn, sgate, sup, sdn;
        };
        std::vector<ColdLayer> clayers(40);
        size_t total_alloc = 0;
        for (uint32_t il = 0; il < 40; ++il) {
            auto& C = clayers[il];
            auto mk = [&](size_t b) {
                total_alloc += b;
                auto buf = ctx->alloc_shared(b, false);
                std::memset(buf->cpu_ptr, 0, b);
                return buf;
            };
            C.hc_di  = mk(ggml_nbytes(GGMLType::Q8_0, HCD, LR + HC) * 2); // attn + ffn
            C.hc_up  = mk(ggml_nbytes(GGMLType::Q8_0, LR, HCD) * 2);
            if ((il + 1) % 4 != 0) {
                C.qkvz = mk(ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner));
                C.ba   = mk(ggml_nbytes(GGMLType::BF16, E, 2 * n_v_h));
                C.sout = mk(ggml_nbytes(GGMLType::Q5_K, d_inner, E));
            } else {
                C.wq = mk(ggml_nbytes(GGMLType::IQ4_XS, E, 2 * nh * hd));
                C.wk = mk(ggml_nbytes(GGMLType::BF16, E, nhkv * hd));
                C.wv = mk(ggml_nbytes(GGMLType::BF16, E, nhkv * hd));
                C.wo = mk(ggml_nbytes(GGMLType::Q5_K, nh * hd, E));
            }
            C.router = mk(ggml_nbytes(GGMLType::F32, E, n_exp));
            // Allocate 8 active experts per layer (stride = 1 expert) to keep bench alloc ~2.4 GB while busting SLC
            C.egate  = mk(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8));
            C.eup    = mk(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp, 8));
            C.edn    = mk(ggml_nbytes(GGMLType::IQ3_S, ff_exp, E, 8));
            C.sgate  = mk(ggml_nbytes(GGMLType::Q8_0, E, ff_sh));
            C.sup    = mk(ggml_nbytes(GGMLType::Q8_0, E, ff_sh));
            C.sdn    = mk(ggml_nbytes(GGMLType::Q8_0, ff_sh, E));
        }

        auto res_hc = ctx->alloc_shared(HCD * 4, true);
        auto xn     = ctx->alloc_shared(HCD * 4, true);
        auto lo     = ctx->alloc_shared(LR * 4, true);
        auto inj    = ctx->alloc_shared(HC * 4, true);
        auto mixed  = ctx->alloc_shared(E * 4, true);
        auto bout   = ctx->alloc_shared(E * 4, true);
        auto qkvz   = ctx->alloc_shared((conv_dim + d_inner) * 4, true);
        auto q_gdn  = ctx->alloc_shared(n_k_h * d_state * 4, true);
        auto k_gdn  = ctx->alloc_shared(n_k_h * d_state * 4, true);
        auto v_gdn  = ctx->alloc_shared(d_inner * 4, true);
        auto ba     = ctx->alloc_shared(2 * n_v_h * 4, true);
        auto g_norm = ctx->alloc_shared(d_inner * 4, true);
        auto cstate = ctx->alloc_shared(3 * conv_dim * 4, true);
        auto sstate = ctx->alloc_shared(d_state * d_state * n_v_h * 4, true);
        auto q_full = ctx->alloc_shared(2 * nh * hd * 4, true);
        auto k_qsa  = ctx->alloc_shared(nhkv * hd * 4, true);
        auto v_qsa  = ctx->alloc_shared(nhkv * hd * 4, true);
        auto q_r    = ctx->alloc_shared(nh * hd * 4, true);
        auto q_g    = ctx->alloc_shared(nh * hd * 4, true);
        auto a_out  = ctx->alloc_shared(nh * hd * 4, true);
        auto pos4   = ctx->alloc_shared(4 * 4, true);
        auto kv_k   = ctx->alloc_shared(132 * nhkv * hd * 2, true);
        auto kv_v   = ctx->alloc_shared(132 * nhkv * hd * 2, true);
        auto sel_c  = ctx->alloc_shared(2052 * 4, true);
        auto sel_n  = ctx->alloc_shared(4, true);
        auto rlog   = ctx->alloc_shared(n_exp * 4, true);
        auto eids   = ctx->alloc_shared(top_k * 4, true);
        auto ewts   = ctx->alloc_shared(top_k * 4, true);
        for (uint32_t k = 0; k < top_k; ++k) {
            static_cast<uint32_t*>(eids->cpu_ptr)[k] = k;
            static_cast<float*>(ewts->cpu_ptr)[k] = 0.125f;
        }
        auto mact   = ctx->alloc_shared(top_k * ff_exp * 4, true);
        auto sact   = ctx->alloc_shared(ff_sh * 4, true);
        auto sout   = ctx->alloc_shared(E * 4, true);
        auto ssc    = ctx->alloc_shared(4, true);
        auto logits = ctx->alloc_shared(n_vocab * 4, true);

        const uint32_t stride_gu = static_cast<uint32_t>(ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp));
        const uint32_t stride_dn = static_cast<uint32_t>(ggml_nbytes(GGMLType::IQ3_S, ff_exp, E));
        const size_t di_sz = ggml_nbytes(GGMLType::Q8_0, HCD, LR + HC);
        const size_t up_sz = ggml_nbytes(GGMLType::Q8_0, LR, HCD);

        static const bool serial_enc2 = (std::getenv("NUOMI_SERIAL") != nullptr);
        auto run_cold = [&]() {
            ctx->begin_batch(!serial_enc2);
            for (uint32_t il = 0; il < 40; ++il) {
                const auto& C = clayers[il];
                if (il == 0) {
                    k_hc_grouped_rmsnorm(*ctx, {res_hc.get(), 0}, {w_hc_norm.get(), 0}, {xn.get(), 0}, E, HC, 1, 1e-6f);
                    ctx->memory_barrier();
                }
                k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {C.hc_di.get(), 0}, {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
                ctx->memory_barrier();
                k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {C.hc_up.get(), 0}, {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
                ctx->memory_barrier();
                if ((il + 1) % 4 != 0) {
                    k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {C.qkvz.get(), 0}, {qkvz.get(), 0}, 1, conv_dim + d_inner, E);
                    k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.ba.get(), 0}, {ba.get(), 0}, 1, 2 * n_v_h, E);
                    ctx->memory_barrier();
                    k_gdn_conv1d_silu_l2norm_fused(*ctx, {qkvz.get(), 0}, {w_conv.get(), 0}, {cstate.get(), 0},
                                                   {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                                   conv_dim, 1, 4, d_state, n_k_h, d_state, n_v_h, 1e-6f);
                    ctx->memory_barrier();
                    k_gdn_recurrent_step_fused(*ctx, {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                               {ba.get(), 0}, {w_dt.get(), 0}, {w_a.get(), 0},
                                               {w_snorm.get(), 0}, {qkvz.get(), conv_dim * 4},
                                               {sstate.get(), 0}, {g_norm.get(), 0}, d_state, n_k_h, n_v_h, 1, 1e-6f);
                    ctx->memory_barrier();
                    k_matmul(*ctx, scratch, GGMLType::Q5_K, {g_norm.get(), 0}, {C.sout.get(), 0}, {bout.get(), 0}, 1, E, d_inner);
                } else {
                    k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {C.wq.get(), 0}, {q_full.get(), 0}, 1, 2 * nh * hd, E);
                    k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.wk.get(), 0}, {k_qsa.get(), 0}, 1, nhkv * hd, E);
                    k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.wv.get(), 0}, {v_qsa.get(), 0}, 1, nhkv * hd, E);
                    ctx->memory_barrier();
                    k_qsa_prepare_qkv_rope(*ctx, {q_full.get(), 0}, {k_qsa.get(), 0}, {v_qsa.get(), 0},
                                           {w_qn.get(), 0}, {w_kn.get(), 0}, {pos4.get(), 0},
                                           {q_r.get(), 0}, {q_g.get(), 0}, {kv_k.get(), 0}, {kv_v.get(), 0},
                                           hd, nh, nhkv, 1, 128, 132, 64, 11, 11, 10, 1e7f, 1e-6f);
                    ctx->memory_barrier();
                    k_qsa_flash_attn_gate(*ctx, {q_r.get(), 0}, {q_g.get(), 0}, {kv_k.get(), 0}, {kv_v.get(), 0},
                                          {sel_c.get(), 0}, {sel_n.get(), 0}, {a_out.get(), 0},
                                          hd, nh, nhkv, 1, 128, 129, 2052, false, 1.0f / 16.0f);
                    ctx->memory_barrier();
                    k_matmul(*ctx, scratch, GGMLType::Q5_K, {a_out.get(), 0}, {C.wo.get(), 0}, {bout.get(), 0}, 1, E, nh * hd);
                }
                ctx->memory_barrier();
                MetalBufferView wn_v{w_hc_norm.get(), 0}, xn_v{xn.get(), 0};
                k_hc_post_combine_fused(*ctx, {res_hc.get(), 0}, {bout.get(), 0}, {inj.get(), 0},
                                        nullptr, nullptr, &wn_v, &xn_v, E, HC, 1, 1e-6f);
                ctx->memory_barrier();
                k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {C.hc_di.get(), di_sz}, {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
                ctx->memory_barrier();
                k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {C.hc_up.get(), up_sz}, {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
                ctx->memory_barrier();
                k_matmul(*ctx, scratch, GGMLType::F32, {mixed.get(), 0}, {C.router.get(), 0}, {rlog.get(), 0}, 1, n_exp, E);
                k_gemv_gate_up_swiglu(*ctx, GGMLType::Q8_0, {mixed.get(), 0}, {C.sgate.get(), 0}, {C.sup.get(), 0}, {sact.get(), 0}, 1, ff_sh, E);
                k_matmul(*ctx, scratch, GGMLType::F32, {mixed.get(), 0}, {w_sinp.get(), 0}, {ssc.get(), 0}, 1, 1, E);
                ctx->memory_barrier();
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {sact.get(), 0}, {C.sdn.get(), 0}, {sout.get(), 0}, 1, E, ff_sh);
                k_moe_gate_up_swiglu(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0}, {C.egate.get(), 0}, {C.eup.get(), 0},
                                     {eids.get(), 0}, {mact.get(), 0}, 1, ff_exp, E, top_k, stride_gu);
                ctx->memory_barrier();
                k_moe_down_weighted(*ctx, GGMLType::IQ3_S, {mact.get(), 0}, {C.edn.get(), 0}, {eids.get(), 0}, {ewts.get(), 0},
                                    {bout.get(), 0}, 1, E, ff_exp, top_k, stride_dn);
                ctx->memory_barrier();
                MetalBufferView sh_o{sout.get(), 0}, sh_s{ssc.get(), 0};
                k_hc_post_combine_fused(*ctx, {res_hc.get(), 0}, {bout.get(), 0}, {inj.get(), 0},
                                        &sh_o, &sh_s, &wn_v, &xn_v, E, HC, 1, 1e-6f);
                ctx->memory_barrier();
            }
            k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {w_hc_di.get(), 0}, {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, false);
            ctx->memory_barrier();
            k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {w_hc_up.get(), 0}, {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
            ctx->memory_barrier();
            k_matmul(*ctx, scratch, GGMLType::Q6_K, {mixed.get(), 0}, {w_out.get(), 0}, {logits.get(), 0}, 1, n_vocab, E);
            ctx->end_batch_and_wait();
            return ctx->last_gpu_ms();
        };

        run_cold(); // warmup
        double cold_ms = 0.0;
        for (int i = 0; i < 5; ++i) cold_ms += run_cold();
        cold_ms /= 5.0;
        std::printf("  Active Distinct Weights Allocated: %.2f GB\n", total_alloc / 1e9);
        std::printf("  Cold-DRAM 40-Layer Decode (T=1):   %6.2f ms/tok -> %.2f tok/s\n",
                    cold_ms, 1000.0 / cold_ms);

        // Component breakdown (warm & cold)
        auto bench_comp = [&](auto fn, int iters = 5) {
            fn();
            double tot = 0.0;
            for (int i = 0; i < iters; ++i) {
                ctx->begin_batch(true);
                fn();
                ctx->end_batch_and_wait();
                tot += ctx->last_gpu_ms();
            }
            return tot / iters;
        };
        double ms_hc = bench_comp([&]() {
            for (uint32_t il = 0; il < 40; ++il) {
                const auto& C = clayers[il];
                k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {C.hc_di.get(), 0}, {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
                ctx->memory_barrier();
                k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {C.hc_up.get(), 0}, {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
                ctx->memory_barrier();
                k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {C.hc_di.get(), di_sz}, {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
                ctx->memory_barrier();
                k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {C.hc_up.get(), up_sz}, {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
                ctx->memory_barrier();
                MetalBufferView wn_v{w_hc_norm.get(), 0}, xn_v{xn.get(), 0}, sh_o{sout.get(), 0}, sh_s{ssc.get(), 0};
                k_hc_post_combine_fused(*ctx, {res_hc.get(), 0}, {bout.get(), 0}, {inj.get(), 0}, nullptr, nullptr, &wn_v, &xn_v, E, HC, 1, 1e-6f);
                k_hc_post_combine_fused(*ctx, {res_hc.get(), 0}, {bout.get(), 0}, {inj.get(), 0}, &sh_o, &sh_s, &wn_v, &xn_v, E, HC, 1, 1e-6f);
                ctx->memory_barrier();
            }
        });
        double ms_gdn = bench_comp([&]() {
            for (uint32_t il = 0; il < 40; ++il) {
                if ((il + 1) % 4 == 0) continue;
                const auto& C = clayers[il];
                k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {C.qkvz.get(), 0}, {qkvz.get(), 0}, 1, conv_dim + d_inner, E);
                k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.ba.get(), 0}, {ba.get(), 0}, 1, 2 * n_v_h, E);
                ctx->memory_barrier();
                k_gdn_conv1d_silu_l2norm_fused(*ctx, {qkvz.get(), 0}, {w_conv.get(), 0}, {cstate.get(), 0},
                                               {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                               conv_dim, 1, 4, d_state, n_k_h, d_state, n_v_h, 1e-6f);
                ctx->memory_barrier();
                k_gdn_recurrent_step_fused(*ctx, {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                           {ba.get(), 0}, {w_dt.get(), 0}, {w_a.get(), 0},
                                           {w_snorm.get(), 0}, {qkvz.get(), conv_dim * 4},
                                           {sstate.get(), 0}, {g_norm.get(), 0}, d_state, n_k_h, n_v_h, 1, 1e-6f);
                ctx->memory_barrier();
                k_matmul(*ctx, scratch, GGMLType::Q5_K, {g_norm.get(), 0}, {C.sout.get(), 0}, {bout.get(), 0}, 1, E, d_inner);
                ctx->memory_barrier();
            }
        });
        double ms_qsa = bench_comp([&]() {
            for (uint32_t il = 0; il < 40; ++il) {
                if ((il + 1) % 4 != 0) continue;
                const auto& C = clayers[il];
                k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {C.wq.get(), 0}, {q_full.get(), 0}, 1, 2 * nh * hd, E);
                k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.wk.get(), 0}, {k_qsa.get(), 0}, 1, nhkv * hd, E);
                k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.wv.get(), 0}, {v_qsa.get(), 0}, 1, nhkv * hd, E);
                ctx->memory_barrier();
                k_qsa_prepare_qkv_rope(*ctx, {q_full.get(), 0}, {k_qsa.get(), 0}, {v_qsa.get(), 0},
                                       {w_qn.get(), 0}, {w_kn.get(), 0}, {pos4.get(), 0},
                                       {q_r.get(), 0}, {q_g.get(), 0}, {kv_k.get(), 0}, {kv_v.get(), 0},
                                       hd, nh, nhkv, 1, 128, 132, 64, 11, 11, 10, 1e7f, 1e-6f);
                ctx->memory_barrier();
                k_qsa_flash_attn_gate(*ctx, {q_r.get(), 0}, {q_g.get(), 0}, {kv_k.get(), 0}, {kv_v.get(), 0},
                                      {sel_c.get(), 0}, {sel_n.get(), 0}, {a_out.get(), 0},
                                      hd, nh, nhkv, 1, 128, 129, 2052, false, 1.0f / 16.0f);
                ctx->memory_barrier();
                k_matmul(*ctx, scratch, GGMLType::Q5_K, {a_out.get(), 0}, {C.wo.get(), 0}, {bout.get(), 0}, 1, E, nh * hd);
                ctx->memory_barrier();
            }
        });
        double ms_moe = bench_comp([&]() {
            for (uint32_t il = 0; il < 40; ++il) {
                const auto& C = clayers[il];
                k_matmul(*ctx, scratch, GGMLType::F32, {mixed.get(), 0}, {C.router.get(), 0}, {rlog.get(), 0}, 1, n_exp, E);
                k_gemv_gate_up_swiglu(*ctx, GGMLType::Q8_0, {mixed.get(), 0}, {C.sgate.get(), 0}, {C.sup.get(), 0}, {sact.get(), 0}, 1, ff_sh, E);
                k_matmul(*ctx, scratch, GGMLType::F32, {mixed.get(), 0}, {w_sinp.get(), 0}, {ssc.get(), 0}, 1, 1, E);
                ctx->memory_barrier();
                k_matmul(*ctx, scratch, GGMLType::Q8_0, {sact.get(), 0}, {C.sdn.get(), 0}, {sout.get(), 0}, 1, E, ff_sh);
                k_moe_gate_up_swiglu(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0}, {C.egate.get(), 0}, {C.eup.get(), 0},
                                     {eids.get(), 0}, {mact.get(), 0}, 1, ff_exp, E, top_k, stride_gu);
                ctx->memory_barrier();
                k_moe_down_weighted(*ctx, GGMLType::IQ3_S, {mact.get(), 0}, {C.edn.get(), 0}, {eids.get(), 0}, {ewts.get(), 0},
                                    {bout.get(), 0}, 1, E, ff_exp, top_k, stride_dn);
                ctx->memory_barrier();
            }
        });
        double ms_out = bench_comp([&]() {
            k_matmul(*ctx, scratch, GGMLType::Q6_K, {mixed.get(), 0}, {w_out.get(), 0}, {logits.get(), 0}, 1, n_vocab, E);
        });
        std::printf("  Breakdown: HC=%.2f ms | GDN(30)=%.2f ms | QSA(10)=%.2f ms | MoE+Sh(40)=%.2f ms | Out=%.2f ms (sum=%.2f ms)\n",
                    ms_hc, ms_gdn, ms_qsa, ms_moe, ms_out, ms_hc + ms_gdn + ms_qsa + ms_moe + ms_out);

        // ---- [6] Fine-grained per-kernel bandwidth (cold distinct weights, 40 layers) ----
        std::printf("\n[6] Per-Kernel Cold-Weight Bandwidth Breakdown:\n");
        auto bench_k = [&](auto fn, int iters = 5) {
            fn();
            double tot = 0.0;
            for (int i = 0; i < iters; ++i) {
                ctx->begin_batch(true);
                fn();
                ctx->end_batch_and_wait();
                tot += ctx->last_gpu_ms();
            }
            return tot / iters;
        };
        auto report_k = [&](const char* name, double ms, double bytes) {
            std::printf("  %-22s %6.2f ms | %7.1f MB | %7.2f GB/s\n",
                        name, ms, bytes / 1e6, bytes / 1e6 / ms);
        };
        const double hc_di_b = 80.0 * di_sz;      // attn + ffn, 2 goroutines each? (40 layers x 2)
        const double hc_up_b = 80.0 * up_sz;
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {C.hc_di.get(), 0}, {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
                    k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {C.hc_up.get(), 0}, {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
                    ctx->memory_barrier();
                }
            });
            report_k("HC di+up (pair)", ms, hc_di_b + hc_up_b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_hc_down_inject_silu(*ctx, GGMLType::Q8_0, {xn.get(), 0}, {C.hc_di.get(), 0}, {lo.get(), 0}, {inj.get(), 0}, 1, HCD, HC, LR, true);
                    ctx->memory_barrier();
                }
            });
            report_k("HC down_inject", ms, 40.0 * di_sz);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_hc_up_pre_gated_mean(*ctx, GGMLType::Q8_0, {lo.get(), 0}, {C.hc_up.get(), 0}, {xn.get(), 0}, {mixed.get(), 0}, 1, E, HC, LR);
                    ctx->memory_barrier();
                }
            });
            report_k("HC up_pre_gated", ms, 40.0 * up_sz);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    if ((il + 1) % 4 != 0) {
                        k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {C.qkvz.get(), 0}, {qkvz.get(), 0}, 1, conv_dim + d_inner, E);
                        ctx->memory_barrier();
                    }
                }
            });
            const size_t b = (size_t)ggml_nbytes(GGMLType::IQ4_XS, E, conv_dim + d_inner);
            report_k("GDN qkvz (IQ4_XS)", ms, 30.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    if ((il + 1) % 4 != 0) {
                        k_matmul(*ctx, scratch, GGMLType::Q5_K, {g_norm.get(), 0}, {C.sout.get(), 0}, {bout.get(), 0}, 1, E, d_inner);
                        ctx->memory_barrier();
                    }
                }
            });
            const size_t b = (size_t)ggml_nbytes(GGMLType::Q5_K, d_inner, E);
            report_k("GDN sout (Q5_K)", ms, 30.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    if ((il + 1) % 4 != 0) {
                        k_gdn_conv1d_silu_l2norm_fused(*ctx, {qkvz.get(), 0}, {w_conv.get(), 0}, {cstate.get(), 0},
                                                       {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                                       conv_dim, 1, 4, d_state, n_k_h, d_state, n_v_h, 1e-6f);
                        ctx->memory_barrier();
                        k_gdn_recurrent_step_fused(*ctx, {q_gdn.get(), 0}, {k_gdn.get(), 0}, {v_gdn.get(), 0},
                                                   {ba.get(), 0}, {w_dt.get(), 0}, {w_a.get(), 0},
                                                   {w_snorm.get(), 0}, {qkvz.get(), conv_dim * 4},
                                                   {sstate.get(), 0}, {g_norm.get(), 0}, d_state, n_k_h, n_v_h, 1, 1e-6f);
                        ctx->memory_barrier();
                    }
                }
            });
            report_k("GDN conv+recur x30", ms, 30.0 * (conv_dim * 4.0 * 3.0 + (double)d_inner * 4.0));
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    if ((il + 1) % 4 == 0) {
                        k_matmul(*ctx, scratch, GGMLType::IQ4_XS, {mixed.get(), 0}, {C.wq.get(), 0}, {q_full.get(), 0}, 1, 2 * nh * hd, E);
                        k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.wk.get(), 0}, {k_qsa.get(), 0}, 1, nhkv * hd, E);
                        k_matmul(*ctx, scratch, GGMLType::BF16, {mixed.get(), 0}, {C.wv.get(), 0}, {v_qsa.get(), 0}, 1, nhkv * hd, E);
                        ctx->memory_barrier();
                    }
                }
            });
            double b = 10.0 * (double)ggml_nbytes(GGMLType::IQ4_XS, E, 2 * nh * hd);
            b += 20.0 * (double)ggml_nbytes(GGMLType::BF16, E, nhkv * hd);
            report_k("QSA qkv (IQ4+BF16)", ms, b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    if ((il + 1) % 4 == 0) {
                        k_matmul(*ctx, scratch, GGMLType::Q5_K, {a_out.get(), 0}, {C.wo.get(), 0}, {bout.get(), 0}, 1, E, nh * hd);
                        ctx->memory_barrier();
                    }
                }
            });
            const size_t b = (size_t)ggml_nbytes(GGMLType::Q5_K, nh * hd, E);
            report_k("QSA wo (Q5_K)", ms, 10.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_matmul(*ctx, scratch, GGMLType::F32, {mixed.get(), 0}, {C.router.get(), 0}, {rlog.get(), 0}, 1, n_exp, E);
                    ctx->memory_barrier();
                }
            });
            const size_t b = (size_t)ggml_nbytes(GGMLType::F32, E, n_exp);
            report_k("MoE router (F32)", ms, 40.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_gemv_gate_up_swiglu(*ctx, GGMLType::Q8_0, {mixed.get(), 0}, {C.sgate.get(), 0}, {C.sup.get(), 0}, {sact.get(), 0}, 1, ff_sh, E);
                    ctx->memory_barrier();
                }
            });
            const size_t b = 2 * (size_t)ggml_nbytes(GGMLType::Q8_0, E, ff_sh);
            report_k("Shared gate_up (Q8_0)", ms, 40.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_matmul(*ctx, scratch, GGMLType::Q8_0, {sact.get(), 0}, {C.sdn.get(), 0}, {sout.get(), 0}, 1, E, ff_sh);
                    ctx->memory_barrier();
                }
            });
            const size_t b = (size_t)ggml_nbytes(GGMLType::Q8_0, ff_sh, E);
            report_k("Shared down (Q8_0)", ms, 40.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_moe_gate_up_swiglu(*ctx, GGMLType::IQ2_XXS, {mixed.get(), 0}, {C.egate.get(), 0}, {C.eup.get(), 0},
                                         {eids.get(), 0}, {mact.get(), 0}, 1, ff_exp, E, top_k, stride_gu);
                    ctx->memory_barrier();
                }
            });
            const size_t b = 2 * (size_t)ggml_nbytes(GGMLType::IQ2_XXS, E, ff_exp) * top_k;
            report_k("MoE gate_up (IQ2_XXS)", ms, 40.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    const auto& C = clayers[il];
                    k_moe_down_weighted(*ctx, GGMLType::IQ3_S, {mact.get(), 0}, {C.edn.get(), 0}, {eids.get(), 0}, {ewts.get(), 0},
                                        {bout.get(), 0}, 1, E, ff_exp, top_k, stride_dn);
                    ctx->memory_barrier();
                }
            });
            const size_t b = (size_t)ggml_nbytes(GGMLType::IQ3_S, ff_exp, E) * top_k;
            report_k("MoE down (IQ3_S)", ms, 40.0 * b);
        }
        {
            double ms = bench_k([&]() {
                for (uint32_t il = 0; il < 40; ++il) {
                    MetalBufferView wn_v{w_hc_norm.get(), 0}, xn_v{xn.get(), 0};
                    MetalBufferView sh_o{sout.get(), 0}, sh_s{ssc.get(), 0};
                    k_hc_post_combine_fused(*ctx, {res_hc.get(), 0}, {bout.get(), 0}, {inj.get(), 0},
                                            &sh_o, &sh_s, &wn_v, &xn_v, E, HC, 1, 1e-6f);
                    ctx->memory_barrier();
                }
            });
            report_k("HC post_combine x40", ms, 40.0 * (4.0 * HCD * 4.0 + 2.0 * E * 4.0));
        }
    }

    return 0;
}
