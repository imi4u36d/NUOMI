#include "nuomi/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace nuomi {

namespace {

struct GemvParams { uint32_t M, N, K; };
struct MoeGemvParams { uint32_t M, N, K, top_k, expert_stride_bytes, x_per_k; };
struct HCDownGemvParams { uint32_t M, K, hc, hc_lr, has_inject, tokx, tptg; };
struct HCUpGemvParams { uint32_t M, n_embd, hc, hc_lr, tokx, tptg; };
struct MppGemmParams { uint32_t M, N, K; };
struct NormParams { uint32_t dim, n_rows; float eps; uint32_t w_is_bf16; };
struct HCParams { uint32_t n_embd, hc, n_tokens; float eps; };
struct HCPostFusedParams { uint32_t n_embd, hc, n_tokens, add_shared, do_norm; float eps; };
struct HCDownSplitParams { uint32_t hc, hc_lr, n_tokens; };
struct PLEParams {
    uint32_t n_embd, hc, n_tokens, kern, dil, hist_len, w_is_bf16, save_ckpt;
    float eps;
    uint32_t hist_slot_stride;
};
struct GDNConvParams {
    uint32_t conv_dim, qkv_stride, n_tokens, d_conv, key_dim, value_dim, head_k_dim, num_k_heads, head_v_dim, num_v_heads, save_ckpt;
    float eps;
    uint32_t state_slot_stride;
};
struct GDNGatesParams { uint32_t num_v_heads, n_tokens; };
struct GDNStepParams { uint32_t S_v, H_k, H_v, n_tokens, save_ckpt; float scale; };
struct GDNFusedStepParams {
    uint32_t S_v, H_k, H_v, n_tokens, z_stride, z_offset, save_ckpt;
    float scale, eps;
    uint32_t state_slot_stride;
};
struct GDNOutGateParams { uint32_t head_dim, num_heads, n_tokens; float eps; };
struct QSARopeKVParams {
    uint32_t n_embd_head, n_head, n_head_kv, n_tokens, kv_start, max_ctx, rope_dim, sec0, sec1, sec2;
    float freq_base, eps;
    uint32_t kv_slot_stride;
};
struct QSAIdxParams {
    uint32_t idx_dim, n_idx_heads, n_tokens, kv_start, n_kv, kpool, n_pool, top_k, n_sel_max, rope_dim, sec0, sec1, sec2;
    float freq_base, eps;
    uint32_t raw_slot_stride, pos_slot_stride, pool_slot_stride, score_stride;
};
struct QSAAttnParams {
    uint32_t head_dim, n_head, n_head_kv, n_tokens, kv_start, n_kv, n_sel_max, use_sparse;
    float kq_scale;
    uint32_t kv_slot_stride;
    uint32_t sparse_min;
};
struct RouterParams { uint32_t n_expert, top_k, n_tokens; };
struct VisionRopeParams { uint32_t d_head, n_head, n_pos, sec0, sec1, sec2, sec3; float freq_base; };

inline uint32_t bitcast_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

int type_idx(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return 0;
        case GGMLType::F16:     return 1;
        case GGMLType::BF16:    return 2;
        case GGMLType::Q8_0:    return 3;
        case GGMLType::Q4_K:    return 4;
        case GGMLType::Q5_K:    return 5;
        case GGMLType::Q6_K:    return 6;
        case GGMLType::IQ4_NL:  return 7;
        case GGMLType::IQ4_XS:  return 8;
        case GGMLType::IQ3_XXS: return 9;
        case GGMLType::IQ3_S:   return 10;
        case GGMLType::IQ2_XXS: return 11;
        case GGMLType::IQ2_XS:  return 12;
        case GGMLType::IQ2_S:   return 13;
        case GGMLType::IQ1_S:   return 14;
        case GGMLType::IQ1_M:   return 15;
        default:
            throw std::runtime_error(std::string("No Metal kernel suffix for type ") + ggml_type_name(t));
    }
}

struct PSOCache {
    void* dequant_f16[16]{};
    void* gemv[16]{};
    void* gemv1[16]{};
    void* gemv1_2r[16]{};
    void* gemv1_4r[16]{};
    void* gemv1_sk4[16]{};
    void* gemv_m_2r[16]{};
    void* gemv_m_4r[16]{};
    void* gemv_m_sk4[16]{};
    void* gemv_m8[16]{};
    void* gemv_m8_16r[16]{};
    void* gemv_gate_up_swiglu[16]{};
    void* hc_down_inject_silu[16]{};
    void* hc_up_pre_gated_mean[16]{};
    void* moe_gemv[16]{};
    void* moe_gate_up_swiglu[16]{};
    void* moe_down[16]{};
    void* moe_gate_up_swiglu_grouped[16]{};
    void* moe_down_grouped[16]{};
    void* moe_gate_up_swiglu_x[16]{};
    void* moe_down_slots_x[16]{};
    void* moe_iq3s_gu = nullptr;
    void* moe_iq3s_dn = nullptr;
    void* moe_iq3s_gu_stage = nullptr;
    void* moe_iq3s_gu_c16 = nullptr;
    void* moe_probe_stream = nullptr;
    void* moe_iq3s_dn_c16 = nullptr;
    void* moe_iq3s_dn_stage = nullptr;

    void* cast_f32_to_f16 = nullptr;
    void* mpp_gemm_nt = nullptr;
    void* iq3s_gemm_m16 = nullptr;
    void* gemm_tile_q6k = nullptr;
    void* gemm_tile_iq4_xs = nullptr;
    void* gemm_tile_q8_0 = nullptr;
    void* gemm_tile_q4k = nullptr;
    void* gemm_tile_q5k = nullptr;
    void* gemm_persist_q4k = nullptr;
    void* gemm_tile_q4k_pl = nullptr;
    void* gemm_tile_q5k_pl = nullptr;
    void* gemm_tile_reduce = nullptr;
    void* probe_mm32 = nullptr;
    void* probe_mm8 = nullptr;
    void* probe_mm16n = nullptr;
    void* cast_x_f32_to_f16_pad16 = nullptr;
    void* mpp_gemm_nt_m16 = nullptr;
    void* mpp_gemm_nn = nullptr;
    // Batched-decode (multi-slot) variants
    void* ple_dilated_conv1d_silu_add_slots = nullptr;
    void* gdn_conv1d_silu_l2norm_fused_slots = nullptr;
    void* gdn_recurrent_step_fused_slots = nullptr;
    void* qsa_prepare_qkv_rope_slots = nullptr;
    void* qsa_idx_store_k_only_slots = nullptr;
    void* qsa_idx_store_and_q_prep_slots = nullptr;
    void* qsa_idx_pool_blocks_slots = nullptr;
    void* qsa_idx_score_pools_slots = nullptr;
    void* qsa_idx_select_cells_slots = nullptr;
    void* qsa_idx_select_cells_par_slots = nullptr;
    void* qsa_flash_attn_gate_slots = nullptr;
    void* qsa_flash_attn_gate_hd256_4sg_slots = nullptr;
    void* gather_embd_f32 = nullptr;
    void* gather_embd_f16 = nullptr;
    void* gather_embd_bf16 = nullptr;
    void* gather_embd_q8_0 = nullptr;
    void* rmsnorm_f32 = nullptr;
    void* layernorm_f32 = nullptr;
    void* add_f32 = nullptr;
    void* split_2_f32 = nullptr;
    void* build_mtp_eh_input = nullptr;
    void* add_bias_f32 = nullptr;
    void* silu_mul_f32 = nullptr;
    void* gelu_f32 = nullptr;
    void* add_gated_shared_f32 = nullptr;
    void* hc_init_streams = nullptr;
    void* hc_grouped_rmsnorm = nullptr;
    void* hc_split_down_inject_silu = nullptr;
    void* hc_scale_silu = nullptr;
    void* hc_pre_gated_mean = nullptr;
    void* hc_post_combine = nullptr;
    void* hc_post_combine_fused = nullptr;
    void* ple_signed_sqrt_gate = nullptr;
    void* ple_dilated_conv1d_silu_add = nullptr;
    void* gdn_conv1d_silu_l2norm = nullptr;
    void* gdn_conv1d_silu_l2norm_fused = nullptr;
    void* gdn_l2_norm_heads = nullptr;
    void* gdn_gates = nullptr;
    void* gdn_recurrent_step = nullptr;
    void* gdn_recurrent_step_fused = nullptr;
    void* gdn_recurrent_step_fused_r16 = nullptr;
    void* gdn_norm_sigmoid_gate = nullptr;
    void* qsa_prepare_qkv_rope = nullptr;
    void* qsa_idx_store_k_only = nullptr;
    void* qsa_idx_store_and_q_prep = nullptr;
    void* qsa_idx_pool_blocks = nullptr;
    void* qsa_idx_score_pools = nullptr;
    void* qsa_idx_select_cells = nullptr;
    void* qsa_idx_select_cells_par = nullptr;
    void* qsa_flash_attn_gate = nullptr;
    void* qsa_flash_attn_gate_hd256_4sg = nullptr;
    // Tree-verify variants
    void* gdn_conv1d_silu_l2norm_fused_tree = nullptr;
    void* gdn_recurrent_step_fused_tree = nullptr;
    void* qsa_flash_attn_gate_tree = nullptr;
    void* qsa_flash_attn_gate_hd256_4sg_tree = nullptr;
    void* moe_router_topk_softmax = nullptr;
    void* moe_router_topk_softmax_grouped = nullptr;
    void* moe_build_expert_groups = nullptr;
    void* moe_slots_reduce = nullptr;
    void* argmax_stage1_f32 = nullptr;
    void* argmax_stage2_f32 = nullptr;
    void* vision_rope_2d_f32 = nullptr;
    void* vision_attn_f32 = nullptr;
};

PSOCache& get_pso_cache(MetalContext& ctx) {
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::unique_ptr<PSOCache>> caches;
    static thread_local uint64_t tl_id = 0;
    static thread_local PSOCache* tl_cache = nullptr;
    uint64_t id = ctx.instance_id();
    if (tl_id == id && tl_cache) {
        return *tl_cache;
    }
    std::lock_guard<std::mutex> lock(mu);
    auto& ptr = caches[id];
    if (!ptr) ptr = std::make_unique<PSOCache>();
    tl_id = id;
    tl_cache = ptr.get();
    return *tl_cache;
}

inline void* pso_quant(MetalContext& ctx, void* (&arr)[16], const char* prefix, const char* suffix, GGMLType t) {
    int idx = type_idx(t);
    if (!arr[idx]) {
        std::string name = std::string(prefix) + ggml_type_kernel_suffix(t) + suffix;
        arr[idx] = ctx.get_pipeline(name);
    }
    return arr[idx];
}

inline void* pso_fixed(MetalContext& ctx, void*& slot, const char* name) {
    if (!slot) slot = ctx.get_pipeline(name);
    return slot;
}

} // namespace

void GPUScratch::ensure(MetalContext& ctx, size_t x_f16_bytes, size_t w_f16_bytes) {
    if (!x_f16 || x_f16->length < x_f16_bytes) {
        x_f16 = ctx.alloc_shared(std::max<size_t>(x_f16_bytes, 4 * 1024 * 1024));
    }
    if (!w_f16 || w_f16->length < w_f16_bytes) {
        w_f16 = ctx.alloc_shared(std::max<size_t>(w_f16_bytes, 32 * 1024 * 1024));
    }
}

const char* ggml_type_kernel_suffix(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return "f32";
        case GGMLType::F16:     return "f16";
        case GGMLType::BF16:    return "bf16";
        case GGMLType::Q8_0:    return "q8_0";
        case GGMLType::Q4_K:    return "q4_k";
        case GGMLType::Q5_K:    return "q5_k";
        case GGMLType::Q6_K:    return "q6_k";
        case GGMLType::IQ4_NL:  return "iq4_nl";
        case GGMLType::IQ4_XS:  return "iq4_xs";
        case GGMLType::IQ3_XXS: return "iq3_xxs";
        case GGMLType::IQ3_S:   return "iq3_s";
        case GGMLType::IQ2_XXS: return "iq2_xxs";
        case GGMLType::IQ2_XS:  return "iq2_xs";
        case GGMLType::IQ2_S:   return "iq2_s";
        case GGMLType::IQ1_S:   return "iq1_s";
        case GGMLType::IQ1_M:   return "iq1_m";
        default:
            throw std::runtime_error(std::string("No Metal kernel suffix for type ") + ggml_type_name(t));
    }
}

void k_dequant_f16(MetalContext& ctx, GGMLType t,
                   const MetalBufferView& W, const MetalBufferView& dst_f16,
                   uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.dequant_f16, "dequant_", "_f16", t);
    uint32_t n_chunks = (K + 255u) / 256u;
    uint32_t gx = (n_chunks + 3u) / 4u;
    GemvParams p{1, N, K};
    MetalBufferView bufs[2] = {W, dst_f16};
    ctx.dispatch_grid_pso(pso, gx, N, 1, 128, 1, 1, bufs, 2, &p, sizeof(p), 2);
}

namespace {
struct Iq3sParams { uint32_t M, N, K; };
}
void k_iq3s_gemm_m16(MetalContext& ctx, const MetalBufferView& A_bf16,
                     const MetalBufferView& W0, const MetalBufferView& meta,
                     const MetalBufferView& C_f32, uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.iq3s_gemm_m16, "iq3s_gemm_m16");
    Iq3sParams p{M, N, K};
    MetalBufferView bufs[4] = {A_bf16, W0, meta, C_f32};
    ctx.dispatch_grid_pso(pso, (N + 31u) / 32u, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

namespace {
struct GemmTileParams { uint32_t M, N, K, g0, ng, cstride; };
struct GemmPersistParams { uint32_t M, N, K, tiles, n_tgs, use_counter; };
struct GemmTilePipeParams { uint32_t M, N, K, g0, ng, cstride, pipe; };
struct TileReduceParams { uint32_t M, N, sp; };
struct ProbeParams { uint32_t K; };

void gemm_tile_dispatch(MetalContext& ctx, void*& slot, const char* name,
                        const MetalBufferView& A_f16, const MetalBufferView& W,
                        const MetalBufferView& C_f32, uint32_t M, uint32_t N, uint32_t K,
                        uint32_t sp, uint32_t g0, uint32_t ng, uint32_t cstride,
                        uint32_t colw = 32u, uint32_t threads = 256u) {
    void* pso = pso_fixed(ctx, slot, name);
    GemmTileParams p{M, N, K, g0, ng, cstride};
    MetalBufferView bufs[3] = {A_f16, W, C_f32};
    ctx.dispatch_grid_pso(pso, (N + colw - 1u) / colw, sp, 1, threads, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void gemm_tile_reduce_dispatch(MetalContext& ctx, const MetalBufferView& P,
                               const MetalBufferView& Y, uint32_t M, uint32_t N, uint32_t sp) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gemm_tile_reduce, "gemm_tile_reduce");
    TileReduceParams q{M, N, sp};
    MetalBufferView bufs[2] = {P, Y};
    const uint32_t total = M * N;
    ctx.dispatch_grid_pso(pso, (total + 255u) / 256u, 1, 1, 256, 1, 1, bufs, 2, &q, sizeof(q), 2);
}

// Partials for the K split: one fp32 copy of the live output rows per slice.
// Sized on demand and reused; the split only engages for small column-tile
// counts, so this stays a few MB at most.
struct TileSplitScratch { std::shared_ptr<MetalBuffer> partials; };
TileSplitScratch& tile_split_scratch(MetalContext& ctx) {
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::unique_ptr<TileSplitScratch>> m;
    static thread_local uint64_t tl_id = 0;
    static thread_local TileSplitScratch* tl = nullptr;
    const uint64_t id = ctx.instance_id();
    if (tl_id == id && tl) return *tl;
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = m[id];
    if (!slot) slot = std::make_unique<TileSplitScratch>();
    tl_id = id;
    tl = slot.get();
    return *tl;
}
} // namespace

void k_gemm_tile_q6k(MetalContext& ctx, const MetalBufferView& A_f16,
                     const MetalBufferView& W, const MetalBufferView& C_f32,
                     uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    gemm_tile_dispatch(ctx, c.gemm_tile_q6k, "gemm_tile_q6k", A_f16, W, C_f32, M, N, K,
                        1u, 0u, K / 32u, 0u);
}

void k_gemm_tile_iq4_xs(MetalContext& ctx, const MetalBufferView& A_f16,
                        const MetalBufferView& W, const MetalBufferView& C_f32,
                        uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    gemm_tile_dispatch(ctx, c.gemm_tile_iq4_xs, "gemm_tile_iq4_xs", A_f16, W, C_f32, M, N, K,
                        1u, 0u, K / 32u, 0u);
}

void k_gemm_tile_q8_0(MetalContext& ctx, const MetalBufferView& A_f16,
                      const MetalBufferView& W, const MetalBufferView& C_f32,
                      uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    gemm_tile_dispatch(ctx, c.gemm_tile_q8_0, "gemm_tile_q8_0", A_f16, W, C_f32, M, N, K,
                        1u, 0u, K / 32u, 0u);
}

void k_gemm_tile_q4k(MetalContext& ctx, const MetalBufferView& A_f16,
                     const MetalBufferView& W, const MetalBufferView& C_f32,
                     uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    gemm_tile_dispatch(ctx, c.gemm_tile_q4k, "gemm_tile_q4k", A_f16, W, C_f32, M, N, K,
                        1u, 0u, K / 32u, 0u);
}

void k_gemm_tile_q5k(MetalContext& ctx, const MetalBufferView& A_f16,
                     const MetalBufferView& W, const MetalBufferView& C_f32,
                     uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    gemm_tile_dispatch(ctx, c.gemm_tile_q5k, "gemm_tile_q5k", A_f16, W, C_f32, M, N, K,
                        1u, 0u, K / 32u, 0u);
}

namespace {
// The persistent tile takes its tiles from a device atomic counter, which must be
// zero when the dispatch starts. It is a 4-byte slot in shared memory written on
// the CPU at encode time, so the call cycles through slots: with 64 of them a
// batch would have to encode more than 64 persistent dispatches before an
// in-flight one could be reset under it.
struct PersistCounterScratch { std::shared_ptr<MetalBuffer> buf; uint32_t slot = 0; };
PersistCounterScratch& persist_counter_scratch(MetalContext& ctx) {
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::unique_ptr<PersistCounterScratch>> m;
    static thread_local uint64_t tl_id = 0;
    static thread_local PersistCounterScratch* tl = nullptr;
    const uint64_t id = ctx.instance_id();
    if (tl_id == id && tl) return *tl;
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = m[id];
    if (!slot) slot = std::make_unique<PersistCounterScratch>();
    tl_id = id;
    tl = slot.get();
    return *tl;
}
} // namespace

namespace {
// Pipelined register-fragment tile dispatch (see gemm_tile_q4k_pl in
// shaders/nuomi_iq3s_gemm.metal). Same grid as the current tile: one 256-thread
// threadgroup per 32-column tile, K split over the eight simdgroups.
void gemm_tile_pipe_dispatch(MetalContext& ctx, void*& slot, const char* name,
                             const MetalBufferView& A_f16, const MetalBufferView& W,
                             const MetalBufferView& C_f32, uint32_t M, uint32_t N,
                             uint32_t K, uint32_t sp, uint32_t g0, uint32_t ng,
                             uint32_t cstride, bool pipe) {
    void* pso = pso_fixed(ctx, slot, name);
    GemmTilePipeParams p{M, N, K, g0, ng, cstride, pipe ? 1u : 0u};
    MetalBufferView bufs[3] = {A_f16, W, C_f32};
    ctx.dispatch_grid_pso(pso, (N + 31u) / 32u, sp, 1, 256, 1, 1, bufs, 3, &p, sizeof(p), 3);
}
} // namespace

void k_gemm_tile_q4k_pl(MetalContext& ctx, const MetalBufferView& A_f16,
                        const MetalBufferView& W, const MetalBufferView& C_f32,
                        uint32_t M, uint32_t N, uint32_t K, bool pipe) {
    auto& c = get_pso_cache(ctx);
    gemm_tile_pipe_dispatch(ctx, c.gemm_tile_q4k_pl, "gemm_tile_q4k_pl", A_f16, W, C_f32,
                            M, N, K, 1u, 0u, K / 32u, 0u, pipe);
}

void k_gemm_tile_q5k_pl(MetalContext& ctx, const MetalBufferView& A_f16,
                        const MetalBufferView& W, const MetalBufferView& C_f32,
                        uint32_t M, uint32_t N, uint32_t K, bool pipe) {
    auto& c = get_pso_cache(ctx);
    gemm_tile_pipe_dispatch(ctx, c.gemm_tile_q5k_pl, "gemm_tile_q5k_pl", A_f16, W, C_f32,
                            M, N, K, 1u, 0u, K / 32u, 0u, pipe);
}

uint32_t k_gemm_persist_q4k(MetalContext& ctx, const MetalBufferView& A_f16,
                            const MetalBufferView& W, const MetalBufferView& C_f32,
                            uint32_t M, uint32_t N, uint32_t K,
                            uint32_t n_tgs, bool use_counter) {
    if (M == 0 || N == 0 || K == 0) return 0;
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gemm_persist_q4k, "gemm_persist_q4k");
    const uint32_t tiles = (N + 31u) / 32u;
    if (n_tgs == 0u || n_tgs > tiles) n_tgs = tiles;
    auto& s = persist_counter_scratch(ctx);
    if (!s.buf) s.buf = ctx.alloc_shared(64u * sizeof(uint32_t), true);
    const uint32_t slot = s.slot++ & 63u;
    static_cast<uint32_t*>(s.buf->cpu_ptr)[slot] = 0u;
    GemmPersistParams p{M, N, K, tiles, n_tgs, use_counter ? 1u : 0u};
    MetalBufferView bufs[4] = {A_f16, W, C_f32, {s.buf.get(), size_t(slot) * sizeof(uint32_t)}};
    ctx.dispatch_grid_pso(pso, n_tgs, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p), 4);
    return n_tgs;
}

void k_cast_x_f32_to_f16_pad16(MetalContext& ctx, const MetalBufferView& X_f32,
                               const MetalBufferView& A_f16, uint32_t M, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.cast_x_f32_to_f16_pad16, "cast_x_f32_to_f16_pad16");
    GemmTileParams p{M, 0, K};
    MetalBufferView bufs[2] = {X_f32, A_f16};
    ctx.dispatch_grid_pso(pso, (K + 255u) / 256u, 16, 1, 256, 1, 1, bufs, 2, &p, sizeof(p), 2);
}

void k_probe_mm(MetalContext& ctx, int mode, const MetalBufferView& A_f16,
                const MetalBufferView& out_f32, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = mode == 1 ? pso_fixed(ctx, c.probe_mm8, "probe_mm8")
               : mode == 2 ? pso_fixed(ctx, c.probe_mm16n, "probe_mm16n")
                           : pso_fixed(ctx, c.probe_mm32, "probe_mm32");
    ProbeParams p{K};
    MetalBufferView bufs[2] = {A_f16, out_f32};
    ctx.dispatch_grid_pso(pso, 1, 1, 1, 32, 1, 1, bufs, 2, &p, sizeof(p), 2);
}

void k_gemm_tile_m16(MetalContext& ctx, GGMLType t,
                     const MetalBufferView& X_f32, const MetalBufferView& A16_f16,
                     const MetalBufferView& W, const MetalBufferView& Y_f32,
                     uint32_t M, uint32_t N, uint32_t K) {
    if (M == 0 || N == 0 || K == 0) return;
    k_cast_x_f32_to_f16_pad16(ctx, X_f32, A16_f16, M, K);
    // The tile reads A16: under the concurrent encoder the cast and the tile
    // are independent dispatches and would overlap without this barrier.
    ctx.memory_barrier();

    // K-split policy. A column tile is 32 wide, so small-N projections launch
    // too few threadgroups to fill the GPU (qkvz N=12288 is 384, ssm_out 128).
    // Below the target we give each column tile 2..4 K slices, each still
    // eight simdgroups, and reduce the fp32 partials in a second pass in fixed
    // slice order. Large-N shapes (the 248k output head) stay single-pass.
    // NG = K/32 groups; a slice must hold a whole number of groups per
    // simdgroup, so split only divides NG and NG/sp stays a multiple of 8.
    auto& c = get_pso_cache(ctx);
    static const bool tile_pipe = (std::getenv("NUOMI_TILE_PIPE") != nullptr);
    const uint32_t tiles = (N + 31u) / 32u;
    const uint32_t ng_total = K / 32u;
    static const bool split_off = (std::getenv("NUOMI_NO_GEMM_TILE_SPLIT") != nullptr);
    static const char* split_env = std::getenv("NUOMI_TILE_SPLIT");
    uint32_t sp = 1u;
    // Default single-pass: the +5-10% seen in the per-shape microbench did not
    // survive the step-level A/B (GDN 3.33 -> 3.38, sum 17.34 -> 17.51 ms at
    // T=8). NUOMI_TILE_SPLIT=n forces it for further experiments.
    if (!split_off) {
        if (split_env) {
            sp = static_cast<uint32_t>(std::max(1, std::atoi(split_env)));
        } else if (false && ng_total == 64u && tiles <= 512u) {
            // Measured (test_gemm_tile split sweep): only the K=2048 GDN shapes
            // pay. 384 column tiles -> 2 slices (+8%), 128 tiles -> 4 slices
            // (+8%); attn_output (K=4096, 64 tiles) and the 7760-tile head lose
            // to the extra pass, so they stay single-pass.
            sp = tiles >= 256u ? 2u : 4u;
        }
        sp = std::min(std::min(sp, 4u), ng_total / 8u);
        while (sp > 1u && ((ng_total % sp) != 0u || ((ng_total / sp) % 8u) != 0u)) --sp;
    }

    auto dispatch_type = [&](uint32_t nsp, uint32_t g0, uint32_t ng, uint32_t cstride,
                             const MetalBufferView& dst) {
        switch (t) {
            case GGMLType::Q6_K:
                gemm_tile_dispatch(ctx, c.gemm_tile_q6k, "gemm_tile_q6k", A16_f16, W, dst, M, N, K, nsp, g0, ng, cstride);
                break;
            case GGMLType::IQ4_XS:
                gemm_tile_dispatch(ctx, c.gemm_tile_iq4_xs, "gemm_tile_iq4_xs", A16_f16, W, dst, M, N, K, nsp, g0, ng, cstride);
                break;
            case GGMLType::Q8_0:
                gemm_tile_dispatch(ctx, c.gemm_tile_q8_0, "gemm_tile_q8_0", A16_f16, W, dst, M, N, K, nsp, g0, ng, cstride);
                break;
            case GGMLType::Q4_K:
                // NUOMI_TILE_PIPE=1 routes the two qkvz/ssm_out types through the
                // fragment-pipelined tile (gemm_tile_q4k_pl / _q5k_pl); the split
                // path stays on the serialized tile because the pipelined one has
                // no partial-output variant.
                if (tile_pipe && nsp == 1u) {
                    k_gemm_tile_q4k_pl(ctx, A16_f16, W, dst, M, N, K, true);
                    break;
                }
                gemm_tile_dispatch(ctx, c.gemm_tile_q4k, "gemm_tile_q4k", A16_f16, W, dst, M, N, K, nsp, g0, ng, cstride);
                break;
            case GGMLType::Q5_K:
                if (tile_pipe && nsp == 1u) {
                    k_gemm_tile_q5k_pl(ctx, A16_f16, W, dst, M, N, K, true);
                    break;
                }
                gemm_tile_dispatch(ctx, c.gemm_tile_q5k, "gemm_tile_q5k", A16_f16, W, dst, M, N, K, nsp, g0, ng, cstride);
                break;
            default:
                throw std::runtime_error(std::string("No dense gemm tile for type ") + ggml_type_name(t));
        }
    };

    if (sp == 1u) {
        dispatch_type(1u, 0u, ng_total, 0u, Y_f32);
        return;
    }
    // One dispatch, gy = sp: threadgroup y is the slice, so the grid stays a
    // single launch and the partial writes land in per-slice fp32 regions.
    const size_t total = static_cast<size_t>(M) * N;
    const size_t need = total * sp * sizeof(float);
    auto& scratch = tile_split_scratch(ctx);
    if (!scratch.partials || scratch.partials->length < need) {
        scratch.partials = ctx.alloc_shared(need, false);
    }
    dispatch_type(sp, 0u, ng_total / sp, static_cast<uint32_t>(total),
                  {scratch.partials.get(), 0});
    ctx.memory_barrier();
    gemm_tile_reduce_dispatch(ctx, {scratch.partials.get(), 0}, Y_f32, M, N, sp);
}

void k_mpp_gemm_nt(MetalContext& ctx,
                   const MetalBufferView& A_f16, const MetalBufferView& B_f16, const MetalBufferView& C_f32,
                   uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.mpp_gemm_nt, "mpp_gemm_nt_f16_f32");
    MppGemmParams p{M, N, K};
    uint32_t gx = (N + 31u) / 32u;
    uint32_t gy = (M + 63u) / 64u;
    MetalBufferView bufs[3] = {A_f16, B_f16, C_f32};
    ctx.dispatch_grid_pso(pso, gx, gy, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_mpp_gemm_nt_m16(MetalContext& ctx,
                       const MetalBufferView& A_f16, const MetalBufferView& B_f16, const MetalBufferView& C_f32,
                       uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.mpp_gemm_nt_m16, "mpp_gemm_nt_f16_f32_m16");
    MppGemmParams p{M, N, K};
    uint32_t gx = (N + 31u) / 32u;
    uint32_t gy = (M + 15u) / 16u;
    MetalBufferView bufs[3] = {A_f16, B_f16, C_f32};
    ctx.dispatch_grid_pso(pso, gx, gy, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_mpp_gemm_nn(MetalContext& ctx,
                   const MetalBufferView& A_f16, const MetalBufferView& B_f16, const MetalBufferView& C_f32,
                   uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.mpp_gemm_nn, "mpp_gemm_nn_f16_f32");
    MppGemmParams p{M, N, K};
    uint32_t gx = (N + 31u) / 32u;
    uint32_t gy = (M + 63u) / 64u;
    MetalBufferView bufs[3] = {A_f16, B_f16, C_f32};
    ctx.dispatch_grid_pso(pso, gx, gy, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_matmul(MetalContext& ctx, GPUScratch& scratch, GGMLType t,
              const MetalBufferView& X, const MetalBufferView& W, const MetalBufferView& Y,
              uint32_t M, uint32_t N, uint32_t K, bool force_gemv) {
    if (M == 0 || N == 0 || K == 0) return;
    auto& c = get_pso_cache(ctx);

    static const bool no_mpp = (std::getenv("NUOMI_NO_MPP") != nullptr);
    static const bool mpp_m16 = (std::getenv("NUOMI_MPP_M16") != nullptr);
    // Dense in-kernel-dequant tile (shaders/nuomi_iq3s_gemm.metal): measured at
    // M=8, Q6_K head 2.08x, IQ4_XS 1.46-1.58x, Q8_0 1.4-2.0x, Q5_K 1.5-1.6x,
    // Q4_K 1.85x over gemv_m8_2r.
    // Tiles need K%256==0 and N%32==0; f16 A/B fragments are the same precision
    // class as the MPP prefill path.
    // M>=5: the tile always computes 16 rows, so it loses at the M=1..4 widths
    // (tests/test_gemm_tile.cpp M sweep: 0.48-0.93x at M=1..4 vs 1.4-2.1x at
    // M=5..8); below five rows the single-pass GEMV stays faster.
    // Default on (deterministic after the A16 cast barrier; e2e green).
    // NUOMI_NO_GEMM_TILE=1 falls back to the GEMV path.
    static const bool gemm_tile_off = (std::getenv("NUOMI_NO_GEMM_TILE") != nullptr);
    if (!force_gemv && !gemm_tile_off && M >= 5u && M <= 16u && (K % 256u) == 0u && (N % 32u) == 0u &&
        (t == GGMLType::Q6_K || t == GGMLType::IQ4_XS || t == GGMLType::Q8_0 ||
         t == GGMLType::Q4_K || t == GGMLType::Q5_K)) {
        scratch.ensure(ctx, size_t(16) * K * sizeof(uint16_t), 0);
        k_gemm_tile_m16(ctx, t, X, {scratch.x_f16.get(), 0}, W, Y, M, N, K);
        return;
    }
    // once enough token rows amortize that traffic. Measured on M5 Max with
    // the 16-row tile: T=16 GEMV 38.7 ms vs MPP 44.8, T=24 MPP 51.6 vs GEMV
    // 53.6, so the crossover is 20..24 rows. M=8..23 stays on GEMV unless
    // NUOMI_MPP_M16=1 forces the 16-row tile there.
    if (!force_gemv && !no_mpp && (M >= 24 || (mpp_m16 && M >= 8))) {
        size_t x_bytes = static_cast<size_t>(M) * K * sizeof(uint16_t);
        size_t w_bytes = static_cast<size_t>(N) * K * sizeof(uint16_t);
        // The MPP path dequantizes W to F16 once, then runs tensor_ops matmul2d.
        // The cap only guards scratch memory; the previous 256 MB limit made the
        // 248k-vocab output projection fall back to 16 chunked GEMVs (~50 ms at
        // T=128). Anything up to 2 GB stays faster as dequant + MPP.
        if (w_bytes <= 2048ULL * 1024ULL * 1024ULL) {
            scratch.ensure(ctx, x_bytes, w_bytes);
            uint32_t x_cnt = M * K;
            void* pso_cast = pso_fixed(ctx, c.cast_f32_to_f16, "cast_f32_to_f16");
            MetalBufferView cbufs[2] = {X, {scratch.x_f16.get(), 0}};
            ctx.dispatch_grid_pso(pso_cast, (x_cnt + 255u) / 256u, 1, 1, 256, 1, 1, cbufs, 2, &x_cnt, sizeof(x_cnt), 2);
            if (t != GGMLType::F16) {
                k_dequant_f16(ctx, t, W, {scratch.w_f16.get(), 0}, N, K);
                ctx.memory_barrier();
                if (mpp_m16 && M <= 32u) k_mpp_gemm_nt_m16(ctx, {scratch.x_f16.get(), 0}, {scratch.w_f16.get(), 0}, Y, M, N, K);
                else k_mpp_gemm_nt(ctx, {scratch.x_f16.get(), 0}, {scratch.w_f16.get(), 0}, Y, M, N, K);
            } else {
                ctx.memory_barrier();
                if (mpp_m16 && M <= 32u) k_mpp_gemm_nt_m16(ctx, {scratch.x_f16.get(), 0}, W, Y, M, N, K);
                else k_mpp_gemm_nt(ctx, {scratch.x_f16.get(), 0}, W, Y, M, N, K);
            }
            return;
        }
    }

    MetalBufferView bufs[3] = {X, W, Y};
    if (M == 1) {
        GemvParams p{1, N, K};
        if ((K & 255u) == 0u) {
            // Measured on M5 Max: 2r beats 4r for mid-size N (better latency hiding),
            // while 4r stays best for very large N (huge vocab projection).
            if (N >= 65536u) {
                void* pso = pso_quant(ctx, c.gemv1_4r, "gemv1_", "_4r", t);
                ctx.dispatch_grid_pso(pso, (N + 15u) / 16u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
                return;
            }
            if (N >= 4096u) {
                void* pso = pso_quant(ctx, c.gemv1_2r, "gemv1_", "_2r", t);
                ctx.dispatch_grid_pso(pso, (N + 7u) / 8u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
                return;
            }
            if (K >= 1024u) {
                void* pso = pso_quant(ctx, c.gemv1_sk4, "gemv1_", "_sk4", t);
                ctx.dispatch_grid_pso(pso, (N + 1u) / 2u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
                return;
            }
            if (N >= 512u) {
                void* pso = pso_quant(ctx, c.gemv1_2r, "gemv1_", "_2r", t);
                ctx.dispatch_grid_pso(pso, (N + 7u) / 8u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
                return;
            }
        }
        void* pso = pso_quant(ctx, c.gemv1, "gemv1_", "", t);
        ctx.dispatch_grid_pso(pso, (N + 3u) / 4u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
        return;
    }

    if (M >= 2u && M <= 4u && (K & 255u) == 0u) {
        GemvParams p{M, N, K};
        if ((M == 2u || M == 3u) && N >= 8192u) {
            void* pso = pso_quant(ctx, c.gemv_m_4r, "gemv_m_", "_4r", t);
            ctx.dispatch_grid_pso(pso, (N + 15u) / 16u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
            return;
        }
        if (N >= 512u) {
            void* pso = pso_quant(ctx, c.gemv_m_2r, "gemv_m_", "_2r", t);
            ctx.dispatch_grid_pso(pso, (N + 7u) / 8u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
            return;
        }
        if (K >= 1024u) {
            void* pso = pso_quant(ctx, c.gemv_m_sk4, "gemv_m_", "_sk4", t);
            ctx.dispatch_grid_pso(pso, (N + 1u) / 2u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
            return;
        }
    }

    // Batched-decode dense projections (M >= 5): process tokens in chunks of 8.
    // Large-N chunks read each weight row once (gemv_m8_2r); small-N chunks use
    // two vectorized M<=4 passes (the weights are SLC-resident, and more rows in
    // flight per threadgroup wins). The generic gemv_ path uses scalar per-lane
    // decoders and is ~3x slower per weight byte.
    static const bool no_m8 = (std::getenv("NUOMI_NO_GEMV_M8") != nullptr);
    static const bool no_split_m4 = (std::getenv("NUOMI_NO_GEMV_M4_SPLIT") != nullptr);
    if (M >= 5u && (K & 255u) == 0u && (N >= 512u || K >= 1024u || M > 8u)) {
        for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min(8u, M - m0);
            MetalBufferView xb{X.buf, X.offset + static_cast<size_t>(m0) * K * sizeof(float)};
            MetalBufferView yb{Y.buf, Y.offset + static_cast<size_t>(m0) * N * sizeof(float)};
            MetalBufferView cb[3] = {xb, W, yb};

            if (mc >= 5u && !no_m8 && N >= 4096u) {
                GemvParams p{mc, N, K};
                void* pso = pso_quant(ctx, c.gemv_m8, "gemv_m8_2r_", "", t);
                ctx.dispatch_grid_pso(pso, (N + 7u) / 8u, 1, 1, 128, 1, 1, cb, 3, &p, sizeof(p), 3);
                continue;
            }
            if (mc >= 2u && !no_split_m4 && (N >= 512u || K >= 1024u)) {
                const uint32_t h = mc / 2u;
                void* pso = nullptr;
                uint32_t gx = 0;
                if (N >= 8192u) {
                    pso = pso_quant(ctx, c.gemv_m_4r, "gemv_m_", "_4r", t);
                    gx = (N + 15u) / 16u;
                } else if (N >= 512u) {
                    pso = pso_quant(ctx, c.gemv_m_2r, "gemv_m_", "_2r", t);
                    gx = (N + 7u) / 8u;
                } else {
                    pso = pso_quant(ctx, c.gemv_m_sk4, "gemv_m_", "_sk4", t);
                    gx = (N + 1u) / 2u;
                }
                for (uint32_t part = 0; part < 2u; ++part) {
                    const uint32_t p0 = part ? h : 0u;
                    const uint32_t pc = part ? (mc - h) : h;
                    GemvParams p{pc, N, K};
                    MetalBufferView pb[3] = {
                        {xb.buf, xb.offset + static_cast<size_t>(p0) * K * sizeof(float)},
                        W,
                        {yb.buf, yb.offset + static_cast<size_t>(p0) * N * sizeof(float)}
                    };
                    ctx.dispatch_grid_pso(pso, gx, 1, 1, 128, 1, 1, pb, 3, &p, sizeof(p), 3);
                }
                continue;
            }
            if (mc == 1u) {
                GemvParams p{1, N, K};
                void* pso = nullptr;
                uint32_t gx = 0;
                if (N >= 65536u) {
                    pso = pso_quant(ctx, c.gemv1_4r, "gemv1_", "_4r", t);
                    gx = (N + 15u) / 16u;
                } else if (N >= 4096u) {
                    pso = pso_quant(ctx, c.gemv1_2r, "gemv1_", "_2r", t);
                    gx = (N + 7u) / 8u;
                } else if (K >= 1024u) {
                    pso = pso_quant(ctx, c.gemv1_sk4, "gemv1_", "_sk4", t);
                    gx = (N + 1u) / 2u;
                } else if (N >= 512u) {
                    pso = pso_quant(ctx, c.gemv1_2r, "gemv1_", "_2r", t);
                    gx = (N + 7u) / 8u;
                } else {
                    pso = pso_quant(ctx, c.gemv1, "gemv1_", "", t);
                    gx = (N + 3u) / 4u;
                }
                ctx.dispatch_grid_pso(pso, gx, 1, 1, 128, 1, 1, cb, 3, &p, sizeof(p), 3);
                continue;
            }
            if (mc <= 4u) {
                GemvParams p{mc, N, K};
                void* pso = nullptr;
                uint32_t gx = 0;
                if ((mc == 2u || mc == 3u) && N >= 8192u) {
                    pso = pso_quant(ctx, c.gemv_m_4r, "gemv_m_", "_4r", t);
                    gx = (N + 15u) / 16u;
                } else if (N >= 512u) {
                    pso = pso_quant(ctx, c.gemv_m_2r, "gemv_m_", "_2r", t);
                    gx = (N + 7u) / 8u;
                } else if (K >= 1024u) {
                    pso = pso_quant(ctx, c.gemv_m_sk4, "gemv_m_", "_sk4", t);
                    gx = (N + 1u) / 2u;
                }
                if (pso) {
                    ctx.dispatch_grid_pso(pso, gx, 1, 1, 128, 1, 1, cb, 3, &p, sizeof(p), 3);
                    continue;
                }
            }
            // Fallback (fast paths disabled by env, or mc in 2..4 with tiny N).
            GemvParams p{mc, N, K};
            void* pso = pso_quant(ctx, c.gemv, "gemv_", "", t);
            ctx.dispatch_grid_pso(pso, (N + 3u) / 4u, 1, 1, 128, 1, 1, cb, 3, &p, sizeof(p), 3);
        }
        return;
    }

    void* pso = pso_quant(ctx, c.gemv, "gemv_", "", t);
    uint32_t gx = (N + 3u) / 4u;
    for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
        uint32_t mc = std::min(8u, M - m0);
        GemvParams p{mc, N, K};
        MetalBufferView mbufs[3] = {
            {X.buf, X.offset + static_cast<size_t>(m0) * K * sizeof(float)},
            W,
            {Y.buf, Y.offset + static_cast<size_t>(m0) * N * sizeof(float)}
        };
        ctx.dispatch_grid_pso(pso, gx, 1, 1, 128, 1, 1, mbufs, 3, &p, sizeof(p), 3);
    }
}

void k_gemv_m8_16r(MetalContext& ctx, GGMLType t,
                   const MetalBufferView& X, const MetalBufferView& W,
                   const MetalBufferView& Y, uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.gemv_m8_16r, "gemv_m8_16r_", "", t);
    GemvParams p{M, N, K};
    MetalBufferView bufs[3] = {X, W, Y};
    ctx.dispatch_grid_pso(pso, (N + 15u) / 16u, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_gemv_gate_up_swiglu(MetalContext& ctx, GGMLType t,
                           const MetalBufferView& X, const MetalBufferView& W_gate,
                           const MetalBufferView& W_up, const MetalBufferView& Y_act,
                           uint32_t M, uint32_t N, uint32_t K) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.gemv_gate_up_swiglu, "gemv_gate_up_swiglu_", "", t);
    GemvParams p{M, N, K};
    uint32_t gx = (N + 7u) / 8u;
    uint32_t gy = (M >= 2u && M <= 4u) ? 1u : M;
    MetalBufferView bufs[4] = {X, W_gate, W_up, Y_act};
    ctx.dispatch_grid_pso(pso, gx, gy, 1, 128, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_hc_down_inject_silu(MetalContext& ctx, GGMLType t,
                           const MetalBufferView& X, const MetalBufferView& W,
                           const MetalBufferView& lo_out, const MetalBufferView& inject_out,
                           uint32_t M, uint32_t K, uint32_t hc, uint32_t hc_lr, bool has_inject) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.hc_down_inject_silu, "hc_down_inject_silu_", "", t);
    // Verify-width (M=8) grid: the token dimension is the fast-varying one so
    // the tokens reading the same weight rows are co-scheduled, and four tokens
    // share one weight pass (the kernel loops them inside the threadgroup; the
    // per-token reduction order is unchanged). M<=4 keeps its own fast paths.
    const uint32_t n_tot = hc_lr + (has_inject ? hc : 0u);
    const uint32_t tptg = (M >= 8u && (M % 4u) == 0u) ? 4u : 1u;
    const uint32_t tokx = (M >= 5u && tptg == 1u) ? 1u : 0u;
    HCDownGemvParams p{M, K, hc, hc_lr, has_inject ? 1u : 0u, tokx, tptg};
    uint32_t rows = (n_tot + 1u) / 2u;
    uint32_t gx = (tptg > 1u) ? (M / tptg) : (tokx ? M : rows);
    // Skinny-N / long-K HC down projections are latency-starved with 4 simdgroups:
    // widen the threadgroup so K is split 16 ways (more loads in flight per TG).
    uint32_t tg = (K >= 2048u && n_tot < 512u) ? 512u : 128u;
    uint32_t gy = (tptg > 1u) ? rows
                             : (tokx ? rows : ((M >= 2u && M <= 4u) ? 1u : M));
    MetalBufferView bufs[4] = {X, W, lo_out, inject_out};
    ctx.dispatch_grid_pso(pso, gx, gy, 1, tg, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_hc_up_pre_gated_mean(MetalContext& ctx, GGMLType t,
                            const MetalBufferView& lo, const MetalBufferView& W_up,
                            const MetalBufferView& xn, const MetalBufferView& mixed,
                            uint32_t M, uint32_t n_embd, uint32_t hc, uint32_t hc_lr) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.hc_up_pre_gated_mean, "hc_up_pre_gated_mean_", "", t);
    // Same token-major / four-tokens-per-weight-pass scheme as the down kernel.
    uint32_t tptg = (hc_lr == 256u && hc == 4u && M >= 8u && (M % 4u) == 0u) ? 4u : 1u;
    const uint32_t tokx = (M >= 5u && tptg == 1u) ? 1u : 0u;
    HCUpGemvParams p{M, n_embd, hc, hc_lr, tokx, tptg};
    uint32_t dims = (n_embd + 7u) / 8u;
    uint32_t gx = (tptg > 1u) ? (M / tptg) : (tokx ? M : dims);
    uint32_t gy = (tptg > 1u) ? dims
                              : (tokx ? dims
                                      : ((M >= 2u && M <= 4u && hc_lr == 256u && hc == 4u) ? 1u : M));
    MetalBufferView bufs[4] = {lo, W_up, xn, mixed};
    ctx.dispatch_grid_pso(pso, gx, gy, 1, 128, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_moe_expert_gemv(MetalContext& ctx, GGMLType t,
                       const MetalBufferView& X, const MetalBufferView& W_exps,
                       const MetalBufferView& exp_ids, const MetalBufferView& Y,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                       uint32_t expert_stride_bytes, bool x_per_k) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.moe_gemv, "moe_gemv_", "", t);
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, x_per_k ? 1u : 0u};
    uint32_t gx = (N + 3u) / 4u;
    MetalBufferView bufs[4] = {X, W_exps, exp_ids, Y};
    ctx.dispatch_grid_pso(pso, gx, top_k, M, 128, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_moe_gate_up_swiglu(MetalContext& ctx, GGMLType t,
                          const MetalBufferView& X, const MetalBufferView& W_gate,
                          const MetalBufferView& W_up, const MetalBufferView& exp_ids,
                          const MetalBufferView& Y_act,
                          uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                          uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.moe_gate_up_swiglu, "moe_gate_up_swiglu_", "", t);
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 0u};
    uint32_t gx = (N + 7u) / 8u;
    MetalBufferView bufs[5] = {X, W_gate, W_up, exp_ids, Y_act};
    ctx.dispatch_grid_pso(pso, gx, top_k, M, 128, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_down_weighted(MetalContext& ctx, GGMLType t,
                         const MetalBufferView& X, const MetalBufferView& W_down,
                         const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                         const MetalBufferView& Y,
                         uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                         uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.moe_down, "moe_down_", "", t);
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 1u};
    uint32_t gx = (N + 3u) / 4u;
    MetalBufferView bufs[5] = {X, W_down, exp_ids, exp_weights, Y};
    ctx.dispatch_grid_pso(pso, gx, M, 1, 256, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_router_topk_grouped(MetalContext& ctx, const MetalBufferView& logits,
                               const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                               const MetalBufferView& uniq_meta,
                               uint32_t n_expert, uint32_t top_k, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_router_topk_softmax_grouped, "moe_router_topk_softmax_grouped");
    RouterParams p{n_expert, top_k, n_tokens};
    MetalBufferView bufs[4] = {logits, exp_ids, exp_weights, uniq_meta};
    ctx.dispatch_grid_pso(pso, 1, 1, 1, n_tokens * 32u, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_moe_gate_up_swiglu_grouped(MetalContext& ctx, GGMLType t,
                                  const MetalBufferView& X, const MetalBufferView& W_gate,
                                  const MetalBufferView& W_up, const MetalBufferView& uniq_meta,
                                  const MetalBufferView& Y_act,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                                  uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.moe_gate_up_swiglu_grouped, "moe_gate_up_swiglu_grouped_", "", t);
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 0u};
    uint32_t gx = (N + 7u) / 8u;
    MetalBufferView bufs[5] = {X, W_gate, W_up, uniq_meta, Y_act};
    ctx.dispatch_grid_pso(pso, gx, M * top_k, 1, 128, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_down_grouped(MetalContext& ctx, GGMLType t,
                        const MetalBufferView& X, const MetalBufferView& W_down,
                        const MetalBufferView& exp_weights, const MetalBufferView& uniq_meta,
                        const MetalBufferView& Y,
                        uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                        uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.moe_down_grouped, "moe_down_grouped_", "", t);
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 1u};
    uint32_t gx = (N + 3u) / 4u;
    MetalBufferView bufs[5] = {X, W_down, exp_weights, uniq_meta, Y};
    ctx.dispatch_grid_pso(pso, gx, 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_build_expert_groups(MetalContext& ctx, const MetalBufferView& exp_ids,
                               const MetalBufferView& meta,
                               uint32_t n_expert, uint32_t top_k, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_build_expert_groups, "moe_build_expert_groups");
    RouterParams p{n_expert, top_k, n_tokens};
    MetalBufferView bufs[2] = {exp_ids, meta};
    ctx.dispatch_grid_pso(pso, 1, 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p), 2);
}

void k_moe_gate_up_swiglu_grouped_x(MetalContext& ctx, GGMLType t,
                                    const MetalBufferView& X, const MetalBufferView& W_gate,
                                    const MetalBufferView& W_up, const MetalBufferView& meta,
                                    const MetalBufferView& Y_act,
                                    uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                                    uint32_t n_expert, uint32_t expert_stride_bytes) {
    (void)M;
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.moe_gate_up_swiglu_x, "moe_gate_up_swiglu_x_", "", t);
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 0u};
    uint32_t gx = (N + 7u) / 8u;
    MetalBufferView bufs[5] = {X, W_gate, W_up, meta, Y_act};
    // gy upper-bounds n_uniq with n_expert; the kernel exits early for u >= meta[0],
    // keeping the dispatch free of any CPU<->GPU routing sync.
    ctx.dispatch_grid_pso(pso, gx, n_expert, 1, 128, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_down_slots_grouped_x(MetalContext& ctx, GGMLType t,
                                const MetalBufferView& X, const MetalBufferView& W_down,
                                const MetalBufferView& meta, const MetalBufferView& slots,
                                uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                                uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_quant(ctx, c.moe_down_slots_x, "moe_down_slots_x_", "", t);
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 1u};
    uint32_t gx = (N + 3u) / 4u;
    MetalBufferView bufs[4] = {X, W_down, meta, slots};
    ctx.dispatch_grid_pso(pso, gx, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

                             const MetalBufferView& W_up, const MetalBufferView& meta,
    MetalBufferView bufs[5] = {X, W_gate, W_up, meta, Y_act};
                               const MetalBufferView& W_up, const MetalBufferView& meta,
    MetalBufferView bufs[5] = {X, W_gate, W_up, meta, Y_act};
void k_moe_slots_reduce_weighted(MetalContext& ctx,
                                 const MetalBufferView& slots, const MetalBufferView& exp_weights,
                                 const MetalBufferView& Y,
                                 uint32_t n_embd, uint32_t top_k, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_slots_reduce, "moe_slots_reduce");
    RouterParams p{n_embd, top_k, n_tokens};
    MetalBufferView bufs[3] = {slots, exp_weights, Y};
    ctx.dispatch_grid_pso(pso, (n_embd + 31u) / 32u, n_tokens, 1, 32, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_moe_iq3s_gate_up_swiglu(MetalContext& ctx,
                               const MetalBufferView& X, const MetalBufferView& W_gate,
                               const MetalBufferView& W_up, const MetalBufferView& exp_ids,
                               const MetalBufferView& Y_act,
                               uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                               uint32_t n_expert, uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_iq3s_gu, "moe_iq3s_gu");
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 0u};
    uint32_t gx = (N + 7u) / 8u;   // one simdgroup owns two output rows
    // n_uniq <= min(n_expert, M * top_k); threadgroups past meta[0] exit early.
    uint32_t gy = std::min(n_expert, M * top_k);
    MetalBufferView bufs[5] = {X, W_gate, W_up, exp_ids, Y_act};
    ctx.dispatch_grid_pso(pso, gx, gy, 1, 128, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_iq3s_down_weighted(MetalContext& ctx,
                              const MetalBufferView& X, const MetalBufferView& W_down,
                              const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                              const MetalBufferView& Y,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                              uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_iq3s_dn, "moe_iq3s_dn");
    MoeGemvParams p{M, N, K, top_k, expert_stride_bytes, 0u};
    uint32_t gx = (N + 3u) / 4u;   // one threadgroup owns four output rows
    MetalBufferView bufs[5] = {X, W_down, exp_ids, exp_weights, Y};
    ctx.dispatch_grid_pso(pso, gx, M, 1, 256, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

namespace {
struct MoeTileParams { uint32_t M, N, K, top_k, expert_stride_bytes; };
}

void k_moe_iq3s_gu_c16(MetalContext& ctx,
                       const MetalBufferView& X, const MetalBufferView& W_gate,
                       const MetalBufferView& W_up, const MetalBufferView& exp_ids,
                       const MetalBufferView& Y_act,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                       uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_iq3s_gu_c16, "moe_iq3s_gu_c16");
    MoeTileParams p{M, N, K, top_k, expert_stride_bytes};
    MetalBufferView bufs[5] = {X, W_gate, W_up, exp_ids, Y_act};
    ctx.dispatch_grid_pso(pso, (N + 15u) / 16u, M * top_k, 1, 128, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_iq3s_dn_c16(MetalContext& ctx,
                       const MetalBufferView& X, const MetalBufferView& W_down,
                       const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                       const MetalBufferView& Y,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                       uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_iq3s_dn_c16, "moe_iq3s_dn_c16");
    MoeTileParams p{M, N, K, top_k, expert_stride_bytes};
    MetalBufferView bufs[5] = {X, W_down, exp_ids, exp_weights, Y};
    ctx.dispatch_grid_pso(pso, (N + 15u) / 16u, M, 1, 128, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_moe_probe_stream(MetalContext& ctx, const MetalBufferView& W_gate, const MetalBufferView& W_up,
                        const MetalBufferView& exp_ids, const MetalBufferView& out,
                        uint32_t M, uint32_t N, uint32_t K, uint32_t top_k, uint32_t expert_stride_bytes) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_probe_stream, "moe_probe_stream");
    MoeTileParams p{M, N, K, top_k, expert_stride_bytes};
    MetalBufferView bufs[4] = {W_gate, W_up, exp_ids, out};
    ctx.dispatch_grid_pso(pso, (N + 15u) / 16u, M * top_k, 1, 128, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_gather_embd(MetalContext& ctx, GGMLType t,
                   const MetalBufferView& table, const MetalBufferView& ids_i32,
                   const MetalBufferView& dst_f32, uint32_t dim, uint32_t n_tokens, float scale) {
    auto& c = get_pso_cache(ctx);
    void* pso = nullptr;
    switch (t) {
        case GGMLType::F32:  pso = pso_fixed(ctx, c.gather_embd_f32, "gather_embd_f32"); break;
        case GGMLType::F16:  pso = pso_fixed(ctx, c.gather_embd_f16, "gather_embd_f16"); break;
        case GGMLType::BF16: pso = pso_fixed(ctx, c.gather_embd_bf16, "gather_embd_bf16"); break;
        case GGMLType::Q8_0: pso = pso_fixed(ctx, c.gather_embd_q8_0, "gather_embd_q8_0"); break;
        default:
            throw std::runtime_error(std::string("Unsupported embedding table type: ") + ggml_type_name(t));
    }
    uint32_t push[3] = {dim, n_tokens, bitcast_u32(scale)};
    uint32_t gx = (dim + 31u) / 32u;
    MetalBufferView bufs[3] = {table, ids_i32, dst_f32};
    ctx.dispatch_grid_pso(pso, gx, n_tokens, 1, 32, 1, 1, bufs, 3, push, sizeof(push), 3);
}

void k_rmsnorm(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w,
               const MetalBufferView& dst, uint32_t dim, uint32_t n_rows, float eps, bool w_is_bf16) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.rmsnorm_f32, "rmsnorm_f32");
    NormParams p{dim, n_rows, eps, w_is_bf16 ? 1u : 0u};
    uint32_t tg = std::min<uint32_t>(256, std::max<uint32_t>(32, ((dim + 31u) / 32u) * 32u));
    MetalBufferView bufs[3] = {x, w, dst};
    ctx.dispatch_grid_pso(pso, n_rows, 1, 1, tg, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_layernorm(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w,
                 const MetalBufferView& b, const MetalBufferView& dst, uint32_t dim, uint32_t n_rows, float eps) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.layernorm_f32, "layernorm_f32");
    NormParams p{dim, n_rows, eps, 0u};
    uint32_t tg = std::min<uint32_t>(256, std::max<uint32_t>(32, ((dim + 31u) / 32u) * 32u));
    MetalBufferView bufs[4] = {x, w, b, dst};
    ctx.dispatch_grid_pso(pso, n_rows, 1, 1, tg, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_add(MetalContext& ctx, const MetalBufferView& a, const MetalBufferView& b,
           const MetalBufferView& dst, uint32_t count) {
    if (count == 0) return;
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.add_f32, "add_f32");
    MetalBufferView bufs[3] = {a, b, dst};
    ctx.dispatch_grid_pso(pso, (count + 255u) / 256u, 1, 1, 256, 1, 1, bufs, 3, &count, sizeof(count), 3);
}

void k_split_2(MetalContext& ctx, const MetalBufferView& src, const MetalBufferView& dst0,
               const MetalBufferView& dst1, uint32_t d0, uint32_t d1, uint32_t n_rows) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.split_2_f32, "split_2_f32");
    uint32_t p[3] = {d0, d1, n_rows};
    uint32_t tot = d0 + d1;
    MetalBufferView bufs[3] = {src, dst0, dst1};
    ctx.dispatch_grid_pso(pso, (tot + 31u) / 32u, n_rows, 1, 32, 1, 1, bufs, 3, p, sizeof(p), 3);
}

void k_build_mtp_eh_input(MetalContext& ctx, const MetalBufferView& e_norm, const MetalBufferView& h_norm,
                          const MetalBufferView& eh_out, uint32_t n_embd, uint32_t hc, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.build_mtp_eh_input, "build_mtp_eh_input");
    uint32_t p[3] = {n_embd, hc, n_tokens};
    MetalBufferView bufs[3] = {e_norm, h_norm, eh_out};
    ctx.dispatch_grid_pso(pso, (2u * n_embd + 31u) / 32u, hc, n_tokens, 32, 1, 1, bufs, 3, p, sizeof(p), 3);
}

void k_add_bias(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& bias,
                uint32_t dim, uint32_t n_rows) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.add_bias_f32, "add_bias_f32");
    uint32_t dims[2] = {dim, n_rows};
    MetalBufferView bufs[2] = {x, bias};
    ctx.dispatch_grid_pso(pso, (dim + 31u) / 32u, n_rows, 1, 32, 1, 1, bufs, 2, dims, sizeof(dims), 2);
}

void k_silu_mul(MetalContext& ctx, const MetalBufferView& gate, const MetalBufferView& up,
                const MetalBufferView& dst, uint32_t count) {
    if (count == 0) return;
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.silu_mul_f32, "silu_mul_f32");
    MetalBufferView bufs[3] = {gate, up, dst};
    ctx.dispatch_grid_pso(pso, (count + 255u) / 256u, 1, 1, 256, 1, 1, bufs, 3, &count, sizeof(count), 3);
}

void k_gelu(MetalContext& ctx, const MetalBufferView& x, uint32_t count) {
    if (count == 0) return;
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gelu_f32, "gelu_f32");
    MetalBufferView bufs[1] = {x};
    ctx.dispatch_grid_pso(pso, (count + 255u) / 256u, 1, 1, 256, 1, 1, bufs, 1, &count, sizeof(count), 1);
}

void k_add_gated_shared(MetalContext& ctx, const MetalBufferView& out, const MetalBufferView& sh_out,
                        const MetalBufferView& sh_gate, uint32_t n_embd, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.add_gated_shared_f32, "add_gated_shared_f32");
    uint32_t dims[2] = {n_embd, n_tokens};
    MetalBufferView bufs[3] = {out, sh_out, sh_gate};
    ctx.dispatch_grid_pso(pso, (n_embd + 31u) / 32u, n_tokens, 1, 32, 1, 1, bufs, 3, dims, sizeof(dims), 3);
}

void k_hc_init(MetalContext& ctx, const MetalBufferView& embd, const MetalBufferView& res_hc,
               uint32_t n_embd, uint32_t hc, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.hc_init_streams, "hc_init_streams");
    HCParams p{n_embd, hc, n_tokens, 0.0f};
    MetalBufferView bufs[2] = {embd, res_hc};
    ctx.dispatch_grid_pso(pso, (n_embd + 31u) / 32u, hc, n_tokens, 32, 1, 1, bufs, 2, &p, sizeof(p), 2);
}

void k_hc_grouped_rmsnorm(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w_norm,
                          const MetalBufferView& xn, uint32_t n_embd, uint32_t hc, uint32_t n_tokens, float eps) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.hc_grouped_rmsnorm, "hc_grouped_rmsnorm");
    HCParams p{n_embd, hc, n_tokens, eps};
    MetalBufferView bufs[3] = {x, w_norm, xn};
    ctx.dispatch_grid_pso(pso, hc, n_tokens, 1, 256, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_hc_split_down_inject_silu(MetalContext& ctx, const MetalBufferView& lo_inject,
                                 const MetalBufferView& lo_out, const MetalBufferView& inject_out,
                                 uint32_t hc, uint32_t hc_lr, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.hc_split_down_inject_silu, "hc_split_down_inject_silu");
    HCDownSplitParams p{hc, hc_lr, n_tokens};
    uint32_t tot = hc_lr + hc;
    MetalBufferView bufs[3] = {lo_inject, lo_out, inject_out};
    ctx.dispatch_grid_pso(pso, (tot + 31u) / 32u, n_tokens, 1, 32, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_hc_scale_silu(MetalContext& ctx, const MetalBufferView& lo_in, const MetalBufferView& lo_out,
                     uint32_t hc, uint32_t hc_lr, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.hc_scale_silu, "hc_scale_silu");
    HCDownSplitParams p{hc, hc_lr, n_tokens};
    MetalBufferView bufs[2] = {lo_in, lo_out};
    ctx.dispatch_grid_pso(pso, (hc_lr + 31u) / 32u, n_tokens, 1, 32, 1, 1, bufs, 2, &p, sizeof(p), 2);
}

void k_hc_pre_gated_mean(MetalContext& ctx, const MetalBufferView& xn, const MetalBufferView& gate,
                         const MetalBufferView& mixed, uint32_t n_embd, uint32_t hc, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.hc_pre_gated_mean, "hc_pre_gated_mean");
    HCParams p{n_embd, hc, n_tokens, 0.0f};
    MetalBufferView bufs[3] = {xn, gate, mixed};
    ctx.dispatch_grid_pso(pso, (n_embd + 31u) / 32u, n_tokens, 1, 32, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_hc_post_combine(MetalContext& ctx, const MetalBufferView& residual, const MetalBufferView& block_out,
                       const MetalBufferView& inject, const MetalBufferView& dst,
                       uint32_t n_embd, uint32_t hc, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.hc_post_combine, "hc_post_combine");
    HCParams p{n_embd, hc, n_tokens, 0.0f};
    MetalBufferView bufs[4] = {residual, block_out, inject, dst};
    ctx.dispatch_grid_pso(pso, (n_embd + 31u) / 32u, hc, n_tokens, 32, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_hc_post_combine_fused(MetalContext& ctx, const MetalBufferView& res_hc, const MetalBufferView& block_out,
                             const MetalBufferView& inject,
                             const MetalBufferView* sh_out, const MetalBufferView* sh_scalar,
                             const MetalBufferView* w_norm, const MetalBufferView* xn_out,
                             uint32_t n_embd, uint32_t hc, uint32_t n_tokens, float eps) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.hc_post_combine_fused, "hc_post_combine_fused");
    bool add_sh = (sh_out && sh_out->buf && sh_scalar && sh_scalar->buf);
    bool do_norm = (w_norm && w_norm->buf && xn_out && xn_out->buf);
    HCPostFusedParams p{n_embd, hc, n_tokens, add_sh ? 1u : 0u, do_norm ? 1u : 0u, eps};
    MetalBufferView bufs[7] = {
        res_hc,
        block_out,
        inject,
        add_sh ? *sh_out : block_out,
        add_sh ? *sh_scalar : inject,
        do_norm ? *w_norm : block_out,
        do_norm ? *xn_out : res_hc
    };
    ctx.dispatch_grid_pso(pso, hc, n_tokens, 1, 256, 1, 1, bufs, 7, &p, sizeof(p), 7);
}

void k_ple_signed_sqrt_gate(MetalContext& ctx, const MetalBufferView& key, const MetalBufferView& query,
                            const MetalBufferView& value, const MetalBufferView& gated,
                            uint32_t n_embd, uint32_t hc, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.ple_signed_sqrt_gate, "ple_signed_sqrt_gate");
    PLEParams p{n_embd, hc, n_tokens, 0, 0, 0, 0, 0, 0.0f};
    MetalBufferView bufs[4] = {key, query, value, gated};
    ctx.dispatch_grid_pso(pso, hc, n_tokens, 1, 256, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_ple_dilated_conv1d_silu_add(MetalContext& ctx, const MetalBufferView& normalized, const MetalBufferView& gated,
                                   const MetalBufferView& w, const MetalBufferView& conv_hist, const MetalBufferView& hidden,
                                   uint32_t n_embd, uint32_t hc, uint32_t n_tokens,
                                   uint32_t kern, uint32_t dil, bool w_is_bf16,
                                   const MetalBufferView* conv_ckpt, bool save_ckpt) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.ple_dilated_conv1d_silu_add, "ple_dilated_conv1d_silu_add");
    uint32_t hist_len = (kern - 1u) * dil;
    uint32_t do_ckpt = (save_ckpt && conv_ckpt && conv_ckpt->buf) ? 1u : 0u;
    PLEParams p{n_embd, hc, n_tokens, kern, dil, hist_len, w_is_bf16 ? 1u : 0u, do_ckpt, 0.0f};
    uint32_t hc_dim = n_embd * hc;
    MetalBufferView ckpt_view = do_ckpt ? *conv_ckpt : conv_hist;
    MetalBufferView bufs[6] = {normalized, gated, w, conv_hist, hidden, ckpt_view};
    ctx.dispatch_grid_pso(pso, (hc_dim + 63u) / 64u, 1, 1, 64, 1, 1, bufs, 6, &p, sizeof(p), 6);
}

void k_gdn_conv1d_silu_l2norm(MetalContext& ctx, const MetalBufferView& qkv_in, const MetalBufferView& conv_w,
                              const MetalBufferView& conv_state, const MetalBufferView& q_out,
                              const MetalBufferView& k_out, const MetalBufferView& v_out,
                              uint32_t conv_dim, uint32_t n_tokens, uint32_t d_conv,
                              uint32_t head_k_dim, uint32_t num_k_heads, uint32_t head_v_dim, uint32_t num_v_heads,
                              float eps, const MetalBufferView* conv_ckpt, bool save_ckpt, uint32_t qkv_stride) {
    auto& c = get_pso_cache(ctx);
    uint32_t key_dim = head_k_dim * num_k_heads;
    uint32_t val_dim = head_v_dim * num_v_heads;
    uint32_t do_ckpt = (save_ckpt && conv_ckpt && conv_ckpt->buf) ? 1u : 0u;
    uint32_t stride = qkv_stride ? qkv_stride : conv_dim;
    GDNConvParams p{conv_dim, stride, n_tokens, d_conv, key_dim, val_dim, head_k_dim, num_k_heads, head_v_dim, num_v_heads, do_ckpt, eps};
    MetalBufferView ckpt_view = do_ckpt ? *conv_ckpt : conv_state;
    void* pso_conv = pso_fixed(ctx, c.gdn_conv1d_silu_l2norm, "gdn_conv1d_silu_l2norm");
    MetalBufferView bufs[7] = {qkv_in, conv_w, conv_state, q_out, k_out, v_out, ckpt_view};
    ctx.dispatch_grid_pso(pso_conv, (conv_dim + 63u) / 64u, 1, 1, 64, 1, 1, bufs, 7, &p, sizeof(p), 7);

    ctx.memory_barrier();
    uint32_t q_l2[4] = {head_k_dim, num_k_heads, n_tokens, bitcast_u32(eps)};
    uint32_t tg = std::min<uint32_t>(128, std::max<uint32_t>(32, ((head_k_dim + 31u) / 32u) * 32u));
    void* pso_l2 = pso_fixed(ctx, c.gdn_l2_norm_heads, "gdn_l2_norm_heads");
    MetalBufferView qb[1] = {q_out};
    MetalBufferView kb[1] = {k_out};
    ctx.dispatch_grid_pso(pso_l2, num_k_heads, n_tokens, 1, tg, 1, 1, qb, 1, q_l2, sizeof(q_l2), 1);
    ctx.dispatch_grid_pso(pso_l2, num_k_heads, n_tokens, 1, tg, 1, 1, kb, 1, q_l2, sizeof(q_l2), 1);
}

void k_gdn_conv1d_silu_l2norm_fused(MetalContext& ctx, const MetalBufferView& qkv_in, const MetalBufferView& conv_w,
                                    const MetalBufferView& conv_state, const MetalBufferView& q_out,
                                    const MetalBufferView& k_out, const MetalBufferView& v_out,
                                    uint32_t conv_dim, uint32_t n_tokens, uint32_t d_conv,
                                    uint32_t head_k_dim, uint32_t num_k_heads, uint32_t head_v_dim, uint32_t num_v_heads,
                                    float eps, const MetalBufferView* conv_ckpt, bool save_ckpt, uint32_t qkv_stride) {
    if (head_k_dim != head_v_dim || head_k_dim > 256u || (head_k_dim & 31u) != 0u) {
        k_gdn_conv1d_silu_l2norm(ctx, qkv_in, conv_w, conv_state, q_out, k_out, v_out,
                                 conv_dim, n_tokens, d_conv, head_k_dim, num_k_heads, head_v_dim, num_v_heads,
                                 eps, conv_ckpt, save_ckpt, qkv_stride);
        return;
    }
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_conv1d_silu_l2norm_fused, "gdn_conv1d_silu_l2norm_fused");
    uint32_t key_dim = head_k_dim * num_k_heads;
    uint32_t val_dim = head_v_dim * num_v_heads;
    uint32_t do_ckpt = (save_ckpt && conv_ckpt && conv_ckpt->buf) ? 1u : 0u;
    uint32_t stride = qkv_stride ? qkv_stride : conv_dim;
    GDNConvParams p{conv_dim, stride, n_tokens, d_conv, key_dim, val_dim, head_k_dim, num_k_heads, head_v_dim, num_v_heads, do_ckpt, eps};
    MetalBufferView ckpt_view = do_ckpt ? *conv_ckpt : conv_state;
    MetalBufferView bufs[7] = {qkv_in, conv_w, conv_state, q_out, k_out, v_out, ckpt_view};
    uint32_t n_heads_tot = 2u * num_k_heads + num_v_heads;
    ctx.dispatch_grid_pso(pso, n_heads_tot, 1, 1, head_k_dim, 1, 1, bufs, 7, &p, sizeof(p), 7);
}

void k_gdn_conv1d_silu_l2norm_fused_tree(MetalContext& ctx, const MetalBufferView& qkv_in,
                                         const MetalBufferView& conv_w, const MetalBufferView& conv_state,
                                         const MetalBufferView& q_out, const MetalBufferView& k_out,
                                         const MetalBufferView& v_out,
                                         const MetalBufferView& parent, const MetalBufferView& depth,
                                         uint32_t conv_dim, uint32_t n_tokens, uint32_t d_conv,
                                         uint32_t head_k_dim, uint32_t num_k_heads,
                                         uint32_t head_v_dim, uint32_t num_v_heads,
                                         float eps, uint32_t qkv_stride) {
    if (head_k_dim != head_v_dim || head_k_dim > 256u || (head_k_dim & 31u) != 0u) {
        throw std::invalid_argument("k_gdn_conv1d_silu_l2norm_fused_tree: head_k_dim must equal head_v_dim, "
                                    "be a multiple of 32 and at most 256");
    }
    if (n_tokens > 16u) throw std::invalid_argument("k_gdn_conv1d_silu_l2norm_fused_tree: at most 16 verify rows");
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_conv1d_silu_l2norm_fused_tree, "gdn_conv1d_silu_l2norm_fused_tree");
    uint32_t key_dim = head_k_dim * num_k_heads;
    uint32_t val_dim = head_v_dim * num_v_heads;
    uint32_t stride = qkv_stride ? qkv_stride : conv_dim;
    // save_ckpt is unused by the tree kernel (state_rows replaces the ckpt chain).
    GDNConvParams p{conv_dim, stride, n_tokens, d_conv, key_dim, val_dim, head_k_dim, num_k_heads,
                    head_v_dim, num_v_heads, 0u, eps, 0u};
    MetalBufferView bufs[8] = {qkv_in, conv_w, conv_state, q_out, k_out, v_out, parent, depth};
    uint32_t n_heads_tot = 2u * num_k_heads + num_v_heads;
    ctx.dispatch_grid_pso(pso, n_heads_tot, 1, 1, head_k_dim, 1, 1, bufs, 8, &p, sizeof(p), 8);
}

void k_gdn_gates(MetalContext& ctx, const MetalBufferView& ba, const MetalBufferView& dt_bias,
                 const MetalBufferView& ssm_a, const MetalBufferView& beta_out, const MetalBufferView& g_out,
                 uint32_t num_v_heads, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_gates, "gdn_gates");
    GDNGatesParams p{num_v_heads, n_tokens};
    MetalBufferView bufs[5] = {ba, dt_bias, ssm_a, beta_out, g_out};
    ctx.dispatch_grid_pso(pso, (num_v_heads + 31u) / 32u, n_tokens, 1, 32, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_gdn_recurrent_step(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                          const MetalBufferView& v, const MetalBufferView& g, const MetalBufferView& beta,
                          const MetalBufferView& state, const MetalBufferView& out,
                          uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens,
                          const MetalBufferView* state_ckpt, bool save_ckpt) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_recurrent_step, "gdn_recurrent_step");
    uint32_t do_ckpt = (save_ckpt && state_ckpt && state_ckpt->buf) ? 1u : 0u;
    GDNStepParams p{S_v, H_k, H_v, n_tokens, do_ckpt, 1.0f / std::sqrt(static_cast<float>(S_v))};
    MetalBufferView ckpt_view = do_ckpt ? *state_ckpt : state;
    MetalBufferView bufs[8] = {q, k, v, g, beta, state, out, ckpt_view};
    ctx.dispatch_grid_pso(pso, H_v, 1, 1, 4u * S_v, 1, 1, bufs, 8, &p, sizeof(p), 8);
}

void k_gdn_recurrent_step_fused(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                                const MetalBufferView& v, const MetalBufferView& ba,
                                const MetalBufferView& dt_bias, const MetalBufferView& ssm_a,
                                const MetalBufferView& ssm_norm, const MetalBufferView& z,
                                const MetalBufferView& state, const MetalBufferView& out_norm,
                                uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens, float eps,
                                const MetalBufferView* state_ckpt, bool save_ckpt,
                                uint32_t z_stride, uint32_t z_offset) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_recurrent_step_fused, "gdn_recurrent_step_fused");
    uint32_t do_ckpt = (save_ckpt && state_ckpt && state_ckpt->buf) ? 1u : 0u;
    uint32_t zs = z_stride ? z_stride : (H_v * S_v);
    GDNFusedStepParams p{S_v, H_k, H_v, n_tokens, zs, z_offset, do_ckpt, 1.0f / std::sqrt(static_cast<float>(S_v)), eps};
    MetalBufferView ckpt_view = do_ckpt ? *state_ckpt : state;
    MetalBufferView bufs[11] = {q, k, v, ba, dt_bias, ssm_a, ssm_norm, z, state, out_norm, ckpt_view};
    ctx.dispatch_grid_pso(pso, H_v, 1, 1, 4u * S_v, 1, 1, bufs, 11, &p, sizeof(p), 11);
}

void k_gdn_recurrent_step_fused_r16(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                                    const MetalBufferView& v, const MetalBufferView& ba,
                                    const MetalBufferView& dt_bias, const MetalBufferView& ssm_a,
                                    const MetalBufferView& ssm_norm, const MetalBufferView& z,
                                    const MetalBufferView& state, const MetalBufferView& out_norm,
                                    uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens, float eps,
                                    const MetalBufferView* state_ckpt, bool save_ckpt,
                                    uint32_t z_stride, uint32_t z_offset) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_recurrent_step_fused_r16, "gdn_recurrent_step_fused_r16");
    uint32_t do_ckpt = (save_ckpt && state_ckpt && state_ckpt->buf) ? 1u : 0u;
    uint32_t zs = z_stride ? z_stride : (H_v * S_v);
    GDNFusedStepParams p{S_v, H_k, H_v, n_tokens, zs, z_offset, do_ckpt,
                         1.0f / std::sqrt(static_cast<float>(S_v)), eps};
    MetalBufferView ckpt_view = do_ckpt ? *state_ckpt : state;
    MetalBufferView bufs[11] = {q, k, v, ba, dt_bias, ssm_a, ssm_norm, z, state, out_norm, ckpt_view};
    ctx.dispatch_grid_pso(pso, H_v, 1, 1, 4u * S_v, 1, 1, bufs, 11, &p, sizeof(p), 11);
}

void k_gdn_recurrent_step_fused_tree(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                                     const MetalBufferView& v, const MetalBufferView& ba,
                                     const MetalBufferView& dt_bias, const MetalBufferView& ssm_a,
                                     const MetalBufferView& ssm_norm, const MetalBufferView& z,
                                     const MetalBufferView& state, const MetalBufferView& out_norm,
                                     const MetalBufferView& state_rows,
                                     const MetalBufferView& parent, const MetalBufferView& depth,
                                     uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens,
                                     float eps, uint32_t z_stride, uint32_t z_offset) {
    if (S_v != 128u) throw std::invalid_argument("k_gdn_recurrent_step_fused_tree: S_v must be 128");
    if (n_tokens > 16u) throw std::invalid_argument("k_gdn_recurrent_step_fused_tree: at most 16 verify rows");
    if (!state_rows.buf || state_rows.buf->length - state_rows.offset <
            size_t(n_tokens) * H_v * S_v * S_v * sizeof(float)) {
        throw std::invalid_argument("k_gdn_recurrent_step_fused_tree: state_rows must hold "
                                    "T * H_v * S_v * S_v floats");
    }
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_recurrent_step_fused_tree, "gdn_recurrent_step_fused_tree");
    uint32_t zs = z_stride ? z_stride : (H_v * S_v);
    GDNFusedStepParams p{S_v, H_k, H_v, n_tokens, zs, z_offset, 0u,
                         1.0f / std::sqrt(static_cast<float>(S_v)), eps, 0u};
    MetalBufferView bufs[13] = {q, k, v, ba, dt_bias, ssm_a, ssm_norm, z, state, out_norm,
                                state_rows, parent, depth};
    ctx.dispatch_grid_pso(pso, H_v, 1, 1, 4u * S_v, 1, 1, bufs, 13, &p, sizeof(p), 13);
}

void k_gdn_norm_sigmoid_gate(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w,
                             const MetalBufferView& z, const MetalBufferView& dst,
                             uint32_t head_dim, uint32_t num_heads, uint32_t n_tokens, float eps) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_norm_sigmoid_gate, "gdn_norm_sigmoid_gate");
    GDNOutGateParams p{head_dim, num_heads, n_tokens, eps};
    uint32_t tg = std::min<uint32_t>(128, std::max<uint32_t>(32, ((head_dim + 31u) / 32u) * 32u));
    MetalBufferView bufs[4] = {x, w, z, dst};
    ctx.dispatch_grid_pso(pso, num_heads, n_tokens, 1, tg, 1, 1, bufs, 4, &p, sizeof(p), 4);
}

void k_qsa_prepare_qkv_rope(MetalContext& ctx, const MetalBufferView& q_full, const MetalBufferView& k_raw,
                            const MetalBufferView& v_raw, const MetalBufferView& q_norm_w, const MetalBufferView& k_norm_w,
                            const MetalBufferView& pos4d, const MetalBufferView& q_out, const MetalBufferView& gate_out,
                            const MetalBufferView& kv_k_cache, const MetalBufferView& kv_v_cache,
                            uint32_t n_embd_head, uint32_t n_head, uint32_t n_head_kv,
                            uint32_t n_tokens, uint32_t kv_start, uint32_t max_ctx,
                            uint32_t rope_dim, uint32_t sec0, uint32_t sec1, uint32_t sec2,
                            float freq_base, float eps) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.qsa_prepare_qkv_rope, "qsa_prepare_qkv_rope");
    QSARopeKVParams p{n_embd_head, n_head, n_head_kv, n_tokens, kv_start, max_ctx, rope_dim, sec0, sec1, sec2, freq_base, eps};
    uint32_t tg = std::min<uint32_t>(256, std::max<uint32_t>(32, ((n_embd_head + 31u) / 32u) * 32u));
    MetalBufferView bufs[10] = {q_full, k_raw, v_raw, q_norm_w, k_norm_w, pos4d, q_out, gate_out, kv_k_cache, kv_v_cache};
    ctx.dispatch_grid_pso(pso, n_head + n_head_kv, n_tokens, 1, tg, 1, 1, bufs, 10, &p, sizeof(p), 10);
}

void k_qsa_indexer_and_select(MetalContext& ctx, const MetalBufferView& idx_k_raw_in, const MetalBufferView& idx_q_in,
                              const MetalBufferView& idx_q_norm_w, const MetalBufferView& idx_k_norm_w,
                              const MetalBufferView& pos4d, const MetalBufferView& idx_k_raw_cache,
                              const MetalBufferView& idx_pos_cache, const MetalBufferView& idx_k_pool_cache,
                              const MetalBufferView& q_idx_scratch, const MetalBufferView& scores_scratch,
                              const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                              uint32_t idx_dim, uint32_t n_idx_heads, uint32_t n_tokens,
                              uint32_t kv_start, uint32_t kpool, uint32_t top_k, uint32_t n_sel_max,
                              uint32_t rope_dim, uint32_t sec0, uint32_t sec1, uint32_t sec2,
                              float freq_base, float eps, bool run_select) {
    auto& c = get_pso_cache(ctx);
    uint32_t n_kv = kv_start + n_tokens;
    uint32_t n_pool = n_kv / kpool;
    QSAIdxParams p{idx_dim, n_idx_heads, n_tokens, kv_start, n_kv, kpool, n_pool, top_k, n_sel_max,
                   rope_dim, sec0, sec1, sec2, freq_base, eps};

    uint32_t tg = std::min<uint32_t>(128, std::max<uint32_t>(32, ((idx_dim + 31u) / 32u) * 32u));
    if (run_select) {
        void* pso_store = pso_fixed(ctx, c.qsa_idx_store_and_q_prep, "qsa_idx_store_and_q_prep");
        MetalBufferView sbufs[7] = {idx_k_raw_in, idx_q_in, idx_q_norm_w, pos4d, idx_k_raw_cache, idx_pos_cache, q_idx_scratch};
        ctx.dispatch_grid_pso(pso_store, n_idx_heads + 1u, n_tokens, 1, tg, 1, 1, sbufs, 7, &p, sizeof(p), 7);
    } else {
        void* pso_store_k = pso_fixed(ctx, c.qsa_idx_store_k_only, "qsa_idx_store_k_only");
        MetalBufferView kbufs[4] = {idx_k_raw_in, pos4d, idx_k_raw_cache, idx_pos_cache};
        ctx.dispatch_grid_pso(pso_store_k, 1, n_tokens, 1, tg, 1, 1, kbufs, 4, &p, sizeof(p), 4);
    }

    uint32_t first_pool = kv_start / kpool;
    if (n_pool > first_pool) {
        ctx.memory_barrier();
        void* pso_pool = pso_fixed(ctx, c.qsa_idx_pool_blocks, "qsa_idx_pool_blocks");
        MetalBufferView pbufs[4] = {idx_k_raw_cache, idx_pos_cache, idx_k_norm_w, idx_k_pool_cache};
        ctx.dispatch_grid_pso(pso_pool, n_pool - first_pool, 1, 1, tg, 1, 1, pbufs, 4, &p, sizeof(p), 4);
    }

    if (run_select) {
        if (n_pool > 0) {
            ctx.memory_barrier();
            void* pso_sc = pso_fixed(ctx, c.qsa_idx_score_pools, "qsa_idx_score_pools");
            MetalBufferView scbufs[3] = {q_idx_scratch, idx_k_pool_cache, scores_scratch};
            ctx.dispatch_grid_pso(pso_sc, (n_pool + 31u) / 32u, n_tokens, 1, 32, 1, 1, scbufs, 3, &p, sizeof(p), 3);
        }
        ctx.memory_barrier();
        MetalBufferView selbufs[3] = {scores_scratch, sel_cells, sel_cnt};
        if (n_pool <= 2048u && (top_k / kpool) <= 512u) {
            // Parallel per-token bitonic selection (see qsa_idx_select_cells_par).
            void* pso_sel = pso_fixed(ctx, c.qsa_idx_select_cells_par, "qsa_idx_select_cells_par");
            ctx.dispatch_grid_pso(pso_sel, n_tokens, 1, 1, 256, 1, 1, selbufs, 3, &p, sizeof(p), 3);
        } else {
            void* pso_sel = pso_fixed(ctx, c.qsa_idx_select_cells, "qsa_idx_select_cells");
            ctx.dispatch_grid_pso(pso_sel, (n_tokens + 31u) / 32u, 1, 1, 32, 1, 1, selbufs, 3, &p, sizeof(p), 3);
        }
    }
}

void k_qsa_flash_attn_gate_tree(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& gate,
                                const MetalBufferView& kv_k, const MetalBufferView& kv_v,
                                const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                                const MetalBufferView& out, const MetalBufferView& parent,
                                uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
                                uint32_t n_tokens, uint32_t kv_start, uint32_t n_kv,
                                uint32_t n_sel_max, bool use_sparse, float kq_scale) {
    if (n_tokens > 16u) throw std::invalid_argument("k_qsa_flash_attn_gate_tree: at most 16 verify rows");
    auto& c = get_pso_cache(ctx);
    QSAAttnParams p{head_dim, n_head, n_head_kv, n_tokens, kv_start, n_kv, n_sel_max, use_sparse ? 1u : 0u, kq_scale};
    MetalBufferView bufs[8] = {q, gate, kv_k, kv_v, sel_cells, sel_cnt, out, parent};
    if (head_dim == 256u && n_kv >= 64u) {
        void* pso = pso_fixed(ctx, c.qsa_flash_attn_gate_hd256_4sg_tree, "qsa_flash_attn_gate_tree_hd256_4sg");
        ctx.dispatch_grid_pso(pso, n_head, n_tokens, 1, 128, 1, 1, bufs, 8, &p, sizeof(p), 8);
    } else {
        void* pso = pso_fixed(ctx, c.qsa_flash_attn_gate_tree, "qsa_flash_attn_gate_tree");
        ctx.dispatch_grid_pso(pso, n_head, n_tokens, 1, 32, 1, 1, bufs, 8, &p, sizeof(p), 8);
    }
}

void k_qsa_flash_attn_gate(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& gate,
                           const MetalBufferView& kv_k, const MetalBufferView& kv_v,
                           const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                           const MetalBufferView& out,
                           uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
                           uint32_t n_tokens, uint32_t kv_start, uint32_t n_kv,
                           uint32_t n_sel_max, bool use_sparse, float kq_scale) {
    auto& c = get_pso_cache(ctx);
    QSAAttnParams p{head_dim, n_head, n_head_kv, n_tokens, kv_start, n_kv, n_sel_max, use_sparse ? 1u : 0u, kq_scale};
    MetalBufferView bufs[7] = {q, gate, kv_k, kv_v, sel_cells, sel_cnt, out};
    if (head_dim == 256u && n_kv >= 64u) {
        void* pso = pso_fixed(ctx, c.qsa_flash_attn_gate_hd256_4sg, "qsa_flash_attn_gate_hd256_4sg");
        ctx.dispatch_grid_pso(pso, n_head, n_tokens, 1, 128, 1, 1, bufs, 7, &p, sizeof(p), 7);
    } else {
        void* pso = pso_fixed(ctx, c.qsa_flash_attn_gate, "qsa_flash_attn_gate");
        ctx.dispatch_grid_pso(pso, n_head, n_tokens, 1, 32, 1, 1, bufs, 7, &p, sizeof(p), 7);
    }
}

void k_moe_router_topk(MetalContext& ctx, const MetalBufferView& logits,
                       const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                       uint32_t n_expert, uint32_t top_k, uint32_t n_tokens) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.moe_router_topk_softmax, "moe_router_topk_softmax");
    RouterParams p{n_expert, top_k, n_tokens};
    MetalBufferView bufs[3] = {logits, exp_ids, exp_weights};
    ctx.dispatch_grid_pso(pso, n_tokens, 1, 1, 32, 1, 1, bufs, 3, &p, sizeof(p), 3);
}

void k_argmax_rows(MetalContext& ctx, const MetalBufferView& logits,
                   const MetalBufferView& partial_v, const MetalBufferView& partial_i,
                   const MetalBufferView& out_ids, uint32_t vocab_size, uint32_t n_rows) {
    if (n_rows == 0 || vocab_size == 0) return;
    auto& c = get_pso_cache(ctx);
    void* pso1 = pso_fixed(ctx, c.argmax_stage1_f32, "argmax_stage1_f32");
    uint32_t p1[2] = {vocab_size, n_rows};
    MetalBufferView b1[3] = {logits, partial_v, partial_i};
    ctx.dispatch_grid_pso(pso1, 256, n_rows, 1, 256, 1, 1, b1, 3, p1, sizeof(p1), 3);
    ctx.memory_barrier();
    void* pso2 = pso_fixed(ctx, c.argmax_stage2_f32, "argmax_stage2_f32");
    MetalBufferView b2[3] = {partial_v, partial_i, out_ids};
    ctx.dispatch_grid_pso(pso2, n_rows, 1, 1, 256, 1, 1, b2, 3, &n_rows, sizeof(n_rows), 3);
}

void k_vision_rope_2d(MetalContext& ctx, const MetalBufferView& qkv, const MetalBufferView& pos4d,
                      const MetalBufferView& q_out, const MetalBufferView& k_out, const MetalBufferView& v_out,
                      uint32_t d_head, uint32_t n_head, uint32_t n_pos,
                      uint32_t sec0, uint32_t sec1, uint32_t sec2, uint32_t sec3, float freq_base) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.vision_rope_2d_f32, "vision_rope_2d_f32");
    VisionRopeParams p{d_head, n_head, n_pos, sec0, sec1, sec2, sec3, freq_base};
    MetalBufferView bufs[5] = {qkv, pos4d, q_out, k_out, v_out};
    ctx.dispatch_grid_pso(pso, (d_head / 2u + 31u) / 32u, n_head, n_pos, 32, 1, 1, bufs, 5, &p, sizeof(p), 5);
}

void k_vision_attn(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                   const MetalBufferView& v, const MetalBufferView& out,
                   uint32_t d_head, uint32_t n_head, uint32_t n_pos, float scale) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.vision_attn_f32, "vision_attn_f32");
    uint32_t p[4] = {d_head, n_head, n_pos, bitcast_u32(scale)};
    MetalBufferView bufs[4] = {q, k, v, out};
    ctx.dispatch_grid_pso(pso, n_head, n_pos, 1, 32, 1, 1, bufs, 4, p, sizeof(p), 4);
}

// ---------------- Batched-decode (multi-slot) variants ----------------

void k_ple_dilated_conv1d_silu_add_slots(MetalContext& ctx, const MetalBufferView& normalized, const MetalBufferView& gated,
                                         const MetalBufferView& w, const MetalBufferView& conv_hist, const MetalBufferView& hidden,
                                         const MetalBufferView& slot_ids,
                                         uint32_t n_embd, uint32_t hc, uint32_t n_tokens,
                                         uint32_t kern, uint32_t dil, bool w_is_bf16, uint32_t hist_slot_stride) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.ple_dilated_conv1d_silu_add_slots, "ple_dilated_conv1d_silu_add_slots");
    PLEParams p{n_embd, hc, n_tokens, kern, dil, (kern - 1u) * dil, w_is_bf16 ? 1u : 0u, 0u, 0.0f, hist_slot_stride};
    uint32_t hc_dim = n_embd * hc;
    MetalBufferView bufs[6] = {normalized, gated, w, conv_hist, hidden, slot_ids};
    ctx.dispatch_grid_pso(pso, (hc_dim + 63u) / 64u, n_tokens, 1, 64, 1, 1, bufs, 6, &p, sizeof(p), 6);
}

void k_gdn_conv1d_silu_l2norm_fused_slots(MetalContext& ctx, const MetalBufferView& qkv_in, const MetalBufferView& conv_w,
                                          const MetalBufferView& conv_state, const MetalBufferView& q_out,
                                          const MetalBufferView& k_out, const MetalBufferView& v_out,
                                          const MetalBufferView& slot_ids,
                                          uint32_t conv_dim, uint32_t n_tokens, uint32_t d_conv,
                                          uint32_t head_k_dim, uint32_t num_k_heads, uint32_t head_v_dim, uint32_t num_v_heads,
                                          float eps, uint32_t qkv_stride, uint32_t state_slot_stride) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_conv1d_silu_l2norm_fused_slots, "gdn_conv1d_silu_l2norm_fused_slots");
    uint32_t key_dim = head_k_dim * num_k_heads;
    uint32_t val_dim = head_v_dim * num_v_heads;
    GDNConvParams p{conv_dim, qkv_stride ? qkv_stride : conv_dim, n_tokens, d_conv, key_dim, val_dim,
                    head_k_dim, num_k_heads, head_v_dim, num_v_heads, 0u, eps, state_slot_stride};
    MetalBufferView bufs[7] = {qkv_in, conv_w, conv_state, q_out, k_out, v_out, slot_ids};
    uint32_t n_heads_tot = 2u * num_k_heads + num_v_heads;
    ctx.dispatch_grid_pso(pso, n_heads_tot, n_tokens, 1, head_k_dim, 1, 1, bufs, 7, &p, sizeof(p), 7);
}

void k_gdn_recurrent_step_fused_slots(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                                      const MetalBufferView& v, const MetalBufferView& ba,
                                      const MetalBufferView& dt_bias, const MetalBufferView& ssm_a,
                                      const MetalBufferView& ssm_norm, const MetalBufferView& z,
                                      const MetalBufferView& state, const MetalBufferView& out_norm,
                                      const MetalBufferView& slot_ids,
                                      uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens, float eps,
                                      uint32_t z_stride, uint32_t z_offset, uint32_t state_slot_stride) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.gdn_recurrent_step_fused_slots, "gdn_recurrent_step_fused_slots");
    GDNFusedStepParams p{S_v, H_k, H_v, n_tokens, z_stride, z_offset, 0u,
                         1.0f / std::sqrt(static_cast<float>(S_v)), eps, state_slot_stride};
    MetalBufferView bufs[11] = {q, k, v, ba, dt_bias, ssm_a, ssm_norm, z, state, out_norm, slot_ids};
    ctx.dispatch_grid_pso(pso, H_v, n_tokens, 1, 4u * S_v, 1, 1, bufs, 11, &p, sizeof(p), 11);
}

void k_qsa_prepare_qkv_rope_slots(MetalContext& ctx, const MetalBufferView& q_full, const MetalBufferView& k_raw,
                                  const MetalBufferView& v_raw, const MetalBufferView& q_norm_w, const MetalBufferView& k_norm_w,
                                  const MetalBufferView& pos4d, const MetalBufferView& q_out, const MetalBufferView& gate_out,
                                  const MetalBufferView& kv_k_cache, const MetalBufferView& kv_v_cache,
                                  const MetalBufferView& slot_ids, const MetalBufferView& kv_starts,
                                  uint32_t n_embd_head, uint32_t n_head, uint32_t n_head_kv,
                                  uint32_t n_tokens, uint32_t max_ctx,
                                  uint32_t rope_dim, uint32_t sec0, uint32_t sec1, uint32_t sec2,
                                  float freq_base, float eps, uint32_t kv_slot_stride) {
    auto& c = get_pso_cache(ctx);
    void* pso = pso_fixed(ctx, c.qsa_prepare_qkv_rope_slots, "qsa_prepare_qkv_rope_slots");
    QSARopeKVParams p{n_embd_head, n_head, n_head_kv, n_tokens, 0u, max_ctx, rope_dim, sec0, sec1, sec2,
                      freq_base, eps, kv_slot_stride};
    uint32_t tg = std::min<uint32_t>(256, std::max<uint32_t>(32, ((n_embd_head + 31u) / 32u) * 32u));
    MetalBufferView bufs[12] = {q_full, k_raw, v_raw, q_norm_w, k_norm_w, pos4d, q_out, gate_out,
                                kv_k_cache, kv_v_cache, slot_ids, kv_starts};
    ctx.dispatch_grid_pso(pso, n_head + n_head_kv, n_tokens, 1, tg, 1, 1, bufs, 12, &p, sizeof(p), 12);
}

void k_qsa_indexer_and_select_slots(MetalContext& ctx, const MetalBufferView& idx_k_raw_in, const MetalBufferView& idx_q_in,
                                    const MetalBufferView& idx_q_norm_w, const MetalBufferView& idx_k_norm_w,
                                    const MetalBufferView& pos4d, const MetalBufferView& idx_k_raw_cache,
                                    const MetalBufferView& idx_pos_cache, const MetalBufferView& idx_k_pool_cache,
                                    const MetalBufferView& q_idx_scratch, const MetalBufferView& scores_scratch,
                                    const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                                    const MetalBufferView& slot_ids, const MetalBufferView& kv_starts,
                                    uint32_t idx_dim, uint32_t n_idx_heads, uint32_t n_tokens,
                                    uint32_t kpool, uint32_t top_k, uint32_t n_sel_max,
                                    uint32_t rope_dim, uint32_t sec0, uint32_t sec1, uint32_t sec2,
                                    float freq_base, float eps, bool any_sparse,
                                    uint32_t max_pool_work, uint32_t max_n_pool,
                                    uint32_t raw_slot_stride, uint32_t pos_slot_stride, uint32_t pool_slot_stride,
                                    uint32_t score_stride) {
    auto& c = get_pso_cache(ctx);
    QSAIdxParams p{idx_dim, n_idx_heads, n_tokens, 0u, 0u, kpool, std::max(1u, max_n_pool), top_k, n_sel_max,
                   rope_dim, sec0, sec1, sec2, freq_base, eps,
                   raw_slot_stride, pos_slot_stride, pool_slot_stride, score_stride};

    uint32_t tg = std::min<uint32_t>(128, std::max<uint32_t>(32, ((idx_dim + 31u) / 32u) * 32u));
    if (any_sparse) {
        void* pso_store = pso_fixed(ctx, c.qsa_idx_store_and_q_prep_slots, "qsa_idx_store_and_q_prep_slots");
        MetalBufferView sbufs[9] = {idx_k_raw_in, idx_q_in, idx_q_norm_w, pos4d,
                                    idx_k_raw_cache, idx_pos_cache, q_idx_scratch, slot_ids, kv_starts};
        ctx.dispatch_grid_pso(pso_store, n_idx_heads + 1u, n_tokens, 1, tg, 1, 1, sbufs, 9, &p, sizeof(p), 9);
    } else {
        void* pso_store_k = pso_fixed(ctx, c.qsa_idx_store_k_only_slots, "qsa_idx_store_k_only_slots");
        MetalBufferView kbufs[6] = {idx_k_raw_in, pos4d, idx_k_raw_cache, idx_pos_cache, slot_ids, kv_starts};
        ctx.dispatch_grid_pso(pso_store_k, 1, n_tokens, 1, tg, 1, 1, kbufs, 6, &p, sizeof(p), 6);
    }

    if (max_pool_work > 0) {
        ctx.memory_barrier();
        void* pso_pool = pso_fixed(ctx, c.qsa_idx_pool_blocks_slots, "qsa_idx_pool_blocks_slots");
        MetalBufferView pbufs[6] = {idx_k_raw_cache, idx_pos_cache, idx_k_norm_w, idx_k_pool_cache,
                                    slot_ids, kv_starts};
        ctx.dispatch_grid_pso(pso_pool, max_pool_work, n_tokens, 1, tg, 1, 1, pbufs, 6, &p, sizeof(p), 6);
    }

    if (any_sparse) {
        if (max_n_pool > 0) {
            ctx.memory_barrier();
            void* pso_sc = pso_fixed(ctx, c.qsa_idx_score_pools_slots, "qsa_idx_score_pools_slots");
            MetalBufferView scbufs[5] = {q_idx_scratch, idx_k_pool_cache, scores_scratch, slot_ids, kv_starts};
            ctx.dispatch_grid_pso(pso_sc, (max_n_pool + 31u) / 32u, n_tokens, 1, 32, 1, 1, scbufs, 5, &p, sizeof(p), 5);
        }
        ctx.memory_barrier();
        MetalBufferView selbufs[4] = {scores_scratch, sel_cells, sel_cnt, kv_starts};
        if (max_n_pool <= 2048u && (top_k / kpool) <= 512u) {
            void* pso_sel = pso_fixed(ctx, c.qsa_idx_select_cells_par_slots, "qsa_idx_select_cells_par_slots");
            ctx.dispatch_grid_pso(pso_sel, n_tokens, 1, 1, 256, 1, 1, selbufs, 4, &p, sizeof(p), 4);
        } else {
            void* pso_sel = pso_fixed(ctx, c.qsa_idx_select_cells_slots, "qsa_idx_select_cells_slots");
            ctx.dispatch_grid_pso(pso_sel, (n_tokens + 31u) / 32u, 1, 1, 32, 1, 1, selbufs, 4, &p, sizeof(p), 4);
        }
    }
}

void k_qsa_flash_attn_gate_slots(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& gate,
                                 const MetalBufferView& kv_k, const MetalBufferView& kv_v,
                                 const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                                 const MetalBufferView& out, const MetalBufferView& slot_ids, const MetalBufferView& kv_starts,
                                 uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
                                 uint32_t n_tokens, uint32_t n_sel_max, uint32_t sparse_min,
                                 float kq_scale, uint32_t kv_slot_stride, bool use_4sg) {
    auto& c = get_pso_cache(ctx);
    QSAAttnParams p{head_dim, n_head, n_head_kv, n_tokens, 0u, 0u, n_sel_max, 1u,
                    kq_scale, kv_slot_stride, sparse_min};
    MetalBufferView bufs[9] = {q, gate, kv_k, kv_v, sel_cells, sel_cnt, out, slot_ids, kv_starts};
    if (use_4sg) {
        void* pso = pso_fixed(ctx, c.qsa_flash_attn_gate_hd256_4sg_slots, "qsa_flash_attn_gate_hd256_4sg_slots");
        ctx.dispatch_grid_pso(pso, n_head, n_tokens, 1, 128, 1, 1, bufs, 9, &p, sizeof(p), 9);
    } else {
        void* pso = pso_fixed(ctx, c.qsa_flash_attn_gate_slots, "qsa_flash_attn_gate_slots");
        ctx.dispatch_grid_pso(pso, n_head, n_tokens, 1, 32, 1, 1, bufs, 9, &p, sizeof(p), 9);
    }
}

} // namespace nuomi
