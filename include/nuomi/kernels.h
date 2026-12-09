#pragma once

#include "nuomi/metal_context.h"
#include "nuomi/types.h"

#include <cstdint>

namespace nuomi {

struct GPUScratch {
    std::shared_ptr<MetalBuffer> x_f16;
    std::shared_ptr<MetalBuffer> w_f16;

    void ensure(MetalContext& ctx, size_t x_f16_bytes, size_t w_f16_bytes);
};

// Maps GGMLType -> lowercase kernel suffix ("f32", "q4_k", "iq3_xxs", etc.)
const char* ggml_type_kernel_suffix(GGMLType t);

// Dequantizes W[N, K] of type `t` -> half dst[N, K]
void k_dequant_f16(MetalContext& ctx, GGMLType t,
                   const MetalBufferView& W, const MetalBufferView& dst_f16,
                   uint32_t N, uint32_t K);

// Linear matmul: Y[M, N] (F32) = X[M, K] (F32) @ W[N, K]^T (quantized type `t`)
// Automatically uses bandwidth-saturated GEMV for M <= 7, and M5 Neural Accelerator MPP matmul2d for M >= 8.
void k_matmul(MetalContext& ctx, GPUScratch& scratch, GGMLType t,
              const MetalBufferView& X, const MetalBufferView& W, const MetalBufferView& Y,
              uint32_t M, uint32_t N, uint32_t K, bool force_gemv = false);

// Direct MPP matmul2d F16 x F16 -> F32
void k_mpp_gemm_nt(MetalContext& ctx,
                   const MetalBufferView& A_f16, const MetalBufferView& B_f16, const MetalBufferView& C_f32,
                   uint32_t M, uint32_t N, uint32_t K);

void k_mpp_gemm_nn(MetalContext& ctx,
                   const MetalBufferView& A_f16, const MetalBufferView& B_f16, const MetalBufferView& C_f32,
                   uint32_t M, uint32_t N, uint32_t K);

// Fused linear + SwiGLU for shared expert (M < 8, K % 256 == 0)
void k_gemv_gate_up_swiglu(MetalContext& ctx, GGMLType t,
                           const MetalBufferView& X, const MetalBufferView& W_gate,
                           const MetalBufferView& W_up, const MetalBufferView& Y_act,
                           uint32_t M, uint32_t N, uint32_t K);

// Fused HC down_inject projection + 1/hc scaling + SiLU(lo) + inject split (K % 256 == 0)
void k_hc_down_inject_silu(MetalContext& ctx, GGMLType t,
                           const MetalBufferView& X, const MetalBufferView& W,
                           const MetalBufferView& lo_out, const MetalBufferView& inject_out,
                           uint32_t M, uint32_t K, uint32_t hc, uint32_t hc_lr, bool has_inject);

// Fused HC up projection + sigmoid + pre-gated mean across hc streams (hc_lr % 256 == 0)
void k_hc_up_pre_gated_mean(MetalContext& ctx, GGMLType t,
                            const MetalBufferView& lo, const MetalBufferView& W_up,
                            const MetalBufferView& xn, const MetalBufferView& mixed,
                            uint32_t M, uint32_t n_embd, uint32_t hc, uint32_t hc_lr);

// MoE Top-K expert matmul: Y[M, top_k, N] = W_exps[exp_ids[m, k]] @ X
void k_moe_expert_gemv(MetalContext& ctx, GGMLType t,
                       const MetalBufferView& X, const MetalBufferView& W_exps,
                       const MetalBufferView& exp_ids, const MetalBufferView& Y,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                       uint32_t expert_stride_bytes, bool x_per_k);

// Fused MoE gate+up+SwiGLU: Y_act[M, top_k, N] = silu(W_gate[eid] @ X) * (W_up[eid] @ X)
void k_moe_gate_up_swiglu(MetalContext& ctx, GGMLType t,
                          const MetalBufferView& X, const MetalBufferView& W_gate,
                          const MetalBufferView& W_up, const MetalBufferView& exp_ids,
                          const MetalBufferView& Y_act,
                          uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                          uint32_t expert_stride_bytes);

// MoE weighted down projection: Y[M, N] = sum_k w[m, k] * (W_down[exp_ids[m, k]] @ X[m, k])
void k_moe_down_weighted(MetalContext& ctx, GGMLType t,
                         const MetalBufferView& X, const MetalBufferView& W_down,
                         const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                         const MetalBufferView& Y,
                         uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                         uint32_t expert_stride_bytes);

// GPU Expert-Deduplicated Batched MoE (M = 2..4, top_k <= 16, K % 256 == 0)
void k_moe_router_topk_grouped(MetalContext& ctx, const MetalBufferView& logits,
                               const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                               const MetalBufferView& uniq_meta,
                               uint32_t n_expert, uint32_t top_k, uint32_t n_tokens);
void k_moe_gate_up_swiglu_grouped(MetalContext& ctx, GGMLType t,
                                  const MetalBufferView& X, const MetalBufferView& W_gate,
                                  const MetalBufferView& W_up, const MetalBufferView& uniq_meta,
                                  const MetalBufferView& Y_act,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                                  uint32_t expert_stride_bytes);
void k_moe_down_grouped(MetalContext& ctx, GGMLType t,
                        const MetalBufferView& X, const MetalBufferView& W_down,
                        const MetalBufferView& exp_weights, const MetalBufferView& uniq_meta,
                        const MetalBufferView& Y,
                        uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                        uint32_t expert_stride_bytes);

// Large-T (prefill) expert-major MoE. Builds an expert -> (token, slot) list on GPU,
// then reuses each expert weight block across all tokens that selected it.
void k_moe_build_expert_groups(MetalContext& ctx, const MetalBufferView& exp_ids,
                               const MetalBufferView& meta,
                               uint32_t n_expert, uint32_t top_k, uint32_t n_tokens);
void k_moe_gate_up_swiglu_grouped_x(MetalContext& ctx, GGMLType t,
                                    const MetalBufferView& X, const MetalBufferView& W_gate,
                                    const MetalBufferView& W_up, const MetalBufferView& meta,
                                    const MetalBufferView& Y_act,
                                    uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                                    uint32_t n_expert, uint32_t expert_stride_bytes);
// Writes per-slot down projections to slots[(token*top_k + slot), N]; reduce with
// k_moe_slots_reduce_weighted to produce Y[token, N].
void k_moe_down_slots_grouped_x(MetalContext& ctx, GGMLType t,
                                const MetalBufferView& X, const MetalBufferView& W_down,
                                const MetalBufferView& meta, const MetalBufferView& slots,
                                uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                                uint32_t expert_stride_bytes);
void k_moe_slots_reduce_weighted(MetalContext& ctx,
                                 const MetalBufferView& slots, const MetalBufferView& exp_weights,
                                 const MetalBufferView& Y,
                                 uint32_t n_embd, uint32_t top_k, uint32_t n_tokens);

// Embedding gather
void k_gather_embd(MetalContext& ctx, GGMLType t,
                   const MetalBufferView& table, const MetalBufferView& ids_i32,
                   const MetalBufferView& dst_f32, uint32_t dim, uint32_t n_tokens, float scale = 1.0f);

// Basic ops
void k_rmsnorm(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w,
               const MetalBufferView& dst, uint32_t dim, uint32_t n_rows, float eps, bool w_is_bf16 = false);
void k_layernorm(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w,
                 const MetalBufferView& b, const MetalBufferView& dst, uint32_t dim, uint32_t n_rows, float eps);
void k_add(MetalContext& ctx, const MetalBufferView& a, const MetalBufferView& b,
           const MetalBufferView& dst, uint32_t count);
void k_split_2(MetalContext& ctx, const MetalBufferView& src, const MetalBufferView& dst0,
               const MetalBufferView& dst1, uint32_t d0, uint32_t d1, uint32_t n_rows);
void k_build_mtp_eh_input(MetalContext& ctx, const MetalBufferView& e_norm, const MetalBufferView& h_norm,
                          const MetalBufferView& eh_out, uint32_t n_embd, uint32_t hc, uint32_t n_tokens = 1);
void k_add_bias(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& bias,
                uint32_t dim, uint32_t n_rows);
void k_silu_mul(MetalContext& ctx, const MetalBufferView& gate, const MetalBufferView& up,
                const MetalBufferView& dst, uint32_t count);
void k_gelu(MetalContext& ctx, const MetalBufferView& x, uint32_t count);
void k_add_gated_shared(MetalContext& ctx, const MetalBufferView& out, const MetalBufferView& sh_out,
                        const MetalBufferView& sh_gate, uint32_t n_embd, uint32_t n_tokens);

// Hyper-Connections
void k_hc_init(MetalContext& ctx, const MetalBufferView& embd, const MetalBufferView& res_hc,
               uint32_t n_embd, uint32_t hc, uint32_t n_tokens);
void k_hc_grouped_rmsnorm(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w_norm,
                          const MetalBufferView& xn, uint32_t n_embd, uint32_t hc, uint32_t n_tokens, float eps);
void k_hc_split_down_inject_silu(MetalContext& ctx, const MetalBufferView& lo_inject,
                                 const MetalBufferView& lo_out, const MetalBufferView& inject_out,
                                 uint32_t hc, uint32_t hc_lr, uint32_t n_tokens);
void k_hc_scale_silu(MetalContext& ctx, const MetalBufferView& lo_in, const MetalBufferView& lo_out,
                     uint32_t hc, uint32_t hc_lr, uint32_t n_tokens);
void k_hc_pre_gated_mean(MetalContext& ctx, const MetalBufferView& xn, const MetalBufferView& gate,
                         const MetalBufferView& mixed, uint32_t n_embd, uint32_t hc, uint32_t n_tokens);
void k_hc_post_combine(MetalContext& ctx, const MetalBufferView& residual, const MetalBufferView& block_out,
                       const MetalBufferView& inject, const MetalBufferView& dst,
                       uint32_t n_embd, uint32_t hc, uint32_t n_tokens);
void k_hc_post_combine_fused(MetalContext& ctx, const MetalBufferView& res_hc, const MetalBufferView& block_out,
                             const MetalBufferView& inject,
                             const MetalBufferView* sh_out, const MetalBufferView* sh_scalar,
                             const MetalBufferView* w_norm, const MetalBufferView* xn_out,
                             uint32_t n_embd, uint32_t hc, uint32_t n_tokens, float eps);

// PLE / Engram
void k_ple_signed_sqrt_gate(MetalContext& ctx, const MetalBufferView& key, const MetalBufferView& query,
                            const MetalBufferView& value, const MetalBufferView& gated,
                            uint32_t n_embd, uint32_t hc, uint32_t n_tokens);
void k_ple_dilated_conv1d_silu_add(MetalContext& ctx, const MetalBufferView& normalized, const MetalBufferView& gated,
                                   const MetalBufferView& w, const MetalBufferView& conv_hist, const MetalBufferView& hidden,
                                   uint32_t n_embd, uint32_t hc, uint32_t n_tokens,
                                   uint32_t kern, uint32_t dil, bool w_is_bf16,
                                   const MetalBufferView* conv_ckpt = nullptr, bool save_ckpt = false);

// Gated DeltaNet
void k_gdn_conv1d_silu_l2norm(MetalContext& ctx, const MetalBufferView& qkv_in, const MetalBufferView& conv_w,
                              const MetalBufferView& conv_state, const MetalBufferView& q_out,
                              const MetalBufferView& k_out, const MetalBufferView& v_out,
                              uint32_t conv_dim, uint32_t n_tokens, uint32_t d_conv,
                              uint32_t head_k_dim, uint32_t num_k_heads, uint32_t head_v_dim, uint32_t num_v_heads,
                              float eps, const MetalBufferView* conv_ckpt = nullptr, bool save_ckpt = false,
                              uint32_t qkv_stride = 0);
void k_gdn_conv1d_silu_l2norm_fused(MetalContext& ctx, const MetalBufferView& qkv_in, const MetalBufferView& conv_w,
                                    const MetalBufferView& conv_state, const MetalBufferView& q_out,
                                    const MetalBufferView& k_out, const MetalBufferView& v_out,
                                    uint32_t conv_dim, uint32_t n_tokens, uint32_t d_conv,
                                    uint32_t head_k_dim, uint32_t num_k_heads, uint32_t head_v_dim, uint32_t num_v_heads,
                                    float eps, const MetalBufferView* conv_ckpt = nullptr, bool save_ckpt = false,
                                    uint32_t qkv_stride = 0);
void k_gdn_gates(MetalContext& ctx, const MetalBufferView& ba, const MetalBufferView& dt_bias,
                 const MetalBufferView& ssm_a, const MetalBufferView& beta_out, const MetalBufferView& g_out,
                 uint32_t num_v_heads, uint32_t n_tokens);
void k_gdn_recurrent_step(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                          const MetalBufferView& v, const MetalBufferView& g, const MetalBufferView& beta,
                          const MetalBufferView& state, const MetalBufferView& out,
                          uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens,
                          const MetalBufferView* state_ckpt = nullptr, bool save_ckpt = false);
void k_gdn_recurrent_step_fused(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                                const MetalBufferView& v, const MetalBufferView& ba,
                                const MetalBufferView& dt_bias, const MetalBufferView& ssm_a,
                                const MetalBufferView& ssm_norm, const MetalBufferView& z,
                                const MetalBufferView& state, const MetalBufferView& out_norm,
                                uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens, float eps,
                                const MetalBufferView* state_ckpt = nullptr, bool save_ckpt = false,
                                uint32_t z_stride = 0, uint32_t z_offset = 0);
void k_gdn_norm_sigmoid_gate(MetalContext& ctx, const MetalBufferView& x, const MetalBufferView& w,
                             const MetalBufferView& z, const MetalBufferView& dst,
                             uint32_t head_dim, uint32_t num_heads, uint32_t n_tokens, float eps);

// Qwen Sparse Attention (QSA)
void k_qsa_prepare_qkv_rope(MetalContext& ctx, const MetalBufferView& q_full, const MetalBufferView& k_raw,
                            const MetalBufferView& v_raw, const MetalBufferView& q_norm_w, const MetalBufferView& k_norm_w,
                            const MetalBufferView& pos4d, const MetalBufferView& q_out, const MetalBufferView& gate_out,
                            const MetalBufferView& kv_k_cache, const MetalBufferView& kv_v_cache,
                            uint32_t n_embd_head, uint32_t n_head, uint32_t n_head_kv,
                            uint32_t n_tokens, uint32_t kv_start, uint32_t max_ctx,
                            uint32_t rope_dim, uint32_t sec0, uint32_t sec1, uint32_t sec2,
                            float freq_base, float eps);
void k_qsa_indexer_and_select(MetalContext& ctx, const MetalBufferView& idx_k_raw_in, const MetalBufferView& idx_q_in,
                              const MetalBufferView& idx_q_norm_w, const MetalBufferView& idx_k_norm_w,
                              const MetalBufferView& pos4d, const MetalBufferView& idx_k_raw_cache,
                              const MetalBufferView& idx_pos_cache, const MetalBufferView& idx_k_pool_cache,
                              const MetalBufferView& q_idx_scratch, const MetalBufferView& scores_scratch,
                              const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                              uint32_t idx_dim, uint32_t n_idx_heads, uint32_t n_tokens,
                              uint32_t kv_start, uint32_t kpool, uint32_t top_k, uint32_t n_sel_max,
                              uint32_t rope_dim, uint32_t sec0, uint32_t sec1, uint32_t sec2,
                              float freq_base, float eps, bool run_select);
void k_qsa_flash_attn_gate(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& gate,
                           const MetalBufferView& kv_k, const MetalBufferView& kv_v,
                           const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                           const MetalBufferView& out,
                           uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
                           uint32_t n_tokens, uint32_t kv_start, uint32_t n_kv,
                           uint32_t n_sel_max, bool use_sparse, float kq_scale);

// ---- Batched-decode (multi-slot) variants ----
// Token t belongs to slot slot_ids[t] and is appended at position kv_starts[t];
// per-slot state buffers use a uniform element stride (slot * stride).
void k_ple_dilated_conv1d_silu_add_slots(MetalContext& ctx, const MetalBufferView& normalized, const MetalBufferView& gated,
                                         const MetalBufferView& w, const MetalBufferView& conv_hist, const MetalBufferView& hidden,
                                         const MetalBufferView& slot_ids,
                                         uint32_t n_embd, uint32_t hc, uint32_t n_tokens,
                                         uint32_t kern, uint32_t dil, bool w_is_bf16, uint32_t hist_slot_stride);

void k_gdn_conv1d_silu_l2norm_fused_slots(MetalContext& ctx, const MetalBufferView& qkv_in, const MetalBufferView& conv_w,
                                          const MetalBufferView& conv_state, const MetalBufferView& q_out,
                                          const MetalBufferView& k_out, const MetalBufferView& v_out,
                                          const MetalBufferView& slot_ids,
                                          uint32_t conv_dim, uint32_t n_tokens, uint32_t d_conv,
                                          uint32_t head_k_dim, uint32_t num_k_heads, uint32_t head_v_dim, uint32_t num_v_heads,
                                          float eps, uint32_t qkv_stride, uint32_t state_slot_stride);

void k_gdn_recurrent_step_fused_slots(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                                      const MetalBufferView& v, const MetalBufferView& ba,
                                      const MetalBufferView& dt_bias, const MetalBufferView& ssm_a,
                                      const MetalBufferView& ssm_norm, const MetalBufferView& z,
                                      const MetalBufferView& state, const MetalBufferView& out_norm,
                                      const MetalBufferView& slot_ids,
                                      uint32_t S_v, uint32_t H_k, uint32_t H_v, uint32_t n_tokens, float eps,
                                      uint32_t z_stride, uint32_t z_offset, uint32_t state_slot_stride);

void k_qsa_prepare_qkv_rope_slots(MetalContext& ctx, const MetalBufferView& q_full, const MetalBufferView& k_raw,
                                  const MetalBufferView& v_raw, const MetalBufferView& q_norm_w, const MetalBufferView& k_norm_w,
                                  const MetalBufferView& pos4d, const MetalBufferView& q_out, const MetalBufferView& gate_out,
                                  const MetalBufferView& kv_k_cache, const MetalBufferView& kv_v_cache,
                                  const MetalBufferView& slot_ids, const MetalBufferView& kv_starts,
                                  uint32_t n_embd_head, uint32_t n_head, uint32_t n_head_kv,
                                  uint32_t n_tokens, uint32_t max_ctx,
                                  uint32_t rope_dim, uint32_t sec0, uint32_t sec1, uint32_t sec2,
                                  float freq_base, float eps, uint32_t kv_slot_stride);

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
                                    uint32_t score_stride);

void k_qsa_flash_attn_gate_slots(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& gate,
                                 const MetalBufferView& kv_k, const MetalBufferView& kv_v,
                                 const MetalBufferView& sel_cells, const MetalBufferView& sel_cnt,
                                 const MetalBufferView& out, const MetalBufferView& slot_ids, const MetalBufferView& kv_starts,
                                 uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
                                 uint32_t n_tokens, uint32_t n_sel_max, uint32_t sparse_min,
                                 float kq_scale, uint32_t kv_slot_stride, bool use_4sg);

// MoE Router
void k_moe_router_topk(MetalContext& ctx, const MetalBufferView& logits,
                       const MetalBufferView& exp_ids, const MetalBufferView& exp_weights,
                       uint32_t n_expert, uint32_t top_k, uint32_t n_tokens);

// 2-stage GPU argmax across rows of logits [vocab_size, n_rows] -> int32 out_ids[n_rows]
void k_argmax_rows(MetalContext& ctx, const MetalBufferView& logits,
                   const MetalBufferView& partial_v, const MetalBufferView& partial_i,
                   const MetalBufferView& out_ids, uint32_t vocab_size, uint32_t n_rows);

// Vision
void k_vision_rope_2d(MetalContext& ctx, const MetalBufferView& qkv, const MetalBufferView& pos4d,
                      const MetalBufferView& q_out, const MetalBufferView& k_out, const MetalBufferView& v_out,
                      uint32_t d_head, uint32_t n_head, uint32_t n_pos,
                      uint32_t sec0, uint32_t sec1, uint32_t sec2, uint32_t sec3, float freq_base);
void k_vision_attn(MetalContext& ctx, const MetalBufferView& q, const MetalBufferView& k,
                   const MetalBufferView& v, const MetalBufferView& out,
                   uint32_t d_head, uint32_t n_head, uint32_t n_pos, float scale);

} // namespace nuomi
