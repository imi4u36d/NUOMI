#pragma once

#include "nuomi/gguf.h"
#include "nuomi/kernels.h"
#include "nuomi/kv_cache.h"
#include "nuomi/metal_context.h"
#include "nuomi/types.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nuomi {

struct Qwen4HParams {
    uint32_t n_vocab = 248320;
    uint32_t n_embd = 2048;
    uint32_t n_layer = 40;
    uint32_t n_layer_all = 40;
    uint32_t n_ctx_train = 1048576;
    uint32_t full_attention_interval = 4;

    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 256;
    float    rms_eps = 1e-6f;
    float    f_attn_scale = 0.0f;

    uint32_t rope_dim = 64;
    float    rope_freq_base = 10000000.0f;
    std::array<uint32_t, 4> rope_sections = {11, 11, 10, 0};

    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_exp = 512;
    uint32_t n_ff_shexp = 512;

    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_d_state = 128;
    uint32_t ssm_n_group = 16;
    uint32_t ssm_dt_rank = 32;
    uint32_t ssm_d_inner = 4096;

    uint32_t hc_mult = 4;
    uint32_t hc_low_rank = 256;

    uint32_t idx_n_head = 4;
    uint32_t idx_head_size = 128;
    uint32_t idx_top_k = 2048;
    uint32_t kpool = 4;

    // PLE / Engram
    int32_t  ple_layer = -1;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_conv_kernel = 4;
    int32_t  ple_eos_token_id = 248044;
    int32_t  ple_image_token_id = 248056;
    uint32_t ple_head_dim = 128;
    uint32_t ple_n_heads = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;
    std::vector<uint8_t>  is_recr_arr;

    // Sampling defaults
    float    default_temp = 1.0f;
    float    default_top_p = 0.95f;
    uint32_t default_top_k = 20;

    bool is_recr(uint32_t il) const {
        if (il < is_recr_arr.size()) return is_recr_arr[il] != 0;
        return (il < n_layer) && ((il + 1u) % full_attention_interval != 0u);
    }
    bool is_ple(uint32_t il) const {
        return ple_n_heads > 0 && static_cast<int32_t>(il) == ple_layer;
    }
    bool has_mtp() const {
        return n_layer_all > n_layer;
    }
    uint32_t ssm_conv_channels() const {
        return ssm_d_state * ssm_n_group * 2u + ssm_d_state * ssm_dt_rank;
    }
};

struct TensorRef {
    const GGUFTensorInfo* info = nullptr;
    MetalBufferView view{};
    // Optional converted F32 buffer for small 1D norms/biases that arrived as F16/BF16
    std::shared_ptr<MetalBuffer> f32_cache;

    bool valid() const { return info != nullptr; }
    GGMLType type() const { return info ? info->type : GGMLType::F32; }
    const MetalBufferView& f32_view() const { return f32_cache ? f32_cache_view_ : view; }
    MetalBufferView f32_cache_view_{};
};

struct Qwen4LayerWeights {
    // HC
    TensorRef hc_attn_norm, hc_attn_up, hc_attn_down_inject, hc_attn_down, hc_attn_inject;
    TensorRef hc_ffn_norm, hc_ffn_up, hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject;

    // QSA
    TensorRef wq, wk, wv, wo, attn_q_norm, attn_k_norm;
    TensorRef idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // GDN
    TensorRef wqkv_z, wqkv, wqkv_gate;
    TensorRef ssm_conv1d, ssm_dt, ssm_a;
    TensorRef ssm_beta_alpha, ssm_beta, ssm_alpha;
    TensorRef ssm_norm, ssm_out;

    // PLE
    TensorRef ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE + Shared expert
    TensorRef ffn_gate_inp, ffn_down_exps, ffn_gate_up_exps, ffn_gate_exps, ffn_up_exps;
    TensorRef ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // Dense FFN fallback (if n_expert == 0)
    TensorRef ffn_gate, ffn_up, ffn_down;

    // MTP nextn (only on il == n_layer)
    TensorRef nextn_eh_proj, nextn_enorm, nextn_hnorm;
    TensorRef nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;
};

struct SpeculativeStats {
    uint32_t total_steps = 0;
    uint32_t drafted_tokens = 0;
    uint32_t accepted_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ple_gather_ms = 0.0;
    double gpu_trunk_ms = 0.0;
    double prefill_gpu_ms = 0.0;
    double gpu_mtp_ms = 0.0;
};

class Qwen4ExpModel {
public:
    static std::unique_ptr<Qwen4ExpModel> load(MetalContext& ctx,
                                               const std::string& model_path,
                                               const std::string& ple_path = "",
                                               uint32_t max_ctx = 4096,
                                               uint32_t seq_slots = 1);

    const Qwen4HParams& hparams() const { return hp_; }
    const GGUFModelFiles& files() const { return *files_; }
    HybridKVCache& cache() { return *cache_; }
    const HybridKVCache& cache() const { return *cache_; }
    MetalContext& metal() { return *ctx_; }

    // GPU forward pass for trunk (returns logits for last token, or all tokens if all_logits=true)
    // Optional embd_override: [n_embd, n_tokens] F32 overrides token embedding (used for multimodal image embeddings)
    // Optional pos4d_override: [4, n_tokens] I32 (if empty, sequential 1D positions starting at cache().seq_len())
    void forward_gpu(const std::vector<int32_t>& tokens,
                     std::vector<float>& out_logits,
                     std::vector<float>* out_h_nextn = nullptr,
                     bool all_logits = false,
                     const float* embd_override = nullptr,
                     const std::vector<int32_t>* pos4d_override = nullptr);

    // Best-effort readahead of mmap'd model weights (skips huge random-access PLE tables).
    // Call from a background thread after load to hide the first-prefill page-in cost.
    void prefetch_weights();

    // Prefill one sequence directly into cache slot `slot` (chunkable; causal KV append).
    void prefill_slot(const std::vector<int32_t>& tokens, uint32_t slot);

    // Per-row argmax ids produced by the last forward_gpu_batch_decode(compute_argmax=true).
    const int32_t* batch_argmax_ids() const {
        return static_cast<const int32_t*>(buf_argmax_out_->cpu_ptr);
    }

    // Batched decode: tokens[i] is the next token for sequence slot slots[i]
    // (one token per slot, <= cache().n_slots()). Weight-heavy projections run as
    // one T<=8 matmul; QSA/GDN/PLE state updates run per slot with T=1 on that
    // slot's cache slice. No MTP / no verify checkpoints.
    // out_logits: [T, n_vocab] when requested.
    void forward_gpu_batch_decode(const std::vector<int32_t>& tokens,
                                  const std::vector<uint32_t>& slots,
                                  std::vector<float>* out_logits,
                                  bool compute_argmax = false);

    // GPU forward pass for MTP block (blk.40) using trunk's h_nextn
    void forward_mtp_gpu(int32_t token,
                         const std::vector<float>& h_nextn,
                         int32_t pos,
                         std::vector<float>& out_logits,
                         std::vector<float>& out_next_h);

    void forward_mtp_gpu_batch(const std::vector<int32_t>& tokens,
                               const float* h_nextn_all,
                               int32_t pos_start,
                               bool compute_logits,
                               std::vector<float>* out_next_h,
                               bool compute_argmax = false,
                               const MetalBufferView* h_nextn_gpu = nullptr);

    // Full FP32 CPU reference forward pass (trunk) for numerical verification
    void forward_cpu_ref(const std::vector<int32_t>& tokens,
                         std::vector<float>& out_logits,
                         std::vector<float>* out_h_nextn = nullptr,
                         bool all_logits = false,
                         const float* embd_override = nullptr,
                         const std::vector<int32_t>* pos4d_override = nullptr);

    // CPU reference MTP block
    void forward_mtp_cpu_ref(int32_t token,
                             const std::vector<float>& h_nextn,
                             int32_t pos,
                             std::vector<float>& out_logits,
                             std::vector<float>& out_next_h);

    // Greedy / sampled MTP speculative generation loop
    std::vector<int32_t> generate_speculative(
        const std::vector<int32_t>& prompt_tokens,
        uint32_t max_new_tokens,
        uint32_t draft_n,
        const std::function<int32_t(const float* logits, uint32_t vocab)>& sample_fn,
        const std::function<bool(int32_t tok)>& on_token,
        SpeculativeStats* stats = nullptr,
        bool greedy_gpu_argmax = false);

    // Compute PLE row indices for a batch of tokens given current cache history
    std::vector<int32_t> compute_ple_rows(const std::vector<int32_t>& tokens,
                                          uint32_t seq_len_before) const;
    std::vector<int32_t> compute_ple_rows_batch(const std::vector<int32_t>& tokens,
                                                const std::vector<uint32_t>& slots) const;

private:
    void parse_hparams();
    void bind_tensors();
    void ensure_work_buffers(uint32_t n_tokens);
    void ensure_logits_buffer(uint32_t logits_tokens);
    void ensure_argmax_buffers(uint32_t n_rows);
    void encode_mtp_gpu_step(const MetalBufferView& ids_view,
                             const MetalBufferView& pos4d_view,
                             const MetalBufferView& h_in_view,
                             uint32_t T,
                             uint32_t kv_start,
                             bool compute_logits,
                             bool compute_argmax,
                             const MetalBufferView& argmax_out_view,
                             bool concurrent);
    void forward_mtp_gpu_chain(const std::vector<int32_t>& sync_toks,
                               int32_t pos_start,
                               uint32_t n_drafts,
                               const MetalBufferView& h_nextn_gpu,
                               std::vector<int32_t>& out_draft_toks,
                               uint32_t& out_mtp_kv_after_sync);
    TensorRef bind_tensor(const std::string& name, bool required = true, bool ensure_f32 = false);
    void forward_gpu_core(const std::vector<int32_t>& tokens,
                          std::vector<float>* out_logits,
                          std::vector<float>* out_h_nextn,
                          bool all_logits,
                          const float* embd_override = nullptr,
                          const std::vector<int32_t>* pos4d_override = nullptr,
                          bool save_checkpoints = false,
                          bool compute_argmax = false,
                          uint32_t slot = 0);
    std::vector<int32_t> compute_ple_rows_slot(const std::vector<int32_t>& tokens, uint32_t slot) const;
    const float* logits_ptr() const { return static_cast<const float*>(buf_logits_->cpu_ptr); }
    const int32_t* argmax_id_ptr() const { return static_cast<const int32_t*>(buf_argmax_out_->cpu_ptr); }
    const float* h_nextn_ptr() const { return static_cast<const float*>(buf_res_hc_->cpu_ptr); }

    MetalContext* ctx_ = nullptr;
    std::shared_ptr<GGUFModelFiles> files_;
    std::vector<std::shared_ptr<MetalBuffer>> file_buffers_;
    Qwen4HParams hp_;

    TensorRef tok_embd_;
    TensorRef hc_head_norm_, hc_head_down_, hc_head_up_;
    TensorRef output_;
    TensorRef per_layer_tok_embd_, per_layer_tok_embd_s_;
    float ple_scale_ = 1.0f;

    std::vector<Qwen4LayerWeights> layers_;
    std::unique_ptr<HybridKVCache> cache_;

    // Reusable GPU scratch & activation buffers
    GPUScratch gemm_scratch_;
    uint32_t alloc_tokens_ = 0;
    uint32_t alloc_logits_tokens_ = 0;
    uint32_t alloc_argmax_rows_ = 0;
    std::shared_ptr<MetalBuffer> buf_ids_, buf_pos4d_, buf_ple_rows_, buf_ple_emb_, buf_ple_key_, buf_ple_val_;
    std::shared_ptr<MetalBuffer> buf_slot_ids_, buf_kv_starts_;
    std::shared_ptr<MetalBuffer> buf_ple_norm_k_, buf_ple_norm_q_, buf_ple_gated_, buf_ple_conv_in_;
    std::shared_ptr<MetalBuffer> buf_embd_, buf_res_hc_, buf_xn_, buf_lo_inj_, buf_lo_, buf_gate_, buf_inject_;
    std::shared_ptr<MetalBuffer> buf_mixed_, buf_block_out_;
    // GDN scratch
    std::shared_ptr<MetalBuffer> buf_qkvz_, buf_q_gdn_, buf_k_gdn_, buf_v_gdn_, buf_ba_, buf_beta_, buf_g_;
    std::shared_ptr<MetalBuffer> buf_gdn_out_, buf_gdn_norm_, buf_z_tmp_;
    // QSA scratch
    std::shared_ptr<MetalBuffer> buf_q_full_, buf_k_qsa_, buf_v_qsa_, buf_q_rope_, buf_qsa_gate_, buf_attn_out_;
    std::shared_ptr<MetalBuffer> buf_idx_q_raw_, buf_idx_k_raw_, buf_idx_q_prep_, buf_idx_scores_, buf_sel_cells_, buf_sel_cnt_;
    // MoE scratch
    std::shared_ptr<MetalBuffer> buf_router_logits_, buf_exp_ids_, buf_exp_weights_, buf_moe_uniq_;
    std::shared_ptr<MetalBuffer> buf_moe_slots_;
    std::shared_ptr<MetalBuffer> buf_moe_gate_, buf_moe_up_, buf_moe_act_, buf_moe_gate_up_;
    std::shared_ptr<MetalBuffer> buf_sh_gate_, buf_sh_up_, buf_sh_act_, buf_sh_out_, buf_sh_scalar_;
    // Output & MTP scratch
    std::shared_ptr<MetalBuffer> buf_logits_, buf_h_nextn_, buf_mtp_eh_, buf_mtp_enorm_, buf_mtp_hnorm_;
    std::shared_ptr<MetalBuffer> buf_argmax_v_, buf_argmax_i_, buf_argmax_out_;
    double last_ple_ms_ = 0.0;
    double last_gpu_ms_ = 0.0;
};

} // namespace nuomi
