#pragma once

#include "nuomi/metal_context.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace nuomi {

struct Qwen4HParams;

struct QSALayerCache {
    std::shared_ptr<MetalBuffer> k;         // FP16 [head_dim, n_head_kv, max_ctx]
    std::shared_ptr<MetalBuffer> v;         // FP16 [head_dim, n_head_kv, max_ctx]
    std::shared_ptr<MetalBuffer> idx_k_raw; // F32  [idx_dim, max_ctx]
    std::shared_ptr<MetalBuffer> idx_pos;   // I32  [4, max_ctx]
    std::shared_ptr<MetalBuffer> idx_k_pool;// F32  [idx_dim, max_ctx / kpool]
};

struct GDNLayerCache {
    std::shared_ptr<MetalBuffer> conv_state; // F32 [d_conv - 1, conv_dim]
    std::shared_ptr<MetalBuffer> ssm_state;  // F32 [d_state, d_state, n_v_heads]
    std::shared_ptr<MetalBuffer> conv_ckpt;  // F32 [MAX_CKPT_SLOTS, d_conv - 1, conv_dim]
    std::shared_ptr<MetalBuffer> ssm_ckpt;   // F32 [MAX_CKPT_SLOTS, d_state, d_state, n_v_heads]
};

struct RecurrentSnapshot {
    uint32_t seq_len = 0;
    std::vector<int32_t> token_history;
    std::vector<std::vector<uint8_t>> gdn_conv;
    std::vector<std::vector<uint8_t>> gdn_ssm;
    std::vector<uint8_t> ple_conv;
};

class HybridKVCache {
public:
    static std::unique_ptr<HybridKVCache> create(MetalContext& ctx,
                                                 const Qwen4HParams& hp,
                                                 uint32_t max_ctx);

    void reset();
    void truncate(uint32_t new_seq_len);

    // MTP rollback support (host-side snapshot + zero-replay GPU verify checkpoints)
    static constexpr uint32_t MAX_CKPT_SLOTS = 8;
    RecurrentSnapshot snapshot_recurrent() const;
    void restore_recurrent(const RecurrentSnapshot& snap);
    void ensure_verify_checkpoints(MetalContext& ctx, const Qwen4HParams& hp);
    void restore_verify_checkpoint(uint32_t slot, uint32_t new_seq_len);
    void defer_verify_checkpoint_restore(uint32_t slot, uint32_t new_seq_len);
    std::vector<BlitCopy> take_pending_restore_blits();
    void flush_pending_restore();

    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t seq_len() const { return seq_len_; }
    void set_seq_len(uint32_t n) { seq_len_ = n; }

    // For MTP blk.40 its own QSA cache tracks trunk_len + mtp_step
    uint32_t mtp_seq_len() const { return mtp_seq_len_; }
    void set_mtp_seq_len(uint32_t n) { mtp_seq_len_ = n; }

    int32_t pos_offset() const { return pos_offset_; }
    void set_pos_offset(int32_t off) { pos_offset_ = off; }

    std::vector<int32_t>& token_history() { return token_history_; }
    const std::vector<int32_t>& token_history() const { return token_history_; }

    QSALayerCache& qsa_layer(uint32_t il) { return qsa_[il]; }
    const QSALayerCache& qsa_layer(uint32_t il) const { return qsa_[il]; }
    GDNLayerCache& gdn_layer(uint32_t il) { return gdn_[il]; }
    const GDNLayerCache& gdn_layer(uint32_t il) const { return gdn_[il]; }
    const std::shared_ptr<MetalBuffer>& ple_conv_state() const { return ple_conv_; }
    const std::shared_ptr<MetalBuffer>& ple_conv_ckpt() const { return ple_conv_ckpt_; }

    // CPU reference shadow states for exact CPU verification tests
    struct CPUState {
        std::vector<std::vector<float>> kv_k; // per layer (if QSA) [max_ctx * n_head_kv * head_dim]
        std::vector<std::vector<float>> kv_v;
        std::vector<std::vector<float>> idx_k_raw;
        std::vector<std::vector<int32_t>> idx_pos;
        std::vector<std::vector<float>> idx_k_pool;
        std::vector<std::vector<float>> gdn_conv;
        std::vector<std::vector<float>> gdn_ssm;
        std::vector<float> ple_conv;
    };
    CPUState& cpu() { return cpu_; }
    void ensure_cpu_ref(const Qwen4HParams& hp);

private:
    MetalContext* ctx_ = nullptr;
    uint32_t max_ctx_ = 0;
    uint32_t seq_len_ = 0;
    uint32_t mtp_seq_len_ = 0;
    int32_t pos_offset_ = 0;
    std::vector<int32_t> token_history_;
    std::vector<QSALayerCache> qsa_;
    std::vector<GDNLayerCache> gdn_;
    std::shared_ptr<MetalBuffer> ple_conv_;
    std::shared_ptr<MetalBuffer> ple_conv_ckpt_;
    std::vector<BlitCopy> pending_restore_blits_;
    CPUState cpu_;
};

} // namespace nuomi
