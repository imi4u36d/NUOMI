#include "nuomi/kv_cache.h"
#include "nuomi/qwen4_model.h"

#include <cstring>

namespace nuomi {

std::unique_ptr<HybridKVCache> HybridKVCache::create(MetalContext& ctx,
                                                     const Qwen4HParams& hp,
                                                     uint32_t max_ctx,
                                                     uint32_t n_slots) {
    auto cache = std::make_unique<HybridKVCache>();
    cache->ctx_ = &ctx;
    cache->max_ctx_ = max_ctx;
    cache->n_slots_ = std::max<uint32_t>(1, n_slots);
    cache->seq_lens_.assign(cache->n_slots_, 0);
    cache->pos_offsets_.assign(cache->n_slots_, 0);
    cache->token_histories_.resize(cache->n_slots_);

    const uint32_t n_layers = hp.n_layer_all;
    const uint32_t S = cache->n_slots_;
    cache->qsa_.resize(n_layers);
    cache->gdn_.resize(n_layers);

    const uint32_t conv_dim = hp.ssm_conv_channels();
    const uint32_t n_pools  = std::max<uint32_t>(1, max_ctx / std::max<uint32_t>(1, hp.kpool));
    cache->conv_dim_ = conv_dim;
    cache->n_pools_ = n_pools;
    cache->conv_state_elems_ = (hp.ssm_conv_kernel - 1) * conv_dim;
    cache->ssm_state_elems_ = hp.ssm_d_state * hp.ssm_d_state * hp.ssm_dt_rank;

    for (uint32_t il = 0; il < n_layers; ++il) {
        if (hp.is_recr(il)) {
            size_t conv_bytes = static_cast<size_t>(cache->conv_state_elems_) * sizeof(float) * S;
            size_t ssm_bytes  = static_cast<size_t>(cache->ssm_state_elems_) * sizeof(float) * S;
            cache->gdn_[il].conv_state = ctx.alloc_shared(conv_bytes, true);
            cache->gdn_[il].ssm_state  = ctx.alloc_shared(ssm_bytes, true);
        } else {
            size_t kv_elems = static_cast<size_t>(max_ctx) * hp.n_head_kv * hp.head_dim;
            cache->qsa_[il].k = ctx.alloc_shared(kv_elems * sizeof(uint16_t) * S, true);
            cache->qsa_[il].v = ctx.alloc_shared(kv_elems * sizeof(uint16_t) * S, true);
            size_t idx_raw_elems  = static_cast<size_t>(max_ctx) * hp.idx_head_size;
            size_t idx_pos_elems  = static_cast<size_t>(max_ctx) * 4;
            size_t idx_pool_elems = static_cast<size_t>(n_pools) * hp.idx_head_size;
            cache->qsa_[il].idx_k_raw  = ctx.alloc_shared(idx_raw_elems * sizeof(float) * S, true);
            cache->qsa_[il].idx_pos    = ctx.alloc_shared(idx_pos_elems * sizeof(int32_t) * S, true);
            cache->qsa_[il].idx_k_pool = ctx.alloc_shared(idx_pool_elems * sizeof(float) * S, true);
        }
    }

    if (hp.ple_n_heads > 0) {
        size_t hist_len = static_cast<size_t>(hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
        size_t ple_elems = hist_len * hp.hc_mult * hp.n_embd;
        cache->ple_conv_elems_ = static_cast<uint32_t>(ple_elems);
        cache->ple_conv_ = ctx.alloc_shared(ple_elems * sizeof(float) * S, true);
    }

    return cache;
}

size_t HybridKVCache::qsa_kv_slot_offset(uint32_t il, uint32_t slot) const {
    const auto& q = qsa_[il];
    return static_cast<size_t>(slot) * ((q.k ? q.k->length : 0) / n_slots_);
}
size_t HybridKVCache::qsa_idx_raw_slot_offset(uint32_t il, uint32_t slot) const {
    const auto& q = qsa_[il];
    return static_cast<size_t>(slot) * ((q.idx_k_raw ? q.idx_k_raw->length : 0) / n_slots_);
}
size_t HybridKVCache::qsa_idx_pos_slot_offset(uint32_t il, uint32_t slot) const {
    const auto& q = qsa_[il];
    return static_cast<size_t>(slot) * ((q.idx_pos ? q.idx_pos->length : 0) / n_slots_);
}
size_t HybridKVCache::qsa_idx_pool_slot_offset(uint32_t il, uint32_t slot) const {
    const auto& q = qsa_[il];
    return static_cast<size_t>(slot) * ((q.idx_k_pool ? q.idx_k_pool->length : 0) / n_slots_);
}
size_t HybridKVCache::gdn_conv_slot_offset(uint32_t il, uint32_t slot) const {
    const auto& g = gdn_[il];
    return static_cast<size_t>(slot) * ((g.conv_state ? g.conv_state->length : 0) / n_slots_);
}
size_t HybridKVCache::gdn_ssm_slot_offset(uint32_t il, uint32_t slot) const {
    const auto& g = gdn_[il];
    return static_cast<size_t>(slot) * ((g.ssm_state ? g.ssm_state->length : 0) / n_slots_);
}
size_t HybridKVCache::ple_conv_slot_offset(uint32_t slot) const {
    return static_cast<size_t>(slot) * ((ple_conv_ ? ple_conv_->length : 0) / n_slots_);
}

void HybridKVCache::ensure_cpu_ref(const Qwen4HParams& hp) {
    if (!cpu_.kv_k.empty()) return;
    const uint32_t n_layers = hp.n_layer_all;
    cpu_.kv_k.resize(n_layers);
    cpu_.kv_v.resize(n_layers);
    cpu_.idx_k_raw.resize(n_layers);
    cpu_.idx_pos.resize(n_layers);
    cpu_.idx_k_pool.resize(n_layers);
    cpu_.gdn_conv.resize(n_layers);
    cpu_.gdn_ssm.resize(n_layers);

    const uint32_t conv_dim = hp.ssm_conv_channels();
    const uint32_t n_pools  = std::max<uint32_t>(1, max_ctx_ / std::max<uint32_t>(1, hp.kpool));

    for (uint32_t il = 0; il < n_layers; ++il) {
        if (hp.is_recr(il)) {
            size_t conv_elems = static_cast<size_t>(hp.ssm_conv_kernel - 1) * conv_dim;
            size_t ssm_elems  = static_cast<size_t>(hp.ssm_d_state) * hp.ssm_d_state * hp.ssm_dt_rank;
            cpu_.gdn_conv[il].assign(conv_elems, 0.0f);
            cpu_.gdn_ssm[il].assign(ssm_elems, 0.0f);
        } else {
            size_t kv_elems = static_cast<size_t>(max_ctx_) * hp.n_head_kv * hp.head_dim;
            cpu_.kv_k[il].assign(kv_elems, 0.0f);
            cpu_.kv_v[il].assign(kv_elems, 0.0f);
            cpu_.idx_k_raw[il].assign(static_cast<size_t>(max_ctx_) * hp.idx_head_size, 0.0f);
            cpu_.idx_pos[il].assign(static_cast<size_t>(max_ctx_) * 4, 0);
            cpu_.idx_k_pool[il].assign(static_cast<size_t>(n_pools) * hp.idx_head_size, 0.0f);
        }
    }

    if (hp.ple_n_heads > 0) {
        size_t hist_len = static_cast<size_t>(hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
        cpu_.ple_conv.assign(hist_len * hp.hc_mult * hp.n_embd, 0.0f);
    }
}

void HybridKVCache::reset() {
    pending_restore_blits_.clear();
    for (uint32_t s = 0; s < n_slots_; ++s) reset(s);
}

void HybridKVCache::reset(uint32_t slot) {
    if (slot >= n_slots_) return;
    seq_lens_[slot] = 0;
    pos_offsets_[slot] = 0;
    token_histories_[slot].clear();
    for (auto& g : gdn_) {
        if (g.conv_state) {
            std::memset(static_cast<uint8_t*>(g.conv_state->cpu_ptr) + gdn_conv_slot_offset(&g - gdn_.data(), slot),
                        0, conv_state_elems_ * sizeof(float));
        }
        if (g.ssm_state) {
            std::memset(static_cast<uint8_t*>(g.ssm_state->cpu_ptr) + gdn_ssm_slot_offset(&g - gdn_.data(), slot),
                        0, ssm_state_elems_ * sizeof(float));
        }
    }
    if (ple_conv_) {
        std::memset(static_cast<uint8_t*>(ple_conv_->cpu_ptr) + ple_conv_slot_offset(slot),
                    0, ple_conv_elems_ * sizeof(float));
    }
    if (slot == 0) {
        mtp_seq_len_ = 0;
        for (auto& v : cpu_.gdn_conv) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : cpu_.gdn_ssm)  std::fill(v.begin(), v.end(), 0.0f);
        if (!cpu_.ple_conv.empty()) std::fill(cpu_.ple_conv.begin(), cpu_.ple_conv.end(), 0.0f);
    }
}

void HybridKVCache::truncate(uint32_t new_seq_len) { truncate(0, new_seq_len); }

void HybridKVCache::truncate(uint32_t slot, uint32_t new_seq_len) {
    if (slot >= n_slots_) return;
    if (new_seq_len < seq_lens_[slot]) {
        seq_lens_[slot] = new_seq_len;
        auto& hist = token_histories_[slot];
        if (hist.size() > new_seq_len) hist.resize(new_seq_len);
    }
}

RecurrentSnapshot HybridKVCache::snapshot_recurrent() const {
    if (ctx_ && !pending_restore_blits_.empty()) {
        const_cast<HybridKVCache*>(this)->flush_pending_restore();
    }
    RecurrentSnapshot snap;
    snap.seq_len = seq_lens_[0];
    snap.token_history = token_histories_[0];
    snap.gdn_conv.resize(gdn_.size());
    snap.gdn_ssm.resize(gdn_.size());
    for (size_t i = 0; i < gdn_.size(); ++i) {
        if (gdn_[i].conv_state) {
            snap.gdn_conv[i].resize(gdn_[i].conv_state->length);
            std::memcpy(snap.gdn_conv[i].data(), gdn_[i].conv_state->cpu_ptr, gdn_[i].conv_state->length);
        }
        if (gdn_[i].ssm_state) {
            snap.gdn_ssm[i].resize(gdn_[i].ssm_state->length);
            std::memcpy(snap.gdn_ssm[i].data(), gdn_[i].ssm_state->cpu_ptr, gdn_[i].ssm_state->length);
        }
    }
    if (ple_conv_) {
        snap.ple_conv.resize(ple_conv_->length);
        std::memcpy(snap.ple_conv.data(), ple_conv_->cpu_ptr, ple_conv_->length);
    }
    return snap;
}

void HybridKVCache::restore_recurrent(const RecurrentSnapshot& snap) {
    pending_restore_blits_.clear();
    seq_lens_[0] = snap.seq_len;
    token_histories_[0] = snap.token_history;
    for (size_t i = 0; i < gdn_.size(); ++i) {
        if (gdn_[i].conv_state && !snap.gdn_conv[i].empty()) {
            std::memcpy(gdn_[i].conv_state->cpu_ptr, snap.gdn_conv[i].data(), gdn_[i].conv_state->length);
        }
        if (gdn_[i].ssm_state && !snap.gdn_ssm[i].empty()) {
            std::memcpy(gdn_[i].ssm_state->cpu_ptr, snap.gdn_ssm[i].data(), gdn_[i].ssm_state->length);
        }
    }
    if (ple_conv_ && !snap.ple_conv.empty()) {
        std::memcpy(ple_conv_->cpu_ptr, snap.ple_conv.data(), ple_conv_->length);
    }
}

void HybridKVCache::ensure_verify_checkpoints(MetalContext& ctx, const Qwen4HParams& hp) {
    if (!ple_conv_ckpt_ && ple_conv_) {
        ple_conv_ckpt_ = ctx.alloc_shared(ple_conv_->length * MAX_CKPT_SLOTS, false);
    }
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if (hp.is_recr(il)) {
            if (!gdn_[il].conv_ckpt && gdn_[il].conv_state) {
                gdn_[il].conv_ckpt = ctx.alloc_shared(gdn_[il].conv_state->length * MAX_CKPT_SLOTS, false);
            }
            if (!gdn_[il].ssm_ckpt && gdn_[il].ssm_state) {
                gdn_[il].ssm_ckpt = ctx.alloc_shared(gdn_[il].ssm_state->length * MAX_CKPT_SLOTS, false);
            }
        }
    }
}

void HybridKVCache::defer_verify_checkpoint_restore(uint32_t slot, uint32_t new_seq_len) {
    if (slot >= MAX_CKPT_SLOTS) {
        throw std::runtime_error("Verify checkpoint slot out of range");
    }
    truncate(new_seq_len);
    pending_restore_blits_.clear();
    pending_restore_blits_.reserve(gdn_.size() * 2 + 1);
    for (auto& g : gdn_) {
        if (g.conv_state && g.conv_ckpt) {
            size_t len = g.conv_state->length;
            pending_restore_blits_.push_back({{g.conv_ckpt.get(), slot * len}, {g.conv_state.get(), 0}, len});
        }
        if (g.ssm_state && g.ssm_ckpt) {
            size_t len = g.ssm_state->length;
            pending_restore_blits_.push_back({{g.ssm_ckpt.get(), slot * len}, {g.ssm_state.get(), 0}, len});
        }
    }
    if (ple_conv_ && ple_conv_ckpt_) {
        size_t len = ple_conv_->length;
        pending_restore_blits_.push_back({{ple_conv_ckpt_.get(), slot * len}, {ple_conv_.get(), 0}, len});
    }
}

std::vector<BlitCopy> HybridKVCache::take_pending_restore_blits() {
    std::vector<BlitCopy> out;
    out.swap(pending_restore_blits_);
    return out;
}

void HybridKVCache::flush_pending_restore() {
    if (ctx_ && !pending_restore_blits_.empty()) {
        ctx_->blit_copies(pending_restore_blits_);
        pending_restore_blits_.clear();
    }
}

void HybridKVCache::restore_verify_checkpoint(uint32_t slot, uint32_t new_seq_len) {
    defer_verify_checkpoint_restore(slot, new_seq_len);
    flush_pending_restore();
}

} // namespace nuomi
