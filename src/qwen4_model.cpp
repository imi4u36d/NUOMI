#include "nuomi/qwen4_model.h"
#include "nuomi/quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <unordered_map>
#include <unistd.h>

namespace nuomi {

namespace {

// NUOMI_SERIAL=1: encode decode batches on a serial MTLComputeCommandEncoder.
// Explicit buffer barriers then become no-ops and ordering is implicit, which is
// much cheaper for the long dependent per-layer chains (the kernels stay fused as
// before; only the encoder type changes).
bool use_serial_encoder() {
    static const bool serial = (std::getenv("NUOMI_SERIAL") != nullptr);
    return serial;
}

// Small-M decode MoE: group the step's 5..7 rows by expert and run the
// threadgroup-accumulating grouped GEMM (one weight read per expert), where
// the per-(token, slot) GEMV path reads every selected expert separately.
// Off by default: the current grouped-GEMM kernel stages each expert's token
// rows once per 8-output-row threadgroup, which costs more than it saves at
// these widths (measured 150 vs 221 tok/s at T=6 on M5 Max); a revision of the
// kernel before it was reworked measured 288 vs 262. NUOMI_MOE_MM_DECODE=1
// enables it.
inline bool moe_mm_decode_enabled() {
    const char* e = std::getenv("NUOMI_MOE_MM_DECODE");
    static const bool on = (e && std::strcmp(e, "1") == 0);
    return on;
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
}

void cpu_matmul(const TensorRef& W, const float* X, float* Y, uint32_t M, uint32_t N, uint32_t K) {
    const size_t rbytes = ggml_row_size(W.info->type, K);
    std::vector<float> row_w(K);
    for (uint32_t n = 0; n < N; ++n) {
        dequantize_row(W.info->type, W.info->ptr + static_cast<size_t>(n) * rbytes, row_w.data(), K);
        for (uint32_t m = 0; m < M; ++m) {
            const float* xm = X + static_cast<size_t>(m) * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(row_w[k]) * static_cast<double>(xm[k]);
            Y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

void cpu_rmsnorm(const float* x, const float* w, float* dst, uint32_t dim, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) dst[i] = x[i] * inv * w[i];
}

void cpu_imrope(float* vec, uint32_t rope_dim, const std::array<uint32_t, 4>& sec,
                float freq_base, int32_t pt, int32_t ph, int32_t pw) {
    uint32_t half_r = rope_dim / 2;
    uint32_t sect_dims = sec[0] + sec[1] + sec[2];
    for (uint32_t i = 0; i < half_r; ++i) {
        uint32_t sector = sect_dims ? (i % sect_dims) : 0;
        float pos = static_cast<float>(pt);
        if ((sector % 3) == 1 && sector < 3 * sec[1]) pos = static_cast<float>(ph);
        else if ((sector % 3) == 2 && sector < 3 * sec[2]) pos = static_cast<float>(pw);
        float freq = std::pow(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        float ang = pos * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float x0 = vec[i], x1 = vec[i + half_r];
        vec[i]          = x0 * c - x1 * s;
        vec[i + half_r] = x0 * s + x1 * c;
    }
}

std::vector<float> tensor_to_f32_vec(const TensorRef& tr) {
    int64_t ne = tr.info->ne[0] * tr.info->ne[1] * tr.info->ne[2] * tr.info->ne[3];
    std::vector<float> out(static_cast<size_t>(ne));
    if (tr.info->type == GGMLType::F32) {
        std::memcpy(out.data(), tr.info->ptr, static_cast<size_t>(ne) * sizeof(float));
    } else {
        int64_t n_rows = tr.info->ne[1] * tr.info->ne[2] * tr.info->ne[3];
        int64_t row_len = tr.info->ne[0];
        size_t rbytes = ggml_row_size(tr.info->type, row_len);
        for (int64_t r = 0; r < n_rows; ++r) {
            dequantize_row(tr.info->type, tr.info->ptr + static_cast<size_t>(r) * rbytes,
                           out.data() + static_cast<size_t>(r) * row_len, row_len);
        }
    }
    return out;
}

// Immutable GGUF files + zero-copy Metal buffers are shared by every model
// instance (inference slot). Without this, N slots would duplicate the 16.6 GB
// no-copy MTLBuffer allocation N times and blow past the Metal working set.
struct SharedModelFiles {
    std::shared_ptr<GGUFModelFiles> files;
    std::vector<std::shared_ptr<MetalBuffer>> buffers;
};

std::mutex g_model_files_mu;
std::unordered_map<std::string, std::shared_ptr<SharedModelFiles>> g_model_files;

} // namespace

std::unique_ptr<Qwen4ExpModel> Qwen4ExpModel::load(MetalContext& ctx,
                                                   const std::string& model_path,
                                                   const std::string& ple_path,
                                                   uint32_t max_ctx,
                                                   uint32_t seq_slots) {
    auto m = std::make_unique<Qwen4ExpModel>();
    m->ctx_ = &ctx;

    const std::string shared_key = model_path + "\x1f" + ple_path;
    std::shared_ptr<SharedModelFiles> sf;
    {
        std::lock_guard<std::mutex> lk(g_model_files_mu);
        auto& slot = g_model_files[shared_key];
        if (!slot) {
            slot = std::make_shared<SharedModelFiles>();
            slot->files = std::shared_ptr<GGUFModelFiles>(GGUFModelFiles::open(model_path, ple_path));
            // Zero-copy UMA wrap every GGUF mmap file into one MTLBuffer,
            // skipping pure-PLE / >24 GB shards which are gathered on CPU directly from mmap.
            slot->buffers.reserve(slot->files->files().size());
            for (const auto& f : slot->files->files()) {
                bool only_ple = (f->tensors().size() == 1 && f->tensors()[0].name == "per_layer_token_embd.weight");
                if (only_ple || f->file_size() > (24ULL << 30)) {
                    slot->buffers.push_back(nullptr);
                } else {
                    slot->buffers.push_back(ctx.wrap_nocopy(f->mmap_base(), f->aligned_mmap_size()));
                }
            }
        }
        sf = slot;
    }
    m->files_ = sf->files;
    m->file_buffers_ = sf->buffers;

    m->parse_hparams();
    m->bind_tensors();
    m->cache_ = HybridKVCache::create(ctx, m->hp_, max_ctx, seq_slots);
    return m;
}

void Qwen4ExpModel::prefetch_weights() {
    if (!files_) return;
    for (const auto& f : files_->files()) {
        // Skip the multi-tens-of-GB PLE n-gram table: it is accessed through random
        // rows (MADV_RANDOM), so bulk readahead would only waste I/O and cache.
        if (f->file_size() > (24ULL << 30)) continue;
        madvise(const_cast<uint8_t*>(f->mmap_base()), f->aligned_mmap_size(), MADV_WILLNEED);
    }
}

TensorRef Qwen4ExpModel::bind_tensor(const std::string& name, bool required, bool ensure_f32) {
    TensorRef ref;
    const auto* info = files_->find_tensor(name);
    if (!info) {
        if (required) throw std::runtime_error("Missing required tensor: " + name);
        return ref;
    }
    ref.info = info;
    const auto& gf = *files_->files().at(static_cast<size_t>(info->file_index));
    const auto& fbuf = file_buffers_.at(static_cast<size_t>(info->file_index));
    if (fbuf) {
        size_t rel_off = static_cast<size_t>(info->ptr - gf.mmap_base());
        ref.view = MetalBufferView{fbuf.get(), rel_off};
    } else {
        ref.view = MetalBufferView{};
    }
    if (ensure_f32 && info->type != GGMLType::F32) {
        auto vec = tensor_to_f32_vec(ref);
        ref.f32_cache = ctx_->alloc_shared(vec.size() * sizeof(float));
        std::memcpy(ref.f32_cache->cpu_ptr, vec.data(), vec.size() * sizeof(float));
        ref.f32_cache_view_ = MetalBufferView{ref.f32_cache.get(), 0};
    }
    return ref;
}

void Qwen4ExpModel::parse_hparams() {
    auto arch = files_->get_str("general.architecture").value_or("qwen4exp");
    if (arch != "qwen4exp") {
        throw std::runtime_error("Unsupported architecture '" + arch + "' (expected 'qwen4exp')");
    }
    auto k = [&](const std::string& suffix) { return arch + "." + suffix; };

    // Vocabulary size from tokenizer array or token_embd tensor
    auto toks = files_->get_str_arr("tokenizer.ggml.tokens");
    if (!toks.empty()) {
        hp_.n_vocab = static_cast<uint32_t>(toks.size());
    } else if (const auto* te = files_->find_tensor("token_embd.weight")) {
        hp_.n_vocab = static_cast<uint32_t>(te->ne[1]);
    }

    hp_.n_embd = files_->get_u32(k("embedding_length")).value_or(2048);
    hp_.n_ctx_train = files_->get_u32(k("context_length")).value_or(1048576);
    hp_.full_attention_interval = files_->get_u32(k("full_attention_interval")).value_or(4);

    // Determine trunk layers vs total layers (including MTP blk.40)
    auto bc = files_->get_u32(k("block_count"));
    auto nextn = files_->get_u32(k("nextn_predict_layers"));
    if (bc && nextn) {
        hp_.n_layer_all = *bc;
        hp_.n_layer = (*bc > *nextn) ? (*bc - *nextn) : *bc;
    } else if (bc) {
        if (*bc > 0 && files_->find_tensor("blk." + std::to_string(*bc - 1) + ".nextn.eh_proj.weight") != nullptr) {
            hp_.n_layer_all = *bc;
            hp_.n_layer = *bc - 1;
        } else {
            hp_.n_layer = *bc;
            hp_.n_layer_all = files_->find_tensor("blk." + std::to_string(*bc) + ".nextn.eh_proj.weight") ? (*bc + 1) : *bc;
        }
    } else {
        // Count trunk layers by scanning tensor names up to nextn
        uint32_t max_blk = 0;
        bool has_blk = false;
        for (const auto* t : files_->all_tensors()) {
            if (t->name.rfind("blk.", 0) == 0) {
                size_t dot2 = t->name.find('.', 4);
                if (dot2 != std::string::npos) {
                    uint32_t il = static_cast<uint32_t>(std::stoul(t->name.substr(4, dot2 - 4)));
                    has_blk = true;
                    max_blk = std::max(max_blk, il);
                }
            }
        }
        uint32_t total = has_blk ? (max_blk + 1) : 40;
        bool has_mtp = files_->find_tensor("blk." + std::to_string(total - 1) + ".nextn.eh_proj.weight") != nullptr;
        hp_.n_layer = has_mtp ? (total - 1) : total;
        hp_.n_layer_all = total;
    }

    auto recr = files_->get_bool_arr(k("attention.recurrent_layers"));
    hp_.is_recr_arr.resize(recr.size());
    for (size_t i = 0; i < recr.size(); ++i) {
        hp_.is_recr_arr[i] = recr[i] ? 1 : 0;
    }

    hp_.n_head = files_->get_u32(k("attention.head_count")).value_or(16);
    hp_.n_head_kv = files_->get_u32(k("attention.head_count_kv")).value_or(2);
    hp_.head_dim = files_->get_u32(k("attention.key_length")).value_or(256);
    hp_.rms_eps = files_->get_f32(k("attention.layer_norm_rms_epsilon")).value_or(1e-6f);
    hp_.f_attn_scale = files_->get_f32(k("attention.scale")).value_or(0.0f);

    hp_.rope_dim = files_->get_u32(k("rope.dimension_count")).value_or(64);
    hp_.rope_freq_base = files_->get_f32(k("rope.freq_base")).value_or(10000000.0f);
    auto rsec = files_->get_u32_arr(k("rope.dimension_sections"));
    if (rsec.size() >= 3) {
        for (size_t i = 0; i < 4 && i < rsec.size(); ++i) hp_.rope_sections[i] = rsec[i];
    }

    hp_.n_expert = files_->get_u32(k("expert_count")).value_or(256);
    hp_.n_expert_used = files_->get_u32(k("expert_used_count")).value_or(8);
    hp_.n_ff_exp = files_->get_u32(k("expert_feed_forward_length")).value_or(512);
    hp_.n_ff_shexp = files_->get_u32(k("expert_shared_feed_forward_length")).value_or(512);

    hp_.ssm_conv_kernel = files_->get_u32(k("ssm.conv_kernel")).value_or(4);
    hp_.ssm_d_state = files_->get_u32(k("ssm.state_size")).value_or(128);
    hp_.ssm_n_group = files_->get_u32(k("ssm.group_count")).value_or(16);
    hp_.ssm_dt_rank = files_->get_u32(k("ssm.time_step_rank")).value_or(32);
    hp_.ssm_d_inner = files_->get_u32(k("ssm.inner_size")).value_or(4096);

    hp_.hc_mult = files_->get_u32(k("hyper_connection.count")).value_or(4);
    hp_.hc_low_rank = files_->get_u32(k("hyper_connection.low_rank")).value_or(256);

    hp_.idx_n_head = files_->get_u32(k("attention.indexer.head_count")).value_or(4);
    hp_.idx_head_size = files_->get_u32(k("attention.indexer.key_length")).value_or(128);
    hp_.idx_top_k = files_->get_u32(k("attention.indexer.top_k")).value_or(2048);
    hp_.kpool = 4;
    auto compress_ratios = files_->get_i32_arr(k("attention.compress_ratios"));
    for (int32_t r : compress_ratios) {
        if (r > 0) {
            hp_.kpool = static_cast<uint32_t>(r);
            break;
        }
    }

    auto ple_layers = files_->get_u32_arr(k("ple.layers"));
    if (!ple_layers.empty()) {
        hp_.ple_layer = static_cast<int32_t>(ple_layers[0]);
        hp_.ple_ngram_size = files_->get_u32(k("ple.ngram_size")).value_or(3);
        hp_.ple_heads_per_ngram = files_->get_u32(k("ple.heads_per_ngram")).value_or(8);
        hp_.ple_conv_kernel = files_->get_u32(k("ple.conv_kernel")).value_or(4);
        hp_.ple_eos_token_id = static_cast<int32_t>(files_->get_u32(k("ple.eos_token_id")).value_or(248044));
        hp_.ple_image_token_id = static_cast<int32_t>(
            files_->get_u32(k("ple.image_token_id")).value_or(static_cast<uint32_t>(hp_.ple_eos_token_id)));
        hp_.ple_head_dim = files_->get_u32(k("embedding_length_per_layer_input")).value_or(128);
        hp_.ple_n_heads = (hp_.ple_ngram_size - 1u) * hp_.ple_heads_per_ngram;
        hp_.ple_multipliers = files_->get_u64_arr(k("ple.layer_multipliers"));
        hp_.ple_head_offsets = files_->get_u32_arr(k("ple.head_offsets"));
        hp_.ple_head_vocab_sizes = files_->get_u32_arr(k("ple.head_vocab_sizes"));
    }

    hp_.default_temp = files_->get_f32("general.sampling.temp").value_or(1.0f);
    hp_.default_top_p = files_->get_f32("general.sampling.top_p").value_or(0.95f);
    hp_.default_top_k = files_->get_u32("general.sampling.top_k").value_or(20);
}

void Qwen4ExpModel::bind_tensors() {
    tok_embd_ = bind_tensor("token_embd.weight");
    hc_head_norm_ = bind_tensor("output_hc_norm.weight", true, true);
    hc_head_down_ = bind_tensor("output_hc_down.weight");
    hc_head_up_   = bind_tensor("output_hc_up.weight");
    output_ = bind_tensor("output.weight", false);
    if (!output_.valid()) output_ = tok_embd_;

    if (hp_.ple_n_heads > 0) {
        per_layer_tok_embd_ = bind_tensor("per_layer_token_embd.weight", false);
        per_layer_tok_embd_s_ = bind_tensor("per_layer_token_embd.scale", false, true);
        if (per_layer_tok_embd_s_.valid()) {
            std::memcpy(&ple_scale_, per_layer_tok_embd_s_.info->ptr, sizeof(float));
        }
        if (!per_layer_tok_embd_.valid()) {
            // If n-gram table shard was not provided, disable PLE gracefully or warn? Better keep disabled only if missing.
            hp_.ple_n_heads = 0;
            hp_.ple_layer = -1;
        }
    }

    layers_.resize(hp_.n_layer_all);
    for (uint32_t il = 0; il < hp_.n_layer_all; ++il) {
        auto& L = layers_[il];
        auto bn = [&](const std::string& suf) { return "blk." + std::to_string(il) + "." + suf; };

        L.hc_attn_norm = bind_tensor(bn("hc_attn_norm.weight"), true, true);
        L.hc_attn_up   = bind_tensor(bn("hc_attn_up.weight"));
        L.hc_attn_down_inject = bind_tensor(bn("hc_attn_down_inject.weight"), false);
        if (!L.hc_attn_down_inject.valid()) {
            L.hc_attn_down   = bind_tensor(bn("hc_attn_down.weight"));
            L.hc_attn_inject = bind_tensor(bn("hc_attn_inject.weight"));
        }

        L.hc_ffn_norm = bind_tensor(bn("hc_ffn_norm.weight"), true, true);
        L.hc_ffn_up   = bind_tensor(bn("hc_ffn_up.weight"));
        L.hc_ffn_down_inject = bind_tensor(bn("hc_ffn_down_inject.weight"), false);
        if (!L.hc_ffn_down_inject.valid()) {
            L.hc_ffn_down   = bind_tensor(bn("hc_ffn_down.weight"));
            L.hc_ffn_inject = bind_tensor(bn("hc_ffn_inject.weight"));
        }

        if (!hp_.is_recr(il)) {
            L.wq = bind_tensor(bn("attn_q.weight"));
            L.wk = bind_tensor(bn("attn_k.weight"));
            L.wv = bind_tensor(bn("attn_v.weight"));
            L.wo = bind_tensor(bn("attn_output.weight"));
            L.attn_q_norm = bind_tensor(bn("attn_q_norm.weight"), true, true);
            L.attn_k_norm = bind_tensor(bn("attn_k_norm.weight"), true, true);

            L.idx_q_proj = bind_tensor(bn("indexer.q_proj.weight"));
            L.idx_k_proj = bind_tensor(bn("indexer.k_proj.weight"));
            L.idx_q_norm = bind_tensor(bn("indexer.q_norm.weight"), true, true);
            L.idx_k_norm = bind_tensor(bn("indexer.k_norm.weight"), true, true);
        } else {
            L.wqkv_z = bind_tensor(bn("attn_qkv_gate.weight"), false);
            if (!L.wqkv_z.valid()) {
                L.wqkv      = bind_tensor(bn("attn_qkv.weight"));
                L.wqkv_gate = bind_tensor(bn("attn_gate.weight"));
            }
            L.ssm_conv1d = bind_tensor(bn("ssm_conv1d.weight"), true, true);
            L.ssm_dt     = bind_tensor(bn("ssm_dt.bias"), true, true);
            L.ssm_a      = bind_tensor(bn("ssm_a"), true, true);
            L.ssm_beta_alpha = bind_tensor(bn("ssm_beta_alpha.weight"), false);
            if (!L.ssm_beta_alpha.valid()) {
                L.ssm_beta  = bind_tensor(bn("ssm_beta.weight"));
                L.ssm_alpha = bind_tensor(bn("ssm_alpha.weight"));
            }
            L.ssm_norm = bind_tensor(bn("ssm_norm.weight"), true, true);
            L.ssm_out  = bind_tensor(bn("ssm_out.weight"));
        }

        if (hp_.is_ple(il)) {
            L.ple_key        = bind_tensor(bn("ple_key.weight"));
            L.ple_value      = bind_tensor(bn("ple_value.weight"));
            L.ple_norm_key   = bind_tensor(bn("ple_norm_key.weight"), true, true);
            L.ple_norm_query = bind_tensor(bn("ple_norm_query.weight"), true, true);
            L.ple_norm_conv  = bind_tensor(bn("ple_norm_conv.weight"), true, true);
            L.ple_conv1d     = bind_tensor(bn("ple_conv1d.weight"));
        }

        if (hp_.n_expert > 0) {
            L.ffn_gate_inp  = bind_tensor(bn("ffn_gate_inp.weight"));
            L.ffn_down_exps = bind_tensor(bn("ffn_down_exps.weight"));
            L.ffn_gate_up_exps = bind_tensor(bn("ffn_gate_up_exps.weight"), false);
            if (!L.ffn_gate_up_exps.valid()) {
                L.ffn_gate_exps = bind_tensor(bn("ffn_gate_exps.weight"));
                L.ffn_up_exps   = bind_tensor(bn("ffn_up_exps.weight"));
            }
            L.ffn_gate_inp_shexp = bind_tensor(bn("ffn_gate_inp_shexp.weight"));
            L.ffn_gate_shexp     = bind_tensor(bn("ffn_gate_shexp.weight"));
            L.ffn_up_shexp       = bind_tensor(bn("ffn_up_shexp.weight"));
            L.ffn_down_shexp     = bind_tensor(bn("ffn_down_shexp.weight"));
        } else {
            L.ffn_gate = bind_tensor(bn("ffn_gate.weight"));
            L.ffn_up   = bind_tensor(bn("ffn_up.weight"));
            L.ffn_down = bind_tensor(bn("ffn_down.weight"));
        }

        if (il >= hp_.n_layer) {
            L.nextn_eh_proj      = bind_tensor(bn("nextn.eh_proj.weight"));
            L.nextn_enorm        = bind_tensor(bn("nextn.enorm.weight"), true, true);
            L.nextn_hnorm        = bind_tensor(bn("nextn.hnorm.weight"), true, true);
            L.nextn_hc_head_norm = bind_tensor(bn("nextn.hc_head_norm.weight"), true, true);
            L.nextn_hc_head_down = bind_tensor(bn("nextn.hc_head_down.weight"));
            L.nextn_hc_head_up   = bind_tensor(bn("nextn.hc_head_up.weight"));
        }
    }
}

void Qwen4ExpModel::ensure_work_buffers(uint32_t n_tokens) {
    if (n_tokens <= alloc_tokens_) return;
    uint32_t T = std::max<uint32_t>(n_tokens, 64);
    alloc_tokens_ = T;

    const uint32_t E = hp_.n_embd;
    const uint32_t HC = hp_.hc_mult;
    const uint32_t HCD = E * HC;
    const uint32_t LR = hp_.hc_low_rank;
    const uint32_t QSA_D = hp_.n_head * hp_.head_dim;
    const uint32_t QSA_KVD = hp_.n_head_kv * hp_.head_dim;
    const uint32_t GDN_KD = hp_.ssm_d_state * hp_.ssm_n_group;
    const uint32_t GDN_VD = hp_.ssm_d_state * hp_.ssm_dt_rank;
    const uint32_t GDN_CONV = hp_.ssm_conv_channels();
    const uint32_t MAX_POOLS = std::max<uint32_t>(1, cache_->max_ctx() / hp_.kpool);
    const uint32_t N_SEL_MAX = hp_.idx_top_k + hp_.kpool;

    auto al = [&](size_t bytes) { return ctx_->alloc_shared(bytes); };
    buf_ids_   = al(T * sizeof(int32_t));
    buf_pos4d_ = al(T * 4 * sizeof(int32_t));
    buf_slot_ids_  = al(T * sizeof(int32_t));
    buf_kv_starts_ = al(T * sizeof(int32_t));
    if (hp_.ple_n_heads > 0) {
        buf_ple_rows_    = al(T * hp_.ple_n_heads * sizeof(int32_t));
        buf_ple_emb_     = al(T * hp_.ple_n_heads * hp_.ple_head_dim * sizeof(float));
        buf_ple_key_     = al(T * HCD * sizeof(float));
        buf_ple_val_     = al(T * E * sizeof(float));
        buf_ple_norm_k_  = al(T * HCD * sizeof(float));
        buf_ple_norm_q_  = al(T * HCD * sizeof(float));
        buf_ple_gated_   = al(T * HCD * sizeof(float));
        buf_ple_conv_in_ = al(T * HCD * sizeof(float));
    }

    buf_embd_      = al(T * E * sizeof(float));
    buf_res_hc_    = al(T * HCD * sizeof(float));
    buf_xn_        = al(T * HCD * sizeof(float));
    buf_lo_inj_    = al(T * (LR + HC) * sizeof(float));
    buf_lo_        = al(T * LR * sizeof(float));
    buf_gate_      = al(T * HCD * sizeof(float));
    buf_inject_    = al(T * HC * sizeof(float));
    buf_mixed_     = al(T * E * sizeof(float));
    buf_block_out_ = al(T * E * sizeof(float));

    buf_qkvz_     = al(T * (GDN_CONV + GDN_VD) * sizeof(float));
    buf_q_gdn_    = al(T * GDN_KD * sizeof(float));
    buf_k_gdn_    = al(T * GDN_KD * sizeof(float));
    buf_v_gdn_    = al(T * GDN_VD * sizeof(float));
    buf_ba_       = al(T * 2 * hp_.ssm_dt_rank * sizeof(float));
    buf_beta_     = al(T * hp_.ssm_dt_rank * sizeof(float));
    buf_g_        = al(T * hp_.ssm_dt_rank * sizeof(float));
    buf_gdn_out_  = al(T * GDN_VD * sizeof(float));
    buf_gdn_norm_ = al(T * GDN_VD * sizeof(float));
    buf_z_tmp_    = al(T * GDN_VD * sizeof(float));

    buf_q_full_   = al(T * 2 * QSA_D * sizeof(float));
    buf_k_qsa_    = al(T * QSA_KVD * sizeof(float));
    buf_v_qsa_    = al(T * QSA_KVD * sizeof(float));
    buf_q_rope_   = al(T * QSA_D * sizeof(float));
    buf_qsa_gate_ = al(T * QSA_D * sizeof(float));
    buf_attn_out_ = al(T * QSA_D * sizeof(float));

    buf_idx_q_raw_  = al(T * hp_.idx_n_head * hp_.idx_head_size * sizeof(float));
    buf_idx_k_raw_  = al(T * hp_.idx_head_size * sizeof(float));
    buf_idx_q_prep_ = al(T * hp_.idx_n_head * hp_.idx_head_size * sizeof(float));
    buf_idx_scores_ = al(T * MAX_POOLS * sizeof(float));
    buf_sel_cells_  = al(T * N_SEL_MAX * sizeof(int32_t));
    buf_sel_cnt_    = al(T * sizeof(uint32_t));

    if (hp_.n_expert > 0) {
        buf_router_logits_ = al(T * hp_.n_expert * sizeof(float));
        buf_exp_ids_       = al(T * hp_.n_expert_used * sizeof(uint32_t));
        buf_exp_weights_   = al(T * hp_.n_expert_used * sizeof(float));
        buf_moe_uniq_      = al(std::max<size_t>(8192, (4 + 4 * static_cast<size_t>(hp_.n_expert) +
                                                        static_cast<size_t>(T) * hp_.n_expert_used) * sizeof(uint32_t)));
        buf_moe_slots_     = al(static_cast<size_t>(T) * hp_.n_expert_used * E * sizeof(float));
        buf_moe_gate_      = al(T * hp_.n_expert_used * hp_.n_ff_exp * sizeof(float));
        buf_moe_up_        = al(T * hp_.n_expert_used * hp_.n_ff_exp * sizeof(float));
        buf_moe_act_       = al(T * hp_.n_expert_used * hp_.n_ff_exp * sizeof(float));
        buf_moe_gate_up_   = al(T * hp_.n_expert_used * 2 * hp_.n_ff_exp * sizeof(float));
        buf_sh_gate_       = al(T * hp_.n_ff_shexp * sizeof(float));
        buf_sh_up_         = al(T * hp_.n_ff_shexp * sizeof(float));
        buf_sh_act_        = al(T * hp_.n_ff_shexp * sizeof(float));
        buf_sh_out_        = al(T * E * sizeof(float));
        buf_sh_scalar_     = al(T * sizeof(float));
    }

    buf_h_nextn_   = al(T * HCD * sizeof(float));
    buf_mtp_eh_    = al(T * HC * 2 * E * sizeof(float));
    buf_mtp_enorm_ = al(T * E * sizeof(float));
    buf_mtp_hnorm_ = al(T * HCD * sizeof(float));
}

void Qwen4ExpModel::ensure_logits_buffer(uint32_t logits_tokens) {
    if (logits_tokens <= alloc_logits_tokens_) return;
    uint32_t LT = std::max<uint32_t>(logits_tokens, 8u);
    alloc_logits_tokens_ = LT;
    buf_logits_ = ctx_->alloc_shared(static_cast<size_t>(LT) * hp_.n_vocab * sizeof(float));
}

void Qwen4ExpModel::ensure_argmax_buffers(uint32_t n_rows) {
    if (n_rows <= alloc_argmax_rows_) return;
    uint32_t NR = std::max<uint32_t>(n_rows, 8u);
    alloc_argmax_rows_ = NR;
    buf_argmax_v_   = ctx_->alloc_shared(static_cast<size_t>(NR) * 256u * sizeof(float));
    buf_argmax_i_   = ctx_->alloc_shared(static_cast<size_t>(NR) * 256u * sizeof(uint32_t));
    buf_argmax_out_ = ctx_->alloc_shared(static_cast<size_t>(NR) * sizeof(int32_t));
}

std::vector<int32_t> Qwen4ExpModel::compute_ple_rows(const std::vector<int32_t>& tokens,
                                                     uint32_t seq_len_before) const {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t n_gram = hp_.ple_ngram_size;
    const uint32_t n_heads = hp_.ple_n_heads;
    const uint32_t per_gram = hp_.ple_heads_per_ngram;
    const int32_t eos = hp_.ple_eos_token_id;
    const auto& hist = cache_->token_history();

    std::vector<int32_t> rows(static_cast<size_t>(T) * n_heads);
    std::vector<int64_t> ctx(n_gram);

    auto get_tok = [&](int64_t abs_pos) -> int32_t {
        if (abs_pos < 0) return -1;
        if (abs_pos < static_cast<int64_t>(seq_len_before)) {
            return (abs_pos < static_cast<int64_t>(hist.size())) ? hist[static_cast<size_t>(abs_pos)] : -1;
        }
        size_t local = static_cast<size_t>(abs_pos - static_cast<int64_t>(seq_len_before));
        return (local < tokens.size()) ? tokens[local] : -1;
    };

    for (uint32_t i = 0; i < T; ++i) {
        int64_t abs_i = static_cast<int64_t>(seq_len_before + i);
        ctx[0] = tokens[i];
        bool cut = false;
        for (uint32_t s = 1; s < n_gram; ++s) {
            int32_t prev_t = cut ? -1 : get_tok(abs_i - static_cast<int64_t>(s));
            cut = cut || (prev_t < 0) || (prev_t == eos);
            ctx[s] = cut ? eos : prev_t;
        }
        for (uint32_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * hp_.ple_multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * hp_.ple_multipliers[j];
            }
            uint32_t base = (n - 2u) * per_gram;
            for (uint32_t g = 0; g < per_gram; ++g) {
                uint32_t hi = base + g;
                rows[static_cast<size_t>(i) * n_heads + hi] =
                    static_cast<int32_t>((mixed % hp_.ple_head_vocab_sizes[hi]) + hp_.ple_head_offsets[hi]);
            }
        }
    }
    return rows;
}

std::vector<int32_t> Qwen4ExpModel::compute_ple_rows_batch(const std::vector<int32_t>& tokens,
                                                          const std::vector<uint32_t>& slots) const {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t n_gram = hp_.ple_ngram_size;
    const uint32_t n_heads = hp_.ple_n_heads;
    const uint32_t per_gram = hp_.ple_heads_per_ngram;
    const int32_t eos = hp_.ple_eos_token_id;

    std::vector<int32_t> rows(static_cast<size_t>(T) * n_heads);
    std::vector<int64_t> ctx(n_gram);
    for (uint32_t i = 0; i < T; ++i) {
        const uint32_t slot = slots[i];
        const auto& hist = cache_->token_history(slot);
        const int64_t abs_i = static_cast<int64_t>(cache_->seq_len(slot));
        ctx[0] = tokens[i];
        bool cut = false;
        for (uint32_t s = 1; s < n_gram; ++s) {
            int64_t pos = abs_i - static_cast<int64_t>(s);
            int32_t prev = (pos < 0 || pos >= static_cast<int64_t>(hist.size())) ? -1 : hist[static_cast<size_t>(pos)];
            cut = cut || (prev < 0) || (prev == eos);
            ctx[s] = cut ? eos : prev;
        }
        for (uint32_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * hp_.ple_multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * hp_.ple_multipliers[j];
            }
            uint32_t base = (n - 2u) * per_gram;
            for (uint32_t g = 0; g < per_gram; ++g) {
                uint32_t hi = base + g;
                rows[static_cast<size_t>(i) * n_heads + hi] =
                    static_cast<int32_t>((mixed % hp_.ple_head_vocab_sizes[hi]) + hp_.ple_head_offsets[hi]);
            }
        }
    }
    return rows;
}

std::vector<int32_t> Qwen4ExpModel::compute_ple_rows_slot(const std::vector<int32_t>& tokens,
                                                          uint32_t slot) const {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t n_gram = hp_.ple_ngram_size;
    const uint32_t n_heads = hp_.ple_n_heads;
    const uint32_t per_gram = hp_.ple_heads_per_ngram;
    const int32_t eos = hp_.ple_eos_token_id;
    const auto& hist = cache_->token_history(slot);
    const uint32_t seq_len_before = cache_->seq_len(slot);

    std::vector<int32_t> rows(static_cast<size_t>(T) * n_heads);
    std::vector<int64_t> ctx(n_gram);
    auto get_tok = [&](int64_t abs_pos) -> int32_t {
        if (abs_pos < 0) return -1;
        if (abs_pos < static_cast<int64_t>(seq_len_before)) {
            return (abs_pos < static_cast<int64_t>(hist.size())) ? hist[static_cast<size_t>(abs_pos)] : -1;
        }
        size_t local = static_cast<size_t>(abs_pos - static_cast<int64_t>(seq_len_before));
        return (local < tokens.size()) ? tokens[local] : -1;
    };
    for (uint32_t i = 0; i < T; ++i) {
        int64_t abs_i = static_cast<int64_t>(seq_len_before + i);
        ctx[0] = tokens[i];
        bool cut = false;
        for (uint32_t s = 1; s < n_gram; ++s) {
            int32_t prev_t = cut ? -1 : get_tok(abs_i - static_cast<int64_t>(s));
            cut = cut || (prev_t < 0) || (prev_t == eos);
            ctx[s] = cut ? eos : prev_t;
        }
        for (uint32_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * hp_.ple_multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * hp_.ple_multipliers[j];
            }
            uint32_t base = (n - 2u) * per_gram;
            for (uint32_t g = 0; g < per_gram; ++g) {
                uint32_t hi = base + g;
                rows[static_cast<size_t>(i) * n_heads + hi] =
                    static_cast<int32_t>((mixed % hp_.ple_head_vocab_sizes[hi]) + hp_.ple_head_offsets[hi]);
            }
        }
    }
    return rows;
}

void Qwen4ExpModel::forward_gpu(const std::vector<int32_t>& tokens,
                                std::vector<float>& out_logits,
                                std::vector<float>* out_h_nextn,
                                bool all_logits,
                                const float* embd_override,
                                const std::vector<int32_t>* pos4d_override) {
    forward_gpu_core(tokens, &out_logits, out_h_nextn, all_logits, embd_override, pos4d_override, false);
}

void Qwen4ExpModel::forward_gpu_core(const std::vector<int32_t>& tokens,
                                     std::vector<float>* out_logits,
                                     std::vector<float>* out_h_nextn,
                                     bool all_logits,
                                     const float* embd_override,
                                     const std::vector<int32_t>* pos4d_override,
                                     bool save_checkpoints,
                                     bool compute_argmax,
                                     uint32_t slot) {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    if (T == 0) return;
    const uint32_t kv_start = cache_->seq_len(slot);
    if (kv_start + T > cache_->max_ctx()) {
        throw std::runtime_error("Context length exceeded max_ctx");
    }
    ensure_work_buffers(T);
    const uint32_t logits_T = all_logits ? T : 1u;
    ensure_logits_buffer(logits_T);
    if (compute_argmax) ensure_argmax_buffers(logits_T);
    const bool do_ckpt = save_checkpoints && (T > 1) && (T <= HybridKVCache::MAX_CKPT_SLOTS);
    if (do_ckpt) {
        cache_->ensure_verify_checkpoints(*ctx_, hp_);
    }

    const uint32_t E = hp_.n_embd;
    const uint32_t HC = hp_.hc_mult;
    const uint32_t HCD = E * HC;
    const uint32_t LR = hp_.hc_low_rank;
    const uint32_t n_kv = kv_start + T;

    std::memcpy(buf_ids_->cpu_ptr, tokens.data(), T * sizeof(int32_t));
    if (pos4d_override && pos4d_override->size() == T * 4) {
        std::memcpy(buf_pos4d_->cpu_ptr, pos4d_override->data(), T * 4 * sizeof(int32_t));
    } else {
        auto* p4 = static_cast<int32_t*>(buf_pos4d_->cpu_ptr);
        const int32_t po = cache_->pos_offset(slot);
        for (uint32_t t = 0; t < T; ++t) {
            int32_t pos = static_cast<int32_t>(kv_start + t) + po;
            p4[t * 4 + 0] = pos;
            p4[t * 4 + 1] = pos;
            p4[t * 4 + 2] = pos;
            p4[t * 4 + 3] = 0;
        }
    }

    last_ple_ms_ = 0.0;
    if (hp_.ple_n_heads > 0) {
        auto tp0 = std::chrono::steady_clock::now();
        auto ple_rows = compute_ple_rows(tokens, kv_start);
        const uint32_t pdim = hp_.ple_head_dim;
        float* dst_all = static_cast<float*>(buf_ple_emb_->cpu_ptr);
        const size_t rb = ggml_row_size(per_layer_tok_embd_.type(), pdim);
        const float pscale = ple_scale_;
        const uint8_t* base_ptr = per_layer_tok_embd_.info->ptr;
        const size_t n_rows = ple_rows.size();

        auto decode_one_ple = [&](size_t i) {
            float* dst = dst_all + i * pdim;
            const uint8_t* row_ptr = base_ptr + static_cast<size_t>(ple_rows[i]) * rb;
            if (per_layer_tok_embd_.type() == GGMLType::BF16) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(row_ptr);
                if (pscale == 1.0f) {
                    for (uint32_t d = 0; d < pdim; ++d) {
                        uint32_t u = static_cast<uint32_t>(src[d]) << 16;
                        std::memcpy(&dst[d], &u, sizeof(float));
                    }
                } else {
                    for (uint32_t d = 0; d < pdim; ++d) {
                        uint32_t u = static_cast<uint32_t>(src[d]) << 16;
                        float f;
                        std::memcpy(&f, &u, sizeof(float));
                        dst[d] = f * pscale;
                    }
                }
            } else {
                dequantize_row(per_layer_tok_embd_.type(), row_ptr, dst, pdim);
                if (pscale != 1.0f) {
                    for (uint32_t d = 0; d < pdim; ++d) dst[d] *= pscale;
                }
            }
        };

        if (n_rows <= 64) {
            for (size_t i = 0; i < n_rows; ++i) {
                __builtin_prefetch(base_ptr + static_cast<size_t>(ple_rows[i]) * rb, 0, 0);
            }
        }
        if (n_rows >= 8) {
            MetalContext::parallel_for(n_rows, decode_one_ple);
        } else {
            for (size_t i = 0; i < n_rows; ++i) {
                decode_one_ple(i);
            }
        }
        auto tp1 = std::chrono::steady_clock::now();
        last_ple_ms_ = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    }
    if (embd_override) {
        std::memcpy(buf_embd_->cpu_ptr, embd_override, static_cast<size_t>(T) * E * sizeof(float));
    }

    // T=8 is the verify width of an 8-row draft block; the old `T < 8` bound
    // made exactly that width fall back to the serial encoder and the
    // non-fused shared expert. NUOMI_T8_CONCURRENT=1 keeps the concurrent
    // path up to 16 rows so the width can be measured on its own.
    // T=8 is the verify width of an 8-row draft block (anchor + 7 proposals);
    // keep the concurrent encoder and the fused shared expert there.
    static const bool conc_up_to16 = (std::getenv("NUOMI_T8_CONCURRENT") != nullptr);
    const bool concurrent = (T <= 8u) || (conc_up_to16 && T <= 16u);
    const bool enc_concurrent = concurrent && !use_serial_encoder();
    static const bool prof_comp_env = (std::getenv("NUOMI_PROFILE_COMPONENTS") != nullptr);
    static int prof_comp_calls = 0;
    const bool comp_prof = prof_comp_env && (T <= 4u) && (++prof_comp_calls == 3);
    double ms_hc = 0.0, ms_gdn = 0.0, ms_qsa = 0.0, ms_router_sh = 0.0, ms_moe_gu = 0.0, ms_moe_dn = 0.0, ms_out = 0.0;
    auto flush_comp = [&](double& acc) {
        if (!comp_prof) return;
        ctx_->end_batch_and_wait();
        acc += ctx_->last_gpu_ms();
        ctx_->begin_batch(enc_concurrent);
    };
    // Temporary HC call-site attribution probe: NUOMI_PROFILE_HC=N isolates each
    // HC kernel with a batch flush and reports the Nth T=8 pass.
    const bool prof_hc = (std::getenv("NUOMI_PROFILE_HC") != nullptr);
    struct HcStat { double ms = 0.0; uint64_t calls = 0; };
    static std::unordered_map<std::string, HcStat> hc_stats;
    auto hc_mark = [&](const std::string& name) {
        if (!prof_hc) return;
        ctx_->end_batch_and_wait();
        auto& s = hc_stats[name];
        s.ms += ctx_->last_gpu_ms();
        s.calls++;
        ctx_->begin_batch(enc_concurrent);
    };
    ctx_->begin_batch_with_blits(enc_concurrent, cache_->take_pending_restore_blits());

    // Temporary in-situ attribution: skip/duplicate named HC ops (timing only).
    static const std::string hc_skip = std::getenv("NUOMI_HC_SKIP") ? std::getenv("NUOMI_HC_SKIP") : "";
    auto hc_skipped = [&](const char* name) { return hc_skip.find(name) != std::string::npos; };
    static const std::string hc_dup = std::getenv("NUOMI_HC_DUP") ? std::getenv("NUOMI_HC_DUP") : "";
    auto hc_duped = [&](const char* name) { return hc_dup.find(name) != std::string::npos; };

    if (!embd_override) {
        k_gather_embd(*ctx_, tok_embd_.type(), tok_embd_.view,
                      {buf_ids_.get(), 0}, {buf_embd_.get(), 0}, E, T, 1.0f);
        ctx_->memory_barrier();
    }

    k_hc_init(*ctx_, {buf_embd_.get(), 0}, {buf_res_hc_.get(), 0}, E, HC, T);
    if (hc_duped("init")) {
        k_hc_init(*ctx_, {buf_embd_.get(), 0}, {buf_res_hc_.get(), 0}, E, HC, T);
    }
    ctx_->memory_barrier();
    hc_mark("init");

    auto run_hc_mix = [&](const MetalBufferView& res_in, uint32_t n_tok,
                          const TensorRef& w_norm, const TensorRef& w_down_inj,
                          const TensorRef& w_down, const TensorRef& w_inj, const TensorRef& w_up,
                          bool has_inject, bool norm_already_done, const char* tag) {
        if (!norm_already_done && !hc_skipped("norm")) {
            k_hc_grouped_rmsnorm(*ctx_, res_in, w_norm.f32_view(), {buf_xn_.get(), 0},
                                 E, HC, n_tok, hp_.rms_eps);
            if (hc_duped("norm")) {
                k_hc_grouped_rmsnorm(*ctx_, res_in, w_norm.f32_view(), {buf_xn_.get(), 0},
                                     E, HC, n_tok, hp_.rms_eps);
            }
            ctx_->memory_barrier();
            hc_mark(std::string(tag) + ".norm");
        }
        if (has_inject && w_down_inj.valid()) {
            if (hc_skipped("down")) {
            } else if (concurrent && (HCD & 255u) == 0u && HCD >= 1024u) {
                k_hc_down_inject_silu(*ctx_, w_down_inj.type(), {buf_xn_.get(), 0}, w_down_inj.view,
                                      {buf_lo_.get(), 0}, {buf_inject_.get(), 0}, n_tok, HCD, HC, LR, true);
                if (hc_duped("down")) {
                    k_hc_down_inject_silu(*ctx_, w_down_inj.type(), {buf_xn_.get(), 0}, w_down_inj.view,
                                          {buf_lo_.get(), 0}, {buf_inject_.get(), 0}, n_tok, HCD, HC, LR, true);
                }
            } else {
                k_matmul(*ctx_, gemm_scratch_, w_down_inj.type(), {buf_xn_.get(), 0}, w_down_inj.view,
                         {buf_lo_inj_.get(), 0}, n_tok, LR + HC, HCD);
                ctx_->memory_barrier();
                k_hc_split_down_inject_silu(*ctx_, {buf_lo_inj_.get(), 0}, {buf_lo_.get(), 0},
                                            {buf_inject_.get(), 0}, HC, LR, n_tok);
            }
            hc_mark(std::string(tag) + ".down");
        } else {
            if (concurrent && (HCD & 255u) == 0u && HCD >= 1024u && !has_inject) {
                k_hc_down_inject_silu(*ctx_, w_down.type(), {buf_xn_.get(), 0}, w_down.view,
                                      {buf_lo_.get(), 0}, {buf_lo_.get(), 0}, n_tok, HCD, HC, LR, false);
            } else {
                k_matmul(*ctx_, gemm_scratch_, w_down.type(), {buf_xn_.get(), 0}, w_down.view,
                         {buf_lo_.get(), 0}, n_tok, LR, HCD);
                if (has_inject && w_inj.valid()) {
                    k_matmul(*ctx_, gemm_scratch_, w_inj.type(), {buf_xn_.get(), 0}, w_inj.view,
                             {buf_inject_.get(), 0}, n_tok, HC, HCD);
                }
                ctx_->memory_barrier();
                k_hc_scale_silu(*ctx_, {buf_lo_.get(), 0}, {buf_lo_.get(), 0}, HC, LR, n_tok);
            }
            hc_mark(std::string(tag) + ".down");
        }
        ctx_->memory_barrier();
        if (hc_skipped("up")) {
        } else if (concurrent && (LR & 255u) == 0u && LR > 0u) {
            k_hc_up_pre_gated_mean(*ctx_, w_up.type(), {buf_lo_.get(), 0}, w_up.view,
                                   {buf_xn_.get(), 0}, {buf_mixed_.get(), 0}, n_tok, E, HC, LR);
            if (hc_duped("up")) {
                k_hc_up_pre_gated_mean(*ctx_, w_up.type(), {buf_lo_.get(), 0}, w_up.view,
                                       {buf_xn_.get(), 0}, {buf_mixed_.get(), 0}, n_tok, E, HC, LR);
            }
        } else {
            k_matmul(*ctx_, gemm_scratch_, w_up.type(), {buf_lo_.get(), 0}, w_up.view,
                     {buf_gate_.get(), 0}, n_tok, HCD, LR);
            ctx_->memory_barrier();
            k_hc_pre_gated_mean(*ctx_, {buf_xn_.get(), 0}, {buf_gate_.get(), 0}, {buf_mixed_.get(), 0},
                                E, HC, n_tok);
        }
        ctx_->memory_barrier();
        hc_mark(std::string(tag) + ".up");
    };

    bool xn_ready = false;
    bool final_xn_ready = false;

    for (uint32_t il = 0; il < hp_.n_layer; ++il) {
        const auto& L = layers_[il];

        if (hp_.is_ple(il)) {
            uint32_t ple_in_dim = hp_.ple_head_dim * hp_.ple_n_heads;
            k_matmul(*ctx_, gemm_scratch_, L.ple_key.type(), {buf_ple_emb_.get(), 0}, L.ple_key.view,
                     {buf_ple_key_.get(), 0}, T, HCD, ple_in_dim);
            k_matmul(*ctx_, gemm_scratch_, L.ple_value.type(), {buf_ple_emb_.get(), 0}, L.ple_value.view,
                     {buf_ple_val_.get(), 0}, T, E, ple_in_dim);
            k_hc_grouped_rmsnorm(*ctx_, {buf_res_hc_.get(), 0}, L.ple_norm_query.f32_view(),
                                 {buf_ple_norm_q_.get(), 0}, E, HC, T, hp_.rms_eps);
            ctx_->memory_barrier();
            k_hc_grouped_rmsnorm(*ctx_, {buf_ple_key_.get(), 0}, L.ple_norm_key.f32_view(),
                                 {buf_ple_norm_k_.get(), 0}, E, HC, T, hp_.rms_eps);
            ctx_->memory_barrier();
            k_ple_signed_sqrt_gate(*ctx_, {buf_ple_norm_k_.get(), 0}, {buf_ple_norm_q_.get(), 0},
                                   {buf_ple_val_.get(), 0}, {buf_ple_gated_.get(), 0}, E, HC, T);
            ctx_->memory_barrier();
            k_hc_grouped_rmsnorm(*ctx_, {buf_ple_gated_.get(), 0}, L.ple_norm_conv.f32_view(),
                                 {buf_ple_conv_in_.get(), 0}, E, HC, T, hp_.rms_eps);
            ctx_->memory_barrier();
            MetalBufferView ple_ckpt_view{cache_->ple_conv_ckpt().get(), 0};
            k_ple_dilated_conv1d_silu_add(*ctx_, {buf_ple_conv_in_.get(), 0}, {buf_ple_gated_.get(), 0},
                                          L.ple_conv1d.view,
                                          {cache_->ple_conv_state().get(), cache_->ple_conv_slot_offset(slot)},
                                          {buf_res_hc_.get(), 0}, E, HC, T,
                                          hp_.ple_conv_kernel, hp_.ple_ngram_size,
                                          L.ple_conv1d.type() == GGMLType::BF16,
                                          do_ckpt ? &ple_ckpt_view : nullptr, do_ckpt);
            ctx_->memory_barrier();
            xn_ready = false;
        }

        // 1. Attention / GDN block
        run_hc_mix({buf_res_hc_.get(), 0}, T, L.hc_attn_norm, L.hc_attn_down_inject,
                   L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, true, xn_ready);
        xn_ready = false;
        flush_comp(ms_hc);

        if (hp_.is_recr(il)) {
            uint32_t key_dim = hp_.ssm_d_state * hp_.ssm_n_group;
            uint32_t val_dim = hp_.ssm_d_state * hp_.ssm_dt_rank;
            uint32_t conv_dim = key_dim * 2 + val_dim;
            MetalBufferView qkv_view{buf_qkvz_.get(), 0};
            MetalBufferView z_view{buf_z_tmp_.get(), 0};
            uint32_t qkv_stride = conv_dim;
            uint32_t z_stride = val_dim;
            uint32_t z_offset = 0;
            if (L.wqkv_z.valid()) {
                k_matmul(*ctx_, gemm_scratch_, L.wqkv_z.type(), {buf_mixed_.get(), 0}, L.wqkv_z.view,
                         {buf_qkvz_.get(), 0}, T, conv_dim + val_dim, E);
                qkv_stride = conv_dim + val_dim;
                z_view = MetalBufferView{buf_qkvz_.get(), 0};
                z_stride = conv_dim + val_dim;
                z_offset = conv_dim;
            } else {
                k_matmul(*ctx_, gemm_scratch_, L.wqkv.type(), {buf_mixed_.get(), 0}, L.wqkv.view,
                         {buf_q_full_.get(), 0}, T, conv_dim, E);
                k_matmul(*ctx_, gemm_scratch_, L.wqkv_gate.type(), {buf_mixed_.get(), 0}, L.wqkv_gate.view,
                         {buf_z_tmp_.get(), 0}, T, val_dim, E);
                qkv_view = MetalBufferView{buf_q_full_.get(), 0};
            }

            if (L.ssm_beta_alpha.valid()) {
                k_matmul(*ctx_, gemm_scratch_, L.ssm_beta_alpha.type(), {buf_mixed_.get(), 0}, L.ssm_beta_alpha.view,
                         {buf_ba_.get(), 0}, T, 2 * hp_.ssm_dt_rank, E);
            } else {
                k_matmul(*ctx_, gemm_scratch_, L.ssm_beta.type(), {buf_mixed_.get(), 0}, L.ssm_beta.view,
                         {buf_beta_.get(), 0}, T, hp_.ssm_dt_rank, E);
                k_matmul(*ctx_, gemm_scratch_, L.ssm_alpha.type(), {buf_mixed_.get(), 0}, L.ssm_alpha.view,
                         {buf_g_.get(), 0}, T, hp_.ssm_dt_rank, E);
            }
            ctx_->memory_barrier();

            auto& gc = cache_->gdn_layer(il);
            MetalBufferView conv_ckpt_view{gc.conv_ckpt.get(), 0};
            MetalBufferView ssm_ckpt_view{gc.ssm_ckpt.get(), 0};
            MetalBufferView conv_state_view{gc.conv_state.get(), cache_->gdn_conv_slot_offset(il, slot)};
            MetalBufferView ssm_state_view{gc.ssm_state.get(), cache_->gdn_ssm_slot_offset(il, slot)};
            k_gdn_conv1d_silu_l2norm_fused(*ctx_, qkv_view, L.ssm_conv1d.f32_view(), conv_state_view,
                                           {buf_q_gdn_.get(), 0}, {buf_k_gdn_.get(), 0}, {buf_v_gdn_.get(), 0},
                                           conv_dim, T, hp_.ssm_conv_kernel,
                                           hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_d_state, hp_.ssm_dt_rank, hp_.rms_eps,
                                           do_ckpt ? &conv_ckpt_view : nullptr, do_ckpt, qkv_stride);
            ctx_->memory_barrier();

            // Decode widths up to 16 rows: the prefetching, one-barrier kernel.
            static const bool no_gdn_r16 = (std::getenv("NUOMI_NO_GDN_R16") != nullptr);
            const bool gdn_r16 = !no_gdn_r16 && T <= 16u && hp_.ssm_d_state == 128u;
            if (L.ssm_beta_alpha.valid()) {
                if (gdn_r16) {
                    k_gdn_recurrent_step_fused_r16(*ctx_, {buf_q_gdn_.get(), 0}, {buf_k_gdn_.get(), 0},
                                                   {buf_v_gdn_.get(), 0},
                                                   {buf_ba_.get(), 0}, L.ssm_dt.f32_view(), L.ssm_a.f32_view(),
                                                   L.ssm_norm.f32_view(), z_view,
                                                   ssm_state_view, {buf_gdn_norm_.get(), 0},
                                                   hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_dt_rank, T, hp_.rms_eps,
                                                   do_ckpt ? &ssm_ckpt_view : nullptr, do_ckpt, z_stride, z_offset);
                } else {
                    k_gdn_recurrent_step_fused(*ctx_, {buf_q_gdn_.get(), 0}, {buf_k_gdn_.get(), 0}, {buf_v_gdn_.get(), 0},
                                               {buf_ba_.get(), 0}, L.ssm_dt.f32_view(), L.ssm_a.f32_view(),
                                               L.ssm_norm.f32_view(), z_view,
                                               ssm_state_view, {buf_gdn_norm_.get(), 0},
                                               hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_dt_rank, T, hp_.rms_eps,
                                               do_ckpt ? &ssm_ckpt_view : nullptr, do_ckpt, z_stride, z_offset);
                }
            } else {
                k_gdn_gates(*ctx_, {buf_ba_.get(), 0}, L.ssm_dt.f32_view(), L.ssm_a.f32_view(),
                            {buf_beta_.get(), 0}, {buf_g_.get(), 0}, hp_.ssm_dt_rank, T);
                ctx_->memory_barrier();
                k_gdn_recurrent_step(*ctx_, {buf_q_gdn_.get(), 0}, {buf_k_gdn_.get(), 0}, {buf_v_gdn_.get(), 0},
                                     {buf_g_.get(), 0}, {buf_beta_.get(), 0},
                                     ssm_state_view, {buf_gdn_out_.get(), 0},
                                     hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_dt_rank, T,
                                     do_ckpt ? &ssm_ckpt_view : nullptr, do_ckpt);
                ctx_->memory_barrier();
                if (L.wqkv_z.valid()) {
                    k_split_2(*ctx_, {buf_qkvz_.get(), 0}, {buf_q_full_.get(), 0}, {buf_z_tmp_.get(), 0},
                              conv_dim, val_dim, T);
                    ctx_->memory_barrier();
                    z_view = MetalBufferView{buf_z_tmp_.get(), 0};
                }
                k_gdn_norm_sigmoid_gate(*ctx_, {buf_gdn_out_.get(), 0}, L.ssm_norm.f32_view(), z_view,
                                        {buf_gdn_norm_.get(), 0}, hp_.ssm_d_state, hp_.ssm_dt_rank, T, hp_.rms_eps);
            }
            ctx_->memory_barrier();
            k_matmul(*ctx_, gemm_scratch_, L.ssm_out.type(), {buf_gdn_norm_.get(), 0}, L.ssm_out.view,
                     {buf_block_out_.get(), 0}, T, E, val_dim);
            ctx_->memory_barrier();
            flush_comp(ms_gdn);
        } else {
            auto& qc = cache_->qsa_layer(il);
            uint32_t q_dim_full = 2 * hp_.n_head * hp_.head_dim;
            uint32_t kv_dim     = hp_.n_head_kv * hp_.head_dim;
            uint32_t idx_q_dim  = hp_.idx_n_head * hp_.idx_head_size;
            bool use_sparse = (n_kv > hp_.idx_top_k + hp_.kpool);

            if (use_sparse) {
                k_matmul(*ctx_, gemm_scratch_, L.idx_q_proj.type(), {buf_mixed_.get(), 0}, L.idx_q_proj.view,
                         {buf_idx_q_raw_.get(), 0}, T, idx_q_dim, E);
            }
            k_matmul(*ctx_, gemm_scratch_, L.idx_k_proj.type(), {buf_mixed_.get(), 0}, L.idx_k_proj.view,
                     {buf_idx_k_raw_.get(), 0}, T, hp_.idx_head_size, E);
            k_matmul(*ctx_, gemm_scratch_, L.wq.type(), {buf_mixed_.get(), 0}, L.wq.view,
                     {buf_q_full_.get(), 0}, T, q_dim_full, E);
            k_matmul(*ctx_, gemm_scratch_, L.wk.type(), {buf_mixed_.get(), 0}, L.wk.view,
                     {buf_k_qsa_.get(), 0}, T, kv_dim, E);
            k_matmul(*ctx_, gemm_scratch_, L.wv.type(), {buf_mixed_.get(), 0}, L.wv.view,
                     {buf_v_qsa_.get(), 0}, T, kv_dim, E);
            ctx_->memory_barrier();

            k_qsa_prepare_qkv_rope(*ctx_, {buf_q_full_.get(), 0}, {buf_k_qsa_.get(), 0}, {buf_v_qsa_.get(), 0},
                                   L.attn_q_norm.f32_view(), L.attn_k_norm.f32_view(), {buf_pos4d_.get(), 0},
                                   {buf_q_rope_.get(), 0}, {buf_qsa_gate_.get(), 0},
                                   {qc.k.get(), cache_->qsa_kv_slot_offset(il, slot)},
                                   {qc.v.get(), cache_->qsa_kv_slot_offset(il, slot)},
                                   hp_.head_dim, hp_.n_head, hp_.n_head_kv, T, kv_start, cache_->max_ctx(),
                                   hp_.rope_dim, hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                                   hp_.rope_freq_base, hp_.rms_eps);
            k_qsa_indexer_and_select(*ctx_, {buf_idx_k_raw_.get(), 0}, {buf_idx_q_raw_.get(), 0},
                                     L.idx_q_norm.f32_view(), L.idx_k_norm.f32_view(), {buf_pos4d_.get(), 0},
                                     {qc.idx_k_raw.get(), cache_->qsa_idx_raw_slot_offset(il, slot)},
                                     {qc.idx_pos.get(), cache_->qsa_idx_pos_slot_offset(il, slot)},
                                     {qc.idx_k_pool.get(), cache_->qsa_idx_pool_slot_offset(il, slot)},
                                     {buf_idx_q_prep_.get(), 0}, {buf_idx_scores_.get(), 0},
                                     {buf_sel_cells_.get(), 0}, {buf_sel_cnt_.get(), 0},
                                     hp_.idx_head_size, hp_.idx_n_head, T, kv_start, hp_.kpool, hp_.idx_top_k,
                                     hp_.idx_top_k + hp_.kpool, hp_.rope_dim,
                                     hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                                     hp_.rope_freq_base, hp_.rms_eps, use_sparse);
            ctx_->memory_barrier();

            float kq_scale = (hp_.f_attn_scale == 0.0f) ? (1.0f / std::sqrt(static_cast<float>(hp_.head_dim))) : hp_.f_attn_scale;
            k_qsa_flash_attn_gate(*ctx_, {buf_q_rope_.get(), 0}, {buf_qsa_gate_.get(), 0},
                                  {qc.k.get(), cache_->qsa_kv_slot_offset(il, slot)},
                                  {qc.v.get(), cache_->qsa_kv_slot_offset(il, slot)},
                                  {buf_sel_cells_.get(), 0}, {buf_sel_cnt_.get(), 0},
                                  {buf_attn_out_.get(), 0},
                                  hp_.head_dim, hp_.n_head, hp_.n_head_kv, T, kv_start, n_kv,
                                  hp_.idx_top_k + hp_.kpool, use_sparse, kq_scale);
            ctx_->memory_barrier();

            k_matmul(*ctx_, gemm_scratch_, L.wo.type(), {buf_attn_out_.get(), 0}, L.wo.view,
                     {buf_block_out_.get(), 0}, T, E, hp_.n_head * hp_.head_dim);
            ctx_->memory_barrier();
            flush_comp(ms_qsa);
        }

        // Fuse post-attention HC combine with FFN block's grouped RMSNorm
        MetalBufferView ffn_wn = L.hc_ffn_norm.f32_view();
        MetalBufferView xn_view{buf_xn_.get(), 0};
        if (!hc_skipped("pc")) {
            k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                                    nullptr, nullptr, &ffn_wn, &xn_view, E, HC, T, hp_.rms_eps);
            if (hc_duped("pc")) {
                k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                                        nullptr, nullptr, &ffn_wn, &xn_view, E, HC, T, hp_.rms_eps);
            }
        }
        ctx_->memory_barrier();
        hc_mark("post_combine.attn");
        hc_mark("round");

        // 2. MoE FFN block
        run_hc_mix({buf_res_hc_.get(), 0}, T, L.hc_ffn_norm, L.hc_ffn_down_inject,
                   L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, true, true, "ffn");
        flush_comp(ms_hc);

        bool has_sh = false;
        if (hp_.n_expert == 0) {
            uint32_t ff = static_cast<uint32_t>(L.ffn_up.info->ne[1]);
            k_matmul(*ctx_, gemm_scratch_, L.ffn_gate.type(), {buf_mixed_.get(), 0}, L.ffn_gate.view,
                     {buf_sh_gate_.get(), 0}, T, ff, E);
            k_matmul(*ctx_, gemm_scratch_, L.ffn_up.type(), {buf_mixed_.get(), 0}, L.ffn_up.view,
                     {buf_sh_up_.get(), 0}, T, ff, E);
            ctx_->memory_barrier();
            k_silu_mul(*ctx_, {buf_sh_gate_.get(), 0}, {buf_sh_up_.get(), 0}, {buf_sh_act_.get(), 0}, T * ff);
            ctx_->memory_barrier();
            k_matmul(*ctx_, gemm_scratch_, L.ffn_down.type(), {buf_sh_act_.get(), 0}, L.ffn_down.view,
                     {buf_block_out_.get(), 0}, T, E, ff);
            ctx_->memory_barrier();
        } else {
            has_sh = L.ffn_up_shexp.valid();
            bool sh_fused = has_sh && concurrent &&
                            (L.ffn_gate_shexp.type() == L.ffn_up_shexp.type()) &&
                            ((E & 255u) == 0u);
            // Large-T prefill: group tokens by expert so each expert weight block is
            // read once instead of once per (token, slot) selection.
            static const bool no_grouped_prefill = (std::getenv("NUOMI_NO_GROUPED_PREFILL") != nullptr);
            static const uint32_t grouped_moe_min = [] {
                const char* e = std::getenv("NUOMI_GROUPED_MOE_MIN");
                return e ? static_cast<uint32_t>(std::atoi(e)) : 9u;
            }();
            const bool use_prefill_grouped_moe =
                !no_grouped_prefill &&
                (T >= grouped_moe_min) && (T <= 2048u) && (hp_.n_expert > 0u) && (hp_.n_expert <= 512u) &&
                (hp_.n_expert_used <= 16u) && ((E & 255u) == 0u) && ((hp_.n_ff_exp & 255u) == 0u) &&
                !L.ffn_gate_up_exps.valid() && L.ffn_gate_exps.valid() && L.ffn_down_exps.valid() &&
                (L.ffn_gate_exps.type() == L.ffn_up_exps.type());

            k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_inp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_inp.view,
                     {buf_router_logits_.get(), 0}, T, hp_.n_expert, E);
            if (sh_fused) {
                k_gemv_gate_up_swiglu(*ctx_, L.ffn_gate_shexp.type(), {buf_mixed_.get(), 0},
                                      L.ffn_gate_shexp.view, L.ffn_up_shexp.view,
                                      {buf_sh_act_.get(), 0}, T, hp_.n_ff_shexp, E);
            } else if (has_sh) {
                k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_shexp.view,
                         {buf_sh_gate_.get(), 0}, T, hp_.n_ff_shexp, E);
                k_matmul(*ctx_, gemm_scratch_, L.ffn_up_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_up_shexp.view,
                         {buf_sh_up_.get(), 0}, T, hp_.n_ff_shexp, E);
            }
            if (has_sh) {
                k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_inp_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_inp_shexp.view,
                         {buf_sh_scalar_.get(), 0}, T, 1, E);
            }
            ctx_->memory_barrier();

            bool use_grouped_moe = (T >= 2u && T <= 4u && hp_.n_expert_used <= 16u &&
                                    (E & 255u) == 0u && (hp_.n_ff_exp & 255u) == 0u &&
                                    !L.ffn_gate_up_exps.valid() &&
                                    L.ffn_gate_exps.type() == L.ffn_up_exps.type());
            const bool use_moe_mm_decode = (T >= 5u && T <= 7u && moe_mm_decode_enabled() &&
                                            hp_.n_expert_used <= 16u && (E & 255u) == 0u &&
                                            (hp_.n_ff_exp & 255u) == 0u &&
                                            !L.ffn_gate_up_exps.valid() &&
                                            L.ffn_gate_exps.type() == L.ffn_up_exps.type() &&
                                            moe_mm_type_ok(L.ffn_gate_exps.type()) &&
                                            moe_mm_type_ok(L.ffn_down_exps.type()));
            // IQ3_S-only fused pair (shaders/nuomi_iq3s_moe.metal): one dispatch
            // for gate+up+SwiGLU and one for down+weighted, no split/silu/slots/
            // reduce. Opt-in until the whole-step numbers are settled.
            // Default on: the fused IQ3_S pair is 1.13x the generic expert GEMV
            // on the real distribution (test_moe_tile). 27/30 MoE layers are
            // IQ3_S gate/up + IQ3_S down; the rest fall back.
            static const bool iq3s_fused_env = (std::getenv("NUOMI_NO_MOE_IQ3S_FUSED") == nullptr);
            const bool use_iq3s_fused_moe = iq3s_fused_env &&
                (T >= 5u && T <= 8u) && hp_.n_expert_used <= 8u &&
                (E & 255u) == 0u && (hp_.n_ff_exp & 255u) == 0u &&
                !L.ffn_gate_up_exps.valid() &&
                L.ffn_gate_exps.valid() && L.ffn_up_exps.valid() && L.ffn_down_exps.valid() &&
                L.ffn_gate_exps.type() == L.ffn_up_exps.type() &&
                L.ffn_gate_exps.type() == GGMLType::IQ3_S &&
                L.ffn_down_exps.type() == GGMLType::IQ3_S;
            if (!use_iq3s_fused_moe && (use_prefill_grouped_moe || use_moe_mm_decode)) {
                k_moe_router_topk(*ctx_, {buf_router_logits_.get(), 0}, {buf_exp_ids_.get(), 0},
                                  {buf_exp_weights_.get(), 0}, hp_.n_expert, hp_.n_expert_used, T);
                ctx_->memory_barrier();
                k_moe_build_expert_groups(*ctx_, {buf_exp_ids_.get(), 0}, {buf_moe_uniq_.get(), 0},
                                          hp_.n_expert, hp_.n_expert_used, T);
            } else if (use_grouped_moe && !use_iq3s_fused_moe) {
                k_moe_router_topk_grouped(*ctx_, {buf_router_logits_.get(), 0}, {buf_exp_ids_.get(), 0},
                                          {buf_exp_weights_.get(), 0}, {buf_moe_uniq_.get(), 0},
                                          hp_.n_expert, hp_.n_expert_used, T);
            } else {
                k_moe_router_topk(*ctx_, {buf_router_logits_.get(), 0}, {buf_exp_ids_.get(), 0},
                                  {buf_exp_weights_.get(), 0}, hp_.n_expert, hp_.n_expert_used, T);
            }
            if (has_sh && !sh_fused) {
                k_silu_mul(*ctx_, {buf_sh_gate_.get(), 0}, {buf_sh_up_.get(), 0}, {buf_sh_act_.get(), 0}, T * hp_.n_ff_shexp);
            }
            ctx_->memory_barrier();
            flush_comp(ms_router_sh);

            const uint32_t ff = hp_.n_ff_exp;
            const uint32_t stride_dn = static_cast<uint32_t>(ggml_nbytes(L.ffn_down_exps.type(), ff, E));
            if (L.ffn_gate_up_exps.valid()) {
                const uint32_t stride_gu2 = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_up_exps.type(), E, 2 * ff));
                k_moe_expert_gemv(*ctx_, L.ffn_gate_up_exps.type(), {buf_mixed_.get(), 0}, L.ffn_gate_up_exps.view,
                                  {buf_exp_ids_.get(), 0}, {buf_moe_gate_up_.get(), 0},
                                  T, 2 * ff, E, hp_.n_expert_used, stride_gu2, false);
                if (has_sh) {
                    k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                             {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp);
                }
                ctx_->memory_barrier();
                k_split_2(*ctx_, {buf_moe_gate_up_.get(), 0}, {buf_moe_gate_.get(), 0}, {buf_moe_up_.get(), 0},
                          ff, ff, T * hp_.n_expert_used);
                ctx_->memory_barrier();
                k_silu_mul(*ctx_, {buf_moe_gate_.get(), 0}, {buf_moe_up_.get(), 0}, {buf_moe_act_.get(), 0},
                           T * hp_.n_expert_used * ff);
            } else if (L.ffn_gate_exps.type() == L.ffn_up_exps.type()) {
                const uint32_t stride_g = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_exps.type(), E, ff));
                if (use_prefill_grouped_moe) {
                    k_moe_gate_up_swiglu_grouped_x(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0},
                                                   L.ffn_gate_exps.view, L.ffn_up_exps.view,
                                                   {buf_moe_uniq_.get(), 0}, {buf_moe_act_.get(), 0},
                                                   T, ff, E, hp_.n_expert_used, hp_.n_expert, stride_g);
                } else if (use_grouped_moe) {
                    k_moe_gate_up_swiglu_grouped(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0},
                                                 L.ffn_gate_exps.view, L.ffn_up_exps.view,
                                                 {buf_moe_uniq_.get(), 0}, {buf_moe_act_.get(), 0},
                                                 T, ff, E, hp_.n_expert_used, stride_g);
                } else {
                    k_moe_gate_up_swiglu(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0},
                                         L.ffn_gate_exps.view, L.ffn_up_exps.view,
                                         {buf_exp_ids_.get(), 0}, {buf_moe_act_.get(), 0},
                                         T, ff, E, hp_.n_expert_used, stride_g);
                }
                if (has_sh) {
                    k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                             {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp);
                }
            } else {
                const uint32_t stride_g = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_exps.type(), E, ff));
                const uint32_t stride_u = static_cast<uint32_t>(ggml_nbytes(L.ffn_up_exps.type(), E, ff));
                k_moe_expert_gemv(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0}, L.ffn_gate_exps.view,
                                  {buf_exp_ids_.get(), 0}, {buf_moe_gate_.get(), 0},
                                  T, ff, E, hp_.n_expert_used, stride_g, false);
                k_moe_expert_gemv(*ctx_, L.ffn_up_exps.type(), {buf_mixed_.get(), 0}, L.ffn_up_exps.view,
                                  {buf_exp_ids_.get(), 0}, {buf_moe_up_.get(), 0},
                                  T, ff, E, hp_.n_expert_used, stride_u, false);
                if (has_sh) {
                    k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                             {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp);
                }
                ctx_->memory_barrier();
                k_silu_mul(*ctx_, {buf_moe_gate_.get(), 0}, {buf_moe_up_.get(), 0}, {buf_moe_act_.get(), 0},
                           T * hp_.n_expert_used * ff);
            }
            ctx_->memory_barrier();
            flush_comp(ms_moe_gu);
            if (use_prefill_grouped_moe) {
                k_moe_down_slots_grouped_x(*ctx_, L.ffn_down_exps.type(), {buf_moe_act_.get(), 0},
                                           L.ffn_down_exps.view, {buf_moe_uniq_.get(), 0},
                                           {buf_moe_slots_.get(), 0},
                                           T, E, ff, hp_.n_expert_used, stride_dn);
                ctx_->memory_barrier();
                k_moe_slots_reduce_weighted(*ctx_, {buf_moe_slots_.get(), 0}, {buf_exp_weights_.get(), 0},
                                            {buf_block_out_.get(), 0}, E, hp_.n_expert_used, T);
            } else if (use_grouped_moe && (T == 2u || T == 3u)) {
                k_moe_down_grouped(*ctx_, L.ffn_down_exps.type(), {buf_moe_act_.get(), 0}, L.ffn_down_exps.view,
                                   {buf_exp_weights_.get(), 0}, {buf_moe_uniq_.get(), 0}, {buf_block_out_.get(), 0},
                                   T, E, ff, hp_.n_expert_used, stride_dn);
            } else {
                k_moe_down_weighted(*ctx_, L.ffn_down_exps.type(), {buf_moe_act_.get(), 0}, L.ffn_down_exps.view,
                                    {buf_exp_ids_.get(), 0}, {buf_exp_weights_.get(), 0}, {buf_block_out_.get(), 0},
                                    T, E, ff, hp_.n_expert_used, stride_dn);
            }
            ctx_->memory_barrier();
            flush_comp(ms_moe_dn);
        }

        bool fuse_next_attn = (il + 1u < hp_.n_layer) && !hp_.is_ple(il + 1u);
        bool fuse_head_norm = (il + 1u == hp_.n_layer) && (T == 1u || all_logits);
        MetalBufferView sh_out_v{buf_sh_out_.get(), 0};
        MetalBufferView sh_sc_v{buf_sh_scalar_.get(), 0};
        MetalBufferView next_wn = fuse_next_attn
            ? layers_[il + 1u].hc_attn_norm.f32_view()
            : (fuse_head_norm ? hc_head_norm_.f32_view() : MetalBufferView{});
        if (!hc_skipped("pc")) {
            k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                                    has_sh ? &sh_out_v : nullptr, has_sh ? &sh_sc_v : nullptr,
                                    (fuse_next_attn || fuse_head_norm) ? &next_wn : nullptr,
                                    (fuse_next_attn || fuse_head_norm) ? &xn_view : nullptr,
                                    E, HC, T, hp_.rms_eps);
            if (hc_duped("pc")) {
                k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                                        has_sh ? &sh_out_v : nullptr, has_sh ? &sh_sc_v : nullptr,
                                        (fuse_next_attn || fuse_head_norm) ? &next_wn : nullptr,
                                        (fuse_next_attn || fuse_head_norm) ? &xn_view : nullptr,
                                        E, HC, T, hp_.rms_eps);
            }
        }
        ctx_->memory_barrier();
        flush_comp(ms_hc);
        xn_ready = fuse_next_attn;
        final_xn_ready = fuse_head_norm;
        // Pipeline: commit this layer and let the CPU encode the next one while the
        // GPU is already executing this chunk (MTLEvent keeps ordering).
        if (il + 1u < hp_.n_layer && (il + 1u) % 8u == 0u) ctx_->commit_and_continue(enc_concurrent);
    }

    // Final HC head mixer + output projection
    uint32_t t_off = all_logits ? 0u : (T - 1u);
    MetalBufferView res_slice{buf_res_hc_.get(), static_cast<size_t>(t_off) * HCD * sizeof(float)};
    run_hc_mix(res_slice, logits_T, hc_head_norm_, TensorRef{}, hc_head_down_, TensorRef{}, hc_head_up_, false, final_xn_ready, "head");
    flush_comp(ms_hc);

    k_matmul(*ctx_, gemm_scratch_, output_.type(), {buf_mixed_.get(), 0}, output_.view,
             {buf_logits_.get(), 0}, logits_T, hp_.n_vocab, E);
    if (compute_argmax) {
        ctx_->memory_barrier();
        k_argmax_rows(*ctx_, {buf_logits_.get(), 0}, {buf_argmax_v_.get(), 0},
                      {buf_argmax_i_.get(), 0}, {buf_argmax_out_.get(), 0}, hp_.n_vocab, logits_T);
    }

    ctx_->end_batch_and_wait();
    last_gpu_ms_ = ctx_->last_gpu_ms();
    if (comp_prof) {
        ms_out = last_gpu_ms_;
        double tot = ms_hc + ms_gdn + ms_qsa + ms_router_sh + ms_moe_gu + ms_moe_dn + ms_out;
        std::fprintf(stderr,
                     "[NUOMI][CompProf T=%u] HC=%.2f | GDN=%.2f | QSA=%.2f | Router+Sh=%.2f | MoE_gu=%.2f | MoE_dn=%.2f | Out=%.2f | Sum=%.2f ms\n",
                     T, ms_hc, ms_gdn, ms_qsa, ms_router_sh, ms_moe_gu, ms_moe_dn, ms_out, tot);
    }
    if (prof_hc && T == 8u) {
        static int hc_pass = 0;
        static const int hc_target = std::atoi(std::getenv("NUOMI_PROFILE_HC"));
        static std::unordered_map<std::string, HcStat> all_stats;
        for (const auto& kv : hc_stats) {
            all_stats[kv.first].ms += kv.second.ms;
            all_stats[kv.first].calls += kv.second.calls;
        }
        hc_stats.clear();
        if (++hc_pass == hc_target) {
            std::vector<std::pair<std::string, HcStat>> rows(all_stats.begin(), all_stats.end());
            std::sort(rows.begin(), rows.end(),
                      [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
            double tot = 0.0;
            for (const auto& r : rows) tot += r.second.ms;
            std::fprintf(stderr, "[NUOMI][HcProf T=8] isolated-serialized per call site (calls, ms, us/call):\n");
            for (const auto& r : rows) {
                std::fprintf(stderr, "  %-18s %4llu calls %8.2f ms  %7.1f us/call\n",
                             r.first.c_str(), (unsigned long long)r.second.calls,
                             r.second.ms, 1000.0 * r.second.ms / double(r.second.calls));
            }
            std::fprintf(stderr, "  %-18s %4s        %8.2f ms\n", "TOTAL", "", tot);
            all_stats.clear();
            hc_pass = 0;
        }
    }

    if (out_logits) {
        out_logits->resize(static_cast<size_t>(logits_T) * hp_.n_vocab);
        std::memcpy(out_logits->data(), buf_logits_->cpu_ptr, out_logits->size() * sizeof(float));
    }

    if (out_h_nextn) {
        out_h_nextn->resize(static_cast<size_t>(T) * HCD);
        std::memcpy(out_h_nextn->data(), buf_res_hc_->cpu_ptr, out_h_nextn->size() * sizeof(float));
    }

    cache_->set_seq_len(slot, n_kv);
    cache_->token_history(slot).insert(cache_->token_history(slot).end(), tokens.begin(), tokens.end());
}

void Qwen4ExpModel::prefill_slot(const std::vector<int32_t>& tokens, uint32_t slot) {
    forward_gpu_core(tokens, nullptr, nullptr, false, nullptr, nullptr, false, false, slot);
}

// One decode step for up to N independent sequences: tokens[i] is the next token
// for cache slot slots[i]. Weight-heavy projections are a single T<=8 matmul so
// the dense/output weights are read once; QSA/GDN/PLE state updates are launched
// per slot with T=1 against that slot's cache slice (no kernel changes needed).
void Qwen4ExpModel::forward_gpu_batch_decode(const std::vector<int32_t>& tokens,
                                             const std::vector<uint32_t>& slots,
                                             std::vector<float>* out_logits,
                                             bool compute_argmax) {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    if (T == 0 || tokens.size() != slots.size()) return;
    if (T > cache_->n_slots()) throw std::runtime_error("batch decode exceeds cache slots");
    ensure_work_buffers(T);
    ensure_logits_buffer(T);
    if (compute_argmax) ensure_argmax_buffers(T);

    const uint32_t E = hp_.n_embd;
    const uint32_t HC = hp_.hc_mult;
    const uint32_t HCD = E * HC;
    const uint32_t LR = hp_.hc_low_rank;
    const uint32_t key_dim = hp_.ssm_d_state * hp_.ssm_n_group;
    const uint32_t val_dim = hp_.ssm_d_state * hp_.ssm_dt_rank;
    const uint32_t conv_dim = key_dim * 2u + val_dim;
    const uint32_t qkv_dim = conv_dim + val_dim;
    const uint32_t d_inner = val_dim;
    const uint32_t max_ctx = cache_->max_ctx();
    const uint32_t max_pools = std::max<uint32_t>(1, max_ctx / std::max<uint32_t>(1, hp_.kpool));
    const uint32_t n_sel_max = hp_.idx_top_k + hp_.kpool;
    const uint32_t q_dim_full = 2u * hp_.n_head * hp_.head_dim;
    const uint32_t kv_dim = hp_.n_head_kv * hp_.head_dim;
    const uint32_t idx_q_dim = hp_.idx_n_head * hp_.idx_head_size;
    const float kq_scale = (hp_.f_attn_scale == 0.0f)
        ? (1.0f / std::sqrt(static_cast<float>(hp_.head_dim))) : hp_.f_attn_scale;

    auto row = [](const std::shared_ptr<MetalBuffer>& b, uint32_t t, uint32_t dim) {
        return MetalBufferView{b.get(), static_cast<size_t>(t) * dim * sizeof(float)};
    };
    auto off = [](const std::shared_ptr<MetalBuffer>& b, size_t bytes) {
        return MetalBufferView{b.get(), bytes};
    };

    // ids + per-slot absolute positions
    std::memcpy(buf_ids_->cpu_ptr, tokens.data(), T * sizeof(int32_t));
    std::vector<uint32_t> kv_starts(T);
    {
        auto* p4 = static_cast<int32_t*>(buf_pos4d_->cpu_ptr);
        auto* ps = static_cast<int32_t*>(buf_slot_ids_->cpu_ptr);
        auto* pk = static_cast<int32_t*>(buf_kv_starts_->cpu_ptr);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t slot = slots[t];
            kv_starts[t] = cache_->seq_len(slot);
            int32_t pos = static_cast<int32_t>(kv_starts[t]) + cache_->pos_offset(slot);
            p4[t * 4 + 0] = pos;
            p4[t * 4 + 1] = pos;
            p4[t * 4 + 2] = pos;
            p4[t * 4 + 3] = 0;
            ps[t] = static_cast<int32_t>(slot);
            pk[t] = static_cast<int32_t>(kv_starts[t]);
        }
    }

    // PLE row gather from each slot's own n-gram history.
    if (hp_.ple_n_heads > 0) {
        auto ple_rows = compute_ple_rows_batch(tokens, slots);
        const uint32_t pdim = hp_.ple_head_dim;
        float* dst_all = static_cast<float*>(buf_ple_emb_->cpu_ptr);
        const size_t rb = ggml_row_size(per_layer_tok_embd_.type(), pdim);
        const float pscale = ple_scale_;
        const uint8_t* base_ptr = per_layer_tok_embd_.info->ptr;
        const size_t n_rows = ple_rows.size();
        auto decode_one_ple = [&](size_t i) {
            float* dst = dst_all + i * pdim;
            const uint8_t* row_ptr = base_ptr + static_cast<size_t>(ple_rows[i]) * rb;
            if (per_layer_tok_embd_.type() == GGMLType::BF16) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(row_ptr);
                for (uint32_t d = 0; d < pdim; ++d) {
                    uint32_t u = static_cast<uint32_t>(src[d]) << 16;
                    float f; std::memcpy(&f, &u, sizeof(float));
                    dst[d] = (pscale == 1.0f) ? f : f * pscale;
                }
            } else {
                dequantize_row(per_layer_tok_embd_.type(), row_ptr, dst, pdim);
                if (pscale != 1.0f) for (uint32_t d = 0; d < pdim; ++d) dst[d] *= pscale;
            }
        };
        if (n_rows >= 8) MetalContext::parallel_for(n_rows, decode_one_ple);
        else for (size_t i = 0; i < n_rows; ++i) decode_one_ple(i);
    }

    const bool enc_concurrent = true; // batch decode benefits from overlapping per-slot state kernels
    const bool fused_m = true;        // generic-M paths are used for T>4
    // A/B escape hatch: the pre-batching per-slot state-kernel path.
    static const bool legacy_state = (std::getenv("NUOMI_BATCH_LEGACY") != nullptr);
    static const bool no_hc_fused = (std::getenv("NUOMI_NO_HC_FUSED") != nullptr);
    static const bool no_sh_fused = (std::getenv("NUOMI_NO_SH_FUSED") != nullptr);
    static const bool prof_env = (std::getenv("NUOMI_PROFILE_BATCH") != nullptr);
    static int prof_calls = 0;
    const bool comp_prof = prof_env && (++prof_calls == 3);
    double ms_hc = 0.0, ms_gdn = 0.0, ms_qsa = 0.0, ms_router_sh = 0.0, ms_moe_gu = 0.0, ms_moe_dn = 0.0, ms_out = 0.0;
    auto flush_comp = [&](double& acc) {
        if (!comp_prof) return;
        ctx_->end_batch_and_wait();
        acc += ctx_->last_gpu_ms();
        ctx_->begin_batch(enc_concurrent);
    };
    ctx_->begin_batch(enc_concurrent);

    k_gather_embd(*ctx_, tok_embd_.type(), tok_embd_.view, {buf_ids_.get(), 0}, {buf_embd_.get(), 0}, E, T, 1.0f);
    ctx_->memory_barrier();
    k_hc_init(*ctx_, {buf_embd_.get(), 0}, {buf_res_hc_.get(), 0}, E, HC, T);
    ctx_->memory_barrier();

    auto run_hc_mix = [&](const MetalBufferView& res_in, uint32_t n_tok,
                          const TensorRef& w_norm, const TensorRef& w_down_inj,
                          const TensorRef& w_down, const TensorRef& w_inj, const TensorRef& w_up,
                          bool has_inject, bool norm_already_done) {
        if (!norm_already_done) {
            k_hc_grouped_rmsnorm(*ctx_, res_in, w_norm.f32_view(), {buf_xn_.get(), 0}, E, HC, n_tok, hp_.rms_eps);
            ctx_->memory_barrier();
        }
        if (has_inject && w_down_inj.valid()) {
            if (fused_m && !no_hc_fused && n_tok <= 4u && (HCD & 255u) == 0u && HCD >= 1024u) {
                k_hc_down_inject_silu(*ctx_, w_down_inj.type(), {buf_xn_.get(), 0}, w_down_inj.view,
                                      {buf_lo_.get(), 0}, {buf_inject_.get(), 0}, n_tok, HCD, HC, LR, true);
            } else {
                k_matmul(*ctx_, gemm_scratch_, w_down_inj.type(), {buf_xn_.get(), 0}, w_down_inj.view,
                         {buf_lo_inj_.get(), 0}, n_tok, LR + HC, HCD, true);
                ctx_->memory_barrier();
                k_hc_split_down_inject_silu(*ctx_, {buf_lo_inj_.get(), 0}, {buf_lo_.get(), 0},
                                            {buf_inject_.get(), 0}, HC, LR, n_tok);
            }
        } else {
            k_matmul(*ctx_, gemm_scratch_, w_down.type(), {buf_xn_.get(), 0}, w_down.view,
                     {buf_lo_.get(), 0}, n_tok, LR, HCD, true);
            if (has_inject && w_inj.valid()) {
                k_matmul(*ctx_, gemm_scratch_, w_inj.type(), {buf_xn_.get(), 0}, w_inj.view,
                         {buf_inject_.get(), 0}, n_tok, HC, HCD, true);
            }
            ctx_->memory_barrier();
            k_hc_scale_silu(*ctx_, {buf_lo_.get(), 0}, {buf_lo_.get(), 0}, HC, LR, n_tok);
        }
        ctx_->memory_barrier();
        if (fused_m && !no_hc_fused && n_tok <= 4u && (LR & 255u) == 0u && LR > 0u) {
            k_hc_up_pre_gated_mean(*ctx_, w_up.type(), {buf_lo_.get(), 0}, w_up.view,
                                   {buf_xn_.get(), 0}, {buf_mixed_.get(), 0}, n_tok, E, HC, LR);
        } else {
            k_matmul(*ctx_, gemm_scratch_, w_up.type(), {buf_lo_.get(), 0}, w_up.view,
                     {buf_gate_.get(), 0}, n_tok, HCD, LR, true);
            ctx_->memory_barrier();
            k_hc_pre_gated_mean(*ctx_, {buf_xn_.get(), 0}, {buf_gate_.get(), 0}, {buf_mixed_.get(), 0}, E, HC, n_tok);
        }
        ctx_->memory_barrier();
    };

    bool xn_ready = false;
    bool final_xn_ready = false;

    for (uint32_t il = 0; il < hp_.n_layer; ++il) {
        const auto& L = layers_[il];

        if (hp_.is_ple(il)) {
            const uint32_t ple_in_dim = hp_.ple_head_dim * hp_.ple_n_heads;
            k_matmul(*ctx_, gemm_scratch_, L.ple_key.type(), {buf_ple_emb_.get(), 0}, L.ple_key.view,
                     {buf_ple_key_.get(), 0}, T, HCD, ple_in_dim, true);
            k_matmul(*ctx_, gemm_scratch_, L.ple_value.type(), {buf_ple_emb_.get(), 0}, L.ple_value.view,
                     {buf_ple_val_.get(), 0}, T, E, ple_in_dim, true);
            k_hc_grouped_rmsnorm(*ctx_, {buf_res_hc_.get(), 0}, L.ple_norm_query.f32_view(),
                                 {buf_ple_norm_q_.get(), 0}, E, HC, T, hp_.rms_eps);
            ctx_->memory_barrier();
            k_hc_grouped_rmsnorm(*ctx_, {buf_ple_key_.get(), 0}, L.ple_norm_key.f32_view(),
                                 {buf_ple_norm_k_.get(), 0}, E, HC, T, hp_.rms_eps);
            ctx_->memory_barrier();
            k_ple_signed_sqrt_gate(*ctx_, {buf_ple_norm_k_.get(), 0}, {buf_ple_norm_q_.get(), 0},
                                   {buf_ple_val_.get(), 0}, {buf_ple_gated_.get(), 0}, E, HC, T);
            ctx_->memory_barrier();
            k_hc_grouped_rmsnorm(*ctx_, {buf_ple_gated_.get(), 0}, L.ple_norm_conv.f32_view(),
                                 {buf_ple_conv_in_.get(), 0}, E, HC, T, hp_.rms_eps);
            ctx_->memory_barrier();
            if (legacy_state) {
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t slot = slots[t];
                    MetalBufferView hist{cache_->ple_conv_state().get(), cache_->ple_conv_slot_offset(slot)};
                    k_ple_dilated_conv1d_silu_add(*ctx_, row(buf_ple_conv_in_, t, HCD), row(buf_ple_gated_, t, HCD),
                                                  L.ple_conv1d.view, hist, row(buf_res_hc_, t, HCD),
                                                  E, HC, 1, hp_.ple_conv_kernel, hp_.ple_ngram_size,
                                                  L.ple_conv1d.type() == GGMLType::BF16, nullptr, false);
                }
            } else {
                const uint32_t ple_slot_stride = static_cast<uint32_t>(
                    cache_->ple_conv_state()->length / sizeof(float) / cache_->n_slots());
                k_ple_dilated_conv1d_silu_add_slots(*ctx_, {buf_ple_conv_in_.get(), 0}, {buf_ple_gated_.get(), 0},
                                                    L.ple_conv1d.view, {cache_->ple_conv_state().get(), 0},
                                                    {buf_res_hc_.get(), 0}, {buf_slot_ids_.get(), 0},
                                                    E, HC, T, hp_.ple_conv_kernel, hp_.ple_ngram_size,
                                                    L.ple_conv1d.type() == GGMLType::BF16, ple_slot_stride);
            }
            ctx_->memory_barrier();
            xn_ready = false;
        }

        run_hc_mix({buf_res_hc_.get(), 0}, T, L.hc_attn_norm, L.hc_attn_down_inject,
                   L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, true, xn_ready);
        xn_ready = false;
        flush_comp(ms_hc);

        if (hp_.is_recr(il)) {
            k_matmul(*ctx_, gemm_scratch_, L.wqkv_z.type(), {buf_mixed_.get(), 0}, L.wqkv_z.view,
                     {buf_qkvz_.get(), 0}, T, qkv_dim, E, true);
            k_matmul(*ctx_, gemm_scratch_, L.ssm_beta_alpha.type(), {buf_mixed_.get(), 0}, L.ssm_beta_alpha.view,
                     {buf_ba_.get(), 0}, T, 2 * hp_.ssm_dt_rank, E, true);
            ctx_->memory_barrier();

            auto& gc = cache_->gdn_layer(il);
            if (legacy_state) {
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t slot = slots[t];
                    MetalBufferView conv_s{gc.conv_state.get(), cache_->gdn_conv_slot_offset(il, slot)};
                    k_gdn_conv1d_silu_l2norm_fused(*ctx_, row(buf_qkvz_, t, qkv_dim), L.ssm_conv1d.f32_view(), conv_s,
                                                   row(buf_q_gdn_, t, hp_.ssm_n_group * hp_.ssm_d_state),
                                                   row(buf_k_gdn_, t, hp_.ssm_n_group * hp_.ssm_d_state),
                                                   row(buf_v_gdn_, t, val_dim),
                                                   conv_dim, 1, hp_.ssm_conv_kernel,
                                                   hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_d_state, hp_.ssm_dt_rank,
                                                   hp_.rms_eps, nullptr, false, qkv_dim);
                }
                ctx_->memory_barrier();
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t slot = slots[t];
                    MetalBufferView ssm_s{gc.ssm_state.get(), cache_->gdn_ssm_slot_offset(il, slot)};
                    k_gdn_recurrent_step_fused(*ctx_, row(buf_q_gdn_, t, hp_.ssm_n_group * hp_.ssm_d_state),
                                               row(buf_k_gdn_, t, hp_.ssm_n_group * hp_.ssm_d_state),
                                               row(buf_v_gdn_, t, val_dim),
                                               row(buf_ba_, t, 2 * hp_.ssm_dt_rank),
                                               L.ssm_dt.f32_view(), L.ssm_a.f32_view(), L.ssm_norm.f32_view(),
                                               row(buf_qkvz_, t, qkv_dim), ssm_s,
                                               row(buf_gdn_norm_, t, val_dim),
                                               hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_dt_rank, 1, hp_.rms_eps,
                                               nullptr, false, qkv_dim, conv_dim);
                }
            } else {
                const uint32_t n_slots = cache_->n_slots();
                const uint32_t conv_slot_stride = static_cast<uint32_t>(
                    gc.conv_state->length / sizeof(float) / n_slots);
                const uint32_t ssm_slot_stride = static_cast<uint32_t>(
                    gc.ssm_state->length / sizeof(float) / n_slots);
                k_gdn_conv1d_silu_l2norm_fused_slots(*ctx_, {buf_qkvz_.get(), 0}, L.ssm_conv1d.f32_view(),
                                                     {gc.conv_state.get(), 0},
                                                     {buf_q_gdn_.get(), 0}, {buf_k_gdn_.get(), 0}, {buf_v_gdn_.get(), 0},
                                                     {buf_slot_ids_.get(), 0},
                                                     conv_dim, T, hp_.ssm_conv_kernel,
                                                     hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_d_state, hp_.ssm_dt_rank,
                                                     hp_.rms_eps, qkv_dim, conv_slot_stride);
                ctx_->memory_barrier();
                k_gdn_recurrent_step_fused_slots(*ctx_, {buf_q_gdn_.get(), 0}, {buf_k_gdn_.get(), 0}, {buf_v_gdn_.get(), 0},
                                                 {buf_ba_.get(), 0}, L.ssm_dt.f32_view(), L.ssm_a.f32_view(),
                                                 L.ssm_norm.f32_view(), {buf_qkvz_.get(), 0},
                                                 {gc.ssm_state.get(), 0}, {buf_gdn_norm_.get(), 0},
                                                 {buf_slot_ids_.get(), 0},
                                                 hp_.ssm_d_state, hp_.ssm_n_group, hp_.ssm_dt_rank, T, hp_.rms_eps,
                                                 qkv_dim, conv_dim, ssm_slot_stride);
            }
            ctx_->memory_barrier();
            k_matmul(*ctx_, gemm_scratch_, L.ssm_out.type(), {buf_gdn_norm_.get(), 0}, L.ssm_out.view,
                     {buf_block_out_.get(), 0}, T, E, val_dim, true);
            ctx_->memory_barrier();
            flush_comp(ms_gdn);
        } else {
            auto& qc = cache_->qsa_layer(il);
            const uint32_t kpool = std::max<uint32_t>(1u, hp_.kpool);
            bool any_sparse = false;
            uint32_t max_pool_work = 0, max_n_pool = 0, min_n_kv = 0xFFFFFFFFu;
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t kv0 = kv_starts[t];
                const uint32_t n_kv_t = kv0 + 1u;
                any_sparse = any_sparse || (n_kv_t > hp_.idx_top_k + hp_.kpool);
                const uint32_t n_pool_t = n_kv_t / kpool;
                const uint32_t first_pool = kv0 / kpool;
                max_pool_work = std::max(max_pool_work, n_pool_t > first_pool ? n_pool_t - first_pool : 0u);
                max_n_pool = std::max(max_n_pool, n_pool_t);
                min_n_kv = std::min(min_n_kv, n_kv_t);
            }
            if (any_sparse) {
                k_matmul(*ctx_, gemm_scratch_, L.idx_q_proj.type(), {buf_mixed_.get(), 0}, L.idx_q_proj.view,
                         {buf_idx_q_raw_.get(), 0}, T, idx_q_dim, E, true);
            }
            k_matmul(*ctx_, gemm_scratch_, L.idx_k_proj.type(), {buf_mixed_.get(), 0}, L.idx_k_proj.view,
                     {buf_idx_k_raw_.get(), 0}, T, hp_.idx_head_size, E, true);
            k_matmul(*ctx_, gemm_scratch_, L.wq.type(), {buf_mixed_.get(), 0}, L.wq.view,
                     {buf_q_full_.get(), 0}, T, q_dim_full, E, true);
            k_matmul(*ctx_, gemm_scratch_, L.wk.type(), {buf_mixed_.get(), 0}, L.wk.view,
                     {buf_k_qsa_.get(), 0}, T, kv_dim, E, true);
            k_matmul(*ctx_, gemm_scratch_, L.wv.type(), {buf_mixed_.get(), 0}, L.wv.view,
                     {buf_v_qsa_.get(), 0}, T, kv_dim, E, true);
            ctx_->memory_barrier();

            if (legacy_state) {
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t slot = slots[t];
                    const uint32_t kv0 = kv_starts[t];
                    MetalBufferView kvk{qc.k.get(), cache_->qsa_kv_slot_offset(il, slot)};
                    MetalBufferView kvv{qc.v.get(), cache_->qsa_kv_slot_offset(il, slot)};
                    k_qsa_prepare_qkv_rope(*ctx_, row(buf_q_full_, t, q_dim_full), row(buf_k_qsa_, t, kv_dim),
                                           row(buf_v_qsa_, t, kv_dim), L.attn_q_norm.f32_view(), L.attn_k_norm.f32_view(),
                                           off(buf_pos4d_, static_cast<size_t>(t) * 4u * sizeof(int32_t)),
                                           row(buf_q_rope_, t, hp_.n_head * hp_.head_dim),
                                           row(buf_qsa_gate_, t, hp_.n_head * hp_.head_dim), kvk, kvv,
                                           hp_.head_dim, hp_.n_head, hp_.n_head_kv, 1, kv0, max_ctx,
                                           hp_.rope_dim, hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                                           hp_.rope_freq_base, hp_.rms_eps);
                }
                ctx_->memory_barrier();
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t slot = slots[t];
                    const uint32_t kv0 = kv_starts[t];
                    const bool use_sparse = ((kv0 + 1u) > hp_.idx_top_k + hp_.kpool);
                    k_qsa_indexer_and_select(*ctx_, row(buf_idx_k_raw_, t, hp_.idx_head_size),
                                             row(buf_idx_q_raw_, t, idx_q_dim),
                                             L.idx_q_norm.f32_view(), L.idx_k_norm.f32_view(),
                                             off(buf_pos4d_, static_cast<size_t>(t) * 4u * sizeof(int32_t)),
                                             off(qc.idx_k_raw, cache_->qsa_idx_raw_slot_offset(il, slot)),
                                             off(qc.idx_pos, cache_->qsa_idx_pos_slot_offset(il, slot)),
                                             off(qc.idx_k_pool, cache_->qsa_idx_pool_slot_offset(il, slot)),
                                             row(buf_idx_q_prep_, t, idx_q_dim),
                                             off(buf_idx_scores_, static_cast<size_t>(t) * max_pools * sizeof(float)),
                                             off(buf_sel_cells_, static_cast<size_t>(t) * n_sel_max * sizeof(int32_t)),
                                             off(buf_sel_cnt_, static_cast<size_t>(t) * sizeof(uint32_t)),
                                             hp_.idx_head_size, hp_.idx_n_head, 1, kv0, hp_.kpool, hp_.idx_top_k, n_sel_max,
                                             hp_.rope_dim, hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                                             hp_.rope_freq_base, hp_.rms_eps, use_sparse);
                }
                ctx_->memory_barrier();
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t slot = slots[t];
                    const uint32_t kv0 = kv_starts[t];
                    const uint32_t n_kv_t = kv0 + 1u;
                    const bool use_sparse = (n_kv_t > hp_.idx_top_k + hp_.kpool);
                    MetalBufferView kvk{qc.k.get(), cache_->qsa_kv_slot_offset(il, slot)};
                    MetalBufferView kvv{qc.v.get(), cache_->qsa_kv_slot_offset(il, slot)};
                    k_qsa_flash_attn_gate(*ctx_, row(buf_q_rope_, t, hp_.n_head * hp_.head_dim),
                                          row(buf_qsa_gate_, t, hp_.n_head * hp_.head_dim), kvk, kvv,
                                          off(buf_sel_cells_, static_cast<size_t>(t) * n_sel_max * sizeof(int32_t)),
                                          off(buf_sel_cnt_, static_cast<size_t>(t) * sizeof(uint32_t)),
                                          row(buf_attn_out_, t, hp_.n_head * hp_.head_dim),
                                          hp_.head_dim, hp_.n_head, hp_.n_head_kv, 1, kv0, n_kv_t, n_sel_max,
                                          use_sparse, kq_scale);
                }
            } else {
                const uint32_t n_slots = cache_->n_slots();
                const uint32_t kv_slot_stride = static_cast<uint32_t>(
                    qc.k->length / sizeof(uint16_t) / n_slots);
                const uint32_t raw_slot_stride = static_cast<uint32_t>(
                    qc.idx_k_raw->length / sizeof(float) / n_slots);
                const uint32_t pos_slot_stride = static_cast<uint32_t>(
                    qc.idx_pos->length / sizeof(int32_t) / n_slots);
                const uint32_t pool_slot_stride = static_cast<uint32_t>(
                    qc.idx_k_pool->length / sizeof(float) / n_slots);

                k_qsa_prepare_qkv_rope_slots(*ctx_, {buf_q_full_.get(), 0}, {buf_k_qsa_.get(), 0}, {buf_v_qsa_.get(), 0},
                                             L.attn_q_norm.f32_view(), L.attn_k_norm.f32_view(), {buf_pos4d_.get(), 0},
                                             {buf_q_rope_.get(), 0}, {buf_qsa_gate_.get(), 0},
                                             {qc.k.get(), 0}, {qc.v.get(), 0},
                                             {buf_slot_ids_.get(), 0}, {buf_kv_starts_.get(), 0},
                                             hp_.head_dim, hp_.n_head, hp_.n_head_kv, T, max_ctx,
                                             hp_.rope_dim, hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                                             hp_.rope_freq_base, hp_.rms_eps, kv_slot_stride);
                ctx_->memory_barrier(); // prepare writes q_rope/gate/KV consumed by indexer+flash

                k_qsa_indexer_and_select_slots(*ctx_, {buf_idx_k_raw_.get(), 0}, {buf_idx_q_raw_.get(), 0},
                                               L.idx_q_norm.f32_view(), L.idx_k_norm.f32_view(), {buf_pos4d_.get(), 0},
                                               {qc.idx_k_raw.get(), 0}, {qc.idx_pos.get(), 0}, {qc.idx_k_pool.get(), 0},
                                               {buf_idx_q_prep_.get(), 0}, {buf_idx_scores_.get(), 0},
                                               {buf_sel_cells_.get(), 0}, {buf_sel_cnt_.get(), 0},
                                               {buf_slot_ids_.get(), 0}, {buf_kv_starts_.get(), 0},
                                               hp_.idx_head_size, hp_.idx_n_head, T,
                                               hp_.kpool, hp_.idx_top_k, n_sel_max,
                                               hp_.rope_dim, hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                                               hp_.rope_freq_base, hp_.rms_eps, any_sparse,
                                               max_pool_work, max_n_pool,
                                               raw_slot_stride, pos_slot_stride, pool_slot_stride, max_pools);
                ctx_->memory_barrier(); // selection (sel_cells/sel_cnt) consumed by flash attention

                const bool use_4sg = (hp_.head_dim == 256u && min_n_kv >= 64u);
                k_qsa_flash_attn_gate_slots(*ctx_, {buf_q_rope_.get(), 0}, {buf_qsa_gate_.get(), 0},
                                            {qc.k.get(), 0}, {qc.v.get(), 0},
                                            {buf_sel_cells_.get(), 0}, {buf_sel_cnt_.get(), 0},
                                            {buf_attn_out_.get(), 0},
                                            {buf_slot_ids_.get(), 0}, {buf_kv_starts_.get(), 0},
                                            hp_.head_dim, hp_.n_head, hp_.n_head_kv, T,
                                            n_sel_max, hp_.idx_top_k + hp_.kpool,
                                            kq_scale, kv_slot_stride, use_4sg);
            }
            ctx_->memory_barrier();
            k_matmul(*ctx_, gemm_scratch_, L.wo.type(), {buf_attn_out_.get(), 0}, L.wo.view,
                     {buf_block_out_.get(), 0}, T, E, hp_.n_head * hp_.head_dim, true);
            ctx_->memory_barrier();
            flush_comp(ms_qsa);
        }

        MetalBufferView ffn_wn = L.hc_ffn_norm.f32_view();
        MetalBufferView xn_view{buf_xn_.get(), 0};
        k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                                nullptr, nullptr, &ffn_wn, &xn_view, E, HC, T, hp_.rms_eps);
        ctx_->memory_barrier();

        run_hc_mix({buf_res_hc_.get(), 0}, T, L.hc_ffn_norm, L.hc_ffn_down_inject,
                   L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, true, true);

        bool has_sh = false;
        if (hp_.n_expert == 0) {
            uint32_t ff = static_cast<uint32_t>(L.ffn_up.info->ne[1]);
            k_matmul(*ctx_, gemm_scratch_, L.ffn_gate.type(), {buf_mixed_.get(), 0}, L.ffn_gate.view,
                     {buf_sh_gate_.get(), 0}, T, ff, E, true);
            k_matmul(*ctx_, gemm_scratch_, L.ffn_up.type(), {buf_mixed_.get(), 0}, L.ffn_up.view,
                     {buf_sh_up_.get(), 0}, T, ff, E, true);
            ctx_->memory_barrier();
            k_silu_mul(*ctx_, {buf_sh_gate_.get(), 0}, {buf_sh_up_.get(), 0}, {buf_sh_act_.get(), 0}, T * ff);
            ctx_->memory_barrier();
            k_matmul(*ctx_, gemm_scratch_, L.ffn_down.type(), {buf_sh_act_.get(), 0}, L.ffn_down.view,
                     {buf_block_out_.get(), 0}, T, E, ff, true);
            ctx_->memory_barrier();
        } else {
            has_sh = L.ffn_up_shexp.valid();
            bool sh_fused = has_sh && fused_m && !no_sh_fused && T <= 4u &&
                            (L.ffn_gate_shexp.type() == L.ffn_up_shexp.type()) && ((E & 255u) == 0u);
            const uint32_t ff = hp_.n_ff_exp;

            k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_inp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_inp.view,
                     {buf_router_logits_.get(), 0}, T, hp_.n_expert, E, true);
            if (sh_fused) {
                k_gemv_gate_up_swiglu(*ctx_, L.ffn_gate_shexp.type(), {buf_mixed_.get(), 0},
                                      L.ffn_gate_shexp.view, L.ffn_up_shexp.view,
                                      {buf_sh_act_.get(), 0}, T, hp_.n_ff_shexp, E);
            } else if (has_sh) {
                k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_shexp.view,
                         {buf_sh_gate_.get(), 0}, T, hp_.n_ff_shexp, E, true);
                k_matmul(*ctx_, gemm_scratch_, L.ffn_up_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_up_shexp.view,
                         {buf_sh_up_.get(), 0}, T, hp_.n_ff_shexp, E, true);
            }
            if (has_sh) {
                k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_inp_shexp.type(), {buf_mixed_.get(), 0},
                         L.ffn_gate_inp_shexp.view, {buf_sh_scalar_.get(), 0}, T, 1, E, true);
            }
            ctx_->memory_barrier();

            bool use_grouped_moe = (T >= 2u && T <= 4u && hp_.n_expert_used <= 16u &&
                                    (E & 255u) == 0u && (hp_.n_ff_exp & 255u) == 0u &&
                                    !L.ffn_gate_up_exps.valid() &&
                                    L.ffn_gate_exps.type() == L.ffn_up_exps.type());
            if (use_grouped_moe) {
                k_moe_router_topk_grouped(*ctx_, {buf_router_logits_.get(), 0}, {buf_exp_ids_.get(), 0},
                                          {buf_exp_weights_.get(), 0}, {buf_moe_uniq_.get(), 0},
                                          hp_.n_expert, hp_.n_expert_used, T);
            } else {
                k_moe_router_topk(*ctx_, {buf_router_logits_.get(), 0}, {buf_exp_ids_.get(), 0},
                                  {buf_exp_weights_.get(), 0}, hp_.n_expert, hp_.n_expert_used, T);
            }
            if (has_sh && !sh_fused) {
                k_silu_mul(*ctx_, {buf_sh_gate_.get(), 0}, {buf_sh_up_.get(), 0}, {buf_sh_act_.get(), 0}, T * hp_.n_ff_shexp);
            }
            ctx_->memory_barrier();
            flush_comp(ms_router_sh);

            const uint32_t stride_dn = static_cast<uint32_t>(ggml_nbytes(L.ffn_down_exps.type(), ff, E));
            if (L.ffn_gate_up_exps.valid()) {
                const uint32_t stride_gu2 = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_up_exps.type(), E, 2 * ff));
                k_moe_expert_gemv(*ctx_, L.ffn_gate_up_exps.type(), {buf_mixed_.get(), 0}, L.ffn_gate_up_exps.view,
                                  {buf_exp_ids_.get(), 0}, {buf_moe_gate_up_.get(), 0},
                                  T, 2 * ff, E, hp_.n_expert_used, stride_gu2, false);
                if (has_sh) {
                    k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                             {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp, true);
                }
                ctx_->memory_barrier();
                k_split_2(*ctx_, {buf_moe_gate_up_.get(), 0}, {buf_moe_gate_.get(), 0}, {buf_moe_up_.get(), 0},
                          ff, ff, T * hp_.n_expert_used);
                ctx_->memory_barrier();
                k_silu_mul(*ctx_, {buf_moe_gate_.get(), 0}, {buf_moe_up_.get(), 0}, {buf_moe_act_.get(), 0},
                           T * hp_.n_expert_used * ff);
            } else if (L.ffn_gate_exps.type() == L.ffn_up_exps.type()) {
                const uint32_t stride_g = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_exps.type(), E, ff));
                if (use_grouped_moe) {
                    k_moe_gate_up_swiglu_grouped(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0},
                                                 L.ffn_gate_exps.view, L.ffn_up_exps.view,
                                                 {buf_moe_uniq_.get(), 0}, {buf_moe_act_.get(), 0},
                                                 T, ff, E, hp_.n_expert_used, stride_g);
                } else {
                    k_moe_gate_up_swiglu(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0},
                                         L.ffn_gate_exps.view, L.ffn_up_exps.view,
                                         {buf_exp_ids_.get(), 0}, {buf_moe_act_.get(), 0},
                                         T, ff, E, hp_.n_expert_used, stride_g);
                }
                if (has_sh) {
                    k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                             {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp, true);
                }
            } else {
                const uint32_t stride_g = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_exps.type(), E, ff));
                const uint32_t stride_u = static_cast<uint32_t>(ggml_nbytes(L.ffn_up_exps.type(), E, ff));
                k_moe_expert_gemv(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0}, L.ffn_gate_exps.view,
                                  {buf_exp_ids_.get(), 0}, {buf_moe_gate_.get(), 0},
                                  T, ff, E, hp_.n_expert_used, stride_g, false);
                k_moe_expert_gemv(*ctx_, L.ffn_up_exps.type(), {buf_mixed_.get(), 0}, L.ffn_up_exps.view,
                                  {buf_exp_ids_.get(), 0}, {buf_moe_up_.get(), 0},
                                  T, ff, E, hp_.n_expert_used, stride_u, false);
                if (has_sh) {
                    k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                             {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp, true);
                }
                ctx_->memory_barrier();
                k_silu_mul(*ctx_, {buf_moe_gate_.get(), 0}, {buf_moe_up_.get(), 0}, {buf_moe_act_.get(), 0},
                           T * hp_.n_expert_used * ff);
            }
            ctx_->memory_barrier();
            flush_comp(ms_moe_gu);
            if (use_grouped_moe && (T == 2u || T == 3u)) {
                k_moe_down_grouped(*ctx_, L.ffn_down_exps.type(), {buf_moe_act_.get(), 0}, L.ffn_down_exps.view,
                                   {buf_exp_weights_.get(), 0}, {buf_moe_uniq_.get(), 0}, {buf_block_out_.get(), 0},
                                   T, E, ff, hp_.n_expert_used, stride_dn);
            } else {
                k_moe_down_weighted(*ctx_, L.ffn_down_exps.type(), {buf_moe_act_.get(), 0}, L.ffn_down_exps.view,
                                    {buf_exp_ids_.get(), 0}, {buf_exp_weights_.get(), 0}, {buf_block_out_.get(), 0},
                                    T, E, ff, hp_.n_expert_used, stride_dn);
            }
            ctx_->memory_barrier();
            flush_comp(ms_moe_dn);
        }

        bool fuse_next_attn = (il + 1u < hp_.n_layer) && !hp_.is_ple(il + 1u);
        bool fuse_head_norm = (il + 1u == hp_.n_layer);
        MetalBufferView sh_out_v{buf_sh_out_.get(), 0};
        MetalBufferView sh_sc_v{buf_sh_scalar_.get(), 0};
        MetalBufferView next_wn = fuse_next_attn
            ? layers_[il + 1u].hc_attn_norm.f32_view()
            : (fuse_head_norm ? hc_head_norm_.f32_view() : MetalBufferView{});
        k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                                has_sh ? &sh_out_v : nullptr, has_sh ? &sh_sc_v : nullptr,
                                (fuse_next_attn || fuse_head_norm) ? &next_wn : nullptr,
                                (fuse_next_attn || fuse_head_norm) ? &xn_view : nullptr,
                                E, HC, T, hp_.rms_eps);
        ctx_->memory_barrier();
        xn_ready = fuse_next_attn;
        final_xn_ready = fuse_head_norm;
        flush_comp(ms_hc);
    }

    run_hc_mix({buf_res_hc_.get(), 0}, T, hc_head_norm_, TensorRef{}, hc_head_down_, TensorRef{}, hc_head_up_, false, final_xn_ready);
    flush_comp(ms_hc);

    k_matmul(*ctx_, gemm_scratch_, output_.type(), {buf_mixed_.get(), 0}, output_.view,
             {buf_logits_.get(), 0}, T, hp_.n_vocab, E, true);
    if (compute_argmax) {
        ctx_->memory_barrier();
        k_argmax_rows(*ctx_, {buf_logits_.get(), 0}, {buf_argmax_v_.get(), 0},
                      {buf_argmax_i_.get(), 0}, {buf_argmax_out_.get(), 0}, hp_.n_vocab, T);
    }

    ctx_->end_batch_and_wait();
    last_gpu_ms_ = ctx_->last_gpu_ms();
    if (comp_prof) {
        ms_out = last_gpu_ms_;
        double tot = ms_hc + ms_gdn + ms_qsa + ms_router_sh + ms_moe_gu + ms_moe_dn + ms_out;
        std::fprintf(stderr,
                     "[NUOMI][BatchProf T=%u] HC=%.2f | GDN=%.2f | QSA=%.2f | Router+Sh=%.2f | MoE_gu=%.2f | MoE_dn=%.2f | Out=%.2f | Sum=%.2f ms\n",
                     T, ms_hc, ms_gdn, ms_qsa, ms_router_sh, ms_moe_gu, ms_moe_dn, ms_out, tot);
    }

    if (out_logits) {
        out_logits->resize(static_cast<size_t>(T) * hp_.n_vocab);
        std::memcpy(out_logits->data(), buf_logits_->cpu_ptr, out_logits->size() * sizeof(float));
    }

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t slot = slots[t];
        cache_->set_seq_len(slot, cache_->seq_len(slot) + 1u);
        cache_->token_history(slot).push_back(tokens[t]);
    }
}

void Qwen4ExpModel::forward_mtp_gpu(int32_t token,
                                    const std::vector<float>& h_nextn,
                                    int32_t pos,
                                    std::vector<float>& out_logits,
                                    std::vector<float>& out_next_h) {
    forward_mtp_gpu_batch({token}, h_nextn.data(), pos, true, &out_next_h);
    out_logits.resize(hp_.n_vocab);
    std::memcpy(out_logits.data(), buf_logits_->cpu_ptr, hp_.n_vocab * sizeof(float));
}

void Qwen4ExpModel::encode_mtp_gpu_step(const MetalBufferView& ids_view,
                                         const MetalBufferView& pos4d_view,
                                         const MetalBufferView& h_in_view,
                                         uint32_t T,
                                         uint32_t kv_start,
                                         bool compute_logits,
                                         bool compute_argmax,
                                         const MetalBufferView& argmax_out_view,
                                         bool concurrent) {
    const uint32_t il = hp_.n_layer;
    const auto& L = layers_[il];
    const uint32_t E = hp_.n_embd;
    const uint32_t HC = hp_.hc_mult;
    const uint32_t HCD = E * HC;
    const uint32_t LR = hp_.hc_low_rank;
    const uint32_t n_kv = kv_start + T;

    k_gather_embd(*ctx_, tok_embd_.type(), tok_embd_.view, ids_view, {buf_embd_.get(), 0}, E, T, 1.0f);
    ctx_->memory_barrier();
    k_rmsnorm(*ctx_, {buf_embd_.get(), 0}, L.nextn_enorm.f32_view(), {buf_mtp_enorm_.get(), 0}, E, T, hp_.rms_eps);
    k_rmsnorm(*ctx_, h_in_view, L.nextn_hnorm.f32_view(), {buf_mtp_hnorm_.get(), 0}, HCD, T, hp_.rms_eps);
    ctx_->memory_barrier();
    k_build_mtp_eh_input(*ctx_, {buf_mtp_enorm_.get(), 0}, {buf_mtp_hnorm_.get(), 0}, {buf_mtp_eh_.get(), 0}, E, HC, T);
    ctx_->memory_barrier();
    k_matmul(*ctx_, gemm_scratch_, L.nextn_eh_proj.type(), {buf_mtp_eh_.get(), 0}, L.nextn_eh_proj.view,
             {buf_res_hc_.get(), 0}, T * HC, E, 2 * E);
    ctx_->memory_barrier();

    auto run_hc_mix_mtp = [&](const MetalBufferView& res_in, uint32_t n_tok,
                              const TensorRef& w_norm, const TensorRef& w_down_inj,
                              const TensorRef& w_down, const TensorRef& w_inj, const TensorRef& w_up,
                              bool has_inject, bool norm_already_done) {
        if (!norm_already_done) {
            k_hc_grouped_rmsnorm(*ctx_, res_in, w_norm.f32_view(), {buf_xn_.get(), 0},
                                 E, HC, n_tok, hp_.rms_eps);
            ctx_->memory_barrier();
        }
        if (has_inject && w_down_inj.valid()) {
            if (concurrent && (HCD & 255u) == 0u && HCD >= 1024u) {
                k_hc_down_inject_silu(*ctx_, w_down_inj.type(), {buf_xn_.get(), 0}, w_down_inj.view,
                                      {buf_lo_.get(), 0}, {buf_inject_.get(), 0}, n_tok, HCD, HC, LR, true);
            } else {
                k_matmul(*ctx_, gemm_scratch_, w_down_inj.type(), {buf_xn_.get(), 0}, w_down_inj.view,
                         {buf_lo_inj_.get(), 0}, n_tok, LR + HC, HCD);
                ctx_->memory_barrier();
                k_hc_split_down_inject_silu(*ctx_, {buf_lo_inj_.get(), 0}, {buf_lo_.get(), 0},
                                            {buf_inject_.get(), 0}, HC, LR, n_tok);
            }
        } else {
            if (concurrent && (HCD & 255u) == 0u && HCD >= 1024u && !has_inject) {
                k_hc_down_inject_silu(*ctx_, w_down.type(), {buf_xn_.get(), 0}, w_down.view,
                                      {buf_lo_.get(), 0}, {buf_lo_.get(), 0}, n_tok, HCD, HC, LR, false);
            } else {
                k_matmul(*ctx_, gemm_scratch_, w_down.type(), {buf_xn_.get(), 0}, w_down.view,
                         {buf_lo_.get(), 0}, n_tok, LR, HCD);
                ctx_->memory_barrier();
                k_hc_scale_silu(*ctx_, {buf_lo_.get(), 0}, {buf_lo_.get(), 0}, HC, LR, n_tok);
                (void)w_inj;
            }
        }
        ctx_->memory_barrier();
        if (concurrent && (LR & 255u) == 0u && LR > 0u) {
            k_hc_up_pre_gated_mean(*ctx_, w_up.type(), {buf_lo_.get(), 0}, w_up.view,
                                   {buf_xn_.get(), 0}, {buf_mixed_.get(), 0}, n_tok, E, HC, LR);
        } else {
            k_matmul(*ctx_, gemm_scratch_, w_up.type(), {buf_lo_.get(), 0}, w_up.view,
                     {buf_gate_.get(), 0}, n_tok, HCD, LR);
            ctx_->memory_barrier();
            k_hc_pre_gated_mean(*ctx_, {buf_xn_.get(), 0}, {buf_gate_.get(), 0}, {buf_mixed_.get(), 0},
                                E, HC, n_tok);
        }
        ctx_->memory_barrier();
    };

    run_hc_mix_mtp({buf_res_hc_.get(), 0}, T, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, true, false);

    auto& qc = cache_->qsa_layer(il);
    uint32_t q_dim_full = 2 * hp_.n_head * hp_.head_dim;
    uint32_t kv_dim     = hp_.n_head_kv * hp_.head_dim;
    uint32_t idx_q_dim  = hp_.idx_n_head * hp_.idx_head_size;
    bool use_sparse = (n_kv > hp_.idx_top_k + hp_.kpool);

    if (use_sparse) {
        k_matmul(*ctx_, gemm_scratch_, L.idx_q_proj.type(), {buf_mixed_.get(), 0}, L.idx_q_proj.view,
                 {buf_idx_q_raw_.get(), 0}, T, idx_q_dim, E);
    }
    k_matmul(*ctx_, gemm_scratch_, L.idx_k_proj.type(), {buf_mixed_.get(), 0}, L.idx_k_proj.view,
             {buf_idx_k_raw_.get(), 0}, T, hp_.idx_head_size, E);
    k_matmul(*ctx_, gemm_scratch_, L.wq.type(), {buf_mixed_.get(), 0}, L.wq.view,
             {buf_q_full_.get(), 0}, T, q_dim_full, E);
    k_matmul(*ctx_, gemm_scratch_, L.wk.type(), {buf_mixed_.get(), 0}, L.wk.view,
             {buf_k_qsa_.get(), 0}, T, kv_dim, E);
    k_matmul(*ctx_, gemm_scratch_, L.wv.type(), {buf_mixed_.get(), 0}, L.wv.view,
             {buf_v_qsa_.get(), 0}, T, kv_dim, E);
    ctx_->memory_barrier();

    k_qsa_prepare_qkv_rope(*ctx_, {buf_q_full_.get(), 0}, {buf_k_qsa_.get(), 0}, {buf_v_qsa_.get(), 0},
                           L.attn_q_norm.f32_view(), L.attn_k_norm.f32_view(), pos4d_view,
                           {buf_q_rope_.get(), 0}, {buf_qsa_gate_.get(), 0},
                           {qc.k.get(), 0}, {qc.v.get(), 0},
                           hp_.head_dim, hp_.n_head, hp_.n_head_kv, T, kv_start, cache_->max_ctx(),
                           hp_.rope_dim, hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                           hp_.rope_freq_base, hp_.rms_eps);
    k_qsa_indexer_and_select(*ctx_, {buf_idx_k_raw_.get(), 0}, {buf_idx_q_raw_.get(), 0},
                             L.idx_q_norm.f32_view(), L.idx_k_norm.f32_view(), pos4d_view,
                             {qc.idx_k_raw.get(), 0}, {qc.idx_pos.get(), 0}, {qc.idx_k_pool.get(), 0},
                             {buf_idx_q_prep_.get(), 0}, {buf_idx_scores_.get(), 0},
                             {buf_sel_cells_.get(), 0}, {buf_sel_cnt_.get(), 0},
                             hp_.idx_head_size, hp_.idx_n_head, T, kv_start, hp_.kpool, hp_.idx_top_k,
                             hp_.idx_top_k + hp_.kpool, hp_.rope_dim,
                             hp_.rope_sections[0], hp_.rope_sections[1], hp_.rope_sections[2],
                             hp_.rope_freq_base, hp_.rms_eps, use_sparse);
    ctx_->memory_barrier();

    float kq_scale = (hp_.f_attn_scale == 0.0f) ? (1.0f / std::sqrt(static_cast<float>(hp_.head_dim))) : hp_.f_attn_scale;
    k_qsa_flash_attn_gate(*ctx_, {buf_q_rope_.get(), 0}, {buf_qsa_gate_.get(), 0},
                          {qc.k.get(), 0}, {qc.v.get(), 0},
                          {buf_sel_cells_.get(), 0}, {buf_sel_cnt_.get(), 0},
                          {buf_attn_out_.get(), 0},
                          hp_.head_dim, hp_.n_head, hp_.n_head_kv, T, kv_start, n_kv,
                          hp_.idx_top_k + hp_.kpool, use_sparse, kq_scale);
    ctx_->memory_barrier();

    k_matmul(*ctx_, gemm_scratch_, L.wo.type(), {buf_attn_out_.get(), 0}, L.wo.view,
             {buf_block_out_.get(), 0}, T, E, hp_.n_head * hp_.head_dim);
    ctx_->memory_barrier();

    MetalBufferView ffn_wn = L.hc_ffn_norm.f32_view();
    MetalBufferView xn_view{buf_xn_.get(), 0};
    k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                            nullptr, nullptr, &ffn_wn, &xn_view, E, HC, T, hp_.rms_eps);
    ctx_->memory_barrier();

    run_hc_mix_mtp({buf_res_hc_.get(), 0}, T, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, true, true);
    bool has_sh = false;
    if (hp_.n_expert == 0) {
        uint32_t ff = static_cast<uint32_t>(L.ffn_up.info->ne[1]);
        k_matmul(*ctx_, gemm_scratch_, L.ffn_gate.type(), {buf_mixed_.get(), 0}, L.ffn_gate.view,
                 {buf_sh_gate_.get(), 0}, T, ff, E);
        k_matmul(*ctx_, gemm_scratch_, L.ffn_up.type(), {buf_mixed_.get(), 0}, L.ffn_up.view,
                 {buf_sh_up_.get(), 0}, T, ff, E);
        ctx_->memory_barrier();
        k_silu_mul(*ctx_, {buf_sh_gate_.get(), 0}, {buf_sh_up_.get(), 0}, {buf_sh_act_.get(), 0}, T * ff);
        ctx_->memory_barrier();
        k_matmul(*ctx_, gemm_scratch_, L.ffn_down.type(), {buf_sh_act_.get(), 0}, L.ffn_down.view,
                 {buf_block_out_.get(), 0}, T, E, ff);
        ctx_->memory_barrier();
    } else {
        has_sh = L.ffn_up_shexp.valid();
        bool sh_fused = has_sh && concurrent &&
                        (L.ffn_gate_shexp.type() == L.ffn_up_shexp.type()) &&
                        ((E & 255u) == 0u);
        k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_inp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_inp.view,
                 {buf_router_logits_.get(), 0}, T, hp_.n_expert, E);
        if (sh_fused) {
            k_gemv_gate_up_swiglu(*ctx_, L.ffn_gate_shexp.type(), {buf_mixed_.get(), 0},
                                  L.ffn_gate_shexp.view, L.ffn_up_shexp.view,
                                  {buf_sh_act_.get(), 0}, T, hp_.n_ff_shexp, E);
        } else if (has_sh) {
            k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_shexp.view,
                     {buf_sh_gate_.get(), 0}, T, hp_.n_ff_shexp, E);
            k_matmul(*ctx_, gemm_scratch_, L.ffn_up_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_up_shexp.view,
                     {buf_sh_up_.get(), 0}, T, hp_.n_ff_shexp, E);
        }
        if (has_sh) {
            k_matmul(*ctx_, gemm_scratch_, L.ffn_gate_inp_shexp.type(), {buf_mixed_.get(), 0}, L.ffn_gate_inp_shexp.view,
                     {buf_sh_scalar_.get(), 0}, T, 1, E);
        }
        ctx_->memory_barrier();

        bool use_grouped_moe = (T >= 2u && T <= 4u && hp_.n_expert_used <= 16u &&
                                (E & 255u) == 0u && (hp_.n_ff_exp & 255u) == 0u &&
                                !L.ffn_gate_up_exps.valid() &&
                                L.ffn_gate_exps.type() == L.ffn_up_exps.type());
        if (use_grouped_moe) {
            k_moe_router_topk_grouped(*ctx_, {buf_router_logits_.get(), 0}, {buf_exp_ids_.get(), 0},
                                      {buf_exp_weights_.get(), 0}, {buf_moe_uniq_.get(), 0},
                                      hp_.n_expert, hp_.n_expert_used, T);
        } else {
            k_moe_router_topk(*ctx_, {buf_router_logits_.get(), 0}, {buf_exp_ids_.get(), 0},
                              {buf_exp_weights_.get(), 0}, hp_.n_expert, hp_.n_expert_used, T);
        }
        if (has_sh && !sh_fused) {
            k_silu_mul(*ctx_, {buf_sh_gate_.get(), 0}, {buf_sh_up_.get(), 0}, {buf_sh_act_.get(), 0}, T * hp_.n_ff_shexp);
        }
        ctx_->memory_barrier();

        const uint32_t ff = hp_.n_ff_exp;
        const uint32_t stride_dn = static_cast<uint32_t>(ggml_nbytes(L.ffn_down_exps.type(), ff, E));
        if (L.ffn_gate_exps.type() == L.ffn_up_exps.type()) {
            const uint32_t stride_g = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_exps.type(), E, ff));
            if (use_grouped_moe) {
                k_moe_gate_up_swiglu_grouped(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0},
                                             L.ffn_gate_exps.view, L.ffn_up_exps.view,
                                             {buf_moe_uniq_.get(), 0}, {buf_moe_act_.get(), 0},
                                             T, ff, E, hp_.n_expert_used, stride_g);
            } else {
                k_moe_gate_up_swiglu(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0},
                                     L.ffn_gate_exps.view, L.ffn_up_exps.view,
                                     {buf_exp_ids_.get(), 0}, {buf_moe_act_.get(), 0},
                                     T, ff, E, hp_.n_expert_used, stride_g);
            }
            if (has_sh) {
                k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                         {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp);
            }
        } else {
            const uint32_t stride_g = static_cast<uint32_t>(ggml_nbytes(L.ffn_gate_exps.type(), E, ff));
            const uint32_t stride_u = static_cast<uint32_t>(ggml_nbytes(L.ffn_up_exps.type(), E, ff));
            k_moe_expert_gemv(*ctx_, L.ffn_gate_exps.type(), {buf_mixed_.get(), 0}, L.ffn_gate_exps.view,
                              {buf_exp_ids_.get(), 0}, {buf_moe_gate_.get(), 0}, T, ff, E, hp_.n_expert_used, stride_g, false);
            k_moe_expert_gemv(*ctx_, L.ffn_up_exps.type(), {buf_mixed_.get(), 0}, L.ffn_up_exps.view,
                              {buf_exp_ids_.get(), 0}, {buf_moe_up_.get(), 0}, T, ff, E, hp_.n_expert_used, stride_u, false);
            if (has_sh) {
                k_matmul(*ctx_, gemm_scratch_, L.ffn_down_shexp.type(), {buf_sh_act_.get(), 0}, L.ffn_down_shexp.view,
                         {buf_sh_out_.get(), 0}, T, E, hp_.n_ff_shexp);
            }
            ctx_->memory_barrier();
            k_silu_mul(*ctx_, {buf_moe_gate_.get(), 0}, {buf_moe_up_.get(), 0}, {buf_moe_act_.get(), 0}, T * hp_.n_expert_used * ff);
        }
        ctx_->memory_barrier();
        if (use_grouped_moe && (T == 2u || T == 3u)) {
            k_moe_down_grouped(*ctx_, L.ffn_down_exps.type(), {buf_moe_act_.get(), 0}, L.ffn_down_exps.view,
                               {buf_exp_weights_.get(), 0}, {buf_moe_uniq_.get(), 0}, {buf_block_out_.get(), 0},
                               T, E, ff, hp_.n_expert_used, stride_dn);
        } else {
            k_moe_down_weighted(*ctx_, L.ffn_down_exps.type(), {buf_moe_act_.get(), 0}, L.ffn_down_exps.view,
                                {buf_exp_ids_.get(), 0}, {buf_exp_weights_.get(), 0}, {buf_block_out_.get(), 0},
                                T, E, ff, hp_.n_expert_used, stride_dn);
        }
        ctx_->memory_barrier();
    }

    MetalBufferView sh_out_v{buf_sh_out_.get(), 0};
    MetalBufferView sh_sc_v{buf_sh_scalar_.get(), 0};
    k_hc_post_combine_fused(*ctx_, {buf_res_hc_.get(), 0}, {buf_block_out_.get(), 0}, {buf_inject_.get(), 0},
                            has_sh ? &sh_out_v : nullptr, has_sh ? &sh_sc_v : nullptr,
                            nullptr, nullptr, E, HC, T, hp_.rms_eps);
    ctx_->memory_barrier();

    if (compute_logits) {
        MetalBufferView res_last{buf_res_hc_.get(), static_cast<size_t>(T - 1) * HCD * sizeof(float)};
        run_hc_mix_mtp(res_last, 1, L.nextn_hc_head_norm, TensorRef{}, L.nextn_hc_head_down, TensorRef{}, L.nextn_hc_head_up, false, false);
        k_matmul(*ctx_, gemm_scratch_, output_.type(), {buf_mixed_.get(), 0}, output_.view,
                 {buf_logits_.get(), 0}, 1, hp_.n_vocab, E);
        if (compute_argmax) {
            ctx_->memory_barrier();
            k_argmax_rows(*ctx_, {buf_logits_.get(), 0}, {buf_argmax_v_.get(), 0},
                          {buf_argmax_i_.get(), 0}, argmax_out_view, hp_.n_vocab, 1);
        }
    }
}

void Qwen4ExpModel::forward_mtp_gpu_batch(const std::vector<int32_t>& tokens,
                                          const float* h_nextn_all,
                                          int32_t pos_start,
                                          bool compute_logits,
                                          std::vector<float>* out_next_h,
                                          bool compute_argmax,
                                          const MetalBufferView* h_nextn_gpu) {
    if (!hp_.has_mtp()) {
        throw std::runtime_error("Model has no MTP layer (blk." + std::to_string(hp_.n_layer) + ")");
    }
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    if (T == 0) return;

    ensure_work_buffers(T);
    if (compute_logits) ensure_logits_buffer(1);
    if (compute_argmax) ensure_argmax_buffers(1);
    const uint32_t HCD = hp_.n_embd * hp_.hc_mult;
    const uint32_t kv_start = cache_->mtp_seq_len();
    const uint32_t n_kv = kv_start + T;

    std::memcpy(buf_ids_->cpu_ptr, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t));
    auto* p4 = static_cast<int32_t*>(buf_pos4d_->cpu_ptr);
    for (uint32_t t = 0; t < T; ++t) {
        int32_t p = pos_start + static_cast<int32_t>(t);
        p4[t * 4 + 0] = p; p4[t * 4 + 1] = p; p4[t * 4 + 2] = p; p4[t * 4 + 3] = 0;
    }
    const MetalBufferView h_in_view = (h_nextn_gpu && h_nextn_gpu->buf)
        ? *h_nextn_gpu
        : MetalBufferView{buf_h_nextn_.get(), 0};
    if ((!h_nextn_gpu || !h_nextn_gpu->buf) && h_nextn_all) {
        std::memcpy(buf_h_nextn_->cpu_ptr, h_nextn_all, static_cast<size_t>(T) * HCD * sizeof(float));
    }

    const bool concurrent = (T < 8u);
    ctx_->begin_batch(concurrent && !use_serial_encoder());
    encode_mtp_gpu_step({buf_ids_.get(), 0}, {buf_pos4d_.get(), 0}, h_in_view,
                        T, kv_start, compute_logits, compute_argmax, {buf_argmax_out_.get(), 0}, concurrent);
    ctx_->end_batch_and_wait();
    last_gpu_ms_ = ctx_->last_gpu_ms();

    if (out_next_h) {
        out_next_h->resize(HCD);
        std::memcpy(out_next_h->data(),
                    static_cast<const float*>(buf_res_hc_->cpu_ptr) + static_cast<size_t>(T - 1) * HCD,
                    HCD * sizeof(float));
    }
    cache_->set_mtp_seq_len(n_kv);
}

void Qwen4ExpModel::forward_mtp_gpu_chain(const std::vector<int32_t>& sync_toks,
                                          int32_t pos_start,
                                          uint32_t n_drafts,
                                          const MetalBufferView& h_nextn_gpu,
                                          std::vector<int32_t>& out_draft_toks,
                                          uint32_t& out_mtp_kv_after_sync) {
    if (!hp_.has_mtp()) {
        throw std::runtime_error("Model has no MTP layer (blk." + std::to_string(hp_.n_layer) + ")");
    }
    const uint32_t sync_T = static_cast<uint32_t>(sync_toks.size());
    if (sync_T == 0 || n_drafts == 0) return;

    const uint32_t total_pos = sync_T + n_drafts - 1u;
    ensure_work_buffers(std::max(sync_T, total_pos));
    ensure_logits_buffer(1);
    ensure_argmax_buffers(n_drafts * 4u);

    const uint32_t HCD = hp_.n_embd * hp_.hc_mult;
    const uint32_t kv_start = cache_->mtp_seq_len();
    out_mtp_kv_after_sync = kv_start + sync_T;

    std::memcpy(buf_ids_->cpu_ptr, sync_toks.data(), static_cast<size_t>(sync_T) * sizeof(int32_t));
    auto* p4 = static_cast<int32_t*>(buf_pos4d_->cpu_ptr);
    for (uint32_t i = 0; i < total_pos; ++i) {
        int32_t p = pos_start + static_cast<int32_t>(i);
        p4[i * 4 + 0] = p; p4[i * 4 + 1] = p; p4[i * 4 + 2] = p; p4[i * 4 + 3] = 0;
    }

    const bool concurrent0 = (sync_T < 8u);
    ctx_->begin_batch(concurrent0 && !use_serial_encoder());
    encode_mtp_gpu_step({buf_ids_.get(), 0}, {buf_pos4d_.get(), 0}, h_nextn_gpu,
                        sync_T, kv_start, true, true, {buf_argmax_out_.get(), 0}, concurrent0);

    size_t prev_h_off = static_cast<size_t>(sync_T - 1) * HCD * sizeof(float);
    for (uint32_t d = 1; d < n_drafts; ++d) {
        ctx_->memory_barrier();
        MetalBufferView prev_id_view{buf_argmax_out_.get(), static_cast<size_t>(d - 1) * 16u};
        MetalBufferView pos_view{buf_pos4d_.get(), static_cast<size_t>(sync_T + d - 1) * 4u * sizeof(int32_t)};
        MetalBufferView h_view{buf_res_hc_.get(), prev_h_off};
        MetalBufferView out_id_view{buf_argmax_out_.get(), static_cast<size_t>(d) * 16u};
        encode_mtp_gpu_step(prev_id_view, pos_view, h_view,
                            1u, out_mtp_kv_after_sync + d - 1u, true, true, out_id_view, concurrent0);
        prev_h_off = 0;
    }

    ctx_->end_batch_and_wait();
    last_gpu_ms_ = ctx_->last_gpu_ms();
    cache_->set_mtp_seq_len(out_mtp_kv_after_sync + n_drafts - 1u);

    out_draft_toks.resize(n_drafts);
    const int32_t* ids = argmax_id_ptr();
    for (uint32_t d = 0; d < n_drafts; ++d) {
        out_draft_toks[d] = ids[d * 4u];
    }
}

std::vector<int32_t> Qwen4ExpModel::generate_speculative(
    const std::vector<int32_t>& prompt_tokens,
    uint32_t max_new_tokens,
    uint32_t draft_n,
    const std::function<int32_t(const float* logits, uint32_t vocab)>& sample_fn,
    const std::function<bool(int32_t tok)>& on_token,
    SpeculativeStats* stats,
    bool greedy_gpu_argmax) {

    using clock = std::chrono::steady_clock;
    std::vector<int32_t> generated;
    if (prompt_tokens.empty() || max_new_tokens == 0) return generated;

    const uint32_t kv_before_prefill = cache_->seq_len();
    auto t0 = clock::now();
    forward_gpu_core(prompt_tokens, nullptr, nullptr, false, nullptr, nullptr, false, greedy_gpu_argmax);
    auto t1 = clock::now();
    if (stats) {
        stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->ple_gather_ms += last_ple_ms_;
        stats->gpu_trunk_ms += last_gpu_ms_;
        stats->prefill_gpu_ms += last_gpu_ms_;
    }

    const uint32_t HCD = hp_.n_embd * hp_.hc_mult;
    size_t mtp_h_byte_off = 0;

    int32_t first_tok = greedy_gpu_argmax ? argmax_id_ptr()[0] : sample_fn(logits_ptr(), hp_.n_vocab);
    generated.push_back(first_tok);
    if (!on_token(first_tok) || generated.size() >= max_new_tokens) {
        cache_->flush_pending_restore();
        return generated;
    }

    auto t_dec0 = clock::now();
    int32_t last_tok = first_tok;

    // Long-context heuristic: MTP warms blk.40 over the whole prompt, so deep
    // speculation stops paying off as context grows. Measured on the real IQ3_S
    // build: <=512 ctx d3 wins; beyond that d1 beats d3 (and is within a few
    // percent of d0 while still helping longer outputs).
    uint32_t eff_draft_n = draft_n;
    if (eff_draft_n > 1u && cache_->seq_len() > 512u) eff_draft_n = 1u;

    if (!hp_.has_mtp() || eff_draft_n == 0) {
        // Standard autoregressive decode loop (zero-copy UMA logits / GPU argmax)
        while (generated.size() < max_new_tokens) {
            forward_gpu_core({last_tok}, nullptr, nullptr, false, nullptr, nullptr, false, greedy_gpu_argmax);
            if (stats) {
                stats->ple_gather_ms += last_ple_ms_;
                stats->gpu_trunk_ms += last_gpu_ms_;
                stats->total_steps++;
            }
            int32_t nxt = greedy_gpu_argmax ? argmax_id_ptr()[0] : sample_fn(logits_ptr(), hp_.n_vocab);
            generated.push_back(nxt);
            last_tok = nxt;
            if (!on_token(nxt)) break;
        }
    } else {
        // MTP speculative decoding with persistent blk.40 KV cache + zero-replay GPU checkpoints
        int32_t mtp_pos_bias = 0;
        if (const char* eb = std::getenv("NUOMI_MTP_POS_BIAS")) mtp_pos_bias = std::atoi(eb);

        cache_->set_mtp_seq_len(0);
        uint32_t mtp_base_len = 0;
        std::vector<int32_t> pending_drafts;
        uint32_t init_k_draft = std::min<uint32_t>(eff_draft_n, max_new_tokens - static_cast<uint32_t>(generated.size()));
        if (kv_before_prefill == 0) {
            const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());
            std::vector<int32_t> warm_toks;
            warm_toks.reserve(P);
            for (uint32_t i = 1; i < P; ++i) warm_toks.push_back(prompt_tokens[i]);
            warm_toks.push_back(first_tok);
            MetalBufferView h_warm_view{buf_res_hc_.get(), 0};
            if (greedy_gpu_argmax && init_k_draft >= 1u && warm_toks.size() < 8u) {
                forward_mtp_gpu_chain(warm_toks, cache_->pos_offset() + mtp_pos_bias,
                                      init_k_draft, h_warm_view, pending_drafts, mtp_base_len);
                if (stats) stats->gpu_mtp_ms += last_gpu_ms_;
            } else {
                forward_mtp_gpu_batch(warm_toks, nullptr, cache_->pos_offset() + mtp_pos_bias, true,
                                      nullptr, greedy_gpu_argmax, &h_warm_view);
                mtp_base_len = cache_->mtp_seq_len();
                mtp_h_byte_off = static_cast<size_t>(P - 1) * HCD * sizeof(float);
                if (stats) stats->gpu_mtp_ms += last_gpu_ms_;
                if (greedy_gpu_argmax && init_k_draft >= 1u) {
                    pending_drafts.resize(init_k_draft);
                    pending_drafts[0] = argmax_id_ptr()[0];
                    if (init_k_draft > 1u) {
                        int32_t base_pos = static_cast<int32_t>(cache_->seq_len()) - 1 + cache_->pos_offset() + mtp_pos_bias;
                        for (uint32_t d = 1; d < init_k_draft; ++d) {
                            MetalBufferView h_mtp_view{buf_res_hc_.get(), mtp_h_byte_off};
                            forward_mtp_gpu_batch({pending_drafts[d - 1]}, nullptr, base_pos + static_cast<int32_t>(d),
                                                  true, nullptr, true, &h_mtp_view);
                            mtp_h_byte_off = 0;
                            if (stats) stats->gpu_mtp_ms += last_gpu_ms_;
                            pending_drafts[d] = argmax_id_ptr()[0];
                        }
                    }
                }
            }
        } else {
            const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());
            int32_t pos0 = static_cast<int32_t>(cache_->seq_len()) - 1 + cache_->pos_offset() + mtp_pos_bias;
            MetalBufferView h_last_view{buf_res_hc_.get(), static_cast<size_t>(P - 1) * HCD * sizeof(float)};
            if (greedy_gpu_argmax && init_k_draft >= 1u) {
                forward_mtp_gpu_chain({first_tok}, pos0, init_k_draft, h_last_view, pending_drafts, mtp_base_len);
            } else {
                forward_mtp_gpu_batch({first_tok}, nullptr, pos0, true, nullptr, greedy_gpu_argmax, &h_last_view);
                mtp_base_len = cache_->mtp_seq_len();
                mtp_h_byte_off = 0;
            }
            if (stats) stats->gpu_mtp_ms += last_gpu_ms_;
        }

        while (generated.size() < max_new_tokens) {
            uint32_t k_draft = std::min<uint32_t>(eff_draft_n, max_new_tokens - static_cast<uint32_t>(generated.size()));
            if (k_draft == 0) break;

            std::vector<int32_t> draft_toks;
            if (greedy_gpu_argmax) {
                draft_toks = std::move(pending_drafts);
            } else {
                mtp_base_len = cache_->mtp_seq_len();
                draft_toks.reserve(k_draft);
                // First draft logits already computed by warmup / previous sync batch
                draft_toks.push_back(sample_fn(logits_ptr(), hp_.n_vocab));

                int32_t base_pos = static_cast<int32_t>(cache_->seq_len()) - 1 + cache_->pos_offset() + mtp_pos_bias;
                for (uint32_t d = 1; d < k_draft; ++d) {
                    MetalBufferView h_mtp_view{buf_res_hc_.get(), mtp_h_byte_off};
                    forward_mtp_gpu_batch({draft_toks[d - 1]}, nullptr, base_pos + static_cast<int32_t>(d),
                                          true, nullptr, false, &h_mtp_view);
                    mtp_h_byte_off = 0;
                    if (stats) stats->gpu_mtp_ms += last_gpu_ms_;
                    draft_toks.push_back(sample_fn(logits_ptr(), hp_.n_vocab));
                }
            }
            if (stats) stats->drafted_tokens += k_draft;

            std::vector<int32_t> verify_batch;
            verify_batch.reserve(1 + k_draft);
            verify_batch.push_back(last_tok);
            verify_batch.insert(verify_batch.end(), draft_toks.begin(), draft_toks.end());

            const uint32_t seq_before = cache_->seq_len();
            forward_gpu_core(verify_batch, nullptr, nullptr, true, nullptr, nullptr, true, greedy_gpu_argmax);
            if (stats) {
                stats->ple_gather_ms += last_ple_ms_;
                stats->gpu_trunk_ms += last_gpu_ms_;
                stats->total_steps++;
            }

            // Verify drafted tokens against trunk logits (zero-copy UMA logits / GPU argmax)
            const float* vlogits = logits_ptr();
            const int32_t* vargmax = greedy_gpu_argmax ? argmax_id_ptr() : nullptr;
            uint32_t n_accepted_draft = 0;
            int32_t next_true_tok = -1;
            bool stopped = false;
            for (uint32_t i = 0; i < k_draft; ++i) {
                int32_t target_tok = greedy_gpu_argmax
                    ? vargmax[i]
                    : sample_fn(vlogits + static_cast<size_t>(i) * hp_.n_vocab, hp_.n_vocab);
                if (target_tok == draft_toks[i]) {
                    n_accepted_draft++;
                    generated.push_back(target_tok);
                    if (stats) stats->accepted_tokens++;
                    if (!on_token(target_tok) || generated.size() >= max_new_tokens) {
                        stopped = true;
                        break;
                    }
                } else {
                    next_true_tok = target_tok;
                    break;
                }
            }

            if (stopped) {
                if (n_accepted_draft < k_draft) {
                    cache_->defer_verify_checkpoint_restore(n_accepted_draft, seq_before + 1 + n_accepted_draft);
                }
                break;
            }

            if (n_accepted_draft == k_draft) {
                int32_t bonus_tok = greedy_gpu_argmax
                    ? vargmax[k_draft]
                    : sample_fn(vlogits + static_cast<size_t>(k_draft) * hp_.n_vocab, hp_.n_vocab);
                generated.push_back(bonus_tok);
                last_tok = bonus_tok;
                if (!on_token(bonus_tok) || generated.size() >= max_new_tokens) break;
            } else {
                // Deferred zero-replay GPU checkpoint rollback (piggybacked on next trunk batch)
                cache_->defer_verify_checkpoint_restore(n_accepted_draft, seq_before + 1 + n_accepted_draft);
                generated.push_back(next_true_tok);
                last_tok = next_true_tok;
                if (!on_token(next_true_tok) || generated.size() >= max_new_tokens) break;
            }

            // Sync blk.40 KV cache with exact GPU-resident trunk hidden states and pre-draft next step
            cache_->set_mtp_seq_len(mtp_base_len);
            std::vector<int32_t> sync_toks;
            sync_toks.reserve(n_accepted_draft + 1);
            for (uint32_t i = 0; i < n_accepted_draft; ++i) sync_toks.push_back(draft_toks[i]);
            sync_toks.push_back(last_tok);
            int32_t sync_pos0 = static_cast<int32_t>(seq_before) + cache_->pos_offset() + mtp_pos_bias;
            MetalBufferView trunk_h_view{buf_res_hc_.get(), 0};
            if (greedy_gpu_argmax) {
                uint32_t next_k_draft = std::min<uint32_t>(eff_draft_n, max_new_tokens - static_cast<uint32_t>(generated.size()));
                forward_mtp_gpu_chain(sync_toks, sync_pos0, next_k_draft, trunk_h_view, pending_drafts, mtp_base_len);
            } else {
                forward_mtp_gpu_batch(sync_toks, nullptr, sync_pos0, true, nullptr, false, &trunk_h_view);
                mtp_h_byte_off = static_cast<size_t>(sync_toks.size() - 1) * HCD * sizeof(float);
            }
            if (stats) stats->gpu_mtp_ms += last_gpu_ms_;
        }
    }

    cache_->flush_pending_restore();
    auto t_dec1 = clock::now();
    if (stats) stats->decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    return generated;
}

// ---------------- CPU Reference Implementation ----------------

void Qwen4ExpModel::forward_cpu_ref(const std::vector<int32_t>& tokens,
                                    std::vector<float>& out_logits,
                                    std::vector<float>* out_h_nextn,
                                    bool all_logits,
                                    const float* embd_override,
                                    const std::vector<int32_t>* pos4d_override) {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    if (T == 0) return;
    cache_->flush_pending_restore();
    cache_->ensure_cpu_ref(hp_);
    const uint32_t kv_start = cache_->seq_len();
    const uint32_t n_kv = kv_start + T;

    const uint32_t E = hp_.n_embd;
    const uint32_t HC = hp_.hc_mult;
    const uint32_t HCD = E * HC;
    const uint32_t LR = hp_.hc_low_rank;

    std::vector<int32_t> pos4d(T * 4);
    if (pos4d_override && pos4d_override->size() == T * 4) {
        pos4d = *pos4d_override;
    } else {
        for (uint32_t t = 0; t < T; ++t) {
            int32_t p = static_cast<int32_t>(kv_start + t);
            pos4d[t * 4 + 0] = p; pos4d[t * 4 + 1] = p; pos4d[t * 4 + 2] = p; pos4d[t * 4 + 3] = 0;
        }
    }

    std::vector<float> ple_emb;
    if (hp_.ple_n_heads > 0) {
        auto ple_rows = compute_ple_rows(tokens, kv_start);
        ple_emb.resize(static_cast<size_t>(T) * hp_.ple_n_heads * hp_.ple_head_dim);
        size_t rb = ggml_row_size(per_layer_tok_embd_.type(), hp_.ple_head_dim);
        for (size_t i = 0; i < ple_rows.size(); ++i) {
            float* dst = ple_emb.data() + i * hp_.ple_head_dim;
            dequantize_row(per_layer_tok_embd_.type(),
                           per_layer_tok_embd_.info->ptr + static_cast<size_t>(ple_rows[i]) * rb,
                           dst, hp_.ple_head_dim);
            if (ple_scale_ != 1.0f) {
                for (uint32_t d = 0; d < hp_.ple_head_dim; ++d) dst[d] *= ple_scale_;
            }
        }
    }

    std::vector<float> embd(static_cast<size_t>(T) * E);
    if (embd_override) {
        std::memcpy(embd.data(), embd_override, embd.size() * sizeof(float));
    } else {
        size_t rb = ggml_row_size(tok_embd_.type(), E);
        for (uint32_t t = 0; t < T; ++t) {
            dequantize_row(tok_embd_.type(),
                           tok_embd_.info->ptr + static_cast<size_t>(tokens[t]) * rb,
                           embd.data() + static_cast<size_t>(t) * E, E);
        }
    }

    std::vector<float> res_hc(static_cast<size_t>(T) * HCD);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < HC; ++c) {
            std::memcpy(res_hc.data() + (static_cast<size_t>(t) * HC + c) * E,
                        embd.data() + static_cast<size_t>(t) * E, E * sizeof(float));
        }
    }

    auto hc_mix_cpu = [&](const std::vector<float>& x_in, uint32_t n_tok,
                          const TensorRef& w_norm, const TensorRef& w_down_inj,
                          const TensorRef& w_down, const TensorRef& w_inj, const TensorRef& w_up,
                          bool has_inject, std::vector<float>& mixed, std::vector<float>& inject) {
        auto wn = tensor_to_f32_vec(w_norm);
        std::vector<float> xn(static_cast<size_t>(n_tok) * HCD);
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t c = 0; c < HC; ++c) {
                cpu_rmsnorm(x_in.data() + (static_cast<size_t>(t) * HC + c) * E,
                            wn.data() + static_cast<size_t>(c) * E,
                            xn.data() + (static_cast<size_t>(t) * HC + c) * E, E, hp_.rms_eps);
            }
        }
        std::vector<float> lo(static_cast<size_t>(n_tok) * LR);
        if (has_inject) inject.resize(static_cast<size_t>(n_tok) * HC);
        if (has_inject && w_down_inj.valid()) {
            std::vector<float> li(static_cast<size_t>(n_tok) * (LR + HC));
            cpu_matmul(w_down_inj, xn.data(), li.data(), n_tok, LR + HC, HCD);
            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t i = 0; i < LR; ++i) lo[t * LR + i] = silu_f(li[t * (LR + HC) + i] / HC);
                for (uint32_t i = 0; i < HC; ++i) inject[t * HC + i] = li[t * (LR + HC) + LR + i] / HC;
            }
        } else {
            cpu_matmul(w_down, xn.data(), lo.data(), n_tok, LR, HCD);
            for (float& v : lo) v = silu_f(v / HC);
            if (has_inject && w_inj.valid()) {
                cpu_matmul(w_inj, xn.data(), inject.data(), n_tok, HC, HCD);
                for (float& v : inject) v /= HC;
            }
        }
        std::vector<float> gate(static_cast<size_t>(n_tok) * HCD);
        cpu_matmul(w_up, lo.data(), gate.data(), n_tok, HCD, LR);
        mixed.assign(static_cast<size_t>(n_tok) * E, 0.0f);
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t d = 0; d < E; ++d) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < HC; ++c) {
                    size_t idx = (static_cast<size_t>(t) * HC + c) * E + d;
                    acc += xn[idx] * sigmoid_f(gate[idx]);
                }
                mixed[static_cast<size_t>(t) * E + d] = acc / HC;
            }
        }
    };

    auto hc_combine_cpu = [&](std::vector<float>& res, const std::vector<float>& bout, const std::vector<float>& inject) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < HC; ++c) {
                float w = 2.0f * sigmoid_f(inject[t * HC + c]);
                for (uint32_t d = 0; d < E; ++d) {
                    res[(static_cast<size_t>(t) * HC + c) * E + d] += bout[static_cast<size_t>(t) * E + d] * w;
                }
            }
        }
    };

    for (uint32_t il = 0; il < hp_.n_layer; ++il) {
        const auto& L = layers_[il];

        if (hp_.is_ple(il)) {
            uint32_t ple_in_dim = hp_.ple_head_dim * hp_.ple_n_heads;
            std::vector<float> key(T * HCD), val(T * E), nk(T * HCD), nq(T * HCD), gated(T * HCD), norm_c(T * HCD);
            cpu_matmul(L.ple_key, ple_emb.data(), key.data(), T, HCD, ple_in_dim);
            cpu_matmul(L.ple_value, ple_emb.data(), val.data(), T, E, ple_in_dim);
            auto wnk = tensor_to_f32_vec(L.ple_norm_key);
            auto wnq = tensor_to_f32_vec(L.ple_norm_query);
            auto wnc = tensor_to_f32_vec(L.ple_norm_conv);
            auto wcv = tensor_to_f32_vec(L.ple_conv1d);

            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t c = 0; c < HC; ++c) {
                    size_t off = (static_cast<size_t>(t) * HC + c) * E;
                    cpu_rmsnorm(key.data() + off, wnk.data() + c * E, nk.data() + off, E, hp_.rms_eps);
                    cpu_rmsnorm(res_hc.data() + off, wnq.data() + c * E, nq.data() + off, E, hp_.rms_eps);
                    double s = 0.0;
                    for (uint32_t d = 0; d < E; ++d) s += nk[off + d] * nq[off + d];
                    float sf = static_cast<float>(s) / std::sqrt(static_cast<float>(E));
                    float mag = std::sqrt(std::max(std::fabs(sf), 1e-6f));
                    float sgn = (sf > 0.0f) ? 1.0f : ((sf < 0.0f) ? -1.0f : 0.0f);
                    float g = sigmoid_f(sgn * mag);
                    for (uint32_t d = 0; d < E; ++d) gated[off + d] = val[t * E + d] * g;
                    cpu_rmsnorm(gated.data() + off, wnc.data() + c * E, norm_c.data() + off, E, hp_.rms_eps);
                }
            }

            uint32_t kern = hp_.ple_conv_kernel, dil = hp_.ple_ngram_size;
            uint32_t hist_len = (kern - 1) * dil;
            auto& hbuf = cache_->cpu().ple_conv;
            for (uint32_t ch = 0; ch < HCD; ++ch) {
                float* hrow = hbuf.data() + ch * hist_len;
                for (uint32_t t = 0; t < T; ++t) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < kern; ++k) {
                        int32_t off = static_cast<int32_t>(t) - static_cast<int32_t>((kern - 1 - k) * dil);
                        float xv = (off < 0) ? hrow[hist_len + off] : norm_c[off * HCD + ch];
                        acc += wcv[ch * kern + k] * xv;
                    }
                    res_hc[t * HCD + ch] += gated[t * HCD + ch] + silu_f(acc);
                }
                std::vector<float> nh(hist_len);
                uint32_t tot = hist_len + T;
                for (uint32_t i = 0; i < hist_len; ++i) {
                    uint32_t si = tot - hist_len + i;
                    nh[i] = (si < hist_len) ? hrow[si] : norm_c[(si - hist_len) * HCD + ch];
                }
                std::memcpy(hrow, nh.data(), hist_len * sizeof(float));
            }
        }

        std::vector<float> mixed, inject, block_out(T * E, 0.0f);
        hc_mix_cpu(res_hc, T, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down,
                   L.hc_attn_inject, L.hc_attn_up, true, mixed, inject);

        if (hp_.is_recr(il)) {
            uint32_t hk_cnt = hp_.ssm_n_group, hv_cnt = hp_.ssm_dt_rank, S_v = hp_.ssm_d_state;
            uint32_t kd = S_v * hk_cnt, vd = S_v * hv_cnt, conv_dim = kd * 2 + vd;
            std::vector<float> qkv(T * conv_dim), z(T * vd), ba(T * 2 * hv_cnt);
            if (L.wqkv_z.valid()) {
                std::vector<float> qkvz(T * (conv_dim + vd));
                cpu_matmul(L.wqkv_z, mixed.data(), qkvz.data(), T, conv_dim + vd, E);
                for (uint32_t t = 0; t < T; ++t) {
                    std::memcpy(qkv.data() + t * conv_dim, qkvz.data() + t * (conv_dim + vd), conv_dim * sizeof(float));
                    std::memcpy(z.data() + t * vd, qkvz.data() + t * (conv_dim + vd) + conv_dim, vd * sizeof(float));
                }
            } else {
                cpu_matmul(L.wqkv, mixed.data(), qkv.data(), T, conv_dim, E);
                cpu_matmul(L.wqkv_gate, mixed.data(), z.data(), T, vd, E);
            }
            if (L.ssm_beta_alpha.valid()) {
                cpu_matmul(L.ssm_beta_alpha, mixed.data(), ba.data(), T, 2 * hv_cnt, E);
            } else {
                std::vector<float> bt(T * hv_cnt), al(T * hv_cnt);
                cpu_matmul(L.ssm_beta, mixed.data(), bt.data(), T, hv_cnt, E);
                cpu_matmul(L.ssm_alpha, mixed.data(), al.data(), T, hv_cnt, E);
                for (uint32_t t = 0; t < T; ++t) {
                    std::memcpy(ba.data() + t * 2 * hv_cnt, bt.data() + t * hv_cnt, hv_cnt * sizeof(float));
                    std::memcpy(ba.data() + t * 2 * hv_cnt + hv_cnt, al.data() + t * hv_cnt, hv_cnt * sizeof(float));
                }
            }

            auto cw = tensor_to_f32_vec(L.ssm_conv1d);
            auto dt = tensor_to_f32_vec(L.ssm_dt);
            auto sa = tensor_to_f32_vec(L.ssm_a);
            auto sn = tensor_to_f32_vec(L.ssm_norm);
            auto& cstate = cache_->cpu().gdn_conv[il];
            auto& sstate = cache_->cpu().gdn_ssm[il];
            uint32_t scols = hp_.ssm_conv_kernel - 1;

            std::vector<float> q(T * kd), k(T * kd), v(T * vd);
            for (uint32_t ch = 0; ch < conv_dim; ++ch) {
                float* srow = cstate.data() + ch * scols;
                for (uint32_t t = 0; t < T; ++t) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < hp_.ssm_conv_kernel; ++j) {
                        int32_t off = static_cast<int32_t>(t) - static_cast<int32_t>(hp_.ssm_conv_kernel - 1 - j);
                        float xv = (off < 0) ? srow[scols + off] : qkv[off * conv_dim + ch];
                        acc += cw[ch * hp_.ssm_conv_kernel + j] * xv;
                    }
                    float val = silu_f(acc);
                    if (ch < kd) q[t * kd + ch] = val;
                    else if (ch < 2 * kd) k[t * kd + ch - kd] = val;
                    else v[t * vd + ch - 2 * kd] = val;
                }
                std::vector<float> nh(scols);
                uint32_t tot = scols + T;
                for (uint32_t i = 0; i < scols; ++i) {
                    uint32_t si = tot - scols + i;
                    nh[i] = (si < scols) ? srow[si] : qkv[(si - scols) * conv_dim + ch];
                }
                std::memcpy(srow, nh.data(), scols * sizeof(float));
            }
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < hk_cnt; ++h) {
                    for (float* p : {q.data() + (t * hk_cnt + h) * S_v, k.data() + (t * hk_cnt + h) * S_v}) {
                        double ss = 0.0;
                        for (uint32_t i = 0; i < S_v; ++i) ss += p[i] * p[i];
                        float sc = 1.0f / std::max(std::sqrt(static_cast<float>(ss)), hp_.rms_eps);
                        for (uint32_t i = 0; i < S_v; ++i) p[i] *= sc;
                    }
                }
            }

            std::vector<float> gdn_out(T * vd);
            float scale = 1.0f / std::sqrt(static_cast<float>(S_v));
            for (uint32_t hv = 0; hv < hv_cnt; ++hv) {
                uint32_t hk = hv % hk_cnt;
                float* S = sstate.data() + hv * S_v * S_v;
                for (uint32_t t = 0; t < T; ++t) {
                    float b_val = sigmoid_f(ba[t * 2 * hv_cnt + hv]);
                    float g_val = softplus_f(ba[t * 2 * hv_cnt + hv_cnt + hv] + dt[hv]) * sa[hv];
                    float decay = std::exp(g_val);
                    const float* qt = q.data() + (t * hk_cnt + hk) * S_v;
                    const float* kt = k.data() + (t * hk_cnt + hk) * S_v;
                    const float* vt = v.data() + (t * hv_cnt + hv) * S_v;
                    for (uint32_t j = 0; j < S_v; ++j) {
                        float dot_sk = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            S[j * S_v + i] *= decay;
                            dot_sk += S[j * S_v + i] * kt[i];
                        }
                        float dj = (vt[j] - dot_sk) * b_val;
                        float oj = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            S[j * S_v + i] += kt[i] * dj;
                            oj += S[j * S_v + i] * qt[i] * scale;
                        }
                        gdn_out[(t * hv_cnt + hv) * S_v + j] = oj;
                    }
                }
            }
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t hv = 0; hv < hv_cnt; ++hv) {
                    size_t off = (t * hv_cnt + hv) * S_v;
                    std::vector<float> normed(S_v);
                    cpu_rmsnorm(gdn_out.data() + off, sn.data(), normed.data(), S_v, hp_.rms_eps);
                    for (uint32_t i = 0; i < S_v; ++i) gdn_out[off + i] = normed[i] * sigmoid_f(z[off + i]);
                }
            }
            cpu_matmul(L.ssm_out, gdn_out.data(), block_out.data(), T, E, vd);
        } else {
            // QSA CPU reference
            uint32_t hd = hp_.head_dim, nh = hp_.n_head, nhkv = hp_.n_head_kv;
            std::vector<float> q_full(T * 2 * nh * hd), k_raw(T * nhkv * hd), v_raw(T * nhkv * hd);
            cpu_matmul(L.wq, mixed.data(), q_full.data(), T, 2 * nh * hd, E);
            cpu_matmul(L.wk, mixed.data(), k_raw.data(), T, nhkv * hd, E);
            cpu_matmul(L.wv, mixed.data(), v_raw.data(), T, nhkv * hd, E);
            auto qnw = tensor_to_f32_vec(L.attn_q_norm);
            auto knw = tensor_to_f32_vec(L.attn_k_norm);

            // Indexer
            std::vector<float> idx_q(T * hp_.idx_n_head * hp_.idx_head_size);
            std::vector<float> idx_k(T * hp_.idx_head_size);
            cpu_matmul(L.idx_q_proj, mixed.data(), idx_q.data(), T, hp_.idx_n_head * hp_.idx_head_size, E);
            cpu_matmul(L.idx_k_proj, mixed.data(), idx_k.data(), T, hp_.idx_head_size, E);
            auto iqnw = tensor_to_f32_vec(L.idx_q_norm);
            auto iknw = tensor_to_f32_vec(L.idx_k_norm);

            auto& ik_raw_c = cache_->cpu().idx_k_raw[il];
            auto& ipos_c   = cache_->cpu().idx_pos[il];
            auto& ik_pool_c = cache_->cpu().idx_k_pool[il];
            for (uint32_t t = 0; t < T; ++t) {
                std::memcpy(ik_raw_c.data() + (kv_start + t) * hp_.idx_head_size,
                            idx_k.data() + t * hp_.idx_head_size, hp_.idx_head_size * sizeof(float));
                std::memcpy(ipos_c.data() + (kv_start + t) * 4, pos4d.data() + t * 4, 4 * sizeof(int32_t));
                for (uint32_t h = 0; h < hp_.idx_n_head; ++h) {
                    float* qp = idx_q.data() + (t * hp_.idx_n_head + h) * hp_.idx_head_size;
                    cpu_rmsnorm(qp, iqnw.data(), qp, hp_.idx_head_size, hp_.rms_eps);
                    cpu_imrope(qp, hp_.rope_dim, hp_.rope_sections, hp_.rope_freq_base,
                               pos4d[t * 4 + 0], pos4d[t * 4 + 1], pos4d[t * 4 + 2]);
                }
            }
            uint32_t n_pool = n_kv / hp_.kpool;
            for (uint32_t pid = kv_start / hp_.kpool; pid < n_pool; ++pid) {
                uint32_t c0 = pid * hp_.kpool;
                std::vector<float> avg(hp_.idx_head_size, 0.0f);
                for (uint32_t m = 0; m < hp_.kpool; ++m) {
                    for (uint32_t d = 0; d < hp_.idx_head_size; ++d) {
                        avg[d] += ik_raw_c[(c0 + m) * hp_.idx_head_size + d] / hp_.kpool;
                    }
                }
                cpu_rmsnorm(avg.data(), iknw.data(), avg.data(), hp_.idx_head_size, hp_.rms_eps);
                cpu_imrope(avg.data(), hp_.rope_dim, hp_.rope_sections, hp_.rope_freq_base,
                           ipos_c[c0 * 4 + 0], ipos_c[c0 * 4 + 1], ipos_c[c0 * 4 + 2]);
                std::memcpy(ik_pool_c.data() + pid * hp_.idx_head_size, avg.data(), hp_.idx_head_size * sizeof(float));
            }

            std::vector<float> q_rope(T * nh * hd), gate(T * nh * hd);
            auto& kv_k = cache_->cpu().kv_k[il];
            auto& kv_v = cache_->cpu().kv_v[il];
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < nh; ++h) {
                    const float* qs = q_full.data() + (t * nh + h) * (2 * hd);
                    float* qd = q_rope.data() + (t * nh + h) * hd;
                    float* gd = gate.data() + (t * nh + h) * hd;
                    std::memcpy(gd, qs + hd, hd * sizeof(float));
                    cpu_rmsnorm(qs, qnw.data(), qd, hd, hp_.rms_eps);
                    cpu_imrope(qd, hp_.rope_dim, hp_.rope_sections, hp_.rope_freq_base,
                               pos4d[t * 4 + 0], pos4d[t * 4 + 1], pos4d[t * 4 + 2]);
                }
                for (uint32_t hk = 0; hk < nhkv; ++hk) {
                    const float* ks = k_raw.data() + (t * nhkv + hk) * hd;
                    const float* vs = v_raw.data() + (t * nhkv + hk) * hd;
                    float* kd_dst = kv_k.data() + ((kv_start + t) * nhkv + hk) * hd;
                    float* vd_dst = kv_v.data() + ((kv_start + t) * nhkv + hk) * hd;
                    cpu_rmsnorm(ks, knw.data(), kd_dst, hd, hp_.rms_eps);
                    cpu_imrope(kd_dst, hp_.rope_dim, hp_.rope_sections, hp_.rope_freq_base,
                               pos4d[t * 4 + 0], pos4d[t * 4 + 1], pos4d[t * 4 + 2]);
                    std::memcpy(vd_dst, vs, hd * sizeof(float));
                }
            }

            bool use_sparse = (n_kv > hp_.idx_top_k + hp_.kpool);
            float kq_scale = (hp_.f_attn_scale == 0.0f) ? (1.0f / std::sqrt(static_cast<float>(hd))) : hp_.f_attn_scale;
            std::vector<float> attn_out(T * nh * hd, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t tok_kv = kv_start + t;
                std::vector<uint32_t> cells;
                if (!use_sparse) {
                    for (uint32_t c = 0; c <= tok_kv; ++c) cells.push_back(c);
                } else {
                    uint32_t n_full = (tok_kv + 1) / hp_.kpool;
                    std::vector<std::pair<float, uint32_t>> scs;
                    for (uint32_t pid = 0; pid < n_full; ++pid) {
                        float sum = 0.0f;
                        const float* kp = ik_pool_c.data() + pid * hp_.idx_head_size;
                        for (uint32_t h = 0; h < hp_.idx_n_head; ++h) {
                            const float* qp = idx_q.data() + (t * hp_.idx_n_head + h) * hp_.idx_head_size;
                            float d = 0.0f;
                            for (uint32_t i = 0; i < hp_.idx_head_size; ++i) d += qp[i] * kp[i];
                            sum += std::max(d, 0.0f);
                        }
                        scs.push_back({sum / std::sqrt(static_cast<float>(hp_.idx_head_size)), pid});
                    }
                    uint32_t k_sel = std::min<uint32_t>(hp_.idx_top_k / hp_.kpool, n_full);
                    std::partial_sort(scs.begin(), scs.begin() + k_sel, scs.end(),
                                      [](auto& a, auto& b) { return a.first > b.first; });
                    for (uint32_t i = 0; i < k_sel; ++i) {
                        for (uint32_t m = 0; m < hp_.kpool; ++m) cells.push_back(scs[i].second * hp_.kpool + m);
                    }
                    for (uint32_t c = n_full * hp_.kpool; c <= tok_kv; ++c) cells.push_back(c);
                }

                for (uint32_t h = 0; h < nh; ++h) {
                    uint32_t hk = h / (nh / nhkv);
                    const float* qp = q_rope.data() + (t * nh + h) * hd;
                    const float* gp = gate.data() + (t * nh + h) * hd;
                    float* op = attn_out.data() + (t * nh + h) * hd;
                    std::vector<float> logits_c(cells.size());
                    float mx = -1e30f;
                    for (size_t si = 0; si < cells.size(); ++si) {
                        const float* kp = kv_k.data() + (cells[si] * nhkv + hk) * hd;
                        float d = 0.0f;
                        for (uint32_t i = 0; i < hd; ++i) d += qp[i] * kp[i];
                        logits_c[si] = d * kq_scale;
                        mx = std::max(mx, logits_c[si]);
                    }
                    float lsum = 0.0f;
                    for (size_t si = 0; si < cells.size(); ++si) {
                        logits_c[si] = std::exp(logits_c[si] - mx);
                        lsum += logits_c[si];
                    }
                    for (size_t si = 0; si < cells.size(); ++si) {
                        float w = logits_c[si] / lsum;
                        const float* vp = kv_v.data() + (cells[si] * nhkv + hk) * hd;
                        for (uint32_t i = 0; i < hd; ++i) op[i] += w * vp[i];
                    }
                    for (uint32_t i = 0; i < hd; ++i) op[i] *= sigmoid_f(gp[i]);
                }
            }
            cpu_matmul(L.wo, attn_out.data(), block_out.data(), T, E, nh * hd);
        }

        hc_combine_cpu(res_hc, block_out, inject);

        // MoE CPU reference
        hc_mix_cpu(res_hc, T, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down,
                   L.hc_ffn_inject, L.hc_ffn_up, true, mixed, inject);
        std::fill(block_out.begin(), block_out.end(), 0.0f);

        if (hp_.n_expert == 0) {
            uint32_t ff = static_cast<uint32_t>(L.ffn_up.info->ne[1]);
            std::vector<float> g(T * ff), u(T * ff);
            cpu_matmul(L.ffn_gate, mixed.data(), g.data(), T, ff, E);
            cpu_matmul(L.ffn_up, mixed.data(), u.data(), T, ff, E);
            for (size_t i = 0; i < g.size(); ++i) g[i] = silu_f(g[i]) * u[i];
            cpu_matmul(L.ffn_down, g.data(), block_out.data(), T, E, ff);
        } else {
            std::vector<float> rlogits(T * hp_.n_expert);
            cpu_matmul(L.ffn_gate_inp, mixed.data(), rlogits.data(), T, hp_.n_expert, E);
            const uint32_t ff = hp_.n_ff_exp;
            const size_t sg = ggml_nbytes(L.ffn_gate_exps.type(), E, ff);
            const size_t su = ggml_nbytes(L.ffn_up_exps.type(), E, ff);
            const size_t sd = ggml_nbytes(L.ffn_down_exps.type(), ff, E);

            for (uint32_t t = 0; t < T; ++t) {
                std::vector<std::pair<float, uint32_t>> probs(hp_.n_expert);
                float mx = -1e30f;
                for (uint32_t e = 0; e < hp_.n_expert; ++e) mx = std::max(mx, rlogits[t * hp_.n_expert + e]);
                float sum_e = 0.0f;
                for (uint32_t e = 0; e < hp_.n_expert; ++e) {
                    float p = std::exp(rlogits[t * hp_.n_expert + e] - mx);
                    probs[e] = {p, e};
                    sum_e += p;
                }
                for (auto& p : probs) p.first /= sum_e;
                std::partial_sort(probs.begin(), probs.begin() + hp_.n_expert_used, probs.end(),
                                  [](auto& a, auto& b) { return a.first > b.first; });
                float wsum = 0.0f;
                for (uint32_t k = 0; k < hp_.n_expert_used; ++k) wsum += probs[k].first;

                for (uint32_t k = 0; k < hp_.n_expert_used; ++k) {
                    uint32_t eid = probs[k].second;
                    float ew = probs[k].first / wsum;
                    std::vector<float> gv(ff), uv(ff), dv(E);
                    TensorRef rg = L.ffn_gate_exps;
                    GGUFTensorInfo tg_info = *rg.info; tg_info.ptr += eid * sg; rg.info = &tg_info;
                    TensorRef ru = L.ffn_up_exps;
                    GGUFTensorInfo tu_info = *ru.info; tu_info.ptr += eid * su; ru.info = &tu_info;
                    TensorRef rd = L.ffn_down_exps;
                    GGUFTensorInfo td_info = *rd.info; td_info.ptr += eid * sd; rd.info = &td_info;

                    cpu_matmul(rg, mixed.data() + t * E, gv.data(), 1, ff, E);
                    cpu_matmul(ru, mixed.data() + t * E, uv.data(), 1, ff, E);
                    for (uint32_t i = 0; i < ff; ++i) gv[i] = silu_f(gv[i]) * uv[i];
                    cpu_matmul(rd, gv.data(), dv.data(), 1, E, ff);
                    for (uint32_t d = 0; d < E; ++d) block_out[t * E + d] += ew * dv[d];
                }
            }

            if (L.ffn_up_shexp.valid()) {
                uint32_t sff = hp_.n_ff_shexp;
                std::vector<float> sgv(T * sff), suv(T * sff), sdv(T * E), sgate(T);
                cpu_matmul(L.ffn_gate_shexp, mixed.data(), sgv.data(), T, sff, E);
                cpu_matmul(L.ffn_up_shexp, mixed.data(), suv.data(), T, sff, E);
                for (size_t i = 0; i < sgv.size(); ++i) sgv[i] = silu_f(sgv[i]) * suv[i];
                cpu_matmul(L.ffn_down_shexp, sgv.data(), sdv.data(), T, E, sff);
                cpu_matmul(L.ffn_gate_inp_shexp, mixed.data(), sgate.data(), T, 1, E);
                for (uint32_t t = 0; t < T; ++t) {
                    float g = sigmoid_f(sgate[t]);
                    for (uint32_t d = 0; d < E; ++d) block_out[t * E + d] += sdv[t * E + d] * g;
                }
            }
        }

        hc_combine_cpu(res_hc, block_out, inject);
    }

    if (out_h_nextn) *out_h_nextn = res_hc;

    uint32_t logits_T = all_logits ? T : 1u;
    uint32_t t_off = all_logits ? 0u : (T - 1u);
    std::vector<float> res_slice(res_hc.begin() + static_cast<size_t>(t_off) * HCD, res_hc.end());
    std::vector<float> final_mixed, dummy_inj;
    hc_mix_cpu(res_slice, logits_T, hc_head_norm_, TensorRef{}, hc_head_down_, TensorRef{}, hc_head_up_,
               false, final_mixed, dummy_inj);
    out_logits.resize(static_cast<size_t>(logits_T) * hp_.n_vocab);
    cpu_matmul(output_, final_mixed.data(), out_logits.data(), logits_T, hp_.n_vocab, E);

    cache_->set_seq_len(n_kv);
    cache_->token_history().insert(cache_->token_history().end(), tokens.begin(), tokens.end());
}

void Qwen4ExpModel::forward_mtp_cpu_ref(int32_t token,
                                        const std::vector<float>& h_nextn,
                                        int32_t pos,
                                        std::vector<float>& out_logits,
                                        std::vector<float>& out_next_h) {
    if (!hp_.has_mtp()) {
        throw std::runtime_error("Model has no MTP layer");
    }
    cache_->ensure_cpu_ref(hp_);
    const uint32_t il = hp_.n_layer;
    const auto& L = layers_[il];
    const uint32_t E = hp_.n_embd;
    const uint32_t HC = hp_.hc_mult;
    const uint32_t HCD = E * HC;
    const uint32_t LR = hp_.hc_low_rank;
    const uint32_t kv_start = cache_->mtp_seq_len();
    const uint32_t n_kv = kv_start + 1;

    std::vector<float> embd(E);
    size_t rb = ggml_row_size(tok_embd_.type(), E);
    dequantize_row(tok_embd_.type(), tok_embd_.info->ptr + static_cast<size_t>(token) * rb, embd.data(), E);

    auto w_en = tensor_to_f32_vec(L.nextn_enorm);
    auto w_hn = tensor_to_f32_vec(L.nextn_hnorm);
    std::vector<float> e_norm(E), h_norm(HCD);
    cpu_rmsnorm(embd.data(), w_en.data(), e_norm.data(), E, hp_.rms_eps);
    cpu_rmsnorm(h_nextn.data(), w_hn.data(), h_norm.data(), HCD, hp_.rms_eps);

    std::vector<float> eh_in(HC * 2 * E);
    for (uint32_t c = 0; c < HC; ++c) {
        std::memcpy(eh_in.data() + c * 2 * E, e_norm.data(), E * sizeof(float));
        std::memcpy(eh_in.data() + c * 2 * E + E, h_norm.data() + c * E, E * sizeof(float));
    }
    std::vector<float> res_hc(HCD);
    cpu_matmul(L.nextn_eh_proj, eh_in.data(), res_hc.data(), HC, E, 2 * E);

    auto hc_mix_1 = [&](const std::vector<float>& x_in,
                        const TensorRef& w_norm, const TensorRef& w_down_inj,
                        const TensorRef& w_down, const TensorRef& w_inj, const TensorRef& w_up,
                        bool has_inject, std::vector<float>& mixed, std::vector<float>& inject) {
        auto wn = tensor_to_f32_vec(w_norm);
        std::vector<float> xn(HCD);
        for (uint32_t c = 0; c < HC; ++c) {
            cpu_rmsnorm(x_in.data() + c * E, wn.data() + c * E, xn.data() + c * E, E, hp_.rms_eps);
        }
        std::vector<float> lo(LR);
        if (has_inject) inject.resize(HC);
        if (has_inject && w_down_inj.valid()) {
            std::vector<float> li(LR + HC);
            cpu_matmul(w_down_inj, xn.data(), li.data(), 1, LR + HC, HCD);
            for (uint32_t i = 0; i < LR; ++i) lo[i] = silu_f(li[i] / HC);
            for (uint32_t i = 0; i < HC; ++i) inject[i] = li[LR + i] / HC;
        } else {
            cpu_matmul(w_down, xn.data(), lo.data(), 1, LR, HCD);
            for (float& v : lo) v = silu_f(v / HC);
        }
        std::vector<float> gate(HCD);
        cpu_matmul(w_up, lo.data(), gate.data(), 1, HCD, LR);
        mixed.assign(E, 0.0f);
        for (uint32_t d = 0; d < E; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < HC; ++c) acc += xn[c * E + d] * sigmoid_f(gate[c * E + d]);
            mixed[d] = acc / HC;
        }
    };

    auto hc_comb_1 = [&](std::vector<float>& res, const std::vector<float>& bout, const std::vector<float>& inject) {
        for (uint32_t c = 0; c < HC; ++c) {
            float w = 2.0f * sigmoid_f(inject[c]);
            for (uint32_t d = 0; d < E; ++d) res[c * E + d] += bout[d] * w;
        }
    };

    std::vector<float> mixed, inject, block_out(E, 0.0f);
    hc_mix_1(res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, true, mixed, inject);

    uint32_t hd = hp_.head_dim, nh = hp_.n_head, nhkv = hp_.n_head_kv;
    std::vector<float> q_full(2 * nh * hd), k_raw(nhkv * hd), v_raw(nhkv * hd);
    cpu_matmul(L.wq, mixed.data(), q_full.data(), 1, 2 * nh * hd, E);
    cpu_matmul(L.wk, mixed.data(), k_raw.data(), 1, nhkv * hd, E);
    cpu_matmul(L.wv, mixed.data(), v_raw.data(), 1, nhkv * hd, E);
    auto qnw = tensor_to_f32_vec(L.attn_q_norm);
    auto knw = tensor_to_f32_vec(L.attn_k_norm);

    std::vector<float> q_rope(nh * hd), gate(nh * hd);
    auto& kv_k = cache_->cpu().kv_k[il];
    auto& kv_v = cache_->cpu().kv_v[il];
    for (uint32_t h = 0; h < nh; ++h) {
        const float* qs = q_full.data() + h * (2 * hd);
        float* qd = q_rope.data() + h * hd;
        float* gd = gate.data() + h * hd;
        std::memcpy(gd, qs + hd, hd * sizeof(float));
        cpu_rmsnorm(qs, qnw.data(), qd, hd, hp_.rms_eps);
        cpu_imrope(qd, hp_.rope_dim, hp_.rope_sections, hp_.rope_freq_base, pos, pos, pos);
    }
    for (uint32_t hk = 0; hk < nhkv; ++hk) {
        float* kd_dst = kv_k.data() + (kv_start * nhkv + hk) * hd;
        float* vd_dst = kv_v.data() + (kv_start * nhkv + hk) * hd;
        cpu_rmsnorm(k_raw.data() + hk * hd, knw.data(), kd_dst, hd, hp_.rms_eps);
        cpu_imrope(kd_dst, hp_.rope_dim, hp_.rope_sections, hp_.rope_freq_base, pos, pos, pos);
        std::memcpy(vd_dst, v_raw.data() + hk * hd, hd * sizeof(float));
    }
    float kq_scale = (hp_.f_attn_scale == 0.0f) ? (1.0f / std::sqrt(static_cast<float>(hd))) : hp_.f_attn_scale;
    std::vector<float> attn_out(nh * hd, 0.0f);
    for (uint32_t h = 0; h < nh; ++h) {
        uint32_t hk = h / (nh / nhkv);
        const float* qp = q_rope.data() + h * hd;
        const float* gp = gate.data() + h * hd;
        float* op = attn_out.data() + h * hd;
        std::vector<float> sc(n_kv);
        float mx = -1e30f;
        for (uint32_t c = 0; c < n_kv; ++c) {
            const float* kp = kv_k.data() + (c * nhkv + hk) * hd;
            float d = 0.0f;
            for (uint32_t i = 0; i < hd; ++i) d += qp[i] * kp[i];
            sc[c] = d * kq_scale;
            mx = std::max(mx, sc[c]);
        }
        float lsum = 0.0f;
        for (uint32_t c = 0; c < n_kv; ++c) { sc[c] = std::exp(sc[c] - mx); lsum += sc[c]; }
        for (uint32_t c = 0; c < n_kv; ++c) {
            float w = sc[c] / lsum;
            const float* vp = kv_v.data() + (c * nhkv + hk) * hd;
            for (uint32_t i = 0; i < hd; ++i) op[i] += w * vp[i];
        }
        for (uint32_t i = 0; i < hd; ++i) op[i] *= sigmoid_f(gp[i]);
    }
    cpu_matmul(L.wo, attn_out.data(), block_out.data(), 1, E, nh * hd);
    hc_comb_1(res_hc, block_out, inject);

    hc_mix_1(res_hc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, true, mixed, inject);
    std::fill(block_out.begin(), block_out.end(), 0.0f);
    if (hp_.n_expert == 0) {
        uint32_t ff = static_cast<uint32_t>(L.ffn_up.info->ne[1]);
        std::vector<float> g(ff), u(ff);
        cpu_matmul(L.ffn_gate, mixed.data(), g.data(), 1, ff, E);
        cpu_matmul(L.ffn_up, mixed.data(), u.data(), 1, ff, E);
        for (uint32_t i = 0; i < ff; ++i) g[i] = silu_f(g[i]) * u[i];
        cpu_matmul(L.ffn_down, g.data(), block_out.data(), 1, E, ff);
    } else {
        std::vector<float> rlogits(hp_.n_expert);
        cpu_matmul(L.ffn_gate_inp, mixed.data(), rlogits.data(), 1, hp_.n_expert, E);
        std::vector<std::pair<float, uint32_t>> probs(hp_.n_expert);
        float mx = -1e30f;
        for (uint32_t e = 0; e < hp_.n_expert; ++e) mx = std::max(mx, rlogits[e]);
        float sum_e = 0.0f;
        for (uint32_t e = 0; e < hp_.n_expert; ++e) { probs[e] = {std::exp(rlogits[e] - mx), e}; sum_e += probs[e].first; }
        for (auto& p : probs) p.first /= sum_e;
        std::partial_sort(probs.begin(), probs.begin() + hp_.n_expert_used, probs.end(),
                          [](auto& a, auto& b) { return a.first > b.first; });
        float wsum = 0.0f;
        for (uint32_t k = 0; k < hp_.n_expert_used; ++k) wsum += probs[k].first;
        const uint32_t ff = hp_.n_ff_exp;
        const size_t sg = ggml_nbytes(L.ffn_gate_exps.type(), E, ff);
        const size_t su = ggml_nbytes(L.ffn_up_exps.type(), E, ff);
        const size_t sd = ggml_nbytes(L.ffn_down_exps.type(), ff, E);
        for (uint32_t k = 0; k < hp_.n_expert_used; ++k) {
            uint32_t eid = probs[k].second;
            float ew = probs[k].first / wsum;
            std::vector<float> gv(ff), uv(ff), dv(E);
            TensorRef rg = L.ffn_gate_exps; GGUFTensorInfo tgi = *rg.info; tgi.ptr += eid * sg; rg.info = &tgi;
            TensorRef ru = L.ffn_up_exps;   GGUFTensorInfo tui = *ru.info; tui.ptr += eid * su; ru.info = &tui;
            TensorRef rd = L.ffn_down_exps; GGUFTensorInfo tdi = *rd.info; tdi.ptr += eid * sd; rd.info = &tdi;
            cpu_matmul(rg, mixed.data(), gv.data(), 1, ff, E);
            cpu_matmul(ru, mixed.data(), uv.data(), 1, ff, E);
            for (uint32_t i = 0; i < ff; ++i) gv[i] = silu_f(gv[i]) * uv[i];
            cpu_matmul(rd, gv.data(), dv.data(), 1, E, ff);
            for (uint32_t d = 0; d < E; ++d) block_out[d] += ew * dv[d];
        }
        if (L.ffn_up_shexp.valid()) {
            uint32_t sff = hp_.n_ff_shexp;
            std::vector<float> sgv(sff), suv(sff), sdv(E), sgate(1);
            cpu_matmul(L.ffn_gate_shexp, mixed.data(), sgv.data(), 1, sff, E);
            cpu_matmul(L.ffn_up_shexp, mixed.data(), suv.data(), 1, sff, E);
            for (uint32_t i = 0; i < sff; ++i) sgv[i] = silu_f(sgv[i]) * suv[i];
            cpu_matmul(L.ffn_down_shexp, sgv.data(), sdv.data(), 1, E, sff);
            cpu_matmul(L.ffn_gate_inp_shexp, mixed.data(), sgate.data(), 1, 1, E);
            float g = sigmoid_f(sgate[0]);
            for (uint32_t d = 0; d < E; ++d) block_out[d] += sdv[d] * g;
        }
    }
    hc_comb_1(res_hc, block_out, inject);
    out_next_h = res_hc;

    std::vector<float> final_mixed, dummy_inj;
    hc_mix_1(res_hc, L.nextn_hc_head_norm, TensorRef{}, L.nextn_hc_head_down, TensorRef{}, L.nextn_hc_head_up,
             false, final_mixed, dummy_inj);
    out_logits.resize(hp_.n_vocab);
    cpu_matmul(output_, final_mixed.data(), out_logits.data(), 1, hp_.n_vocab, E);
    cache_->set_mtp_seq_len(n_kv);
}

} // namespace nuomi
