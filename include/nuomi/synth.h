#pragma once

#include "nuomi/gguf.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace nuomi {

struct SynthModelPaths {
    std::string model_part1;
    std::string model_part2_ngram;
    std::string mmproj_path;
};

inline std::vector<uint8_t> make_synth_tensor(std::mt19937& rng, GGMLType type,
                                              const std::vector<int64_t>& ne,
                                              float std_dev = 0.08f, bool is_ones = false) {
    int64_t ne0 = ne[0];
    int64_t rows = 1;
    for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
    size_t rbytes = ggml_row_size(type, ne0);
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * rbytes);

    std::normal_distribution<float> dist(0.0f, std_dev);
    std::vector<float> row(static_cast<size_t>(ne0));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = 0; i < ne0; ++i) {
            row[static_cast<size_t>(i)] = is_ones ? 1.0f : dist(rng);
        }
        quantize_row(type, row.data(), buf.data() + static_cast<size_t>(r) * rbytes, ne0);
    }
    return buf;
}

inline std::vector<uint8_t> make_f32_vec(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * sizeof(float));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

inline SynthModelPaths generate_synthetic_qwen4_suite(const std::string& out_dir, uint32_t seed = 1337) {
    namespace fs = std::filesystem;
    fs::create_directories(out_dir);
    std::mt19937 rng(seed);

    const bool full = (std::getenv("NUOMI_SYNTH_FULL") != nullptr);

    uint32_t E = full ? 2048u : 256u;
    uint32_t HC = 4;
    uint32_t HCD = E * HC;
    uint32_t LR = 256;
    uint32_t n_layer = full ? 40u : 4u; // full: 30 GDN + 10 QSA
    uint32_t n_head = full ? 16u : 4u;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = full ? 256u : 64u;
    uint32_t idx_n_head = full ? 4u : 2u;
    uint32_t idx_head_dim = full ? 128u : 64u;
    uint32_t ssm_d_state = full ? 128u : 64u;
    uint32_t ssm_n_group = full ? 16u : 4u;
    uint32_t ssm_dt_rank = full ? 32u : 4u;
    uint32_t ssm_d_inner = full ? 4096u : ssm_d_state * ssm_dt_rank;
    uint32_t conv_dim = 2 * ssm_d_state * ssm_n_group + ssm_d_inner;
    uint32_t n_expert = full ? 256u : 16u;
    uint32_t n_expert_used = full ? 8u : 4u;
    uint32_t n_ff_exp = full ? 512u : 256u;
    uint32_t n_ff_shexp = full ? 512u : 256u;
    uint32_t ple_dim = 128;
    uint32_t ple_heads = full ? 16u : 2u;
    uint32_t ple_rows = full ? 248320u : 200u;
    uint32_t vocab_target = full ? 248320u : 0u;
    const uint32_t rope_dim = full ? 64u : 32u;

    // Tiny GPT-2 byte-level vocabulary (256 byte tokens + 8 Qwen4 special tokens)
    std::vector<std::string> vocab;
    std::vector<int32_t> tok_types;
    bool is_direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;
    auto cp_utf8 = [](uint32_t cp) {
        std::string s;
        if (cp <= 0x7F) s.push_back(static_cast<char>(cp));
        else { s.push_back(static_cast<char>(0xC0 | (cp >> 6))); s.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
        return s;
    };
    uint32_t n_ctl = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : (256u + n_ctl++);
        vocab.push_back(cp_utf8(cp));
        tok_types.push_back(1);
    }
    const std::vector<std::string> specials = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
        "<|vision_end|>", "<|image_pad|>", "<think>", "</think>"
    };
    for (const auto& s : specials) {
        vocab.push_back(s);
        tok_types.push_back(3);
    }
    if (vocab_target > vocab.size()) {
        for (uint32_t i = static_cast<uint32_t>(vocab.size()); i < vocab_target; ++i) {
            vocab.push_back("<dummy" + std::to_string(i) + ">");
            tok_types.push_back(1);
        }
    }
    const uint32_t n_vocab = static_cast<uint32_t>(vocab.size());
    const uint32_t eos_id = 256;
    const uint32_t img_id = 261;

    GGUFWriter w1;
    w1.add_str("general.architecture", "qwen4exp");
    w1.add_str("general.name", "NUOMI-Synth-Qwen4");
    w1.add_f32("general.sampling.temp", 0.0f);
    w1.add_f32("general.sampling.top_p", 0.95f);
    w1.add_u32("general.sampling.top_k", 20);
    w1.add_u32("qwen4exp.context_length", 4096);
    w1.add_u32("qwen4exp.embedding_length", E);
    w1.add_u32("qwen4exp.block_count", n_layer);
    w1.add_u32("qwen4exp.full_attention_interval", 4);
    w1.add_u32("qwen4exp.attention.head_count", n_head);
    w1.add_u32("qwen4exp.attention.head_count_kv", n_head_kv);
    w1.add_u32("qwen4exp.attention.key_length", head_dim);
    w1.add_u32("qwen4exp.attention.value_length", head_dim);
    w1.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w1.add_u32("qwen4exp.rope.dimension_count", rope_dim);
    w1.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w1.add_u32_arr("qwen4exp.rope.dimension_sections", full ? std::vector<uint32_t>{11, 11, 10, 0} : std::vector<uint32_t>{6, 5, 5, 0});
    w1.add_u32("qwen4exp.expert_count", n_expert);
    w1.add_u32("qwen4exp.expert_used_count", n_expert_used);
    w1.add_u32("qwen4exp.expert_feed_forward_length", n_ff_exp);
    w1.add_u32("qwen4exp.expert_shared_feed_forward_length", n_ff_shexp);
    w1.add_u32("qwen4exp.ssm.conv_kernel", 4);
    w1.add_u32("qwen4exp.ssm.state_size", ssm_d_state);
    w1.add_u32("qwen4exp.ssm.group_count", ssm_n_group);
    w1.add_u32("qwen4exp.ssm.time_step_rank", ssm_dt_rank);
    w1.add_u32("qwen4exp.ssm.inner_size", ssm_d_inner);
    w1.add_u32("qwen4exp.hyper_connection.count", HC);
    w1.add_u32("qwen4exp.hyper_connection.low_rank", LR);
    w1.add_u32("qwen4exp.attention.indexer.head_count", idx_n_head);
    w1.add_u32("qwen4exp.attention.indexer.key_length", idx_head_dim);
    w1.add_u32("qwen4exp.attention.indexer.top_k", full ? 2048u : 16u); // small: sparse path triggers at seq_len > 20!

    w1.add_u32_arr("qwen4exp.ple.layers", {1});
    w1.add_u32("qwen4exp.ple.ngram_size", 3);
    w1.add_u32("qwen4exp.ple.heads_per_ngram", ple_heads / 2u);
    w1.add_u32("qwen4exp.ple.conv_kernel", 4);
    w1.add_u32("qwen4exp.ple.eos_token_id", eos_id);
    w1.add_u32("qwen4exp.ple.image_token_id", img_id);
    w1.add_u32("qwen4exp.embedding_length_per_layer_input", ple_dim);
    w1.add_u64_arr("qwen4exp.ple.layer_multipliers", {23703573157769ULL, 20109073645365ULL, 8052911324071ULL});
    {
        std::vector<uint64_t> offs, sizes;
        for (uint32_t h = 0; h < ple_heads; ++h) {
            uint64_t per = ple_rows / ple_heads;
            offs.push_back(per * h);
            sizes.push_back(per);
        }
        w1.add_u64_arr("qwen4exp.ple.head_offsets", offs);
        w1.add_u64_arr("qwen4exp.ple.head_vocab_sizes", sizes);
    }
    
    w1.add_str("tokenizer.ggml.model", "gpt2");
    w1.add_str_arr("tokenizer.ggml.tokens", vocab);
    w1.add_i32_arr("tokenizer.ggml.token_type", tok_types);
    w1.add_i32("tokenizer.ggml.eos_token_id", static_cast<int32_t>(eos_id));

    w1.add_tensor("token_embd.weight", GGMLType::BF16, {E, n_vocab}, make_synth_tensor(rng, GGMLType::BF16, {E, n_vocab}, 0.25f));
    w1.add_tensor("output.weight", GGMLType::Q6_K, {E, n_vocab}, make_synth_tensor(rng, GGMLType::Q6_K, {E, n_vocab}, 0.25f));
    w1.add_tensor("output_hc_norm.weight", GGMLType::F32, {E, HC}, make_synth_tensor(rng, GGMLType::F32, {E, HC}, 0.0f, true));
    w1.add_tensor("output_hc_down.weight", GGMLType::BF16, {HCD, LR}, make_synth_tensor(rng, GGMLType::BF16, {HCD, LR}));
    w1.add_tensor("output_hc_up.weight", GGMLType::BF16, {LR, HCD}, make_synth_tensor(rng, GGMLType::BF16, {LR, HCD}));

    const GGMLType exp_gate_quants[5] = {
        GGMLType::IQ1_S, GGMLType::IQ1_M, GGMLType::IQ2_XXS, GGMLType::IQ2_S, GGMLType::IQ3_XXS
    };
    const GGMLType exp_dn_quants[5] = {
        GGMLType::IQ2_XS, GGMLType::IQ3_S, GGMLType::IQ3_XXS, GGMLType::IQ4_XS, GGMLType::Q4_K
    };
    const GGMLType dense_quants[5] = {
        GGMLType::IQ4_XS, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0
    };

    for (uint32_t il = 0; il <= n_layer; ++il) {
        auto bn = [&](const std::string& s) { return "blk." + std::to_string(il) + "." + s; };
        GGMLType dq = dense_quants[il % 5];
        GGMLType egq = exp_gate_quants[il % 5];
        GGMLType edq = exp_dn_quants[il % 5];

        w1.add_tensor(bn("hc_attn_norm.weight"), GGMLType::F32, {E, HC}, make_synth_tensor(rng, GGMLType::F32, {E, HC}, 0.0f, true));
        w1.add_tensor(bn("hc_attn_up.weight"), GGMLType::Q8_0, {LR, HCD}, make_synth_tensor(rng, GGMLType::Q8_0, {LR, HCD}));
        w1.add_tensor(bn("hc_attn_down_inject.weight"), GGMLType::Q8_0, {HCD, LR + HC}, make_synth_tensor(rng, GGMLType::Q8_0, {HCD, LR + HC}));

        w1.add_tensor(bn("hc_ffn_norm.weight"), GGMLType::F32, {E, HC}, make_synth_tensor(rng, GGMLType::F32, {E, HC}, 0.0f, true));
        w1.add_tensor(bn("hc_ffn_up.weight"), GGMLType::Q8_0, {LR, HCD}, make_synth_tensor(rng, GGMLType::Q8_0, {LR, HCD}));
        w1.add_tensor(bn("hc_ffn_down_inject.weight"), GGMLType::Q8_0, {HCD, LR + HC}, make_synth_tensor(rng, GGMLType::Q8_0, {HCD, LR + HC}));

        bool is_recr = (il < n_layer) && ((il + 1) % 4 != 0);
        if (is_recr) {
            w1.add_tensor(bn("attn_qkv_gate.weight"), dq, {E, conv_dim + ssm_d_inner}, make_synth_tensor(rng, dq, {E, conv_dim + ssm_d_inner}));
            w1.add_tensor(bn("ssm_conv1d.weight"), GGMLType::F32, {4, conv_dim}, make_synth_tensor(rng, GGMLType::F32, {4, conv_dim}, 0.1f));
            w1.add_tensor(bn("ssm_dt.bias"), GGMLType::F32, {ssm_dt_rank}, make_f32_vec(std::vector<float>(ssm_dt_rank, 0.1f)));
            w1.add_tensor(bn("ssm_a"), GGMLType::F32, {ssm_dt_rank}, make_f32_vec(std::vector<float>(ssm_dt_rank, -0.5f)));
            w1.add_tensor(bn("ssm_beta_alpha.weight"), GGMLType::BF16, {E, 2 * ssm_dt_rank}, make_synth_tensor(rng, GGMLType::BF16, {E, 2 * ssm_dt_rank}));
            w1.add_tensor(bn("ssm_norm.weight"), GGMLType::F32, {ssm_d_state}, make_synth_tensor(rng, GGMLType::F32, {ssm_d_state}, 0.0f, true));
            w1.add_tensor(bn("ssm_out.weight"), dq, {ssm_d_inner, E}, make_synth_tensor(rng, dq, {ssm_d_inner, E}));
        } else {
            w1.add_tensor(bn("attn_q.weight"), dq, {E, 2 * n_head * head_dim}, make_synth_tensor(rng, dq, {E, 2 * n_head * head_dim}));
            w1.add_tensor(bn("attn_k.weight"), GGMLType::BF16, {E, n_head_kv * head_dim}, make_synth_tensor(rng, GGMLType::BF16, {E, n_head_kv * head_dim}));
            w1.add_tensor(bn("attn_v.weight"), GGMLType::BF16, {E, n_head_kv * head_dim}, make_synth_tensor(rng, GGMLType::BF16, {E, n_head_kv * head_dim}));
            w1.add_tensor(bn("attn_output.weight"), dq, {n_head * head_dim, E}, make_synth_tensor(rng, dq, {n_head * head_dim, E}));
            w1.add_tensor(bn("attn_q_norm.weight"), GGMLType::F32, {head_dim}, make_synth_tensor(rng, GGMLType::F32, {head_dim}, 0.0f, true));
            w1.add_tensor(bn("attn_k_norm.weight"), GGMLType::F32, {head_dim}, make_synth_tensor(rng, GGMLType::F32, {head_dim}, 0.0f, true));
            w1.add_tensor(bn("indexer.q_proj.weight"), GGMLType::BF16, {E, idx_n_head * idx_head_dim}, make_synth_tensor(rng, GGMLType::BF16, {E, idx_n_head * idx_head_dim}));
            w1.add_tensor(bn("indexer.k_proj.weight"), GGMLType::BF16, {E, idx_head_dim}, make_synth_tensor(rng, GGMLType::BF16, {E, idx_head_dim}));
            w1.add_tensor(bn("indexer.q_norm.weight"), GGMLType::F32, {idx_head_dim}, make_synth_tensor(rng, GGMLType::F32, {idx_head_dim}, 0.0f, true));
            w1.add_tensor(bn("indexer.k_norm.weight"), GGMLType::F32, {idx_head_dim}, make_synth_tensor(rng, GGMLType::F32, {idx_head_dim}, 0.0f, true));
        }

        if (il == 1) {
            uint32_t ple_in = ple_dim * ple_heads;
            w1.add_tensor(bn("ple_key.weight"), GGMLType::BF16, {ple_in, HCD}, make_synth_tensor(rng, GGMLType::BF16, {ple_in, HCD}));
            w1.add_tensor(bn("ple_value.weight"), GGMLType::BF16, {ple_in, E}, make_synth_tensor(rng, GGMLType::BF16, {ple_in, E}));
            w1.add_tensor(bn("ple_norm_key.weight"), GGMLType::F32, {E, HC}, make_synth_tensor(rng, GGMLType::F32, {E, HC}, 0.0f, true));
            w1.add_tensor(bn("ple_norm_query.weight"), GGMLType::F32, {E, HC}, make_synth_tensor(rng, GGMLType::F32, {E, HC}, 0.0f, true));
            w1.add_tensor(bn("ple_norm_conv.weight"), GGMLType::F32, {E, HC}, make_synth_tensor(rng, GGMLType::F32, {E, HC}, 0.0f, true));
            w1.add_tensor(bn("ple_conv1d.weight"), GGMLType::BF16, {4, 1, HCD}, make_synth_tensor(rng, GGMLType::BF16, {4, 1, HCD}, 0.1f));
        }

        w1.add_tensor(bn("ffn_gate_inp.weight"), GGMLType::F32, {E, n_expert}, make_synth_tensor(rng, GGMLType::F32, {E, n_expert}, 0.1f));
        w1.add_tensor(bn("ffn_gate_exps.weight"), egq, {E, n_ff_exp, n_expert}, make_synth_tensor(rng, egq, {E, n_ff_exp, n_expert}));
        w1.add_tensor(bn("ffn_up_exps.weight"), egq, {E, n_ff_exp, n_expert}, make_synth_tensor(rng, egq, {E, n_ff_exp, n_expert}));
        w1.add_tensor(bn("ffn_down_exps.weight"), edq, {n_ff_exp, E, n_expert}, make_synth_tensor(rng, edq, {n_ff_exp, E, n_expert}));

        w1.add_tensor(bn("ffn_gate_inp_shexp.weight"), GGMLType::F32, {E}, make_synth_tensor(rng, GGMLType::F32, {E}, 0.1f));
        w1.add_tensor(bn("ffn_gate_shexp.weight"), GGMLType::Q8_0, {E, n_ff_shexp}, make_synth_tensor(rng, GGMLType::Q8_0, {E, n_ff_shexp}));
        w1.add_tensor(bn("ffn_up_shexp.weight"), GGMLType::Q8_0, {E, n_ff_shexp}, make_synth_tensor(rng, GGMLType::Q8_0, {E, n_ff_shexp}));
        w1.add_tensor(bn("ffn_down_shexp.weight"), GGMLType::Q8_0, {n_ff_shexp, E}, make_synth_tensor(rng, GGMLType::Q8_0, {n_ff_shexp, E}));

        if (il == n_layer) {
            w1.add_tensor(bn("nextn.eh_proj.weight"), GGMLType::Q4_K, {2 * E, E}, make_synth_tensor(rng, GGMLType::Q4_K, {2 * E, E}));
            w1.add_tensor(bn("nextn.enorm.weight"), GGMLType::F32, {E}, make_synth_tensor(rng, GGMLType::F32, {E}, 0.0f, true));
            w1.add_tensor(bn("nextn.hnorm.weight"), GGMLType::F32, {HCD}, make_synth_tensor(rng, GGMLType::F32, {HCD}, 0.0f, true));
            w1.add_tensor(bn("nextn.hc_head_norm.weight"), GGMLType::F32, {E, HC}, make_synth_tensor(rng, GGMLType::F32, {E, HC}, 0.0f, true));
            w1.add_tensor(bn("nextn.hc_head_down.weight"), GGMLType::Q4_K, {HCD, LR}, make_synth_tensor(rng, GGMLType::Q4_K, {HCD, LR}));
            w1.add_tensor(bn("nextn.hc_head_up.weight"), GGMLType::Q4_K, {LR, HCD}, make_synth_tensor(rng, GGMLType::Q4_K, {LR, HCD}));
        }
    }

    SynthModelPaths paths;
    paths.model_part1 = (fs::path(out_dir) / "Synth-Qwen4-GSQ-RCO-00001-of-00002.gguf").string();
    paths.model_part2_ngram = (fs::path(out_dir) / "Synth-Qwen4-GSQ-RCO-00002-of-00002.gguf").string();
    paths.mmproj_path = (fs::path(out_dir) / "mmproj-Synth-Qwen4-BF16.gguf").string();
    w1.write_to_file(paths.model_part1);

    // Part 2: n-gram table
    GGUFWriter w2;
    w2.add_u32("split.no", 1);
    w2.add_u32("split.count", 2);
    w2.add_tensor("per_layer_token_embd.weight", GGMLType::BF16, {ple_dim, ple_rows},
                  make_synth_tensor(rng, GGMLType::BF16, {ple_dim, ple_rows}, 0.2f));
    w2.write_to_file(paths.model_part2_ngram);

    // Vision mmproj (mini 2-block ViT matching qwen3vl_merger layout)
    GGUFWriter wv;
    const uint32_t VE = 256, VFF = 512, VH = 4, VBLK = 2;
    wv.add_str("general.architecture", "clip");
    wv.add_str("general.type", "mmproj");
    wv.add_str("clip.projector_type", "qwen3vl_merger");
    wv.add_u32("clip.vision.projection_dim", E);
    wv.add_u32("clip.vision.image_size", 128);
    wv.add_u32("clip.vision.patch_size", 16);
    wv.add_u32("clip.vision.embedding_length", VE);
    wv.add_u32("clip.vision.feed_forward_length", VFF);
    wv.add_u32("clip.vision.block_count", VBLK);
    wv.add_u32("clip.vision.attention.head_count", VH);
    wv.add_u32("clip.vision.spatial_merge_size", 2);
    wv.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    wv.add_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    wv.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    wv.add_tensor("v.patch_embd.weight", GGMLType::F32, {16, 16, 3, VE}, make_synth_tensor(rng, GGMLType::F32, {16, 16, 3, VE}, 0.02f));
    wv.add_tensor("v.patch_embd.weight.1", GGMLType::F32, {16, 16, 3, VE}, make_synth_tensor(rng, GGMLType::F32, {16, 16, 3, VE}, 0.02f));
    wv.add_tensor("v.patch_embd.bias", GGMLType::F32, {VE}, make_synth_tensor(rng, GGMLType::F32, {VE}, 0.01f));
    wv.add_tensor("v.position_embd.weight", GGMLType::F32, {VE, 64}, make_synth_tensor(rng, GGMLType::F32, {VE, 64}, 0.02f));
    wv.add_tensor("v.post_ln.weight", GGMLType::F32, {VE}, make_synth_tensor(rng, GGMLType::F32, {VE}, 0.0f, true));
    wv.add_tensor("v.post_ln.bias", GGMLType::F32, {VE}, make_f32_vec(std::vector<float>(VE, 0.0f)));
    wv.add_tensor("mm.0.weight", GGMLType::BF16, {VE * 4, VE * 4}, make_synth_tensor(rng, GGMLType::BF16, {VE * 4, VE * 4}));
    wv.add_tensor("mm.0.bias", GGMLType::F32, {VE * 4}, make_f32_vec(std::vector<float>(VE * 4, 0.0f)));
    wv.add_tensor("mm.2.weight", GGMLType::BF16, {VE * 4, E}, make_synth_tensor(rng, GGMLType::BF16, {VE * 4, E}));
    wv.add_tensor("mm.2.bias", GGMLType::F32, {E}, make_f32_vec(std::vector<float>(E, 0.0f)));

    for (uint32_t il = 0; il < VBLK; ++il) {
        auto bn = [&](const std::string& s) { return "v.blk." + std::to_string(il) + "." + s; };
        wv.add_tensor(bn("ln1.weight"), GGMLType::F32, {VE}, make_synth_tensor(rng, GGMLType::F32, {VE}, 0.0f, true));
        wv.add_tensor(bn("ln1.bias"), GGMLType::F32, {VE}, make_f32_vec(std::vector<float>(VE, 0.0f)));
        wv.add_tensor(bn("ln2.weight"), GGMLType::F32, {VE}, make_synth_tensor(rng, GGMLType::F32, {VE}, 0.0f, true));
        wv.add_tensor(bn("ln2.bias"), GGMLType::F32, {VE}, make_f32_vec(std::vector<float>(VE, 0.0f)));
        wv.add_tensor(bn("attn_qkv.weight"), GGMLType::BF16, {VE, 3 * VE}, make_synth_tensor(rng, GGMLType::BF16, {VE, 3 * VE}));
        wv.add_tensor(bn("attn_qkv.bias"), GGMLType::F32, {3 * VE}, make_f32_vec(std::vector<float>(3 * VE, 0.0f)));
        wv.add_tensor(bn("attn_out.weight"), GGMLType::BF16, {VE, VE}, make_synth_tensor(rng, GGMLType::BF16, {VE, VE}));
        wv.add_tensor(bn("attn_out.bias"), GGMLType::F32, {VE}, make_f32_vec(std::vector<float>(VE, 0.0f)));
        wv.add_tensor(bn("ffn_up.weight"), GGMLType::BF16, {VE, VFF}, make_synth_tensor(rng, GGMLType::BF16, {VE, VFF}));
        wv.add_tensor(bn("ffn_up.bias"), GGMLType::F32, {VFF}, make_f32_vec(std::vector<float>(VFF, 0.0f)));
        wv.add_tensor(bn("ffn_down.weight"), GGMLType::BF16, {VFF, VE}, make_synth_tensor(rng, GGMLType::BF16, {VFF, VE}));
        wv.add_tensor(bn("ffn_down.bias"), GGMLType::F32, {VE}, make_f32_vec(std::vector<float>(VE, 0.0f)));
    }
    wv.write_to_file(paths.mmproj_path);
    return paths;
}

} // namespace nuomi
