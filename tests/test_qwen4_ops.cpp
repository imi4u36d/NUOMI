#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/qwen4_model.h"
#include "nuomi/synth.h"
#include "nuomi/vision.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

using namespace nuomi;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK FAILED: %s (%s:%d)\n", #cond, __FILE__, __LINE__); std::abort(); } } while (0)


static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

static void test_moe_gpu_vs_cpu(MetalContext& ctx) {
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    const uint32_t M = 2, E = 256, ff = 256, n_exp = 16, top_k = 4;
    std::vector<float> X(M * E), rlogits(M * n_exp);
    for (float& v : X) v = dist(rng);
    for (float& v : rlogits) v = dist(rng);

    size_t sg = ggml_nbytes(GGMLType::IQ2_XXS, E, ff);
    size_t su = ggml_nbytes(GGMLType::IQ1_M, E, ff);
    size_t sd = ggml_nbytes(GGMLType::IQ3_S, ff, E);

    std::vector<uint8_t> wg(n_exp * sg), wu(n_exp * su), wd(n_exp * sd);
    std::vector<float> tmp(std::max(E, ff));
    for (uint32_t e = 0; e < n_exp; ++e) {
        for (uint32_t r = 0; r < ff; ++r) {
            for (float& v : tmp) v = dist(rng);
            quantize_row(GGMLType::IQ2_XXS, tmp.data(), wg.data() + e * sg + r * ggml_row_size(GGMLType::IQ2_XXS, E), E);
            for (float& v : tmp) v = dist(rng);
            quantize_row(GGMLType::IQ1_M, tmp.data(), wu.data() + e * su + r * ggml_row_size(GGMLType::IQ1_M, E), E);
        }
        for (uint32_t r = 0; r < E; ++r) {
            for (float& v : tmp) v = dist(rng);
            quantize_row(GGMLType::IQ3_S, tmp.data(), wd.data() + e * sd + r * ggml_row_size(GGMLType::IQ3_S, ff), ff);
        }
    }

    auto bx = ctx.alloc_shared(X.size() * 4); std::memcpy(bx->cpu_ptr, X.data(), X.size() * 4);
    auto br = ctx.alloc_shared(rlogits.size() * 4); std::memcpy(br->cpu_ptr, rlogits.data(), rlogits.size() * 4);
    auto bwg = ctx.alloc_shared(wg.size()); std::memcpy(bwg->cpu_ptr, wg.data(), wg.size());
    auto bwu = ctx.alloc_shared(wu.size()); std::memcpy(bwu->cpu_ptr, wu.data(), wu.size());
    auto bwd = ctx.alloc_shared(wd.size()); std::memcpy(bwd->cpu_ptr, wd.data(), wd.size());
    auto bids = ctx.alloc_shared(M * top_k * 4);
    auto bwts = ctx.alloc_shared(M * top_k * 4);
    auto bg_out = ctx.alloc_shared(M * top_k * ff * 4);
    auto bu_out = ctx.alloc_shared(M * top_k * ff * 4);
    auto bact = ctx.alloc_shared(M * top_k * ff * 4);
    auto by = ctx.alloc_shared(M * E * 4);

    ctx.begin_batch();
    k_moe_router_topk(ctx, {br.get(), 0}, {bids.get(), 0}, {bwts.get(), 0}, n_exp, top_k, M);
    k_moe_expert_gemv(ctx, GGMLType::IQ2_XXS, {bx.get(), 0}, {bwg.get(), 0}, {bids.get(), 0}, {bg_out.get(), 0},
                      M, ff, E, top_k, static_cast<uint32_t>(sg), false);
    k_moe_expert_gemv(ctx, GGMLType::IQ1_M, {bx.get(), 0}, {bwu.get(), 0}, {bids.get(), 0}, {bu_out.get(), 0},
                      M, ff, E, top_k, static_cast<uint32_t>(su), false);
    k_silu_mul(ctx, {bg_out.get(), 0}, {bu_out.get(), 0}, {bact.get(), 0}, M * top_k * ff);
    k_moe_down_weighted(ctx, GGMLType::IQ3_S, {bact.get(), 0}, {bwd.get(), 0}, {bids.get(), 0}, {bwts.get(), 0},
                        {by.get(), 0}, M, E, ff, top_k, static_cast<uint32_t>(sd));
    ctx.end_batch_and_wait();

    // CPU reference
    std::vector<float> y_cpu(M * E, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<std::pair<float, uint32_t>> probs(n_exp);
        float mx = -1e30f;
        for (uint32_t e = 0; e < n_exp; ++e) mx = std::max(mx, rlogits[m * n_exp + e]);
        float s = 0.0f;
        for (uint32_t e = 0; e < n_exp; ++e) { probs[e] = {std::exp(rlogits[m * n_exp + e] - mx), e}; s += probs[e].first; }
        for (auto& p : probs) p.first /= s;
        std::partial_sort(probs.begin(), probs.begin() + top_k, probs.end(),
                          [](auto& a, auto& b) { return a.first > b.first; });
        float ws = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) ws += probs[k].first;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t eid = probs[k].second;
            float ew = probs[k].first / ws;
            std::vector<float> gv(ff), uv(ff), dv(E);
            gemm_cpu_ref(GGMLType::IQ2_XXS, X.data() + m * E, wg.data() + eid * sg, gv.data(), 1, ff, E);
            gemm_cpu_ref(GGMLType::IQ1_M, X.data() + m * E, wu.data() + eid * su, uv.data(), 1, ff, E);
            for (uint32_t i = 0; i < ff; ++i) gv[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
            gemm_cpu_ref(GGMLType::IQ3_S, gv.data(), wd.data() + eid * sd, dv.data(), 1, E, ff);
            for (uint32_t d = 0; d < E; ++d) y_cpu[m * E + d] += ew * dv[d];
        }
    }
    std::vector<float> y_gpu(M * E);
    std::memcpy(y_gpu.data(), by->cpu_ptr, M * E * 4);
    float err = max_abs_diff(y_gpu, y_cpu);
    std::printf("[PASS] MoE Router+IQ2_XXS/IQ1_M/IQ3_S GPU vs CPU max_err=%.6f\n", err);
    CHECK(err < 1e-3f);
}

static void test_moe_grouped_gpu_vs_cpu(MetalContext& ctx) {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    const uint32_t E = 256, ff = 256, n_exp = 16, top_k = 8;
    size_t sg = ggml_nbytes(GGMLType::IQ3_S, E, ff);
    size_t sd = ggml_nbytes(GGMLType::IQ3_S, ff, E);

    std::vector<uint8_t> wg(n_exp * sg), wu(n_exp * sg), wd(n_exp * sd);
    std::vector<float> tmp(E);
    for (uint32_t e = 0; e < n_exp; ++e) {
        for (uint32_t r = 0; r < ff; ++r) {
            for (float& v : tmp) v = dist(rng);
            quantize_row(GGMLType::IQ3_S, tmp.data(), wg.data() + e * sg + r * ggml_row_size(GGMLType::IQ3_S, E), E);
            for (float& v : tmp) v = dist(rng);
            quantize_row(GGMLType::IQ3_S, tmp.data(), wu.data() + e * sg + r * ggml_row_size(GGMLType::IQ3_S, E), E);
        }
        for (uint32_t r = 0; r < E; ++r) {
            for (float& v : tmp) v = dist(rng);
            quantize_row(GGMLType::IQ3_S, tmp.data(), wd.data() + e * sd + r * ggml_row_size(GGMLType::IQ3_S, ff), ff);
        }
    }
    auto bwg = ctx.alloc_shared(wg.size()); std::memcpy(bwg->cpu_ptr, wg.data(), wg.size());
    auto bwu = ctx.alloc_shared(wu.size()); std::memcpy(bwu->cpu_ptr, wu.data(), wu.size());
    auto bwd = ctx.alloc_shared(wd.size()); std::memcpy(bwd->cpu_ptr, wd.data(), wd.size());
    auto buniq = ctx.alloc_shared(2048);

    for (uint32_t M : {2u, 3u, 4u}) {
        std::vector<float> X(M * E), rlogits(M * n_exp);
        for (float& v : X) v = dist(rng);
        for (float& v : rlogits) v = dist(rng);
        // Force partial overlap across tokens (token 0 & 1 close, last distinct)
        if (M >= 2) {
            for (uint32_t e = 0; e < n_exp; ++e) rlogits[e] += (e < 4 ? 2.0f : 0.0f);
            for (uint32_t e = 0; e < n_exp; ++e) rlogits[n_exp + e] += (e < 4 ? 1.8f : 0.0f);
        }

        auto bx = ctx.alloc_shared(X.size() * 4); std::memcpy(bx->cpu_ptr, X.data(), X.size() * 4);
        auto br = ctx.alloc_shared(rlogits.size() * 4); std::memcpy(br->cpu_ptr, rlogits.data(), rlogits.size() * 4);
        auto bids = ctx.alloc_shared(M * top_k * 4);
        auto bwts = ctx.alloc_shared(M * top_k * 4);
        auto bact_ref = ctx.alloc_shared(M * top_k * ff * 4);
        auto bact_grp = ctx.alloc_shared(M * top_k * ff * 4);
        auto by_ref = ctx.alloc_shared(M * E * 4);
        auto by_grp = ctx.alloc_shared(M * E * 4);

        ctx.begin_batch(true);
        k_moe_router_topk(ctx, {br.get(), 0}, {bids.get(), 0}, {bwts.get(), 0}, n_exp, top_k, M);
        ctx.memory_barrier();
        k_moe_gate_up_swiglu(ctx, GGMLType::IQ3_S, {bx.get(), 0}, {bwg.get(), 0}, {bwu.get(), 0},
                             {bids.get(), 0}, {bact_ref.get(), 0}, M, ff, E, top_k, static_cast<uint32_t>(sg));
        ctx.memory_barrier();
        k_moe_down_weighted(ctx, GGMLType::IQ3_S, {bact_ref.get(), 0}, {bwd.get(), 0}, {bids.get(), 0},
                            {bwts.get(), 0}, {by_ref.get(), 0}, M, E, ff, top_k, static_cast<uint32_t>(sd));
        ctx.end_batch_and_wait();

        ctx.begin_batch(true);
        k_moe_router_topk_grouped(ctx, {br.get(), 0}, {bids.get(), 0}, {bwts.get(), 0}, {buniq.get(), 0}, n_exp, top_k, M);
        ctx.memory_barrier();
        k_moe_gate_up_swiglu_grouped(ctx, GGMLType::IQ3_S, {bx.get(), 0}, {bwg.get(), 0}, {bwu.get(), 0},
                                     {buniq.get(), 0}, {bact_grp.get(), 0}, M, ff, E, top_k, static_cast<uint32_t>(sg));
        ctx.memory_barrier();
        if (M <= 3u) {
            k_moe_down_grouped(ctx, GGMLType::IQ3_S, {bact_grp.get(), 0}, {bwd.get(), 0},
                               {bwts.get(), 0}, {buniq.get(), 0}, {by_grp.get(), 0}, M, E, ff, top_k, static_cast<uint32_t>(sd));
        } else {
            k_moe_down_weighted(ctx, GGMLType::IQ3_S, {bact_grp.get(), 0}, {bwd.get(), 0}, {bids.get(), 0},
                                {bwts.get(), 0}, {by_grp.get(), 0}, M, E, ff, top_k, static_cast<uint32_t>(sd));
        }
        ctx.end_batch_and_wait();

        std::vector<float> a_ref(M * top_k * ff), a_grp(M * top_k * ff);
        std::memcpy(a_ref.data(), bact_ref->cpu_ptr, a_ref.size() * 4);
        std::memcpy(a_grp.data(), bact_grp->cpu_ptr, a_grp.size() * 4);
        float err_act = max_abs_diff(a_ref, a_grp);

        std::vector<float> y_ref(M * E), y_grp(M * E);
        std::memcpy(y_ref.data(), by_ref->cpu_ptr, y_ref.size() * 4);
        std::memcpy(y_grp.data(), by_grp->cpu_ptr, y_grp.size() * 4);
        float err_y = max_abs_diff(y_ref, y_grp);
        std::printf("[PASS] Grouped MoE M=%u (n_uniq=%u) act_err=%.6f y_err=%.6f\n",
                    M, static_cast<const uint32_t*>(buniq->cpu_ptr)[0], err_act, err_y);
        CHECK(err_act < 1e-4f);
        CHECK(err_y < 1e-4f);
    }
}

int main() {
    auto ctx = MetalContext::create();
    test_moe_gpu_vs_cpu(*ctx);
    test_moe_grouped_gpu_vs_cpu(*ctx);

    // Generate synthetic suite to test all Qwen4 ops (HC, GDN, QSA dense+sparse, PLE, MTP, Vision)
    std::string dir = "/tmp/nuomi_test_ops_synth";
    auto paths = generate_synthetic_qwen4_suite(dir, 999);

    auto m_gpu = Qwen4ExpModel::load(*ctx, paths.model_part1, "", 256);
    auto m_cpu = Qwen4ExpModel::load(*ctx, paths.model_part1, "", 256);

    // 1. Test PLE n-gram hashing edge cases (EOS reset)
    auto rows1 = m_gpu->compute_ple_rows({10, 20, 256, 30, 40}, 0); // 256 = EOS
    auto rows2 = m_gpu->compute_ple_rows({30, 40}, 0); // fresh seq starting at 30, 40
    // Token index 3 (tok=30) after EOS should match fresh token index 0 (tok=30)!
    // Token index 4 (tok=40) after [EOS, 30] should match fresh token index 1 (tok=40 after [missing=EOS, 30])!
    uint32_t nh = m_gpu->hparams().ple_n_heads;
    for (uint32_t h = 0; h < nh; ++h) {
        CHECK(rows1[3 * nh + h] == rows2[0 * nh + h]);
        CHECK(rows1[4 * nh + h] == rows2[1 * nh + h]);
    }
    std::cout << "[PASS] PLE/Engram multi-head prime-modulo hash & EOS reset\n";

    // 2. Test Prefill (T=24 -> triggers QSA sparse indexer since top_k=16, kpool=4!) GPU vs CPU reference
    std::vector<int32_t> prompt;
    for (int i = 0; i < 24; ++i) prompt.push_back(10 + (i % 50));

    std::vector<float> logits_g, logits_c, h_g, h_c;
    m_gpu->forward_gpu(prompt, logits_g, &h_g, false);
    m_cpu->forward_cpu_ref(prompt, logits_c, &h_c, false);

    float prefill_err = max_abs_diff(logits_g, logits_c);
    uint32_t HCD = m_gpu->hparams().n_embd * m_gpu->hparams().hc_mult;
    std::vector<float> h_last_g(h_g.end() - HCD, h_g.end());
    std::vector<float> h_last_c(h_c.end() - HCD, h_c.end());
    float h_last_err = max_abs_diff(h_last_g, h_last_c);
    float h_last_max = 1e-6f;
    for (float v : h_last_c) h_last_max = std::max(h_last_max, std::fabs(v));
    float h_rel = h_last_err / h_last_max;
    std::printf("[PASS] Trunk Prefill (T=24, GDN+PLE+QSA sparse indexer) GPU vs CPU logits_err=%.6f h_last_err=%.6f (rel=%.6f)\n",
                prefill_err, h_last_err, h_rel);
    CHECK(prefill_err < 2e-2f);
    CHECK(h_rel < 2e-2f);

    // 3. Test 4 sequential Decode steps GPU vs CPU (including QSA sparse + GDN recurrent + PLE conv history)
    for (int step = 0; step < 4; ++step) {
        int32_t tok = 15 + step;
        m_gpu->forward_gpu({tok}, logits_g, &h_g, false);
        m_cpu->forward_cpu_ref({tok}, logits_c, &h_c, false);
        float dec_err = max_abs_diff(logits_g, logits_c);
        std::printf("[PASS] Decode step %d GPU vs CPU logits_err=%.6f\n", step, dec_err);
        CHECK(dec_err < 2e-2f);
    }

    // 4. Test MTP blk.40 GPU vs CPU reference
    std::vector<float> mtp_lg, mtp_lc, mtp_hg, mtp_hc;
    m_gpu->forward_mtp_gpu(42, h_g, 28, mtp_lg, mtp_hg);
    m_cpu->forward_mtp_cpu_ref(42, h_c, 28, mtp_lc, mtp_hc);
    float mtp_err = max_abs_diff(mtp_lg, mtp_lc);
    std::printf("[PASS] MTP blk.40 GPU vs CPU logits_err=%.6f\n", mtp_err);
    CHECK(mtp_err < 2e-2f);

    // 5. Test VisionEncoder (mmproj) on synthetic 64x64 RGB buffer
    auto vis = VisionEncoder::load(*ctx, paths.mmproj_path);
    std::vector<float> rgb(3 * 64 * 64, 0.25f);
    auto vout = vis->encode_rgb_buffer(rgb.data(), 64, 64);
    CHECK(vout.grid_w == 2 && vout.grid_h == 2 && vout.n_tokens == 4);
    CHECK(vout.embeddings.size() == 4 * 256);
    for (float x : vout.embeddings) CHECK(std::isfinite(x));
    std::cout << "[PASS] VisionEncoder (ViT + 2D M-RoPE + qwen3vl_merger) output finite [4 x 256]\n";

    std::filesystem::remove_all(dir);
    std::cout << "ALL QWEN4 OPERATORS PASSED!\n";
    return 0;
}
