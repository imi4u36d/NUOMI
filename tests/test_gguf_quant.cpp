#include "nuomi/gguf.h"
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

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


static void test_gguf_multipart_roundtrip() {
    namespace fs = std::filesystem;
    std::string dir = "/tmp/nuomi_test_gguf_rt";
    fs::create_directories(dir);
    std::string p1 = dir + "/Model-00001-of-00002.gguf";
    std::string p2 = dir + "/Model-00002-of-00002.gguf";
    std::string p_ple = dir + "/custom_ngram.gguf";

    GGUFWriter w1;
    w1.add_str("general.architecture", "qwen4exp");
    w1.add_u32("qwen4exp.embedding_length", 256);
    w1.add_u64_arr("qwen4exp.ple.layer_multipliers", {11ULL, 22ULL, 33ULL});
    std::vector<float> fvec(256, 1.5f);
    std::vector<uint8_t> fbytes(fvec.size() * sizeof(float));
    std::memcpy(fbytes.data(), fvec.data(), fbytes.size());
    w1.add_tensor("test.w", GGMLType::F32, {256, 1}, fbytes);
    w1.write_to_file(p1);

    GGUFWriter w2;
    std::vector<uint16_t> bf_orig(128, fp32_to_bf16(0.5f));
    std::vector<uint8_t> b2(bf_orig.size() * 2);
    std::memcpy(b2.data(), bf_orig.data(), b2.size());
    w2.add_tensor("per_layer_token_embd.weight", GGMLType::BF16, {128, 1}, b2);
    w2.write_to_file(p2);

    GGUFWriter wple;
    std::vector<uint16_t> bf_ov(128, fp32_to_bf16(2.25f));
    std::vector<uint8_t> b3(bf_ov.size() * 2);
    std::memcpy(b3.data(), bf_ov.data(), b3.size());
    wple.add_tensor("per_layer_token_embd.weight", GGMLType::BF16, {128, 1}, b3);
    wple.write_to_file(p_ple);

    // 1. Auto-discovery of -00002-of-00002.gguf
    auto mf1 = GGUFModelFiles::open(p1);
    CHECK(mf1->files().size() == 2);
    CHECK(mf1->require_str("general.architecture") == "qwen4exp");
    CHECK(mf1->require_u32("qwen4exp.embedding_length") == 256);
    auto mul = mf1->get_u64_arr("qwen4exp.ple.layer_multipliers");
    CHECK(mul.size() == 3 && mul[2] == 33ULL);
    const auto* t_ple = mf1->find_tensor("per_layer_token_embd.weight");
    CHECK(t_ple && t_ple->type == GGMLType::BF16);
    CHECK(std::fabs(bf16_to_fp32(reinterpret_cast<const uint16_t*>(t_ple->ptr)[0]) - 0.5f) < 1e-5f);

    // 2. Explicit --ple override
    auto mf2 = GGUFModelFiles::open(p1, p_ple);
    const auto* t_ple2 = mf2->find_tensor("per_layer_token_embd.weight");
    CHECK(t_ple2 != nullptr);
    CHECK(std::fabs(bf16_to_fp32(reinterpret_cast<const uint16_t*>(t_ple2->ptr)[0]) - 2.25f) < 1e-5f);

    fs::remove_all(dir);
    std::cout << "[PASS] GGUF v3 multi-part & --ple override roundtrip\n";
}

int main() {
    test_gguf_multipart_roundtrip();

    auto ctx = MetalContext::create();
    std::cout << "[INFO] GPU: " << ctx->device_info().name << " | UMA=" << ctx->device_info().has_unified_memory << "\n";

    const std::vector<GGMLType> all_16 = {
        GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0,
        GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K,
        GGMLType::IQ4_NL, GGMLType::IQ4_XS,
        GGMLType::IQ3_XXS, GGMLType::IQ3_S,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ2_S,
        GGMLType::IQ1_S, GGMLType::IQ1_M
    };

    const uint32_t M_gemv = 4;
    const uint32_t M_mpp  = 32;
    const uint32_t N = 64;
    const uint32_t K = 512;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> X(M_mpp * K);
    for (float& v : X) v = dist(rng);

    auto buf_X = ctx->alloc_shared(M_mpp * K * sizeof(float));
    std::memcpy(buf_X->cpu_ptr, X.data(), X.size() * sizeof(float));

    GPUScratch scratch;
    for (GGMLType t : all_16) {
        size_t rbytes = ggml_row_size(t, K);
        std::vector<uint8_t> W_raw(N * rbytes);
        std::vector<float> W_f32(N * K);
        for (uint32_t n = 0; n < N; ++n) {
            std::vector<float> row(K);
            for (uint32_t k = 0; k < K; ++k) row[k] = dist(rng);
            quantize_row(t, row.data(), W_raw.data() + n * rbytes, K);
            dequantize_row(t, W_raw.data() + n * rbytes, W_f32.data() + n * K, K);
        }

        auto buf_W = ctx->alloc_shared(W_raw.size());
        std::memcpy(buf_W->cpu_ptr, W_raw.data(), W_raw.size());

        // 1. Test GPU dequant_to_f16 vs CPU dequantize_row
        auto buf_W_f16 = ctx->alloc_shared(N * K * sizeof(uint16_t));
        k_dequant_f16(*ctx, t, {buf_W.get(), 0}, {buf_W_f16.get(), 0}, N, K);
        const uint16_t* gpu_h = static_cast<const uint16_t*>(buf_W_f16->cpu_ptr);
        float max_dq_err = 0.0f;
        for (size_t i = 0; i < N * K; ++i) {
            float g = fp16_to_fp32(gpu_h[i]);
            float c = fp16_to_fp32(fp32_to_fp16(W_f32[i]));
            max_dq_err = std::max(max_dq_err, std::fabs(g - c));
        }

        // 2. Test GEMV (M=4)
        std::vector<float> Y_cpu(M_gemv * N, 0.0f);
        gemm_cpu_ref(t, X.data(), W_raw.data(), Y_cpu.data(), M_gemv, N, K);
        auto buf_Y_gemv = ctx->alloc_shared(M_gemv * N * sizeof(float));
        k_matmul(*ctx, scratch, t, {buf_X.get(), 0}, {buf_W.get(), 0}, {buf_Y_gemv.get(), 0},
                 M_gemv, N, K, true);
        const float* yg = static_cast<const float*>(buf_Y_gemv->cpu_ptr);
        float max_gemv_err = 0.0f;
        for (size_t i = 0; i < M_gemv * N; ++i) {
            max_gemv_err = std::max(max_gemv_err, std::fabs(yg[i] - Y_cpu[i]));
        }

        // 3. Test Metal 4 MPP matmul2d (M=32)
        std::vector<float> Y_cpu_mpp(M_mpp * N, 0.0f);
        gemm_cpu_ref(t, X.data(), W_raw.data(), Y_cpu_mpp.data(), M_mpp, N, K);
        auto buf_Y_mpp = ctx->alloc_shared(M_mpp * N * sizeof(float));
        k_matmul(*ctx, scratch, t, {buf_X.get(), 0}, {buf_W.get(), 0}, {buf_Y_mpp.get(), 0},
                 M_mpp, N, K, false);
        const float* ym = static_cast<const float*>(buf_Y_mpp->cpu_ptr);
        float max_mpp_err = 0.0f;
        for (size_t i = 0; i < M_mpp * N; ++i) {
            max_mpp_err = std::max(max_mpp_err, std::fabs(ym[i] - Y_cpu_mpp[i]));
        }

        std::printf("[PASS] %-8s | dequant_err=%.6f | gemv_err=%.6f | mpp_matmul2d_err=%.6f\n",
                    ggml_type_name(t), max_dq_err, max_gemv_err, max_mpp_err);

        CHECK(max_dq_err < 1e-3f);
        CHECK(max_gemv_err < 1e-3f);
        CHECK(max_mpp_err < 5e-2f); // FP16 inputs in MPP tensor ops

        // 4. Test M=1 fast paths: sk4 (N=64, K=1024), 2r (N=512, K=512), 4r (N=4096, K=256)
        struct M1Case { uint32_t N; uint32_t K; const char* tag; };
        const M1Case m1_cases[] = {{64, 1024, "sk4"}, {512, 512, "2r"}, {4096, 256, "4r"}};
        for (const auto& mc : m1_cases) {
            std::vector<float> xm1(mc.K);
            for (uint32_t k = 0; k < mc.K; ++k) xm1[k] = dist(rng);
            size_t rb_mc = ggml_row_size(t, mc.K);
            std::vector<uint8_t> w_mc(static_cast<size_t>(mc.N) * rb_mc);
            // Tile 16 distinct quantized rows across mc.N for fast CPU ref setup
            std::vector<uint8_t> base_rows(16 * rb_mc);
            std::vector<float> base_f32(16 * mc.K);
            for (uint32_t r = 0; r < 16; ++r) {
                std::vector<float> row(mc.K);
                for (uint32_t k = 0; k < mc.K; ++k) row[k] = dist(rng);
                quantize_row(t, row.data(), base_rows.data() + r * rb_mc, mc.K);
                dequantize_row(t, base_rows.data() + r * rb_mc, base_f32.data() + r * mc.K, mc.K);
            }
            for (uint32_t n = 0; n < mc.N; ++n) {
                std::memcpy(w_mc.data() + static_cast<size_t>(n) * rb_mc, base_rows.data() + (n & 15u) * rb_mc, rb_mc);
            }
            std::vector<float> y_base(16, 0.0f);
            for (uint32_t r = 0; r < 16; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < mc.K; ++k) acc += static_cast<double>(base_f32[r * mc.K + k]) * xm1[k];
                y_base[r] = static_cast<float>(acc);
            }
            auto bx1 = ctx->alloc_shared(mc.K * sizeof(float));
            auto bw1 = ctx->alloc_shared(w_mc.size());
            auto by1 = ctx->alloc_shared(mc.N * sizeof(float));
            std::memcpy(bx1->cpu_ptr, xm1.data(), xm1.size() * sizeof(float));
            std::memcpy(bw1->cpu_ptr, w_mc.data(), w_mc.size());
            k_matmul(*ctx, scratch, t, {bx1.get(), 0}, {bw1.get(), 0}, {by1.get(), 0}, 1, mc.N, mc.K, true);
            const float* yg1 = static_cast<const float*>(by1->cpu_ptr);
            float err1 = 0.0f;
            for (uint32_t n = 0; n < mc.N; ++n) {
                err1 = std::max(err1, std::fabs(yg1[n] - y_base[n & 15u]));
            }
            if (err1 >= 1e-3f) {
                std::fprintf(stderr, "M=1 %s %s err=%.6f\n", ggml_type_name(t), mc.tag, err1);
            }
            CHECK(err1 < 1e-3f);
        }

        // 5. Test M=2, 3, 4 multi-token GEMV fast paths: sk4 (N=64, K=1024), 2r (N=512, K=512), 4r (N=8192, K=256)
        const M1Case mm_cases[] = {{64, 1024, "sk4"}, {512, 512, "2r"}, {8192, 256, "4r"}};
        const uint32_t m_vals[] = {2, 3, 4};
        for (uint32_t M_test : m_vals) {
            for (const auto& mc : mm_cases) {
                std::vector<float> xm(static_cast<size_t>(M_test) * mc.K);
                for (size_t i = 0; i < xm.size(); ++i) xm[i] = dist(rng);
                size_t rb_mc = ggml_row_size(t, mc.K);
                std::vector<uint8_t> w_mc(static_cast<size_t>(mc.N) * rb_mc);
                std::vector<uint8_t> base_rows(16 * rb_mc);
                std::vector<float> base_f32(16 * mc.K);
                for (uint32_t r = 0; r < 16; ++r) {
                    std::vector<float> row(mc.K);
                    for (uint32_t k = 0; k < mc.K; ++k) row[k] = dist(rng);
                    quantize_row(t, row.data(), base_rows.data() + r * rb_mc, mc.K);
                    dequantize_row(t, base_rows.data() + r * rb_mc, base_f32.data() + r * mc.K, mc.K);
                }
                for (uint32_t n = 0; n < mc.N; ++n) {
                    std::memcpy(w_mc.data() + static_cast<size_t>(n) * rb_mc, base_rows.data() + (n & 15u) * rb_mc, rb_mc);
                }
                std::vector<float> y_base(static_cast<size_t>(M_test) * 16, 0.0f);
                for (uint32_t m = 0; m < M_test; ++m) {
                    for (uint32_t r = 0; r < 16; ++r) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < mc.K; ++k) {
                            acc += static_cast<double>(base_f32[r * mc.K + k]) * xm[static_cast<size_t>(m) * mc.K + k];
                        }
                        y_base[static_cast<size_t>(m) * 16 + r] = static_cast<float>(acc);
                    }
                }
                auto bxm = ctx->alloc_shared(xm.size() * sizeof(float));
                auto bwm = ctx->alloc_shared(w_mc.size());
                auto bym = ctx->alloc_shared(static_cast<size_t>(M_test) * mc.N * sizeof(float));
                std::memcpy(bxm->cpu_ptr, xm.data(), xm.size() * sizeof(float));
                std::memcpy(bwm->cpu_ptr, w_mc.data(), w_mc.size());
                k_matmul(*ctx, scratch, t, {bxm.get(), 0}, {bwm.get(), 0}, {bym.get(), 0}, M_test, mc.N, mc.K, true);
                const float* ygm = static_cast<const float*>(bym->cpu_ptr);
                float errm = 0.0f;
                for (uint32_t m = 0; m < M_test; ++m) {
                    for (uint32_t n = 0; n < mc.N; ++n) {
                        errm = std::max(errm, std::fabs(ygm[static_cast<size_t>(m) * mc.N + n] - y_base[static_cast<size_t>(m) * 16 + (n & 15u)]));
                    }
                }
                if (errm >= 1e-3f) {
                    std::fprintf(stderr, "M=%u %s %s err=%.6f\n", M_test, ggml_type_name(t), mc.tag, errm);
                }
                CHECK(errm < 1e-3f);
            }
        }
    }

    std::cout << "ALL 16 QUANTIZATION FORMATS & GGUF TESTS PASSED!\n";
    return 0;
}
