// IQ3_S GEMM: the MPP matrix tile (k_iq3s_gemm_m16) against a CPU reference
// and against the generic GEMV path, on the Qwen4 expert shapes.
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace nuomi;

static uint64_t rng = 0x243f6a8885a308d3ull;
static float rf() {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (static_cast<int32_t>(rng >> 40) - 8388608) / 8388608.0f;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    auto ctx = MetalContext::create();
    GPUScratch scratch;
    int failures = 0;
    for (auto [N, K, M] : {std::tuple<uint32_t, uint32_t, uint32_t>{512, 2048, 1},
                           {512, 2048, 2},
                           {512, 2048, 4},
                           {512, 2048, 8},
                           {512, 2048, 16},
                           {2048, 512, 1},
                           {2048, 512, 2},
                           {2048, 512, 8},
                           {2048, 512, 16}}) {
        const uint32_t U = K / 256;
        std::vector<uint8_t> blocks(static_cast<size_t>(N) * U * sizeof(block_iq3_s));
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) wf[static_cast<size_t>(n) * K + k] = rf();
            quantize_row(GGMLType::IQ3_S, wf.data() + static_cast<size_t>(n) * K,
                         blocks.data() + static_cast<size_t>(n) * U * sizeof(block_iq3_s), K);
        }
        std::vector<uint8_t> plane0(static_cast<size_t>(N / 64) * (K / 32) * 64u * 16u);
        std::vector<uint16_t> meta(static_cast<size_t>(N / 64) * U * 64u);
        repack_iq3s_planes(blocks.data(), N, K, plane0.data(), meta.data());

        std::vector<float> af(16u * K, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t k = 0; k < K; ++k) af[static_cast<size_t>(m) * K + k] = rf();
        std::vector<uint16_t> ab(16u * K);
        for (uint32_t m = 0; m < 16; ++m)
            quantize_row(GGMLType::BF16, af.data() + static_cast<size_t>(m) * K,
                         ab.data() + static_cast<size_t>(m) * K, K);

        auto dev_ab = ctx->alloc_shared(size_t(16) * K * 2);
        auto dev_w0 = ctx->alloc_shared(plane0.size());
        auto dev_mt = ctx->alloc_shared(meta.size() * 2);
        auto dev_c = ctx->alloc_shared(size_t(16) * N * 4);
        auto dev_wg = ctx->alloc_shared(blocks.size());
        auto dev_af = ctx->alloc_shared(size_t(16) * K * 4);
        auto dev_cg = ctx->alloc_shared(size_t(16) * N * 4);
        std::memcpy(dev_ab->cpu_ptr, ab.data(), ab.size() * 2);
        std::memcpy(dev_w0->cpu_ptr, plane0.data(), plane0.size());
        std::memcpy(dev_mt->cpu_ptr, meta.data(), meta.size() * 2);
        std::memcpy(dev_wg->cpu_ptr, blocks.data(), blocks.size());
        std::memcpy(dev_af->cpu_ptr, af.data(), af.size() * 4);

        std::fill(static_cast<float*>(dev_c->cpu_ptr), static_cast<float*>(dev_c->cpu_ptr) + size_t(16) * N,
                  12345.0f);
        k_iq3s_gemm_m16(*ctx, {dev_ab.get(), 0}, {dev_w0.get(), 0}, {dev_mt.get(), 0},
                        {dev_c.get(), 0}, M, N, K);
        ctx->end_batch_and_wait();

        std::vector<float> wdec(static_cast<size_t>(N) * K);
        dequant_iq3s_planes(plane0.data(), meta.data(), N, K, wdec.data());
        double worst = 0.0;
        const float* cdev = static_cast<const float*>(dev_c->cpu_ptr);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0, mag = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t bits = uint32_t(ab[static_cast<size_t>(m) * K + k]) << 16;
                    float av;
                    std::memcpy(&av, &bits, 4);
                    const double w = wdec[static_cast<size_t>(n) * K + k];
                    acc += double(av) * w;
                    mag += std::fabs(double(av) * w);
                }
                worst = std::max(worst, std::fabs(acc - cdev[static_cast<size_t>(m) * N + n]) / (mag + 1e-6));
            }
        }
        const bool ok = worst < 2e-3;

        auto time_it = [&](bool tile) {
            std::vector<double> ms;
            for (int rep = 0; rep < 9; ++rep) {
                ctx->begin_batch(true);
                if (tile)
                    k_iq3s_gemm_m16(*ctx, {dev_ab.get(), 0}, {dev_w0.get(), 0}, {dev_mt.get(), 0},
                                    {dev_c.get(), 0}, M, N, K);
                else
                    k_matmul(*ctx, scratch, GGMLType::IQ3_S, {dev_af.get(), 0}, {dev_wg.get(), 0},
                             {dev_cg.get(), 0}, M, N, K, true);
                ctx->end_batch_and_wait();
                if (rep) ms.push_back(ctx->last_gpu_ms());
            }
            return median(ms);
        };
        const double tile_ms = time_it(true), gemv_ms = time_it(false);
        const double bytes = double(N) * K * sizeof(block_iq3_s) / 256.0;
        std::printf("N=%4u K=%4u M=%2u  rel %.2g %s | tile %.4f ms  gemv %.4f ms  (%.2fx, %.1f GB/s)\n",
                    N, K, M, worst, ok ? "PASS" : "FAIL", tile_ms, gemv_ms, gemv_ms / tile_ms,
                    bytes / 1e6 / tile_ms);
        if (!ok) failures++;
    }
    std::printf("%s\n", failures ? "IQ3_S GEMM TEST FAILED" : "IQ3_S GEMM TEST PASSED");
    return failures ? 1 : 0;
}
