// Focused numerical check for k_matmul with M > 8: a single M=16 call must
// match two M=8 calls on offset row views and the CPU reference.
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

static uint64_t rng_state = 0x243f6a8885a308d3ull;
static float next_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (static_cast<int32_t>(rng_state >> 40) / 8388608.0f);
}

struct Case { GGMLType t; uint32_t N, K; const char* name; };

int main() {
    auto ctx = MetalContext::create();
    GPUScratch scratch;
    const Case cases[] = {
        {GGMLType::Q8_0, 512, 2048, "q8_0 N512 K2048"},
        {GGMLType::Q4_K, 300, 1024, "q4_k N300 K1024"},
        {GGMLType::Q6_K, 4096, 2048, "q6_k N4096 K2048"},
        {GGMLType::F32, 256, 2048, "f32 N256 K2048"},
        {GGMLType::Q5_K, 2048, 4096, "q5_k N2048 K4096"},
    };
    constexpr uint32_t M = 16;
    int failures = 0;
    for (const auto& c : cases) {
        const size_t rb = ggml_row_size(c.t, c.K);
        auto W = ctx->alloc_shared(rb * c.N);
        auto X = ctx->alloc_shared(size_t(M) * c.K * sizeof(float));
        auto Y1 = ctx->alloc_shared(size_t(M) * c.N * sizeof(float));
        auto Y2 = ctx->alloc_shared(size_t(M) * c.N * sizeof(float));
        std::vector<float> row(c.K);
        for (uint32_t n = 0; n < c.N; ++n) {
            for (uint32_t k = 0; k < c.K; ++k) row[k] = next_f();
            quantize_row(c.t, row.data(), static_cast<uint8_t*>(W->cpu_ptr) + n * rb, c.K);
        }
        float* xp = static_cast<float*>(X->cpu_ptr);
        for (size_t i = 0; i < size_t(M) * c.K; ++i) xp[i] = next_f();

        ctx->begin_batch(true);
        k_matmul(*ctx, scratch, c.t, {X.get(), 0}, {W.get(), 0}, {Y1.get(), 0}, M, c.N, c.K, true);
        k_matmul(*ctx, scratch, c.t, {X.get(), 0}, {W.get(), 0}, {Y2.get(), 0}, 8, c.N, c.K, true);
        k_matmul(*ctx, scratch, c.t, {X.get(), size_t(8) * c.K * sizeof(float)}, {W.get(), 0},
                 {Y2.get(), size_t(8) * c.N * sizeof(float)}, 8, c.N, c.K, true);
        ctx->end_batch_and_wait();

        const float* y1 = static_cast<const float*>(Y1->cpu_ptr);
        const float* y2 = static_cast<const float*>(Y2->cpu_ptr);
        double d12 = 0.0, mag = 0.0;
        for (size_t i = 0; i < size_t(M) * c.N; ++i) {
            d12 = std::max(d12, double(std::fabs(y1[i] - y2[i])));
            mag = std::max(mag, double(std::fabs(y2[i])));
        }
        // CPU spot check: first 8 columns of every row.
        std::vector<float> wf(c.K);
        double dcpu = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < 8; ++n) {
                dequantize_row(c.t, static_cast<const uint8_t*>(W->cpu_ptr) + n * rb, wf.data(), c.K);
                double acc = 0.0;
                for (uint32_t k = 0; k < c.K; ++k) acc += double(xp[size_t(m) * c.K + k]) * wf[k];
                dcpu = std::max(dcpu, std::fabs(acc - double(y1[size_t(m) * c.N + n])));
            }
        }
        const bool ok = (d12 < 1e-4 * std::max(1.0, mag)) && (dcpu < 2e-2 * std::max(1.0, mag));
        std::printf("%-18s M16-vs-2xM8=%.3g  vs-CPU=%.3g  |y|=%.3g  %s\n",
                    c.name, d12, dcpu, mag, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }
    std::printf(failures ? "FAILED\n" : "ALL K_MATMUL MULTI-TOKEN CHECKS PASSED\n");
    return failures ? 1 : 0;
}
