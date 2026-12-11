// GDN decode recurrence: the 16-row prefetching kernel against the reference
// kernel, numerically and in time, at the Qwen4 GDN shape (S_v=128, H_k=16,
// H_v=32). Both kernels start from the same state for every width.
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace nuomi;

static uint64_t rng = 0x452821e638d01377ull;
static float rf(float scale = 1.0f) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return scale * static_cast<float>(static_cast<int32_t>(rng >> 40)) / 8388608.0f;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    auto ctx = MetalContext::create();
    const uint32_t S = 128, Hk = 16, Hv = 32, NCKPT = 16, maxT = 16;

    auto q = ctx->alloc_shared(size_t(maxT) * Hk * S * 4);
    auto k = ctx->alloc_shared(size_t(maxT) * Hk * S * 4);
    auto v = ctx->alloc_shared(size_t(maxT) * Hv * S * 4);
    auto ba = ctx->alloc_shared(size_t(maxT) * 2 * Hv * 4);
    auto dtb = ctx->alloc_shared(Hv * 4);
    auto ssa = ctx->alloc_shared(Hv * 4);
    auto nrm = ctx->alloc_shared(S * 4);
    auto z = ctx->alloc_shared(size_t(maxT) * Hv * S * 4);
    auto state0 = ctx->alloc_shared(size_t(Hv) * S * S * 4);
    auto state_a = ctx->alloc_shared(size_t(Hv) * S * S * 4);
    auto state_b = ctx->alloc_shared(size_t(Hv) * S * S * 4);
    auto out_a = ctx->alloc_shared(size_t(maxT) * Hv * S * 4);
    auto out_b = ctx->alloc_shared(size_t(maxT) * Hv * S * 4);
    auto ck_a = ctx->alloc_shared(size_t(NCKPT) * Hv * S * S * 4);
    auto ck_b = ctx->alloc_shared(size_t(NCKPT) * Hv * S * S * 4);

    float* fq = static_cast<float*>(q->cpu_ptr);
    float* fk = static_cast<float*>(k->cpu_ptr);
    float* fv = static_cast<float*>(v->cpu_ptr);
    float* fba = static_cast<float*>(ba->cpu_ptr);
    float* fdt = static_cast<float*>(dtb->cpu_ptr);
    float* fssa = static_cast<float*>(ssa->cpu_ptr);
    float* fnrm = static_cast<float*>(nrm->cpu_ptr);
    float* fz = static_cast<float*>(z->cpu_ptr);
    float* fst = static_cast<float*>(state0->cpu_ptr);
    for (size_t i = 0; i < size_t(maxT) * Hk * S; ++i) { fq[i] = rf(0.1f); fk[i] = rf(0.1f); }
    for (size_t i = 0; i < size_t(maxT) * Hv * S; ++i) { fv[i] = rf(0.2f); fz[i] = rf(1.0f); }
    for (size_t i = 0; i < size_t(maxT) * 2 * Hv; ++i) fba[i] = rf(1.0f);
    for (uint32_t i = 0; i < Hv; ++i) { fdt[i] = -0.5f; fssa[i] = -0.5f; }
    for (uint32_t i = 0; i < S; ++i) fnrm[i] = 0.5f + 0.01f * i;
    for (size_t i = 0; i < size_t(Hv) * S * S; ++i) fst[i] = rf(0.05f);

    auto run = [&](bool r16, uint32_t T, bool ckpt, MetalBufferView state, MetalBufferView out,
                   MetalBufferView ck) {
        if (r16) {
            k_gdn_recurrent_step_fused_r16(*ctx, {q.get(), 0}, {k.get(), 0}, {v.get(), 0}, {ba.get(), 0},
                                           {dtb.get(), 0}, {ssa.get(), 0}, {nrm.get(), 0}, {z.get(), 0},
                                           state, out, S, Hk, Hv, T, 1e-6f, ckpt ? &ck : nullptr, ckpt);
        } else {
            k_gdn_recurrent_step_fused(*ctx, {q.get(), 0}, {k.get(), 0}, {v.get(), 0}, {ba.get(), 0},
                                       {dtb.get(), 0}, {ssa.get(), 0}, {nrm.get(), 0}, {z.get(), 0},
                                       state, out, S, Hk, Hv, T, 1e-6f, ckpt ? &ck : nullptr, ckpt);
        }
    };

    int failures = 0;
    MetalBufferView cka{ck_a.get(), 0}, ckb{ck_b.get(), 0};
    for (uint32_t T : {1u, 2u, 3u, 4u, 8u, 16u}) {
        std::memcpy(state_a->cpu_ptr, state0->cpu_ptr, state0->length);
        std::memcpy(state_b->cpu_ptr, state0->cpu_ptr, state0->length);
        run(false, T, true, {state_a.get(), 0}, {out_a.get(), 0}, cka);
        ctx->end_batch_and_wait();
        run(true, T, true, {state_b.get(), 0}, {out_b.get(), 0}, ckb);
        ctx->end_batch_and_wait();

        auto diff = [](const void* pa, const void* pb, size_t n) {
            const float* a = static_cast<const float*>(pa);
            const float* b = static_cast<const float*>(pb);
            double w = 0.0;
            for (size_t i = 0; i < n; ++i)
                w = std::max(w, std::fabs(double(a[i] - b[i])) / (std::fabs(double(a[i])) + 1e-6));
            return w;
        };
        const double ds = diff(state_a->cpu_ptr, state_b->cpu_ptr, size_t(Hv) * S * S);
        const double dout = diff(out_a->cpu_ptr, out_b->cpu_ptr, size_t(T) * Hv * S);
        const double dc = diff(ck_a->cpu_ptr, ck_b->cpu_ptr, size_t(T - 1) * Hv * S * S);
        const double worst = std::max({ds, dout, dc});
        const bool ok = worst < 1e-4;
        std::printf("T=%2u  state %.3g  out %.3g  ckpt %.3g  %s\n", T, ds, dout, dc, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    const uint32_t NL = 30;
    auto one = [&](bool r16, uint32_t T, bool ckpt) {
        ctx->begin_batch(true);
        for (uint32_t l = 0; l < NL; ++l) {
            run(r16, T, ckpt, {state_a.get(), 0}, {out_a.get(), 0}, {ck_a.get(), 0});
            ctx->memory_barrier();
        }
        ctx->end_batch_and_wait();
        return ctx->last_gpu_ms();
    };

    for (uint32_t T : {8u, 16u}) {
        for (bool ckpt : {false, true}) {
            // Interleave both kernels so clock drift hits them alike.
            for (int w = 0; w < 4; ++w) { one(false, T, ckpt); one(true, T, ckpt); }
            std::vector<double> a, b;
            for (int rep = 0; rep < 10; ++rep) { a.push_back(one(false, T, ckpt)); b.push_back(one(true, T, ckpt)); }
            const double old_ms = median(a), new_ms = median(b);
            std::printf("T=%2u %-6s  old %.3f ms  new %.3f ms  (%.2fx)\n", T,
                        ckpt ? "ckpt" : "nockpt", old_ms, new_ms, old_ms / new_ms);
        }
    }
    std::printf("%s\n", failures ? "GDN R16 TEST FAILED" : "GDN R16 TEST PASSED");
    return failures ? 1 : 0;
}
