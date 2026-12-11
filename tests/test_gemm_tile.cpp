// Dense-weight M=8 in-kernel-dequant tiles (k_gemm_tile_q6k / _q5k / _q4k /
// _iq4_xs / _q8_0) against the GEMV path (k_matmul with force_gemv, the
// gemv_m8_2r kernel at M=8 and the 4-row passes below that). The M sweep at the
// end of each shape is what fixes the M >= 5 tile gate in k_matmul.
//
// Per shape and row count: numeric error against a double-precision CPU
// reference computed twice (weights kept in f32, and weights rounded to f16 the
// way the B fragments are), error against the current path, cold-cache medians
// of nine single dispatches, weights-only and issued GB/s, and a paired
// old/new ratio taken inside one batch so clock drift cancels.
//
// Not wired into k_matmul: the caller decides (see k_gemm_tile_* in kernels.h).
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace nuomi;

namespace {

uint64_t rng_state = 0x9e3779b97f4a7c15ull;
float next_f() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return static_cast<int32_t>(rng_state >> 40) / 8388608.0f;
}

float to_half(float x) { return fp16_to_fp32(fp32_to_fp16(x)); }

// Streams a 768 MB working set so the repeatedly measured weights are evicted;
// a real decode step streams ~20 GB of weights per token and never finds them
// resident.
struct Flusher {
    std::shared_ptr<MetalBuffer> a, b;
    void init(MetalContext& ctx, size_t bytes) {
        a = ctx.alloc_shared(bytes, false);
        b = ctx.alloc_shared(bytes, false);
        std::memset(a->cpu_ptr, 0x11, bytes);
        std::memset(b->cpu_ptr, 0x22, bytes);
    }
    void operator()(MetalContext& ctx) {
        k_add(ctx, {a.get(), 0}, {b.get(), 0}, {a.get(), 0}, a->length / sizeof(float));
    }
};

template <typename F>
double bench_cold(MetalContext& ctx, Flusher& flush, F&& fn) {
    for (int i = 0; i < 2; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); fn(); ctx.end_batch_and_wait();
    }
    std::vector<double> reps;
    reps.reserve(9);
    for (int i = 0; i < 9; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); fn(); ctx.end_batch_and_wait();
        reps.push_back(ctx.last_gpu_ms());
    }
    std::sort(reps.begin(), reps.end());
    return reps[reps.size() / 2];
}

// Alternates old and new inside one dispatch sequence; returns the median of
// the nine per-rep new/old time ratios (< 1 means the tile is faster).
template <typename A, typename B>
double paired_ratio(MetalContext& ctx, Flusher& flush, A&& a, B&& b) {
    for (int i = 0; i < 2; ++i) {
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); a(); ctx.end_batch_and_wait();
        ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
        ctx.begin_batch(false); b(); ctx.end_batch_and_wait();
    }
    std::vector<double> ratios;
    ratios.reserve(9);
    for (int i = 0; i < 9; ++i) {
        const bool ab = (i & 1) != 0;
        double ta = 0.0, tb = 0.0;
        for (int k = 0; k < 2; ++k) {
            if (ab) {
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); a(); ctx.end_batch_and_wait(); ta = ctx.last_gpu_ms();
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); b(); ctx.end_batch_and_wait(); tb = ctx.last_gpu_ms();
            } else {
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); b(); ctx.end_batch_and_wait(); tb = ctx.last_gpu_ms();
                ctx.begin_batch(false); flush(ctx); ctx.end_batch_and_wait();
                ctx.begin_batch(false); a(); ctx.end_batch_and_wait(); ta = ctx.last_gpu_ms();
            }
        }
        ratios.push_back(tb / ta);
    }
    std::sort(ratios.begin(), ratios.end());
    return ratios[ratios.size() / 2];
}

struct AlignedMax {
    double abs = 0.0, norm = 0.0;
    void add(double ref, double got, double scale) {
        const double d = std::fabs(ref - got);
        abs = std::max(abs, d);
        norm = std::max(norm, d / std::max(std::fabs(ref), scale));
    }
};

void run_tile(MetalContext& ctx, GGMLType t, const MetalBufferView& A16,
              const MetalBufferView& W, const MetalBufferView& Y, uint32_t M,
              uint32_t N, uint32_t K) {
    switch (t) {
        case GGMLType::Q6_K:   k_gemm_tile_q6k(ctx, A16, W, Y, M, N, K); break;
        case GGMLType::IQ4_XS: k_gemm_tile_iq4_xs(ctx, A16, W, Y, M, N, K); break;
        case GGMLType::Q8_0:   k_gemm_tile_q8_0(ctx, A16, W, Y, M, N, K); break;
        case GGMLType::Q4_K:   k_gemm_tile_q4k(ctx, A16, W, Y, M, N, K); break;
        case GGMLType::Q5_K:   k_gemm_tile_q5k(ctx, A16, W, Y, M, N, K); break;
        default: std::abort();
    }
}

// Lays out the matmul2d cooperative tensors with a one-hot A and a
// unique-integer right fragment. Returns the (k, n) of every right-tensor
// element; for the M=16/K=32 descriptor the destination map is already known
// (it is the one the production tiles pass validation with), so this pins the
// absolute column index. For the M=8 descriptor both maps are unknown, so it
// only groups destination elements into columns and reports the k of each right
// element.
struct ProbeResult {
    // right element (lane, e) -> right[k][n]
    std::vector<std::pair<int, int>> right_kn;  // size 32 * capR, indexed lane*capR + e
    // destination (lane, e) -> (m, n) via the known M=16 map, else group id
    std::vector<std::pair<int, int>> dest_mn;   // size 32 * 64, -1 when empty
    uint32_t capR = 0, capD = 0;
    bool consistent = true;
};

static ProbeResult probe_layout(MetalContext& ctx, bool m8) {
    const uint32_t Kg = m8 ? 16u : 32u;
    const uint32_t capR = m8 ? 16u : 32u;
    auto A = ctx.alloc_shared(16u * Kg * sizeof(uint16_t));
    auto O = ctx.alloc_shared(32u * 64u * sizeof(float));
    ProbeResult r;
    r.capR = capR;
    r.capD = 0;
    r.right_kn.assign(32u * capR, {-1, -1});
    std::vector<std::pair<int, int>> group(32u * 64u, {-1, -1});
    std::vector<int> group_id(32u * 64u, -1);
    for (uint32_t k0 = 0; k0 < Kg; ++k0) {
        std::vector<uint16_t> one(16u * Kg), zero(16u * Kg);
        for (uint32_t m = 0; m < 16u; ++m)
            for (uint32_t k = 0; k < Kg; ++k)
                one[m * Kg + k] = fp32_to_fp16(k == k0 ? 1.0f : 0.0f);
        std::memcpy(A->cpu_ptr, one.data(), one.size() * 2);
        const float sentinel = -1e9f;
        std::fill(static_cast<float*>(O->cpu_ptr), static_cast<float*>(O->cpu_ptr) + 32u * 64u, sentinel);
        ctx.begin_batch(false);
        k_probe_mm(ctx, m8, {A.get(), 0}, {O.get(), 0}, Kg);
        ctx.end_batch_and_wait();
        const auto* out = static_cast<const float*>(O->cpu_ptr);
        // Group the destination words of this one-hot run by their value.
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            for (uint32_t e = 0; e < 64u; ++e) {
                const float v = out[lane * 64u + e];
                if (v == sentinel || v == 0.0f) continue;
                const uint32_t u = uint32_t(v) - 1u;  // 0 .. 32*capR-1
                const uint32_t lr = u / capR, er = u % capR;
                if (r.right_kn[lr * capR + er].first >= 0 && r.right_kn[lr * capR + er].first != int(k0))
                    r.consistent = false;
                if (r.right_kn[lr * capR + er].first < 0) r.right_kn[lr * capR + er].first = int(k0);
                auto& g = r.right_kn[lr * capR + er];
                const int dest_idx = int(lane * 64u + e);
                auto& gi = group[dest_idx];
                if (gi.first < 0) gi = {dest_idx, int(u)};
                // record the dest grouping keyed by u
                if (group_id[dest_idx] < 0) group_id[dest_idx] = int(u);
                if (!m8) {
                    // known M=16 destination map: row/col from the lane/element
                    const uint32_t x = ((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u;
                    const uint32_t y = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
                    const uint32_t row = y + 8u * ((e >> 2) & 1u);
                    const uint32_t col = x + 16u * (e >> 3) + (e & 3u);
                    (void)row;
                    if (g.second < 0) g.second = int(col);
                    if (g.second != int(col)) r.consistent = false;
                    r.right_kn[lr * capR + er].second = int(col);
                }
            }
        }
        if (m8) {
            // dest partition: u -> smallest dest index carrying it = column stand-in
            for (uint32_t d = 0; d < 32u * 64u; ++d)
                if (group_id[d] >= 0 && group[d].second < 0) group[d].second = 0;
        }
    }
    if (!m8) {
        for (uint32_t i = 0; i < 32u * 64u; ++i) {
            const uint32_t lane = i / 64u, e = i % 64u;
            const uint32_t x = ((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u;
            const uint32_t y = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
            r.dest_mn.push_back({int(y + 8u * ((e >> 2) & 1u)), int(x + 16u * (e >> 3) + (e & 3u))});
        }
        r.capD = 16;
    } else if (m8) {
        // Second sweep: A[m][k0] = m+1 makes every destination word (m+1)*u, so
        // the row falls out of the first sweep's u.
        r.dest_mn.assign(32u * 64u, {-1, -1});
        for (uint32_t k0 = 0; k0 < 1u; ++k0) {  // one k is enough: all rows share n
            std::vector<uint16_t> one(16u * Kg);
            for (uint32_t m = 0; m < 16u; ++m)
                for (uint32_t k = 0; k < Kg; ++k)
                    one[m * Kg + k] = fp32_to_fp16(k == k0 ? float(m + 1) : 0.0f);
            std::memcpy(A->cpu_ptr, one.data(), one.size() * 2);
            std::fill(static_cast<float*>(O->cpu_ptr), static_cast<float*>(O->cpu_ptr) + 32u * 64u, -1e9f);
            ctx.begin_batch(false);
            k_probe_mm(ctx, m8, {A.get(), 0}, {O.get(), 0}, Kg);
            ctx.end_batch_and_wait();
            const auto* out = static_cast<const float*>(O->cpu_ptr);
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                for (uint32_t e = 0; e < 8u; ++e) {
                    const float v = out[lane * 64u + e];
                    if (v == -1e9f || v == 0.0f) continue;
                    const int u = group_id[lane * 64u + e];
                    if (u < 0) continue;
                    const int mrow = int(std::lround(v / float(u))) - 1;
                    const uint32_t lr = uint32_t(u) / capR, er = uint32_t(u) % capR;
                    const uint32_t xl = ((lr >> 3) & 1u) * 8u + (lr & 1u) * 4u;
                    const uint32_t yl = ((lr >> 4) & 1u) * 4u + ((lr >> 1) & 3u);
                    (void)xl;
                    const uint32_t ncol = 8u * ((er % 16u) / 4u) + yl;
                    r.dest_mn[lane * 64u + e] = {mrow, int(ncol)};
                }
            }
        }
        r.capD = 8;
    }
    if (false) {
        for (uint32_t i = 0; i < 32u * 64u; ++i) {
            const uint32_t u = group_id[i] >= 0 ? uint32_t(group_id[i]) : 0xFFFFFFFFu;
            r.dest_mn.push_back({-1, u == 0xFFFFFFFFu ? -1 : int(u)});
        }
        r.capD = 8;
    }
    return r;
}

} // namespace

int main() {
    auto ctx = MetalContext::create();
    GPUScratch scratch;
    Flusher flush;
    flush.init(*ctx, 128ULL << 20);

    struct Shape { GGMLType t; uint32_t N, K; const char* name; };
    const Shape shapes[] = {
        {GGMLType::Q6_K,   248320, 2048, "q6_k   N=248320 K=2048 (Out head)"},
        {GGMLType::Q6_K,    12288, 2048, "q6_k   N=12288  K=2048 (GDN qkvz)"},
        {GGMLType::Q6_K,     4096, 2048, "q6_k   N=4096   K=2048 (GDN ssm_out)"},
        {GGMLType::Q5_K,    12288, 2048, "q5_k   N=12288  K=2048 (GDN qkvz)"},
        {GGMLType::Q4_K,    12288, 2048, "q4_k   N=12288  K=2048 (GDN qkvz)"},
        {GGMLType::Q5_K,     4096, 2048, "q5_k   N=4096   K=2048 (GDN ssm_out)"},
        {GGMLType::Q5_K,     2048, 4096, "q5_k   N=2048   K=4096 (attn_output)"},
        {GGMLType::Q4_K,     2048, 4096, "q4_k   N=2048   K=4096 (attn_output)"},
        {GGMLType::Q4_K,     4096, 2048, "q4_k   N=4096   K=2048 (GDN ssm_out)"},
        {GGMLType::IQ4_XS,  12288, 2048, "iq4_xs N=12288  K=2048 (GDN qkvz)"},
        {GGMLType::IQ4_XS,   4096, 2048, "iq4_xs N=4096   K=2048 (GDN ssm_out)"},
        {GGMLType::Q8_0,     8192,  256, "q8_0   N=8192   K=256  (HC up)"},
        {GGMLType::Q8_0,     2048,  512, "q8_0   N=2048   K=512  (shared expert)"},
        {GGMLType::Q8_0,      260, 8192, "q8_0   N=260    K=8192 (HC down)"},
    };
    constexpr uint32_t kM = 8;      // reference row count for the traffic model
    constexpr uint32_t kMaxM = 16;  // tile A/row capacity (buffers sized for it)

    int failures = 0;
    std::printf("UMA copy %.1f GB/s\n\n", ctx->measure_uma_bandwidth_gbps(512ULL << 20, 10));

    // ---- cooperative-tensor layout probe (K=32 single run, and M=8) --------
    auto A = ctx->alloc_shared(16u * 32u * sizeof(uint16_t));
    auto O = ctx->alloc_shared(32u * 64u * sizeof(float));
    for (bool m8 : {false, true}) {
        ProbeResult pr = probe_layout(*ctx, m8);
        const uint32_t capR = pr.capR;
        std::printf("probe %s: right tensor %u elems/lane, dest %u/lane, %s\n",
                    m8 ? "M=8/K=16" : "M=16/K=32", capR, pr.capD,
                    pr.consistent ? "consistent" : "INCONSISTENT");
        for (uint32_t lr = 0; lr < 2u; ++lr) {
            std::printf("  right lane %u:", lr);
            for (uint32_t e = 0; e < capR; ++e) {
                const auto& kn = pr.right_kn[lr * capR + e];
                std::printf(" %u:%d,%d", e, kn.first, kn.second);
            }
            std::printf("\n");
        }
        if (!m8) {
            for (uint32_t lane = 0; lane < 2u; ++lane) {
                std::printf("  dest lane %u:", lane);
                for (uint32_t e = 0; e < 16u; ++e) {
                    const auto& mn = pr.dest_mn[lane * 64u + e];
                    std::printf(" %u:%d,%d", e, mn.first, mn.second);
                }
                std::printf("\n");
            }
            // The K=32 run's right fragment must be exactly the two K=16
            // fragments concatenated: element e<16 = (k 4*chunk+i, n 8*j+y),
            // e>=16 = the same with k+16. This is what lets a tile dequant fill
            // one tensor per 32-value group (measured neutral, see report).
            bool ok = true;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t x = ((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u;
                const uint32_t y = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
                for (uint32_t e = 0; e < 32u; ++e) {
                    const uint32_t kk = (e >= 16u ? 16u : 0u) + (x / 4u) * 4u + (e & 3u);
                    const uint32_t nn = 8u * ((e % 16u) / 4u) + y;
                    const auto& kn = pr.right_kn[lane * 32u + e];
                    if (kn.first != int(kk) || kn.second != int(nn)) ok = false;
                }
            }
            std::printf("  K=32 fragment == K=16 pair concatenated: %s\n", ok ? "yes" : "NO");
            if (!ok) failures++;
        }
        std::printf("\n");
    }
    for (const auto& s : shapes) {
        const size_t rb = static_cast<size_t>(ggml_row_size(s.t, static_cast<int64_t>(s.K)));
        const size_t w_bytes = rb * s.N;
        auto W = ctx->alloc_shared(w_bytes);
        auto X = ctx->alloc_shared(size_t(kMaxM) * s.K * sizeof(float));
        auto A16 = ctx->alloc_shared(size_t(16) * s.K * sizeof(uint16_t));
        auto Y_old = ctx->alloc_shared(size_t(kMaxM) * s.N * sizeof(float));
        auto Y_new = ctx->alloc_shared(size_t(kMaxM) * s.N * sizeof(float));

        std::vector<float> row(s.K);
        auto* wdst = static_cast<uint8_t*>(W->cpu_ptr);
        for (uint32_t n = 0; n < s.N; ++n) {
            for (uint32_t k = 0; k < s.K; ++k) row[k] = next_f();
            quantize_row(s.t, row.data(), wdst + size_t(n) * rb, s.K);
        }
        auto* xp = static_cast<float*>(X->cpu_ptr);
        for (size_t i = 0; i < size_t(kMaxM) * s.K; ++i) xp[i] = next_f();

        const MetalBufferView Xv{X.get(), 0}, Wv{W.get(), 0}, A16v{A16.get(), 0},
                              Yold{Y_old.get(), 0}, Ynew{Y_new.get(), 0};

        const double x_old = double((s.N + 7u) / 8u) * 4.0 * kM * s.K * 4.0;  // gemv_m8_2r
        const double x_new = double((s.N + 31u) / 32u) * 16.0 * s.K * 2.0;   // tile A re-reads

        std::printf("=== %s ===\n", s.name);
        for (uint32_t M : {6u, 8u, 16u}) {
            ctx->begin_batch(false);
            k_gemm_tile_m16(*ctx, s.t, Xv, A16v, Wv, Ynew, M, s.N, s.K);  // cast + tile
            k_matmul(*ctx, scratch, s.t, Xv, Wv, Yold, M, s.N, s.K, true);  // GEMV reference
            ctx->end_batch_and_wait();

            const auto* yn = static_cast<const float*>(Y_new->cpu_ptr);
            const auto* yo = static_cast<const float*>(Y_old->cpu_ptr);
            const auto* ah = static_cast<const uint16_t*>(A16->cpu_ptr);

            // Double-precision reference on rows spread over the whole N range,
            // using the same f16 A the tile reads. ref32 keeps the weights in
            // f32; ref16 rounds them through f16, the floor the B fragments can
            // reach. Anything the tile loses beyond ref16 is its own error.
            const uint32_t rows[] = {0u, 1u, 7u, 31u, s.N / 3u, s.N / 2u,
                                     s.N - 33u, s.N - 9u, s.N - 2u, s.N - 1u};
            std::vector<float> wf(s.K);
            AlignedMax e32, e16, eold;
            double refmax = 0.0;
            for (uint32_t n : rows) {
                if (n >= s.N) continue;
                dequantize_row(s.t, wdst + size_t(n) * rb, wf.data(), s.K);
                for (uint32_t m = 0; m < M; ++m) {
                    const uint16_t* xrow = ah + size_t(m) * s.K;
                    double acc32 = 0.0;
                    for (uint32_t k = 0; k < s.K; ++k)
                        acc32 += double(wf[k]) * double(fp16_to_fp32(xrow[k]));
                    refmax = std::max(refmax, std::fabs(acc32));
                }
            }
            const double scale = std::max(1e-3 * refmax, 1e-6);
            for (uint32_t n : rows) {
                if (n >= s.N) continue;
                dequantize_row(s.t, wdst + size_t(n) * rb, wf.data(), s.K);
                for (uint32_t m = 0; m < M; ++m) {
                    const uint16_t* xrow = ah + size_t(m) * s.K;
                    double acc32 = 0.0, acc16 = 0.0;
                    for (uint32_t k = 0; k < s.K; ++k) {
                        const float xv = fp16_to_fp32(xrow[k]);
                        acc32 += double(wf[k]) * double(xv);
                        acc16 += double(to_half(wf[k])) * double(xv);
                    }
                    const double got = yn[size_t(m) * s.N + n];
                    e32.add(acc32, got, scale);
                    e16.add(acc16, got, scale);
                    eold.add(acc32, yo[size_t(m) * s.N + n], scale);
                }
            }
            // Full-output agreement with the path the model runs today.
            double d_old = 0.0;
            for (size_t i = 0; i < size_t(M) * s.N; ++i)
                d_old = std::max(d_old, double(std::fabs(yo[i] - yn[i])));

            auto old_fn = [&] { k_matmul(*ctx, scratch, s.t, Xv, Wv, Yold, M, s.N, s.K, true); };
            auto new_fn = [&] { k_gemm_tile_m16(*ctx, s.t, Xv, A16v, Wv, Ynew, M, s.N, s.K); };
            const double old_ms = bench_cold(*ctx, flush, old_fn);
            const double new_ms = bench_cold(*ctx, flush, new_fn);
            const double tile_ms = bench_cold(*ctx, flush, [&] {
                run_tile(*ctx, s.t, A16v, Wv, Ynew, M, s.N, s.K);
            });
            const double pr = paired_ratio(*ctx, flush, old_fn, new_fn);

            std::printf("  M=%u  tile %7.4f ms  old(gemv) %7.4f ms  %.3fx (paired %.3fx)\n",
                        M, tile_ms, old_ms, old_ms / tile_ms, 1.0 / pr);
            std::printf("        tile: weights %6.1f GB/s  issued %6.1f GB/s (+%.1f MB A)  cast+tile %.4f ms\n",
                        w_bytes / tile_ms / 1e6, (w_bytes + x_new) / tile_ms / 1e6,
                        x_new / 1e6, new_ms);
            std::printf("        old(gemv): weights %6.1f GB/s  issued %6.1f GB/s (+%.1f MB X)\n",
                        w_bytes / old_ms / 1e6, (w_bytes + x_old) / old_ms / 1e6, x_old / 1e6);
            std::printf("        vs f32 ref  max abs %.3g  norm %.2g  |  vs f16 ref  max abs %.3g  norm %.2g\n",
                        e32.abs, e32.norm, e16.abs, e16.norm);
            std::printf("        vs old path max abs %.3g (norm %.2g)  |  ref max %.3g\n",
                        d_old, eold.norm, refmax);
            uint64_t hash0 = 0;
            bool det = true;
            for (int rep = 0; rep < 5; ++rep) {
                std::memset(Y_new->cpu_ptr, 0xA5, size_t(M) * s.N * sizeof(float));
                ctx->begin_batch(false);
                k_gemm_tile_m16(*ctx, s.t, Xv, A16v, Wv, Ynew, M, s.N, s.K);
                ctx->end_batch_and_wait();
                uint64_t h = 1469598103934665603ull;  // FNV-1a 64
                const auto* yp = static_cast<const uint32_t*>(Y_new->cpu_ptr);
                for (size_t i = 0; i < size_t(M) * s.N; ++i) {
                    h ^= yp[i];
                    h *= 1099511628211ull;
                }
                if (rep == 0) hash0 = h;
                else if (h != hash0) det = false;
            }
            const bool ok = (e16.norm <= 3e-5) && (e32.norm <= 5e-3) && det;
            std::printf("        5x FNV %s (%016llx)\n",
                        det ? "identical" : "DIFFER", static_cast<unsigned long long>(hash0));
            std::printf("        %s\n", ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }
        {
            // Gate check: the tile computes 16 rows, so it can lose at the small
            // decode widths. "old" forces the GEMV path (force_gemv) so this is
            // a true A/B even when k_matmul's gate already routes to the tile.
            std::printf("  M sweep (cold, one dispatch, paired new/old):\n");
            for (uint32_t M : {1u, 2u, 4u, 6u, 8u}) {
                auto o = [&] { k_matmul(*ctx, scratch, s.t, Xv, Wv, Yold, M, s.N, s.K, true); };
                auto nn = [&] { k_gemm_tile_m16(*ctx, s.t, Xv, A16v, Wv, Ynew, M, s.N, s.K); };
                const double tom = bench_cold(*ctx, flush, o);
                const double tnm = bench_cold(*ctx, flush, nn);
                const double pr2 = paired_ratio(*ctx, flush, o, nn);
                std::printf("    M=%u  tile %7.4f (%6.1f GB/s)  old %7.4f (%6.1f GB/s)  %.2fx (paired %.2fx)\n",
                            M, tnm, w_bytes / tnm / 1e6, tom, w_bytes / tom / 1e6, tom / tnm, 1.0 / pr2);
            }
        }
        std::printf("\n");
    }
    std::printf(failures ? "GEMM TILE TEST FAILED\n" : "GEMM TILE TEST PASSED\n");
    return failures ? 1 : 0;
}
