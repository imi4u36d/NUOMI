// Tree-verify kernels: GDN conv, GDN delta-rule scan and QSA attention over a
// 10-row draft tree.
//
//  1. chain gate: parent[r] = r-1, depth[r] = r must be bit-identical to the
//     linear kernels (gdn_conv1d_silu_l2norm_fused, gdn_recurrent_step_fused_r16,
//     qsa_flash_attn_gate).
//  2. branch tree: a 2-branch 10-row tree against a scalar CPU reference that
//     implements the path contract directly (per-row conv window, per-row GDN
//     state from the parent, per-row attention over history + ancestors).
//  3. timing: linear vs tree at 10 rows.
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace nuomi;

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static float rf(float scale = 1.0f) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return scale * static_cast<float>(static_cast<int32_t>(rng >> 40)) / 8388608.0f;
}

static int g_fail = 0;
static int g_pass = 0;

struct Shape {
    std::vector<int32_t> parent, depth;
};

static Shape make_shape(std::vector<int32_t> parent) {
    Shape s;
    s.parent = std::move(parent);
    s.depth.assign(s.parent.size(), 0);
    for (size_t r = 1; r < s.parent.size(); ++r) {
        s.depth[r] = s.depth[size_t(s.parent[r])] + 1;
    }
    return s;
}

static Shape chain_shape(uint32_t T) {
    std::vector<int32_t> p(T, -1);
    for (uint32_t r = 1; r < T; ++r) p[r] = static_cast<int32_t>(r) - 1;
    return make_shape(std::move(p));
}

static int32_t deepest_row(const Shape& s) {
    int32_t fin = 0;
    for (size_t r = 1; r < s.parent.size(); ++r) {
        if (s.depth[r] >= s.depth[size_t(fin)]) fin = static_cast<int32_t>(r);
    }
    return fin;
}

// Ancestors of row r, ascending (root first), r last.
static std::vector<int32_t> ancestors(const Shape& s, int32_t r) {
    std::vector<int32_t> a;
    for (int32_t c = r; c >= 0; c = s.parent[size_t(c)]) a.push_back(c);
    std::reverse(a.begin(), a.end());
    return a;
}

static void check_bitwise(const char* what, const void* a, const void* b, size_t bytes) {
    if (std::memcmp(a, b, bytes) == 0) {
        std::printf("  ok    %-28s %6zu floats bit-identical\n", what, bytes / 4);
        ++g_pass;
        return;
    }
    const float* fa = static_cast<const float*>(a);
    const float* fb = static_cast<const float*>(b);
    size_t n = bytes / 4, i = 0;
    for (; i < n; ++i) {
        if (std::memcmp(fa + i, fb + i, 4) != 0) break;
    }
    std::printf("  FAIL  %-28s first mismatch at %zu: %.9g vs %.9g\n", what, i,
                i < n ? double(fa[i]) : 0.0, i < n ? double(fb[i]) : 0.0);
    ++g_fail;
}

// max |a-b| / max |ref| and max |a-b| over the array.
static void check_close(const char* what, const float* got, const float* ref, size_t n,
                        double tol, double* out_rel) {
    double maxabs = 0.0, maxref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        maxabs = std::max(maxabs, std::fabs(double(got[i]) - double(ref[i])));
        maxref = std::max(maxref, std::fabs(double(ref[i])));
    }
    const double rel = maxabs / std::max(maxref, 1e-30);
    if (out_rel) *out_rel = rel;
    const bool ok = rel <= tol;
    std::printf("  %s  %-28s rel %.3e  abs %.3e  (max|ref| %.3e)\n", ok ? "ok   " : "FAIL ", what,
                rel, maxabs, maxref);
    if (ok) ++g_pass; else ++g_fail;
}

static void upload_int32(MetalBuffer* b, const std::vector<int32_t>& v) {
    std::memcpy(b->cpu_ptr, v.data(), v.size() * sizeof(int32_t));
}

static inline double softplus_d(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
static inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---------------------------------------------------------------- GDN scan ---
// Model shape: S_v = 128, H_k = 16, H_v = 32.
struct Gdn {
    static constexpr uint32_t S = 128, Hk = 16, Hv = 32;
    std::shared_ptr<MetalBuffer> q, k, v, ba, dtb, ssa, nrm, z, state0, sr;
    uint32_t T = 10;

    explicit Gdn(MetalContext& ctx, uint32_t T_) : T(T_) {
        q = ctx.alloc_shared(size_t(T) * Hk * S * 4);
        k = ctx.alloc_shared(size_t(T) * Hk * S * 4);
        v = ctx.alloc_shared(size_t(T) * Hv * S * 4);
        ba = ctx.alloc_shared(size_t(T) * 2 * Hv * 4);
        dtb = ctx.alloc_shared(Hv * 4);
        ssa = ctx.alloc_shared(Hv * 4);
        nrm = ctx.alloc_shared(S * 4);
        z = ctx.alloc_shared(size_t(T) * Hv * S * 4);
        state0 = ctx.alloc_shared(size_t(Hv) * S * S * 4);
        sr = ctx.alloc_shared(size_t(T) * Hv * S * S * 4);
        float* fq = static_cast<float*>(q->cpu_ptr);
        float* fk = static_cast<float*>(k->cpu_ptr);
        float* fv = static_cast<float*>(v->cpu_ptr);
        float* fba = static_cast<float*>(ba->cpu_ptr);
        float* fdt = static_cast<float*>(dtb->cpu_ptr);
        float* fsa = static_cast<float*>(ssa->cpu_ptr);
        float* fnr = static_cast<float*>(nrm->cpu_ptr);
        float* fz = static_cast<float*>(z->cpu_ptr);
        float* fs = static_cast<float*>(state0->cpu_ptr);
        for (size_t i = 0; i < size_t(T) * Hk * S; ++i) { fq[i] = rf(0.1f); fk[i] = rf(0.1f); }
        for (size_t i = 0; i < size_t(T) * Hv * S; ++i) { fv[i] = rf(0.2f); fz[i] = rf(1.0f); }
        for (size_t i = 0; i < size_t(T) * 2 * Hv; ++i) fba[i] = rf(1.0f);
        for (uint32_t i = 0; i < Hv; ++i) { fdt[i] = -0.5f; fsa[i] = -0.5f; }
        for (uint32_t i = 0; i < S; ++i) fnr[i] = 0.5f + 0.01f * float(i);
        for (size_t i = 0; i < size_t(Hv) * S * S; ++i) fs[i] = rf(0.05f);
    }

    void run_linear(MetalContext& ctx, MetalBufferView state, MetalBufferView out) {
        k_gdn_recurrent_step_fused_r16(ctx, {q.get(), 0}, {k.get(), 0}, {v.get(), 0}, {ba.get(), 0},
                                       {dtb.get(), 0}, {ssa.get(), 0}, {nrm.get(), 0}, {z.get(), 0},
                                       state, out, S, Hk, Hv, T, 1e-6f, nullptr, false, 0, 0);
    }
    void run_tree(MetalContext& ctx, MetalBufferView state, MetalBufferView out,
                  MetalBufferView parent, MetalBufferView depth) {
        k_gdn_recurrent_step_fused_tree(ctx, {q.get(), 0}, {k.get(), 0}, {v.get(), 0}, {ba.get(), 0},
                                        {dtb.get(), 0}, {ssa.get(), 0}, {nrm.get(), 0}, {z.get(), 0},
                                        state, out, {sr.get(), 0}, parent, depth,
                                        S, Hk, Hv, T, 1e-6f, 0, 0);
    }
};

static void gdn_chain_identity(MetalContext& ctx) {
    std::printf("[GDN scan] chain identity, T=10 (S_v=128 H_k=16 H_v=32)\n");
    Gdn g(ctx, 10);
    Shape sh = chain_shape(g.T);
    auto pb = ctx.alloc_shared(g.T * 4);
    auto db = ctx.alloc_shared(g.T * 4);
    upload_int32(pb.get(), sh.parent);
    upload_int32(db.get(), sh.depth);

    auto st_l = ctx.alloc_shared(size_t(g.Hv) * g.S * g.S * 4);
    auto st_t = ctx.alloc_shared(size_t(g.Hv) * g.S * g.S * 4);
    auto out_l = ctx.alloc_shared(size_t(g.T) * g.Hv * g.S * 4);
    auto out_t = ctx.alloc_shared(size_t(g.T) * g.Hv * g.S * 4);

    std::memcpy(st_l->cpu_ptr, g.state0->cpu_ptr, g.state0->length);
    ctx.begin_batch(false);
    g.run_linear(ctx, {st_l.get(), 0}, {out_l.get(), 0});
    ctx.end_batch_and_wait();

    std::memcpy(st_t->cpu_ptr, g.state0->cpu_ptr, g.state0->length);
    ctx.begin_batch(false);
    g.run_tree(ctx, {st_t.get(), 0}, {out_t.get(), 0}, {pb.get(), 0}, {db.get(), 0});
    ctx.end_batch_and_wait();

    check_bitwise("gdn out_norm", out_l->cpu_ptr, out_t->cpu_ptr, out_l->length);
    check_bitwise("gdn stream state", st_l->cpu_ptr, st_t->cpu_ptr, st_l->length);
}

static void gdn_branch_reference(MetalContext& ctx) {
    std::printf("[GDN scan] 2-branch 10-row tree vs scalar reference\n");
    const uint32_t S = Gdn::S, Hk = Gdn::Hk, Hv = Gdn::Hv;
    Gdn g(ctx, 10);
    const uint32_t T = g.T;
    Shape sh = make_shape({-1, 0, 1, 2, 3, 4, 2, 1, 0, 2});
    const int32_t fin = deepest_row(sh);
    std::printf("  shape parent={");
    for (uint32_t r = 0; r < T; ++r) std::printf("%s%d", r ? "," : "", sh.parent[r]);
    std::printf("} depth={");
    for (uint32_t r = 0; r < T; ++r) std::printf("%s%d", r ? "," : "", sh.depth[r]);
    std::printf("} deepest=%d\n", fin);

    auto pb = ctx.alloc_shared(T * 4);
    auto db = ctx.alloc_shared(T * 4);
    upload_int32(pb.get(), sh.parent);
    upload_int32(db.get(), sh.depth);

    auto st_t = ctx.alloc_shared(size_t(Hv) * S * S * 4);
    auto out_t = ctx.alloc_shared(size_t(T) * Hv * S * 4);
    std::memcpy(st_t->cpu_ptr, g.state0->cpu_ptr, g.state0->length);
    ctx.begin_batch(false);
    g.run_tree(ctx, {st_t.get(), 0}, {out_t.get(), 0}, {pb.get(), 0}, {db.get(), 0});
    ctx.end_batch_and_wait();

    const float* fq = static_cast<const float*>(g.q->cpu_ptr);
    const float* fk = static_cast<const float*>(g.k->cpu_ptr);
    const float* fv = static_cast<const float*>(g.v->cpu_ptr);
    const float* fba = static_cast<const float*>(g.ba->cpu_ptr);
    const float* fdt = static_cast<const float*>(g.dtb->cpu_ptr);
    const float* fsa = static_cast<const float*>(g.ssa->cpu_ptr);
    const float* fnr = static_cast<const float*>(g.nrm->cpu_ptr);
    const float* fz = static_cast<const float*>(g.z->cpu_ptr);
    const float* fst0 = static_cast<const float*>(g.state0->cpu_ptr);

    std::vector<double> post(size_t(T) * Hv * S * S);
    std::vector<double> out_ref(size_t(T) * Hv * S);
    std::vector<double> krow(S), qrow(S), dout(S), delta(S);
    for (uint32_t hv = 0; hv < Hv; ++hv) {
        const uint32_t hk = hv % Hk;
        for (uint32_t r = 0; r < T; ++r) {
            double* Sr = post.data() + (size_t(r) * Hv + hv) * S * S;
            const int32_t par = sh.parent[r];
            if (par < 0) {
                const float* src = fst0 + size_t(hv) * S * S;
                for (size_t i = 0; i < size_t(S) * S; ++i) Sr[i] = double(src[i]);
            } else {
                std::memcpy(Sr, post.data() + (size_t(par) * Hv + hv) * S * S, sizeof(double) * S * S);
            }
            const double b_raw = fba[size_t(r) * (2 * Hv) + hv];
            const double a_raw = fba[size_t(r) * (2 * Hv) + Hv + hv];
            const double decay = std::exp(softplus_d(a_raw + double(fdt[hv])) * double(fsa[hv]));
            for (uint32_t i = 0; i < S * S; ++i) Sr[i] *= decay;

            for (uint32_t c = 0; c < S; ++c) {
                krow[c] = fk[(size_t(r) * Hk + hk) * S + c];
                // the kernel prefetches q pre-scaled by 1/sqrt(S_v)
                qrow[c] = fq[(size_t(r) * Hk + hk) * S + c] * (1.0 / std::sqrt(double(S)));
            }
            const double b_val = sigmoid_d(b_raw);
            const float* vr = fv + (size_t(r) * Hv + hv) * S;
            for (uint32_t j = 0; j < S; ++j) {
                const double* Sj = Sr + size_t(j) * S;
                double dot_sk = 0.0;
                for (uint32_t c = 0; c < S; ++c) dot_sk += Sj[c] * krow[c];
                delta[j] = (double(vr[j]) - dot_sk) * b_val;
            }
            for (uint32_t j = 0; j < S; ++j) {
                double* Sj = Sr + size_t(j) * S;
                const double dj = delta[j];
                for (uint32_t c = 0; c < S; ++c) Sj[c] += krow[c] * dj;
                double dot_sq = 0.0;
                for (uint32_t c = 0; c < S; ++c) dot_sq += Sj[c] * qrow[c];
                dout[j] = dot_sq;
            }
            double sumsq = 0.0;
            for (uint32_t j = 0; j < S; ++j) sumsq += dout[j] * dout[j];
            const double inv = 1.0 / std::sqrt(sumsq / double(S) + 1e-6);
            for (uint32_t j = 0; j < S; ++j) {
                const double normed = dout[j] * inv * double(fnr[j]);
                const double sgv = sigmoid_d(fz[(size_t(r) * Hv + hv) * S + j]);
                out_ref[(size_t(r) * Hv + hv) * S + j] = normed * sgv;
            }
        }
    }

    double rel = 0.0;
    std::vector<float> out_f(out_ref.size());
    for (size_t i = 0; i < out_ref.size(); ++i) out_f[i] = static_cast<float>(out_ref[i]);
    check_close("gdn tree out_norm", static_cast<const float*>(out_t->cpu_ptr), out_f.data(),
                out_f.size(), 1e-4, &rel);
    // state_rows layout [T][H_v][S_v][S_v]: the host commits the accepted row
    // from here, so every snapshotted row must equal the reference post state.
    const float* fsr = static_cast<const float*>(g.sr->cpu_ptr);
    for (uint32_t r = 0; r < T; ++r) {
        bool has_child = false;
        for (uint32_t c = 0; c < T; ++c) {
            if (sh.parent[c] == int32_t(r) && c != r + 1) has_child = true;
        }
        if (!has_child) continue;
        std::vector<float> row_ref(size_t(Hv) * S * S);
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            for (uint32_t i = 0; i < S * S; ++i) {
                row_ref[size_t(hv) * S * S + i] =
                    float(post[(size_t(r) * Hv + hv) * S * S + i]);
            }
        }
        char name[64];
        std::snprintf(name, sizeof(name), "gdn state_rows[%u]", r);
        check_close(name, fsr + size_t(r) * Hv * S * S, row_ref.data(), row_ref.size(), 1e-4, nullptr);
    }
    std::vector<float> st_f(size_t(S) * S);
    for (uint32_t i = 0; i < S * S; ++i) st_f[i] = static_cast<float>(post[(size_t(fin) * Hv + 0) * S * S + i]);
    check_close("gdn tree state (deepest hv0)", static_cast<const float*>(st_t->cpu_ptr) + 0, st_f.data(),
                st_f.size(), 1e-4, &rel);
}

// ------------------------------------------------------------------- conv ----
template <uint32_t HK_ = 2, uint32_t HV_ = 4>
struct ConvCase {
    static constexpr uint32_t hd = 128, HK = HK_, HV = HV_, dconv = 4;
    static constexpr uint32_t key_dim = hd * HK, val_dim = hd * HV;
    static constexpr uint32_t conv_dim = 2 * key_dim + val_dim;
    uint32_t T = 10;
    std::shared_ptr<MetalBuffer> qkv, w, cs0, qa, ka, va, qb, kb, vb, csa, csb;

    ConvCase(MetalContext& ctx, uint32_t T_) : T(T_) {
        qkv = ctx.alloc_shared(size_t(conv_dim) * T * 4);
        w = ctx.alloc_shared(size_t(dconv) * conv_dim * 4);
        cs0 = ctx.alloc_shared(size_t(dconv - 1) * conv_dim * 4);
        qa = ctx.alloc_shared(size_t(T) * key_dim * 4);
        ka = ctx.alloc_shared(size_t(T) * key_dim * 4);
        va = ctx.alloc_shared(size_t(T) * val_dim * 4);
        qb = ctx.alloc_shared(size_t(T) * key_dim * 4);
        kb = ctx.alloc_shared(size_t(T) * key_dim * 4);
        vb = ctx.alloc_shared(size_t(T) * val_dim * 4);
        csa = ctx.alloc_shared(size_t(dconv - 1) * conv_dim * 4);
        csb = ctx.alloc_shared(size_t(dconv - 1) * conv_dim * 4);
        float* fqkv = static_cast<float*>(qkv->cpu_ptr);
        float* fw = static_cast<float*>(w->cpu_ptr);
        float* fc = static_cast<float*>(cs0->cpu_ptr);
        for (size_t i = 0; i < size_t(conv_dim) * T; ++i) fqkv[i] = rf(1.0f);
        for (size_t i = 0; i < size_t(dconv) * conv_dim; ++i) fw[i] = rf(0.6f);
        for (size_t i = 0; i < size_t(dconv - 1) * conv_dim; ++i) fc[i] = rf(1.0f);
    }

    void run_linear(MetalContext& ctx) {
        k_gdn_conv1d_silu_l2norm_fused(ctx, {qkv.get(), 0}, {w.get(), 0}, {csa.get(), 0},
                                       {qa.get(), 0}, {ka.get(), 0}, {va.get(), 0},
                                       conv_dim, T, dconv, hd, HK, hd, HV, 1e-6f, nullptr, false, 0);
    }
    void run_tree(MetalContext& ctx, MetalBufferView parent, MetalBufferView depth) {
        k_gdn_conv1d_silu_l2norm_fused_tree(ctx, {qkv.get(), 0}, {w.get(), 0}, {csb.get(), 0},
                                            {qb.get(), 0}, {kb.get(), 0}, {vb.get(), 0},
                                            parent, depth, conv_dim, T, dconv, hd, HK, hd, HV,
                                            1e-6f, 0);
    }
};

static void conv_chain_identity(MetalContext& ctx) {
    using CC = ConvCase<>;
    std::printf("[GDN conv] chain identity, T=10 (conv_dim=%u, d_conv=4)\n", CC::conv_dim);
    CC c(ctx, 10);
    Shape sh = chain_shape(c.T);
    auto pb = ctx.alloc_shared(c.T * 4);
    auto db = ctx.alloc_shared(c.T * 4);
    upload_int32(pb.get(), sh.parent);
    upload_int32(db.get(), sh.depth);
    std::memcpy(c.csa->cpu_ptr, c.cs0->cpu_ptr, c.cs0->length);
    std::memcpy(c.csb->cpu_ptr, c.cs0->cpu_ptr, c.cs0->length);
    ctx.begin_batch(false);
    c.run_linear(ctx);
    c.run_tree(ctx, {pb.get(), 0}, {db.get(), 0});
    ctx.end_batch_and_wait();
    check_bitwise("conv q_out", c.qa->cpu_ptr, c.qb->cpu_ptr, c.qa->length);
    check_bitwise("conv k_out", c.ka->cpu_ptr, c.kb->cpu_ptr, c.ka->length);
    check_bitwise("conv v_out", c.va->cpu_ptr, c.vb->cpu_ptr, c.va->length);
    check_bitwise("conv state", c.csa->cpu_ptr, c.csb->cpu_ptr, c.csa->length);
}

static void conv_branch_reference(MetalContext& ctx) {
    std::printf("[GDN conv] 2-branch 10-row tree vs scalar reference\n");
    using CC = ConvCase<>;
    const uint32_t hd = CC::hd, HK = CC::HK, HV = CC::HV;
    const uint32_t key_dim = CC::key_dim, val_dim = CC::val_dim;
    const uint32_t conv_dim = CC::conv_dim, dconv = CC::dconv;
    CC c(ctx, 10);
    const uint32_t T = c.T;
    Shape sh = make_shape({-1, 0, 1, 2, 3, 4, 2, 1, 0, 2});
    const int32_t fin = deepest_row(sh);
    auto pb = ctx.alloc_shared(T * 4);
    auto db = ctx.alloc_shared(T * 4);
    upload_int32(pb.get(), sh.parent);
    upload_int32(db.get(), sh.depth);
    std::memcpy(c.csb->cpu_ptr, c.cs0->cpu_ptr, c.cs0->length);
    ctx.begin_batch(false);
    c.run_tree(ctx, {pb.get(), 0}, {db.get(), 0});
    ctx.end_batch_and_wait();

    const float* fqkv = static_cast<const float*>(c.qkv->cpu_ptr);
    const float* fw = static_cast<const float*>(c.w->cpu_ptr);
    const float* fc0 = static_cast<const float*>(c.cs0->cpu_ptr);

    // silu values per (row, channel)
    std::vector<double> silu(size_t(T) * conv_dim, 0.0);
    auto token_at = [&](int32_t row, int32_t pos, uint32_t ch) -> double {
        if (pos < 0) return fc0[size_t(ch) * (dconv - 1) + uint32_t(int32_t(dconv - 1) + pos)];
        int32_t a = row;
        while (sh.depth[size_t(a)] > pos) a = sh.parent[size_t(a)];
        return fqkv[size_t(a) * conv_dim + ch];
    };
    for (uint32_t ch = 0; ch < conv_dim; ++ch) {
        const float* w = fw + size_t(ch) * dconv;
        for (uint32_t r = 0; r < T; ++r) {
            double x[dconv];
            for (uint32_t j = 0; j < dconv; ++j) {
                x[j] = token_at(int32_t(r), int32_t(sh.depth[r]) - int32_t(dconv - 1 - j), ch);
            }
            double acc = x[dconv - 1] * double(w[dconv - 1]);
            for (int32_t j = int32_t(dconv) - 2; j >= 0; --j) acc = std::fma(double(w[j]), x[j], acc);
            silu[size_t(r) * conv_dim + ch] = acc * sigmoid_d(acc);
        }
    }

    auto q_ref = std::vector<float>(size_t(T) * key_dim);
    auto k_ref = std::vector<float>(size_t(T) * key_dim);
    auto v_ref = std::vector<float>(size_t(T) * val_dim);
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t g = 0; g < 2 * HK; ++g) {
            double ss = 0.0;
            for (uint32_t d = 0; d < hd; ++d) {
                const double x = silu[size_t(r) * conv_dim + g * hd + d];
                ss += x * x;
            }
            const double inv = 1.0 / std::max(std::sqrt(ss), 1e-6);
            for (uint32_t d = 0; d < hd; ++d) {
                const double v = silu[size_t(r) * conv_dim + g * hd + d] * inv;
                if (g < HK) q_ref[size_t(r) * key_dim + g * hd + d] = float(v);
                else k_ref[size_t(r) * key_dim + (g - HK) * hd + d] = float(v);
            }
        }
        for (uint32_t d = 0; d < val_dim; ++d) {
            v_ref[size_t(r) * val_dim + d] = float(silu[size_t(r) * conv_dim + 2 * key_dim + d]);
        }
    }
    // conv_state is channel-major: [ch][d_conv-1]; it holds the last d_conv-1
    // positions along the deepest row's path.
    std::vector<float> cs_ref(size_t(dconv - 1) * conv_dim);
    for (uint32_t i = 0; i < dconv - 1; ++i) {
        const int32_t pos = sh.depth[size_t(fin)] - int32_t(dconv - 1) + 1 + int32_t(i);
        for (uint32_t ch = 0; ch < conv_dim; ++ch) {
            cs_ref[size_t(ch) * (dconv - 1) + i] = float(token_at(fin, pos, ch));
        }
    }
    check_close("conv tree q_out", static_cast<const float*>(c.qb->cpu_ptr), q_ref.data(),
                q_ref.size(), 1e-4, nullptr);
    check_close("conv tree k_out", static_cast<const float*>(c.kb->cpu_ptr), k_ref.data(),
                k_ref.size(), 1e-4, nullptr);
    check_close("conv tree v_out", static_cast<const float*>(c.vb->cpu_ptr), v_ref.data(),
                v_ref.size(), 1e-4, nullptr);
    check_close("conv tree state", static_cast<const float*>(c.csb->cpu_ptr), cs_ref.data(),
                cs_ref.size(), 1e-4, nullptr);
}

// ---------------------------------------------------------------- QSA attn ---
static void attn_chain_identity(MetalContext& ctx, uint32_t n_kv) {
    const uint32_t hd = 256, NH = 8, NKV = 2, T = 10, kv_start = 8, n_sel = 1;
    std::printf("[QSA attn] chain identity, T=10 n_kv=%u (%s path)\n", n_kv,
                (hd == 256 && n_kv >= 64) ? "hd256_4sg" : "single-sg");
    auto q = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    auto g = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    auto kvk = ctx.alloc_shared(size_t(n_kv) * NKV * hd * 2);
    auto kvv = ctx.alloc_shared(size_t(n_kv) * NKV * hd * 2);
    auto sel = ctx.alloc_shared(size_t(T) * n_sel * 4);
    auto seln = ctx.alloc_shared(size_t(T) * 4);
    auto oa = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    auto ob = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    float* fq = static_cast<float*>(q->cpu_ptr);
    float* fg = static_cast<float*>(g->cpu_ptr);
    for (size_t i = 0; i < size_t(T) * NH * hd; ++i) { fq[i] = rf(0.5f); fg[i] = rf(2.0f); }
    _Float16* hk_ = static_cast<_Float16*>(kvk->cpu_ptr);
    _Float16* hv_ = static_cast<_Float16*>(kvv->cpu_ptr);
    for (size_t i = 0; i < size_t(n_kv) * NKV * hd; ++i) { hk_[i] = _Float16(rf(0.5f)); hv_[i] = _Float16(rf(0.5f)); }
    std::memset(sel->cpu_ptr, 0, size_t(T) * n_sel * 4);
    std::memset(seln->cpu_ptr, 0, size_t(T) * 4);

    Shape sh = chain_shape(T);
    auto pb = ctx.alloc_shared(T * 4);
    upload_int32(pb.get(), sh.parent);

    const float kq_scale = 1.0f / std::sqrt(float(hd));
    ctx.begin_batch(false);
    k_qsa_flash_attn_gate(ctx, {q.get(), 0}, {g.get(), 0}, {kvk.get(), 0}, {kvv.get(), 0},
                          {sel.get(), 0}, {seln.get(), 0}, {oa.get(), 0},
                          hd, NH, NKV, T, kv_start, n_kv, n_sel, false, kq_scale);
    k_qsa_flash_attn_gate_tree(ctx, {q.get(), 0}, {g.get(), 0}, {kvk.get(), 0}, {kvv.get(), 0},
                               {sel.get(), 0}, {seln.get(), 0}, {ob.get(), 0}, {pb.get(), 0},
                               hd, NH, NKV, T, kv_start, n_kv, n_sel, false, kq_scale);
    ctx.end_batch_and_wait();
    check_bitwise("qsa out", oa->cpu_ptr, ob->cpu_ptr, oa->length);
}

static void attn_branch_reference(MetalContext& ctx) {
    const uint32_t hd = 256, NH = 8, NKV = 2, T = 10, kv_start = 8;
    const uint32_t n_kv = 48;
    std::printf("[QSA attn] 2-branch 10-row tree vs scalar reference (dense + sparse)\n");
    auto q = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    auto g = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    auto kvk = ctx.alloc_shared(size_t(n_kv) * NKV * hd * 2);
    auto kvv = ctx.alloc_shared(size_t(n_kv) * NKV * hd * 2);
    const uint32_t n_blk = 3, n_sel_max = kv_start + n_blk;
    auto sel = ctx.alloc_shared(size_t(T) * n_sel_max * 4);
    auto seln = ctx.alloc_shared(size_t(T) * 4);
    auto od = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    auto os = ctx.alloc_shared(size_t(T) * NH * hd * 4);
    float* fq = static_cast<float*>(q->cpu_ptr);
    float* fg = static_cast<float*>(g->cpu_ptr);
    for (size_t i = 0; i < size_t(T) * NH * hd; ++i) { fq[i] = rf(0.5f); fg[i] = rf(2.0f); }
    _Float16* hk_ = static_cast<_Float16*>(kvk->cpu_ptr);
    _Float16* hv_ = static_cast<_Float16*>(kvv->cpu_ptr);
    for (size_t i = 0; i < size_t(n_kv) * NKV * hd; ++i) { hk_[i] = _Float16(rf(0.5f)); hv_[i] = _Float16(rf(0.5f)); }
    // Sparse selection: the whole pre-block history in order, plus three
    // in-block cells (rows 0, 1 and 3) that the indexer's tail would select.
    // The kernel must mask those and use the ancestor path instead, so the
    // result has to match the dense walk.
    int32_t* fsel = static_cast<int32_t*>(sel->cpu_ptr);
    uint32_t* fseln = static_cast<uint32_t*>(seln->cpu_ptr);
    const uint32_t blk[3] = {0, 1, 3};
    for (uint32_t r = 0; r < T; ++r) {
        fseln[r] = n_sel_max;
        for (uint32_t s = 0; s < kv_start; ++s) fsel[r * n_sel_max + s] = int32_t(s);
        for (uint32_t b = 0; b < n_blk; ++b) {
            fsel[r * n_sel_max + kv_start + b] = int32_t(kv_start + blk[b]);
        }
    }

    Shape sh = make_shape({-1, 0, 1, 2, 3, 4, 2, 1, 0, 2});
    auto pb = ctx.alloc_shared(T * 4);
    upload_int32(pb.get(), sh.parent);
    const float kq_scale = 1.0f / std::sqrt(float(hd));

    ctx.begin_batch(false);
    k_qsa_flash_attn_gate_tree(ctx, {q.get(), 0}, {g.get(), 0}, {kvk.get(), 0}, {kvv.get(), 0},
                               {sel.get(), 0}, {seln.get(), 0}, {od.get(), 0}, {pb.get(), 0},
                               hd, NH, NKV, T, kv_start, n_kv, n_sel_max, false, kq_scale);
    k_qsa_flash_attn_gate_tree(ctx, {q.get(), 0}, {g.get(), 0}, {kvk.get(), 0}, {kvv.get(), 0},
                               {sel.get(), 0}, {seln.get(), 0}, {os.get(), 0}, {pb.get(), 0},
                               hd, NH, NKV, T, kv_start, n_kv, n_sel_max, true, kq_scale);
    ctx.end_batch_and_wait();

    std::vector<float> ref(size_t(T) * NH * hd);
    std::vector<float> kfv(size_t(n_kv) * NKV * hd), vfv(size_t(n_kv) * NKV * hd);
    for (size_t i = 0; i < kfv.size(); ++i) { kfv[i] = float(hk_[i]); vfv[i] = float(hv_[i]); }
    for (uint32_t r = 0; r < T; ++r) {
        std::vector<uint32_t> slots;
        for (uint32_t s = 0; s < kv_start; ++s) slots.push_back(s);
        for (int32_t a : ancestors(sh, int32_t(r))) slots.push_back(kv_start + uint32_t(a));
        for (uint32_t h = 0; h < NH; ++h) {
            const uint32_t hk = h / (NH / NKV);
            std::vector<double> sc(slots.size());
            double mx = -1e30;
            for (size_t si = 0; si < slots.size(); ++si) {
                const uint32_t cell = slots[si];
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    dot += double(fq[(size_t(r) * NH + h) * hd + d]) *
                           double(kfv[(size_t(cell) * NKV + hk) * hd + d]);
                }
                sc[si] = dot * double(kq_scale);
                mx = std::max(mx, sc[si]);
            }
            double sum = 0.0;
            for (size_t si = 0; si < sc.size(); ++si) { sc[si] = std::exp(sc[si] - mx); sum += sc[si]; }
            for (uint32_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (size_t si = 0; si < slots.size(); ++si) {
                    acc += sc[si] * double(vfv[(size_t(slots[si]) * NKV + hk) * hd + d]);
                }
                const double sg = sigmoid_d(fg[(size_t(r) * NH + h) * hd + d]);
                ref[(size_t(r) * NH + h) * hd + d] = float(acc / sum * sg);
            }
        }
    }
    check_close("qsa tree dense", static_cast<const float*>(od->cpu_ptr), ref.data(), ref.size(), 1e-4, nullptr);
    check_close("qsa tree sparse", static_cast<const float*>(os->cpu_ptr), ref.data(), ref.size(), 1e-4, nullptr);
}

// ----------------------------------------------------------------- timing ----
template <typename CC>
static void conv_timing(MetalContext& ctx, uint32_t NL, const char* label) {
    CC c(ctx, 10);
    Shape chain = chain_shape(10);
    Shape tree = make_shape({-1, 0, 1, 2, 3, 4, 2, 1, 0, 2});
    auto pc = ctx.alloc_shared(10 * 4), pdc = ctx.alloc_shared(10 * 4);
    auto pt = ctx.alloc_shared(10 * 4), pdt = ctx.alloc_shared(10 * 4);
    upload_int32(pc.get(), chain.parent);
    upload_int32(pdc.get(), chain.depth);
    upload_int32(pt.get(), tree.parent);
    upload_int32(pdt.get(), tree.depth);
    std::memcpy(c.csa->cpu_ptr, c.cs0->cpu_ptr, c.cs0->length);
    std::memcpy(c.csb->cpu_ptr, c.cs0->cpu_ptr, c.cs0->length);
    auto one = [&](int which) {
        ctx.begin_batch(true);
        for (uint32_t l = 0; l < NL; ++l) {
            if (which == 0) c.run_linear(ctx);
            else if (which == 1) c.run_tree(ctx, {pc.get(), 0}, {pdc.get(), 0});
            else c.run_tree(ctx, {pt.get(), 0}, {pdt.get(), 0});
            ctx.memory_barrier();
        }
        ctx.end_batch_and_wait();
        return ctx.last_gpu_ms();
    };
    for (int w = 0; w < 3; ++w) for (int i = 0; i < 3; ++i) one(i);
    std::vector<double> a, b, c2;
    for (int rep = 0; rep < 9; ++rep) { a.push_back(one(0)); b.push_back(one(1)); c2.push_back(one(2)); }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::printf("  %-16s linear(10) %.3f ms | tree chain %.3f ms | tree branchy %.3f ms  (conv_dim %u)\n",
                label, med(a), med(b), med(c2), CC::conv_dim);
}

static void timing(MetalContext& ctx) {
    std::printf("[timing] 10 rows, 30 layers per batch, median of 9\n");
    const uint32_t NL = 30;

    // GDN scan
    {
        Gdn g(ctx, 10);
        Shape chain = chain_shape(10);
        Shape tree = make_shape({-1, 0, 1, 2, 3, 4, 2, 1, 0, 2});
        auto pc = ctx.alloc_shared(10 * 4), pdc = ctx.alloc_shared(10 * 4);
        auto pt = ctx.alloc_shared(10 * 4), pdt = ctx.alloc_shared(10 * 4);
        upload_int32(pc.get(), chain.parent);
        upload_int32(pdc.get(), chain.depth);
        upload_int32(pt.get(), tree.parent);
        upload_int32(pdt.get(), tree.depth);
        auto st = ctx.alloc_shared(size_t(g.Hv) * g.S * g.S * 4);
        auto out = ctx.alloc_shared(size_t(g.T) * g.Hv * g.S * 4);
        std::memcpy(st->cpu_ptr, g.state0->cpu_ptr, g.state0->length);
        auto one = [&](int which) {
            ctx.begin_batch(true);
            for (uint32_t l = 0; l < NL; ++l) {
                if (which == 0) g.run_linear(ctx, {st.get(), 0}, {out.get(), 0});
                else if (which == 1) g.run_tree(ctx, {st.get(), 0}, {out.get(), 0}, {pc.get(), 0}, {pdc.get(), 0});
                else g.run_tree(ctx, {st.get(), 0}, {out.get(), 0}, {pt.get(), 0}, {pdt.get(), 0});
                ctx.memory_barrier();
            }
            ctx.end_batch_and_wait();
            return ctx.last_gpu_ms();
        };
        for (int w = 0; w < 3; ++w) for (int i = 0; i < 3; ++i) one(i);
        std::vector<double> a, b, c;
        for (int rep = 0; rep < 9; ++rep) { a.push_back(one(0)); b.push_back(one(1)); c.push_back(one(2)); }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::printf("  gdn scan   linear(10) %.3f ms | tree chain %.3f ms | tree branchy %.3f ms\n",
                    med(a), med(b), med(c));
    }

    // conv: the model shape (head_k_dim 128, 16 k-heads, 32 v-heads -> 8192 channels)
    conv_timing<ConvCase<16, 32>>(ctx, NL, "gdn conv(model)");
    conv_timing<ConvCase<2, 4>>(ctx, NL, "gdn conv(small)");

    // QSA attention at long context (4-simdgroup path)
    {
        const uint32_t hd = 256, NH = 8, NKV = 2, T = 10, n_kv = 1024, kv_start = 1010;
        auto q = ctx.alloc_shared(size_t(T) * NH * hd * 4);
        auto g = ctx.alloc_shared(size_t(T) * NH * hd * 4);
        auto kvk = ctx.alloc_shared(size_t(n_kv) * NKV * hd * 2);
        auto kvv = ctx.alloc_shared(size_t(n_kv) * NKV * hd * 2);
        auto sel = ctx.alloc_shared(size_t(T) * 4);
        auto seln = ctx.alloc_shared(size_t(T) * 4);
        auto o = ctx.alloc_shared(size_t(T) * NH * hd * 4);
        float* fq = static_cast<float*>(q->cpu_ptr);
        float* fg = static_cast<float*>(g->cpu_ptr);
        for (size_t i = 0; i < size_t(T) * NH * hd; ++i) { fq[i] = rf(0.5f); fg[i] = rf(2.0f); }
        _Float16* hk_ = static_cast<_Float16*>(kvk->cpu_ptr);
        _Float16* hv_ = static_cast<_Float16*>(kvv->cpu_ptr);
        for (size_t i = 0; i < size_t(n_kv) * NKV * hd; ++i) { hk_[i] = _Float16(rf(0.5f)); hv_[i] = _Float16(rf(0.5f)); }
        std::memset(seln->cpu_ptr, 0, size_t(T) * 4);
        Shape chain = chain_shape(T);
        Shape tree = make_shape({-1, 0, 1, 2, 3, 4, 2, 1, 0, 2});
        auto pc = ctx.alloc_shared(T * 4);
        auto pt = ctx.alloc_shared(T * 4);
        upload_int32(pc.get(), chain.parent);
        upload_int32(pt.get(), tree.parent);
        const float kq_scale = 1.0f / std::sqrt(float(hd));
        auto one = [&](int which) {
            ctx.begin_batch(true);
            for (uint32_t l = 0; l < NL; ++l) {
                if (which == 0) {
                    k_qsa_flash_attn_gate(ctx, {q.get(), 0}, {g.get(), 0}, {kvk.get(), 0}, {kvv.get(), 0},
                                          {sel.get(), 0}, {seln.get(), 0}, {o.get(), 0},
                                          hd, NH, NKV, T, kv_start, n_kv, 1, false, kq_scale);
                } else {
                    MetalBuffer* par = (which == 1) ? pc.get() : pt.get();
                    k_qsa_flash_attn_gate_tree(ctx, {q.get(), 0}, {g.get(), 0}, {kvk.get(), 0}, {kvv.get(), 0},
                                               {sel.get(), 0}, {seln.get(), 0}, {o.get(), 0}, {par, 0},
                                               hd, NH, NKV, T, kv_start, n_kv, 1, false, kq_scale);
                }
                ctx.memory_barrier();
            }
            ctx.end_batch_and_wait();
            return ctx.last_gpu_ms();
        };
        for (int w = 0; w < 3; ++w) for (int i = 0; i < 3; ++i) one(i);
        std::vector<double> a, b, c2;
        for (int rep = 0; rep < 9; ++rep) { a.push_back(one(0)); b.push_back(one(1)); c2.push_back(one(2)); }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::printf("  qsa attn   linear(10) %.3f ms | tree chain %.3f ms | tree branchy %.3f ms  (kv=%u)\n",
                    med(a), med(b), med(c2), n_kv);
    }
}

int main() {
    auto ctx = MetalContext::create();
    gdn_chain_identity(*ctx);
    gdn_branch_reference(*ctx);
    conv_chain_identity(*ctx);
    conv_branch_reference(*ctx);
    attn_chain_identity(*ctx, 48);
    attn_chain_identity(*ctx, 64);
    attn_branch_reference(*ctx);
    timing(*ctx);
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
