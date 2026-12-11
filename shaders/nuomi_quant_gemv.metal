#include "nuomi_common.metal"

struct GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

struct MoeGemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t expert_stride_bytes;
    uint32_t x_per_k; // 0 if X is [K, M] (gate/up), 1 if X is [K, top_k, M] (down)
};

struct HCDownGemvParams {
    uint32_t M;
    uint32_t K;
    uint32_t hc;
    uint32_t hc_lr;
    uint32_t has_inject;
    uint32_t tokx;
    uint32_t tptg;
};

struct HCUpGemvParams {
    uint32_t M;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t hc_lr;
    uint32_t tokx;
    uint32_t tptg;   // tokens sharing one weight pass
};

// ---------------- Per-format 8-element lane decoders ----------------
// Each decoder assumes 32 lanes in a simdgroup handle 256 elements (8 per lane)
// at super-block pointer `blk`. For Q8_0 / IQ4_NL, 8 blocks of 32 = 256 elements.

inline void decode8_q8_0(const device uint8_t* blk, uint lane, uint K_rem,
                         thread float w[8], thread uint idx[8]) {
    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 8u;
    uint base = ib * 32u + l0;
    if (base < K_rem) {
        const device uint8_t* b = blk + ib * BS_Q8_0;
        float d = fp16_bits_to_f32(read_u16_unaligned(b));
        const device int8_t* qs = (const device int8_t*)(b + 2);
        for (uint j = 0; j < 8; ++j) {
            uint pos = base + j;
            idx[j] = pos;
            w[j] = (pos < K_rem) ? d * float(qs[l0 + j]) : 0.0f;
        }
    } else {
        for (uint j = 0; j < 8; ++j) { idx[j] = base + j; w[j] = 0.0f; }
    }
}

inline void decode8_iq4_nl(const device uint8_t* blk, uint lane, uint K_rem,
                           thread float w[8], thread uint idx[8]) {
    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 4u;
    uint base = ib * 32u;
    if (base < K_rem) {
        const device uint8_t* b = blk + ib * BS_IQ4_NL;
        float d = fp16_bits_to_f32(read_u16_unaligned(b));
        const device uint8_t* qs = b + 2;
        for (uint j = 0; j < 4; ++j) {
            uint8_t qv = qs[l0 + j];
            uint p0 = base + l0 + j;
            uint p1 = base + 16u + l0 + j;
            idx[j + 0] = p0;
            idx[j + 4] = p1;
            w[j + 0] = (p0 < K_rem) ? d * float(kvalues_iq4nl[qv & 0xFu]) : 0.0f;
            w[j + 4] = (p1 < K_rem) ? d * float(kvalues_iq4nl[qv >> 4])   : 0.0f;
        }
    } else {
        for (uint j = 0; j < 4; ++j) {
            idx[j + 0] = base + l0 + j;
            idx[j + 4] = base + 16u + l0 + j;
            w[j + 0] = 0.0f;
            w[j + 4] = 0.0f;
        }
    }
}

inline void decode8_iq4_xs(const device uint8_t* blk, uint lane, uint K_rem,
                           thread float w[8], thread uint idx[8]) {
    float d = fp16_bits_to_f32(read_u16_unaligned(blk));
    uint16_t scales_h = read_u16_unaligned(blk + 2);
    const device uint8_t* scales_l = blk + 4;
    const device uint8_t* qs = blk + 8;

    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 4u;
    int ls = int(((scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0xFu) |
                 (((scales_h >> (2u * ib)) & 3u) << 4));
    float dl = d * float(ls - 32);
    const device uint8_t* q = qs + ib * 16u;
    uint base = ib * 32u;
    for (uint j = 0; j < 4; ++j) {
        uint8_t qv = q[l0 + j];
        idx[j + 0] = base + l0 + j;
        idx[j + 4] = base + 16u + l0 + j;
        w[j + 0] = dl * float(kvalues_iq4nl[qv & 0xFu]);
        w[j + 4] = dl * float(kvalues_iq4nl[qv >> 4]);
    }
}

inline void decode8_q4_k(const device uint8_t* blk, uint lane, uint K_rem,
                         thread float w[8], thread uint idx[8]) {
    float d    = fp16_bits_to_f32(read_u16_unaligned(blk));
    float dmin = fp16_bits_to_f32(read_u16_unaligned(blk + 2));
    const device uint8_t* scales = blk + 4;
    const device uint8_t* qs = blk + 16;

    uint jp = lane >> 3;
    uint sub = (lane >> 2) & 1u;
    uint l0 = (lane & 3u) * 8u;
    uint8_t sc, m;
    get_scale_min_k4_dev(int(jp * 2u + sub), scales, sc, m);
    float dl = d * float(sc);
    float ml = dmin * float(m);
    const device uint8_t* q = qs + jp * 32u + l0;
    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        uint8_t qv = (sub == 0) ? (q[j] & 0xFu) : (q[j] >> 4);
        idx[j] = base + j;
        w[j] = dl * float(qv) - ml;
    }
}

inline void decode8_q5_k(const device uint8_t* blk, uint lane, uint K_rem,
                         thread float w[8], thread uint idx[8]) {
    float d    = fp16_bits_to_f32(read_u16_unaligned(blk));
    float dmin = fp16_bits_to_f32(read_u16_unaligned(blk + 2));
    const device uint8_t* scales = blk + 4;
    const device uint8_t* qh = blk + 16;
    const device uint8_t* qs = blk + 48;

    uint jp = lane >> 3;
    uint sub = (lane >> 2) & 1u;
    uint l0 = (lane & 3u) * 8u;
    uint8_t sc, m;
    get_scale_min_k4_dev(int(jp * 2u + sub), scales, sc, m);
    float dl = d * float(sc);
    float ml = dmin * float(m);
    uint8_t u_mask = uint8_t(1u << (jp * 2u + sub));
    const device uint8_t* q = qs + jp * 32u + l0;
    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        uint8_t qlo = (sub == 0) ? (q[j] & 0xFu) : (q[j] >> 4);
        uint8_t qhi = (qh[l0 + j] & u_mask) ? 16u : 0u;
        idx[j] = base + j;
        w[j] = dl * float(qlo + qhi) - ml;
    }
}

inline void decode8_q6_k(const device uint8_t* blk, uint lane, uint K_rem,
                         thread float w[8], thread uint idx[8]) {
    const device uint8_t* ql_base = blk;
    const device uint8_t* qh_base = blk + 128;
    const device int8_t*  sc_base = (const device int8_t*)(blk + 192);
    float d = fp16_bits_to_f32(read_u16_unaligned(blk + 208));

    uint n2 = lane >> 4;
    uint sub = (lane >> 2) & 3u;
    uint l0 = (lane & 3u) * 8u;
    uint is = l0 >> 4; // 0 or 1

    const device uint8_t* ql = ql_base + n2 * 64u + ((sub & 1u) ? 32u : 0u) + l0;
    const device uint8_t* qh = qh_base + n2 * 32u + l0;
    const device int8_t*  sc = sc_base + n2 * 8u;
    float dl = d * float(sc[is + sub * 2u]);
    uint ql_shift = (sub >= 2u) ? 4u : 0u;
    uint qh_shift = sub * 2u;

    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        int q = int(((ql[j] >> ql_shift) & 0xFu) | (((qh[j] >> qh_shift) & 3u) << 4)) - 32;
        idx[j] = base + j;
        w[j] = dl * float(q);
    }
}

inline void decode8_iq2_xxs(const device uint8_t* blk, uint lane, uint K_rem,
                            thread float w[8], thread uint idx[8]) {
    float d = fp16_bits_to_f32(read_u16_unaligned(blk));
    const device uint8_t* qs = blk + 2;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;

    uint32_t aux0 = read_u32_unaligned(qs + ib32 * 8u);
    uint32_t aux1 = read_u32_unaligned(qs + ib32 * 8u + 4u);
    float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    uint8_t gidx = uint8_t((aux0 >> (8u * l)) & 0xFFu);
    uint64_t g64 = iq2xxs_grid[gidx];
    uint8_t signs = ksigns_iq2xs[(aux1 >> (7u * l)) & 127u];

    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        float gv = float((g64 >> (8u * j)) & 0xFFu);
        float s  = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
        idx[j] = base + j;
        w[j] = db * gv * s;
    }
}

inline void decode8_iq2_xs(const device uint8_t* blk, uint lane, uint K_rem,
                           thread float w[8], thread uint idx[8]) {
    float d = fp16_bits_to_f32(read_u16_unaligned(blk));
    const device uint8_t* qs = blk + 2;
    const device uint8_t* scales = blk + 66;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;

    uint8_t scb = scales[ib32];
    uint8_t sc  = (l < 2u) ? (scb & 0xFu) : (scb >> 4);
    float db = d * (0.5f + float(sc)) * 0.25f;
    uint16_t qv = read_u16_unaligned(qs + (ib32 * 4u + l) * 2u);
    uint64_t g64 = iq2xs_grid[qv & 511u];
    uint8_t signs = ksigns_iq2xs[qv >> 9];

    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        float gv = float((g64 >> (8u * j)) & 0xFFu);
        float s  = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
        idx[j] = base + j;
        w[j] = db * gv * s;
    }
}

inline void decode8_iq2_s(const device uint8_t* blk, uint lane, uint K_rem,
                          thread float w[8], thread uint idx[8]) {
    float d = fp16_bits_to_f32(read_u16_unaligned(blk));
    const device uint8_t* qs = blk + 2;
    const device uint8_t* signs = blk + 2 + 32;
    const device uint8_t* qh = blk + 2 + 64;
    const device uint8_t* scales = blk + 2 + 72;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = scales[ib32];
    uint8_t sc  = (l < 2u) ? (scb & 0xFu) : (scb >> 4);
    float dl = d * (0.5f + float(sc)) * 0.25f;

    uint32_t gidx = uint32_t(qs[ib32 * 4u + l]) | ((uint32_t(qh[ib32]) << (8u - 2u * l)) & 0x300u);
    uint64_t g64 = iq2s_grid[gidx];
    uint8_t sign = signs[ib32 * 4u + l];

    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        float gv = float((g64 >> (8u * j)) & 0xFFu);
        float s  = (sign & kmask_iq2xs[j]) ? -1.0f : 1.0f;
        idx[j] = base + j;
        w[j] = dl * gv * s;
    }
}

inline void decode8_iq3_xxs(const device uint8_t* blk, uint lane, uint K_rem,
                            thread float w[8], thread uint idx[8]) {
    float d = fp16_bits_to_f32(read_u16_unaligned(blk));
    const device uint8_t* qs = blk + 2;
    const device uint8_t* sas = qs + 64;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint32_t aux32 = read_u32_unaligned(sas + 4u * ib32);
    float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
    uint32_t g1 = iq3xxs_grid[qs[ib32 * 8u + 2u * l + 0u]];
    uint32_t g2 = iq3xxs_grid[qs[ib32 * 8u + 2u * l + 1u]];

    uint base = lane * 8u;
    for (uint j = 0; j < 4; ++j) {
        float v1 = float((g1 >> (8u * j)) & 0xFFu);
        float v2 = float((g2 >> (8u * j)) & 0xFFu);
        idx[j + 0] = base + j;
        idx[j + 4] = base + 4u + j;
        w[j + 0] = db * v1 * ((signs & kmask_iq2xs[j + 0u]) ? -1.0f : 1.0f);
        w[j + 4] = db * v2 * ((signs & kmask_iq2xs[j + 4u]) ? -1.0f : 1.0f);
    }
}

inline void decode8_iq3_s(const device uint8_t* blk, uint lane, uint K_rem,
                          thread float w[8], thread uint idx[8]) {
    float d = fp16_bits_to_f32(read_u16_unaligned(blk));
    const device uint8_t* qs = blk + 2;
    const device uint8_t* qh = blk + 2 + 64;
    const device uint8_t* signs_base = blk + 2 + 72;
    const device uint8_t* scales = blk + 2 + 104;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = scales[ib32 >> 1];
    uint8_t sc  = (ib32 & 1u) ? (scb >> 4) : (scb & 0xFu);
    float db = d * float(1u + 2u * sc);

    uint8_t qhv = qh[ib32];
    uint32_t gi1 = uint32_t(qs[ib32 * 8u + 2u * l + 0u]) | ((uint32_t(qhv) << (8u - 2u * l)) & 256u);
    uint32_t gi2 = uint32_t(qs[ib32 * 8u + 2u * l + 1u]) | ((uint32_t(qhv) << (7u - 2u * l)) & 256u);
    uint32_t g1 = iq3s_grid[gi1];
    uint32_t g2 = iq3s_grid[gi2];
    uint8_t signs = signs_base[ib32 * 4u + l];

    uint base = lane * 8u;
    for (uint j = 0; j < 4; ++j) {
        float v1 = float((g1 >> (8u * j)) & 0xFFu);
        float v2 = float((g2 >> (8u * j)) & 0xFFu);
        idx[j + 0] = base + j;
        idx[j + 4] = base + 4u + j;
        w[j + 0] = db * v1 * ((signs & kmask_iq2xs[j + 0u]) ? -1.0f : 1.0f);
        w[j + 4] = db * v2 * ((signs & kmask_iq2xs[j + 4u]) ? -1.0f : 1.0f);
    }
}

inline void decode8_iq1_s(const device uint8_t* blk, uint lane, uint K_rem,
                          thread float w[8], thread uint idx[8]) {
    float d = fp16_bits_to_f32(read_u16_unaligned(blk));
    const device uint8_t* qs = blk + 2;
    const device uint8_t* qh = blk + 2 + 32;

    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint16_t qhv = read_u16_unaligned(qh + ib * 2u);
    float dl = d * float(2u * ((qhv >> 12) & 7u) + 1u);
    float delta = (qhv & 0x8000u) ? -NUOMI_IQ1S_DELTA : NUOMI_IQ1S_DELTA;
    uint32_t gidx = uint32_t(qs[ib * 4u + l]) | (((uint32_t(qhv) >> (3u * l)) & 7u) << 8);
    uint64_t g64 = iq1s_grid[gidx];

    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        int8_t gv = int8_t((g64 >> (8u * j)) & 0xFFu);
        idx[j] = base + j;
        w[j] = dl * (float(gv) + delta);
    }
}

inline void decode8_iq1_m(const device uint8_t* blk, uint lane, uint K_rem,
                          thread float w[8], thread uint idx[8]) {
    const device uint8_t* qs = blk;
    const device uint8_t* qh = blk + 32;
    const device uint8_t* sc_bytes = blk + 48;

    uint16_t sc0 = read_u16_unaligned(sc_bytes + 0);
    uint16_t sc1 = read_u16_unaligned(sc_bytes + 2);
    uint16_t sc2 = read_u16_unaligned(sc_bytes + 4);
    uint16_t sc3 = read_u16_unaligned(sc_bytes + 6);
    uint16_t d16 = uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    float d = fp16_bits_to_f32(d16);

    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint16_t sc_ib = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
    uint shift = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
    float dl = d * float(2u * ((sc_ib >> shift) & 7u) + 1u);

    uint8_t qhv = qh[ib * 2u + (l >> 1)];
    uint32_t gidx = uint32_t(qs[ib * 4u + l]) | ((uint32_t(qhv) << ((l & 1u) ? 4u : 8u)) & 0x700u);
    float delta = (qhv & ((l & 1u) ? 0x80u : 0x08u)) ? -NUOMI_IQ1S_DELTA : NUOMI_IQ1S_DELTA;
    uint64_t g64 = iq1s_grid[gidx];

    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        int8_t gv = int8_t((g64 >> (8u * j)) & 0xFFu);
        idx[j] = base + j;
        w[j] = dl * (float(gv) + delta);
    }
}

// Scalar formats: F32, F16, BF16 (256-element super-chunks for unified interface)
inline void decode8_f32(const device uint8_t* blk, uint lane, uint K_rem,
                        thread float w[8], thread uint idx[8]) {
    const device float* p = (const device float*)blk;
    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        uint pos = base + j;
        idx[j] = pos;
        w[j] = (pos < K_rem) ? p[pos] : 0.0f;
    }
}

inline void decode8_f16(const device uint8_t* blk, uint lane, uint K_rem,
                        thread float w[8], thread uint idx[8]) {
    const device half* p = (const device half*)blk;
    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        uint pos = base + j;
        idx[j] = pos;
        w[j] = (pos < K_rem) ? float(p[pos]) : 0.0f;
    }
}

inline void decode8_bf16(const device uint8_t* blk, uint lane, uint K_rem,
                         thread float w[8], thread uint idx[8]) {
    const device uint16_t* p = (const device uint16_t*)blk;
    uint base = lane * 8u;
    for (uint j = 0; j < 8; ++j) {
        uint pos = base + j;
        idx[j] = pos;
        w[j] = (pos < K_rem) ? bf16_bits_to_f32(p[pos]) : 0.0f;
    }
}

// ---------------- Fast X load helpers (branch-free when K % 256 == 0) ----------------

inline void load_x8_contig(const device float* xm_chunk, uint lane,
                           thread float& x0, thread float& x1, thread float& x2, thread float& x3,
                           thread float& x4, thread float& x5, thread float& x6, thread float& x7) {
    const device float4* xp = (const device float4*)(xm_chunk + lane * 8u);
    float4 a = xp[0];
    float4 b = xp[1];
    x0 = a.x; x1 = a.y; x2 = a.z; x3 = a.w;
    x4 = b.x; x5 = b.y; x6 = b.z; x7 = b.w;
}

inline void load_x8_split32(const device float* xm_chunk, uint lane,
                            thread float& x0, thread float& x1, thread float& x2, thread float& x3,
                            thread float& x4, thread float& x5, thread float& x6, thread float& x7) {
    uint base = (lane >> 2) * 32u + (lane & 3u) * 4u;
    float4 a = *(const device float4*)(xm_chunk + base);
    float4 b = *(const device float4*)(xm_chunk + base + 16u);
    x0 = a.x; x1 = a.y; x2 = a.z; x3 = a.w;
    x4 = b.x; x5 = b.y; x6 = b.z; x7 = b.w;
}

inline void load_x4_contig(const device float* xm_chunk, uint lane,
                           thread float4& xv0, thread float4& xv1) {
    const device float4* xp = (const device float4*)(xm_chunk + lane * 8u);
    xv0 = xp[0];
    xv1 = xp[1];
}

inline void load_x4_split32(const device float* xm_chunk, uint lane,
                            thread float4& xv0, thread float4& xv1) {
    uint base = (lane >> 2) * 32u + (lane & 3u) * 4u;
    xv0 = *(const device float4*)(xm_chunk + base);
    xv1 = *(const device float4*)(xm_chunk + base + 16u);
}

// ---------------- Vectorized factored-scale dot8_* helpers (K % 256 == 0) ----------------

inline float dot8_f32(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    const device float4* p = (const device float4*)blk + lane * 2u;
    return dot(p[0], xv0) + dot(p[1], xv1);
}

inline float dot8_f16(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    const device half4* p = (const device half4*)blk + lane * 2u;
    return dot(float4(p[0]), xv0) + dot(float4(p[1]), xv1);
}

inline float dot8_bf16(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    const device ushort4* p = (const device ushort4*)blk + lane * 2u;
    return dot(as_type<float4>(uint4(p[0]) << 16), xv0) + dot(as_type<float4>(uint4(p[1]) << 16), xv1);
}

inline float dot8_q8_0(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 8u;
    const device uint8_t* b = blk + ib * BS_Q8_0;
    float d = load_f16_a2(b);
    ushort4 qw = load_u16x4_a2(b + 2u + l0);
    char4 q0 = as_type<char4>(qw.xy);
    char4 q1 = as_type<char4>(qw.zw);
    return d * (dot(float4(q0), xv0) + dot(float4(q1), xv1));
}

inline float dot8_iq4_nl(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 4u;
    const device uint8_t* b = blk + ib * BS_IQ4_NL;
    float d = load_f16_a2(b);
    uchar4 qv = load_u8x4(b + 2u + l0);
    float4 w0 = float4(kvalues_iq4nl_f[qv.x & 0xFu], kvalues_iq4nl_f[qv.y & 0xFu],
                       kvalues_iq4nl_f[qv.z & 0xFu], kvalues_iq4nl_f[qv.w & 0xFu]);
    float4 w1 = float4(kvalues_iq4nl_f[qv.x >> 4],   kvalues_iq4nl_f[qv.y >> 4],
                       kvalues_iq4nl_f[qv.z >> 4],   kvalues_iq4nl_f[qv.w >> 4]);
    return d * (dot(w0, xv0) + dot(w1, xv1));
}

inline float dot8_iq4_xs(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    uint2 hdr = *(const device uint2*)blk;
    float d = float(as_type<half>(uint16_t(hdr.x)));
    uint32_t scales_h = hdr.x >> 16;
    uint32_t scales_l = hdr.y;
    const device uint8_t* qs = blk + 8;

    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 4u;
    int ls = int(((scales_l >> (4u * ib)) & 0xFu) | (((scales_h >> (2u * ib)) & 3u) << 4));
    float dl = d * float(ls - 32);
    uchar4 qv = *(const device uchar4*)(qs + ib * 16u + l0);
    float4 w0 = float4(kvalues_iq4nl_f[qv.x & 0xFu], kvalues_iq4nl_f[qv.y & 0xFu],
                       kvalues_iq4nl_f[qv.z & 0xFu], kvalues_iq4nl_f[qv.w & 0xFu]);
    float4 w1 = float4(kvalues_iq4nl_f[qv.x >> 4],   kvalues_iq4nl_f[qv.y >> 4],
                       kvalues_iq4nl_f[qv.z >> 4],   kvalues_iq4nl_f[qv.w >> 4]);
    return dl * (dot(w0, xv0) + dot(w1, xv1));
}

inline float dot8_q4_k(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    uint4 hdr = *(const device uint4*)blk;
    half2 dm = as_type<half2>(hdr.x);

    uint jp = lane >> 3;
    uint sub = (lane >> 2) & 1u;
    uint l0 = (lane & 3u) * 8u;
    uint32_t sc, m;
    get_scale_min_k4_u32(jp * 2u + sub, hdr.y, hdr.z, hdr.w, sc, m);
    float dl = float(dm.x) * float(sc);
    float ml = float(dm.y) * float(m);

    uint2 qw = *(const device uint2*)(blk + 16u + jp * 32u + l0);
    uint shift = sub * 4u;
    float4 v0 = float4(as_type<uchar4>((qw.x >> shift) & 0x0F0F0F0Fu));
    float4 v1 = float4(as_type<uchar4>((qw.y >> shift) & 0x0F0F0F0Fu));
    return fma(dl, dot(v0, xv0) + dot(v1, xv1), -ml * sum_x);
}

inline float dot8_q5_k(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    uint4 hdr = *(const device uint4*)blk;
    half2 dm = as_type<half2>(hdr.x);

    uint jp = lane >> 3;
    uint sub = (lane >> 2) & 1u;
    uint l0 = (lane & 3u) * 8u;
    uint32_t sc, m;
    get_scale_min_k4_u32(jp * 2u + sub, hdr.y, hdr.z, hdr.w, sc, m);
    float dl = float(dm.x) * float(sc);
    float ml = float(dm.y) * float(m);
    uint h_bit = jp * 2u + sub;

    uint2 qw = *(const device uint2*)(blk + 48u + jp * 32u + l0);
    uint2 hw = *(const device uint2*)(blk + 16u + l0);
    uint shift = sub * 4u;
    uint32_t v0 = ((qw.x >> shift) & 0x0F0F0F0Fu) | (((hw.x >> h_bit) & 0x01010101u) << 4);
    uint32_t v1 = ((qw.y >> shift) & 0x0F0F0F0Fu) | (((hw.y >> h_bit) & 0x01010101u) << 4);
    return fma(dl, dot(float4(as_type<uchar4>(v0)), xv0) + dot(float4(as_type<uchar4>(v1)), xv1), -ml * sum_x);
}

inline float dot8_q6_k(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    float d = load_f16_a2(blk + 208u);
    uint n2 = lane >> 4;
    uint sub = (lane >> 2) & 3u;
    uint l0 = (lane & 3u) * 8u;
    uint is = l0 >> 4;

    const device uint8_t* ql = blk + n2 * 64u + ((sub & 1u) ? 32u : 0u) + l0;
    const device uint8_t* qh = blk + 128u + n2 * 32u + l0;
    const device int8_t*  sc = (const device int8_t*)(blk + 192u + n2 * 8u);
    float dl = d * float(sc[is + sub * 2u]);
    uint ql_shift = (sub >= 2u) ? 4u : 0u;
    uint qh_shift = sub * 2u;

    ushort4 qlw = load_u16x4_a2(ql);
    ushort4 qhw = load_u16x4_a2(qh);
    uint32_t ql0 = as_type<uint32_t>(qlw.xy);
    uint32_t ql1 = as_type<uint32_t>(qlw.zw);
    uint32_t qh0 = as_type<uint32_t>(qhw.xy);
    uint32_t qh1 = as_type<uint32_t>(qhw.zw);
    uint32_t v0 = ((ql0 >> ql_shift) & 0x0F0F0F0Fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4);
    uint32_t v1 = ((ql1 >> ql_shift) & 0x0F0F0F0Fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4);
    float4 w0 = float4(as_type<uchar4>(v0));
    float4 w1 = float4(as_type<uchar4>(v1));
    return fma(dl, dot(w0, xv0) + dot(w1, xv1), (-32.0f * dl) * sum_x);
}

inline float dot8_iq2_xxs(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    uint ib32 = lane >> 2;
    uint l = lane & 3u;

    ushort4 aux = load_u16x4_a2(blk + 2u + ib32 * 8u);
    uint32_t aux0 = uint32_t(aux.x) | (uint32_t(aux.y) << 16);
    uint32_t aux1 = uint32_t(aux.z) | (uint32_t(aux.w) << 16);
    float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    uint8_t gidx = uint8_t((aux0 >> (8u * l)) & 0xFFu);
    uint64_t g64 = iq2xxs_grid[gidx];
    uint8_t signs = ksigns_iq2xs[(aux1 >> (7u * l)) & 127u];

    float4 w0 = float4(as_type<uchar4>(uint32_t(g64)));
    float4 w1 = float4(as_type<uchar4>(uint32_t(g64 >> 32)));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
    return db * (dot(w0, xv0) + dot(w1, xv1));
}

inline float dot8_iq2_xs(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    const device uint8_t* scales = blk + 66;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;

    uint8_t scb = scales[ib32];
    uint8_t sc  = (l < 2u) ? (scb & 0xFu) : (scb >> 4);
    float db = d * (0.5f + float(sc)) * 0.25f;
    uint16_t qv = load_u16_a2(qs + (ib32 * 4u + l) * 2u);
    uint64_t g64 = iq2xs_grid[qv & 511u];
    uint8_t signs = ksigns_iq2xs[qv >> 9];

    float4 w0 = float4(as_type<uchar4>(uint32_t(g64)));
    float4 w1 = float4(as_type<uchar4>(uint32_t(g64 >> 32)));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
    return db * (dot(w0, xv0) + dot(w1, xv1));
}

inline float dot8_iq2_s(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    const device uint8_t* signs = blk + 2 + 32;
    const device uint8_t* qh = blk + 2 + 64;
    const device uint8_t* scales = blk + 2 + 72;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = scales[ib32];
    uint8_t sc  = (l < 2u) ? (scb & 0xFu) : (scb >> 4);
    float dl = d * (0.5f + float(sc)) * 0.25f;

    uint32_t gidx = uint32_t(qs[ib32 * 4u + l]) | ((uint32_t(qh[ib32]) << (8u - 2u * l)) & 0x300u);
    uint64_t g64 = iq2s_grid[gidx];
    uint8_t sign = signs[ib32 * 4u + l];

    float4 w0 = float4(as_type<uchar4>(uint32_t(g64)));
    float4 w1 = float4(as_type<uchar4>(uint32_t(g64 >> 32)));
    w0 = select(w0, -w0, bool4((sign & 1u) != 0u, (sign & 2u) != 0u, (sign & 4u) != 0u, (sign & 8u) != 0u));
    w1 = select(w1, -w1, bool4((sign & 16u) != 0u, (sign & 32u) != 0u, (sign & 64u) != 0u, (sign & 128u) != 0u));
    return dl * (dot(w0, xv0) + dot(w1, xv1));
}

inline float dot8_iq3_xxs(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    const device uint8_t* sas = qs + 64;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    ushort2 aux = load_u16x2_a2(sas + 4u * ib32);
    uint32_t aux32 = uint32_t(aux.x) | (uint32_t(aux.y) << 16);
    float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    uint32_t g1 = iq3xxs_grid[qp & 0xFFu];
    uint32_t g2 = iq3xxs_grid[qp >> 8];

    float4 w0 = float4(as_type<uchar4>(g1));
    float4 w1 = float4(as_type<uchar4>(g2));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
    return db * (dot(w0, xv0) + dot(w1, xv1));
}

inline float dot8_iq3_s(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    const device uint8_t* qh = blk + 2 + 64;
    const device uint8_t* signs_base = blk + 2 + 72;
    const device uint8_t* scales = blk + 2 + 104;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = scales[ib32 >> 1];
    uint8_t sc  = (ib32 & 1u) ? (scb >> 4) : (scb & 0xFu);
    float db = d * float(1u + 2u * sc);

    uint8_t qhv = qh[ib32];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    uint32_t gi1 = uint32_t(qp & 0xFFu) | ((uint32_t(qhv) << (8u - 2u * l)) & 256u);
    uint32_t gi2 = uint32_t(qp >> 8)    | ((uint32_t(qhv) << (7u - 2u * l)) & 256u);
    uint32_t g1 = iq3s_grid[gi1];
    uint32_t g2 = iq3s_grid[gi2];
    uint8_t signs = signs_base[ib32 * 4u + l];

    float4 w0 = float4(as_type<uchar4>(g1));
    float4 w1 = float4(as_type<uchar4>(g2));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
    return db * (dot(w0, xv0) + dot(w1, xv1));
}

inline float dot8_iq1_s(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    const device uint8_t* qh = blk + 2 + 32;

    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint16_t qhv = load_u16_a2(qh + ib * 2u);
    float dl = d * float(2u * ((qhv >> 12) & 7u) + 1u);
    float delta = (qhv & 0x8000u) ? -NUOMI_IQ1S_DELTA : NUOMI_IQ1S_DELTA;
    uint32_t gidx = uint32_t(qs[ib * 4u + l]) | (((uint32_t(qhv) >> (3u * l)) & 7u) << 8);
    uint64_t g64 = iq1s_grid[gidx];

    float4 w0 = float4(as_type<char4>(uint32_t(g64)));
    float4 w1 = float4(as_type<char4>(uint32_t(g64 >> 32)));
    return dl * (dot(w0, xv0) + dot(w1, xv1) + delta * sum_x);
}

inline float dot8_iq1_m(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x) {
    const device uint8_t* qs = blk;
    const device uint8_t* qh = blk + 32;
    ushort4 sc = load_u16x4_a2(blk + 48u);
    uint16_t d16 = uint16_t((sc.x >> 12) | ((sc.y >> 8) & 0x00F0u) | ((sc.z >> 4) & 0x0F00u) | (sc.w & 0xF000u));
    float d = fp16_bits_to_f32(d16);

    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint16_t sc_ib = (ib < 2) ? sc.x : ((ib < 4) ? sc.y : ((ib < 6) ? sc.z : sc.w));
    uint shift = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
    float dl = d * float(2u * ((sc_ib >> shift) & 7u) + 1u);

    uint8_t qhv = qh[ib * 2u + (l >> 1)];
    uint32_t gidx = uint32_t(qs[ib * 4u + l]) | ((uint32_t(qhv) << ((l & 1u) ? 4u : 8u)) & 0x700u);
    float delta = (qhv & ((l & 1u) ? 0x80u : 0x08u)) ? -NUOMI_IQ1S_DELTA : NUOMI_IQ1S_DELTA;
    uint64_t g64 = iq1s_grid[gidx];

    float4 w0 = float4(as_type<char4>(uint32_t(g64)));
    float4 w1 = float4(as_type<char4>(uint32_t(g64 >> 32)));
    return dl * (dot(w0, xv0) + dot(w1, xv1) + delta * sum_x);
}

inline float eval_unpack8(float4 w0, float4 w1, float sc, float nm,
                          float4 xv0, float4 xv1, float sx) {
    return fma(sc, dot(w0, xv0) + dot(w1, xv1), nm * sx);
}

inline void unpack8_f32(const device uint8_t* blk, uint lane,
                        thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    const device float4* p = (const device float4*)blk + lane * 2u;
    w0 = p[0]; w1 = p[1]; sc = 1.0f; nm = 0.0f;
}

inline void unpack8_f16(const device uint8_t* blk, uint lane,
                        thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    const device half4* p = (const device half4*)blk + lane * 2u;
    w0 = float4(p[0]); w1 = float4(p[1]); sc = 1.0f; nm = 0.0f;
}

inline void unpack8_bf16(const device uint8_t* blk, uint lane,
                         thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    const device ushort4* p = (const device ushort4*)blk + lane * 2u;
    w0 = as_type<float4>(uint4(p[0]) << 16);
    w1 = as_type<float4>(uint4(p[1]) << 16);
    sc = 1.0f; nm = 0.0f;
}

inline void unpack8_q8_0(const device uint8_t* blk, uint lane,
                         thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 8u;
    const device uint8_t* b = blk + ib * BS_Q8_0;
    sc = load_f16_a2(b);
    nm = 0.0f;
    ushort4 qw = load_u16x4_a2(b + 2u + l0);
    w0 = float4(as_type<char4>(qw.xy));
    w1 = float4(as_type<char4>(qw.zw));
}

inline void unpack8_iq4_nl(const device uint8_t* blk, uint lane,
                           thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 4u;
    const device uint8_t* b = blk + ib * BS_IQ4_NL;
    sc = load_f16_a2(b);
    nm = 0.0f;
    uchar4 qv = load_u8x4(b + 2u + l0);
    w0 = float4(kvalues_iq4nl_f[qv.x & 0xFu], kvalues_iq4nl_f[qv.y & 0xFu],
                kvalues_iq4nl_f[qv.z & 0xFu], kvalues_iq4nl_f[qv.w & 0xFu]);
    w1 = float4(kvalues_iq4nl_f[qv.x >> 4],   kvalues_iq4nl_f[qv.y >> 4],
                kvalues_iq4nl_f[qv.z >> 4],   kvalues_iq4nl_f[qv.w >> 4]);
}

inline void unpack8_iq4_xs(const device uint8_t* blk, uint lane,
                           thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    uint2 hdr = *(const device uint2*)blk;
    float d = float(as_type<half>(uint16_t(hdr.x)));
    uint32_t scales_h = hdr.x >> 16;
    uint32_t scales_l = hdr.y;
    const device uint8_t* qs = blk + 8;
    uint ib = lane >> 2;
    uint l0 = (lane & 3u) * 4u;
    int ls = int(((scales_l >> (4u * ib)) & 0xFu) | (((scales_h >> (2u * ib)) & 3u) << 4));
    sc = d * float(ls - 32);
    nm = 0.0f;
    uchar4 qv = *(const device uchar4*)(qs + ib * 16u + l0);
    w0 = float4(kvalues_iq4nl_f[qv.x & 0xFu], kvalues_iq4nl_f[qv.y & 0xFu],
                kvalues_iq4nl_f[qv.z & 0xFu], kvalues_iq4nl_f[qv.w & 0xFu]);
    w1 = float4(kvalues_iq4nl_f[qv.x >> 4],   kvalues_iq4nl_f[qv.y >> 4],
                kvalues_iq4nl_f[qv.z >> 4],   kvalues_iq4nl_f[qv.w >> 4]);
}

inline void unpack8_q4_k(const device uint8_t* blk, uint lane,
                         thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    uint4 hdr = *(const device uint4*)blk;
    half2 dm = as_type<half2>(hdr.x);
    uint jp = lane >> 3;
    uint sub = (lane >> 2) & 1u;
    uint l0 = (lane & 3u) * 8u;
    uint32_t sc_u, m_u;
    get_scale_min_k4_u32(jp * 2u + sub, hdr.y, hdr.z, hdr.w, sc_u, m_u);
    sc = float(dm.x) * float(sc_u);
    nm = -(float(dm.y) * float(m_u));
    uint2 qw = *(const device uint2*)(blk + 16u + jp * 32u + l0);
    uint shift = sub * 4u;
    w0 = float4(as_type<uchar4>((qw.x >> shift) & 0x0F0F0F0Fu));
    w1 = float4(as_type<uchar4>((qw.y >> shift) & 0x0F0F0F0Fu));
}

inline void unpack8_q5_k(const device uint8_t* blk, uint lane,
                         thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    uint4 hdr = *(const device uint4*)blk;
    half2 dm = as_type<half2>(hdr.x);
    uint jp = lane >> 3;
    uint sub = (lane >> 2) & 1u;
    uint l0 = (lane & 3u) * 8u;
    uint32_t sc_u, m_u;
    get_scale_min_k4_u32(jp * 2u + sub, hdr.y, hdr.z, hdr.w, sc_u, m_u);
    sc = float(dm.x) * float(sc_u);
    nm = -(float(dm.y) * float(m_u));
    uint h_bit = jp * 2u + sub;
    uint2 qw = *(const device uint2*)(blk + 48u + jp * 32u + l0);
    uint2 hw = *(const device uint2*)(blk + 16u + l0);
    uint shift = sub * 4u;
    w0 = float4(as_type<uchar4>(((qw.x >> shift) & 0x0F0F0F0Fu) | (((hw.x >> h_bit) & 0x01010101u) << 4)));
    w1 = float4(as_type<uchar4>(((qw.y >> shift) & 0x0F0F0F0Fu) | (((hw.y >> h_bit) & 0x01010101u) << 4)));
}

inline void unpack8_q6_k(const device uint8_t* blk, uint lane,
                         thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    float d = load_f16_a2(blk + 208u);
    uint n2 = lane >> 4;
    uint sub = (lane >> 2) & 3u;
    uint l0 = (lane & 3u) * 8u;
    uint is = l0 >> 4;
    const device uint8_t* ql = blk + n2 * 64u + ((sub & 1u) ? 32u : 0u) + l0;
    const device uint8_t* qh = blk + 128u + n2 * 32u + l0;
    const device int8_t*  sc_arr = (const device int8_t*)(blk + 192u + n2 * 8u);
    sc = d * float(sc_arr[is + sub * 2u]);
    nm = -32.0f * sc;
    uint ql_shift = (sub >= 2u) ? 4u : 0u;
    uint qh_shift = sub * 2u;
    ushort4 qlw = load_u16x4_a2(ql);
    ushort4 qhw = load_u16x4_a2(qh);
    uint32_t ql0 = as_type<uint32_t>(qlw.xy);
    uint32_t ql1 = as_type<uint32_t>(qlw.zw);
    uint32_t qh0 = as_type<uint32_t>(qhw.xy);
    uint32_t qh1 = as_type<uint32_t>(qhw.zw);
    w0 = float4(as_type<uchar4>(((ql0 >> ql_shift) & 0x0F0F0F0Fu) | (((qh0 >> qh_shift) & 0x03030303u) << 4)));
    w1 = float4(as_type<uchar4>(((ql1 >> ql_shift) & 0x0F0F0F0Fu) | (((qh1 >> qh_shift) & 0x03030303u) << 4)));
}

inline void unpack8_iq2_xxs(const device uint8_t* blk, uint lane,
                            thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    float d = load_f16_a2(blk);
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    ushort4 aux = load_u16x4_a2(blk + 2u + ib32 * 8u);
    uint32_t aux0 = uint32_t(aux.x) | (uint32_t(aux.y) << 16);
    uint32_t aux1 = uint32_t(aux.z) | (uint32_t(aux.w) << 16);
    sc = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    nm = 0.0f;
    uint64_t g64 = iq2xxs_grid[uint8_t((aux0 >> (8u * l)) & 0xFFu)];
    uint8_t signs = ksigns_iq2xs[(aux1 >> (7u * l)) & 127u];
    w0 = float4(as_type<uchar4>(uint32_t(g64)));
    w1 = float4(as_type<uchar4>(uint32_t(g64 >> 32)));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
}

inline void unpack8_iq2_xs(const device uint8_t* blk, uint lane,
                           thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    float d = load_f16_a2(blk);
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = (blk + 66)[ib32];
    sc = d * (0.5f + float((l < 2u) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
    nm = 0.0f;
    uint16_t qv = load_u16_a2(blk + 2 + (ib32 * 4u + l) * 2u);
    uint64_t g64 = iq2xs_grid[qv & 511u];
    uint8_t signs = ksigns_iq2xs[qv >> 9];
    w0 = float4(as_type<uchar4>(uint32_t(g64)));
    w1 = float4(as_type<uchar4>(uint32_t(g64 >> 32)));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
}

inline void unpack8_iq2_s(const device uint8_t* blk, uint lane,
                          thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    float d = load_f16_a2(blk);
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = (blk + 74)[ib32];
    sc = d * (0.5f + float((l < 2u) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
    nm = 0.0f;
    uint32_t gidx = uint32_t((blk + 2)[ib32 * 4u + l]) | ((uint32_t((blk + 66)[ib32]) << (8u - 2u * l)) & 0x300u);
    uint64_t g64 = iq2s_grid[gidx];
    uint8_t sign = (blk + 34)[ib32 * 4u + l];
    w0 = float4(as_type<uchar4>(uint32_t(g64)));
    w1 = float4(as_type<uchar4>(uint32_t(g64 >> 32)));
    w0 = select(w0, -w0, bool4((sign & 1u) != 0u, (sign & 2u) != 0u, (sign & 4u) != 0u, (sign & 8u) != 0u));
    w1 = select(w1, -w1, bool4((sign & 16u) != 0u, (sign & 32u) != 0u, (sign & 64u) != 0u, (sign & 128u) != 0u));
}

inline void unpack8_iq3_xxs(const device uint8_t* blk, uint lane,
                            thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    ushort2 aux = load_u16x2_a2(qs + 64 + 4u * ib32);
    uint32_t aux32 = uint32_t(aux.x) | (uint32_t(aux.y) << 16);
    sc = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    nm = 0.0f;
    uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    w0 = float4(as_type<uchar4>(iq3xxs_grid[qp & 0xFFu]));
    w1 = float4(as_type<uchar4>(iq3xxs_grid[qp >> 8]));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
}

inline void unpack8_iq3_s(const device uint8_t* blk, uint lane,
                          thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = (blk + 106)[ib32 >> 1];
    sc = d * float(1u + 2u * ((ib32 & 1u) ? (scb >> 4) : (scb & 0xFu)));
    nm = 0.0f;
    uint8_t qhv = (blk + 66)[ib32];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    uint32_t gi1 = uint32_t(qp & 0xFFu) | ((uint32_t(qhv) << (8u - 2u * l)) & 256u);
    uint32_t gi2 = uint32_t(qp >> 8)    | ((uint32_t(qhv) << (7u - 2u * l)) & 256u);
    uint8_t signs = (blk + 74)[ib32 * 4u + l];
    w0 = float4(as_type<uchar4>(iq3s_grid[gi1]));
    w1 = float4(as_type<uchar4>(iq3s_grid[gi2]));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
}

inline float dot8_iq3_xxs_tg(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x,
                              threadgroup const uint32_t* tg_grid) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    const device uint8_t* sas = qs + 64;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    ushort2 aux = load_u16x2_a2(sas + 4u * ib32);
    uint32_t aux32 = uint32_t(aux.x) | (uint32_t(aux.y) << 16);
    float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    uint32_t g1 = tg_grid[qp & 0xFFu];
    uint32_t g2 = tg_grid[qp >> 8];
    float4 w0 = float4(as_type<uchar4>(g1));
    float4 w1 = float4(as_type<uchar4>(g2));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
    return db * (dot(w0, xv0) + dot(w1, xv1));
}

inline void unpack8_iq3_xxs_tg(const device uint8_t* blk, uint lane,
                               thread float4& w0, thread float4& w1, thread float& sc, thread float& nm,
                               threadgroup const uint32_t* tg_grid) {
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    ushort2 aux = load_u16x2_a2(qs + 64 + 4u * ib32);
    uint32_t aux32 = uint32_t(aux.x) | (uint32_t(aux.y) << 16);
    sc = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    nm = 0.0f;
    uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    w0 = float4(as_type<uchar4>(tg_grid[qp & 0xFFu]));
    w1 = float4(as_type<uchar4>(tg_grid[qp >> 8]));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
}

inline float dot8_iq3_s_tg(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1, float sum_x,
                            threadgroup const uint32_t* tg_grid) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    const device uint8_t* qh = blk + 2 + 64;
    const device uint8_t* signs_base = blk + 2 + 72;
    const device uint8_t* scales = blk + 2 + 104;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = scales[ib32 >> 1];
    uint8_t sc  = (ib32 & 1u) ? (scb >> 4) : (scb & 0xFu);
    float db = d * float(1u + 2u * sc);
    uint8_t qhv = qh[ib32];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    uint32_t gi1 = uint32_t(qp & 0xFFu) | ((uint32_t(qhv) << (8u - 2u * l)) & 256u);
    uint32_t gi2 = uint32_t(qp >> 8)    | ((uint32_t(qhv) << (7u - 2u * l)) & 256u);
    uint32_t g1 = tg_grid[gi1];
    uint32_t g2 = tg_grid[gi2];
    uint8_t signs = signs_base[ib32 * 4u + l];
    float4 w0 = float4(as_type<uchar4>(g1));
    float4 w1 = float4(as_type<uchar4>(g2));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
    return db * (dot(w0, xv0) + dot(w1, xv1));
}

inline void unpack8_iq3_s_tg(const device uint8_t* blk, uint lane,
                             thread float4& w0, thread float4& w1, thread float& sc, thread float& nm,
                             threadgroup const uint32_t* tg_grid) {
    float d = load_f16_a2(blk);
    const device uint8_t* qs = blk + 2;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint8_t scb = (blk + 106)[ib32 >> 1];
    sc = d * float(1u + 2u * ((ib32 & 1u) ? (scb >> 4) : (scb & 0xFu)));
    nm = 0.0f;
    uint8_t qhv = (blk + 66)[ib32];
    uint16_t qp = load_u16_a2(qs + ib32 * 8u + 2u * l);
    uint32_t gi1 = uint32_t(qp & 0xFFu) | ((uint32_t(qhv) << (8u - 2u * l)) & 256u);
    uint32_t gi2 = uint32_t(qp >> 8)    | ((uint32_t(qhv) << (7u - 2u * l)) & 256u);
    uint8_t signs = (blk + 74)[ib32 * 4u + l];
    w0 = float4(as_type<uchar4>(tg_grid[gi1]));
    w1 = float4(as_type<uchar4>(tg_grid[gi2]));
    w0 = select(w0, -w0, bool4((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u, (signs & 8u) != 0u));
    w1 = select(w1, -w1, bool4((signs & 16u) != 0u, (signs & 32u) != 0u, (signs & 64u) != 0u, (signs & 128u) != 0u));
}

inline void unpack8_iq1_s(const device uint8_t* blk, uint lane,
                          thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    float d = load_f16_a2(blk);
    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint16_t qhv = load_u16_a2(blk + 34 + ib * 2u);
    sc = d * float(2u * ((qhv >> 12) & 7u) + 1u);
    float delta = (qhv & 0x8000u) ? -NUOMI_IQ1S_DELTA : NUOMI_IQ1S_DELTA;
    nm = sc * delta;
    uint32_t gidx = uint32_t((blk + 2)[ib * 4u + l]) | (((uint32_t(qhv) >> (3u * l)) & 7u) << 8);
    uint64_t g64 = iq1s_grid[gidx];
    w0 = float4(as_type<char4>(uint32_t(g64)));
    w1 = float4(as_type<char4>(uint32_t(g64 >> 32)));
}

inline void unpack8_iq1_m(const device uint8_t* blk, uint lane,
                          thread float4& w0, thread float4& w1, thread float& sc, thread float& nm) {
    ushort4 scs = load_u16x4_a2(blk + 48u);
    uint16_t d16 = uint16_t((scs.x >> 12) | ((scs.y >> 8) & 0x00F0u) | ((scs.z >> 4) & 0x0F00u) | (scs.w & 0xF000u));
    float d = fp16_bits_to_f32(d16);
    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint16_t sc_ib = (ib < 2) ? scs.x : ((ib < 4) ? scs.y : ((ib < 6) ? scs.z : scs.w));
    uint shift = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
    sc = d * float(2u * ((sc_ib >> shift) & 7u) + 1u);
    uint8_t qhv = (blk + 32)[ib * 2u + (l >> 1)];
    uint32_t gidx = uint32_t(blk[ib * 4u + l]) | ((uint32_t(qhv) << ((l & 1u) ? 4u : 8u)) & 0x700u);
    float delta = (qhv & ((l & 1u) ? 0x80u : 0x08u)) ? -NUOMI_IQ1S_DELTA : NUOMI_IQ1S_DELTA;
    nm = sc * delta;
    uint64_t g64 = iq1s_grid[gidx];
    w0 = float4(as_type<char4>(uint32_t(g64)));
    w1 = float4(as_type<char4>(uint32_t(g64 >> 32)));
}

// ---------------- Macro generating dequant_f16, gemv, gemv1 (1r/2r/4r/sk4), gemv_m (2r/4r/sk4), fused HC/SwiGLU, and MoE kernels for all 16 formats ----------------
// Super-chunk = 256 elements; STEP_BYTES = bytes per 256 elements in the format.

#define TG_SETUP_NONE(TG_THREADS)
#define TG_SETUP_IQ3_S(TG_THREADS)                                                        \
    threadgroup uint32_t tg_grid[512];                                                    \
    {                                                                                     \
        uint _tid = sgid * 32u + lane;                                                    \
        for (uint _i = _tid; _i < 512u; _i += (TG_THREADS)) tg_grid[_i] = iq3s_grid[_i];  \
    }                                                                                     \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define TG_SETUP_IQ3_XXS(TG_THREADS)                                                      \
    threadgroup uint32_t tg_grid[256];                                                    \
    {                                                                                     \
        uint _tid = sgid * 32u + lane;                                                    \
        for (uint _i = _tid; _i < 256u; _i += (TG_THREADS)) tg_grid[_i] = iq3xxs_grid[_i];\
    }                                                                                     \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define DOT8_IQ3_S_TG(blk, lane, x0, x1, sx)          dot8_iq3_s_tg(blk, lane, x0, x1, sx, tg_grid)
#define UNPACK8_IQ3_S_TG(blk, lane, w0, w1, sc, nm)   unpack8_iq3_s_tg(blk, lane, w0, w1, sc, nm, tg_grid)
#define DOT8_IQ3_XXS_TG(blk, lane, x0, x1, sx)        dot8_iq3_xxs_tg(blk, lane, x0, x1, sx, tg_grid)
#define UNPACK8_IQ3_XXS_TG(blk, lane, w0, w1, sc, nm) unpack8_iq3_xxs_tg(blk, lane, w0, w1, sc, nm, tg_grid)

#define DEFINE_QUANT_KERNELS(NAME, STEP_BYTES, DECODE_FN, DOT8_FN, UNPACK8_FN, LOAD_X_FN, LOAD_X4_FN, TG_SETUP) \
kernel void dequant_##NAME##_f16(                                                                      \
    const device uint8_t* W [[buffer(0)]],                                                             \
    device half* dst        [[buffer(1)]],                                                             \
    constant GemvParams& p  [[buffer(2)]],                                                             \
    uint2 tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    uint row = tgid.y;                                                                                 \
    uint chunk = tgid.x * 4u + sgid;                                                                   \
    uint k0 = chunk * 256u;                                                                            \
    if (row >= p.N || k0 >= p.K) return;                                                               \
    uint row_bytes = (p.K * (STEP_BYTES)) / 256u;                                                      \
    const device uint8_t* blk = W + size_t(row) * size_t(row_bytes) + size_t(chunk) * (STEP_BYTES);    \
    float w[8]; uint idx[8];                                                                           \
    DECODE_FN(blk, lane, p.K - k0, w, idx);                                                            \
    device half* out_row = dst + size_t(row) * size_t(p.K) + k0;                                       \
    uint rem = p.K - k0;                                                                               \
    for (uint j = 0; j < 8; ++j) {                                                                     \
        if (idx[j] < rem) out_row[idx[j]] = half(w[j]);                                                \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv_##NAME(                                                                               \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    uint row = tgid * 4u + sgid;                                                                       \
    if (row >= p.N) return;                                                                            \
    uint row_bytes = (p.K * (STEP_BYTES)) / 256u;                                                      \
    const device uint8_t* w_row = W + size_t(row) * size_t(row_bytes);                                 \
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};                                                           \
    uint M = min(p.M, 8u);                                                                             \
    if ((p.K & 255u) == 0u) {                                                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            const device uint8_t* blk = w_row + size_t(k0 >> 8) * (STEP_BYTES);                        \
            float w[8]; uint idx[8];                                                                   \
            DECODE_FN(blk, lane, 256u, w, idx);                                                        \
            float4 wv0 = float4(w[0], w[1], w[2], w[3]);                                               \
            float4 wv1 = float4(w[4], w[5], w[6], w[7]);                                               \
            for (uint m = 0; m < M; ++m) {                                                             \
                float4 xv0, xv1;                                                                       \
                LOAD_X4_FN(X + size_t(m) * size_t(p.K) + k0, lane, xv0, xv1);                          \
                acc[m] += dot(wv0, xv0) + dot(wv1, xv1);                                               \
            }                                                                                          \
        }                                                                                              \
    } else {                                                                                           \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            const device uint8_t* blk = w_row + size_t(k0 >> 8) * (STEP_BYTES);                        \
            float w[8]; uint idx[8];                                                                   \
            DECODE_FN(blk, lane, p.K - k0, w, idx);                                                    \
            for (uint m = 0; m < M; ++m) {                                                             \
                const device float* xm = X + size_t(m) * size_t(p.K) + k0;                             \
                float s = 0.0f;                                                                        \
                for (uint j = 0; j < 8; ++j) {                                                         \
                    if (k0 + idx[j] < p.K) s = fma(w[j], xm[idx[j]], s);                               \
                }                                                                                      \
                acc[m] += s;                                                                           \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
    for (uint m = 0; m < M; ++m) {                                                                     \
        float sum = simd_sum(acc[m]);                                                                  \
        if (lane == 0) Y[size_t(m) * size_t(p.N) + row] = sum;                                         \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv1_##NAME(                                                                              \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row = tgid * 4u + sgid;                                                                       \
    if (row >= p.N) return;                                                                            \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w_row = W + size_t(row) * row_bytes;                                         \
    float acc = 0.0f;                                                                                  \
    if ((p.K & 255u) == 0u) {                                                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 xv0, xv1;                                                                           \
            LOAD_X4_FN(X + k0, lane, xv0, xv1);                                                        \
            acc += DOT8_FN(w_row + size_t(k0 >> 8) * (STEP_BYTES), lane, xv0, xv1, sum_x8(xv0, xv1)); \
        }                                                                                              \
    } else {                                                                                           \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            const device uint8_t* blk = w_row + size_t(k0 >> 8) * (STEP_BYTES);                        \
            float w[8]; uint idx[8];                                                                   \
            DECODE_FN(blk, lane, p.K - k0, w, idx);                                                    \
            const device float* xm = X + k0;                                                           \
            for (uint j = 0; j < 8; ++j) {                                                             \
                if (k0 + idx[j] < p.K) acc = fma(w[j], xm[idx[j]], acc);                               \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
    float sum = simd_sum(acc);                                                                         \
    if (lane == 0) Y[row] = sum;                                                                       \
}                                                                                                      \
                                                                                                       \
kernel void gemv1_##NAME##_2r(                                                                         \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid * 8u + sgid * 2u;                                                                 \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0 = W + size_t(row0) * row_bytes;                                           \
    const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                           \
    float acc0 = 0.0f, acc1 = 0.0f;                                                                    \
    for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                          \
        float4 xv0, xv1;                                                                               \
        LOAD_X4_FN(X + k0, lane, xv0, xv1);                                                            \
        float sx = sum_x8(xv0, xv1);                                                                   \
        size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                                  \
        acc0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                                \
        acc1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                                \
    }                                                                                                  \
    float s0 = simd_sum(acc0);                                                                         \
    float s1 = simd_sum(acc1);                                                                         \
    if (lane == 0) {                                                                                   \
        Y[row0] = s0;                                                                                  \
        if (has1) Y[row0 + 1u] = s1;                                                                   \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv1_##NAME##_4r(                                                                         \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid * 16u + sgid * 4u;                                                                \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    bool has2 = (row0 + 2u) < p.N;                                                                     \
    bool has3 = (row0 + 3u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0 = W + size_t(row0) * row_bytes;                                           \
    const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                           \
    const device uint8_t* w2 = has2 ? (w1 + row_bytes) : w0;                                           \
    const device uint8_t* w3 = has3 ? (w2 + row_bytes) : w0;                                           \
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;                                          \
    for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                          \
        float4 xv0, xv1;                                                                               \
        LOAD_X4_FN(X + k0, lane, xv0, xv1);                                                            \
        float sx = sum_x8(xv0, xv1);                                                                   \
        size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                                  \
        acc0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                                \
        acc1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                                \
        acc2 += DOT8_FN(w2 + boff, lane, xv0, xv1, sx);                                                \
        acc3 += DOT8_FN(w3 + boff, lane, xv0, xv1, sx);                                                \
    }                                                                                                  \
    float s0 = simd_sum(acc0);                                                                         \
    float s1 = simd_sum(acc1);                                                                         \
    float s2 = simd_sum(acc2);                                                                         \
    float s3 = simd_sum(acc3);                                                                         \
    if (lane == 0) {                                                                                   \
        Y[row0] = s0;                                                                                  \
        if (has1) Y[row0 + 1u] = s1;                                                                   \
        if (has2) Y[row0 + 2u] = s2;                                                                   \
        if (has3) Y[row0 + 3u] = s3;                                                                   \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv1_##NAME##_sk4(                                                                        \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    uint row0 = tgid * 2u;                                                                             \
    if (row0 >= p.N) return;                                                                           \
    TG_SETUP(128u)                                                                                     \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0 = W + size_t(row0) * row_bytes;                                           \
    const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                           \
    float acc0 = 0.0f, acc1 = 0.0f;                                                                    \
    if (has1) {                                                                                        \
        for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                           \
            float4 xv0, xv1;                                                                           \
            LOAD_X4_FN(X + k0, lane, xv0, xv1);                                                        \
            float sx = sum_x8(xv0, xv1);                                                               \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            acc0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                            \
            acc1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                            \
        }                                                                                              \
    } else {                                                                                           \
        for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                           \
            float4 xv0, xv1;                                                                           \
            LOAD_X4_FN(X + k0, lane, xv0, xv1);                                                        \
            acc0 += DOT8_FN(w0 + size_t(k0 >> 8) * (STEP_BYTES), lane, xv0, xv1, sum_x8(xv0, xv1));   \
        }                                                                                              \
    }                                                                                                  \
    threadgroup float sg_s[4][2];                                                                      \
    float s0 = simd_sum(acc0);                                                                         \
    float s1 = has1 ? simd_sum(acc1) : 0.0f;                                                           \
    if (lane == 0) { sg_s[sgid][0] = s0; sg_s[sgid][1] = s1; }                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    if (sgid == 0 && lane == 0) {                                                                      \
        Y[row0] = (sg_s[0][0] + sg_s[1][0]) + (sg_s[2][0] + sg_s[3][0]);                               \
        if (has1) Y[row0 + 1u] = (sg_s[0][1] + sg_s[1][1]) + (sg_s[2][1] + sg_s[3][1]);                \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv_m_##NAME##_2r(                                                                        \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid * 8u + sgid * 2u;                                                                 \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0p = W + size_t(row0) * row_bytes;                                          \
    const device uint8_t* w1p = has1 ? (w0p + row_bytes) : w0p;                                        \
    const uint M = min(p.M, 4u);                                                                       \
    if (M == 2u) {                                                                                     \
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11;                                                                 \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0p + boff, lane, ww0, ww1, sc, nm);                                            \
            a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            UNPACK8_FN(w1p + boff, lane, ww0, ww1, sc, nm);                                            \
            a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
        }                                                                                              \
        float s00 = simd_sum(a00), s01 = simd_sum(a01), s10 = simd_sum(a10), s11 = simd_sum(a11);      \
        if (lane == 0) {                                                                               \
            Y[row0] = s00; Y[size_t(p.N) + row0] = s01;                                                \
            if (has1) { Y[row0 + 1u] = s10; Y[size_t(p.N) + row0 + 1u] = s11; }                        \
        }                                                                                              \
    } else if (M == 3u) {                                                                              \
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;                                                      \
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;                                                      \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11, x20, x21;                                                       \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                             \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);              \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0p + boff, lane, ww0, ww1, sc, nm);                                            \
            a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            UNPACK8_FN(w1p + boff, lane, ww0, ww1, sc, nm);                                            \
            a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
        }                                                                                              \
        float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02);                           \
        float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12);                           \
        if (lane == 0) {                                                                               \
            Y[row0] = s00; Y[size_t(p.N) + row0] = s01; Y[size_t(2u) * size_t(p.N) + row0] = s02;      \
            if (has1) {                                                                                \
                Y[row0 + 1u] = s10; Y[size_t(p.N) + row0 + 1u] = s11;                                  \
                Y[size_t(2u) * size_t(p.N) + row0 + 1u] = s12;                                         \
            }                                                                                          \
        }                                                                                              \
    } else if (M == 4u) {                                                                              \
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;                                          \
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11, x20, x21, x30, x31;                                             \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                             \
            LOAD_X4_FN(X + size_t(3u) * size_t(p.K) + k0, lane, x30, x31);                             \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0p + boff, lane, ww0, ww1, sc, nm);                                            \
            a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
            UNPACK8_FN(w1p + boff, lane, ww0, ww1, sc, nm);                                            \
            a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
        }                                                                                              \
        float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02), s03 = simd_sum(a03);      \
        float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12), s13 = simd_sum(a13);      \
        if (lane == 0) {                                                                               \
            Y[row0] = s00; Y[size_t(p.N) + row0] = s01;                                                \
            Y[size_t(2u) * size_t(p.N) + row0] = s02; Y[size_t(3u) * size_t(p.N) + row0] = s03;        \
            if (has1) {                                                                                \
                Y[row0 + 1u] = s10; Y[size_t(p.N) + row0 + 1u] = s11;                                  \
                Y[size_t(2u) * size_t(p.N) + row0 + 1u] = s12;                                         \
                Y[size_t(3u) * size_t(p.N) + row0 + 1u] = s13;                                         \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv_m_##NAME##_4r(                                                                        \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid * 16u + sgid * 4u;                                                                \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    bool has2 = (row0 + 2u) < p.N;                                                                     \
    bool has3 = (row0 + 3u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0p = W + size_t(row0) * row_bytes;                                          \
    const device uint8_t* w1p = has1 ? (w0p + row_bytes) : w0p;                                        \
    const device uint8_t* w2p = has2 ? (w1p + row_bytes) : w0p;                                        \
    const device uint8_t* w3p = has3 ? (w2p + row_bytes) : w0p;                                        \
    const uint M = min(p.M, 4u);                                                                       \
    if (M == 2u) {                                                                                     \
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;                                          \
        float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11;                                                                 \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0p + boff, lane, ww0, ww1, sc, nm);                                            \
            a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            UNPACK8_FN(w1p + boff, lane, ww0, ww1, sc, nm);                                            \
            a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            UNPACK8_FN(w2p + boff, lane, ww0, ww1, sc, nm);                                            \
            a20 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a21 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            UNPACK8_FN(w3p + boff, lane, ww0, ww1, sc, nm);                                            \
            a30 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a31 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
        }                                                                                              \
        float s00 = simd_sum(a00), s01 = simd_sum(a01), s10 = simd_sum(a10), s11 = simd_sum(a11);      \
        float s20 = simd_sum(a20), s21 = simd_sum(a21), s30 = simd_sum(a30), s31 = simd_sum(a31);      \
        if (lane == 0) {                                                                               \
            Y[row0] = s00; Y[size_t(p.N) + row0] = s01;                                                \
            if (has1) { Y[row0 + 1u] = s10; Y[size_t(p.N) + row0 + 1u] = s11; }                        \
            if (has2) { Y[row0 + 2u] = s20; Y[size_t(p.N) + row0 + 2u] = s21; }                        \
            if (has3) { Y[row0 + 3u] = s30; Y[size_t(p.N) + row0 + 3u] = s31; }                        \
        }                                                                                              \
    } else if (M == 3u) {                                                                              \
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;                                                      \
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;                                                      \
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;                                                      \
        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f;                                                      \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11, x20, x21;                                                       \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                             \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);              \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0p + boff, lane, ww0, ww1, sc, nm);                                            \
            a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            UNPACK8_FN(w1p + boff, lane, ww0, ww1, sc, nm);                                            \
            a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            UNPACK8_FN(w2p + boff, lane, ww0, ww1, sc, nm);                                            \
            a20 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a21 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a22 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            UNPACK8_FN(w3p + boff, lane, ww0, ww1, sc, nm);                                            \
            a30 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a31 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a32 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
        }                                                                                              \
        float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02);                           \
        float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12);                           \
        float s20 = simd_sum(a20), s21 = simd_sum(a21), s22 = simd_sum(a22);                           \
        float s30 = simd_sum(a30), s31 = simd_sum(a31), s32 = simd_sum(a32);                           \
        if (lane == 0) {                                                                               \
            Y[row0] = s00; Y[size_t(p.N) + row0] = s01; Y[size_t(2u) * size_t(p.N) + row0] = s02;      \
            if (has1) { Y[row0 + 1u] = s10; Y[size_t(p.N) + row0 + 1u] = s11; Y[size_t(2u) * size_t(p.N) + row0 + 1u] = s12; } \
            if (has2) { Y[row0 + 2u] = s20; Y[size_t(p.N) + row0 + 2u] = s21; Y[size_t(2u) * size_t(p.N) + row0 + 2u] = s22; } \
            if (has3) { Y[row0 + 3u] = s30; Y[size_t(p.N) + row0 + 3u] = s31; Y[size_t(2u) * size_t(p.N) + row0 + 3u] = s32; } \
        }                                                                                              \
    } else if (M == 4u) {                                                                              \
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;                                          \
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;                                          \
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;                                          \
        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11, x20, x21, x30, x31;                                             \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                             \
            LOAD_X4_FN(X + size_t(3u) * size_t(p.K) + k0, lane, x30, x31);                             \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0p + boff, lane, ww0, ww1, sc, nm);                                            \
            a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
            UNPACK8_FN(w1p + boff, lane, ww0, ww1, sc, nm);                                            \
            a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
            UNPACK8_FN(w2p + boff, lane, ww0, ww1, sc, nm);                                            \
            a20 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a21 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a22 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a23 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
            UNPACK8_FN(w3p + boff, lane, ww0, ww1, sc, nm);                                            \
            a30 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a31 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a32 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a33 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
        }                                                                                              \
        float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02), s03 = simd_sum(a03);      \
        float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12), s13 = simd_sum(a13);      \
        float s20 = simd_sum(a20), s21 = simd_sum(a21), s22 = simd_sum(a22), s23 = simd_sum(a23);      \
        float s30 = simd_sum(a30), s31 = simd_sum(a31), s32 = simd_sum(a32), s33 = simd_sum(a33);      \
        if (lane == 0) {                                                                               \
            Y[row0] = s00; Y[size_t(p.N) + row0] = s01; Y[size_t(2u) * size_t(p.N) + row0] = s02; Y[size_t(3u) * size_t(p.N) + row0] = s03; \
            if (has1) { Y[row0 + 1u] = s10; Y[size_t(p.N) + row0 + 1u] = s11; Y[size_t(2u) * size_t(p.N) + row0 + 1u] = s12; Y[size_t(3u) * size_t(p.N) + row0 + 1u] = s13; } \
            if (has2) { Y[row0 + 2u] = s20; Y[size_t(p.N) + row0 + 2u] = s21; Y[size_t(2u) * size_t(p.N) + row0 + 2u] = s22; Y[size_t(3u) * size_t(p.N) + row0 + 2u] = s23; } \
            if (has3) { Y[row0 + 3u] = s30; Y[size_t(p.N) + row0 + 3u] = s31; Y[size_t(2u) * size_t(p.N) + row0 + 3u] = s32; Y[size_t(3u) * size_t(p.N) + row0 + 3u] = s33; } \
        }                                                                                              \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv_m_##NAME##_sk4(                                                                       \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    uint row0 = tgid * 2u;                                                                             \
    if (row0 >= p.N) return;                                                                           \
    TG_SETUP(128u)                                                                                     \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0 = W + size_t(row0) * row_bytes;                                           \
    const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                           \
    const uint M = min(p.M, 4u);                                                                       \
    threadgroup float sg_s[4][8];                                                                      \
    if (has1) {                                                                                        \
        if (M == 2u) {                                                                                 \
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;                                      \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                       \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 x00, x01, x10, x11;                                                             \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                  \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                         \
                a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                         \
                a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
            }                                                                                          \
            float s00 = simd_sum(a00), s01 = simd_sum(a01), s10 = simd_sum(a10), s11 = simd_sum(a11);  \
            if (lane == 0) { sg_s[sgid][0] = s00; sg_s[sgid][1] = s01; sg_s[sgid][4] = s10; sg_s[sgid][5] = s11; } \
        } else if (M == 3u) {                                                                          \
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;              \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                       \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 x00, x01, x10, x11, x20, x21;                                                   \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                         \
                float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);          \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                         \
                a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
                UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                         \
                a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
            }                                                                                          \
            float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02);                       \
            float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12);                       \
            if (lane == 0) {                                                                           \
                sg_s[sgid][0] = s00; sg_s[sgid][1] = s01; sg_s[sgid][2] = s02;                         \
                sg_s[sgid][4] = s10; sg_s[sgid][5] = s11; sg_s[sgid][6] = s12;                         \
            }                                                                                          \
        } else if (M == 4u) {                                                                          \
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;                                      \
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;                                      \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                       \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 x00, x01, x10, x11, x20, x21, x30, x31;                                         \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                         \
                LOAD_X4_FN(X + size_t(3u) * size_t(p.K) + k0, lane, x30, x31);                         \
                float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                  \
                float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                  \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                         \
                a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
                a03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                  \
                UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                         \
                a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
                a13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                  \
            }                                                                                          \
            float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02), s03 = simd_sum(a03);  \
            float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12), s13 = simd_sum(a13);  \
            if (lane == 0) {                                                                           \
                sg_s[sgid][0] = s00; sg_s[sgid][1] = s01; sg_s[sgid][2] = s02; sg_s[sgid][3] = s03;    \
                sg_s[sgid][4] = s10; sg_s[sgid][5] = s11; sg_s[sgid][6] = s12; sg_s[sgid][7] = s13;    \
            }                                                                                          \
        }                                                                                              \
    } else {                                                                                           \
        if (M == 2u) {                                                                                 \
            float a0 = 0.0f, a1 = 0.0f;                                                                \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                       \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + size_t(k0 >> 8) * (STEP_BYTES), lane, ww0, ww1, sc, nm);               \
                float4 x00, x01, x10, x11;                                                             \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                a0 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sum_x8(x00, x01));                      \
                a1 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sum_x8(x10, x11));                      \
            }                                                                                          \
            float s0 = simd_sum(a0), s1 = simd_sum(a1);                                                \
            if (lane == 0) { sg_s[sgid][0] = s0; sg_s[sgid][1] = s1; }                                 \
        } else if (M == 3u) {                                                                          \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;                                                     \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                       \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + size_t(k0 >> 8) * (STEP_BYTES), lane, ww0, ww1, sc, nm);               \
                float4 x00, x01, x10, x11, x20, x21;                                                   \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                         \
                a0 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sum_x8(x00, x01));                      \
                a1 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sum_x8(x10, x11));                      \
                a2 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sum_x8(x20, x21));                      \
            }                                                                                          \
            float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2);                             \
            if (lane == 0) { sg_s[sgid][0] = s0; sg_s[sgid][1] = s1; sg_s[sgid][2] = s2; }             \
        } else if (M == 4u) {                                                                          \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                          \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += 1024u) {                                       \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + size_t(k0 >> 8) * (STEP_BYTES), lane, ww0, ww1, sc, nm);               \
                float4 x00, x01, x10, x11, x20, x21, x30, x31;                                         \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                         \
                LOAD_X4_FN(X + size_t(3u) * size_t(p.K) + k0, lane, x30, x31);                         \
                a0 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sum_x8(x00, x01));                      \
                a1 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sum_x8(x10, x11));                      \
                a2 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sum_x8(x20, x21));                      \
                a3 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sum_x8(x30, x31));                      \
            }                                                                                          \
            float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);          \
            if (lane == 0) { sg_s[sgid][0] = s0; sg_s[sgid][1] = s1; sg_s[sgid][2] = s2; sg_s[sgid][3] = s3; } \
        }                                                                                              \
    }                                                                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    if (sgid == 0 && lane < M) {                                                                       \
        Y[size_t(lane) * size_t(p.N) + row0] = (sg_s[0][lane] + sg_s[1][lane]) + (sg_s[2][lane] + sg_s[3][lane]); \
        if (has1) Y[size_t(lane) * size_t(p.N) + row0 + 1u] = (sg_s[0][4u + lane] + sg_s[1][4u + lane]) + (sg_s[2][4u + lane] + sg_s[3][4u + lane]); \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv_m8_2r_##NAME(                                                                         \
    const device float* X   [[buffer(0)]],                                                             \
    const device uint8_t* W [[buffer(1)]],                                                             \
    device float* Y         [[buffer(2)]],                                                             \
    constant GemvParams& p  [[buffer(3)]],                                                             \
    uint  tgid              [[threadgroup_position_in_grid]],                                          \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane              [[thread_index_in_simdgroup]])                                             \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid * 8u + sgid * 2u;                                                                 \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0 = W + size_t(row0) * row_bytes;                                           \
    const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                           \
    const uint M = min(p.M, 8u);                                                                       \
    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};                                    \
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};                                    \
    if ((p.K & 255u) == 0u) {                                                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 xv0[8], xv1[8];                                                                     \
            _Pragma("unroll")                                                                          \
            for (uint m = 0; m < 8u; ++m) {                                                            \
                if (m < M) LOAD_X4_FN(X + size_t(m) * size_t(p.K) + k0, lane, xv0[m], xv1[m]);         \
            }                                                                                          \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                             \
            _Pragma("unroll")                                                                          \
            for (uint m = 0; m < 8u; ++m) {                                                            \
                if (m < M) a0[m] += eval_unpack8(ww0, ww1, sc, nm, xv0[m], xv1[m], sum_x8(xv0[m], xv1[m]));\
            }                                                                                          \
            if (has1) {                                                                                \
                UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                         \
                _Pragma("unroll")                                                                      \
                for (uint m = 0; m < 8u; ++m) {                                                        \
                    if (m < M) a1[m] += eval_unpack8(ww0, ww1, sc, nm, xv0[m], xv1[m], sum_x8(xv0[m], xv1[m]));\
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
    } else {                                                                                           \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float w[8]; uint idx[8];                                                                   \
            DECODE_FN(w0 + boff, lane, p.K - k0, w, idx);                                              \
            for (uint m = 0; m < M; ++m) {                                                             \
                const device float* xm = X + size_t(m) * size_t(p.K) + k0;                             \
                float s = 0.0f;                                                                        \
                for (uint j = 0; j < 8; ++j) {                                                         \
                    if (k0 + idx[j] < p.K) s = fma(w[j], xm[idx[j]], s);                               \
                }                                                                                      \
                a0[m] += s;                                                                            \
            }                                                                                          \
            if (has1) {                                                                                \
                DECODE_FN(w1 + boff, lane, p.K - k0, w, idx);                                          \
                for (uint m = 0; m < M; ++m) {                                                         \
                    const device float* xm = X + size_t(m) * size_t(p.K) + k0;                         \
                    float s = 0.0f;                                                                    \
                    for (uint j = 0; j < 8; ++j) {                                                     \
                        if (k0 + idx[j] < p.K) s = fma(w[j], xm[idx[j]], s);                           \
                    }                                                                                  \
                    a1[m] += s;                                                                        \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
    _Pragma("unroll")                                                                                  \
    for (uint m = 0; m < 8u; ++m) {                                                                    \
        if (m < M) {                                                                                   \
            float s0 = simd_sum(a0[m]);                                                                \
            float s1 = has1 ? simd_sum(a1[m]) : 0.0f;                                                  \
            if (lane == 0) {                                                                           \
                Y[size_t(m) * size_t(p.N) + row0] = s0;                                                \
                if (has1) Y[size_t(m) * size_t(p.N) + row0 + 1u] = s1;                                 \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void gemv_gate_up_swiglu_##NAME(                                                                \
    const device float* X       [[buffer(0)]],                                                         \
    const device uint8_t* W_gate[[buffer(1)]],                                                         \
    const device uint8_t* W_up  [[buffer(2)]],                                                         \
    device float* Y_act         [[buffer(3)]],                                                         \
    constant GemvParams& p      [[buffer(4)]],                                                         \
    uint2 tgid                  [[threadgroup_position_in_grid]],                                      \
    uint  sgid                  [[simdgroup_index_in_threadgroup]],                                    \
    uint  lane                  [[thread_index_in_simdgroup]])                                         \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid.x * 8u + sgid * 2u;                                                               \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* wg0 = W_gate + size_t(row0) * row_bytes;                                     \
    const device uint8_t* wu0 = W_up   + size_t(row0) * row_bytes;                                     \
    const device uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;                                        \
    const device uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;                                        \
    if (p.M == 2u) {                                                                                   \
        float ag00 = 0.0f, ag01 = 0.0f, au00 = 0.0f, au01 = 0.0f;                                      \
        float ag10 = 0.0f, ag11 = 0.0f, au10 = 0.0f, au11 = 0.0f;                                      \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11;                                                                 \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(wg0 + boff, lane, ww0, ww1, sc, nm);                                            \
            ag00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            UNPACK8_FN(wu0 + boff, lane, ww0, ww1, sc, nm);                                            \
            au00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            UNPACK8_FN(wg1 + boff, lane, ww0, ww1, sc, nm);                                            \
            ag10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            UNPACK8_FN(wu1 + boff, lane, ww0, ww1, sc, nm);                                            \
            au10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
        }                                                                                              \
        float sg00 = simd_sum(ag00), su00 = simd_sum(au00), sg01 = simd_sum(ag01), su01 = simd_sum(au01); \
        float sg10 = simd_sum(ag10), su10 = simd_sum(au10), sg11 = simd_sum(ag11), su11 = simd_sum(au11); \
        if (lane == 0) {                                                                               \
            Y_act[row0] = (sg00 / (1.0f + exp(-sg00))) * su00;                                         \
            Y_act[size_t(p.N) + row0] = (sg01 / (1.0f + exp(-sg01))) * su01;                           \
            if (has1) {                                                                                \
                Y_act[row0 + 1u] = (sg10 / (1.0f + exp(-sg10))) * su10;                                \
                Y_act[size_t(p.N) + row0 + 1u] = (sg11 / (1.0f + exp(-sg11))) * su11;                  \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    } else if (p.M == 3u) {                                                                            \
        float ag00 = 0.0f, ag01 = 0.0f, ag02 = 0.0f, au00 = 0.0f, au01 = 0.0f, au02 = 0.0f;            \
        float ag10 = 0.0f, ag11 = 0.0f, ag12 = 0.0f, au10 = 0.0f, au11 = 0.0f, au12 = 0.0f;            \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11, x20, x21;                                                       \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                             \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);              \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(wg0 + boff, lane, ww0, ww1, sc, nm);                                            \
            ag00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            UNPACK8_FN(wu0 + boff, lane, ww0, ww1, sc, nm);                                            \
            au00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            UNPACK8_FN(wg1 + boff, lane, ww0, ww1, sc, nm);                                            \
            ag10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            UNPACK8_FN(wu1 + boff, lane, ww0, ww1, sc, nm);                                            \
            au10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
        }                                                                                              \
        float sg00 = simd_sum(ag00), su00 = simd_sum(au00), sg01 = simd_sum(ag01), su01 = simd_sum(au01), sg02 = simd_sum(ag02), su02 = simd_sum(au02); \
        float sg10 = simd_sum(ag10), su10 = simd_sum(au10), sg11 = simd_sum(ag11), su11 = simd_sum(au11), sg12 = simd_sum(ag12), su12 = simd_sum(au12); \
        if (lane == 0) {                                                                               \
            Y_act[row0] = (sg00 / (1.0f + exp(-sg00))) * su00;                                         \
            Y_act[size_t(p.N) + row0] = (sg01 / (1.0f + exp(-sg01))) * su01;                           \
            Y_act[size_t(2u) * size_t(p.N) + row0] = (sg02 / (1.0f + exp(-sg02))) * su02;              \
            if (has1) {                                                                                \
                Y_act[row0 + 1u] = (sg10 / (1.0f + exp(-sg10))) * su10;                                \
                Y_act[size_t(p.N) + row0 + 1u] = (sg11 / (1.0f + exp(-sg11))) * su11;                  \
                Y_act[size_t(2u) * size_t(p.N) + row0 + 1u] = (sg12 / (1.0f + exp(-sg12))) * su12;     \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    } else if (p.M == 4u) {                                                                            \
        float ag00 = 0.0f, ag01 = 0.0f, ag02 = 0.0f, ag03 = 0.0f;                                      \
        float au00 = 0.0f, au01 = 0.0f, au02 = 0.0f, au03 = 0.0f;                                      \
        float ag10 = 0.0f, ag11 = 0.0f, ag12 = 0.0f, ag13 = 0.0f;                                      \
        float au10 = 0.0f, au11 = 0.0f, au12 = 0.0f, au13 = 0.0f;                                      \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 x00, x01, x10, x11, x20, x21, x30, x31;                                             \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                             \
            LOAD_X4_FN(X + size_t(3u) * size_t(p.K) + k0, lane, x30, x31);                             \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(wg0 + boff, lane, ww0, ww1, sc, nm);                                            \
            ag00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            ag03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
            UNPACK8_FN(wu0 + boff, lane, ww0, ww1, sc, nm);                                            \
            au00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            au03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
            UNPACK8_FN(wg1 + boff, lane, ww0, ww1, sc, nm);                                            \
            ag10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            ag13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
            UNPACK8_FN(wu1 + boff, lane, ww0, ww1, sc, nm);                                            \
            au10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            au13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
        }                                                                                              \
        float sg00 = simd_sum(ag00), su00 = simd_sum(au00), sg01 = simd_sum(ag01), su01 = simd_sum(au01); \
        float sg02 = simd_sum(ag02), su02 = simd_sum(au02), sg03 = simd_sum(ag03), su03 = simd_sum(au03); \
        float sg10 = simd_sum(ag10), su10 = simd_sum(au10), sg11 = simd_sum(ag11), su11 = simd_sum(au11); \
        float sg12 = simd_sum(ag12), su12 = simd_sum(au12), sg13 = simd_sum(ag13), su13 = simd_sum(au13); \
        if (lane == 0) {                                                                               \
            Y_act[row0] = (sg00 / (1.0f + exp(-sg00))) * su00;                                         \
            Y_act[size_t(p.N) + row0] = (sg01 / (1.0f + exp(-sg01))) * su01;                           \
            Y_act[size_t(2u) * size_t(p.N) + row0] = (sg02 / (1.0f + exp(-sg02))) * su02;              \
            Y_act[size_t(3u) * size_t(p.N) + row0] = (sg03 / (1.0f + exp(-sg03))) * su03;              \
            if (has1) {                                                                                \
                Y_act[row0 + 1u] = (sg10 / (1.0f + exp(-sg10))) * su10;                                \
                Y_act[size_t(p.N) + row0 + 1u] = (sg11 / (1.0f + exp(-sg11))) * su11;                  \
                Y_act[size_t(2u) * size_t(p.N) + row0 + 1u] = (sg12 / (1.0f + exp(-sg12))) * su12;     \
                Y_act[size_t(3u) * size_t(p.N) + row0 + 1u] = (sg13 / (1.0f + exp(-sg13))) * su13;     \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    uint m = tgid.y;                                                                 \
    if (m >= p.M) return;                                                                              \
    const device float* xm = X + size_t(m) * size_t(p.K);                                              \
    float acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;                                  \
    for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                          \
        float4 xv0, xv1;                                                                               \
        LOAD_X4_FN(xm + k0, lane, xv0, xv1);                                                           \
        float sx = sum_x8(xv0, xv1);                                                                   \
        size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                                  \
        acc_g0 += DOT8_FN(wg0 + boff, lane, xv0, xv1, sx);                                             \
        acc_u0 += DOT8_FN(wu0 + boff, lane, xv0, xv1, sx);                                             \
        acc_g1 += DOT8_FN(wg1 + boff, lane, xv0, xv1, sx);                                             \
        acc_u1 += DOT8_FN(wu1 + boff, lane, xv0, xv1, sx);                                             \
    }                                                                                                  \
    float sg0 = simd_sum(acc_g0), su0 = simd_sum(acc_u0);                                              \
    float sg1 = simd_sum(acc_g1), su1 = simd_sum(acc_u1);                                              \
    if (lane == 0) {                                                                                   \
        Y_act[size_t(m) * size_t(p.N) + row0] = (sg0 / (1.0f + exp(-sg0))) * su0;                      \
        if (has1) Y_act[size_t(m) * size_t(p.N) + row0 + 1u] = (sg1 / (1.0f + exp(-sg1))) * su1;       \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void hc_down_inject_silu_##NAME(                                                                \
    const device float* X      [[buffer(0)]],                                                          \
    const device uint8_t* W    [[buffer(1)]],                                                          \
    device float* lo_out       [[buffer(2)]],                                                          \
    device float* inject_out   [[buffer(3)]],                                                          \
    constant HCDownGemvParams& p [[buffer(4)]],                                                        \
    uint2 tgid                 [[threadgroup_position_in_grid]],                                       \
    uint  sgid                 [[simdgroup_index_in_threadgroup]],                                     \
    uint  nsg                  [[simdgroups_per_threadgroup]],                                         \
    uint  lane                 [[thread_index_in_simdgroup]])                                          \
{                                                                                                      \
    uint row0 = (p.tptg > 1u ? tgid.y : (p.tokx ? tgid.y : tgid.x)) * 2u;                             \
    uint n_tot = p.hc_lr + (p.has_inject ? p.hc : 0u);                                                 \
    if (row0 >= n_tot) return;                                                                         \
    TG_SETUP(nsg * 32u)                                                                                \
    bool has1 = (row0 + 1u) < n_tot;                                                                   \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    const device uint8_t* w0 = W + size_t(row0) * row_bytes;                                           \
    const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                           \
    if (p.tptg == 4u) {                                                                                \
        const uint qb = (p.tokx ? tgid.y : tgid.x) * 4u;                                           \
        threadgroup float sg_s[16][8];                                                                 \
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;                                          \
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;                                          \
        for (uint k0 = sgid * 256u; k0 < p.K; k0 += nsg * 256u) {                                      \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 x00, x01, x10, x11, x20, x21, x30, x31;                                             \
            LOAD_X4_FN(X + size_t(qb + 0u) * size_t(p.K) + k0, lane, x00, x01);                        \
            LOAD_X4_FN(X + size_t(qb + 1u) * size_t(p.K) + k0, lane, x10, x11);                        \
            LOAD_X4_FN(X + size_t(qb + 2u) * size_t(p.K) + k0, lane, x20, x21);                        \
            LOAD_X4_FN(X + size_t(qb + 3u) * size_t(p.K) + k0, lane, x30, x31);                        \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                      \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                             \
            a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
            UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                             \
            a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                      \
            a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                      \
            a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                      \
            a13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                      \
        }                                                                                              \
        float s00 = simd_sum(a00), s01 = simd_sum(a01);                                                \
        float s02 = simd_sum(a02), s03 = simd_sum(a03);                                                \
        float s10 = simd_sum(a10), s11 = simd_sum(a11);                                                \
        float s12 = simd_sum(a12), s13 = simd_sum(a13);                                                \
        if (lane == 0) {                                                                               \
            sg_s[sgid][0] = s00; sg_s[sgid][1] = s01; sg_s[sgid][2] = s02; sg_s[sgid][3] = s03;        \
            sg_s[sgid][4] = s10; sg_s[sgid][5] = s11; sg_s[sgid][6] = s12; sg_s[sgid][7] = s13;        \
        }                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        if (sgid == 0 && lane < 4u) {                                                                  \
            uint tok = qb + lane;                                                                      \
            float t0 = 0.0f, t1 = 0.0f;                                                                \
            for (uint u = 0; u < nsg; ++u) { t0 += sg_s[u][lane]; t1 += sg_s[u][4u + lane]; }          \
            float v0 = t0 / float(p.hc), v1 = t1 / float(p.hc);                                        \
            if (row0 < p.hc_lr) {                                                                      \
                lo_out[size_t(tok) * p.hc_lr + row0] = v0 / (1.0f + exp(-v0));                         \
            } else {                                                                                   \
                inject_out[size_t(tok) * p.hc + (row0 - p.hc_lr)] = v0;                                \
            }                                                                                          \
            if (has1) {                                                                                \
                uint row1 = row0 + 1u;                                                                 \
                if (row1 < p.hc_lr) {                                                                  \
                    lo_out[size_t(tok) * p.hc_lr + row1] = v1 / (1.0f + exp(-v1));                     \
                } else {                                                                               \
                    inject_out[size_t(tok) * p.hc + (row1 - p.hc_lr)] = v1;                            \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    if (p.M >= 2u && p.M <= 4u) {                                                                      \
        const uint M = p.M;                                                                            \
        threadgroup float sg_s[16][8];                                                                 \
        if (M == 2u) {                                                                                 \
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;                                      \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += nsg * 256u) {                                  \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 x00, x01, x10, x11;                                                             \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                  \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                         \
                a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                         \
                a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
            }                                                                                          \
            float s00 = simd_sum(a00), s01 = simd_sum(a01), s10 = simd_sum(a10), s11 = simd_sum(a11);  \
            if (lane == 0) { sg_s[sgid][0] = s00; sg_s[sgid][1] = s01; sg_s[sgid][4] = s10; sg_s[sgid][5] = s11; } \
        } else if (M == 3u) {                                                                          \
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;              \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += nsg * 256u) {                                  \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 x00, x01, x10, x11, x20, x21;                                                   \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                         \
                float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);          \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                         \
                a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
                UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                         \
                a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
            }                                                                                          \
            float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02);                       \
            float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12);                       \
            if (lane == 0) {                                                                           \
                sg_s[sgid][0] = s00; sg_s[sgid][1] = s01; sg_s[sgid][2] = s02;                         \
                sg_s[sgid][4] = s10; sg_s[sgid][5] = s11; sg_s[sgid][6] = s12;                         \
            }                                                                                          \
        } else {                                                                                       \
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;                                      \
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;                                      \
            for (uint k0 = sgid * 256u; k0 < p.K; k0 += nsg * 256u) {                                  \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 x00, x01, x10, x11, x20, x21, x30, x31;                                         \
                LOAD_X4_FN(X + k0, lane, x00, x01);                                                    \
                LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                      \
                LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                         \
                LOAD_X4_FN(X + size_t(3u) * size_t(p.K) + k0, lane, x30, x31);                         \
                float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                  \
                float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                  \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                         \
                a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
                a03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                  \
                UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                         \
                a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                  \
                a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                  \
                a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                  \
                a13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                  \
            }                                                                                          \
            float s00 = simd_sum(a00), s01 = simd_sum(a01), s02 = simd_sum(a02), s03 = simd_sum(a03);  \
            float s10 = simd_sum(a10), s11 = simd_sum(a11), s12 = simd_sum(a12), s13 = simd_sum(a13);  \
            if (lane == 0) {                                                                           \
                sg_s[sgid][0] = s00; sg_s[sgid][1] = s01; sg_s[sgid][2] = s02; sg_s[sgid][3] = s03;    \
                sg_s[sgid][4] = s10; sg_s[sgid][5] = s11; sg_s[sgid][6] = s12; sg_s[sgid][7] = s13;    \
            }                                                                                          \
        }                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        if (sgid == 0 && lane < M) {                                                                   \
            float tot0 = 0.0f, tot1 = 0.0f;                                                            \
            for (uint u = 0; u < nsg; ++u) { tot0 += sg_s[u][lane]; tot1 += sg_s[u][4u + lane]; }      \
            float val0 = tot0 / float(p.hc);                                                           \
            if (row0 < p.hc_lr) {                                                                      \
                lo_out[size_t(lane) * p.hc_lr + row0] = val0 / (1.0f + exp(-val0));                    \
            } else {                                                                                   \
                inject_out[size_t(lane) * p.hc + (row0 - p.hc_lr)] = val0;                             \
            }                                                                                          \
            if (has1) {                                                                                \
                uint row1 = row0 + 1u;                                                                 \
                float val1 = tot1 / float(p.hc);                                                       \
                if (row1 < p.hc_lr) {                                                                  \
                    lo_out[size_t(lane) * p.hc_lr + row1] = val1 / (1.0f + exp(-val1));                \
                } else {                                                                               \
                    inject_out[size_t(lane) * p.hc + (row1 - p.hc_lr)] = val1;                         \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    uint m = p.tokx ? tgid.x : tgid.y;                                                                 \
    if (m >= p.M) return;                                                                              \
    const device float* xm = X + size_t(m) * size_t(p.K);                                              \
    float acc0 = 0.0f, acc1 = 0.0f;                                                                    \
    for (uint k0 = sgid * 256u; k0 < p.K; k0 += nsg * 256u) {                                          \
        float4 xv0, xv1;                                                                               \
        LOAD_X4_FN(xm + k0, lane, xv0, xv1);                                                           \
        float sx = sum_x8(xv0, xv1);                                                                   \
        size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                                  \
        acc0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                                \
        acc1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                                \
    }                                                                                                  \
    threadgroup float sg_s[16][2];                                                                     \
    float s0 = simd_sum(acc0), s1 = simd_sum(acc1);                                                    \
    if (lane == 0) { sg_s[sgid][0] = s0; sg_s[sgid][1] = s1; }                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    if (sgid == 0 && lane == 0) {                                                                      \
        float tot0 = 0.0f, tot1 = 0.0f;                                                                \
        for (uint u = 0; u < nsg; ++u) { tot0 += sg_s[u][0]; tot1 += sg_s[u][1]; }                     \
        float val0 = tot0 / float(p.hc);                                                               \
        if (row0 < p.hc_lr) {                                                                          \
            lo_out[size_t(m) * p.hc_lr + row0] = val0 / (1.0f + exp(-val0));                           \
        } else {                                                                                       \
            inject_out[size_t(m) * p.hc + (row0 - p.hc_lr)] = val0;                                    \
        }                                                                                              \
        if (has1) {                                                                                    \
            uint row1 = row0 + 1u;                                                                     \
            float val1 = tot1 / float(p.hc);                                                           \
            if (row1 < p.hc_lr) {                                                                      \
                lo_out[size_t(m) * p.hc_lr + row1] = val1 / (1.0f + exp(-val1));                       \
            } else {                                                                                   \
                inject_out[size_t(m) * p.hc + (row1 - p.hc_lr)] = val1;                                \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void hc_up_pre_gated_mean_##NAME(                                                               \
    const device float* lo    [[buffer(0)]],                                                           \
    const device uint8_t* W_up[[buffer(1)]],                                                           \
    const device float* xn    [[buffer(2)]],                                                           \
    device float* mixed       [[buffer(3)]],                                                           \
    constant HCUpGemvParams& p[[buffer(4)]],                                                           \
    uint2 tgid                [[threadgroup_position_in_grid]],                                        \
    uint  sgid                [[simdgroup_index_in_threadgroup]],                                      \
    uint  lane                [[thread_index_in_simdgroup]])                                           \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint d0 = (p.tptg > 1u ? tgid.y : (p.tokx ? tgid.y : tgid.x)) * 8u + sgid * 2u;                  \
    if (d0 >= p.n_embd) return;                                                                        \
    bool has1 = (d0 + 1u) < p.n_embd;                                                                  \
    size_t row_bytes = (size_t(p.hc_lr) * (STEP_BYTES)) >> 8;                                          \
    if (p.tptg == 4u && p.hc_lr == 256u && p.hc == 4u) {                                               \
        const uint qb = tgid.x * 4u;                                                                   \
        size_t s_stride = size_t(p.n_embd) * row_bytes;                                                \
        const device uint8_t* w0 = W_up + size_t(d0) * row_bytes;                                      \
        const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                       \
        float4 x00, x01, x10, x11, x20, x21, x30, x31;                                                 \
        LOAD_X4_FN(lo + size_t(qb + 0u) * size_t(p.hc_lr), lane, x00, x01);                            \
        LOAD_X4_FN(lo + size_t(qb + 1u) * size_t(p.hc_lr), lane, x10, x11);                            \
        LOAD_X4_FN(lo + size_t(qb + 2u) * size_t(p.hc_lr), lane, x20, x21);                            \
        LOAD_X4_FN(lo + size_t(qb + 3u) * size_t(p.hc_lr), lane, x30, x31);                            \
        float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                          \
        float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                          \
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;                                          \
        float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;                                          \
        for (uint c = 0; c < 4u; ++c) {                                                                \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float4 g0w0 = ww0, g0w1 = ww1; float g0s = sc, g0n = nm;                                   \
            UNPACK8_FN(w1 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float g00 = simd_sum(eval_unpack8(g0w0, g0w1, g0s, g0n, x00, x01, sx0));                   \
            float g01 = simd_sum(eval_unpack8(g0w0, g0w1, g0s, g0n, x10, x11, sx1));                   \
            float g02 = simd_sum(eval_unpack8(g0w0, g0w1, g0s, g0n, x20, x21, sx2));                   \
            float g03 = simd_sum(eval_unpack8(g0w0, g0w1, g0s, g0n, x30, x31, sx3));                   \
            float h00 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0));                       \
            float h01 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1));                       \
            float h02 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2));                       \
            float h03 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3));                       \
            if (lane == 0) {                                                                           \
                size_t xb0 = size_t(qb + 0u) * 4u * p.n_embd + d0 + size_t(c) * p.n_embd;              \
                size_t xb1 = size_t(qb + 1u) * 4u * p.n_embd + d0 + size_t(c) * p.n_embd;              \
                size_t xb2 = size_t(qb + 2u) * 4u * p.n_embd + d0 + size_t(c) * p.n_embd;              \
                size_t xb3 = size_t(qb + 3u) * 4u * p.n_embd + d0 + size_t(c) * p.n_embd;              \
                a00 += xn[xb0] / (1.0f + exp(-g00));                                                   \
                a10 += xn[xb1] / (1.0f + exp(-g01));                                                   \
                a20 += xn[xb2] / (1.0f + exp(-g02));                                                   \
                a30 += xn[xb3] / (1.0f + exp(-g03));                                                   \
                if (has1) {                                                                            \
                    a01 += xn[xb0 + 1u] / (1.0f + exp(-h00));                                          \
                    a11 += xn[xb1 + 1u] / (1.0f + exp(-h01));                                          \
                    a21 += xn[xb2 + 1u] / (1.0f + exp(-h02));                                          \
                    a31 += xn[xb3 + 1u] / (1.0f + exp(-h03));                                          \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        if (lane == 0) {                                                                               \
            mixed[size_t(qb + 0u) * p.n_embd + d0] = a00 * 0.25f;                                      \
            mixed[size_t(qb + 1u) * p.n_embd + d0] = a10 * 0.25f;                                      \
            mixed[size_t(qb + 2u) * p.n_embd + d0] = a20 * 0.25f;                                      \
            mixed[size_t(qb + 3u) * p.n_embd + d0] = a30 * 0.25f;                                      \
            if (has1) {                                                                                \
                mixed[size_t(qb + 0u) * p.n_embd + d0 + 1u] = a01 * 0.25f;                             \
                mixed[size_t(qb + 1u) * p.n_embd + d0 + 1u] = a11 * 0.25f;                             \
                mixed[size_t(qb + 2u) * p.n_embd + d0 + 1u] = a21 * 0.25f;                             \
                mixed[size_t(qb + 3u) * p.n_embd + d0 + 1u] = a31 * 0.25f;                             \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    if (p.M == 2u && p.hc_lr == 256u && p.hc == 4u) {                                                  \
        float4 x00, x01, x10, x11;                                                                     \
        LOAD_X4_FN(lo, lane, x00, x01);                                                                \
        LOAD_X4_FN(lo + size_t(p.hc_lr), lane, x10, x11);                                              \
        float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                          \
        size_t s_stride = size_t(p.n_embd) * row_bytes;                                                \
        const device uint8_t* w0 = W_up + size_t(d0) * row_bytes;                                      \
        const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                       \
        float acc0 = 0.0f, acc1 = 0.0f, bcc0 = 0.0f, bcc1 = 0.0f;                                      \
        for (uint c = 0; c < 4u; ++c) {                                                                \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float g0 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0));                        \
            float g1 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1));                        \
            UNPACK8_FN(w1 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float h0 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0));                        \
            float h1 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1));                        \
            if (lane == 0) {                                                                           \
                size_t cb0 = size_t(c) * p.n_embd + d0;                                                \
                size_t cb1 = (4u + size_t(c)) * p.n_embd + d0;                                         \
                acc0 += xn[cb0] / (1.0f + exp(-g0));                                                   \
                acc1 += xn[cb1] / (1.0f + exp(-g1));                                                   \
                if (has1) {                                                                            \
                    bcc0 += xn[cb0 + 1u] / (1.0f + exp(-h0));                                          \
                    bcc1 += xn[cb1 + 1u] / (1.0f + exp(-h1));                                          \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        if (lane == 0) {                                                                               \
            mixed[d0] = acc0 * 0.25f;                                                                  \
            mixed[size_t(p.n_embd) + d0] = acc1 * 0.25f;                                               \
            if (has1) {                                                                                \
                mixed[d0 + 1u] = bcc0 * 0.25f;                                                         \
                mixed[size_t(p.n_embd) + d0 + 1u] = bcc1 * 0.25f;                                      \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    } else if (p.M == 3u && p.hc_lr == 256u && p.hc == 4u) {                                           \
        float4 x00, x01, x10, x11, x20, x21;                                                           \
        LOAD_X4_FN(lo, lane, x00, x01);                                                                \
        LOAD_X4_FN(lo + size_t(p.hc_lr), lane, x10, x11);                                              \
        LOAD_X4_FN(lo + size_t(2u) * size_t(p.hc_lr), lane, x20, x21);                                 \
        float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);                  \
        size_t s_stride = size_t(p.n_embd) * row_bytes;                                                \
        const device uint8_t* w0 = W_up + size_t(d0) * row_bytes;                                      \
        const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                       \
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f;            \
        for (uint c = 0; c < 4u; ++c) {                                                                \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float g0 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0));                        \
            float g1 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1));                        \
            float g2 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2));                        \
            UNPACK8_FN(w1 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float h0 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0));                        \
            float h1 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1));                        \
            float h2 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2));                        \
            if (lane == 0) {                                                                           \
                size_t cb0 = size_t(c) * p.n_embd + d0;                                                \
                size_t cb1 = (4u + size_t(c)) * p.n_embd + d0;                                         \
                size_t cb2 = (8u + size_t(c)) * p.n_embd + d0;                                         \
                acc0 += xn[cb0] / (1.0f + exp(-g0));                                                   \
                acc1 += xn[cb1] / (1.0f + exp(-g1));                                                   \
                acc2 += xn[cb2] / (1.0f + exp(-g2));                                                   \
                if (has1) {                                                                            \
                    bcc0 += xn[cb0 + 1u] / (1.0f + exp(-h0));                                          \
                    bcc1 += xn[cb1 + 1u] / (1.0f + exp(-h1));                                          \
                    bcc2 += xn[cb2 + 1u] / (1.0f + exp(-h2));                                          \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        if (lane == 0) {                                                                               \
            mixed[d0] = acc0 * 0.25f;                                                                  \
            mixed[size_t(p.n_embd) + d0] = acc1 * 0.25f;                                               \
            mixed[size_t(2u) * size_t(p.n_embd) + d0] = acc2 * 0.25f;                                  \
            if (has1) {                                                                                \
                mixed[d0 + 1u] = bcc0 * 0.25f;                                                         \
                mixed[size_t(p.n_embd) + d0 + 1u] = bcc1 * 0.25f;                                      \
                mixed[size_t(2u) * size_t(p.n_embd) + d0 + 1u] = bcc2 * 0.25f;                         \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    } else if (p.M == 4u && p.hc_lr == 256u && p.hc == 4u) {                                           \
        float4 x00, x01, x10, x11, x20, x21, x30, x31;                                                 \
        LOAD_X4_FN(lo, lane, x00, x01);                                                                \
        LOAD_X4_FN(lo + size_t(p.hc_lr), lane, x10, x11);                                              \
        LOAD_X4_FN(lo + size_t(2u) * size_t(p.hc_lr), lane, x20, x21);                                 \
        LOAD_X4_FN(lo + size_t(3u) * size_t(p.hc_lr), lane, x30, x31);                                 \
        float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                          \
        float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                          \
        size_t s_stride = size_t(p.n_embd) * row_bytes;                                                \
        const device uint8_t* w0 = W_up + size_t(d0) * row_bytes;                                      \
        const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                       \
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;                                      \
        float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;                                      \
        for (uint c = 0; c < 4u; ++c) {                                                                \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(w0 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float g0 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0));                        \
            float g1 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1));                        \
            float g2 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2));                        \
            float g3 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3));                        \
            UNPACK8_FN(w1 + size_t(c) * s_stride, lane, ww0, ww1, sc, nm);                             \
            float h0 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0));                        \
            float h1 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1));                        \
            float h2 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2));                        \
            float h3 = simd_sum(eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3));                        \
            if (lane == 0) {                                                                           \
                size_t cb0 = size_t(c) * p.n_embd + d0;                                                \
                size_t cb1 = (4u + size_t(c)) * p.n_embd + d0;                                         \
                size_t cb2 = (8u + size_t(c)) * p.n_embd + d0;                                         \
                size_t cb3 = (12u + size_t(c)) * p.n_embd + d0;                                        \
                acc0 += xn[cb0] / (1.0f + exp(-g0));                                                   \
                acc1 += xn[cb1] / (1.0f + exp(-g1));                                                   \
                acc2 += xn[cb2] / (1.0f + exp(-g2));                                                   \
                acc3 += xn[cb3] / (1.0f + exp(-g3));                                                   \
                if (has1) {                                                                            \
                    bcc0 += xn[cb0 + 1u] / (1.0f + exp(-h0));                                          \
                    bcc1 += xn[cb1 + 1u] / (1.0f + exp(-h1));                                          \
                    bcc2 += xn[cb2 + 1u] / (1.0f + exp(-h2));                                          \
                    bcc3 += xn[cb3 + 1u] / (1.0f + exp(-h3));                                          \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        if (lane == 0) {                                                                               \
            mixed[d0] = acc0 * 0.25f;                                                                  \
            mixed[size_t(p.n_embd) + d0] = acc1 * 0.25f;                                               \
            mixed[size_t(2u) * size_t(p.n_embd) + d0] = acc2 * 0.25f;                                  \
            mixed[size_t(3u) * size_t(p.n_embd) + d0] = acc3 * 0.25f;                                  \
            if (has1) {                                                                                \
                mixed[d0 + 1u] = bcc0 * 0.25f;                                                         \
                mixed[size_t(p.n_embd) + d0 + 1u] = bcc1 * 0.25f;                                      \
                mixed[size_t(2u) * size_t(p.n_embd) + d0 + 1u] = bcc2 * 0.25f;                         \
                mixed[size_t(3u) * size_t(p.n_embd) + d0 + 1u] = bcc3 * 0.25f;                         \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    uint m = p.tokx ? tgid.x : tgid.y;                                                                 \
    if (m >= p.M) return;                                                                              \
    const device float* lo_m = lo + size_t(m) * size_t(p.hc_lr);                                       \
    if (p.hc_lr == 256u && p.hc == 4u) {                                                               \
        float4 xv0, xv1;                                                                               \
        LOAD_X4_FN(lo_m, lane, xv0, xv1);                                                              \
        float sx = sum_x8(xv0, xv1);                                                                   \
        size_t s_stride = size_t(p.n_embd) * row_bytes;                                                \
        const device uint8_t* w0 = W_up + size_t(d0) * row_bytes;                                      \
        const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                       \
        float g0 = simd_sum(DOT8_FN(w0 + 0u * s_stride, lane, xv0, xv1, sx));                          \
        float g1 = simd_sum(DOT8_FN(w0 + 1u * s_stride, lane, xv0, xv1, sx));                          \
        float g2 = simd_sum(DOT8_FN(w0 + 2u * s_stride, lane, xv0, xv1, sx));                          \
        float g3 = simd_sum(DOT8_FN(w0 + 3u * s_stride, lane, xv0, xv1, sx));                          \
        float h0 = simd_sum(DOT8_FN(w1 + 0u * s_stride, lane, xv0, xv1, sx));                          \
        float h1 = simd_sum(DOT8_FN(w1 + 1u * s_stride, lane, xv0, xv1, sx));                          \
        float h2 = simd_sum(DOT8_FN(w1 + 2u * s_stride, lane, xv0, xv1, sx));                          \
        float h3 = simd_sum(DOT8_FN(w1 + 3u * s_stride, lane, xv0, xv1, sx));                          \
        if (lane == 0) {                                                                               \
            size_t xbase = size_t(m) * 4u * p.n_embd + d0;                                             \
            mixed[size_t(m) * p.n_embd + d0] = (                                                       \
                xn[xbase + 0u * p.n_embd] / (1.0f + exp(-g0)) +                                        \
                xn[xbase + 1u * p.n_embd] / (1.0f + exp(-g1)) +                                        \
                xn[xbase + 2u * p.n_embd] / (1.0f + exp(-g2)) +                                        \
                xn[xbase + 3u * p.n_embd] / (1.0f + exp(-g3))) * 0.25f;                                \
            if (has1) {                                                                                \
                mixed[size_t(m) * p.n_embd + d0 + 1u] = (                                              \
                    xn[xbase + 1u + 0u * p.n_embd] / (1.0f + exp(-h0)) +                               \
                    xn[xbase + 1u + 1u * p.n_embd] / (1.0f + exp(-h1)) +                               \
                    xn[xbase + 1u + 2u * p.n_embd] / (1.0f + exp(-h2)) +                               \
                    xn[xbase + 1u + 3u * p.n_embd] / (1.0f + exp(-h3))) * 0.25f;                       \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    float acc0 = 0.0f, acc1 = 0.0f;                                                                    \
    for (uint c = 0; c < p.hc; ++c) {                                                                  \
        const device uint8_t* w0 = W_up + (size_t(c) * p.n_embd + d0) * row_bytes;                     \
        const device uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;                                       \
        float g_acc0 = 0.0f, g_acc1 = 0.0f;                                                            \
        for (uint k0 = 0; k0 < p.hc_lr; k0 += 256u) {                                                  \
            float4 xv0, xv1;                                                                           \
            LOAD_X4_FN(lo_m + k0, lane, xv0, xv1);                                                     \
            float sx = sum_x8(xv0, xv1);                                                               \
            size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            g_acc0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                          \
            g_acc1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                          \
        }                                                                                              \
        float g0 = simd_sum(g_acc0), g1 = simd_sum(g_acc1);                                            \
        if (lane == 0) {                                                                               \
            acc0 = fma(xn[(size_t(m) * p.hc + c) * p.n_embd + d0], 1.0f / (1.0f + exp(-g0)), acc0);    \
            if (has1) acc1 = fma(xn[(size_t(m) * p.hc + c) * p.n_embd + d0 + 1u], 1.0f / (1.0f + exp(-g1)), acc1); \
        }                                                                                              \
    }                                                                                                  \
    if (lane == 0) {                                                                                   \
        mixed[size_t(m) * p.n_embd + d0] = acc0 / float(p.hc);                                         \
        if (has1) mixed[size_t(m) * p.n_embd + d0 + 1u] = acc1 / float(p.hc);                          \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void moe_gemv_##NAME(                                                                           \
    const device float* X          [[buffer(0)]],                                                      \
    const device uint8_t* W        [[buffer(1)]],                                                      \
    const device uint32_t* exp_ids [[buffer(2)]],                                                      \
    device float* Y                [[buffer(3)]],                                                      \
    constant MoeGemvParams& p      [[buffer(4)]],                                                      \
    uint3 tgid                     [[threadgroup_position_in_grid]],                                   \
    uint  sgid                     [[simdgroup_index_in_threadgroup]],                                 \
    uint  lane                     [[thread_index_in_simdgroup]])                                      \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row = tgid.x * 4u + sgid;                                                                     \
    uint slot = tgid.y;                                                                                \
    uint m = tgid.z;                                                                                   \
    if (row >= p.N || slot >= p.top_k || m >= p.M) return;                                             \
    uint eid = exp_ids[m * p.top_k + slot];                                                            \
    uint row_bytes = (p.K * (STEP_BYTES)) / 256u;                                                      \
    const device uint8_t* w_row = W + size_t(eid) * size_t(p.expert_stride_bytes)                      \
                                    + size_t(row) * size_t(row_bytes);                                 \
    const device float* xm = p.x_per_k                                                                 \
        ? (X + (size_t(m) * p.top_k + slot) * size_t(p.K))                                             \
        : (X + size_t(m) * size_t(p.K));                                                               \
    float acc = 0.0f;                                                                                  \
    if ((p.K & 255u) == 0u) {                                                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 xv0, xv1;                                                                           \
            LOAD_X4_FN(xm + k0, lane, xv0, xv1);                                                       \
            acc += DOT8_FN(w_row + size_t(k0 >> 8) * (STEP_BYTES), lane, xv0, xv1, sum_x8(xv0, xv1)); \
        }                                                                                              \
    } else {                                                                                           \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            const device uint8_t* blk = w_row + size_t(k0 >> 8) * (STEP_BYTES);                        \
            float w[8]; uint idx[8];                                                                   \
            DECODE_FN(blk, lane, p.K - k0, w, idx);                                                    \
            for (uint j = 0; j < 8; ++j) {                                                             \
                if (k0 + idx[j] < p.K) acc = fma(w[j], xm[k0 + idx[j]], acc);                          \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
    float sum = simd_sum(acc);                                                                         \
    if (lane == 0) {                                                                                   \
        Y[(size_t(m) * p.top_k + slot) * size_t(p.N) + row] = sum;                                     \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void moe_gate_up_swiglu_##NAME(                                                                 \
    const device float* X          [[buffer(0)]],                                                      \
    const device uint8_t* W_gate   [[buffer(1)]],                                                      \
    const device uint8_t* W_up     [[buffer(2)]],                                                      \
    const device uint32_t* exp_ids [[buffer(3)]],                                                      \
    device float* Y_act            [[buffer(4)]],                                                      \
    constant MoeGemvParams& p      [[buffer(5)]],                                                      \
    uint3 tgid                     [[threadgroup_position_in_grid]],                                   \
    uint  sgid                     [[simdgroup_index_in_threadgroup]],                                 \
    uint  lane                     [[thread_index_in_simdgroup]])                                      \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid.x * 8u + sgid * 2u;                                                               \
    uint slot = tgid.y;                                                                                \
    uint m = tgid.z;                                                                                   \
    if (row0 >= p.N || slot >= p.top_k || m >= p.M) return;                                            \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    uint eid = exp_ids[m * p.top_k + slot];                                                            \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    size_t w_off0 = size_t(eid) * size_t(p.expert_stride_bytes) + size_t(row0) * row_bytes;            \
    const device uint8_t* wg0_row = W_gate + w_off0;                                                   \
    const device uint8_t* wu0_row = W_up   + w_off0;                                                   \
    const device uint8_t* wg1_row = has1 ? (wg0_row + row_bytes) : wg0_row;                            \
    const device uint8_t* wu1_row = has1 ? (wu0_row + row_bytes) : wu0_row;                            \
    const device float* xm = X + size_t(m) * size_t(p.K);                                              \
    float acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;                                  \
    if ((p.K & 255u) == 0u) {                                                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 xv0, xv1;                                                                           \
            LOAD_X4_FN(xm + k0, lane, xv0, xv1);                                                       \
            float sx = sum_x8(xv0, xv1);                                                               \
            acc_g0 += DOT8_FN(wg0_row + coff, lane, xv0, xv1, sx);                                     \
            acc_u0 += DOT8_FN(wu0_row + coff, lane, xv0, xv1, sx);                                     \
            acc_g1 += DOT8_FN(wg1_row + coff, lane, xv0, xv1, sx);                                     \
            acc_u1 += DOT8_FN(wu1_row + coff, lane, xv0, xv1, sx);                                     \
        }                                                                                              \
    } else {                                                                                           \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float wg0[8], wu0[8], wg1[8], wu1[8]; uint idx[8];                                         \
            DECODE_FN(wg0_row + coff, lane, p.K - k0, wg0, idx);                                       \
            DECODE_FN(wu0_row + coff, lane, p.K - k0, wu0, idx);                                       \
            if (has1) {                                                                                \
                DECODE_FN(wg1_row + coff, lane, p.K - k0, wg1, idx);                                   \
                DECODE_FN(wu1_row + coff, lane, p.K - k0, wu1, idx);                                   \
            }                                                                                          \
            for (uint j = 0; j < 8; ++j) {                                                             \
                if (k0 + idx[j] < p.K) {                                                               \
                    float xv = xm[k0 + idx[j]];                                                        \
                    acc_g0 = fma(wg0[j], xv, acc_g0);                                                  \
                    acc_u0 = fma(wu0[j], xv, acc_u0);                                                  \
                    if (has1) {                                                                        \
                        acc_g1 = fma(wg1[j], xv, acc_g1);                                              \
                        acc_u1 = fma(wu1[j], xv, acc_u1);                                              \
                    }                                                                                  \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
    float sg0 = simd_sum(acc_g0);                                                                      \
    float su0 = simd_sum(acc_u0);                                                                      \
    float sg1 = simd_sum(acc_g1);                                                                      \
    float su1 = simd_sum(acc_u1);                                                                      \
    if (lane == 0) {                                                                                   \
        size_t y_base = (size_t(m) * p.top_k + slot) * size_t(p.N) + row0;                             \
        Y_act[y_base] = (sg0 / (1.0f + exp(-sg0))) * su0;                                              \
        if (has1) Y_act[y_base + 1u] = (sg1 / (1.0f + exp(-sg1))) * su1;                               \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void moe_down_##NAME(                                                                           \
    const device float* X            [[buffer(0)]],                                                    \
    const device uint8_t* W          [[buffer(1)]],                                                    \
    const device uint32_t* exp_ids   [[buffer(2)]],                                                    \
    const device float* exp_weights  [[buffer(3)]],                                                    \
    device float* Y                  [[buffer(4)]],                                                    \
    constant MoeGemvParams& p        [[buffer(5)]],                                                    \
    uint2 tgid                       [[threadgroup_position_in_grid]],                                 \
    uint  sgid                       [[simdgroup_index_in_threadgroup]],                               \
    uint  lane                       [[thread_index_in_simdgroup]])                                    \
{                                                                                                      \
    uint row0 = tgid.x * 4u;                                                                           \
    uint m = tgid.y;                                                                                   \
    if (row0 >= p.N || m >= p.M) return;                                                               \
    TG_SETUP(256u)                                                                                     \
    uint n_rem = min(4u, p.N - row0);                                                                  \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    float slot_tot0 = 0.0f, slot_tot1 = 0.0f, slot_tot2 = 0.0f, slot_tot3 = 0.0f;                      \
    for (uint slot = sgid; slot < p.top_k; slot += 8u) {                                               \
        uint eid = exp_ids[m * p.top_k + slot];                                                        \
        float ew = exp_weights[m * p.top_k + slot];                                                    \
        const device uint8_t* w0 = W + size_t(eid) * size_t(p.expert_stride_bytes)                     \
                                     + size_t(row0) * row_bytes;                                       \
        const device uint8_t* w1 = (n_rem > 1u) ? (w0 + row_bytes) : w0;                               \
        const device uint8_t* w2 = (n_rem > 2u) ? (w1 + row_bytes) : w0;                               \
        const device uint8_t* w3 = (n_rem > 3u) ? (w2 + row_bytes) : w0;                               \
        const device float* xm = X + (size_t(m) * p.top_k + slot) * size_t(p.K);                       \
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;                                      \
        if ((p.K & 255u) == 0u) {                                                                      \
            for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                  \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 xv0, xv1;                                                                       \
                LOAD_X4_FN(xm + k0, lane, xv0, xv1);                                                   \
                float sx = sum_x8(xv0, xv1);                                                           \
                acc0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                        \
                acc1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                        \
                acc2 += DOT8_FN(w2 + boff, lane, xv0, xv1, sx);                                        \
                acc3 += DOT8_FN(w3 + boff, lane, xv0, xv1, sx);                                        \
            }                                                                                          \
        } else {                                                                                       \
            for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                  \
                size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float d0[8], d1[8], d2[8], d3[8]; uint idx[8];                                          \
                DECODE_FN(w0 + boff, lane, p.K - k0, d0, idx);                                         \
                if (n_rem > 1u) DECODE_FN(w1 + boff, lane, p.K - k0, d1, idx);                         \
                if (n_rem > 2u) DECODE_FN(w2 + boff, lane, p.K - k0, d2, idx);                         \
                if (n_rem > 3u) DECODE_FN(w3 + boff, lane, p.K - k0, d3, idx);                         \
                for (uint j = 0; j < 8; ++j) {                                                         \
                    if (k0 + idx[j] < p.K) {                                                           \
                        float xv = xm[k0 + idx[j]];                                                    \
                        acc0 = fma(d0[j], xv, acc0);                                                   \
                        if (n_rem > 1u) acc1 = fma(d1[j], xv, acc1);                                   \
                        if (n_rem > 2u) acc2 = fma(d2[j], xv, acc2);                                   \
                        if (n_rem > 3u) acc3 = fma(d3[j], xv, acc3);                                   \
                    }                                                                                  \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        slot_tot0 = fma(ew, simd_sum(acc0), slot_tot0);                                                \
        slot_tot1 = fma(ew, simd_sum(acc1), slot_tot1);                                                \
        slot_tot2 = fma(ew, simd_sum(acc2), slot_tot2);                                                \
        slot_tot3 = fma(ew, simd_sum(acc3), slot_tot3);                                                \
    }                                                                                                  \
    threadgroup float sg_sum[8][4];                                                                    \
    if (lane == 0) {                                                                                   \
        sg_sum[sgid][0] = slot_tot0;                                                                   \
        sg_sum[sgid][1] = slot_tot1;                                                                   \
        sg_sum[sgid][2] = slot_tot2;                                                                   \
        sg_sum[sgid][3] = slot_tot3;                                                                   \
    }                                                                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    if (sgid == 0 && lane < n_rem) {                                                                   \
        float total = 0.0f;                                                                            \
        for (uint s = 0; s < 8u; ++s) total += sg_sum[s][lane];                                        \
        Y[size_t(m) * size_t(p.N) + row0 + lane] = total;                                              \
    }                                                                                                  \
}                                                                                                      \
                                                                                                        \
kernel void moe_gate_up_swiglu_grouped_##NAME(                                                         \
    const device float* X           [[buffer(0)]],                                                     \
    const device uint8_t* W_gate    [[buffer(1)]],                                                     \
    const device uint8_t* W_up      [[buffer(2)]],                                                     \
    const device uint32_t* uniq_meta[[buffer(3)]],                                                     \
    device float* Y_act             [[buffer(4)]],                                                     \
    constant MoeGemvParams& p       [[buffer(5)]],                                                     \
    uint3 tgid                      [[threadgroup_position_in_grid]],                                  \
    uint  sgid                      [[simdgroup_index_in_threadgroup]],                                \
    uint  lane                      [[thread_index_in_simdgroup]])                                     \
{                                                                                                      \
    uint u = tgid.y;                                                                                   \
    uint n_uniq = uniq_meta[0];                                                                        \
    if (u >= n_uniq) return;                                                                           \
    TG_SETUP(128u)                                                                                     \
    uint row0 = tgid.x * 8u + sgid * 2u;                                                               \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    uint32_t eid   = uniq_meta[4u + u * 4u + 0u];                                                      \
    uint32_t mask  = uniq_meta[4u + u * 4u + 1u];                                                      \
    uint32_t slots = uniq_meta[4u + u * 4u + 2u];                                                      \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    size_t w_off0 = size_t(eid) * size_t(p.expert_stride_bytes) + size_t(row0) * row_bytes;            \
    const device uint8_t* wg0_row = W_gate + w_off0;                                                   \
    const device uint8_t* wu0_row = W_up   + w_off0;                                                   \
    const device uint8_t* wg1_row = has1 ? (wg0_row + row_bytes) : wg0_row;                            \
    const device uint8_t* wu1_row = has1 ? (wu0_row + row_bytes) : wu0_row;                            \
    uint pop = popcount(mask);                                                                         \
    if (pop == 1u) {                                                                                   \
        uint m0 = ctz(mask);                                                                           \
        uint s0 = (slots >> (8u * m0)) & 0xFFu;                                                        \
        const device float* xm0 = X + size_t(m0) * size_t(p.K);                                        \
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;                                          \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 xv0, xv1; LOAD_X4_FN(xm0 + k0, lane, xv0, xv1);                                     \
            float sx = sum_x8(xv0, xv1);                                                               \
            ag0 += DOT8_FN(wg0_row + coff, lane, xv0, xv1, sx);                                        \
            au0 += DOT8_FN(wu0_row + coff, lane, xv0, xv1, sx);                                        \
            ag1 += DOT8_FN(wg1_row + coff, lane, xv0, xv1, sx);                                        \
            au1 += DOT8_FN(wu1_row + coff, lane, xv0, xv1, sx);                                        \
        }                                                                                              \
        float sg0 = simd_sum(ag0), su0 = simd_sum(au0), sg1 = simd_sum(ag1), su1 = simd_sum(au1);      \
        if (lane == 0) {                                                                               \
            size_t yb = (size_t(m0) * p.top_k + s0) * size_t(p.N) + row0;                              \
            Y_act[yb] = (sg0 / (1.0f + exp(-sg0))) * su0;                                              \
            if (has1) Y_act[yb + 1u] = (sg1 / (1.0f + exp(-sg1))) * su1;                               \
        }                                                                                              \
    } else if (pop == 2u) {                                                                            \
        uint m0 = ctz(mask);                                                                           \
        uint m1 = ctz(mask & (mask - 1u));                                                             \
        uint s0 = (slots >> (8u * m0)) & 0xFFu;                                                        \
        uint s1 = (slots >> (8u * m1)) & 0xFFu;                                                        \
        const device float* xm0 = X + size_t(m0) * size_t(p.K);                                        \
        const device float* xm1 = X + size_t(m1) * size_t(p.K);                                        \
        float ag00 = 0.0f, ag01 = 0.0f, au00 = 0.0f, au01 = 0.0f;                                      \
        float ag10 = 0.0f, ag11 = 0.0f, au10 = 0.0f, au11 = 0.0f;                                      \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 x00, x01, x10, x11;                                                                 \
            LOAD_X4_FN(xm0 + k0, lane, x00, x01);                                                      \
            LOAD_X4_FN(xm1 + k0, lane, x10, x11);                                                      \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(wg0_row + coff, lane, ww0, ww1, sc, nm);                                        \
            ag00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            UNPACK8_FN(wu0_row + coff, lane, ww0, ww1, sc, nm);                                        \
            au00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            UNPACK8_FN(wg1_row + coff, lane, ww0, ww1, sc, nm);                                        \
            ag10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            UNPACK8_FN(wu1_row + coff, lane, ww0, ww1, sc, nm);                                        \
            au10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
        }                                                                                              \
        float sg00 = simd_sum(ag00), su00 = simd_sum(au00), sg10 = simd_sum(ag10), su10 = simd_sum(au10); \
        float sg01 = simd_sum(ag01), su01 = simd_sum(au01), sg11 = simd_sum(ag11), su11 = simd_sum(au11); \
        if (lane == 0) {                                                                               \
            size_t yb0 = (size_t(m0) * p.top_k + s0) * size_t(p.N) + row0;                             \
            size_t yb1 = (size_t(m1) * p.top_k + s1) * size_t(p.N) + row0;                             \
            Y_act[yb0] = (sg00 / (1.0f + exp(-sg00))) * su00;                                          \
            Y_act[yb1] = (sg01 / (1.0f + exp(-sg01))) * su01;                                          \
            if (has1) {                                                                                \
                Y_act[yb0 + 1u] = (sg10 / (1.0f + exp(-sg10))) * su10;                                 \
                Y_act[yb1 + 1u] = (sg11 / (1.0f + exp(-sg11))) * su11;                                 \
            }                                                                                          \
        }                                                                                              \
    } else if (pop == 3u) {                                                                            \
        uint r = mask; uint m0 = ctz(r); r &= (r - 1u); uint m1 = ctz(r); r &= (r - 1u); uint m2 = ctz(r); \
        uint s0 = (slots >> (8u * m0)) & 0xFFu;                                                        \
        uint s1 = (slots >> (8u * m1)) & 0xFFu;                                                        \
        uint s2 = (slots >> (8u * m2)) & 0xFFu;                                                        \
        const device float* xm0 = X + size_t(m0) * size_t(p.K);                                        \
        const device float* xm1 = X + size_t(m1) * size_t(p.K);                                        \
        const device float* xm2 = X + size_t(m2) * size_t(p.K);                                        \
        float ag00 = 0.0f, ag01 = 0.0f, ag02 = 0.0f, au00 = 0.0f, au01 = 0.0f, au02 = 0.0f;            \
        float ag10 = 0.0f, ag11 = 0.0f, ag12 = 0.0f, au10 = 0.0f, au11 = 0.0f, au12 = 0.0f;            \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 x00, x01, x10, x11, x20, x21;                                                       \
            LOAD_X4_FN(xm0 + k0, lane, x00, x01);                                                      \
            LOAD_X4_FN(xm1 + k0, lane, x10, x11);                                                      \
            LOAD_X4_FN(xm2 + k0, lane, x20, x21);                                                      \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(wg0_row + coff, lane, ww0, ww1, sc, nm);                                        \
            ag00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            UNPACK8_FN(wu0_row + coff, lane, ww0, ww1, sc, nm);                                        \
            au00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            UNPACK8_FN(wg1_row + coff, lane, ww0, ww1, sc, nm);                                        \
            ag10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            UNPACK8_FN(wu1_row + coff, lane, ww0, ww1, sc, nm);                                        \
            au10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
        }                                                                                              \
        float sg00 = simd_sum(ag00), su00 = simd_sum(au00), sg10 = simd_sum(ag10), su10 = simd_sum(au10); \
        float sg01 = simd_sum(ag01), su01 = simd_sum(au01), sg11 = simd_sum(ag11), su11 = simd_sum(au11); \
        float sg02 = simd_sum(ag02), su02 = simd_sum(au02), sg12 = simd_sum(ag12), su12 = simd_sum(au12); \
        if (lane == 0) {                                                                               \
            size_t yb0 = (size_t(m0) * p.top_k + s0) * size_t(p.N) + row0;                             \
            size_t yb1 = (size_t(m1) * p.top_k + s1) * size_t(p.N) + row0;                             \
            size_t yb2 = (size_t(m2) * p.top_k + s2) * size_t(p.N) + row0;                             \
            Y_act[yb0] = (sg00 / (1.0f + exp(-sg00))) * su00;                                          \
            Y_act[yb1] = (sg01 / (1.0f + exp(-sg01))) * su01;                                          \
            Y_act[yb2] = (sg02 / (1.0f + exp(-sg02))) * su02;                                          \
            if (has1) {                                                                                \
                Y_act[yb0 + 1u] = (sg10 / (1.0f + exp(-sg10))) * su10;                                 \
                Y_act[yb1 + 1u] = (sg11 / (1.0f + exp(-sg11))) * su11;                                 \
                Y_act[yb2 + 1u] = (sg12 / (1.0f + exp(-sg12))) * su12;                                 \
            }                                                                                          \
        }                                                                                              \
    } else {                                                                                           \
        uint s0 = slots & 0xFFu, s1 = (slots >> 8) & 0xFFu, s2 = (slots >> 16) & 0xFFu, s3 = (slots >> 24) & 0xFFu; \
        float ag00 = 0.0f, ag01 = 0.0f, ag02 = 0.0f, ag03 = 0.0f;                                      \
        float au00 = 0.0f, au01 = 0.0f, au02 = 0.0f, au03 = 0.0f;                                      \
        float ag10 = 0.0f, ag11 = 0.0f, ag12 = 0.0f, ag13 = 0.0f;                                      \
        float au10 = 0.0f, au11 = 0.0f, au12 = 0.0f, au13 = 0.0f;                                      \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 x00, x01, x10, x11, x20, x21, x30, x31;                                             \
            LOAD_X4_FN(X + k0, lane, x00, x01);                                                        \
            LOAD_X4_FN(X + size_t(p.K) + k0, lane, x10, x11);                                          \
            LOAD_X4_FN(X + size_t(2u) * size_t(p.K) + k0, lane, x20, x21);                             \
            LOAD_X4_FN(X + size_t(3u) * size_t(p.K) + k0, lane, x30, x31);                             \
            float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                                      \
            float sx2 = sum_x8(x20, x21), sx3 = sum_x8(x30, x31);                                      \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(wg0_row + coff, lane, ww0, ww1, sc, nm);                                        \
            ag00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            ag03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
            UNPACK8_FN(wu0_row + coff, lane, ww0, ww1, sc, nm);                                        \
            au00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            au03 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
            UNPACK8_FN(wg1_row + coff, lane, ww0, ww1, sc, nm);                                        \
            ag10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            ag11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            ag12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            ag13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
            UNPACK8_FN(wu1_row + coff, lane, ww0, ww1, sc, nm);                                        \
            au10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                                     \
            au11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                                     \
            au12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                                     \
            au13 += eval_unpack8(ww0, ww1, sc, nm, x30, x31, sx3);                                     \
        }                                                                                              \
        float sg00 = simd_sum(ag00), su00 = simd_sum(au00), sg10 = simd_sum(ag10), su10 = simd_sum(au10); \
        float sg01 = simd_sum(ag01), su01 = simd_sum(au01), sg11 = simd_sum(ag11), su11 = simd_sum(au11); \
        float sg02 = simd_sum(ag02), su02 = simd_sum(au02), sg12 = simd_sum(ag12), su12 = simd_sum(au12); \
        float sg03 = simd_sum(ag03), su03 = simd_sum(au03), sg13 = simd_sum(ag13), su13 = simd_sum(au13); \
        if (lane == 0) {                                                                               \
            size_t yb0 = size_t(s0) * size_t(p.N) + row0;                                              \
            size_t yb1 = (size_t(p.top_k) + s1) * size_t(p.N) + row0;                                  \
            size_t yb2 = (size_t(2u) * p.top_k + s2) * size_t(p.N) + row0;                             \
            size_t yb3 = (size_t(3u) * p.top_k + s3) * size_t(p.N) + row0;                             \
            Y_act[yb0] = (sg00 / (1.0f + exp(-sg00))) * su00;                                          \
            Y_act[yb1] = (sg01 / (1.0f + exp(-sg01))) * su01;                                          \
            Y_act[yb2] = (sg02 / (1.0f + exp(-sg02))) * su02;                                          \
            Y_act[yb3] = (sg03 / (1.0f + exp(-sg03))) * su03;                                          \
            if (has1) {                                                                                \
                Y_act[yb0 + 1u] = (sg10 / (1.0f + exp(-sg10))) * su10;                                 \
                Y_act[yb1 + 1u] = (sg11 / (1.0f + exp(-sg11))) * su11;                                 \
                Y_act[yb2 + 1u] = (sg12 / (1.0f + exp(-sg12))) * su12;                                 \
                Y_act[yb3 + 1u] = (sg13 / (1.0f + exp(-sg13))) * su13;                                 \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}                                                                                                      \
                                                                                                        \
kernel void moe_down_grouped_##NAME(                                                                   \
    const device float* X            [[buffer(0)]],                                                    \
    const device uint8_t* W          [[buffer(1)]],                                                    \
    const device float* exp_weights  [[buffer(2)]],                                                    \
    const device uint32_t* uniq_meta [[buffer(3)]],                                                    \
    device float* Y                  [[buffer(4)]],                                                    \
    constant MoeGemvParams& p        [[buffer(5)]],                                                    \
    uint2 tgid                       [[threadgroup_position_in_grid]],                                 \
    uint  sgid                       [[simdgroup_index_in_threadgroup]],                               \
    uint  lane                       [[thread_index_in_simdgroup]])                                    \
{                                                                                                      \
    TG_SETUP(256u)                                                                                     \
    uint row0 = tgid.x * 4u;                                                                           \
    if (row0 >= p.N) return;                                                                           \
    uint n_rem = min(4u, p.N - row0);                                                                  \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    uint n_uniq = uniq_meta[0];                                                                        \
    threadgroup float sg_sum[8][12];                                                                   \
    if (p.M == 2u) {                                                                                   \
        float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;                                      \
        float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;                                      \
        for (uint u = sgid; u < n_uniq; u += 8u) {                                                     \
            uint32_t eid   = uniq_meta[4u + u * 4u + 0u];                                              \
            uint32_t mask  = uniq_meta[4u + u * 4u + 1u];                                              \
            uint32_t slots = uniq_meta[4u + u * 4u + 2u];                                              \
            const device uint8_t* w0 = W + size_t(eid) * size_t(p.expert_stride_bytes)                 \
                                         + size_t(row0) * row_bytes;                                   \
            const device uint8_t* w1 = (n_rem > 1u) ? (w0 + row_bytes) : w0;                           \
            const device uint8_t* w2 = (n_rem > 2u) ? (w1 + row_bytes) : w0;                           \
            const device uint8_t* w3 = (n_rem > 3u) ? (w2 + row_bytes) : w0;                           \
            if (mask == 1u || mask == 2u) {                                                            \
                uint m0 = (mask >> 1) & 1u;                                                            \
                uint s0 = (slots >> (8u * m0)) & 0xFFu;                                                \
                float ew0 = exp_weights[m0 * p.top_k + s0];                                            \
                const device float* xm0 = X + (size_t(m0) * p.top_k + s0) * size_t(p.K);               \
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                      \
                for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                              \
                    size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                      \
                    float4 xv0, xv1; LOAD_X4_FN(xm0 + k0, lane, xv0, xv1);                             \
                    float sx = sum_x8(xv0, xv1);                                                       \
                    a0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                      \
                    a1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                      \
                    a2 += DOT8_FN(w2 + boff, lane, xv0, xv1, sx);                                      \
                    a3 += DOT8_FN(w3 + boff, lane, xv0, xv1, sx);                                      \
                }                                                                                      \
                float q0 = simd_sum(a0), q1 = simd_sum(a1), q2 = simd_sum(a2), q3 = simd_sum(a3);      \
                if (m0 == 0u) {                                                                        \
                    t0_0 = fma(ew0, q0, t0_0); t0_1 = fma(ew0, q1, t0_1);                              \
                    t0_2 = fma(ew0, q2, t0_2); t0_3 = fma(ew0, q3, t0_3);                              \
                } else {                                                                               \
                    t1_0 = fma(ew0, q0, t1_0); t1_1 = fma(ew0, q1, t1_1);                              \
                    t1_2 = fma(ew0, q2, t1_2); t1_3 = fma(ew0, q3, t1_3);                              \
                }                                                                                      \
            } else {                                                                                   \
                uint s0 = slots & 0xFFu, s1 = (slots >> 8) & 0xFFu;                                    \
                float ew0 = exp_weights[s0], ew1 = exp_weights[p.top_k + s1];                          \
                const device float* xm0 = X + size_t(s0) * size_t(p.K);                                \
                const device float* xm1 = X + (size_t(p.top_k) + s1) * size_t(p.K);                    \
                float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;                                  \
                float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;                                  \
                for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                              \
                    size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                      \
                    float4 x00, x01, x10, x11;                                                         \
                    LOAD_X4_FN(xm0 + k0, lane, x00, x01);                                              \
                    LOAD_X4_FN(xm1 + k0, lane, x10, x11);                                              \
                    float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                              \
                    float4 ww0, ww1; float sc, nm;                                                     \
                    UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    UNPACK8_FN(w2 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a20 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a21 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    UNPACK8_FN(w3 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a30 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a31 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                }                                                                                      \
                t0_0 = fma(ew0, simd_sum(a00), t0_0); t1_0 = fma(ew1, simd_sum(a01), t1_0);            \
                t0_1 = fma(ew0, simd_sum(a10), t0_1); t1_1 = fma(ew1, simd_sum(a11), t1_1);            \
                t0_2 = fma(ew0, simd_sum(a20), t0_2); t1_2 = fma(ew1, simd_sum(a21), t1_2);            \
                t0_3 = fma(ew0, simd_sum(a30), t0_3); t1_3 = fma(ew1, simd_sum(a31), t1_3);            \
            }                                                                                          \
        }                                                                                              \
        if (lane == 0) {                                                                               \
            sg_sum[sgid][0] = t0_0; sg_sum[sgid][1] = t0_1; sg_sum[sgid][2] = t0_2; sg_sum[sgid][3] = t0_3; \
            sg_sum[sgid][4] = t1_0; sg_sum[sgid][5] = t1_1; sg_sum[sgid][6] = t1_2; sg_sum[sgid][7] = t1_3; \
        }                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        if (sgid < 2u && lane < n_rem) {                                                               \
            float total = 0.0f;                                                                        \
            uint col = sgid * 4u + lane;                                                               \
            for (uint s = 0; s < 8u; ++s) total += sg_sum[s][col];                                     \
            Y[size_t(sgid) * size_t(p.N) + row0 + lane] = total;                                       \
        }                                                                                              \
    } else if (p.M == 3u) {                                                                            \
        float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;                                      \
        float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;                                      \
        float t2_0 = 0.0f, t2_1 = 0.0f, t2_2 = 0.0f, t2_3 = 0.0f;                                      \
        for (uint u = sgid; u < n_uniq; u += 8u) {                                                     \
            uint32_t eid   = uniq_meta[4u + u * 4u + 0u];                                              \
            uint32_t mask  = uniq_meta[4u + u * 4u + 1u];                                              \
            uint32_t slots = uniq_meta[4u + u * 4u + 2u];                                              \
            const device uint8_t* w0 = W + size_t(eid) * size_t(p.expert_stride_bytes)                 \
                                         + size_t(row0) * row_bytes;                                   \
            const device uint8_t* w1 = (n_rem > 1u) ? (w0 + row_bytes) : w0;                           \
            const device uint8_t* w2 = (n_rem > 2u) ? (w1 + row_bytes) : w0;                           \
            const device uint8_t* w3 = (n_rem > 3u) ? (w2 + row_bytes) : w0;                           \
            uint pop = popcount(mask);                                                                 \
            if (pop == 1u) {                                                                           \
                uint m0 = ctz(mask);                                                                   \
                uint s0 = (slots >> (8u * m0)) & 0xFFu;                                                \
                float ew0 = exp_weights[m0 * p.top_k + s0];                                            \
                const device float* xm0 = X + (size_t(m0) * p.top_k + s0) * size_t(p.K);               \
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                      \
                for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                              \
                    size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                      \
                    float4 xv0, xv1; LOAD_X4_FN(xm0 + k0, lane, xv0, xv1);                             \
                    float sx = sum_x8(xv0, xv1);                                                       \
                    a0 += DOT8_FN(w0 + boff, lane, xv0, xv1, sx);                                      \
                    a1 += DOT8_FN(w1 + boff, lane, xv0, xv1, sx);                                      \
                    a2 += DOT8_FN(w2 + boff, lane, xv0, xv1, sx);                                      \
                    a3 += DOT8_FN(w3 + boff, lane, xv0, xv1, sx);                                      \
                }                                                                                      \
                float q0 = ew0 * simd_sum(a0), q1 = ew0 * simd_sum(a1), q2 = ew0 * simd_sum(a2), q3 = ew0 * simd_sum(a3); \
                if (m0 == 0u)      { t0_0 += q0; t0_1 += q1; t0_2 += q2; t0_3 += q3; }                 \
                else if (m0 == 1u) { t1_0 += q0; t1_1 += q1; t1_2 += q2; t1_3 += q3; }                 \
                else               { t2_0 += q0; t2_1 += q1; t2_2 += q2; t2_3 += q3; }                 \
            } else if (pop == 2u) {                                                                    \
                uint m0 = ctz(mask), m1 = ctz(mask & (mask - 1u));                                     \
                uint s0 = (slots >> (8u * m0)) & 0xFFu, s1 = (slots >> (8u * m1)) & 0xFFu;             \
                float ew0 = exp_weights[m0 * p.top_k + s0], ew1 = exp_weights[m1 * p.top_k + s1];      \
                const device float* xm0 = X + (size_t(m0) * p.top_k + s0) * size_t(p.K);               \
                const device float* xm1 = X + (size_t(m1) * p.top_k + s1) * size_t(p.K);               \
                float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;                                  \
                float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;                                  \
                for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                              \
                    size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                      \
                    float4 x00, x01, x10, x11;                                                         \
                    LOAD_X4_FN(xm0 + k0, lane, x00, x01);                                              \
                    LOAD_X4_FN(xm1 + k0, lane, x10, x11);                                              \
                    float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11);                              \
                    float4 ww0, ww1; float sc, nm;                                                     \
                    UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    UNPACK8_FN(w2 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a20 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a21 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    UNPACK8_FN(w3 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a30 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a31 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                }                                                                                      \
                float q00 = ew0 * simd_sum(a00), q10 = ew0 * simd_sum(a10), q20 = ew0 * simd_sum(a20), q30 = ew0 * simd_sum(a30); \
                float q01 = ew1 * simd_sum(a01), q11 = ew1 * simd_sum(a11), q21 = ew1 * simd_sum(a21), q31 = ew1 * simd_sum(a31); \
                if (m0 == 0u)      { t0_0 += q00; t0_1 += q10; t0_2 += q20; t0_3 += q30; }             \
                else if (m0 == 1u) { t1_0 += q00; t1_1 += q10; t1_2 += q20; t1_3 += q30; }             \
                else               { t2_0 += q00; t2_1 += q10; t2_2 += q20; t2_3 += q30; }             \
                if (m1 == 0u)      { t0_0 += q01; t0_1 += q11; t0_2 += q21; t0_3 += q31; }             \
                else if (m1 == 1u) { t1_0 += q01; t1_1 += q11; t1_2 += q21; t1_3 += q31; }             \
                else               { t2_0 += q01; t2_1 += q11; t2_2 += q21; t2_3 += q31; }             \
            } else {                                                                                   \
                uint s0 = slots & 0xFFu, s1 = (slots >> 8) & 0xFFu, s2 = (slots >> 16) & 0xFFu;        \
                float ew0 = exp_weights[s0], ew1 = exp_weights[p.top_k + s1], ew2 = exp_weights[2u * p.top_k + s2]; \
                const device float* xm0 = X + size_t(s0) * size_t(p.K);                                \
                const device float* xm1 = X + (size_t(p.top_k) + s1) * size_t(p.K);                    \
                const device float* xm2 = X + (size_t(2u) * p.top_k + s2) * size_t(p.K);               \
                float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;                                  \
                float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;                                  \
                float a02 = 0.0f, a12 = 0.0f, a22 = 0.0f, a32 = 0.0f;                                  \
                for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                              \
                    size_t boff = size_t(k0 >> 8) * (STEP_BYTES);                                      \
                    float4 x00, x01, x10, x11, x20, x21;                                               \
                    LOAD_X4_FN(xm0 + k0, lane, x00, x01);                                              \
                    LOAD_X4_FN(xm1 + k0, lane, x10, x11);                                              \
                    LOAD_X4_FN(xm2 + k0, lane, x20, x21);                                              \
                    float sx0 = sum_x8(x00, x01), sx1 = sum_x8(x10, x11), sx2 = sum_x8(x20, x21);      \
                    float4 ww0, ww1; float sc, nm;                                                     \
                    UNPACK8_FN(w0 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a00 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a01 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    a02 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                              \
                    UNPACK8_FN(w1 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a10 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a11 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    a12 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                              \
                    UNPACK8_FN(w2 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a20 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a21 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    a22 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                              \
                    UNPACK8_FN(w3 + boff, lane, ww0, ww1, sc, nm);                                     \
                    a30 += eval_unpack8(ww0, ww1, sc, nm, x00, x01, sx0);                              \
                    a31 += eval_unpack8(ww0, ww1, sc, nm, x10, x11, sx1);                              \
                    a32 += eval_unpack8(ww0, ww1, sc, nm, x20, x21, sx2);                              \
                }                                                                                      \
                t0_0 = fma(ew0, simd_sum(a00), t0_0); t1_0 = fma(ew1, simd_sum(a01), t1_0); t2_0 = fma(ew2, simd_sum(a02), t2_0); \
                t0_1 = fma(ew0, simd_sum(a10), t0_1); t1_1 = fma(ew1, simd_sum(a11), t1_1); t2_1 = fma(ew2, simd_sum(a12), t2_1); \
                t0_2 = fma(ew0, simd_sum(a20), t0_2); t1_2 = fma(ew1, simd_sum(a21), t1_2); t2_2 = fma(ew2, simd_sum(a22), t2_2); \
                t0_3 = fma(ew0, simd_sum(a30), t0_3); t1_3 = fma(ew1, simd_sum(a31), t1_3); t2_3 = fma(ew2, simd_sum(a32), t2_3); \
            }                                                                                          \
        }                                                                                              \
        if (lane == 0) {                                                                               \
            sg_sum[sgid][0] = t0_0; sg_sum[sgid][1] = t0_1; sg_sum[sgid][2]  = t0_2; sg_sum[sgid][3]  = t0_3; \
            sg_sum[sgid][4] = t1_0; sg_sum[sgid][5] = t1_1; sg_sum[sgid][6]  = t1_2; sg_sum[sgid][7]  = t1_3; \
            sg_sum[sgid][8] = t2_0; sg_sum[sgid][9] = t2_1; sg_sum[sgid][10] = t2_2; sg_sum[sgid][11] = t2_3; \
        }                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        if (sgid < 3u && lane < n_rem) {                                                               \
            float total = 0.0f;                                                                        \
            uint col = sgid * 4u + lane;                                                               \
            for (uint s = 0; s < 8u; ++s) total += sg_sum[s][col];                                     \
            Y[size_t(sgid) * size_t(p.N) + row0 + lane] = total;                                       \
        }                                                                                              \
    }                                                                                                  \
}

DEFINE_QUANT_KERNELS(f32,     1024u,          decode8_f32,     dot8_f32,           unpack8_f32,           load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(f16,     512u,           decode8_f16,     dot8_f16,           unpack8_f16,           load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(bf16,    512u,           decode8_bf16,    dot8_bf16,          unpack8_bf16,          load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(q8_0,    (8u * 34u),     decode8_q8_0,    dot8_q8_0,          unpack8_q8_0,          load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(q4_k,    BS_Q4_K,        decode8_q4_k,    dot8_q4_k,          unpack8_q4_k,          load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(q5_k,    BS_Q5_K,        decode8_q5_k,    dot8_q5_k,          unpack8_q5_k,          load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(q6_k,    BS_Q6_K,        decode8_q6_k,    dot8_q6_k,          unpack8_q6_k,          load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq4_nl,  (8u * 18u),     decode8_iq4_nl,  dot8_iq4_nl,        unpack8_iq4_nl,        load_x8_split32, load_x4_split32, TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq4_xs,  BS_IQ4_XS,      decode8_iq4_xs,  dot8_iq4_xs,        unpack8_iq4_xs,        load_x8_split32, load_x4_split32, TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq3_xxs, BS_IQ3_XXS,     decode8_iq3_xxs, DOT8_IQ3_XXS_TG,    UNPACK8_IQ3_XXS_TG,    load_x8_contig,  load_x4_contig,  TG_SETUP_IQ3_XXS)
DEFINE_QUANT_KERNELS(iq3_s,   BS_IQ3_S,       decode8_iq3_s,   dot8_iq3_s,         unpack8_iq3_s,         load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq2_xxs, BS_IQ2_XXS,     decode8_iq2_xxs, dot8_iq2_xxs,       unpack8_iq2_xxs,       load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq2_xs,  BS_IQ2_XS,      decode8_iq2_xs,  dot8_iq2_xs,        unpack8_iq2_xs,        load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq2_s,   BS_IQ2_S,       decode8_iq2_s,   dot8_iq2_s,         unpack8_iq2_s,         load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq1_s,   BS_IQ1_S,       decode8_iq1_s,   dot8_iq1_s,         unpack8_iq1_s,         load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_QUANT_KERNELS(iq1_m,   BS_IQ1_M,       decode8_iq1_m,   dot8_iq1_m,         unpack8_iq1_m,         load_x8_contig,  load_x4_contig,  TG_SETUP_NONE)

// ---------------- Expert-major grouped MoE (large-T prefill) ----------------
// Metadata layout (uint32, produced by moe_build_expert_groups):
//   meta[0] = n_uniq, meta[1] = n_entries, meta[2] = entry_base, meta[3] = 0
//   record u at 4 + u*4: [0]=eid, [1]=count, [2]=entry offset, [3]=0
//   entry list at entry_base + i: (token << 8) | slot
// Unlike the M<=4 grouped path, these kernels tolerate arbitrary token counts and
// pop<3 expert groups; each weight block is unpacked once and reused across up to
// four tokens that selected the same expert.

#define DEFINE_MOE_GROUPED_X(NAME, STEP_BYTES, UNPACK8_FN, LOAD_X4_FN, TG_SETUP)                       \
kernel void moe_gate_up_swiglu_x_##NAME(                                                               \
    const device float* X            [[buffer(0)]],                                                    \
    const device uint8_t* W_gate     [[buffer(1)]],                                                    \
    const device uint8_t* W_up       [[buffer(2)]],                                                    \
    const device uint32_t* meta      [[buffer(3)]],                                                    \
    device float* Y_act              [[buffer(4)]],                                                    \
    constant MoeGemvParams& p        [[buffer(5)]],                                                    \
    uint3 tgid                       [[threadgroup_position_in_grid]],                                 \
    uint  sgid                       [[simdgroup_index_in_threadgroup]],                               \
    uint  lane                       [[thread_index_in_simdgroup]])                                    \
{                                                                                                      \
    TG_SETUP(128u)                                                                                     \
    uint u = tgid.y;                                                                                   \
    if (u >= meta[0]) return;                                                                          \
    uint row0 = tgid.x * 8u + sgid * 2u;                                                               \
    if (row0 >= p.N) return;                                                                           \
    bool has1 = (row0 + 1u) < p.N;                                                                     \
    uint eid   = meta[4u + u * 4u + 0u];                                                               \
    uint cnt   = meta[4u + u * 4u + 1u];                                                               \
    uint off   = meta[4u + u * 4u + 2u];                                                               \
    uint ebase = meta[2u];                                                                             \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    size_t w_off0 = size_t(eid) * size_t(p.expert_stride_bytes) + size_t(row0) * row_bytes;            \
    const device uint8_t* wg0 = W_gate + w_off0;                                                       \
    const device uint8_t* wu0 = W_up   + w_off0;                                                       \
    const device uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;                                        \
    const device uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;                                        \
    for (uint c = 0; c < cnt; c += 4u) {                                                               \
        uint nt = min(4u, cnt - c);                                                                    \
        uint tok[4]; uint slot[4];                                                                     \
        for (uint j = 0; j < 4u; ++j) {                                                                \
            uint e = (j < nt) ? meta[ebase + off + c + j] : 0u;                                        \
            tok[j] = e >> 8; slot[j] = e & 0xFFu;                                                      \
        }                                                                                              \
        float ag0[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                       \
        float au0[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                       \
        float ag1[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                       \
        float au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                       \
        for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                      \
            float4 xv0[4], xv1[4]; float sx[4];                                                        \
            for (uint j = 0; j < 4u; ++j) {                                                            \
                const device float* xp = X + (size_t(tok[j]) * size_t(p.K)) + k0;                      \
                LOAD_X4_FN(xp, lane, xv0[j], xv1[j]);                                                  \
                sx[j] = sum_x8(xv0[j], xv1[j]);                                                        \
            }                                                                                          \
            size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                              \
            float4 ww0, ww1; float sc, nm;                                                             \
            UNPACK8_FN(wg0 + coff, lane, ww0, ww1, sc, nm);                                            \
            for (uint j = 0; j < 4u; ++j) if (j < nt) ag0[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
            UNPACK8_FN(wu0 + coff, lane, ww0, ww1, sc, nm);                                            \
            for (uint j = 0; j < 4u; ++j) if (j < nt) au0[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
            if (has1) {                                                                                \
                UNPACK8_FN(wg1 + coff, lane, ww0, ww1, sc, nm);                                        \
                for (uint j = 0; j < 4u; ++j) if (j < nt) ag1[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
                UNPACK8_FN(wu1 + coff, lane, ww0, ww1, sc, nm);                                        \
                for (uint j = 0; j < 4u; ++j) if (j < nt) au1[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
            }                                                                                          \
        }                                                                                              \
        for (uint j = 0; j < 4u; ++j) {                                                                \
            if (j >= nt) break;                                                                        \
            float sg0 = simd_sum(ag0[j]);                                                              \
            float su0 = simd_sum(au0[j]);                                                              \
            float sg1 = has1 ? simd_sum(ag1[j]) : 0.0f;                                                \
            float su1 = has1 ? simd_sum(au1[j]) : 0.0f;                                                \
            if (lane == 0) {                                                                           \
                size_t yb = (size_t(tok[j]) * p.top_k + slot[j]) * size_t(p.N) + row0;                 \
                Y_act[yb] = (sg0 / (1.0f + exp(-sg0))) * su0;                                          \
                if (has1) Y_act[yb + 1u] = (sg1 / (1.0f + exp(-sg1))) * su1;                           \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}                                                                                                      \
                                                                                                       \
kernel void moe_down_slots_x_##NAME(                                                                   \
    const device float* X            [[buffer(0)]],                                                    \
    const device uint8_t* W          [[buffer(1)]],                                                    \
    const device uint32_t* meta      [[buffer(2)]],                                                    \
    device float* Yslots             [[buffer(3)]],                                                    \
    constant MoeGemvParams& p        [[buffer(4)]],                                                    \
    uint2 tgid                       [[threadgroup_position_in_grid]],                                 \
    uint  sgid                       [[simdgroup_index_in_threadgroup]],                               \
    uint  lane                       [[thread_index_in_simdgroup]])                                    \
{                                                                                                      \
    TG_SETUP(256u)                                                                                     \
    uint row0 = tgid.x * 4u;                                                                           \
    if (row0 >= p.N) return;                                                                           \
    uint n_rem = min(4u, p.N - row0);                                                                  \
    size_t row_bytes = (size_t(p.K) * (STEP_BYTES)) >> 8;                                              \
    uint n_uniq = meta[0];                                                                             \
    uint ebase  = meta[2];                                                                             \
    for (uint u = sgid; u < n_uniq; u += 8u) {                                                         \
        uint eid = meta[4u + u * 4u + 0u];                                                             \
        uint cnt = meta[4u + u * 4u + 1u];                                                             \
        uint off = meta[4u + u * 4u + 2u];                                                             \
        size_t w_off0 = size_t(eid) * size_t(p.expert_stride_bytes) + size_t(row0) * row_bytes;        \
        const device uint8_t* w0 = W + w_off0;                                                         \
        const device uint8_t* w1 = (n_rem > 1u) ? (w0 + row_bytes) : w0;                               \
        const device uint8_t* w2 = (n_rem > 2u) ? (w1 + row_bytes) : w0;                               \
        const device uint8_t* w3 = (n_rem > 3u) ? (w2 + row_bytes) : w0;                               \
        for (uint c = 0; c < cnt; c += 4u) {                                                           \
            uint nt = min(4u, cnt - c);                                                                \
            uint tok[4]; uint slot[4];                                                                 \
            for (uint j = 0; j < 4u; ++j) {                                                            \
                uint e = (j < nt) ? meta[ebase + off + c + j] : 0u;                                    \
                tok[j] = e >> 8; slot[j] = e & 0xFFu;                                                  \
            }                                                                                          \
            float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                    \
            float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                    \
            float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                    \
            float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                    \
            for (uint k0 = 0; k0 < p.K; k0 += 256u) {                                                  \
                float4 xv0[4], xv1[4]; float sx[4];                                                    \
                for (uint j = 0; j < 4u; ++j) {                                                        \
                    const device float* xp = X + ((size_t(tok[j]) * p.top_k + slot[j]) * size_t(p.K)) + k0; \
                    LOAD_X4_FN(xp, lane, xv0[j], xv1[j]);                                              \
                    sx[j] = sum_x8(xv0[j], xv1[j]);                                                    \
                }                                                                                      \
                size_t coff = size_t(k0 >> 8) * (STEP_BYTES);                                          \
                float4 ww0, ww1; float sc, nm;                                                         \
                UNPACK8_FN(w0 + coff, lane, ww0, ww1, sc, nm);                                         \
                for (uint j = 0; j < 4u; ++j) if (j < nt) a0[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
                if (n_rem > 1u) {                                                                      \
                    UNPACK8_FN(w1 + coff, lane, ww0, ww1, sc, nm);                                     \
                    for (uint j = 0; j < 4u; ++j) if (j < nt) a1[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
                }                                                                                      \
                if (n_rem > 2u) {                                                                      \
                    UNPACK8_FN(w2 + coff, lane, ww0, ww1, sc, nm);                                     \
                    for (uint j = 0; j < 4u; ++j) if (j < nt) a2[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
                }                                                                                      \
                if (n_rem > 3u) {                                                                      \
                    UNPACK8_FN(w3 + coff, lane, ww0, ww1, sc, nm);                                     \
                    for (uint j = 0; j < 4u; ++j) if (j < nt) a3[j] += eval_unpack8(ww0, ww1, sc, nm, xv0[j], xv1[j], sx[j]); \
                }                                                                                      \
            }                                                                                          \
            for (uint j = 0; j < 4u; ++j) {                                                            \
                if (j >= nt) break;                                                                    \
                float s0 = simd_sum(a0[j]);                                                            \
                float s1 = (n_rem > 1u) ? simd_sum(a1[j]) : 0.0f;                                      \
                float s2 = (n_rem > 2u) ? simd_sum(a2[j]) : 0.0f;                                      \
                float s3 = (n_rem > 3u) ? simd_sum(a3[j]) : 0.0f;                                      \
                if (lane == 0) {                                                                       \
                    size_t yb = (size_t(tok[j]) * p.top_k + slot[j]) * size_t(p.N) + row0;             \
                    Yslots[yb] = s0;                                                                   \
                    if (n_rem > 1u) Yslots[yb + 1u] = s1;                                              \
                    if (n_rem > 2u) Yslots[yb + 2u] = s2;                                              \
                    if (n_rem > 3u) Yslots[yb + 3u] = s3;                                              \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}

DEFINE_MOE_GROUPED_X(f32,     1024u,          unpack8_f32,     load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(f16,     512u,           unpack8_f16,     load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(bf16,    512u,           unpack8_bf16,    load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(q8_0,    (8u * 34u),     unpack8_q8_0,    load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(q4_k,    BS_Q4_K,        unpack8_q4_k,    load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(q5_k,    BS_Q5_K,        unpack8_q5_k,    load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(q6_k,    BS_Q6_K,        unpack8_q6_k,    load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq4_nl,  (8u * 18u),     unpack8_iq4_nl,  load_x4_split32, TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq4_xs,  BS_IQ4_XS,      unpack8_iq4_xs,  load_x4_split32, TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq3_xxs, BS_IQ3_XXS,     UNPACK8_IQ3_XXS_TG, load_x4_contig, TG_SETUP_IQ3_XXS)
DEFINE_MOE_GROUPED_X(iq3_s,   BS_IQ3_S,       unpack8_iq3_s,   load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq2_xxs, BS_IQ2_XXS,     unpack8_iq2_xxs, load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq2_xs,  BS_IQ2_XS,      unpack8_iq2_xs,  load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq2_s,   BS_IQ2_S,       unpack8_iq2_s,   load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq1_s,   BS_IQ1_S,       unpack8_iq1_s,   load_x4_contig,  TG_SETUP_NONE)
DEFINE_MOE_GROUPED_X(iq1_m,   BS_IQ1_M,       unpack8_iq1_m,   load_x4_contig,  TG_SETUP_NONE)

// ---------------- T=8 verify GEMV, 16 rows per threadgroup ----------------
// The M>=5 path (gemv_m8_2r) gives a threadgroup 8 output rows and reserves 8
// M-slots of X registers plus 8 accumulator slots per row pair for M<=8, so at
// the T=8 verify width it already pays for 8 rows but only 2 per simdgroup.
// This kernel gives a threadgroup 16 output rows (4 simdgroups x 4 rows) and
// loads the 8 rows of X into registers once per 256-element K chunk.
// Live state per thread: 16 float4 of X + 32 accumulators. The per-output
// accumulation order matches gemv_m*_2r (same 256-K chunks, same lane->element
// map, same simd_sum).
// Only Q8_0 and Q6_K are instantiated. Preconditions: M <= GEMV_M8_MAXM,
// K % 256 == 0.
#define GEMV_M8_MAXM 8u
#define GEMV_M8_SGS 4u
#define GEMV_M8_ROWS_PER_SG 4u
#define GEMV_M8_ROWS (GEMV_M8_SGS * GEMV_M8_ROWS_PER_SG)

struct GemvM8UnpackQ8_0 {
    static inline void apply(const device uint8_t* blk, uint lane,
                             thread float4& w0, thread float4& w1,
                             thread float& sc, thread float& nm) {
        unpack8_q8_0(blk, lane, w0, w1, sc, nm);
    }
};

struct GemvM8UnpackQ6_K {
    static inline void apply(const device uint8_t* blk, uint lane,
                             thread float4& w0, thread float4& w1,
                             thread float& sc, thread float& nm) {
        unpack8_q6_k(blk, lane, w0, w1, sc, nm);
    }
};

template <uint STEP_BYTES, typename UNPACK>
inline void gemv_m8_body(const device float* X, const device uint8_t* W,
                         device float* Y, constant GemvParams& p,
                         uint tgid, uint sgid, uint lane) {
    constexpr uint MAXM = GEMV_M8_MAXM;
    const uint M = min(p.M, MAXM);
    const uint row0 = tgid * GEMV_M8_ROWS + sgid * GEMV_M8_ROWS_PER_SG;
    const size_t row_bytes = (size_t(p.K) * STEP_BYTES) >> 8;
    const device uint8_t* w_rows = W + size_t(row0) * row_bytes;

    float acc[GEMV_M8_ROWS_PER_SG][MAXM];
#pragma unroll
    for (uint r = 0; r < GEMV_M8_ROWS_PER_SG; ++r)
#pragma unroll
        for (uint m = 0; m < MAXM; ++m) acc[r][m] = 0.0f;

    const uint xstride = p.K >> 2; // float4s per X row
    for (uint k0 = 0; k0 < p.K; k0 += 256u) {
        const device float4* xp = (const device float4*)(X + k0 + lane * 8u);
        float4 xv0[MAXM], xv1[MAXM];
        float sx[MAXM];
#pragma unroll
        for (uint m = 0; m < MAXM; ++m) {
            if (m < M) {
                xv0[m] = xp[size_t(m) * xstride];
                xv1[m] = xp[size_t(m) * xstride + 1u];
                sx[m] = sum_x8(xv0[m], xv1[m]);
            }
        }
        const device uint8_t* kblk = w_rows + size_t(k0 >> 8) * STEP_BYTES;
#pragma unroll
        for (uint r = 0; r < GEMV_M8_ROWS_PER_SG; ++r) {
            if (row0 + r < p.N) {
                float4 ww0, ww1; float sc, nm;
                UNPACK::apply(kblk + size_t(r) * row_bytes, lane, ww0, ww1, sc, nm);
#pragma unroll
                for (uint m = 0; m < MAXM; ++m)
                    if (m < M) acc[r][m] += eval_unpack8(ww0, ww1, sc, nm, xv0[m], xv1[m], sx[m]);
            }
        }
    }

#pragma unroll
    for (uint r = 0; r < GEMV_M8_ROWS_PER_SG; ++r) {
        if (row0 + r < p.N) {
#pragma unroll
            for (uint m = 0; m < MAXM; ++m) {
                if (m < M) {
                    float s = simd_sum(acc[r][m]);
                    if (lane == 0) Y[size_t(m) * size_t(p.N) + row0 + r] = s;
                }
            }
        }
    }
}

#define DEFINE_GEMV_M8_16R(NAME, STEP_BYTES, UNPACK_T)                          \
kernel void gemv_m8_16r_##NAME(                                                 \
    const device float* X   [[buffer(0)]],                                      \
    const device uint8_t* W [[buffer(1)]],                                      \
    device float* Y         [[buffer(2)]],                                      \
    constant GemvParams& p  [[buffer(3)]],                                      \
    uint  tgid              [[threadgroup_position_in_grid]],                   \
    uint  sgid              [[simdgroup_index_in_threadgroup]],                 \
    uint  lane              [[thread_index_in_simdgroup]])                      \
{                                                                               \
    gemv_m8_body<(STEP_BYTES), UNPACK_T>(X, W, Y, p, tgid, sgid, lane);         \
}

DEFINE_GEMV_M8_16R(q8_0, 8u * 34u, GemvM8UnpackQ8_0)
DEFINE_GEMV_M8_16R(q6_k, BS_Q6_K,  GemvM8UnpackQ6_K)
