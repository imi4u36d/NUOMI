#include "nuomi/quant.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nuomi {

namespace {

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

inline int nearest_int(float fval) {
    return static_cast<int>(std::lround(fval));
}

inline int best_index_iq4nl(float x) {
    int best = 0;
    float best_d = std::fabs(x - static_cast<float>(kvalues_iq4nl[0]));
    for (int i = 1; i < 16; ++i) {
        float d = std::fabs(x - static_cast<float>(kvalues_iq4nl[i]));
        if (d < best_d) {
            best_d = d;
            best = i;
        }
    }
    return best;
}

// Helper for quantizing into grid-based IQ formats (IQ2/IQ3/IQ1) cleanly
template <typename GridT>
int find_best_grid_with_signs(const float* v8, float scale, const GridT* grid, int ngrid,
                              int n_per_grid, uint8_t& out_signs, bool use_signed_grid) {
    int best_idx = 0;
    float best_err = std::numeric_limits<float>::max();
    uint8_t signs = 0;
    float abs_v[8];
    for (int j = 0; j < n_per_grid; ++j) {
        if (!use_signed_grid && v8[j] < 0.0f) {
            signs |= static_cast<uint8_t>(kmask_iq2xs[j]);
            abs_v[j] = -v8[j];
        } else {
            abs_v[j] = v8[j];
        }
    }
    // Note: for IQ2_XXS/IQ2_XS/IQ3_XXS only 128 valid sign combinations exist (ksigns_iq2xs).
    // Here we search the grid directly against abs_v (or raw v8 for signed grid).
    for (int idx = 0; idx < ngrid; ++idx) {
        const auto* g = reinterpret_cast<const uint8_t*>(&grid[idx]);
        const auto* gs = reinterpret_cast<const int8_t*>(&grid[idx]);
        float err = 0.0f;
        for (int j = 0; j < n_per_grid; ++j) {
            float gv = use_signed_grid ? static_cast<float>(gs[j]) : static_cast<float>(g[j]);
            float diff = abs_v[j] - scale * gv;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_idx = idx;
        }
    }
    out_signs = signs;
    return best_idx;
}

// Find closest entry in ksigns_iq2xs[128] for a desired 8-bit sign mask
uint8_t find_closest_ksign_idx(uint8_t target_mask) {
    for (uint8_t i = 0; i < 128; ++i) {
        if (ksigns_iq2xs[i] == target_mask) return i;
    }
    // Exact parity flip: if odd parity, flip bit 7 so parity becomes even (all 128 entries have even parity!)
    uint8_t adjusted = target_mask ^ 0x80u;
    for (uint8_t i = 0; i < 128; ++i) {
        if (ksigns_iq2xs[i] == adjusted) return i;
    }
    return 0;
}

} // namespace

void dequantize_row(GGMLType t, const void* src, float* dst, int64_t n) {
    switch (t) {
        case GGMLType::F32: {
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            break;
        }
        case GGMLType::F16: {
            const auto* s = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(s[i]);
            break;
        }
        case GGMLType::BF16: {
            const auto* s = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(s[i]);
            break;
        }
        case GGMLType::Q8_0: {
            assert(n % QK8_0 == 0);
            const int64_t nb = n / QK8_0;
            const auto* x = static_cast<const block_q8_0*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                for (int j = 0; j < QK8_0; ++j) {
                    dst[i * QK8_0 + j] = d * static_cast<float>(x[i].qs[j]);
                }
            }
            break;
        }
        case GGMLType::Q2_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_q2_K*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d   = fp16_to_fp32(x[i].d);
                const float min = fp16_to_fp32(x[i].dmin);
                const uint8_t* q = x[i].qs;
                int is = 0;
                for (int n2 = 0; n2 < QK_K; n2 += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = x[i].scales[is++];
                        float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *dst++ = dl * ((q[l] >> shift) & 3) - ml;
                        sc = x[i].scales[is++];
                        dl = d * (sc & 0xF), ml = min * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *dst++ = dl * ((q[l + 16] >> shift) & 3) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            break;
        }
        case GGMLType::Q3_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_q3_K*>(src);
            const uint32_t kmask1 = 0x03030303u;
            const uint32_t kmask2 = 0x0f0f0f0fu;
            for (int64_t i = 0; i < nb; ++i) {
                const float d_all = fp16_to_fp32(x[i].d);
                uint32_t aux[4];
                std::memcpy(aux, x[i].scales, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
                const uint8_t* q = x[i].qs;
                const uint8_t* hm = x[i].hmask;
                int is = 0;
                uint8_t m = 1;
                for (int n2 = 0; n2 < QK_K; n2 += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * (scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *dst++ = dl * (((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        }
                        dl = d_all * (scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *dst++ = dl * (((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                        }
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            break;
        }
        case GGMLType::Q4_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_q4_K*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* q = x[i].qs;
                const float d   = fp16_to_fp32(x[i].d);
                const float min = fp16_to_fp32(x[i].dmin);
                int is = 0;
                uint8_t sc = 0, m = 0;
                for (int j = 0; j < QK_K; j += 64) {
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) *dst++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *dst++ = d2 * (q[l] >> 4)  - m2;
                    q += 32;
                    is += 2;
                }
            }
            break;
        }
        case GGMLType::Q5_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_q5_K*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* ql = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const float d   = fp16_to_fp32(x[i].d);
                const float min = fp16_to_fp32(x[i].dmin);
                int is = 0;
                uint8_t sc = 0, m = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < QK_K; j += 64) {
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) *dst++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *dst++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            break;
        }
        case GGMLType::Q6_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_q6_K*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* ql = x[i].ql;
                const uint8_t* qh = x[i].qh;
                const int8_t*  sc = x[i].scales;
                for (int n2 = 0; n2 < QK_K; n2 += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        dst[l +  0] = d * sc[is + 0] * q1;
                        dst[l + 32] = d * sc[is + 2] * q2;
                        dst[l + 64] = d * sc[is + 4] * q3;
                        dst[l + 96] = d * sc[is + 6] * q4;
                    }
                    dst += 128;
                    ql  += 64;
                    qh  += 32;
                    sc  += 8;
                }
            }
            break;
        }
        case GGMLType::IQ4_NL: {
            assert(n % QK4_NL == 0);
            const int64_t nb = n / QK4_NL;
            const auto* x = static_cast<const block_iq4_nl*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                for (int j = 0; j < QK4_NL / 2; ++j) {
                    dst[j + 0]          = d * kvalues_iq4nl[x[i].qs[j] & 0xF];
                    dst[j + QK4_NL / 2] = d * kvalues_iq4nl[x[i].qs[j] >> 4];
                }
                dst += QK4_NL;
            }
            break;
        }
        case GGMLType::IQ4_XS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq4_xs*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                                   (((x[i].scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * (ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        dst[j +  0] = dl * kvalues_iq4nl[qs[j] & 0xF];
                        dst[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
                    }
                    dst += 32;
                    qs  += 16;
                }
            }
            break;
        }
        case GGMLType::IQ2_XXS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq2_xxs*>(src);
            uint32_t aux32[2];
            const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    std::memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
                    const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(&iq2xxs_grid[aux8[l]]);
                        const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j) {
                            dst[j] = db * grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                        dst += 8;
                    }
                }
            }
            break;
        }
        case GGMLType::IQ2_XS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq2_xs*>(src);
            float db[2];
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    db[0] = d * (0.5f + (x[i].scales[ib32] & 0xF)) * 0.25f;
                    db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t qv = x[i].qs[4 * ib32 + l];
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(&iq2xs_grid[qv & 511]);
                        const uint8_t signs = ksigns_iq2xs[qv >> 9];
                        for (int j = 0; j < 8; ++j) {
                            dst[j] = db[l / 2] * grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                        dst += 8;
                    }
                }
            }
            break;
        }
        case GGMLType::IQ2_S: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq2_s*>(src);
            float db[2];
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const uint8_t* signs = qs + QK_K / 8;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    db[0] = d * (0.5f + (x[i].scales[ib32] & 0xF)) * 0.25f;
                    db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = db[l / 2];
                        const uint32_t gidx = qs[l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(&iq2s_grid[gidx]);
                        for (int j = 0; j < 8; ++j) {
                            dst[j] = dl * grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                        dst += 8;
                    }
                    qs += 4;
                    signs += 4;
                }
            }
            break;
        }
        case GGMLType::IQ3_XXS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq3_xxs*>(src);
            uint32_t aux32;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* scales_and_signs = qs + QK_K / 4;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
                    const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&iq3xxs_grid[qs[2 * l + 0]]);
                        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&iq3xxs_grid[qs[2 * l + 1]]);
                        for (int j = 0; j < 4; ++j) {
                            dst[j + 0] = db * grid1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                            dst[j + 4] = db * grid2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                        }
                        dst += 8;
                    }
                    qs += 8;
                }
            }
            break;
        }
        case GGMLType::IQ3_S: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq3_s*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const uint8_t* signs = x[i].signs;
                for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                    const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xF));
                    const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >>  4));
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u);
                        const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u);
                        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&iq3s_grid[g1]);
                        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&iq3s_grid[g2]);
                        for (int j = 0; j < 4; ++j) {
                            dst[j + 0] = db1 * grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                            dst[j + 4] = db1 * grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                        }
                        dst += 8;
                    }
                    qs += 8;
                    signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u);
                        const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u);
                        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&iq3s_grid[g1]);
                        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&iq3s_grid[g2]);
                        for (int j = 0; j < 4; ++j) {
                            dst[j + 0] = db2 * grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                            dst[j + 4] = db2 * grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                        }
                        dst += 8;
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
            break;
        }
        case GGMLType::IQ1_S: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq1_s*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t*  qs = x[i].qs;
                const uint16_t* qh = x[i].qh;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
                    const float delta = (qh[ib] & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = qs[l] | (((qh[ib] >> (3 * l)) & 7u) << 8);
                        const int8_t* grid = reinterpret_cast<const int8_t*>(&iq1s_grid[gidx]);
                        for (int j = 0; j < 8; ++j) {
                            dst[j] = dl * (static_cast<float>(grid[j]) + delta);
                        }
                        dst += 8;
                    }
                    qs += 4;
                }
            }
            break;
        }
        case GGMLType::IQ1_M: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            const auto* x = static_cast<const block_iq1_m*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                uint16_t sc[4];
                std::memcpy(sc, x[i].scales, sizeof(sc));
                const uint16_t d16 = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = fp16_to_fp32(d16);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
                    const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
                    uint16_t idx[4] = {
                        static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700u)),
                        static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700u)),
                    };
                    float delta[4] = {
                        (qh[0] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
                        (qh[0] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
                        (qh[1] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
                        (qh[1] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
                    };
                    for (int l = 0; l < 2; ++l) {
                        const int8_t* grid = reinterpret_cast<const int8_t*>(&iq1s_grid[idx[l]]);
                        for (int j = 0; j < 8; ++j) dst[j] = dl1 * (static_cast<float>(grid[j]) + delta[l]);
                        dst += 8;
                    }
                    for (int l = 2; l < 4; ++l) {
                        const int8_t* grid = reinterpret_cast<const int8_t*>(&iq1s_grid[idx[l]]);
                        for (int j = 0; j < 8; ++j) dst[j] = dl2 * (static_cast<float>(grid[j]) + delta[l]);
                        dst += 8;
                    }
                    qs += 4;
                    qh += 2;
                }
            }
            break;
        }
        default:
            throw std::runtime_error(std::string("dequantize_row unsupported type: ") + ggml_type_name(t));
    }
}

float vec_dot_f32(GGMLType t, const void* w_row, const float* x, int64_t n) {
    if (t == GGMLType::F32) {
        const float* w = static_cast<const float*>(w_row);
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(w[i]) * static_cast<double>(x[i]);
        return static_cast<float>(acc);
    }
    thread_local std::vector<float> tmp;
    if (static_cast<int64_t>(tmp.size()) < n) tmp.resize(static_cast<size_t>(n));
    dequantize_row(t, w_row, tmp.data(), n);
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(tmp[i]) * static_cast<double>(x[i]);
    return static_cast<float>(acc);
}

void gemm_cpu_ref(GGMLType t, const float* X, const void* W, float* Y,
                  int64_t M, int64_t N, int64_t K) {
    const size_t w_stride = ggml_row_size(t, K);
    const uint8_t* W_bytes = static_cast<const uint8_t*>(W);
    std::vector<float> row_f32(static_cast<size_t>(K));
    for (int64_t n = 0; n < N; ++n) {
        dequantize_row(t, W_bytes + n * w_stride, row_f32.data(), K);
        for (int64_t m = 0; m < M; ++m) {
            const float* xm = X + m * K;
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += static_cast<double>(row_f32[k]) * static_cast<double>(xm[k]);
            }
            Y[m * N + n] = static_cast<float>(acc);
        }
    }
}

void quantize_row(GGMLType t, const float* src, void* dst, int64_t n) {
    switch (t) {
        case GGMLType::F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            return;
        case GGMLType::F16: {
            auto* d = static_cast<uint16_t*>(dst);
            for (int64_t i = 0; i < n; ++i) d[i] = fp32_to_fp16(src[i]);
            return;
        }
        case GGMLType::BF16: {
            auto* d = static_cast<uint16_t*>(dst);
            for (int64_t i = 0; i < n; ++i) d[i] = fp32_to_bf16(src[i]);
            return;
        }
        case GGMLType::Q8_0: {
            assert(n % QK8_0 == 0);
            const int64_t nb = n / QK8_0;
            auto* y = static_cast<block_q8_0*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                float amax = 0.0f;
                for (int j = 0; j < QK8_0; ++j) amax = std::max(amax, std::fabs(src[i * QK8_0 + j]));
                const float d = amax / 127.0f;
                const float id = d ? 1.0f / d : 0.0f;
                y[i].d = fp32_to_fp16(d);
                for (int j = 0; j < QK8_0; ++j) {
                    int q = std::clamp(nearest_int(src[i * QK8_0 + j] * id), -127, 127);
                    y[i].qs[j] = static_cast<int8_t>(q);
                }
            }
            return;
        }
        case GGMLType::IQ4_NL: {
            assert(n % QK4_NL == 0);
            const int64_t nb = n / QK4_NL;
            auto* y = static_cast<block_iq4_nl*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK4_NL;
                float amax = 0.0f;
                for (int j = 0; j < QK4_NL; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const float d = amax / 127.0f;
                const float id = d ? 1.0f / d : 0.0f;
                y[i].d = fp32_to_fp16(d);
                for (int j = 0; j < QK4_NL / 2; ++j) {
                    int i0 = best_index_iq4nl(xb[j + 0] * id);
                    int i1 = best_index_iq4nl(xb[j + QK4_NL / 2] * id);
                    y[i].qs[j] = static_cast<uint8_t>(i0 | (i1 << 4));
                }
            }
            return;
        }
        case GGMLType::IQ4_XS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq4_xs*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float s_max[8] = {};
                float max_s = 0.0f;
                for (int ib = 0; ib < 8; ++ib) {
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[ib * 32 + j]));
                    s_max[ib] = amax / 113.0f;
                    max_s = std::max(max_s, s_max[ib]);
                }
                const float d = max_s / 31.0f;
                y[i].d = fp32_to_fp16(d);
                y[i].scales_h = 0;
                std::memset(y[i].scales_l, 0, sizeof(y[i].scales_l));
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = d > 0 ? std::clamp(nearest_int(s_max[ib] / d) + 32, 32, 63) : 32;
                    if (ls == 32 && s_max[ib] > 0) ls = 33;
                    y[i].scales_l[ib / 2] |= static_cast<uint8_t>((ls & 0xF) << (4 * (ib % 2)));
                    y[i].scales_h |= static_cast<uint16_t>(((ls >> 4) & 3) << (2 * ib));
                    const float dl = d * (ls - 32);
                    const float idl = dl ? 1.0f / dl : 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        int i0 = best_index_iq4nl(xb[ib * 32 + j] * idl);
                        int i1 = best_index_iq4nl(xb[ib * 32 + j + 16] * idl);
                        y[i].qs[ib * 16 + j] = static_cast<uint8_t>(i0 | (i1 << 4));
                    }
                }
            }
            return;
        }
        case GGMLType::Q4_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_q4_K*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float scales[8], mins[8], max_sc = 0, max_mn = 0;
                for (int j = 0; j < 8; ++j) {
                    float vmin = xb[j * 32], vmax = xb[j * 32];
                    for (int l = 1; l < 32; ++l) {
                        vmin = std::min(vmin, xb[j * 32 + l]);
                        vmax = std::max(vmax, xb[j * 32 + l]);
                    }
                    vmin = std::min(0.0f, vmin);
                    scales[j] = (vmax - vmin) / 15.0f;
                    mins[j] = -vmin;
                    max_sc = std::max(max_sc, scales[j]);
                    max_mn = std::max(max_mn, mins[j]);
                }
                const float d    = max_sc / 63.0f;
                const float dmin = max_mn / 63.0f;
                y[i].d = fp32_to_fp16(d);
                y[i].dmin = fp32_to_fp16(dmin);
                std::memset(y[i].scales, 0, K_SCALE_SIZE);
                uint8_t ls[8], lm[8];
                for (int j = 0; j < 8; ++j) {
                    ls[j] = d > 0 ? static_cast<uint8_t>(std::clamp(nearest_int(scales[j] / d), 0, 63)) : 0;
                    lm[j] = dmin > 0 ? static_cast<uint8_t>(std::clamp(nearest_int(mins[j] / dmin), 0, 63)) : 0;
                    if (j < 4) {
                        y[i].scales[j] = ls[j];
                        y[i].scales[j + 4] = lm[j];
                    } else {
                        y[i].scales[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
                        y[i].scales[j - 4] |= (ls[j] >> 4) << 6;
                        y[i].scales[j - 0] |= (lm[j] >> 4) << 6;
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    const float d1 = d * ls[2 * j], m1 = dmin * lm[2 * j];
                    const float d2 = d * ls[2 * j + 1], m2 = dmin * lm[2 * j + 1];
                    const float id1 = d1 ? 1.0f / d1 : 0.0f;
                    const float id2 = d2 ? 1.0f / d2 : 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t q1 = static_cast<uint8_t>(std::clamp(nearest_int((xb[j * 64 + l] + m1) * id1), 0, 15));
                        uint8_t q2 = static_cast<uint8_t>(std::clamp(nearest_int((xb[j * 64 + 32 + l] + m2) * id2), 0, 15));
                        y[i].qs[j * 32 + l] = q1 | (q2 << 4);
                    }
                }
            }
            return;
        }
        case GGMLType::Q5_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_q5_K*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float scales[8], mins[8], max_sc = 0, max_mn = 0;
                for (int j = 0; j < 8; ++j) {
                    float vmin = xb[j * 32], vmax = xb[j * 32];
                    for (int l = 1; l < 32; ++l) {
                        vmin = std::min(vmin, xb[j * 32 + l]);
                        vmax = std::max(vmax, xb[j * 32 + l]);
                    }
                    vmin = std::min(0.0f, vmin);
                    scales[j] = (vmax - vmin) / 31.0f;
                    mins[j] = -vmin;
                    max_sc = std::max(max_sc, scales[j]);
                    max_mn = std::max(max_mn, mins[j]);
                }
                const float d    = max_sc / 63.0f;
                const float dmin = max_mn / 63.0f;
                y[i].d = fp32_to_fp16(d);
                y[i].dmin = fp32_to_fp16(dmin);
                std::memset(y[i].scales, 0, K_SCALE_SIZE);
                std::memset(y[i].qh, 0, sizeof(y[i].qh));
                uint8_t ls[8], lm[8];
                for (int j = 0; j < 8; ++j) {
                    ls[j] = d > 0 ? static_cast<uint8_t>(std::clamp(nearest_int(scales[j] / d), 0, 63)) : 0;
                    lm[j] = dmin > 0 ? static_cast<uint8_t>(std::clamp(nearest_int(mins[j] / dmin), 0, 63)) : 0;
                    if (j < 4) {
                        y[i].scales[j] = ls[j];
                        y[i].scales[j + 4] = lm[j];
                    } else {
                        y[i].scales[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
                        y[i].scales[j - 4] |= (ls[j] >> 4) << 6;
                        y[i].scales[j - 0] |= (lm[j] >> 4) << 6;
                    }
                }
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 4; ++j) {
                    const float d1 = d * ls[2 * j], m1 = dmin * lm[2 * j];
                    const float d2 = d * ls[2 * j + 1], m2 = dmin * lm[2 * j + 1];
                    const float id1 = d1 ? 1.0f / d1 : 0.0f;
                    const float id2 = d2 ? 1.0f / d2 : 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        int q1 = std::clamp(nearest_int((xb[j * 64 + l] + m1) * id1), 0, 31);
                        int q2 = std::clamp(nearest_int((xb[j * 64 + 32 + l] + m2) * id2), 0, 31);
                        y[i].qs[j * 32 + l] = static_cast<uint8_t>((q1 & 0xF) | ((q2 & 0xF) << 4));
                        if (q1 & 16) y[i].qh[l] |= u1;
                        if (q2 & 16) y[i].qh[l] |= u2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case GGMLType::Q6_K: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_q6_K*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float scales[16], max_s = 0;
                for (int ib = 0; ib < 16; ++ib) {
                    float amax = 0;
                    for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(xb[ib * 16 + l]));
                    scales[ib] = amax / 31.0f;
                    max_s = std::max(max_s, scales[ib]);
                }
                const float d = max_s / 127.0f;
                y[i].d = fp32_to_fp16(d);
                for (int ib = 0; ib < 16; ++ib) {
                    int isc = d > 0 ? std::clamp(nearest_int(scales[ib] / d), -127, 127) : 0;
                    y[i].scales[ib] = static_cast<int8_t>(isc);
                }
                for (int n2 = 0; n2 < 2; ++n2) {
                    const float* x2 = xb + n2 * 128;
                    uint8_t* ql = y[i].ql + n2 * 64;
                    uint8_t* qh = y[i].qh + n2 * 32;
                    const int8_t* sc = y[i].scales + n2 * 8;
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        float d0 = d * sc[is + 0], d1 = d * sc[is + 2], d2 = d * sc[is + 4], d3 = d * sc[is + 6];
                        int q1 = std::clamp(nearest_int(d0 ? x2[l +  0] / d0 : 0.0f) + 32, 0, 63);
                        int q2 = std::clamp(nearest_int(d1 ? x2[l + 32] / d1 : 0.0f) + 32, 0, 63);
                        int q3 = std::clamp(nearest_int(d2 ? x2[l + 64] / d2 : 0.0f) + 32, 0, 63);
                        int q4 = std::clamp(nearest_int(d3 ? x2[l + 96] / d3 : 0.0f) + 32, 0, 63);
                        ql[l +  0] = static_cast<uint8_t>((q1 & 0xF) | ((q3 & 0xF) << 4));
                        ql[l + 32] = static_cast<uint8_t>((q2 & 0xF) | ((q4 & 0xF) << 4));
                        qh[l]      = static_cast<uint8_t>(((q1 >> 4) << 0) | ((q2 >> 4) << 2) |
                                                          ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
                    }
                }
            }
            return;
        }
        case GGMLType::IQ2_XXS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq2_xxs*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float amax = 0.0f;
                for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(xb[j]));
                // grid max ~8, db = d * (0.5 + sc) * 0.25 -> max db ~ 3.875 * d
                const float d = amax / 12.0f;
                y[i].d = fp32_to_fp16(d);
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    float bmax = 0.0f;
                    for (int j = 0; j < 32; ++j) bmax = std::max(bmax, std::fabs(xb[ib32 * 32 + j]));
                    uint32_t sc = d > 0 ? static_cast<uint32_t>(std::clamp(nearest_int((bmax / 4.0f) / (d * 0.25f) - 0.5f), 0, 15)) : 0;
                    const float db = d * (0.5f + sc) * 0.25f;
                    uint32_t aux32[2] = {0, sc << 28};
                    uint8_t* aux8 = reinterpret_cast<uint8_t*>(aux32);
                    for (int l = 0; l < 4; ++l) {
                        uint8_t smask = 0;
                        int gidx = find_best_grid_with_signs(xb + ib32 * 32 + l * 8, db, iq2xxs_grid, 256, 8, smask, false);
                        aux8[l] = static_cast<uint8_t>(gidx);
                        uint8_t kidx = find_closest_ksign_idx(smask);
                        aux32[1] |= static_cast<uint32_t>(kidx & 127u) << (7 * l);
                    }
                    std::memcpy(y[i].qs + 4 * ib32, aux32, sizeof(aux32));
                }
            }
            return;
        }
        case GGMLType::IQ2_XS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq2_xs*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float amax = 0.0f;
                for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const float d = amax / 12.0f;
                y[i].d = fp32_to_fp16(d);
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    uint8_t sc_pair[2] = {0, 0};
                    for (int h = 0; h < 2; ++h) {
                        float bmax = 0.0f;
                        for (int j = 0; j < 16; ++j) bmax = std::max(bmax, std::fabs(xb[ib32 * 32 + h * 16 + j]));
                        sc_pair[h] = d > 0 ? static_cast<uint8_t>(std::clamp(nearest_int((bmax / 4.0f) / (d * 0.25f) - 0.5f), 0, 15)) : 0;
                    }
                    y[i].scales[ib32] = sc_pair[0] | (sc_pair[1] << 4);
                    for (int l = 0; l < 4; ++l) {
                        const float db = d * (0.5f + sc_pair[l / 2]) * 0.25f;
                        uint8_t smask = 0;
                        int gidx = find_best_grid_with_signs(xb + ib32 * 32 + l * 8, db, iq2xs_grid, 512, 8, smask, false);
                        uint8_t kidx = find_closest_ksign_idx(smask);
                        y[i].qs[4 * ib32 + l] = static_cast<uint16_t>((gidx & 511) | ((kidx & 127) << 9));
                    }
                }
            }
            return;
        }
        case GGMLType::IQ2_S: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq2_s*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float amax = 0.0f;
                for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const float d = amax / 12.0f;
                y[i].d = fp32_to_fp16(d);
                std::memset(y[i].qh, 0, sizeof(y[i].qh));
                uint8_t* qs = y[i].qs;
                uint8_t* signs = qs + QK_K / 8;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    uint8_t sc_pair[2] = {0, 0};
                    for (int h = 0; h < 2; ++h) {
                        float bmax = 0.0f;
                        for (int j = 0; j < 16; ++j) bmax = std::max(bmax, std::fabs(xb[ib32 * 32 + h * 16 + j]));
                        sc_pair[h] = d > 0 ? static_cast<uint8_t>(std::clamp(nearest_int((bmax / 4.0f) / (d * 0.25f) - 0.5f), 0, 15)) : 0;
                    }
                    y[i].scales[ib32] = sc_pair[0] | (sc_pair[1] << 4);
                    for (int l = 0; l < 4; ++l) {
                        const float db = d * (0.5f + sc_pair[l / 2]) * 0.25f;
                        uint8_t smask = 0;
                        int gidx = find_best_grid_with_signs(xb + ib32 * 32 + l * 8, db, iq2s_grid, 1024, 8, smask, false);
                        qs[l] = static_cast<uint8_t>(gidx & 0xFF);
                        signs[l] = smask;
                        y[i].qh[ib32] |= static_cast<uint8_t>(((gidx >> 8) & 3u) << (2 * l));
                    }
                    qs += 4;
                    signs += 4;
                }
            }
            return;
        }
        case GGMLType::IQ3_XXS: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq3_xxs*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float amax = 0.0f;
                for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const float d = amax / 24.0f;
                y[i].d = fp32_to_fp16(d);
                uint8_t* qs = y[i].qs;
                uint8_t* scales_and_signs = qs + QK_K / 4;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    float bmax = 0.0f;
                    for (int j = 0; j < 32; ++j) bmax = std::max(bmax, std::fabs(xb[ib32 * 32 + j]));
                    uint32_t sc = d > 0 ? static_cast<uint32_t>(std::clamp(nearest_int((bmax / 4.0f) / (d * 0.5f) - 0.5f), 0, 15)) : 0;
                    const float db = d * (0.5f + sc) * 0.5f;
                    uint32_t aux32 = sc << 28;
                    for (int l = 0; l < 4; ++l) {
                        const float* v8 = xb + ib32 * 32 + l * 8;
                        uint8_t smask = 0;
                        for (int j = 0; j < 8; ++j) {
                            if (v8[j] < 0.0f) smask |= kmask_iq2xs[j];
                        }
                        uint8_t kidx = find_closest_ksign_idx(smask);
                        uint8_t dummy = 0;
                        float abs_v4_a[4], abs_v4_b[4];
                        for (int j = 0; j < 4; ++j) {
                            abs_v4_a[j] = v8[j + 0] * ((ksigns_iq2xs[kidx] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                            abs_v4_b[j] = v8[j + 4] * ((ksigns_iq2xs[kidx] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                        }
                        // use signed=true trick to prevent double sign flip; grids are unsigned
                        int g1 = find_best_grid_with_signs(abs_v4_a, db, iq3xxs_grid, 256, 4, dummy, false);
                        int g2 = find_best_grid_with_signs(abs_v4_b, db, iq3xxs_grid, 256, 4, dummy, false);
                        qs[2 * l + 0] = static_cast<uint8_t>(g1);
                        qs[2 * l + 1] = static_cast<uint8_t>(g2);
                        aux32 |= static_cast<uint32_t>(kidx & 127u) << (7 * l);
                    }
                    std::memcpy(scales_and_signs + 4 * ib32, &aux32, sizeof(aux32));
                    qs += 8;
                }
            }
            return;
        }
        case GGMLType::IQ3_S: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq3_s*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float amax = 0.0f;
                for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const float d = amax / 120.0f;
                y[i].d = fp32_to_fp16(d);
                std::memset(y[i].qh, 0, sizeof(y[i].qh));
                uint8_t* qs = y[i].qs;
                uint8_t* qh = y[i].qh;
                uint8_t* signs = y[i].signs;
                for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                    float bmax1 = 0, bmax2 = 0;
                    for (int j = 0; j < 32; ++j) {
                        bmax1 = std::max(bmax1, std::fabs(xb[ib32 * 32 + j]));
                        bmax2 = std::max(bmax2, std::fabs(xb[(ib32 + 1) * 32 + j]));
                    }
                    uint8_t sc1 = d > 0 ? static_cast<uint8_t>(std::clamp(nearest_int(((bmax1 / 7.0f) / d - 1.0f) * 0.5f), 0, 15)) : 0;
                    uint8_t sc2 = d > 0 ? static_cast<uint8_t>(std::clamp(nearest_int(((bmax2 / 7.0f) / d - 1.0f) * 0.5f), 0, 15)) : 0;
                    y[i].scales[ib32 / 2] = sc1 | (sc2 << 4);
                    const float db[2] = { d * (1 + 2 * sc1), d * (1 + 2 * sc2) };
                    for (int half = 0; half < 2; ++half) {
                        for (int l = 0; l < 4; ++l) {
                            const float* v8 = xb + (ib32 + half) * 32 + l * 8;
                            uint8_t smask = 0;
                            for (int j = 0; j < 8; ++j) {
                                if (v8[j] < 0.0f) smask |= kmask_iq2xs[j];
                            }
                            signs[l] = smask;
                            uint8_t dummy = 0;
                            float av1[4], av2[4];
                            for (int j = 0; j < 4; ++j) {
                                av1[j] = std::fabs(v8[j + 0]);
                                av2[j] = std::fabs(v8[j + 4]);
                            }
                            int g1 = find_best_grid_with_signs(av1, db[half], iq3s_grid, 512, 4, dummy, false);
                            int g2 = find_best_grid_with_signs(av2, db[half], iq3s_grid, 512, 4, dummy, false);
                            qs[2 * l + 0] = static_cast<uint8_t>(g1 & 0xFF);
                            qs[2 * l + 1] = static_cast<uint8_t>(g2 & 0xFF);
                            if (g1 & 256) qh[half] |= static_cast<uint8_t>(1u << (2 * l));
                            if (g2 & 256) qh[half] |= static_cast<uint8_t>(1u << (2 * l + 1));
                        }
                        qs += 8;
                        signs += 4;
                    }
                    qh += 2;
                }
            }
            return;
        }
        case GGMLType::IQ1_S: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq1_s*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float amax = 0.0f;
                for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const float d = amax / 15.0f;
                y[i].d = fp32_to_fp16(d);
                uint8_t* qs = y[i].qs;
                uint16_t* qh = y[i].qh;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    float bmax = 0.0f;
                    for (int j = 0; j < 32; ++j) bmax = std::max(bmax, std::fabs(xb[ib * 32 + j]));
                    uint16_t sc = d > 0 ? static_cast<uint16_t>(std::clamp(nearest_int((bmax / d - 1.0f) * 0.5f), 0, 7)) : 0;
                    const float dl = d * (2 * sc + 1);
                    qh[ib] = static_cast<uint16_t>(sc << 12);
                    for (int l = 0; l < 4; ++l) {
                        uint8_t dummy = 0;
                        int gidx = find_best_grid_with_signs(xb + ib * 32 + l * 8, dl, iq1s_grid, 2048, 8, dummy, true);
                        qs[l] = static_cast<uint8_t>(gidx & 0xFF);
                        qh[ib] |= static_cast<uint16_t>(((gidx >> 8) & 7u) << (3 * l));
                    }
                    qs += 4;
                }
            }
            return;
        }
        case GGMLType::IQ1_M: {
            assert(n % QK_K == 0);
            const int64_t nb = n / QK_K;
            auto* y = static_cast<block_iq1_m*>(dst);
            for (int64_t i = 0; i < nb; ++i) {
                const float* xb = src + i * QK_K;
                float amax = 0.0f;
                for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(xb[j]));
                const float d = amax / 15.0f;
                const uint16_t d16 = fp32_to_fp16(d);
                const float d_real = fp16_to_fp32(d16);
                uint16_t sc[4] = {};
                sc[0] = static_cast<uint16_t>((d16 & 0x000Fu) << 12);
                sc[1] = static_cast<uint16_t>((d16 & 0x00F0u) << 8);
                sc[2] = static_cast<uint16_t>((d16 & 0x0F00u) << 4);
                sc[3] = static_cast<uint16_t>((d16 & 0xF000u));
                uint8_t* qs = y[i].qs;
                uint8_t* qh = y[i].qh;
                std::memset(qh, 0, QK_K / 16);
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    float bm1 = 0, bm2 = 0;
                    for (int j = 0; j < 16; ++j) {
                        bm1 = std::max(bm1, std::fabs(xb[ib * 32 + j]));
                        bm2 = std::max(bm2, std::fabs(xb[ib * 32 + 16 + j]));
                    }
                    uint16_t s1 = d_real > 0 ? static_cast<uint16_t>(std::clamp(nearest_int((bm1 / d_real - 1.0f) * 0.5f), 0, 7)) : 0;
                    uint16_t s2 = d_real > 0 ? static_cast<uint16_t>(std::clamp(nearest_int((bm2 / d_real - 1.0f) * 0.5f), 0, 7)) : 0;
                    sc[ib / 2] |= static_cast<uint16_t>((s1 << (6 * (ib % 2) + 0)) | (s2 << (6 * (ib % 2) + 3)));
                    const float dl1 = d_real * (2 * s1 + 1);
                    const float dl2 = d_real * (2 * s2 + 1);
                    for (int l = 0; l < 4; ++l) {
                        uint8_t dummy = 0;
                        float dl = (l < 2) ? dl1 : dl2;
                        int gidx = find_best_grid_with_signs(xb + ib * 32 + l * 8, dl, iq1s_grid, 2048, 8, dummy, true);
                        qs[l] = static_cast<uint8_t>(gidx & 0xFF);
                        qh[l / 2] |= static_cast<uint8_t>(((gidx >> 8) & 7u) << ((l % 2) == 0 ? 0 : 4));
                    }
                    qs += 4;
                    qh += 2;
                }
                std::memcpy(y[i].scales, sc, sizeof(sc));
            }
            return;
        }
        default:
            throw std::runtime_error(std::string("quantize_row unsupported type: ") + ggml_type_name(t));
    }
}


void repack_iq3s_planes(const void* src, uint32_t N, uint32_t K, uint8_t* plane0, uint16_t* meta) {
    assert(N % 64u == 0u && K % 256u == 0u);
    const auto* blocks = static_cast<const block_iq3_s*>(src);
    const uint32_t G = K / 32u, U = K / 256u;
    for (uint32_t n = 0; n < N; ++n) {
        const block_iq3_s* row = blocks + static_cast<size_t>(n) * U;
        uint8_t* prow = plane0 + static_cast<size_t>(n / 64u) * G * 64u * 16u;
        uint16_t* mrow = meta + static_cast<size_t>(n / 64u) * U * 64u;
        for (uint32_t g = 0; g < G; ++g) {
            const block_iq3_s& b = row[g >> 3];
            const uint32_t gb = g & 7u;
            const uint32_t nib = (b.scales[gb >> 1] >> (4u * (gb & 1u))) & 0xFu;
            const uint32_t qh = b.qh[gb];
            const uint8_t* sg = b.signs + gb * 4u;
            const uint8_t* q = b.qs + gb * 8u;
            uint8_t* dst = prow + (static_cast<size_t>(g) * 64u + (n & 63u)) * 16u;
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t lo1 = q[c], lo2 = q[c + 4u];
                const uint32_t b1 = (qh >> c) & 1u, b2 = (qh >> (c + 4u)) & 1u;
                const uint32_t s1 = (sg[c >> 1] >> (4u * (c & 1u))) & 0xFu;
                const uint32_t s2 = (sg[(c >> 1) + 2u] >> (4u * (c & 1u))) & 0xFu;
                const uint32_t w = lo1 | (lo2 << 8) | ((s1 | (s2 << 4)) << 16) |
                                   (b1 << 24) | (b2 << 25) | (nib << 26);
                std::memcpy(dst + 4u * c, &w, 4);
            }
            if (gb == 0u) {
                mrow[static_cast<size_t>(g >> 3) * 64u + (n & 63u)] = b.d;
            }
        }
    }
}

void dequant_iq3s_planes(const uint8_t* plane0, const uint16_t* meta, uint32_t N, uint32_t K, float* out) {
    assert(N % 64u == 0u && K % 256u == 0u);
    const uint32_t G = K / 32u, U = K / 256u;
    for (uint32_t n = 0; n < N; ++n) {
        const uint8_t* prow = plane0 + static_cast<size_t>(n / 64u) * G * 64u * 16u;
        const uint16_t* mrow = meta + static_cast<size_t>(n / 64u) * U * 64u;
        for (uint32_t g = 0; g < G; ++g) {
            const float d = fp16_to_fp32(mrow[static_cast<size_t>(g >> 3) * 64u + (n & 63u)]);
            const uint8_t* src = prow + (static_cast<size_t>(g) * 64u + (n & 63u)) * 16u;
            float* dst = out + static_cast<size_t>(n) * K + g * 32u;
            for (uint32_t c = 0; c < 4u; ++c) {
                uint32_t w;
                std::memcpy(&w, src + 4u * c, 4);
                const uint32_t e1 = w & 0xFFu, e2 = (w >> 8) & 0xFFu;
                const uint32_t b1 = (w >> 24) & 1u, b2 = (w >> 25) & 1u;
                const uint32_t s1 = (w >> 16) & 0xFu, s2 = (w >> 20) & 0xFu;
                const float coef = d * (1.0f + 2.0f * float((w >> 26) & 0xFu));
                const uint8_t* g1 = reinterpret_cast<const uint8_t*>(&iq3s_grid[e1 | (b1 << 8)]);
                const uint8_t* g2 = reinterpret_cast<const uint8_t*>(&iq3s_grid[e2 | (b2 << 8)]);
                for (uint32_t j = 0; j < 4u; ++j) {
                    dst[4u * c + j] = coef * float(g1[j]) * (((s1 >> j) & 1u) ? -1.0f : 1.0f);
                    dst[16u + 4u * c + j] = coef * float(g2[j]) * (((s2 >> j) & 1u) ? -1.0f : 1.0f);
                }
            }
        }
    }
}
} // namespace nuomi
