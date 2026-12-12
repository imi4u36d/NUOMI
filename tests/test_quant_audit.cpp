// Per-type audit of the GPU matmul path on the real GGUF model.
//
// For every quantization type that actually occurs in the model file, this test
// picks one real tensor (or one real expert slice of a stacked expert tensor),
// runs k_matmul at M = 8 on fixed random BF16-representable activations, and
// compares the GPU result against a scalar double reference that decodes the
// same GGUF bytes directly from the block layout.
//
// The reference deliberately does NOT call nuomi's dequantize_row / gemm_cpu_ref:
// the tables and the decoders below are written in this file so a bug in the
// engine's CPU decode cannot hide a GPU-side mismatch.
//
// It also reports, per tensor, which kernel k_matmul actually dispatches at
// M = 8 (the f16 dense tile for Q6_K/IQ4_XS/Q8_0 when K%256==0 and N%32==0,
// gemv_m8_2r_* for N >= 4096, a pair of gemv_m_{2r,sk4}_* passes for narrower
// N, generic gemv_* otherwise), the achieved weight bandwidth, and the exact
// max relative error. Every tensor is additionally run through the forced GEMV
// (f32-accumulation) path, so a type whose default dispatch is a lower-precision
// tile is still proven correct against the scalar reference.
//
// Usage: ./build/test_quant_audit [model-part-1.gguf]

#include "nuomi/gguf.h"
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Quant tables live in src/quant_tables.cpp (the same data ggml ships). They
// are declared here so the reference below reads the grids directly instead of
// depending on the engine's dequantize_row (only the diagnostic CPU check at
// the end calls into the engine).
namespace nuomi {
// Diagnostic only (never used for the pass/fail reference): the engine's CPU
// decoder, so a CPU/GPU divergence shows up in this report.
void dequantize_row(GGMLType t, const void* src, float* dst, int64_t n);

extern const uint8_t  kmask_iq2xs[8];
extern const uint8_t  ksigns_iq2xs[128];
extern const uint64_t iq2xxs_grid[256];
extern const uint64_t iq2xs_grid[512];
extern const uint64_t iq2s_grid[1024];
extern const uint32_t iq3xxs_grid[256];
extern const uint32_t iq3s_grid[512];
extern const int8_t   kvalues_iq4nl[16];
extern const uint64_t iq1s_grid[2048];
} // namespace nuomi

using namespace nuomi;

namespace {

constexpr uint32_t kM = 8;

// ---------------------------------------------------------------- reference --

inline void grid8(uint64_t v, uint8_t out[8]) { std::memcpy(out, &v, 8); }
inline void grid4(uint32_t v, uint8_t out[4]) { std::memcpy(out, &v, 4); }

inline float sgn(uint8_t signs, int j) {
    return (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Decodes one row of K elements of type `t` from `src` into `out` (f32).
// Written from the GGML block layout; throws for types not exercised here.
void decode_row(GGMLType t, const uint8_t* src, int64_t K, float* out) {
    float* dst = out;
    switch (t) {
        case GGMLType::F32:
            std::memcpy(out, src, static_cast<size_t>(K) * sizeof(float));
            return;
        case GGMLType::F16: {
            const auto* s = static_cast<const uint16_t*>(static_cast<const void*>(src));
            for (int64_t i = 0; i < K; ++i) dst[i] = fp16_to_fp32(s[i]);
            return;
        }
        case GGMLType::BF16: {
            const auto* s = static_cast<const uint16_t*>(static_cast<const void*>(src));
            for (int64_t i = 0; i < K; ++i) dst[i] = bf16_to_fp32(s[i]);
            return;
        }
        case GGMLType::Q8_0: {
            const auto* x = reinterpret_cast<const block_q8_0*>(src);
            for (int64_t i = 0; i < K / QK8_0; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                for (int j = 0; j < QK8_0; ++j) *dst++ = d * static_cast<float>(x[i].qs[j]);
            }
            return;
        }
        case GGMLType::Q4_K: {
            const auto* x = reinterpret_cast<const block_q4_K*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const float mn = fp16_to_fp32(x[i].dmin);
                const uint8_t* q = x[i].qs;
                for (int j = 0; j < QK_K; j += 64) {
                    uint8_t sc = 0, m = 0;
                    get_scale_min_k4((j / 64) * 2 + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4((j / 64) * 2 + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; ++l) *dst++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *dst++ = d2 * (q[l] >> 4) - m2;
                    q += 32;
                }
            }
            return;
        }
        case GGMLType::Q5_K: {
            const auto* x = reinterpret_cast<const block_q5_K*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const float mn = fp16_to_fp32(x[i].dmin);
                const uint8_t* ql = x[i].qs;
                const uint8_t* qh = x[i].qh;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < QK_K; j += 64) {
                    uint8_t sc = 0, m = 0;
                    get_scale_min_k4((j / 64) * 2 + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4((j / 64) * 2 + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; ++l)
                        *dst++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l)
                        *dst++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return;
        }
        case GGMLType::Q6_K: {
            const auto* x = reinterpret_cast<const block_q6_K*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* ql = x[i].ql;
                const uint8_t* qh = x[i].qh;
                const int8_t*  sc = x[i].scales;
                for (int n2 = 0; n2 < QK_K; n2 += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        dst[l + 0]  = d * sc[is + 0] * static_cast<float>(q1);
                        dst[l + 32] = d * sc[is + 2] * static_cast<float>(q2);
                        dst[l + 64] = d * sc[is + 4] * static_cast<float>(q3);
                        dst[l + 96] = d * sc[is + 6] * static_cast<float>(q4);
                    }
                    dst += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case GGMLType::IQ4_XS: {
            const auto* x = reinterpret_cast<const block_iq4_xs*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                                   (((x[i].scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        dst[j + 0]  = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xF]);
                        dst[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
                    }
                    dst += 32;
                    qs += 16;
                }
            }
            return;
        }
        case GGMLType::IQ2_XXS: {
            const auto* x = reinterpret_cast<const block_iq2_xxs*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    uint32_t aux32[2];
                    std::memcpy(aux32, x[i].qs + 4 * ib32, sizeof(aux32));
                    const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
                    const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        uint8_t g[8];
                        grid8(iq2xxs_grid[aux8[l]], g);
                        const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j) dst[j] = db * static_cast<float>(g[j]) * sgn(signs, j);
                        dst += 8;
                    }
                }
            }
            return;
        }
        case GGMLType::IQ2_XS: {
            const auto* x = reinterpret_cast<const block_iq2_xs*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    const float db0 = d * (0.5f + static_cast<float>(x[i].scales[ib32] & 0xF)) * 0.25f;
                    const float db1 = d * (0.5f + static_cast<float>(x[i].scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t qv = x[i].qs[4 * ib32 + l];
                        uint8_t g[8];
                        grid8(iq2xs_grid[qv & 511], g);
                        const uint8_t signs = ksigns_iq2xs[qv >> 9];
                        const float dl = (l < 2) ? db0 : db1;
                        for (int j = 0; j < 8; ++j) dst[j] = dl * static_cast<float>(g[j]) * sgn(signs, j);
                        dst += 8;
                    }
                }
            }
            return;
        }
        case GGMLType::IQ2_S: {
            const auto* x = reinterpret_cast<const block_iq2_s*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const uint8_t* signs = qs + QK_K / 8;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    const float db0 = d * (0.5f + static_cast<float>(x[i].scales[ib32] & 0xF)) * 0.25f;
                    const float db1 = d * (0.5f + static_cast<float>(x[i].scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? db0 : db1;
                        const uint32_t gidx = static_cast<uint32_t>(qs[l]) |
                                              ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                        uint8_t g[8];
                        grid8(iq2s_grid[gidx], g);
                        for (int j = 0; j < 8; ++j) dst[j] = dl * static_cast<float>(g[j]) * sgn(signs[l], j);
                        dst += 8;
                    }
                    qs += 4;
                    signs += 4;
                }
            }
            return;
        }
        case GGMLType::IQ3_XXS: {
            const auto* x = reinterpret_cast<const block_iq3_xxs*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* scales_and_signs = qs + QK_K / 4;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    uint32_t aux32;
                    std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        uint8_t g1[4], g2[4];
                        grid4(iq3xxs_grid[qs[2 * l + 0]], g1);
                        grid4(iq3xxs_grid[qs[2 * l + 1]], g2);
                        for (int j = 0; j < 4; ++j) {
                            dst[j + 0] = db * static_cast<float>(g1[j]) * sgn(signs, j + 0);
                            dst[j + 4] = db * static_cast<float>(g2[j]) * sgn(signs, j + 4);
                        }
                        dst += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        case GGMLType::IQ3_S: {
            const auto* x = reinterpret_cast<const block_iq3_s*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const uint8_t* signs = x[i].signs;
                for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                    const float db1 = d * static_cast<float>(1 + 2 * (x[i].scales[ib32 / 2] & 0xF));
                    const float db2 = d * static_cast<float>(1 + 2 * (x[i].scales[ib32 / 2] >> 4));
                    for (int half = 0; half < 2; ++half) {
                        const float db = half ? db2 : db1;
                        const uint8_t qhb = qh[half];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t g1 = qs[2 * l + 0] |
                                ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u);
                            const uint32_t g2 = qs[2 * l + 1] |
                                ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u);
                            uint8_t gb1[4], gb2[4];
                            grid4(iq3s_grid[g1], gb1);
                            grid4(iq3s_grid[g2], gb2);
                            for (int j = 0; j < 4; ++j) {
                                dst[j + 0] = db * static_cast<float>(gb1[j]) * sgn(signs[l], j + 0);
                                dst[j + 4] = db * static_cast<float>(gb2[j]) * sgn(signs[l], j + 4);
                            }
                            dst += 8;
                        }
                        qs += 8;
                        signs += 4;
                    }
                    qh += 2;
                }
            }
            return;
        }
        case GGMLType::IQ1_M: {
            const auto* x = reinterpret_cast<const block_iq1_m*>(src);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                uint16_t sc[4];
                std::memcpy(sc, x[i].scales, sizeof(sc));
                const uint16_t d16 = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                    ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = fp16_to_fp32(d16);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
                    const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
                    const uint16_t idx[4] = {
                        static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700u)),
                        static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700u)),
                    };
                    const float delta[4] = {
                        (qh[0] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
                        (qh[0] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
                        (qh[1] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
                        (qh[1] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
                    };
                    for (int l = 0; l < 4; ++l) {
                        uint8_t g[8];
                        grid8(iq1s_grid[idx[l]], g);
                        const float dl = (l < 2) ? dl1 : dl2;
                        for (int j = 0; j < 8; ++j) {
                            dst[j] = dl * (static_cast<float>(static_cast<int8_t>(g[j])) + delta[l]);
                        }
                        dst += 8;
                    }
                    qs += 4;
                    qh += 2;
                }
            }
            return;
        }
        default:
            throw std::runtime_error(std::string("audit reference missing decoder for ") +
                                     ggml_type_name(t));
    }
}

// Dense tile kernel name, if the type has one (k_matmul's first branch).
const char* tile_kernel(GGMLType t) {
    switch (t) {
        case GGMLType::Q6_K:   return "gemm_tile_q6k";
        case GGMLType::IQ4_XS: return "gemm_tile_iq4_xs";
        case GGMLType::Q8_0:   return "gemm_tile_q8_0";
        case GGMLType::Q5_K:   return "gemm_tile_q5k";
        case GGMLType::Q4_K:   return "gemm_tile_q4k";
        default:               return nullptr;
    }
}

// Whether any tensor of this type in the model reaches gemv_m8_2r at M=8.
// (A type with no such tensor keeps a split/generic path for all real shapes.)
bool type_reaches_m8(GGMLType t, const std::vector<const GGUFTensorInfo*>& all) {
    const bool tile_active = std::getenv("NUOMI_NO_GEMM_TILE") == nullptr && tile_kernel(t) != nullptr;
    for (const GGUFTensorInfo* ti : all) {
        if (ti->type != t) continue;
        if ((ti->ne[0] & 255) != 0 || ti->ne[1] < 4096) continue;
        if (tile_active && (ti->ne[1] % 32) == 0) continue;  // the tile intercepts this shape
        return true;
    }
    return false;
}

// k_matmul's M=8 selection, replicated from src/kernels.mm (keep in sync).
// The audit also checks the prediction empirically: the default path must be
// bit-identical to the forced-GEMV path only when this says it is a GEMV path.
enum class PathKind { GemmTile, GemvM8, GemvSplit, GemvGeneric };

struct Selection {
    std::string kernel;
    uint32_t dispatches = 1;   // weight passes; 2 for the M<=4 split path
    PathKind kind = PathKind::GemvGeneric;
};

Selection select_m8(GGMLType t, uint32_t N, uint32_t K) {
    Selection s;
    const bool gemm_tile_off = std::getenv("NUOMI_NO_GEMM_TILE") != nullptr;
    if (!gemm_tile_off && (K % 256u) == 0u && (N % 32u) == 0u) {
        if (const char* tile = tile_kernel(t)) {
            s.kernel = tile;   // M=8 is inside the tile's 5..16 row window
            s.kind = PathKind::GemmTile;
            return s;
        }
    }
    const std::string sfx = ggml_type_kernel_suffix(t);
    const bool k256 = (K & 255u) == 0u;
    if (k256 && (N >= 512u || K >= 1024u)) {
        if (N >= 4096u) {
            s.kernel = "gemv_m8_2r_" + sfx;
            s.kind = PathKind::GemvM8;
        } else if (N >= 512u) {
            s.kernel = "gemv_m_" + sfx + "_2r";
            s.dispatches = 2;
            s.kind = PathKind::GemvSplit;
        } else {
            s.kernel = "gemv_m_" + sfx + "_sk4";
            s.dispatches = 2;
            s.kind = PathKind::GemvSplit;
        }
    } else if (N >= 65536u) {
        s.kernel = "gemv1_" + sfx + "_4r";
    } else if (N >= 4096u) {
        s.kernel = "gemv1_" + sfx + "_2r";
    } else {
        s.kernel = "gemv_" + sfx;
    }
    return s;
}

bool pipeline_exists(MetalContext& ctx, const std::string& name) {
    try {
        return ctx.get_pipeline(name) != nullptr;
    } catch (const std::exception&) {
        return false;
    }
}

struct Case {
    const char* tensor;
};

// One real tensor per (type, shape class): the hot projections plus every other
// type that occurs in the file. Expert tensors use expert 0's slice.
const Case kCases[] = {
    {"output.weight"},
    {"blk.0.attn_qkv_gate.weight"},
    {"blk.2.attn_qkv_gate.weight"},
    {"blk.10.attn_qkv_gate.weight"},
    {"blk.0.ssm_out.weight"},
    {"blk.0.hc_attn_down_inject.weight"},
    {"blk.0.hc_attn_up.weight"},
    {"blk.0.ffn_gate_shexp.weight"},
    {"blk.11.attn_output.weight"},
    {"blk.15.attn_output.weight"},
    {"blk.23.attn_output.weight"},
    {"blk.35.attn_output.weight"},
    {"blk.27.attn_output.weight"},
    {"blk.0.ffn_gate_exps.weight"},
    {"blk.0.ffn_down_exps.weight"},
    {"blk.2.ffn_down_exps.weight"},
    {"blk.3.ffn_gate_exps.weight"},
    {"blk.11.ffn_gate_exps.weight"},
    {"blk.1.ffn_gate_exps.weight"},
    {"blk.0.ffn_gate_inp.weight"},
    {"blk.1.ple_key.weight"},
    {"token_embd.weight"},
};

struct Result {
    std::string tensor;
    GGMLType type = GGMLType::F32;
    uint32_t N = 0, K = 0;
    std::string kernel;
    uint32_t dispatches = 0;
    double max_rel = 0.0;       // default dispatch
    double max_abs = 0.0;
    double gemv_rel = 0.0;      // forced-GEMV (f32 accumulation) dispatch
    double scale = 0.0;
    double tile_norm = 0.0;     // max_abs / |y|max (f16-class criterion)
    double gbps = 0.0;
    bool tile_path = false;
    bool gemv_equal = false;    // default output bit-identical to forced GEMV
    bool valid = false;      // tensor resolved in the GGUF
    bool has_nan = false;
    bool kernel_missing = false;
    int64_t bad_at = -1;      // first element outside the 1e-4 bound
    double bad_got = 0.0;
    double bad_ref = 0.0;
    bool passed = false;
};

std::string resolve_model(int argc, char** argv) {
    if (argc > 1) return argv[1];
    if (const char* env = std::getenv("NUOMI_MODEL")) return env;
    const std::string name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
    for (const std::string& root : {"models/", "../models/", "../../models/"}) {
        std::string p = root + name;
        if (std::FILE* f = std::fopen(p.c_str(), "rb")) {
            std::fclose(f);
            return p;
        }
    }
    return "models/" + name;
}

} // namespace

int main(int argc, char** argv) {
    // Audit the M=8 GEMV path deterministically; the MPP matmul2d route is only
    // chosen for M >= 24 by default and dequantizes the weights to F16 first.
    unsetenv("NUOMI_NO_GEMV_M8");
    unsetenv("NUOMI_NO_GEMV_M4_SPLIT");
    setenv("NUOMI_NO_MPP", "1", 1);

    const std::string model_path = resolve_model(argc, argv);
    std::unique_ptr<GGUFModelFiles> model;
    try {
        model = GGUFModelFiles::open(model_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: cannot open model %s: %s\n", model_path.c_str(), e.what());
        return 2;
    }

    std::printf("=== quant audit on GPU: %s ===\n", model_path.c_str());

    auto ctx = MetalContext::create();
    GPUScratch scratch;

    // Header type inventory and coverage bookkeeping.
    std::vector<GGMLType> file_types;
    const size_t file_tensor_count = model->all_tensors().size();
    for (const auto* ti : model->all_tensors()) {
        if (std::find(file_types.begin(), file_types.end(), ti->type) == file_types.end())
            file_types.push_back(ti->type);
    }
    std::printf("files: %zu, tensors: %zu, M=%u, X = BF16-rounded f32\n",
                model->files().size(), file_tensor_count, kM);
    std::printf("NUOMI_NO_MPP is forced: k_matmul only selects MPP matmul2d from M=24, so M=8\n"
                "cannot reach it. Every tensor is run twice: once through the default M=8\n"
                "dispatch and once through forced f32 GEMV (gemv rel column).\n\n");
    std::printf("type inventory:");
    for (GGMLType t : file_types) {
        size_t n = 0;
        for (const auto* ti : model->all_tensors()) if (ti->type == t) ++n;
        std::printf(" %s=%zu", ggml_type_name(t), n);
    }
    std::printf("\n\n");

    // Deterministic BF16-representable activations in [-1, 1].
    uint64_t rng = 0x243f6a8885a308d3ull;
    auto next_u32 = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return static_cast<uint32_t>(rng >> 32);
    };
    auto next_bf16_val = [&]() {
        const float f = (static_cast<int32_t>(next_u32() >> 8) / 8388608.0f) - 1.0f;
        return bf16_to_fp32(fp32_to_bf16(f));
    };

    std::vector<Result> results;
    results.reserve(sizeof(kCases) / sizeof(kCases[0]));

    std::printf("%-34s %-7s %-14s %-22s %-4s %10s %10s %8s %8s  %s\n",
                "tensor", "type", "KxN", "kernel", "disp", "rel", "gemv rel", "GB/s", "|y|max", "status");
    std::printf("(kernel/rel = the default M=8 dispatch k_matmul picks right now; gemv rel = the same\n"
                " weights through the forced f32-accumulation GEMV path. Rel = |err| / max(|ref|,\n"
                " 1e-3*|y|max). disp counts weight passes: the M<=4 split path reads W twice, and\n"
                " GB/s uses that traffic (best of 3 batches on a shared GPU). The f16 dense tile\n"
                " (Q6_K/IQ4_XS/Q8_0) is one pass.)\n\n");

    for (const Case& c : kCases) {
        Result r;
        r.tensor = c.tensor;
        const GGUFTensorInfo* ti = model->find_tensor(c.tensor);
        if (!ti) {
            r.kernel = "<tensor missing>";
            r.kernel_missing = true;
            std::printf("%-34s %-7s %-14s %-22s %-4s %10s %8s %8s  %s\n",
                        c.tensor, "?", "?", r.kernel.c_str(), "-", "-", "-", "-", "MISSING");
            results.push_back(r);
            continue;
        }
        r.valid = true;
        r.type = ti->type;
        r.N = static_cast<uint32_t>(ti->ne[1]);
        r.K = static_cast<uint32_t>(ti->ne[0]);

        const size_t row_bytes = ggml_row_size(ti->type, r.K);
        const size_t expert_stride = row_bytes * r.N;
        const size_t weight_bytes = expert_stride; // one expert slice, or the whole 2D tensor
        if (ti->nbytes != expert_stride * static_cast<size_t>(ti->ne[2])) {
            std::printf("  note: %s header nbytes=%zu but layout says %zu\n",
                        c.tensor, ti->nbytes, expert_stride * static_cast<size_t>(ti->ne[2]));
        }

        const Selection sel = select_m8(ti->type, r.N, r.K);
        r.dispatches = sel.dispatches;
        r.kernel = sel.kernel;
        r.tile_path = sel.kind == PathKind::GemmTile;

        // --- GPU buffers --------------------------------------------------
        std::shared_ptr<MetalBuffer> W = ctx->alloc_shared(weight_bytes);
        std::shared_ptr<MetalBuffer> X = ctx->alloc_shared(size_t(kM) * r.K * sizeof(float));
        std::shared_ptr<MetalBuffer> Y = ctx->alloc_shared(size_t(kM) * r.N * sizeof(float));
        std::shared_ptr<MetalBuffer> Yg = ctx->alloc_shared(size_t(kM) * r.N * sizeof(float));

        // Expert 0 of a stacked [K, N, E] tensor.
        std::memcpy(W->cpu_ptr, ti->ptr, weight_bytes);

        std::vector<float> xh(size_t(kM) * r.K);
        for (float& v : xh) v = next_bf16_val();
        std::memcpy(X->cpu_ptr, xh.data(), xh.size() * sizeof(float));

        bool kernel_ok = pipeline_exists(*ctx, r.kernel);
        if (!kernel_ok) {
            r.kernel_missing = true;
            r.kernel += " <absent>";
        }

        // --- GPU runs: default dispatch and forced f32 GEMV dispatch ------
        bool threw = false;
        try {
            ctx->begin_batch(false);
            k_matmul(*ctx, scratch, ti->type, {X.get(), 0}, {W.get(), 0}, {Y.get(), 0},
                     kM, r.N, r.K);
            k_matmul(*ctx, scratch, ti->type, {X.get(), 0}, {W.get(), 0}, {Yg.get(), 0},
                     kM, r.N, r.K, /*force_gemv=*/true);
            ctx->end_batch_and_wait();
        } catch (const std::exception& e) {
            threw = true;
            r.kernel_missing = true;
            std::printf("  %s: k_matmul threw: %s\n", c.tensor, e.what());
        }

        const float* yg = static_cast<const float*>(Y->cpu_ptr);
        const float* ygemv = static_cast<const float*>(Yg->cpu_ptr);

        // --- scalar double reference from the same GGUF bytes -------------
        if (!threw) {
            std::vector<float> wrow(r.K);
            std::vector<double> ref(size_t(kM) * r.N);
            for (uint32_t n = 0; n < r.N; ++n) {
                decode_row(ti->type, ti->ptr + size_t(n) * row_bytes, r.K, wrow.data());
                double acc[kM] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t k = 0; k < r.K; ++k) {
                    const double w = static_cast<double>(wrow[k]);
                    for (uint32_t m = 0; m < kM; ++m)
                        acc[m] += static_cast<double>(xh[size_t(m) * r.K + k]) * w;
                }
                for (uint32_t m = 0; m < kM; ++m) {
                    ref[size_t(m) * r.N + n] = acc[m];
                    r.scale = std::max(r.scale, std::fabs(acc[m]));
                }
            }
            // Error relative to the element, with the denominator floored at
            // 1e-3 of the tensor scale so cancelling near-zero outputs stay finite.
            const double floor = std::max(1e-3 * r.scale, 1e-30);
            r.gemv_equal = true;
            for (uint32_t n = 0; n < r.N; ++n) {
                for (uint32_t m = 0; m < kM; ++m) {
                    const double got = static_cast<double>(yg[size_t(m) * r.N + n]);
                    const double want = ref[size_t(m) * r.N + n];
                    const double goth = static_cast<double>(ygemv[size_t(m) * r.N + n]);
                    if (got != goth) r.gemv_equal = false;
                    if (!std::isfinite(got) || !std::isfinite(want)) {
                        r.has_nan = true;
                        continue;
                    }
                    const double d = std::fabs(got - want);
                    r.max_abs = std::max(r.max_abs, d);
                    const double rel = d / std::max(std::fabs(want), floor);
                    r.max_rel = std::max(r.max_rel, rel);
                    const double dh = std::fabs(goth - want);
                    r.gemv_rel = std::max(r.gemv_rel, dh / std::max(std::fabs(want), floor));
                    if (r.tile_path && rel >= 1e-4 && r.bad_at < 0) {
                        r.bad_at = static_cast<int64_t>(m) * r.N + n;
                        r.bad_got = got;
                        r.bad_ref = want;
                    }
                }
            }
        }

        // --- timing -------------------------------------------------------
        if (!threw && kernel_ok) {
            const int iters = static_cast<int>(std::clamp(1.5e9 / static_cast<double>(weight_bytes), 10.0, 200.0));
            ctx->begin_batch(false);
            k_matmul(*ctx, scratch, ti->type, {X.get(), 0}, {W.get(), 0}, {Y.get(), 0},
                     kM, r.N, r.K);  // warmup
            ctx->end_batch_and_wait();
            double best_ms = 0.0;
            for (int rep = 0; rep < 3; ++rep) {
                ctx->begin_batch(false);
                for (int i = 0; i < iters; ++i)
                    k_matmul(*ctx, scratch, ti->type, {X.get(), 0}, {W.get(), 0}, {Y.get(), 0},
                             kM, r.N, r.K);
                ctx->end_batch_and_wait();
                const double ms = ctx->last_gpu_ms();
                if (ms > 0.0 && (best_ms == 0.0 || ms < best_ms)) best_ms = ms;
            }
            const double moved = static_cast<double>(weight_bytes) * r.dispatches * iters;
            r.gbps = best_ms > 0.0 ? moved / (best_ms / 1000.0) / 1e9 : 0.0;
        }

        // The type is "verified" by its f32 GEMV path (< 1e-4). A default
        // dispatch that is a lower-precision tile must still stay within the
        // f16 class (1e-3) to be acceptable, and is reported separately.
        r.tile_norm = r.scale > 0.0 ? r.max_abs / r.scale : 0.0;
        const bool f32_ok = !threw && r.gemv_rel < 1e-4;
        const bool tile_ok = !r.tile_path || (!threw && r.tile_norm < 1e-3);
        r.passed = !threw && !r.has_nan && !r.kernel_missing && f32_ok && tile_ok;

        const char* status = !r.passed ? (r.has_nan ? "NAN" : (r.kernel_missing ? "MISSING" : "WRONG"))
                            : (r.tile_path && r.max_rel >= 1e-4) ? "PASS(f16)"
                            : "PASS";
        std::printf("%-34s %-7s %-14s %-22s %-4u %10.2e %10.2e %8.1f %8.2f  %s\n",
                    c.tensor, ggml_type_name(r.type),
                    (std::to_string(r.K) + "x" + std::to_string(r.N)).c_str(),
                    r.kernel.c_str(), r.dispatches, r.max_rel, r.gemv_rel, r.gbps, r.scale, status);
        results.push_back(r);
    }

    // ------------------------------------------------- per-type kernel report --
    std::printf("\n--- M=8 kernel availability / selection by type ---\n");
    std::printf("%-8s %-8s %-8s %-8s %-8s %-8s  %s\n",
                "type", "m8_2r", "tile", "m_2r", "m_sk4", "generic", "kernel(s) k_matmul used here");
    bool any_gap = false;
    for (GGMLType t : file_types) {
        const std::string sfx = ggml_type_kernel_suffix(t);
        const bool has_m8 = pipeline_exists(*ctx, "gemv_m8_2r_" + sfx);
        const char* tile = tile_kernel(t);
        const bool has_tile = tile && pipeline_exists(*ctx, tile);
        const bool has_m2r = pipeline_exists(*ctx, "gemv_m_" + sfx + "_2r");
        const bool has_sk4 = pipeline_exists(*ctx, "gemv_m_" + sfx + "_sk4");
        const bool has_gen = pipeline_exists(*ctx, "gemv_" + sfx);
        bool audited = false;
        std::string used;
        for (const Result& r : results) {
            if (r.type != t || !r.valid) continue;
            audited = true;
            if (used.find(r.kernel) == std::string::npos) {
                if (!used.empty()) used += ", ";
                used += r.kernel;
            }
        }
        std::printf("%-8s %-8s %-8s %-8s %-8s %-8s  %s\n",
                    ggml_type_name(t),
                    has_m8 ? "yes" : "NO",
                    tile ? (has_tile ? "yes" : "NO") : "-",
                    has_m2r ? "yes" : "NO",
                    has_sk4 ? "yes" : "NO", has_gen ? "yes" : "NO",
                    audited ? used.c_str() : "not audited");
        if (!audited || !has_m8) any_gap = true;
    }

    // The static selection above is only a model of src/kernels.mm. Verify it
    // empirically: the default dispatch must be bit-identical to the forced
    // GEMV run iff the model does not predict the gemm_tile branch.
    std::printf("\n--- selection model check (default vs forced-GEMV output) ---\n");
    size_t model_mismatch = 0;
    for (const Result& r : results) {
        if (!r.valid || r.kernel_missing) continue;
        if (r.gemv_equal == r.tile_path) {
            ++model_mismatch;
            std::printf("MISMATCH %-32s predicted=%s tile_path=%d equal_to_gemv=%d\n",
                        r.tensor.c_str(), r.kernel.c_str(), r.tile_path ? 1 : 0,
                        r.gemv_equal ? 1 : 0);
        }
    }
    if (model_mismatch == 0)
        std::printf("consistent: every default dispatch matched its predicted path\n");
    else
        std::printf("NOTE: select_m8 in this test is out of date with src/kernels.mm;\n"
                    "      update it so the kernel column and the tile/f32 checks stay accurate.\n");

    // --------------------------------------- CPU decoder cross-check (warn) --
    // The pass/fail reference above is the audit's own decoder. This extra loop
    // compares the engine's dequantize_row against it, which catches layouts
    // that the engine decodes differently from the shaders.
    std::printf("\n--- CPU decode check (engine dequantize_row vs audit reference, diagnostic) ---\n");
    size_t cpu_mismatches = 0;
    for (const Result& r : results) {
        const GGUFTensorInfo* ti = model->find_tensor(r.tensor);
        if (!ti || r.kernel_missing) continue;
        const size_t row_bytes = ggml_row_size(ti->type, r.K);
        std::vector<float> engine(r.K), mine(r.K);
        double maxdiff = 0.0, mag = 0.0;
        bool threw = false;
        for (int srow = 0; srow < 3; ++srow) {
            const uint32_t row = (r.N <= 2) ? 0
                : (srow == 0 ? 0 : (srow == 1 ? r.N / 2 : r.N - 1));
            try {
                dequantize_row(ti->type, ti->ptr + size_t(row) * row_bytes, engine.data(), r.K);
            } catch (const std::exception&) {
                threw = true;
                break;
            }
            decode_row(ti->type, ti->ptr + size_t(row) * row_bytes, r.K, mine.data());
            for (uint32_t k = 0; k < r.K; ++k) {
                maxdiff = std::max(maxdiff, double(std::fabs(engine[k] - mine[k])));
                mag = std::max(mag, double(std::fabs(mine[k])));
            }
        }
        const bool ok = !threw && maxdiff <= 1e-5 * std::max(mag, 1e-30);
        if (!ok) ++cpu_mismatches;
        std::printf("%-8s %-9s maxdiff=%.3e  |w|max=%.3e\n",
                    ggml_type_name(r.type), threw ? "THREW" : (ok ? "OK" : "MISMATCH"),
                    maxdiff, mag);
    }
    if (cpu_mismatches == 0)
        std::printf("CPU decoders agree with the reference on all audited types.\n");

    // ------------------------------------------------------------ gap report --
    std::printf("\n--- gaps ---\n");
    size_t failures = model_mismatch, precision_notes = 0;
    for (const Result& r : results) {
        if (!r.passed) {
            ++failures;
            std::printf("WRONG   %-32s %-7s %-14s kernel=%s rel=%.3e gemv_rel=%.3e maxabs=%.3e nan=%d",
                        r.tensor.c_str(), ggml_type_name(r.type),
                        (std::to_string(r.K) + "x" + std::to_string(r.N)).c_str(),
                        r.kernel.c_str(), r.max_rel, r.gemv_rel, r.max_abs, r.has_nan ? 1 : 0);
            if (r.bad_at >= 0) {
                std::printf("  first_bad[m=%lld,n=%lld] gpu=%.6g ref=%.6g",
                            static_cast<long long>(r.bad_at / r.N),
                            static_cast<long long>(r.bad_at % r.N), r.bad_got, r.bad_ref);
            }
            std::printf("\n");
        } else if (r.tile_path && r.max_rel >= 1e-4) {
            ++precision_notes;
        }
    }
    // Types in the file with no audited real tensor.
    for (GGMLType t : file_types) {
        bool covered = false;
        for (const Result& r : results) if (r.type == t && r.valid) covered = true;
        if (!covered) {
            std::printf("MISSING %-8s type present in the file but no audited tensor\n", ggml_type_name(t));
            ++failures;
        }
    }
    if (failures == 0 && !any_gap && model_mismatch == 0)
        std::printf("none: all %zu types present in the file pass at M=8\n"
                    "      (every type verified against the f32 GEMV path, rel < 1e-4)\n",
                    file_types.size());
    else if (failures == 0)
        std::printf("numerics: all audited tensors pass their f32 GEMV check (< 1e-4)\n");

    // Types whose default M=8 dispatch is a lower-precision (f16) tile: correct
    // but above the strict f32 bar. Listed explicitly, not counted as failures.
    if (precision_notes) {
        std::printf("\nDefault M=8 dispatch is the f16 dense tile and exceeds the 1e-4 f32 bar\n"
                    "(still < 1e-3; the f32 GEMV path for the same weights passes):\n");
        for (const Result& r : results) {
            if (!r.valid || !r.tile_path || r.max_rel < 1e-4) continue;
            std::printf("  %-7s %-32s kernel=%-18s rel=%.2e  maxabs/scale=%.2e  (f32 GEMV rel=%.2e)\n",
                        ggml_type_name(r.type), r.tensor.c_str(), r.kernel.c_str(),
                        r.max_rel, r.tile_norm, r.gemv_rel);
        }
    }

    // Types that do not reach their own gemv_m8_2r kernel on this file's real
    // shapes (the dense tile, the two-pass M=4 path, or the generic gemv).
    const std::vector<const GGUFTensorInfo*> all_tensors = model->all_tensors();
    std::string fallback;
    for (GGMLType t : file_types) {
        if (!type_reaches_m8(t, all_tensors)) {
            if (!fallback.empty()) fallback += " ";
            fallback += ggml_type_name(t);
        }
    }
    std::printf("\nTypes whose real tensors never hit gemv_m8_2r at M=8 (N < 4096 everywhere,\n"
                "or the f16 tile takes precedence type-wide): %s\n",
                fallback.empty() ? "none" : fallback.c_str());
    std::string tiled;
    for (const Result& r : results) {
        if (!r.valid || !r.tile_path) continue;
        const std::string ty = ggml_type_name(r.type);
        if (tiled.find(ty) == std::string::npos) {
            if (!tiled.empty()) tiled += "/";
            tiled += ty;
        }
    }
    if (!tiled.empty())
        std::printf("  (%s take the f16 gemm_tile when K%%256==0 and N%%32==0; the rest take\n"
                    "   two M=4 gemv_m_* passes, the generic gemv, or gemv_m_q8_0_sk4 for\n"
                    "   the K=8192/N=260 HC shape.)\n", tiled.c_str());
    else
        std::printf("  (no tile path active: all tensors use the GEMV dispatches above.)\n");
    bool all_have_m8 = true;
    for (GGMLType t : file_types) {
        if (!pipeline_exists(*ctx, "gemv_m8_2r_" + std::string(ggml_type_kernel_suffix(t))))
            all_have_m8 = false;
    }
    std::printf("gemv_m8_2r kernel present for every type in the file: %s\n",
                all_have_m8 ? "yes" : "NO");
    for (GGMLType t : file_types) {
        const std::string k = "gemv_m8_2r_" + std::string(ggml_type_kernel_suffix(t));
        if (!pipeline_exists(*ctx, k))
            std::printf("NO M=8 KERNEL: %s has no %s; it always uses a narrower/generic path\n",
                        ggml_type_name(t), k.c_str());
    }
    size_t verified_types = 0;
    for (GGMLType t : file_types) {
        bool covered = false, bad = false;
        for (const Result& r : results) {
            if (r.type != t || !r.valid) continue;
            covered = true;
            if (r.kernel_missing || r.has_nan || r.gemv_rel >= 1e-4) bad = true;
        }
        if (covered && !bad) ++verified_types;
    }
    std::printf("VERDICT: %zu/%zu types verified against the f32 GEMV path (< 1e-4); "
                "%zu tensor(s) on the f16 tile default; %zu failure(s)\n",
                verified_types, file_types.size(), precision_notes, failures);

    std::printf("\n%zu tensors audited, %zu type(s) in file, %zu failure(s)\n",
                results.size(), file_types.size(), failures);
    return failures == 0 ? 0 : 1;
}
