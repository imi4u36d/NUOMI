#pragma once

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace nuomi {

// Exact GGML quantization / storage type IDs from ggml.h
enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34,
    TQ2_0   = 35,
    MXFP4   = 39,
    NVFP4   = 40,
    COUNT   = 41,
};

inline constexpr int QK_K = 256;
inline constexpr int K_SCALE_SIZE = 12;
inline constexpr int QK8_0 = 32;
inline constexpr int QK4_NL = 32;
inline constexpr int IQ3S_N_SCALE = QK_K / 64;
inline constexpr float IQ1S_DELTA = 0.125f;

// Packed block structures (exact ggml-common.h layout)
#pragma pack(push, 1)

struct block_q8_0 {
    uint16_t d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size mismatch");

struct block_q2_K {
    uint8_t scales[QK_K / 16];
    uint8_t qs[QK_K / 4];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(block_q2_K) == 84, "block_q2_K size mismatch");

struct block_q3_K {
    uint8_t hmask[QK_K / 8];
    uint8_t qs[QK_K / 4];
    uint8_t scales[12];
    uint16_t d;
};
static_assert(sizeof(block_q3_K) == 110, "block_q3_K size mismatch");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size mismatch");

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size mismatch");

struct block_iq2_xxs {
    uint16_t d;
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs size mismatch");

struct block_iq2_xs {
    uint16_t d;
    uint16_t qs[QK_K / 8];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs size mismatch");

struct block_iq2_s {
    uint16_t d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s size mismatch");

struct block_iq3_xxs {
    uint16_t d;
    uint8_t qs[3 * QK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs size mismatch");

struct block_iq3_s {
    uint16_t d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[IQ3S_N_SCALE];
};
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s size mismatch");

struct block_iq1_s {
    uint16_t d;
    uint8_t qs[QK_K / 8];
    uint16_t qh[QK_K / 32];
};
static_assert(sizeof(block_iq1_s) == 50, "block_iq1_s size mismatch");

struct block_iq1_m {
    uint8_t qs[QK_K / 8];
    uint8_t qh[QK_K / 16];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m size mismatch");

struct block_iq4_nl {
    uint16_t d;
    uint8_t qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl size mismatch");

struct block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs size mismatch");

#pragma pack(pop)

inline const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return "F32";
        case GGMLType::F16:     return "F16";
        case GGMLType::Q8_0:    return "Q8_0";
        case GGMLType::Q2_K:    return "Q2_K";
        case GGMLType::Q3_K:    return "Q3_K";
        case GGMLType::Q4_K:    return "Q4_K";
        case GGMLType::Q5_K:    return "Q5_K";
        case GGMLType::Q6_K:    return "Q6_K";
        case GGMLType::IQ2_XXS: return "IQ2_XXS";
        case GGMLType::IQ2_XS:  return "IQ2_XS";
        case GGMLType::IQ3_XXS: return "IQ3_XXS";
        case GGMLType::IQ1_S:   return "IQ1_S";
        case GGMLType::IQ4_NL:  return "IQ4_NL";
        case GGMLType::IQ3_S:   return "IQ3_S";
        case GGMLType::IQ2_S:   return "IQ2_S";
        case GGMLType::IQ4_XS:  return "IQ4_XS";
        case GGMLType::IQ1_M:   return "IQ1_M";
        case GGMLType::BF16:    return "BF16";
        case GGMLType::I32:     return "I32";
        case GGMLType::I64:     return "I64";
        default:                return "UNKNOWN";
    }
}

inline uint32_t ggml_blck_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:
        case GGMLType::I8:
        case GGMLType::I16:
        case GGMLType::I32:
        case GGMLType::I64:
        case GGMLType::F64:     return 1;
        case GGMLType::Q8_0:
        case GGMLType::IQ4_NL:  return 32;
        case GGMLType::Q2_K:
        case GGMLType::Q3_K:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::Q8_K:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ1_S:
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ4_XS:
        case GGMLType::IQ1_M:   return 256;
        default:                return 0;
    }
}

inline size_t ggml_type_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return 4;
        case GGMLType::F16:     return 2;
        case GGMLType::BF16:    return 2;
        case GGMLType::I8:      return 1;
        case GGMLType::I16:     return 2;
        case GGMLType::I32:     return 4;
        case GGMLType::I64:     return 8;
        case GGMLType::F64:     return 8;
        case GGMLType::Q8_0:    return sizeof(block_q8_0);
        case GGMLType::Q2_K:    return sizeof(block_q2_K);
        case GGMLType::Q3_K:    return sizeof(block_q3_K);
        case GGMLType::Q4_K:    return sizeof(block_q4_K);
        case GGMLType::Q5_K:    return sizeof(block_q5_K);
        case GGMLType::Q6_K:    return sizeof(block_q6_K);
        case GGMLType::IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGMLType::IQ2_XS:  return sizeof(block_iq2_xs);
        case GGMLType::IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGMLType::IQ1_S:   return sizeof(block_iq1_s);
        case GGMLType::IQ4_NL:  return sizeof(block_iq4_nl);
        case GGMLType::IQ3_S:   return sizeof(block_iq3_s);
        case GGMLType::IQ2_S:   return sizeof(block_iq2_s);
        case GGMLType::IQ4_XS:  return sizeof(block_iq4_xs);
        case GGMLType::IQ1_M:   return sizeof(block_iq1_m);
        default:                return 0;
    }
}

inline size_t ggml_row_size(GGMLType t, int64_t ne0) {
    uint32_t bs = ggml_blck_size(t);
    assert(bs > 0 && ne0 % bs == 0);
    return (static_cast<size_t>(ne0) / bs) * ggml_type_size(t);
}

inline size_t ggml_nbytes(GGMLType t, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
    return ggml_row_size(t, ne0) * static_cast<size_t>(ne1) * static_cast<size_t>(ne2) * static_cast<size_t>(ne3);
}

// IEEE 754 FP16 <-> FP32 & BF16 <-> FP32 conversions (bit-exact)
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (mant & ((round_bit - 1) | (res & 1)))) res++;
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t res = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    return static_cast<uint16_t>(sign | res);
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t out = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t fp32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    uint32_t round_bias = 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + round_bias) >> 16);
}

} // namespace nuomi
