#pragma once

#include <metal_stdlib>
using namespace metal;

#include "nuomi_tables.metal"

inline float bf16_bits_to_f32(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16);
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t x = as_type<uint32_t>(f);
    uint32_t rb = 0x7FFFu + ((x >> 16) & 1u);
    return uint16_t((x + rb) >> 16);
}

inline float fp16_bits_to_f32(uint16_t h) {
    return float(as_type<half>(h));
}

inline uint16_t read_u16_unaligned(const device uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint32_t read_u32_unaligned(const device uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Alignment-safe vectorized load helpers (GGUF tensors are 32-byte aligned; all block sizes are even)
inline float load_f16_a2(const device uint8_t* p) {
    return float(*(const device half*)p);
}

inline uint16_t load_u16_a2(const device uint8_t* p) {
    return *(const device uint16_t*)p;
}

inline uchar4 load_u8x4(const device uint8_t* p) {
    return uchar4(*(const device packed_uchar4*)p);
}

inline char4 load_i8x4(const device uint8_t* p) {
    return char4(*(const device packed_char4*)p);
}

inline ushort2 load_u16x2_a2(const device uint8_t* p) {
    return ushort2(*(const device packed_ushort2*)p);
}

inline ushort4 load_u16x4_a2(const device uint8_t* p) {
    return ushort4(*(const device packed_ushort4*)p);
}

inline float sum_x8(float4 xv0, float4 xv1) {
    float4 s = xv0 + xv1;
    return (s.x + s.y) + (s.z + s.w);
}

constant float kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,    13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f,
};

constant float4 ksign4_lut[16] = {
    float4( 1.0f,  1.0f,  1.0f,  1.0f), float4(-1.0f,  1.0f,  1.0f,  1.0f),
    float4( 1.0f, -1.0f,  1.0f,  1.0f), float4(-1.0f, -1.0f,  1.0f,  1.0f),
    float4( 1.0f,  1.0f, -1.0f,  1.0f), float4(-1.0f,  1.0f, -1.0f,  1.0f),
    float4( 1.0f, -1.0f, -1.0f,  1.0f), float4(-1.0f, -1.0f, -1.0f,  1.0f),
    float4( 1.0f,  1.0f,  1.0f, -1.0f), float4(-1.0f,  1.0f,  1.0f, -1.0f),
    float4( 1.0f, -1.0f,  1.0f, -1.0f), float4(-1.0f, -1.0f,  1.0f, -1.0f),
    float4( 1.0f,  1.0f, -1.0f, -1.0f), float4(-1.0f,  1.0f, -1.0f, -1.0f),
    float4( 1.0f, -1.0f, -1.0f, -1.0f), float4(-1.0f, -1.0f, -1.0f, -1.0f),
};

inline void get_scale_min_k4_u32(uint j, uint32_t w0, uint32_t w1, uint32_t w2,
                                 thread uint32_t& sc, thread uint32_t& m) {
    uint j_lo = j & 3u;
    uint sh = j_lo * 8u;
    uint32_t b0 = (w0 >> sh) & 0xFFu;
    uint32_t b1 = (w1 >> sh) & 0xFFu;
    uint32_t b2 = (w2 >> sh) & 0xFFu;
    bool hi = (j >= 4u);
    sc = hi ? ((b2 & 0xFu) | ((b0 >> 6) << 4)) : (b0 & 63u);
    m  = hi ? ((b2 >> 4)   | ((b1 >> 6) << 4)) : (b1 & 63u);
}

inline void get_scale_min_k4_dev(int j, const device uint8_t* q, thread uint8_t& d, thread uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Block byte sizes
constant uint32_t BS_Q8_0    = 34;
constant uint32_t BS_Q2_K    = 84;
constant uint32_t BS_Q3_K    = 110;
constant uint32_t BS_Q4_K    = 144;
constant uint32_t BS_Q5_K    = 176;
constant uint32_t BS_Q6_K    = 210;
constant uint32_t BS_IQ2_XXS = 66;
constant uint32_t BS_IQ2_XS  = 74;
constant uint32_t BS_IQ2_S   = 82;
constant uint32_t BS_IQ3_XXS = 98;
constant uint32_t BS_IQ3_S   = 110;
constant uint32_t BS_IQ1_S   = 50;
constant uint32_t BS_IQ1_M   = 56;
constant uint32_t BS_IQ4_NL  = 18;
constant uint32_t BS_IQ4_XS  = 136;

constant float NUOMI_IQ1S_DELTA = 0.125f;

kernel void uma_copy_vec4(
    const device float4* src [[buffer(0)]],
    device float4* dst       [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < count) {
        dst[tid] = src[tid];
    }
}
