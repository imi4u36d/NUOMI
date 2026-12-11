#pragma once

#include "nuomi/types.h"
#include <cstdint>

namespace nuomi {

extern const uint8_t  kmask_iq2xs[8];
extern const uint8_t  ksigns_iq2xs[128];
extern const uint64_t iq2xxs_grid[256];
extern const uint64_t iq2xs_grid[512];
extern const uint64_t iq2s_grid[1024];
extern const uint32_t iq3xxs_grid[256];
extern const uint32_t iq3s_grid[512];
extern const int8_t   kvalues_iq4nl[16];
extern const uint64_t iq1s_grid[2048];

// Dequantizes `n` elements of row `src` (type `t`) into `dst` (float32).
void dequantize_row(GGMLType t, const void* src, float* dst, int64_t n);

// Computes dot(dequant(w_row), x) over `n` elements.
float vec_dot_f32(GGMLType t, const void* w_row, const float* x, int64_t n);

// Reference quantizer for `n` elements into `dst` (for all 16 supported formats).
// IQ3_S weight planes of Splash's MDGG0001 layout, which its matmul2d tile
// reads: a row-major [N, K] tensor becomes
//   plane0 [N/64][K/32][64][16]   (one 32-element group: four 4-byte words)
//   meta   [N/64][K/256][64][2]   (the super-block fp16 d, one per 8 groups)
// A group's word c carries qs[c] and qs[c + 4] (the two 4-element grid entries
// of elements 4c and 16 + 4c), their two ninth index bits, the eight slot sign
// bits (entry one in bits 0..3, entry two in 4..7) and the group's 4-bit scale.
void repack_iq3s_planes(const void* src, uint32_t N, uint32_t K, uint8_t* plane0, uint16_t* meta);
// The planes decoded back to f32 [N, K]: the reference the MSL tile follows.
void dequant_iq3s_planes(const uint8_t* plane0, const uint16_t* meta, uint32_t N, uint32_t K, float* out);
void quantize_row(GGMLType t, const float* src, void* dst, int64_t n);

// Reference CPU GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (W has N rows of K elements, type `t`).
void gemm_cpu_ref(GGMLType t, const float* X, const void* W, float* Y,
                  int64_t M, int64_t N, int64_t K);

} // namespace nuomi
