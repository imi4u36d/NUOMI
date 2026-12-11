// IQ3_S GEMM on Metal 4 MPP matmul2d(16, 32, 16): the weights come from the
// MDGG0001 planes (quant.h's repack_iq3s_planes), each lane decodes one chunk
// of its four columns into the right-input cooperative tensor and the 16-row
// A tile is read from device memory, so the K loop has no threadgroup stage
// and no barrier. The fragment and coordinate conventions are Splash's
// gguf_matrix_tile.h (Apache-2.0), cut down to IQ3_S; see THIRD_PARTY_NOTICES.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Iq3sParams {
    uint32_t M;   // live rows, 1..16 (A has 16 rows, the rest zero)
    uint32_t N;   // output columns
    uint32_t K;   // inputs, a multiple of 256
};

constant uint iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

// grid (ceil(N / 32) column tiles, 1), 256 threads: eight simdgroups, each a
// K partition of the tile, fold in threadgroup memory. C[m][n] = A[m][:] * W[n][:].
kernel void iq3s_gemm_m16(
    device const bfloat* A   [[buffer(0)]],  // [16, K]
    device const uchar*  W0  [[buffer(1)]],  // [N/64][K/32][64][16]
    device const ushort* MT  [[buffer(2)]],  // [N/64][K/256][64][2]
    device float*        C   [[buffer(3)]],  // [M, N]
    constant Iq3sParams& p   [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]],
    ushort sg                [[simdgroup_index_in_threadgroup]],
    ushort tid               [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint G = p.K / 32u, U = p.K / 256u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const ushort chunk = coord.x / 4u;
    const uint tile = column0 / 64u, row0 = column0 % 64u;

    auto a = tensor(const_cast<device bfloat*>(A), dextents<int, 2>{int(p.K), 16},
                    array<int, 2>{1, int(p.K)});
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto step = [&](uint input) {
        return tensor(const_cast<device bfloat*>(A) + input,
                      extents<int, 16, 16>(), array<int, 2>{1, int(p.K)});
    };
    auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint per = G / 8u;  // K partitions, one per simdgroup
    const uint g_begin = sg * per, g_end = g_begin + per;
    for (uint g = g_begin; g < g_end; ++g) {
        const uint meta_unit = g >> 3;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            const uint col = uint(coord.y) + 8u * j;
            const device uchar* e = W0 + ((size_t(tile) * G + g) * 64u + row0 + col) * 16u;
            const uint q = *reinterpret_cast<const device uint*>(e + 4u * chunk);
            const ushort mb = *reinterpret_cast<const device ushort*>(
                MT + ((size_t(tile) * U + meta_unit) * 64u + row0 + col));
            const float coef = float(as_type<half>(mb)) * (1.0f + 2.0f * float((q >> 26) & 0xFu));
            const uint2 gv = uint2(iq3s_grid[(q & 0xFFu) | ((q >> 16) & 0x100u)],
                                   iq3s_grid[((q >> 8) & 0xFFu) | ((q >> 17) & 0x100u)]);
            const uint sgn = (q >> 16) & 0xFFu;
            half4 lo = half4(float4(as_type<uchar4>(gv.x)) * coef);
            half4 hi = half4(float4(as_type<uchar4>(gv.y)) * coef);
            lo = select(lo, -lo, bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
            hi = select(hi, -hi, bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
            first[4u * j + 0u] = lo[0]; first[4u * j + 1u] = lo[1];
            first[4u * j + 2u] = lo[2]; first[4u * j + 3u] = lo[3];
            second[4u * j + 0u] = hi[0]; second[4u * j + 1u] = hi[1];
            second[4u * j + 2u] = hi[2]; second[4u * j + 3u] = hi[3];
        }
        auto a0 = step(g * 32u);
        op.run(a0, first, sums);
        auto a1 = step(g * 32u + 16u);
        op.run(a1, second, sums);
    }

    threadgroup float part[8][512];
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        const uint row = uint(coord.y) + 8u * ((e >> 2) & 1u);
        const uint col = uint(coord.x) + 16u * (e >> 3) + (e & 3u);
        part[sg][row * 32u + col] = float(sums[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 512u; idx += 256u) {
        const uint row = idx / 32u, col = idx % 32u;
        if (row < p.M && column0 + col < p.N) {
            float v = part[0][idx];
            #pragma unroll
            for (uint s = 1; s < 8u; ++s) v += part[s][idx];
            C[size_t(row) * p.N + column0 + col] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Dense-weight M=8 tiles: Q6_K (output head), Q5_K / Q4_K / IQ4_XS (GDN qkvz,
// ssm_out, attn_output) and Q8_0 (HC / shared expert) straight from the GGUF
// block layout, dequantized in registers into the matmul2d B fragments. No repack: every lane's four 4-value
// chunks sit at a byte offset inside the block, so the packed load helpers are
// used (GGUF rows are at least two-byte aligned).
//
// B-fragment map (Splash gguf_matrix_tile.h, checked by tests/test_gemm_tile.cpp):
//   coord.x = ((lane>>3)&1)*8 + (lane&1)*4     coord.y = ((lane>>4)&1)*4 + ((lane>>1)&3)
//   chunk = coord.x/4, column n = coord.y + 8*j  (j = 0..3)
//   first[4*j + i]  <- W[n][g*32 +  4*chunk + i]
//   second[4*j + i] <- W[n][g*32 + 16 + 4*chunk + i]
// So each lane decodes four 4-value chunks per 32-value group, one per column.

constant float tile_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f,
};

struct GemmTileParams {
    uint32_t M;      // live rows, 1..16 (A has 16 rows, the rest zero)
    uint32_t N;      // output columns
    uint32_t K;      // inputs (row stride of W and A), a multiple of 256
    uint32_t g0;     // first 32-value group of slice 0 (K split)
    uint32_t ng;     // 32-value groups per slice; ng/8 per simdgroup
    uint32_t cstride;  // floats between slice partials (0 = single pass into C)
};

inline uchar4 tile_u8x4(const device uchar* p) { return uchar4(*(const device packed_uchar4*)p); }
inline char4  tile_i8x4(const device uchar* p) { return char4(*(const device packed_char4*)p); }
inline float  tile_i8(uint v) { return float(as_type<int8_t>(uint8_t(v))); }

template <typename Sums>
inline void gemm_tile_store(thread Sums& sums, threadgroup float* part, ushort2 coord, ushort sg,
                            ushort tid, uint column0, device float* C,
                            constant GemmTileParams& p, uint slice) {
    device float* Cslice = C + size_t(slice) * p.cstride;
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        const uint row = uint(coord.y) + 8u * ((e >> 2) & 1u);
        const uint col = uint(coord.x) + 16u * (e >> 3) + (e & 3u);
        part[sg * 512u + row * 32u + col] = float(sums[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 512u; idx += 256u) {
        const uint row = idx / 32u, col = idx % 32u;
        if (row < p.M && column0 + col < p.N) {
            float v = part[idx];
            #pragma unroll
            for (uint s = 1; s < 8u; ++s) v += part[s * 512u + idx];
            Cslice[size_t(row) * p.N + column0 + col] = v;
        }
    }
}

// block_q6_K: ql[128] | qh[64] | scales[16] (int8) | d (f16), 210 bytes / 256.
// A 32-value group g is one slice s = g&3 of the 128-value half h = (g>>2)&1:
// q (6 bit) = ql[(h*64 + (s&1)*32 + l) >> nibble] | qh[h*32 + l] >> 2s << 4,
// weight = d * scales[h*8 + 2s + (l>>4)] * (q - 32), l = k % 32.
kernel void gemm_tile_q6k(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/256][210]
    device float*       C [[buffer(2)]],   // [M, N]
    constant GemmTileParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint row_bytes = (p.K / 256u) * 210u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint kslice = tgid.y;
    const uint per = p.ng / 8u;  // K partitions, one per simdgroup
    uint g = p.g0 + kslice * p.ng + sg * per;
    const uint g_end = g + per;
    while (g < g_end) {
        // One 128-value half (block b) holds four 32-value groups s0..; its ql
        // bytes are shared by s and s+2 (nibbles) and its qh bytes by all four
        // slices, so load them once per half and reuse across the group.
        const uint s0 = g & 3u;
        const uint cnt = min(4u - s0, g_end - g);
        const uint blk_idx = g >> 3;
        const uint h128 = (g >> 2) & 1u;
        uchar4 qa0[4], qa1[4], qb0[4], qb1[4], qh0[4], qh1[4];
        uint scw0[4], scw1[4];
        float dv[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
            const device uchar* blk = W + size_t(n) * row_bytes + size_t(blk_idx) * 210u;
            dv[j] = float(*reinterpret_cast<const device half*>(blk + 208u));
            const device uchar* ql = blk + h128 * 64u;
            const device uchar* qh = blk + 128u + h128 * 32u;
            const device uchar* sc = blk + 192u + h128 * 8u;
            qa0[j] = tile_u8x4(ql + l0);
            qa1[j] = tile_u8x4(ql + 16u + l0);
            qb0[j] = tile_u8x4(ql + 32u + l0);
            qb1[j] = tile_u8x4(ql + 32u + 16u + l0);
            qh0[j] = tile_u8x4(qh + l0);
            qh1[j] = tile_u8x4(qh + 16u + l0);
            scw0[j] = as_type<uint>(tile_u8x4(sc));
            scw1[j] = as_type<uint>(tile_u8x4(sc + 4u));
        }
        for (uint ss = 0; ss < cnt; ++ss) {
            const uint s = s0 + ss;
            const uint nib = (s & 2u) ? 4u : 0u;
            const uint qhs = 2u * s;
            const bool odd = (s & 1u) != 0u;
            auto a0 = step((g + ss) * 32u);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint ql_lo = as_type<uint>(odd ? qb0[j] : qa0[j]);
                const uint ql_hi = as_type<uint>(odd ? qb1[j] : qa1[j]);
                const uint bits_lo = ((ql_lo >> nib) & 0x0F0F0F0Fu) |
                                     (((as_type<uint>(qh0[j]) >> qhs) & 0x03030303u) << 4);
                const uint bits_hi = ((ql_hi >> nib) & 0x0F0F0F0Fu) |
                                     (((as_type<uint>(qh1[j]) >> qhs) & 0x03030303u) << 4);
                const uint sb = (s & 2u) ? scw1[j] : scw0[j];
                const uint lsh = 8u * (2u * (s & 1u));
                const float coef_lo = dv[j] * tile_i8((sb >> lsh) & 0xFFu);
                const float coef_hi = dv[j] * tile_i8((sb >> (lsh + 8u)) & 0xFFu);
                const half4 vlo = half4((float4(as_type<uchar4>(bits_lo)) - 32.0f) * coef_lo);
                const half4 vhi = half4((float4(as_type<uchar4>(bits_hi)) - 32.0f) * coef_hi);
                first[4u * j + 0u] = vlo[0]; first[4u * j + 1u] = vlo[1];
                first[4u * j + 2u] = vlo[2]; first[4u * j + 3u] = vlo[3];
                second[4u * j + 0u] = vhi[0]; second[4u * j + 1u] = vhi[1];
                second[4u * j + 2u] = vhi[2]; second[4u * j + 3u] = vhi[3];
            }
            auto a1 = step((g + ss) * 32u + 16u);
            op.run(a0, first, sums);
            op.run(a1, second, sums);
        }
        g += cnt;
    }

    threadgroup float part[8][512];
    gemm_tile_store(sums, &part[0][0], coord, sg, tid, column0, C, p,
                    (p.cstride != 0u) ? uint(tgid.y) : 0u);
}

// block_iq4_xs: d (f16) | scales_h (u16) | scales_l[4] | qs[128], 136 bytes / 256.
// Group g (32 values): 16 nibble bytes at qs + 16*(g&7); byte c holds value c
// (low nibble) and c+16 (high nibble) -> the lane's lo/hi 4-value chunks are the
// low/high nibbles of the four bytes at l0. scale = d * (ls - 32), 6-bit ls.
kernel void gemm_tile_iq4_xs(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/256][136]
    device float*       C [[buffer(2)]],   // [M, N]
    constant GemmTileParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint row_bytes = (p.K / 256u) * 136u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint per = p.ng / 8u;
    const uint g_begin = p.g0 + tgid.y * p.ng + sg * per, g_end = g_begin + per;
    for (uint g = g_begin; g < g_end; ++g) {
        const uint blk_idx = g >> 3, ib = g & 7u;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
            const device uchar* blk = W + size_t(n) * row_bytes + size_t(blk_idx) * 136u;
            const float d = float(*reinterpret_cast<const device half*>(blk));
            const uint sh = as_type<uint>(tile_u8x4(blk)) >> 16;
            const uint sl = as_type<uint>(tile_u8x4(blk + 4u));
            const uint ls = ((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
            const float dl = d * (float(int(ls)) - 32.0f);
            const uchar4 q = tile_u8x4(blk + 8u + 16u * ib + l0);
            const float4 vlo = float4(tile_iq4nl_f[q.x & 0xFu], tile_iq4nl_f[q.y & 0xFu],
                                      tile_iq4nl_f[q.z & 0xFu], tile_iq4nl_f[q.w & 0xFu]);
            const float4 vhi = float4(tile_iq4nl_f[q.x >> 4], tile_iq4nl_f[q.y >> 4],
                                      tile_iq4nl_f[q.z >> 4], tile_iq4nl_f[q.w >> 4]);
            const half4 lo = half4(vlo * dl), hi = half4(vhi * dl);
            first[4u * j + 0u] = lo[0]; first[4u * j + 1u] = lo[1];
            first[4u * j + 2u] = lo[2]; first[4u * j + 3u] = lo[3];
            second[4u * j + 0u] = hi[0]; second[4u * j + 1u] = hi[1];
            second[4u * j + 2u] = hi[2]; second[4u * j + 3u] = hi[3];
        }
        auto a0 = step(g * 32u);
        auto a1 = step(g * 32u + 16u);
        op.run(a0, first, sums);
        op.run(a1, second, sums);
    }

    threadgroup float part[8][512];
    gemm_tile_store(sums, &part[0][0], coord, sg, tid, column0, C, p,
                    (p.cstride != 0u) ? uint(tgid.y) : 0u);
}

// block_q8_0: d (f16) | qs[32] (int8), 34 bytes / 32 values. The lane's two
// 4-value chunks are the int8 bytes at qs + l0 and qs + 16 + l0.
kernel void gemm_tile_q8_0(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/32][34]
    device float*       C [[buffer(2)]],   // [M, N]
    constant GemmTileParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint row_bytes = (p.K / 32u) * 34u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint per = p.ng / 8u;
    const uint g_begin = p.g0 + tgid.y * p.ng + sg * per, g_end = g_begin + per;
    for (uint g = g_begin; g < g_end; ++g) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
            const device uchar* blk = W + size_t(n) * row_bytes + size_t(g) * 34u;
            const float d = float(*reinterpret_cast<const device half*>(blk));
            const half4 lo = half4(float4(tile_i8x4(blk + 2u + l0)) * d);
            const half4 hi = half4(float4(tile_i8x4(blk + 2u + 16u + l0)) * d);
            first[4u * j + 0u] = lo[0]; first[4u * j + 1u] = lo[1];
            first[4u * j + 2u] = lo[2]; first[4u * j + 3u] = lo[3];
            second[4u * j + 0u] = hi[0]; second[4u * j + 1u] = hi[1];
            second[4u * j + 2u] = hi[2]; second[4u * j + 3u] = hi[3];
        }
        auto a0 = step(g * 32u);
        auto a1 = step(g * 32u + 16u);
        op.run(a0, first, sums);
        op.run(a1, second, sums);
    }

    threadgroup float part[8][512];
    gemm_tile_store(sums, &part[0][0], coord, sg, tid, column0, C, p,
                    (p.cstride != 0u) ? uint(tgid.y) : 0u);
}

// block_q4_K: d (f16) | dmin (f16) | scales[12] | qs[128], 144 bytes / 256.
// Sub-block s (32 values) is one nibble plane of the 64-value group jg = s/2:
// q = qs[32*jg + l] >> 4*(s&1); weight = d*sc[s] * q - dmin*mn[s], with the
// eight 6-bit (sc, mn) pairs packed into the 12 bytes at offset 4 exactly like
// get_scale_min_k4. The lane's chunks are the four bytes at 32*jg + 16*h + l0,
// so both 16-value halves of a sub-block are one aligned 4-byte nibble load.
kernel void gemm_tile_q4k(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/256][144]
    device float*       C [[buffer(2)]],   // [M, N]
    constant GemmTileParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint row_bytes = (p.K / 256u) * 144u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint kslice = tgid.y;
    const uint per = p.ng / 8u;
    uint g = p.g0 + kslice * p.ng + sg * per;
    const uint g_end = g + per;
    while (g < g_end) {
        // One 256-value block carries d, dmin and twelve scale bytes for its
        // eight sub-blocks: load the 16-byte header once per column.
        const uint blk_idx = g >> 3, s0 = g & 7u;
        const uint cnt = min(8u - s0, g_end - g);
        uint hdr[4], s0w[4], s1w[4], s2w[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
            const device uchar* blk = W + size_t(n) * row_bytes + size_t(blk_idx) * 144u;
            hdr[j] = as_type<uint>(tile_u8x4(blk));
            s0w[j] = as_type<uint>(tile_u8x4(blk + 4u));
            s1w[j] = as_type<uint>(tile_u8x4(blk + 8u));
            s2w[j] = as_type<uint>(tile_u8x4(blk + 12u));
        }
        for (uint ss = 0; ss < cnt; ++ss) {
            const uint gc = g + ss, s = s0 + ss;
            const uint jg = s >> 1, nib = (s & 1u) ? 4u : 0u;
            auto a0 = step(gc * 32u);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float d = float(as_type<half>(ushort(hdr[j])));
                const float dmin = float(as_type<half>(ushort(hdr[j] >> 16)));
                uint sc, mn;
                if (s < 4u) {
                    sc = (s0w[j] >> (8u * s)) & 0x3Fu;
                    mn = (s1w[j] >> (8u * s)) & 0x3Fu;
                } else {
                    const uint jj = 8u * (s - 4u);
                    const uint q8 = (s2w[j] >> jj) & 0xFFu;
                    const uint q0 = (s0w[j] >> jj) & 0xFFu;
                    const uint q4 = (s1w[j] >> jj) & 0xFFu;
                    sc = (q8 & 0xFu) | ((q0 >> 6) << 4);
                    mn = (q8 >> 4) | ((q4 >> 6) << 4);
                }
                const float ds = d * float(sc), ms = dmin * float(mn);
                const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                const device uchar* blk = W + size_t(n) * row_bytes + size_t(blk_idx) * 144u;
                const uint qlo = (as_type<uint>(tile_u8x4(blk + 16u + 32u * jg + l0)) >> nib) & 0x0F0F0F0Fu;
                const uint qhi = (as_type<uint>(tile_u8x4(blk + 16u + 32u * jg + 16u + l0)) >> nib) & 0x0F0F0F0Fu;
                const half4 lo = half4(float4(as_type<uchar4>(qlo)) * ds - ms);
                const half4 hi = half4(float4(as_type<uchar4>(qhi)) * ds - ms);
                first[4u * j + 0u] = lo[0]; first[4u * j + 1u] = lo[1];
                first[4u * j + 2u] = lo[2]; first[4u * j + 3u] = lo[3];
                second[4u * j + 0u] = hi[0]; second[4u * j + 1u] = hi[1];
                second[4u * j + 2u] = hi[2]; second[4u * j + 3u] = hi[3];
            }
            auto a1 = step(gc * 32u + 16u);
            op.run(a0, first, sums);
            op.run(a1, second, sums);
        }
        g += cnt;
    }

    threadgroup float part[8][512];
    gemm_tile_store(sums, &part[0][0], coord, sg, tid, column0, C, p,
                    (p.cstride != 0u) ? uint(tgid.y) : 0u);
}

// ---- persistent Q4_K tile (prototype; not the default path) --------------
// Same 32-column matmul2d(16, 32, 16) decomposition and the same per-lane Q4_K
// decode as gemm_tile_q4k, but two changes to how the weights are fetched.
//
// 1. Stage. gemm_tile_q4k reads W straight through the matmul2d lane map: for
//    one 32-value group a lane touches 4 bytes of the 16-byte block header and
//    8 bytes of a nibble plane, and the 32 lanes of a warp span eight rows, so a
//    warp instruction issues eight small transactions (a 32-byte sector fetched
//    for 8 bytes used). Here a stage is four consecutive super-blocks of all 32
//    columns, loaded as contiguous 576-byte row segments into threadgroup memory
//    (a stage is 32 * 576 = 18432 B and every warp instruction reads 512
//    contiguous bytes), and the lanes decode from threadgroup memory.
// 2. Persistence. A fixed grid of threadgroups takes column tiles from a device
//    counter (or by tgid stride) and loops, so the tile count no longer sets the
//    grid size.
//
// Pipeline: single threadgroup buffer plus a register prefetch - the global
// loads of stage i+1 are issued into registers before the matmul of stage i and
// written behind one barrier. The staging buffer is reused as the cross-
// simdgroup partial sums (8 * 512 floats) after the K loop.
struct GemmPersistParams {
    uint32_t M;            // live rows, 1..16
    uint32_t N;            // output columns
    uint32_t K;            // reduction length, a multiple of 1024
    uint32_t tiles;        // ceil(N / 32)
    uint32_t n_tgs;        // grid size (static-stride mode only)
    uint32_t use_counter;  // 1 = work counter, 0 = tgid stride
};

constant uint kPersistBlocks = 4u;                     // super-blocks per stage
constant uint kPersistRow = 144u * kPersistBlocks;     // 576 bytes/row/stage
constant uint kPersistU4PerRow = kPersistRow / 16u;    // 36 uint4 per row
constant uint kPersistU4 = 32u * kPersistU4PerRow;     // 1152 uint4 per stage
constant uint kPersistPerRow = 8u;                     // threads per row (32 rows)
constant uint kPersistLds = (kPersistU4PerRow + kPersistPerRow - 1u) / kPersistPerRow;

// Staging geometry: thread (r = tid / 8, o = tid % 8) loads the uint4 at
// u = o + 8 * l of row r, so no division or bounds arithmetic is needed past the
// thread's own row.
kernel void gemm_persist_q4k(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/256][144]
    device float*       C [[buffer(2)]],   // [M, N]
    device atomic_uint* counter [[buffer(3)]],
    constant GemmPersistParams& p [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    threadgroup uint4 stage[kPersistU4];       // 18432 B
    threadgroup uint next_tile;

    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);
    const uint srow = tid / kPersistPerRow;        // staged row this thread feeds
    const uint soff = tid % kPersistPerRow;        // uint4 offset within the row

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();

    const uint nblk = p.K >> 8;
    const uint nst = nblk / kPersistBlocks;
    const uint row_bytes = nblk * 144u;
    const uint groups = kPersistBlocks * 8u;   // 32-value groups per stage
    const uint per = groups / 8u;              // groups per simdgroup
    const uint stride = p.n_tgs;
    const uint base = srow * kPersistU4PerRow + soff;

    uint4 pre[kPersistLds];
    uint tile = p.use_counter ? 0u : uint(tgid.x);
    for (;;) {
        // Taking the next tile is also the barrier that frees the staging
        // buffer after the previous tile's reduction.
        if (p.use_counter) {
            if (tid == 0u) next_tile = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tile = next_tile;
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tile >= p.tiles) break;
        const uint column0 = tile * 32u;
        const uint col = min(column0 + srow, p.N - 1u);

        #pragma unroll
        for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

        // Stage `st`: four super-blocks of this thread's row into pre[].
        auto fetch = [&](uint st) {
            const device uint4* src =
                (const device uint4*)(W + size_t(col) * row_bytes + size_t(st * kPersistBlocks) * 144u);
            #pragma unroll
            for (uint l = 0; l < kPersistLds; ++l) {
                const uint u = soff + kPersistPerRow * l;
                if (u < kPersistU4PerRow) pre[l] = src[u];
            }
        };
        auto publish = [&]() {
            #pragma unroll
            for (uint l = 0; l < kPersistLds; ++l) {
                const uint u = soff + kPersistPerRow * l;
                if (u < kPersistU4PerRow) stage[base + l * kPersistPerRow] = pre[l];
            }
        };

        fetch(0u);
        publish();
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint st = 0; st < nst; ++st) {
            if (st + 1u < nst) fetch(st + 1u);
            #pragma unroll
            for (uint m = 0; m < per; ++m) {
                const uint gi = uint(sg) + 8u * m;      // stage-local group
                const uint g = st * groups + gi;        // 32-value group of K
                const uint bi = gi >> 3;                // super-block within stage
                const uint s = gi & 7u;                 // sub-block within block
                const uint jg = s >> 1, nib = (s & 1u) ? 4u : 0u;
                auto a0 = step(g * 32u);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint row = uint(coord.y) + 8u * j;
                    // Word index of this column's super-block header.
                    const uint4 hw = stage[row * kPersistU4PerRow + bi * 9u];
                    const float d = float(as_type<half>(ushort(hw.x)));
                    const float dmin = float(as_type<half>(ushort(hw.x >> 16)));
                    uint sc, mn;
                    if (s < 4u) {
                        sc = (hw.y >> (8u * s)) & 0x3Fu;
                        mn = (hw.z >> (8u * s)) & 0x3Fu;
                    } else {
                        const uint jj = 8u * (s - 4u);
                        const uint q8 = (hw.w >> jj) & 0xFFu;
                        const uint q0 = (hw.y >> jj) & 0xFFu;
                        const uint q4 = (hw.z >> jj) & 0xFFu;
                        sc = (q8 & 0xFu) | ((q0 >> 6) << 4);
                        mn = (q8 >> 4) | ((q4 >> 6) << 4);
                    }
                    const float ds = d * float(sc), ms = dmin * float(mn);
                    // Nibble plane word: byte offset 16 + 32*jg + l0 within the block;
                    // 32*jg is 2 uint4, l0 selects a word of the uint4 at +16.
                    const uint4 qw = stage[row * kPersistU4PerRow + bi * 9u + 1u + 2u * jg];
                    const uint4 qw2 = stage[row * kPersistU4PerRow + bi * 9u + 2u + 2u * jg];
                    const uint qword = (l0 == 0u) ? qw.x : (l0 == 4u) ? qw.y : (l0 == 8u) ? qw.z : qw.w;
                    const uint qword2 = (l0 == 0u) ? qw2.x : (l0 == 4u) ? qw2.y : (l0 == 8u) ? qw2.z : qw2.w;
                    const uint qlo = (qword >> nib) & 0x0F0F0F0Fu;
                    const uint qhi = (qword2 >> nib) & 0x0F0F0F0Fu;
                    const half4 lo = half4(float4(as_type<uchar4>(qlo)) * ds - ms);
                    const half4 hi = half4(float4(as_type<uchar4>(qhi)) * ds - ms);
                    first[4u * j + 0u] = lo[0]; first[4u * j + 1u] = lo[1];
                    first[4u * j + 2u] = lo[2]; first[4u * j + 3u] = lo[3];
                    second[4u * j + 0u] = hi[0]; second[4u * j + 1u] = hi[1];
                    second[4u * j + 2u] = hi[2]; second[4u * j + 3u] = hi[3];
                }
                auto a1 = step(g * 32u + 16u);
                op.run(a0, first, sums);
                op.run(a1, second, sums);
            }
            if (st + 1u < nst) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                publish();
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* part = (threadgroup float*)stage;
        #pragma unroll
        for (ushort e = 0; e < sums.get_capacity(); ++e) {
            const uint row = uint(coord.y) + 8u * ((e >> 2) & 1u);
            const uint colx = uint(coord.x) + 16u * (e >> 3) + (e & 3u);
            part[uint(sg) * 512u + row * 32u + colx] = float(sums[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 512u; idx += 256u) {
            const uint row = idx / 32u, c2 = idx % 32u;
            if (row < p.M && column0 + c2 < p.N) {
                float v = part[idx];
                #pragma unroll
                for (uint s = 1; s < 8u; ++s) v += part[s * 512u + idx];
                C[size_t(row) * p.N + column0 + c2] = v;
            }
        }
        tile += stride;
    }
}

// block_q5_K: d (f16) | dmin (f16) | scales[12] | qh[32] | qs[128], 176 bytes.
// Same nibble planes as q4_K plus a fifth bit: qh[l] holds the high bit of the
// value at l in all four 64-value groups, one bit per group per nibble plane
// (bit 2*(s/2) + (s&1)). The lane reads the four qh bytes at 16*h + l0.
kernel void gemm_tile_q5k(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/256][176]
    device float*       C [[buffer(2)]],   // [M, N]
    constant GemmTileParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint row_bytes = (p.K / 256u) * 176u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint kslice = tgid.y;
    const uint per = p.ng / 8u;
    uint g = p.g0 + kslice * p.ng + sg * per;
    const uint g_end = g + per;
    while (g < g_end) {
        const uint blk_idx = g >> 3, s0 = g & 7u;
        const uint cnt = min(8u - s0, g_end - g);
        uint hdr[4], s0w[4], s1w[4], s2w[4], qhw0[4], qhw1[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
            const device uchar* blk = W + size_t(n) * row_bytes + size_t(blk_idx) * 176u;
            hdr[j] = as_type<uint>(tile_u8x4(blk));
            s0w[j] = as_type<uint>(tile_u8x4(blk + 4u));
            s1w[j] = as_type<uint>(tile_u8x4(blk + 8u));
            s2w[j] = as_type<uint>(tile_u8x4(blk + 12u));
            qhw0[j] = as_type<uint>(tile_u8x4(blk + 16u + l0));
            qhw1[j] = as_type<uint>(tile_u8x4(blk + 16u + 16u + l0));
        }
        for (uint ss = 0; ss < cnt; ++ss) {
            const uint gc = g + ss, s = s0 + ss;
            const uint jg = s >> 1, nib = (s & 1u) ? 4u : 0u;
            const uint hbit = 2u * jg + (s & 1u);
            auto a0 = step(gc * 32u);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float d = float(as_type<half>(ushort(hdr[j])));
                const float dmin = float(as_type<half>(ushort(hdr[j] >> 16)));
                uint sc, mn;
                if (s < 4u) {
                    sc = (s0w[j] >> (8u * s)) & 0x3Fu;
                    mn = (s1w[j] >> (8u * s)) & 0x3Fu;
                } else {
                    const uint jj = 8u * (s - 4u);
                    const uint q8 = (s2w[j] >> jj) & 0xFFu;
                    const uint q0 = (s0w[j] >> jj) & 0xFFu;
                    const uint q4 = (s1w[j] >> jj) & 0xFFu;
                    sc = (q8 & 0xFu) | ((q0 >> 6) << 4);
                    mn = (q8 >> 4) | ((q4 >> 6) << 4);
                }
                const float ds = d * float(sc), ms = dmin * float(mn);
                const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                const device uchar* blk = W + size_t(n) * row_bytes + size_t(blk_idx) * 176u;
                const uint qlo = (((as_type<uint>(tile_u8x4(blk + 48u + 32u * jg + l0)) >> nib) & 0x0F0F0F0Fu) |
                                  (((qhw0[j] >> hbit) & 0x01010101u) << 4));
                const uint qhi = (((as_type<uint>(tile_u8x4(blk + 48u + 32u * jg + 16u + l0)) >> nib) & 0x0F0F0F0Fu) |
                                  (((qhw1[j] >> hbit) & 0x01010101u) << 4));
                const half4 lo = half4(float4(as_type<uchar4>(qlo)) * ds - ms);
                const half4 hi = half4(float4(as_type<uchar4>(qhi)) * ds - ms);
                first[4u * j + 0u] = lo[0]; first[4u * j + 1u] = lo[1];
                first[4u * j + 2u] = lo[2]; first[4u * j + 3u] = lo[3];
                second[4u * j + 0u] = hi[0]; second[4u * j + 1u] = hi[1];
                second[4u * j + 2u] = hi[2]; second[4u * j + 3u] = hi[3];
            }
            auto a1 = step(gc * 32u + 16u);
            op.run(a0, first, sums);
            op.run(a1, second, sums);
        }
        g += cnt;
    }

    threadgroup float part[8][512];
    gemm_tile_store(sums, &part[0][0], coord, sg, tid, column0, C, p,
                    (p.cstride != 0u) ? uint(tgid.y) : 0u);
}

// ---- layout probes -------------------------------------------------------
// Single-run matmul2d probes: fill the right-input cooperative tensor with a
// unique small integer per (lane, element), multiply by a one-hot A, and dump
// the raw destination words. The (value, k) pairs recovered from `out` give the
// exact lane/element -> (k, n) map of both cooperative tensors, with no
// assumption about the layout.
struct ProbeParams {
    uint32_t K;    // A row stride (32 for the K=32 probes)
};

kernel void probe_mm32(   // M=16, K=32, N=32, one simdgroup
    device const half* A [[buffer(0)]],
    device float*      out [[buffer(1)]],
    constant ProbeParams& p [[buffer(2)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto a = tensor(const_cast<device half*>(A), extents<int, 32, 16>(), array<int, 2>{1, int(p.K)});
    auto sums = op.template get_destination_cooperative_tensor<decltype(a), decltype(right), float>();
    const uint capR = right.get_capacity();
    #pragma unroll
    for (ushort e = 0; e < capR; ++e) right[e] = half(1.0f + float(lane * capR + e));
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
    op.run(a, right, sums);
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) out[lane * 64u + e] = float(sums[e]);
}

kernel void probe_mm8(    // M=8, K=16, N=32, one simdgroup
    device const half* A [[buffer(0)]],
    device float*      out [[buffer(1)]],
    constant ProbeParams& p [[buffer(2)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr auto desc = matmul2d_descriptor(8, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto a = tensor(const_cast<device half*>(A), extents<int, 16, 8>(), array<int, 2>{1, int(p.K)});
    auto sums = op.template get_destination_cooperative_tensor<decltype(a), decltype(right), float>();
    const uint capR = right.get_capacity();
    #pragma unroll
    for (ushort e = 0; e < capR; ++e) right[e] = half(1.0f + float(lane * capR + e));
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
    op.run(a, right, sums);
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) out[lane * 64u + e] = float(sums[e]);
}

kernel void probe_mm16n(  // M=16, N=16, K=16, one simdgroup (16-column tile)
    device const half* A [[buffer(0)]],
    device float*      out [[buffer(1)]],
    constant ProbeParams& p [[buffer(2)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto a = tensor(const_cast<device half*>(A), extents<int, 16, 16>(), array<int, 2>{1, int(p.K)});
    auto sums = op.template get_destination_cooperative_tensor<decltype(a), decltype(right), float>();
    const uint capR = right.get_capacity();
    #pragma unroll
    for (ushort e = 0; e < capR; ++e) right[e] = half(1.0f + float(lane * capR + e));
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
    op.run(a, right, sums);
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) out[lane * 64u + e] = float(sums[e]);
}

struct TileReduceParams {
    uint32_t M, N, sp;
};

// Second stage of the K split: sum the sp fp32 partials of every live output
// element in slice order 0..sp-1. Fixed order, no atomics, so repeated runs of
// the same input produce identical bits.
kernel void gemm_tile_reduce(
    device const float* P [[buffer(0)]],   // [sp, M, N]
    device float*       Y [[buffer(1)]],   // [M, N]
    constant TileReduceParams& q [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = q.M * q.N;
    if (gid >= total) return;
    float v = P[gid];
    for (uint s = 1; s < q.sp; ++s) v += P[size_t(s) * total + gid];
    Y[gid] = v;
}

// X[M, K] f32 -> A[16, K] f16, rows >= M zeroed (the tile's A fragment is 16
// rows; the unused rows must not hold stale NaNs).
kernel void cast_x_f32_to_f16_pad16(
    device const float* X [[buffer(0)]],
    device half*        A [[buffer(1)]],
    constant GemmTileParams& p [[buffer(2)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    const uint row = tgid.y, k = tgid.x * 256u + tid;
    if (k >= p.K) return;
    A[size_t(row) * p.K + k] = (row < p.M) ? half(X[size_t(row) * p.K + k]) : half(0.0f);
}

// ---------------------------------------------------------------------------
// Fused MoE gate+up+SwiGLU and down+weighted for decode/verify, where every
// (token, slot) selection is one live row of its expert's weights.
//
// Two alternatives were measured and rejected for this shape:
//  * matmul2d tiles (the dense path above): a selection has a single live row,
//    so a 16-row A tile spends 16x the MMA work of the dots. Gate+up is
//    0.27 GFLOP of dots (4.3 GFLOP of tiles), and the dense Out tile sustains
//    ~18 TFLOP/s at 16 rows, i.e. >=0.24 ms per layer just issuing them,
//    against 0.19 ms for the whole current GEMV pair.
//  * staging each threadgroup's four weight rows with 16-byte loads: every
//    block's 2-byte d field puts the per-lane fields at a 2-mod-16 offset, so
//    the staged decode needs more loads than the direct read (measured 0.220
//    vs 0.186 ms per layer for the pair).
//
// These kernels keep the direct per-lane block_iq3_s read and cut activation
// traffic instead: one warp owns four output columns and keeps its 8 x values
// in registers across them, so a threadgroup covers 16 columns and the same x
// load feeds four gate and four up dots. A layer otherwise re-reads the 8 KB
// token row 128 times (64 MB of L2 traffic against 57 MB of weights).
//
// gate+up: grid (N/16, M*top_k), 128 threads, one warp = 4 columns x (gate, up).
// down+weighted: grid (N/16, M), 128 threads, one warp = 4 columns, all top_k
// slots folded into the register accumulators.
// Measured at the real distribution (57-expert pool, M=8): 0.201 vs 0.186
// ms/layer for the fused pair in shaders/nuomi_iq3s_moe.metal. The x reuse
// trims the decode floor (0.1066 vs 0.1085 ms for gate+up with the weights in
// cache) but the larger threadgroups give half as many blocks in flight
// (2048 vs 4096), which costs more on the cold-weight side; exposed as the
// measured alternative, not the default.
struct MoeTileParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t expert_stride_bytes;
};

// block_iq3_s (110 B / 256): d f16 | qs[64] | qh[8] | signs[32] | scales[4].
// The lane owns values [8*lane, 8*lane+8) of each 32-value group: its qs u16
// (qs + 8*(lane>>2) + 2*(lane&3)) holds the two 4-value grid indices of entries
// 2*(lane&3) and 2*(lane&3)+1, qh's bit pair selects their ninth bit, and
// signs[4*(lane>>2) + (lane&3)] holds the eight signs.
inline float moe_dot8_iq3s_dev(const device uchar* blk, ushort lane,
                              float4 xv0, float4 xv1) {
    const float d = float(as_type<half>(*(const device ushort*)blk));
    const uint lb = lane & 3u, g32 = lane >> 2;
    const uint qp = *(const device ushort*)(blk + 2u + 8u * g32 + 2u * lb);
    const uint qhv = blk[66u + g32];
    const uint sgn = blk[74u + 4u * g32 + lb];
    const uint scb = blk[106u + (g32 >> 1)];
    const float coef = d * float(1u + 2u * ((g32 & 1u) ? (scb >> 4) : (scb & 0xFu)));
    const uint gi0 = (qp & 0xFFu) | ((qhv << (8u - 2u * lb)) & 256u);
    const uint gi1 = (qp >> 8u) | ((qhv << (7u - 2u * lb)) & 256u);
    const uint g0 = iq3s_grid[gi0];
    const uint g1 = iq3s_grid[gi1];
    float4 w0 = float4(as_type<uchar4>(g0)) * coef;
    float4 w1 = float4(as_type<uchar4>(g1)) * coef;
    w0 = select(w0, -w0, bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
    w1 = select(w1, -w1, bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
    return dot(w0, xv0) + dot(w1, xv1);
}

kernel void moe_iq3s_gu_c16(
    device const float*  X         [[buffer(0)]],
    device const uchar*  W_gate    [[buffer(1)]],
    device const uchar*  W_up      [[buffer(2)]],
    device const uint*   exp_ids   [[buffer(3)]],
    device float*        Y_act     [[buffer(4)]],
    constant MoeTileParams& p      [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]])
{
    const uint col0 = tgid.x * 16u + sg * 4u;
    const uint u = tgid.y;
    if (col0 + 3u >= p.N || u >= p.M * p.top_k) return;
    const uint row_bytes = (p.K >> 8) * 110u;
    const uint wbase = exp_ids[u] * p.expert_stride_bytes + col0 * row_bytes;
    const device uchar* g0 = W_gate + wbase;
    const device uchar* u0 = W_up + wbase;
    const device float* xm = X + size_t(u / p.top_k) * p.K + lane * 8u;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    const uint nb = p.K >> 8;
    for (uint b = 0; b < nb; ++b) {
        const float4 xv0 = *(const device float4*)(xm + (b << 8));
        const float4 xv1 = *(const device float4*)(xm + (b << 8) + 4u);
        const uint boff = b * 110u;
        const device uchar* gb = g0 + boff;
        const device uchar* ub = u0 + boff;
        ag0 += moe_dot8_iq3s_dev(gb, lane, xv0, xv1);
        au0 += moe_dot8_iq3s_dev(ub, lane, xv0, xv1);
        ag1 += moe_dot8_iq3s_dev(gb + row_bytes, lane, xv0, xv1);
        au1 += moe_dot8_iq3s_dev(ub + row_bytes, lane, xv0, xv1);
        ag2 += moe_dot8_iq3s_dev(gb + 2u * row_bytes, lane, xv0, xv1);
        au2 += moe_dot8_iq3s_dev(ub + 2u * row_bytes, lane, xv0, xv1);
        ag3 += moe_dot8_iq3s_dev(gb + 3u * row_bytes, lane, xv0, xv1);
        au3 += moe_dot8_iq3s_dev(ub + 3u * row_bytes, lane, xv0, xv1);
    }
    const float sg0 = simd_sum(ag0), su0 = simd_sum(au0);
    const float sg1 = simd_sum(ag1), su1 = simd_sum(au1);
    const float sg2 = simd_sum(ag2), su2 = simd_sum(au2);
    const float sg3 = simd_sum(ag3), su3 = simd_sum(au3);
    if (lane == 0) {
        const float4 gv = float4(sg0, sg1, sg2, sg3);
        const float4 uv = float4(su0, su1, su2, su3);
        device float4* dst = (device float4*)(Y_act + size_t(u) * p.N + col0);
        *dst = (gv / (1.0f + exp(-gv))) * uv;
    }
}

kernel void moe_iq3s_dn_c16(
    device const float*  X         [[buffer(0)]],
    device const uchar*  W_down    [[buffer(1)]],
    device const uint*   exp_ids   [[buffer(2)]],
    device const float*  wts       [[buffer(3)]],
    device float*        Y         [[buffer(4)]],
    constant MoeTileParams& p      [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]])
{
    const uint col0 = tgid.x * 16u + sg * 4u;
    const uint m = tgid.y;
    if (col0 + 3u >= p.N || m >= p.M) return;
    const uint row_bytes = (p.K >> 8) * 110u;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    const uint nb = p.K >> 8;
    for (uint s = 0; s < p.top_k; ++s) {
        const uint e = exp_ids[size_t(m) * p.top_k + s];
        const device uchar* w = W_down + e * p.expert_stride_bytes + col0 * row_bytes;
        const device float* xm = X + (size_t(m) * p.top_k + s) * p.K + lane * 8u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = 0; b < nb; ++b) {
            const float4 xv0 = *(const device float4*)(xm + (b << 8));
            const float4 xv1 = *(const device float4*)(xm + (b << 8) + 4u);
            const device uchar* wb = w + b * 110u;
            a0 += moe_dot8_iq3s_dev(wb, lane, xv0, xv1);
            a1 += moe_dot8_iq3s_dev(wb + row_bytes, lane, xv0, xv1);
            a2 += moe_dot8_iq3s_dev(wb + 2u * row_bytes, lane, xv0, xv1);
            a3 += moe_dot8_iq3s_dev(wb + 3u * row_bytes, lane, xv0, xv1);
        }
        const float ew = wts[size_t(m) * p.top_k + s];
        t0 = fma(ew, simd_sum(a0), t0);
        t1 = fma(ew, simd_sum(a1), t1);
        t2 = fma(ew, simd_sum(a2), t2);
        t3 = fma(ew, simd_sum(a3), t3);
    }
    if (lane == 0) {
        device float4* dst = (device float4*)(Y + size_t(m) * p.N + col0);
        *dst = float4(t0, t1, t2, t3);
    }
}

// DIAGNOSTIC (tests/test_moe_tile.cpp): streams the gate+up weight spans with
// uint4 loads and no decode, the memory ceiling of the MoE access pattern.
// Grid and thread count match moe_iq3s_gu_c16.
kernel void moe_probe_stream(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up   [[buffer(1)]],
    device const uint*  exp_ids [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant MoeTileParams& p  [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint col0 = tgid.x * 16u, u = tgid.y;
    if (col0 >= p.N || u >= p.M * p.top_k) return;
    const uint row_bytes = (p.K >> 8) * 110u;
    const uint n16 = (16u * row_bytes) >> 4;
    const size_t base = size_t(exp_ids[u]) * size_t(p.expert_stride_bytes) + size_t(col0) * row_bytes;
    const device uint4* gs = (const device uint4*)(W_gate + base);
    const device uint4* us = (const device uint4*)(W_up + base);
    uint acc = 0;
    for (uint i = tid; i < n16; i += 128u) {
        const uint4 a = gs[i], b = us[i];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
    }
    if (acc == 0xdeadbeefu) out[size_t(u) * (p.N / 16u) + tgid.x] = float(lane);
}

// ---- paired / pipelined register-fragment tiles (Q4_K, Q5_K) -------------
// gemm_tile_q4k/q5k load one 32-value group's weight words, decode them into the
// matmul2d right-input fragments and then run that group's two K=16 tensor ops,
// so each group pays a device-load stall before its MMA and the next group's
// loads wait for the MMA. Two changes here; both keep the lane map, the fragment
// fill and the MMA order, so the output is bit-identical to gemm_tile_*.
//
// 1. Pairing. Sub-blocks 2k and 2k+1 of a super-block are the low and high
//    nibbles of the same plane words, so one 4-byte load per column per plane
//    serves both groups: eight quant words per super-block instead of sixteen,
//    four load batches instead of eight, and each batch feeds four tensor ops
//    instead of two. Slices must therefore start on a pair boundary, i.e.
//    per = ng/8 must be even (K % 512 == 0 for the tile's single-pass grid).
// 2. Prefetch. With p.pipe != 0 the next pair's eight words are loaded into
//    registers before the current pair's four runs, so their latency overlaps
//    the tensor ops. p.pipe == 0 issues them after the runs - the serialized
//    control with identical pairing and arithmetic.
struct GemmTilePipeParams {
    uint32_t M, N, K, g0, ng, cstride, pipe;
};

kernel void gemm_tile_q4k_pl(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/256][144]
    device float*       C [[buffer(2)]],   // [M, N]
    constant GemmTilePipeParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint row_bytes = (p.K / 256u) * 144u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint per = p.ng / 8u;
    uint g = p.g0 + tgid.y * p.ng + uint(sg) * per;
    const uint g_end = g + per;

    uint hdr[4], s0w[4], s1w[4], s2w[4];   // super-block header per column
    uint qp[4], qp2[4];                    // current pair's plane words
    uint qn[4], qn2[4];                    // next pair's

#define TILE_EMIT_Q4K(GG) do { \
        const uint s_ = (GG) & 7u; \
        const uint nib_ = (s_ & 1u) ? 4u : 0u; \
        auto a0_ = step((GG) * 32u); \
        _Pragma("clang loop unroll(full)") \
        for (uint j = 0; j < 4; ++j) { \
            const float d_ = float(as_type<half>(ushort(hdr[j]))); \
            const float dmin_ = float(as_type<half>(ushort(hdr[j] >> 16))); \
            uint sc_, mn_; \
            if (s_ < 4u) { \
                sc_ = (s0w[j] >> (8u * s_)) & 0x3Fu; \
                mn_ = (s1w[j] >> (8u * s_)) & 0x3Fu; \
            } else { \
                const uint jj_ = 8u * (s_ - 4u); \
                const uint q8_ = (s2w[j] >> jj_) & 0xFFu; \
                const uint q0_ = (s0w[j] >> jj_) & 0xFFu; \
                const uint q4_ = (s1w[j] >> jj_) & 0xFFu; \
                sc_ = (q8_ & 0xFu) | ((q0_ >> 6) << 4); \
                mn_ = (q8_ >> 4) | ((q4_ >> 6) << 4); \
            } \
            const float ds_ = d_ * float(sc_), ms_ = dmin_ * float(mn_); \
            const uint qlo_ = (qp[j] >> nib_) & 0x0F0F0F0Fu; \
            const uint qhi_ = (qp2[j] >> nib_) & 0x0F0F0F0Fu; \
            const half4 lo_ = half4(float4(as_type<uchar4>(qlo_)) * ds_ - ms_); \
            const half4 hi_ = half4(float4(as_type<uchar4>(qhi_)) * ds_ - ms_); \
            first[4u * j + 0u] = lo_[0]; first[4u * j + 1u] = lo_[1]; \
            first[4u * j + 2u] = lo_[2]; first[4u * j + 3u] = lo_[3]; \
            second[4u * j + 0u] = hi_[0]; second[4u * j + 1u] = hi_[1]; \
            second[4u * j + 2u] = hi_[2]; second[4u * j + 3u] = hi_[3]; \
        } \
        auto a1_ = step((GG) * 32u + 16u); \
        op.run(a0_, first, sums); \
        op.run(a1_, second, sums); \
    } while (0)

    uint cur_blk = g >> 3;
    {
        // Prime: header of the first super-block and the first pair's words.
        const uint boff = cur_blk * 144u;
        const uint qoff = boff + 16u + 32u * ((g & 7u) >> 1);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
            const device uchar* base = W + size_t(n) * row_bytes;
            const device uchar* blk = base + boff;
            hdr[j] = as_type<uint>(tile_u8x4(blk));
            s0w[j] = as_type<uint>(tile_u8x4(blk + 4u));
            s1w[j] = as_type<uint>(tile_u8x4(blk + 8u));
            s2w[j] = as_type<uint>(tile_u8x4(blk + 12u));
            const device uchar* qb = base + qoff + l0;
            qp[j] = as_type<uint>(tile_u8x4(qb));
            qp2[j] = as_type<uint>(tile_u8x4(qb + 16u));
        }
    }

    while (g < g_end) {
        const uint g2 = g + 2u;                    // next pair
        const bool more = g2 < g_end;
        const bool new_block = more && ((g2 >> 3) != cur_blk);
        if (p.pipe != 0u && more) {
            const uint qoff = (g2 >> 3) * 144u + 16u + 32u * ((g2 & 7u) >> 1);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                const device uchar* qb = W + size_t(n) * row_bytes + qoff + l0;
                qn[j] = as_type<uint>(tile_u8x4(qb));
                qn2[j] = as_type<uint>(tile_u8x4(qb + 16u));
            }
        }

        TILE_EMIT_Q4K(g);
        TILE_EMIT_Q4K(g + 1u);

        if (more) {
            if (p.pipe != 0u) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) { qp[j] = qn[j]; qp2[j] = qn2[j]; }
            } else {
                const uint qoff = (g2 >> 3) * 144u + 16u + 32u * ((g2 & 7u) >> 1);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                    const device uchar* qb = W + size_t(n) * row_bytes + qoff + l0;
                    qp[j] = as_type<uint>(tile_u8x4(qb));
                    qp2[j] = as_type<uint>(tile_u8x4(qb + 16u));
                }
            }
            if (new_block) {
                const uint boff = (g2 >> 3) * 144u;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                    const device uchar* blk = W + size_t(n) * row_bytes + boff;
                    hdr[j] = as_type<uint>(tile_u8x4(blk));
                    s0w[j] = as_type<uint>(tile_u8x4(blk + 4u));
                    s1w[j] = as_type<uint>(tile_u8x4(blk + 8u));
                    s2w[j] = as_type<uint>(tile_u8x4(blk + 12u));
                }
                cur_blk = g2 >> 3;
            }
        }
        g = g2;
    }

    threadgroup float part[4096];
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        const uint row = uint(coord.y) + 8u * ((e >> 2) & 1u);
        const uint col = uint(coord.x) + 16u * (e >> 3) + (e & 3u);
        part[uint(sg) * 512u + row * 32u + col] = float(sums[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint slice_idx = (p.cstride != 0u) ? uint(tgid.y) : 0u;
    device float* Cs = C + size_t(slice_idx) * p.cstride;
    for (uint idx = tid; idx < 512u; idx += 256u) {
        const uint row = idx / 32u, col = idx % 32u;
        if (row < p.M && column0 + col < p.N) {
            float v = part[idx];
            #pragma unroll
            for (uint q = 1u; q < 8u; ++q) v += part[q * 512u + idx];
            Cs[size_t(row) * p.N + column0 + col] = v;
        }
    }
}

kernel void gemm_tile_q5k_pl(
    device const half*  A [[buffer(0)]],   // [16, K]
    device const uchar* W [[buffer(1)]],   // [N][K/256][176]
    device float*       C [[buffer(2)]],   // [M, N]
    constant GemmTilePipeParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]],
    ushort sg                  [[simdgroup_index_in_threadgroup]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    const uint column0 = tgid.x * 32u;
    if (column0 >= p.N) return;
    const uint row_bytes = (p.K / 256u) * 176u;
    const ushort2 coord = ushort2(((lane >> 3) & 1u) * 8 + (lane & 1u) * 4,
                                  ((lane >> 4) & 1u) * 4 + ((lane >> 1) & 3u));
    const uint l0 = 4u * (coord.x / 4u);

    auto step = [&](uint input) {
        return tensor(const_cast<device half*>(A) + input, extents<int, 16, 16>(),
                      array<int, 2>{1, int(p.K)});
    };
    constexpr auto descriptor = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto slice = step(0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    const uint per = p.ng / 8u;
    uint g = p.g0 + tgid.y * p.ng + uint(sg) * per;
    const uint g_end = g + per;

    uint hdr[4], s0w[4], s1w[4], s2w[4], qhw0[4], qhw1[4];
    uint qp[4], qp2[4], qn[4], qn2[4];

#define TILE_EMIT_Q5K(GG) do { \
        const uint s_ = (GG) & 7u; \
        const uint jg_ = s_ >> 1, nib_ = (s_ & 1u) ? 4u : 0u; \
        const uint hbit_ = 2u * jg_ + (s_ & 1u); \
        auto a0_ = step((GG) * 32u); \
        _Pragma("clang loop unroll(full)") \
        for (uint j = 0; j < 4; ++j) { \
            const float d_ = float(as_type<half>(ushort(hdr[j]))); \
            const float dmin_ = float(as_type<half>(ushort(hdr[j] >> 16))); \
            uint sc_, mn_; \
            if (s_ < 4u) { \
                sc_ = (s0w[j] >> (8u * s_)) & 0x3Fu; \
                mn_ = (s1w[j] >> (8u * s_)) & 0x3Fu; \
            } else { \
                const uint jj_ = 8u * (s_ - 4u); \
                const uint q8_ = (s2w[j] >> jj_) & 0xFFu; \
                const uint q0_ = (s0w[j] >> jj_) & 0xFFu; \
                const uint q4_ = (s1w[j] >> jj_) & 0xFFu; \
                sc_ = (q8_ & 0xFu) | ((q0_ >> 6) << 4); \
                mn_ = (q8_ >> 4) | ((q4_ >> 6) << 4); \
            } \
            const float ds_ = d_ * float(sc_), ms_ = dmin_ * float(mn_); \
            const uint qlo_ = (((qp[j] >> nib_) & 0x0F0F0F0Fu) | \
                               (((qhw0[j] >> hbit_) & 0x01010101u) << 4)); \
            const uint qhi_ = (((qp2[j] >> nib_) & 0x0F0F0F0Fu) | \
                               (((qhw1[j] >> hbit_) & 0x01010101u) << 4)); \
            const half4 lo_ = half4(float4(as_type<uchar4>(qlo_)) * ds_ - ms_); \
            const half4 hi_ = half4(float4(as_type<uchar4>(qhi_)) * ds_ - ms_); \
            first[4u * j + 0u] = lo_[0]; first[4u * j + 1u] = lo_[1]; \
            first[4u * j + 2u] = lo_[2]; first[4u * j + 3u] = lo_[3]; \
            second[4u * j + 0u] = hi_[0]; second[4u * j + 1u] = hi_[1]; \
            second[4u * j + 2u] = hi_[2]; second[4u * j + 3u] = hi_[3]; \
        } \
        auto a1_ = step((GG) * 32u + 16u); \
        op.run(a0_, first, sums); \
        op.run(a1_, second, sums); \
    } while (0)

    uint cur_blk = g >> 3;
    {
        const uint boff = cur_blk * 176u;
        const uint qoff = boff + 48u + 32u * ((g & 7u) >> 1);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
            const device uchar* base = W + size_t(n) * row_bytes;
            const device uchar* blk = base + boff;
            hdr[j] = as_type<uint>(tile_u8x4(blk));
            s0w[j] = as_type<uint>(tile_u8x4(blk + 4u));
            s1w[j] = as_type<uint>(tile_u8x4(blk + 8u));
            s2w[j] = as_type<uint>(tile_u8x4(blk + 12u));
            qhw0[j] = as_type<uint>(tile_u8x4(blk + 16u + l0));
            qhw1[j] = as_type<uint>(tile_u8x4(blk + 16u + 16u + l0));
            const device uchar* qb = base + qoff + l0;
            qp[j] = as_type<uint>(tile_u8x4(qb));
            qp2[j] = as_type<uint>(tile_u8x4(qb + 16u));
        }
    }

    while (g < g_end) {
        const uint g2 = g + 2u;
        const bool more = g2 < g_end;
        const bool new_block = more && ((g2 >> 3) != cur_blk);
        if (p.pipe != 0u && more) {
            const uint qoff = (g2 >> 3) * 176u + 48u + 32u * ((g2 & 7u) >> 1);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                const device uchar* qb = W + size_t(n) * row_bytes + qoff + l0;
                qn[j] = as_type<uint>(tile_u8x4(qb));
                qn2[j] = as_type<uint>(tile_u8x4(qb + 16u));
            }
        }

        TILE_EMIT_Q5K(g);
        TILE_EMIT_Q5K(g + 1u);

        if (more) {
            if (p.pipe != 0u) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) { qp[j] = qn[j]; qp2[j] = qn2[j]; }
            } else {
                const uint qoff = (g2 >> 3) * 176u + 48u + 32u * ((g2 & 7u) >> 1);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                    const device uchar* qb = W + size_t(n) * row_bytes + qoff + l0;
                    qp[j] = as_type<uint>(tile_u8x4(qb));
                    qp2[j] = as_type<uint>(tile_u8x4(qb + 16u));
                }
            }
            if (new_block) {
                const uint boff = (g2 >> 3) * 176u;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = min(column0 + uint(coord.y) + 8u * j, p.N - 1u);
                    const device uchar* blk = W + size_t(n) * row_bytes + boff;
                    hdr[j] = as_type<uint>(tile_u8x4(blk));
                    s0w[j] = as_type<uint>(tile_u8x4(blk + 4u));
                    s1w[j] = as_type<uint>(tile_u8x4(blk + 8u));
                    s2w[j] = as_type<uint>(tile_u8x4(blk + 12u));
                    qhw0[j] = as_type<uint>(tile_u8x4(blk + 16u + l0));
                    qhw1[j] = as_type<uint>(tile_u8x4(blk + 16u + 16u + l0));
                }
                cur_blk = g2 >> 3;
            }
        }
        g = g2;
    }

    threadgroup float part[4096];
    #pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        const uint row = uint(coord.y) + 8u * ((e >> 2) & 1u);
        const uint col = uint(coord.x) + 16u * (e >> 3) + (e & 3u);
        part[uint(sg) * 512u + row * 32u + col] = float(sums[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint slice_idx = (p.cstride != 0u) ? uint(tgid.y) : 0u;
    device float* Cs = C + size_t(slice_idx) * p.cstride;
    for (uint idx = tid; idx < 512u; idx += 256u) {
        const uint row = idx / 32u, col = idx % 32u;
        if (row < p.M && column0 + col < p.N) {
            float v = part[idx];
            #pragma unroll
            for (uint q = 1u; q < 8u; ++q) v += part[q * 512u + idx];
            Cs[size_t(row) * p.N + column0 + col] = v;
        }
    }
}
