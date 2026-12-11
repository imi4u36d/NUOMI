// Fused IQ3_S decode/verify MoE pair for small M (DFlash2 verify rows, 5..8).
//
// moe_iq3s_gu: one dispatch, gate+up+SwiGLU. Grid (N/8, M*top_k), 128 threads:
// one simdgroup owns 2 output rows, one threadgroup owns one (token, slot)
// selection. The K loop is unrolled 2x (512 elements) to keep more weight and
// activation loads in flight.
//
// moe_iq3s_dn: one dispatch, down+weighted. Grid (N/4, M), 256 threads (one
// slot per simdgroup): the two K blocks are unrolled into one iteration and
// the slot sums are reduced across simdgroups in threadgroup memory, so the
// weighted slot reduce is folded in (no separate reduce dispatch).
//
// Host preconditions: K % 256 == 0 (contiguous IQ3_S blocks), top_k <= 8,
// gate and up share one weight layout (same type, same expert_stride_bytes).
// Row bounds are checked against N, so any N is handled.
#pragma once

#include "nuomi_common.metal"

struct MoeGemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t expert_stride_bytes;
    uint32_t x_per_k; // unused here; kept for buffer-layout parity
};

// IQ3_S block decode + dot, the block_iq3_s layout from
// shaders/nuomi_quant_gemv.metal (dot8_iq3_s).
inline float dot8_iq3_s(const device uint8_t* blk, uint lane, float4 xv0, float4 xv1,
                        float sum_x) {
    (void)sum_x;
    float d = load_f16_a2(blk);
    auto qs = blk + 2;
    auto qh = blk + 2 + 64;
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

inline void load_x4_contig(const device float* xm_chunk, uint lane,
                           thread float4& xv0, thread float4& xv1) {
    const device float4* xp = (const device float4*)(xm_chunk + lane * 8u);
    xv0 = xp[0];
    xv1 = xp[1];
}

kernel void moe_iq3s_gu(
    const device float* X        [[buffer(0)]],
    const device uint8_t* W_gate [[buffer(1)]],
    const device uint8_t* W_up   [[buffer(2)]],
    const device uint32_t* exp_ids [[buffer(3)]],
    device float* Y_act          [[buffer(4)]],
    constant MoeGemvParams& p    [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint u = tgid.y;
    if (u >= p.M * p.top_k) return;
    uint row0 = tgid.x * 8u + sgid * 2u;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1u) < p.N;
    uint eid = exp_ids[u];
    uint tok = u / p.top_k;
    uint slot = u - tok * p.top_k;
    size_t row_bytes = (size_t(p.K) * 110u) >> 8;
    size_t w_off = size_t(eid) * size_t(p.expert_stride_bytes) + size_t(row0) * row_bytes;
    const device uint8_t* wg0 = W_gate + w_off;
    const device uint8_t* wu0 = W_up + w_off;
    const device uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;
    const device uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;
    const device float* xm = X + size_t(tok) * size_t(p.K);
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    uint k0 = 0;
    for (; k0 + 512u <= p.K; k0 += 512u) {
        float4 xv0, xv1, yv0, yv1;
        load_x4_contig(xm + k0, lane, xv0, xv1);
        load_x4_contig(xm + k0 + 256u, lane, yv0, yv1);
        size_t coff = size_t(k0 >> 8) * 110u;
        ag0 += dot8_iq3_s(wg0 + coff, lane, xv0, xv1, 0.0f);
        au0 += dot8_iq3_s(wu0 + coff, lane, xv0, xv1, 0.0f);
        ag1 += dot8_iq3_s(wg1 + coff, lane, xv0, xv1, 0.0f);
        au1 += dot8_iq3_s(wu1 + coff, lane, xv0, xv1, 0.0f);
        ag0 += dot8_iq3_s(wg0 + coff + 110u, lane, yv0, yv1, 0.0f);
        au0 += dot8_iq3_s(wu0 + coff + 110u, lane, yv0, yv1, 0.0f);
        ag1 += dot8_iq3_s(wg1 + coff + 110u, lane, yv0, yv1, 0.0f);
        au1 += dot8_iq3_s(wu1 + coff + 110u, lane, yv0, yv1, 0.0f);
    }
    for (; k0 < p.K; k0 += 256u) {
        float4 xv0, xv1;
        load_x4_contig(xm + k0, lane, xv0, xv1);
        size_t coff = size_t(k0 >> 8) * 110u;
        ag0 += dot8_iq3_s(wg0 + coff, lane, xv0, xv1, 0.0f);
        au0 += dot8_iq3_s(wu0 + coff, lane, xv0, xv1, 0.0f);
        if (has1) {
            ag1 += dot8_iq3_s(wg1 + coff, lane, xv0, xv1, 0.0f);
            au1 += dot8_iq3_s(wu1 + coff, lane, xv0, xv1, 0.0f);
        }
    }
    float sg0 = simd_sum(ag0);
    float su0 = simd_sum(au0);
    float sg1 = has1 ? simd_sum(ag1) : 0.0f;
    float su1 = has1 ? simd_sum(au1) : 0.0f;
    if (lane == 0) {
        size_t yb = (size_t(tok) * p.top_k + slot) * size_t(p.N) + row0;
        Y_act[yb] = (sg0 / (1.0f + exp(-sg0))) * su0;
        if (has1) Y_act[yb + 1u] = (sg1 / (1.0f + exp(-sg1))) * su1;
    }
}

kernel void moe_iq3s_dn(
    const device float* X        [[buffer(0)]], // act [M * top_k, K]
    const device uint8_t* W      [[buffer(1)]],
    const device uint32_t* exp_ids [[buffer(2)]],
    const device float* wts      [[buffer(3)]],
    device float* Y              [[buffer(4)]],
    constant MoeGemvParams& p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint row0 = tgid.x * 4u;
    if (row0 >= p.N) return;
    uint m = tgid.y;
    if (m >= p.M) return;
    uint n_rem = min(4u, p.N - row0);
    size_t row_bytes = (size_t(p.K) * 110u) >> 8;
    // moe_down's shape (4-row tile, one slot per simdgroup) with the two
    // K-blocks unrolled into one iteration for deeper load pipelining.
    uint slot = sgid;
    float slot_tot0 = 0.0f, slot_tot1 = 0.0f, slot_tot2 = 0.0f, slot_tot3 = 0.0f;
    if (slot < p.top_k) {
        uint eid = exp_ids[size_t(m) * p.top_k + slot];
        float ew = wts[size_t(m) * p.top_k + slot];
        const device uint8_t* w0 = W + size_t(eid) * size_t(p.expert_stride_bytes) + size_t(row0) * row_bytes;
        const device uint8_t* w1 = (n_rem > 1u) ? (w0 + row_bytes) : w0;
        const device uint8_t* w2 = (n_rem > 2u) ? (w1 + row_bytes) : w0;
        const device uint8_t* w3 = (n_rem > 3u) ? (w2 + row_bytes) : w0;
        const device float* xm = X + (size_t(m) * p.top_k + slot) * size_t(p.K);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint k0 = 0;
        for (; k0 + 512u <= p.K; k0 += 512u) {
            float4 xv0, xv1, yv0, yv1;
            load_x4_contig(xm + k0, lane, xv0, xv1);
            load_x4_contig(xm + k0 + 256u, lane, yv0, yv1);
            size_t coff = size_t(k0 >> 8) * 110u;
            acc0 += dot8_iq3_s(w0 + coff, lane, xv0, xv1, 0.0f);
            acc1 += dot8_iq3_s(w1 + coff, lane, xv0, xv1, 0.0f);
            acc2 += dot8_iq3_s(w2 + coff, lane, xv0, xv1, 0.0f);
            acc3 += dot8_iq3_s(w3 + coff, lane, xv0, xv1, 0.0f);
            acc0 += dot8_iq3_s(w0 + coff + 110u, lane, yv0, yv1, 0.0f);
            acc1 += dot8_iq3_s(w1 + coff + 110u, lane, yv0, yv1, 0.0f);
            acc2 += dot8_iq3_s(w2 + coff + 110u, lane, yv0, yv1, 0.0f);
            acc3 += dot8_iq3_s(w3 + coff + 110u, lane, yv0, yv1, 0.0f);
        }
        for (; k0 < p.K; k0 += 256u) {
            float4 xv0, xv1;
            load_x4_contig(xm + k0, lane, xv0, xv1);
            size_t coff = size_t(k0 >> 8) * 110u;
            acc0 += dot8_iq3_s(w0 + coff, lane, xv0, xv1, 0.0f);
            acc1 += dot8_iq3_s(w1 + coff, lane, xv0, xv1, 0.0f);
            acc2 += dot8_iq3_s(w2 + coff, lane, xv0, xv1, 0.0f);
            acc3 += dot8_iq3_s(w3 + coff, lane, xv0, xv1, 0.0f);
        }
        slot_tot0 = fma(ew, simd_sum(acc0), slot_tot0);
        slot_tot1 = fma(ew, simd_sum(acc1), slot_tot1);
        slot_tot2 = fma(ew, simd_sum(acc2), slot_tot2);
        slot_tot3 = fma(ew, simd_sum(acc3), slot_tot3);
    }
    threadgroup float sg_sum[8][4];
    if (lane == 0) {
        sg_sum[sgid][0] = slot_tot0;
        sg_sum[sgid][1] = slot_tot1;
        sg_sum[sgid][2] = slot_tot2;
        sg_sum[sgid][3] = slot_tot3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane < n_rem) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += sg_sum[s][lane];
        Y[size_t(m) * size_t(p.N) + row0 + lane] = total;
    }
}