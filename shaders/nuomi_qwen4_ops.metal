#include "nuomi_common.metal"

struct NormParams {
    uint32_t dim;
    uint32_t n_rows;
    float eps;
    uint32_t w_is_bf16;
};

struct HCParams {
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tokens;
    float eps;
};

struct HCPostFusedParams {
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tokens;
    uint32_t add_shared;
    uint32_t do_norm;
    float eps;
};

struct HCDownSplitParams {
    uint32_t hc;
    uint32_t hc_lr;
    uint32_t n_tokens;
};

struct PLEParams {
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tokens;
    uint32_t kern;
    uint32_t dil;
    uint32_t hist_len;
    uint32_t w_is_bf16;
    uint32_t save_ckpt;
    float eps;
    uint32_t hist_slot_stride; // per-slot stride in elements (batched decode)
};

struct GDNConvParams {
    uint32_t conv_dim;
    uint32_t qkv_stride;
    uint32_t n_tokens;
    uint32_t d_conv;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t head_k_dim;
    uint32_t num_k_heads;
    uint32_t head_v_dim;
    uint32_t num_v_heads;
    uint32_t save_ckpt;
    float eps;
    uint32_t state_slot_stride; // per-slot stride in elements (batched decode)
};

struct GDNGatesParams {
    uint32_t num_v_heads;
    uint32_t n_tokens;
};

struct GDNStepParams {
    uint32_t S_v;
    uint32_t H_k;
    uint32_t H_v;
    uint32_t n_tokens;
    uint32_t save_ckpt;
    float scale;
};

struct GDNFusedStepParams {
    uint32_t S_v;
    uint32_t H_k;
    uint32_t H_v;
    uint32_t n_tokens;
    uint32_t z_stride;
    uint32_t z_offset;
    uint32_t save_ckpt;
    float scale;
    float eps;
    uint32_t state_slot_stride; // per-slot stride in elements (batched decode)
};

struct GDNOutGateParams {
    uint32_t head_dim;
    uint32_t num_heads;
    uint32_t n_tokens;
    float eps;
};

struct QSARopeKVParams {
    uint32_t n_embd_head;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_tokens;
    uint32_t kv_start;
    uint32_t max_ctx;
    uint32_t rope_dim;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
    float freq_base;
    float eps;
    uint32_t kv_slot_stride; // per-slot stride in half elements (batched decode)
};

struct QSAIdxParams {
    uint32_t idx_dim;
    uint32_t n_idx_heads;
    uint32_t n_tokens;
    uint32_t kv_start;
    uint32_t n_kv;
    uint32_t kpool;
    uint32_t n_pool;
    uint32_t top_k;
    uint32_t n_sel_max;
    uint32_t rope_dim;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
    float freq_base;
    float eps;
    uint32_t raw_slot_stride;  // per-slot strides in elements (batched decode)
    uint32_t pos_slot_stride;
    uint32_t pool_slot_stride;
    uint32_t score_stride;     // per-token stride of the scores buffer
};

struct QSAAttnParams {
    uint32_t head_dim;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_tokens;
    uint32_t kv_start;
    uint32_t n_kv;
    uint32_t n_sel_max;
    uint32_t use_sparse;
    float kq_scale;
    uint32_t kv_slot_stride; // per-slot stride in half elements (batched decode)
    uint32_t sparse_min;     // batched decode: sparse iff kv_len > sparse_min
};

struct RouterParams {
    uint32_t n_expert;
    uint32_t top_k;
    uint32_t n_tokens;
};

// ---------------- Basic Elementwise & Gather ----------------

kernel void gather_embd_f32(
    const device float* table    [[buffer(0)]],
    const device int32_t* ids    [[buffer(1)]],
    device float* dst            [[buffer(2)]],
    constant uint3& p            [[buffer(3)]], // x=dim, y=n_tokens, z=bitcast_scale
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.x || t >= p.y) return;
    int32_t row = ids[t];
    float scale = as_type<float>(p.z);
    dst[size_t(t) * p.x + d] = table[size_t(row) * p.x + d] * scale;
}

kernel void gather_embd_bf16(
    const device uint16_t* table [[buffer(0)]],
    const device int32_t* ids    [[buffer(1)]],
    device float* dst            [[buffer(2)]],
    constant uint3& p            [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.x || t >= p.y) return;
    int32_t row = ids[t];
    float scale = as_type<float>(p.z);
    dst[size_t(t) * p.x + d] = bf16_bits_to_f32(table[size_t(row) * p.x + d]) * scale;
}

kernel void gather_embd_f16(
    const device half* table     [[buffer(0)]],
    const device int32_t* ids    [[buffer(1)]],
    device float* dst            [[buffer(2)]],
    constant uint3& p            [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.x || t >= p.y) return;
    int32_t row = ids[t];
    float scale = as_type<float>(p.z);
    dst[size_t(t) * p.x + d] = float(table[size_t(row) * p.x + d]) * scale;
}

kernel void gather_embd_q8_0(
    const device uint8_t* table  [[buffer(0)]],
    const device int32_t* ids    [[buffer(1)]],
    device float* dst            [[buffer(2)]],
    constant uint3& p            [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.x || t >= p.y) return;
    int32_t row = ids[t];
    float scale = as_type<float>(p.z);
    uint n_blocks = p.x >> 5;
    uint ib = d >> 5;
    uint l  = d & 31u;
    const device uint8_t* blk = table + (size_t(row) * n_blocks + ib) * BS_Q8_0;
    float bd = fp16_bits_to_f32(read_u16_unaligned(blk));
    int8_t q = ((const device int8_t*)(blk + 2))[l];
    dst[size_t(t) * p.x + d] = bd * float(q) * scale;
}

kernel void rmsnorm_f32(
    const device float* x        [[buffer(0)]],
    const device uint8_t* w_bytes[[buffer(1)]],
    device float* dst            [[buffer(2)]],
    constant NormParams& p       [[buffer(3)]],
    uint  tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  tg_size                [[threads_per_threadgroup]])
{
    if (tgid >= p.n_rows) return;
    const device float* xr = x + size_t(tgid) * p.dim;
    device float* yr = dst + size_t(tgid) * p.dim;

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    threadgroup float shared_ss[8];
    float ssum = simd_sum(ss);
    if ((tid & 31u) == 0) shared_ss[tid >> 5] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint nsg = (tg_size + 31u) >> 5;
        for (uint s = 0; s < nsg; ++s) tot += shared_ss[s];
        shared_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = shared_ss[0];

    if (p.w_is_bf16) {
        const device uint16_t* wb = (const device uint16_t*)w_bytes;
        for (uint i = tid; i < p.dim; i += tg_size) {
            yr[i] = xr[i] * inv * bf16_bits_to_f32(wb[i]);
        }
    } else {
        const device float* wf = (const device float*)w_bytes;
        for (uint i = tid; i < p.dim; i += tg_size) {
            yr[i] = xr[i] * inv * wf[i];
        }
    }
}

kernel void add_f32(
    const device float* a    [[buffer(0)]],
    const device float* b    [[buffer(1)]],
    device float* dst        [[buffer(2)]],
    constant uint32_t& count [[buffer(3)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < count) dst[tid] = a[tid] + b[tid];
}

kernel void split_2_f32(
    const device float* src [[buffer(0)]], // [d0 + d1, n_rows]
    device float* dst0      [[buffer(1)]], // [d0, n_rows]
    device float* dst1      [[buffer(2)]], // [d1, n_rows]
    constant uint3& p       [[buffer(3)]], // x=d0, y=d1, z=n_rows
    uint2 gid               [[thread_position_in_grid]])
{
    uint i = gid.x, r = gid.y;
    if (r >= p.z) return;
    uint tot = p.x + p.y;
    if (i < p.x) {
        dst0[size_t(r) * p.x + i] = src[size_t(r) * tot + i];
    } else if (i < tot) {
        dst1[size_t(r) * p.y + (i - p.x)] = src[size_t(r) * tot + i];
    }
}

kernel void build_mtp_eh_input(
    const device float* e_norm [[buffer(0)]], // [n_embd, T]
    const device float* h_norm [[buffer(1)]], // [n_embd, hc, T]
    device float* eh_out       [[buffer(2)]], // [2*n_embd, hc, T]
    constant uint3& p          [[buffer(3)]], // x=n_embd, y=hc, z=n_tokens
    uint3 gid                  [[thread_position_in_grid]])
{
    uint i = gid.x, c = gid.y, t = gid.z;
    if (t >= p.z || c >= p.y || i >= 2u * p.x) return;
    float v = (i < p.x)
        ? e_norm[size_t(t) * p.x + i]
        : h_norm[(size_t(t) * p.y + c) * p.x + (i - p.x)];
    eh_out[(size_t(t) * p.y + c) * (2u * p.x) + i] = v;
}

kernel void silu_mul_f32(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float* dst        [[buffer(2)]],
    constant uint32_t& count [[buffer(3)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < count) {
        float g = gate[tid];
        float sg = g / (1.0f + exp(-g));
        dst[tid] = sg * up[tid];
    }
}

kernel void add_gated_shared_f32(
    device float* out              [[buffer(0)]],
    const device float* sh_out     [[buffer(1)]],
    const device float* sh_gate    [[buffer(2)]],
    constant uint2& dims           [[buffer(3)]], // x=n_embd, y=n_tokens
    uint2 gid                      [[thread_position_in_grid]])
{
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    float g = 1.0f / (1.0f + exp(-sh_gate[gid.y]));
    size_t idx = size_t(gid.y) * dims.x + gid.x;
    out[idx] += sh_out[idx] * g;
}

// ---------------- Hyper-Connections (HC) ----------------

kernel void hc_init_streams(
    const device float* embd [[buffer(0)]],
    device float* res_hc     [[buffer(1)]],
    constant HCParams& p     [[buffer(2)]],
    uint3 gid                [[thread_position_in_grid]])
{
    if (gid.x >= p.n_embd || gid.y >= p.hc || gid.z >= p.n_tokens) return;
    float v = embd[size_t(gid.z) * p.n_embd + gid.x];
    res_hc[(size_t(gid.z) * p.hc + gid.y) * p.n_embd + gid.x] = v;
}

kernel void hc_grouped_rmsnorm(
    const device float* x        [[buffer(0)]], // [n_embd, hc, T]
    const device float* w_norm   [[buffer(1)]], // [n_embd, hc]
    device float* xn             [[buffer(2)]], // [n_embd, hc, T]
    constant HCParams& p         [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=c, y=t
    uint  tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint c = tgid.x, t = tgid.y;
    if (c >= p.hc || t >= p.n_tokens) return;
    size_t base = (size_t(t) * p.hc + c) * p.n_embd;
    const device float* xr = x + base;
    const device float* wr = w_norm + size_t(c) * p.n_embd;
    device float* yr = xn + base;

    float ss = 0.0f;
    for (uint i = tid; i < p.n_embd; i += tg_size) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    threadgroup float shared_ss[8];
    float ssum = simd_sum(ss);
    if ((tid & 31u) == 0) shared_ss[tid >> 5] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint nsg = (tg_size + 31u) >> 5;
        for (uint s = 0; s < nsg; ++s) tot += shared_ss[s];
        shared_ss[0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = shared_ss[0];
    for (uint i = tid; i < p.n_embd; i += tg_size) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

kernel void hc_split_down_inject_silu(
    const device float* lo_inject [[buffer(0)]], // [hc_lr + hc, T]
    device float* lo_out          [[buffer(1)]], // [hc_lr, T]
    device float* inject_out      [[buffer(2)]], // [hc, T]
    constant HCDownSplitParams& p [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint i = gid.x, t = gid.y;
    if (t >= p.n_tokens) return;
    float inv_hc = 1.0f / float(p.hc);
    uint tot = p.hc_lr + p.hc;
    if (i < p.hc_lr) {
        float v = lo_inject[size_t(t) * tot + i] * inv_hc;
        lo_out[size_t(t) * p.hc_lr + i] = v / (1.0f + exp(-v));
    } else if (i < tot) {
        uint j = i - p.hc_lr;
        inject_out[size_t(t) * p.hc + j] = lo_inject[size_t(t) * tot + i] * inv_hc;
    }
}

kernel void hc_scale_silu(
    const device float* lo_in [[buffer(0)]], // [hc_lr, T]
    device float* lo_out      [[buffer(1)]],
    constant HCDownSplitParams& p [[buffer(2)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    if (gid.x >= p.hc_lr || gid.y >= p.n_tokens) return;
    size_t idx = size_t(gid.y) * p.hc_lr + gid.x;
    float v = lo_in[idx] / float(p.hc);
    lo_out[idx] = v / (1.0f + exp(-v));
}

kernel void hc_pre_gated_mean(
    const device float* xn   [[buffer(0)]], // [n_embd, hc, T]
    const device float* gate [[buffer(1)]], // [n_embd, hc, T]
    device float* mixed      [[buffer(2)]], // [n_embd, T]
    constant HCParams& p     [[buffer(3)]],
    uint2 gid                [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.n_embd || t >= p.n_tokens) return;
    float acc = 0.0f;
    size_t tbase = size_t(t) * p.hc * p.n_embd;
    for (uint c = 0; c < p.hc; ++c) {
        size_t idx = tbase + size_t(c) * p.n_embd + d;
        float g = 1.0f / (1.0f + exp(-gate[idx]));
        acc = fma(xn[idx], g, acc);
    }
    mixed[size_t(t) * p.n_embd + d] = acc / float(p.hc);
}

kernel void hc_post_combine(
    const device float* residual  [[buffer(0)]], // [n_embd, hc, T]
    const device float* block_out [[buffer(1)]], // [n_embd, T]
    const device float* inject    [[buffer(2)]], // [hc, T]
    device float* dst             [[buffer(3)]], // [n_embd, hc, T] (can alias residual)
    constant HCParams& p          [[buffer(4)]],
    uint3 gid                     [[thread_position_in_grid]])
{
    uint d = gid.x, c = gid.y, t = gid.z;
    if (d >= p.n_embd || c >= p.hc || t >= p.n_tokens) return;
    float w = 2.0f / (1.0f + exp(-inject[size_t(t) * p.hc + c]));
    float b = block_out[size_t(t) * p.n_embd + d];
    size_t idx = (size_t(t) * p.hc + c) * p.n_embd + d;
    dst[idx] = residual[idx] + b * w;
}

kernel void hc_post_combine_fused(
    device float* res_hc          [[buffer(0)]], // [n_embd, hc, T] (in/out)
    const device float* block_out [[buffer(1)]], // [n_embd, T]
    const device float* inject    [[buffer(2)]], // [hc, T]
    const device float* sh_out    [[buffer(3)]], // [n_embd, T] (optional)
    const device float* sh_scalar [[buffer(4)]], // [T] (optional)
    const device float* w_norm    [[buffer(5)]], // [n_embd, hc] (optional)
    device float* xn_out          [[buffer(6)]], // [n_embd, hc, T] (optional)
    constant HCPostFusedParams& p [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]], // x=c, y=t
    uint  tid                     [[thread_index_in_threadgroup]],
    uint2 tg_size2                [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint c = tgid.x, t = tgid.y;
    if (c >= p.hc || t >= p.n_tokens) return;

    float w_inj = 2.0f / (1.0f + exp(-inject[size_t(t) * p.hc + c]));
    float sh_g = p.add_shared ? (1.0f / (1.0f + exp(-sh_scalar[t]))) : 0.0f;

    size_t hc_base = (size_t(t) * p.hc + c) * p.n_embd;
    size_t tok_base = size_t(t) * p.n_embd;
    device float* res_ptr = res_hc + hc_base;
    const device float* bo_ptr = block_out + tok_base;
    const device float* sh_ptr = sh_out + tok_base;
    const device float* wn_ptr = w_norm + size_t(c) * p.n_embd;
    device float* xn_ptr = xn_out + hc_base;

    float ss = 0.0f;
    if ((p.n_embd & 3u) == 0u && (p.n_embd >> 2) == 2u * tg_size) {
        device float4* r4 = (device float4*)res_ptr;
        const device float4* b4 = (const device float4*)bo_ptr;
        const device float4* s4 = (const device float4*)sh_ptr;
        float4 b0 = b4[tid], b1 = b4[tid + tg_size];
        if (p.add_shared) {
            b0 = fma(s4[tid], float4(sh_g), b0);
            b1 = fma(s4[tid + tg_size], float4(sh_g), b1);
        }
        float4 v0 = fma(b0, float4(w_inj), r4[tid]);
        float4 v1 = fma(b1, float4(w_inj), r4[tid + tg_size]);
        r4[tid] = v0;
        r4[tid + tg_size] = v1;
        if (p.do_norm) {
            ss = dot(v0, v0) + dot(v1, v1);
            threadgroup float shared_ss[8];
            float psum = simd_sum(ss);
            if ((tid & 31u) == 0) shared_ss[tid >> 5] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            uint nsg = (tg_size + 31u) >> 5;
            for (uint s = 0; s < nsg; ++s) tot += shared_ss[s];
            float inv = rsqrt(tot / float(p.n_embd) + p.eps);
            const device float4* w4 = (const device float4*)wn_ptr;
            device float4* x4 = (device float4*)xn_ptr;
            x4[tid] = v0 * inv * w4[tid];
            x4[tid + tg_size] = v1 * inv * w4[tid + tg_size];
        }
    } else if ((p.n_embd & 3u) == 0u && (p.n_embd >> 2) <= tg_size) {
        uint n4 = p.n_embd >> 2;
        device float4* r4 = (device float4*)res_ptr;
        const device float4* b4 = (const device float4*)bo_ptr;
        const device float4* s4 = (const device float4*)sh_ptr;
        float4 v0 = 0.0f;
        if (tid < n4) {
            float4 b = b4[tid];
            if (p.add_shared) b = fma(s4[tid], float4(sh_g), b);
            v0 = fma(b, float4(w_inj), r4[tid]);
            r4[tid] = v0;
            if (p.do_norm) ss = dot(v0, v0);
        }
        if (p.do_norm) {
            threadgroup float shared_ss[8];
            float psum = simd_sum(ss);
            if ((tid & 31u) == 0) shared_ss[tid >> 5] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            uint nsg = (tg_size + 31u) >> 5;
            for (uint s = 0; s < nsg; ++s) tot += shared_ss[s];
            float inv = rsqrt(tot / float(p.n_embd) + p.eps);
            if (tid < n4) {
                const device float4* w4 = (const device float4*)wn_ptr;
                device float4* x4 = (device float4*)xn_ptr;
                x4[tid] = v0 * inv * w4[tid];
            }
        }
    } else if ((p.n_embd & 3u) == 0u) {
        uint n4 = p.n_embd >> 2;
        device float4* r4 = (device float4*)res_ptr;
        const device float4* b4 = (const device float4*)bo_ptr;
        const device float4* s4 = (const device float4*)sh_ptr;
        for (uint i = tid; i < n4; i += tg_size) {
            float4 b = b4[i];
            if (p.add_shared) b = fma(s4[i], float4(sh_g), b);
            float4 v = fma(b, float4(w_inj), r4[i]);
            r4[i] = v;
            if (p.do_norm) ss += dot(v, v);
        }
        if (p.do_norm) {
            threadgroup float shared_ss[8];
            float psum = simd_sum(ss);
            if ((tid & 31u) == 0) shared_ss[tid >> 5] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            uint nsg = (tg_size + 31u) >> 5;
            for (uint s = 0; s < nsg; ++s) tot += shared_ss[s];
            float inv = rsqrt(tot / float(p.n_embd) + p.eps);
            const device float4* w4 = (const device float4*)wn_ptr;
            device float4* x4 = (device float4*)xn_ptr;
            for (uint i = tid; i < n4; i += tg_size) {
                x4[i] = r4[i] * inv * w4[i];
            }
        }
    } else {
        for (uint i = tid; i < p.n_embd; i += tg_size) {
            float b = bo_ptr[i];
            if (p.add_shared) b = fma(sh_ptr[i], sh_g, b);
            float v = fma(b, w_inj, res_ptr[i]);
            res_ptr[i] = v;
            if (p.do_norm) ss = fma(v, v, ss);
        }
        if (p.do_norm) {
            threadgroup float shared_ss[8];
            float psum = simd_sum(ss);
            if ((tid & 31u) == 0) shared_ss[tid >> 5] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            uint nsg = (tg_size + 31u) >> 5;
            for (uint s = 0; s < nsg; ++s) tot += shared_ss[s];
            float inv = rsqrt(tot / float(p.n_embd) + p.eps);
            for (uint i = tid; i < p.n_embd; i += tg_size) {
                xn_ptr[i] = res_ptr[i] * inv * wn_ptr[i];
            }
        }
    }
}

// ---------------- PLE / Engram Ops ----------------

kernel void ple_signed_sqrt_gate(
    const device float* key   [[buffer(0)]], // [n_embd, hc, T]
    const device float* query [[buffer(1)]], // [n_embd, hc, T]
    const device float* value [[buffer(2)]], // [n_embd, T]
    device float* gated       [[buffer(3)]], // [n_embd, hc, T]
    constant PLEParams& p     [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]], // x=c, y=t
    uint  tid                 [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint c = tgid.x, t = tgid.y;
    if (c >= p.hc || t >= p.n_tokens) return;
    size_t base = (size_t(t) * p.hc + c) * p.n_embd;
    const device float* kr = key + base;
    const device float* qr = query + base;
    const device float* vr = value + size_t(t) * p.n_embd;
    device float* gr = gated + base;

    float dot = 0.0f;
    for (uint i = tid; i < p.n_embd; i += tg_size) {
        dot = fma(kr[i], qr[i], dot);
    }
    threadgroup float shared_s[8];
    float psum = simd_sum(dot);
    if ((tid & 31u) == 0) shared_s[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        uint nsg = (tg_size + 31u) >> 5;
        for (uint u = 0; u < nsg; ++u) s += shared_s[u];
        s /= sqrt(float(p.n_embd));
        float mag = sqrt(max(fabs(s), 1e-6f));
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        shared_s[0] = 1.0f / (1.0f + exp(-(sgn * mag)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = shared_s[0];
    for (uint i = tid; i < p.n_embd; i += tg_size) {
        gr[i] = vr[i] * gate;
    }
}

kernel void ple_dilated_conv1d_silu_add(
    const device float* normalized [[buffer(0)]], // [hc_dim, T]
    const device float* gated      [[buffer(1)]], // [hc_dim, T]
    const device uint8_t* w_bytes  [[buffer(2)]], // [kern, hc_dim]
    device float* conv_hist        [[buffer(3)]], // [hist_len, hc_dim] (row-major: [ch][hist_idx])
    device float* hidden           [[buffer(4)]], // [hc_dim, T] (in/out)
    device float* ckpt_hist        [[buffer(5)]], // [MAX_CKPT, hist_len, hc_dim]
    constant PLEParams& p          [[buffer(6)]],
    uint ch                        [[thread_position_in_grid]])
{
    uint hc_dim = p.n_embd * p.hc;
    if (ch >= hc_dim) return;

    float w[8];
    if (p.w_is_bf16) {
        const device uint16_t* wb = (const device uint16_t*)w_bytes + size_t(ch) * p.kern;
        for (uint k = 0; k < p.kern; ++k) w[k] = bf16_bits_to_f32(wb[k]);
    } else {
        const device float* wf = (const device float*)w_bytes + size_t(ch) * p.kern;
        for (uint k = 0; k < p.kern; ++k) w[k] = wf[k];
    }

    device float* hrow = conv_hist + size_t(ch) * p.hist_len;

    for (uint t = 0; t < p.n_tokens; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < p.kern; ++k) {
            int offset = int(t) - int((p.kern - 1u - k) * p.dil);
            float xv = (offset < 0)
                ? hrow[int(p.hist_len) + offset]
                : normalized[size_t(offset) * hc_dim + ch];
            acc = fma(w[k], xv, acc);
        }
        float conv_out = acc / (1.0f + exp(-acc));
        size_t idx = size_t(t) * hc_dim + ch;
        hidden[idx] += gated[idx] + conv_out;

        if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
            device float* crow = ckpt_hist + (size_t(t) * hc_dim + size_t(ch)) * p.hist_len;
            for (uint i = 0; i < p.hist_len; ++i) {
                uint src_idx = (t + 1u) + i;
                crow[i] = (src_idx < p.hist_len)
                    ? hrow[src_idx]
                    : normalized[size_t(src_idx - p.hist_len) * hc_dim + ch];
            }
        }
    }

    // Update conv_hist with tail of [conv_hist ; normalized]
    uint total = p.hist_len + p.n_tokens;
    float new_hist[16];
    for (uint i = 0; i < p.hist_len; ++i) {
        uint src_idx = total - p.hist_len + i;
        new_hist[i] = (src_idx < p.hist_len)
            ? hrow[src_idx]
            : normalized[size_t(src_idx - p.hist_len) * hc_dim + ch];
    }
    for (uint i = 0; i < p.hist_len; ++i) {
        hrow[i] = new_hist[i];
    }
}

// ---------------- Gated DeltaNet (GDN) Ops ----------------

kernel void gdn_conv1d_silu_l2norm(
    const device float* qkv_in     [[buffer(0)]], // [conv_dim, T]
    const device float* conv_w     [[buffer(1)]], // [d_conv, conv_dim]
    device float* conv_state       [[buffer(2)]], // [d_conv - 1, conv_dim] (ch-major)
    device float* q_out            [[buffer(3)]], // [head_k_dim, num_k_heads, T]
    device float* k_out            [[buffer(4)]], // [head_k_dim, num_k_heads, T]
    device float* v_out            [[buffer(5)]], // [head_v_dim, num_v_heads, T]
    device float* ckpt_conv        [[buffer(6)]], // [MAX_CKPT, d_conv - 1, conv_dim]
    constant GDNConvParams& p      [[buffer(7)]],
    uint2 gid                      [[thread_position_in_grid]]) // x=ch, y=0 (processes all tokens for ch)
{
    uint ch = gid.x;
    if (ch >= p.conv_dim) return;

    uint state_cols = p.d_conv - 1u;
    device float* srow = conv_state + size_t(ch) * state_cols;
    const device float* wrow = conv_w + size_t(ch) * p.d_conv;
    float w[8];
    for (uint k = 0; k < p.d_conv; ++k) w[k] = wrow[k];

    for (uint t = 0; t < p.n_tokens; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < p.d_conv; ++k) {
            int pos = int(t) - int(p.d_conv - 1u - k);
            float xv = (pos < 0)
                ? srow[int(state_cols) + pos]
                : qkv_in[size_t(pos) * p.qkv_stride + ch];
            acc = fma(w[k], xv, acc);
        }
        float val = acc / (1.0f + exp(-acc));
        if (ch < p.key_dim) {
            q_out[size_t(t) * p.key_dim + ch] = val;
        } else if (ch < 2u * p.key_dim) {
            k_out[size_t(t) * p.key_dim + (ch - p.key_dim)] = val;
        } else {
            v_out[size_t(t) * p.value_dim + (ch - 2u * p.key_dim)] = val;
        }

        if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
            device float* crow = ckpt_conv + (size_t(t) * p.conv_dim + size_t(ch)) * state_cols;
            for (uint i = 0; i < state_cols; ++i) {
                uint src_idx = (t + 1u) + i;
                crow[i] = (src_idx < state_cols)
                    ? srow[src_idx]
                    : qkv_in[size_t(src_idx - state_cols) * p.qkv_stride + ch];
            }
        }
    }

    // Update conv state
    uint total = state_cols + p.n_tokens;
    float nh[8];
    for (uint i = 0; i < state_cols; ++i) {
        uint src_idx = total - state_cols + i;
        nh[i] = (src_idx < state_cols)
            ? srow[src_idx]
            : qkv_in[size_t(src_idx - state_cols) * p.qkv_stride + ch];
    }
    for (uint i = 0; i < state_cols; ++i) srow[i] = nh[i];
}

kernel void gdn_conv1d_silu_l2norm_fused(
    const device float* qkv_in     [[buffer(0)]], // [qkv_stride, T]
    const device float* conv_w     [[buffer(1)]], // [d_conv, conv_dim]
    device float* conv_state       [[buffer(2)]], // [d_conv - 1, conv_dim] (ch-major)
    device float* q_out            [[buffer(3)]], // [head_k_dim, num_k_heads, T]
    device float* k_out            [[buffer(4)]], // [head_k_dim, num_k_heads, T]
    device float* v_out            [[buffer(5)]], // [head_v_dim, num_v_heads, T]
    device float* ckpt_conv        [[buffer(6)]], // [MAX_CKPT, d_conv - 1, conv_dim]
    constant GDNConvParams& p      [[buffer(7)]],
    uint  h                        [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]])
{
    uint hd = p.head_k_dim;
    uint ch = h * hd + tid;
    if (ch >= p.conv_dim || tid >= hd) return;

    uint state_cols = p.d_conv - 1u;
    device float* srow = conv_state + size_t(ch) * state_cols;
    const device float* wrow = conv_w + size_t(ch) * p.d_conv;
    bool is_qk = (h < 2u * p.num_k_heads);
    threadgroup float sbuf[8];

    if (p.d_conv == 4u) {
        float w0 = wrow[0], w1 = wrow[1], w2 = wrow[2], w3 = wrow[3];
        float s0 = srow[0], s1 = srow[1], s2 = srow[2];
        for (uint t = 0; t < p.n_tokens; ++t) {
            float x3 = qkv_in[size_t(t) * p.qkv_stride + ch];
            float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x3)));
            float val = acc / (1.0f + exp(-acc));
            if (is_qk) {
                float psum = simd_sum(val * val);
                if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = 0.0f;
                uint nsg = (hd + 31u) >> 5;
                for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
                val *= (1.0f / max(sqrt(tot), p.eps));
            }
            if (ch < p.key_dim) {
                q_out[size_t(t) * p.key_dim + ch] = val;
            } else if (ch < 2u * p.key_dim) {
                k_out[size_t(t) * p.key_dim + (ch - p.key_dim)] = val;
            } else {
                v_out[size_t(t) * p.value_dim + (ch - 2u * p.key_dim)] = val;
            }
            s0 = s1; s1 = s2; s2 = x3;
            if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
                device float* crow = ckpt_conv + (size_t(t) * p.conv_dim + size_t(ch)) * 3u;
                crow[0] = s0; crow[1] = s1; crow[2] = s2;
            }
        }
        srow[0] = s0; srow[1] = s1; srow[2] = s2;
        return;
    }

    float w[8];
    for (uint k = 0; k < p.d_conv; ++k) w[k] = wrow[k];

    for (uint t = 0; t < p.n_tokens; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < p.d_conv; ++k) {
            int pos = int(t) - int(p.d_conv - 1u - k);
            float xv = (pos < 0)
                ? srow[int(state_cols) + pos]
                : qkv_in[size_t(pos) * p.qkv_stride + ch];
            acc = fma(w[k], xv, acc);
        }
        float val = acc / (1.0f + exp(-acc));
        if (is_qk) {
            float psum = simd_sum(val * val);
            if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            uint nsg = (hd + 31u) >> 5;
            for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
            val *= (1.0f / max(sqrt(tot), p.eps));
        }
        if (ch < p.key_dim) {
            q_out[size_t(t) * p.key_dim + ch] = val;
        } else if (ch < 2u * p.key_dim) {
            k_out[size_t(t) * p.key_dim + (ch - p.key_dim)] = val;
        } else {
            v_out[size_t(t) * p.value_dim + (ch - 2u * p.key_dim)] = val;
        }

        if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
            device float* crow = ckpt_conv + (size_t(t) * p.conv_dim + size_t(ch)) * state_cols;
            for (uint i = 0; i < state_cols; ++i) {
                uint src_idx = (t + 1u) + i;
                crow[i] = (src_idx < state_cols)
                    ? srow[src_idx]
                    : qkv_in[size_t(src_idx - state_cols) * p.qkv_stride + ch];
            }
        }
    }

    uint total = state_cols + p.n_tokens;
    float nh[8];
    for (uint i = 0; i < state_cols; ++i) {
        uint src_idx = total - state_cols + i;
        nh[i] = (src_idx < state_cols)
            ? srow[src_idx]
            : qkv_in[size_t(src_idx - state_cols) * p.qkv_stride + ch];
    }
    for (uint i = 0; i < state_cols; ++i) srow[i] = nh[i];
}

// The raw qkv token at `steps` positions before `row` along the tree path:
// 0 is the row itself, 1 its parent, ... Positions before the anchor (steps >
// depth) read the incoming conv_state, whose slot 2 holds the most recent token.
inline float tree_conv_tap(const device float* qkv_in, const device float* srow,
                           const device int32_t* parent, int32_t row, int32_t d_row,
                           int32_t steps, uint32_t stride, uint32_t ch, uint32_t state_cols) {
    if (steps > d_row) {
        return srow[uint(int32_t(state_cols) + d_row - steps)];
    }
    int32_t a = row;
    for (int32_t s = 0; s < steps; ++s) a = parent[a];
    return qkv_in[size_t(a) * stride + ch];
}

// Tree verify: same math as gdn_conv1d_silu_l2norm_fused, but each row's
// d_conv window follows the row's own ancestor path instead of the previous
// row. `parent`/`depth` are int32 [T]: parent[r] = parent row (-1 only for the
// anchor, row 0), depth[r] = depth[parent[r]] + 1. Rows must be topologically
// ordered (parent[r] < r), so ascending r visits a parent before its children;
// row r then sits at absolute position anchor_pos + depth[r]. The window of row
// r is its ancestors at relative depths depth[r]-1, depth[r]-2, ... (relative
// depth < 0 reads the incoming conv_state). The stream conv_state is advanced
// along the deepest row's path (max depth, ties -> largest index), which is
// exactly the linear result when the tree is a chain. No ckpt here: the
// recurrent tree kernel's per-row state store replaces it.
kernel void gdn_conv1d_silu_l2norm_fused_tree(
    const device float* qkv_in     [[buffer(0)]], // [qkv_stride, T] (one row per verify row)
    const device float* conv_w     [[buffer(1)]], // [d_conv, conv_dim]
    device float* conv_state       [[buffer(2)]], // [d_conv - 1, conv_dim] (ch-major)
    device float* q_out            [[buffer(3)]], // [head_k_dim, num_k_heads, T]
    device float* k_out            [[buffer(4)]], // [head_k_dim, num_k_heads, T]
    device float* v_out            [[buffer(5)]], // [head_v_dim, num_v_heads, T]
    const device int32_t* parent   [[buffer(6)]], // [T]
    const device int32_t* depth    [[buffer(7)]], // [T]
    constant GDNConvParams& p      [[buffer(8)]],
    uint  h                        [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]])
{
    uint hd = p.head_k_dim;
    uint ch = h * hd + tid;
    if (ch >= p.conv_dim || tid >= hd) return;

    uint state_cols = p.d_conv - 1u;
    device float* srow = conv_state + size_t(ch) * state_cols;
    const device float* wrow = conv_w + size_t(ch) * p.d_conv;
    bool is_qk = (h < 2u * p.num_k_heads);
    threadgroup float sbuf[8];
    const uint stride = p.qkv_stride;

    // d_conv == 4 (the model's shape): the window lives in registers, as in the
    // linear kernel. A row that continues the previous row's path - every row of
    // a chain - then costs one qkv read; only rows that jump to another branch
    // walk the parent chain.
    if (p.d_conv == 4u) {
        float w0 = wrow[0], w1 = wrow[1], w2 = wrow[2], w3 = wrow[3];
        float s0 = srow[0], s1 = srow[1], s2 = srow[2];
        int32_t prev = -1; // the registers hold the state before row 0
        for (uint r = 0; r < p.n_tokens; ++r) {
            int32_t d_r = depth[r];
            float x3 = qkv_in[size_t(r) * stride + ch];
            float x0, x1, x2;
            if (parent[r] == prev) {
                x0 = s0; x1 = s1; x2 = s2;
            } else {
                x0 = tree_conv_tap(qkv_in, srow, parent, int32_t(r), d_r, 3, stride, ch, state_cols);
                x1 = tree_conv_tap(qkv_in, srow, parent, int32_t(r), d_r, 2, stride, ch, state_cols);
                x2 = tree_conv_tap(qkv_in, srow, parent, int32_t(r), d_r, 1, stride, ch, state_cols);
            }
            s0 = x1; s1 = x2; s2 = x3;
            prev = int32_t(r);

            float acc = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
            float val = acc / (1.0f + exp(-acc));
            if (is_qk) {
                float psum = simd_sum(val * val);
                if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = 0.0f;
                uint nsg = (hd + 31u) >> 5;
                for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
                val *= (1.0f / max(sqrt(tot), p.eps));
            }
            if (ch < p.key_dim) {
                q_out[size_t(r) * p.key_dim + ch] = val;
            } else if (ch < 2u * p.key_dim) {
                k_out[size_t(r) * p.key_dim + (ch - p.key_dim)] = val;
            } else {
                v_out[size_t(r) * p.value_dim + (ch - 2u * p.key_dim)] = val;
            }
        }
    } else {
        float w[8];
        for (uint k = 0; k < p.d_conv && k < 8u; ++k) w[k] = wrow[k];
        for (uint r = 0; r < p.n_tokens; ++r) {
            int32_t d_r = depth[r];
            float acc = 0.0f;
            for (uint k = 0; k < p.d_conv; ++k) {
                float xv = tree_conv_tap(qkv_in, srow, parent, int32_t(r), d_r,
                                         int32_t(p.d_conv - 1u - k), stride, ch, state_cols);
                acc = fma(w[k], xv, acc);
            }
            float val = acc / (1.0f + exp(-acc));
            if (is_qk) {
                float psum = simd_sum(val * val);
                if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = 0.0f;
                uint nsg = (hd + 31u) >> 5;
                for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
                val *= (1.0f / max(sqrt(tot), p.eps));
            }
            if (ch < p.key_dim) {
                q_out[size_t(r) * p.key_dim + ch] = val;
            } else if (ch < 2u * p.key_dim) {
                k_out[size_t(r) * p.key_dim + (ch - p.key_dim)] = val;
            } else {
                v_out[size_t(r) * p.value_dim + (ch - 2u * p.key_dim)] = val;
            }
        }
    }

    // Advance the stream conv_state to the last state_cols positions of the
    // deepest row's path.
    uint fin = 0;
    for (uint r = 1; r < p.n_tokens; ++r) {
        if (depth[r] >= depth[fin]) fin = r;
    }
    int32_t dmax = depth[fin];
    float nh[8];
    for (uint i = 0; i < state_cols; ++i) {
        nh[i] = tree_conv_tap(qkv_in, srow, parent, int32_t(fin), dmax,
                              int32_t(state_cols - 1u - i), stride, ch, state_cols);
    }
    for (uint i = 0; i < state_cols; ++i) srow[i] = nh[i];
}

kernel void gdn_l2_norm_heads(
    device float* data       [[buffer(0)]], // [head_dim, n_heads, T]
    constant uint4& p        [[buffer(1)]], // x=head_dim, y=n_heads, z=n_tokens, w=bitcast(eps)
    uint2 tgid               [[threadgroup_position_in_grid]], // x=h, y=t
    uint  tid                [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint h = tgid.x, t = tgid.y;
    if (h >= p.y || t >= p.z) return;
    float eps = as_type<float>(p.w);
    device float* row = data + (size_t(t) * p.y + h) * p.x;
    float ss = 0.0f;
    for (uint i = tid; i < p.x; i += tg_size) {
        float v = row[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sbuf[8];
    float psum = simd_sum(ss);
    if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint nsg = (tg_size + 31u) >> 5;
        for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
        sbuf[0] = 1.0f / max(sqrt(tot), eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = sbuf[0];
    for (uint i = tid; i < p.x; i += tg_size) {
        row[i] *= sc;
    }
}

kernel void gdn_gates(
    const device float* ba       [[buffer(0)]], // [2 * num_v_heads, T]
    const device float* dt_bias  [[buffer(1)]], // [num_v_heads]
    const device float* ssm_a    [[buffer(2)]], // [num_v_heads]
    device float* beta_out       [[buffer(3)]], // [num_v_heads, T]
    device float* g_out          [[buffer(4)]], // [num_v_heads, T]
    constant GDNGatesParams& p   [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]]) // x=hv, y=t
{
    uint hv = gid.x, t = gid.y;
    if (hv >= p.num_v_heads || t >= p.n_tokens) return;
    float b_raw = ba[size_t(t) * (2u * p.num_v_heads) + hv];
    float a_raw = ba[size_t(t) * (2u * p.num_v_heads) + p.num_v_heads + hv];
    beta_out[size_t(t) * p.num_v_heads + hv] = 1.0f / (1.0f + exp(-b_raw));
    float ab = a_raw + dt_bias[hv];
    float sp = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
    g_out[size_t(t) * p.num_v_heads + hv] = sp * ssm_a[hv];
}

// 1 threadgroup per v_head, threadsPerThreadgroup = (4 * S_v, 1, 1) where S_v in {64, 128}
// State row j is held in registers across all T tokens (4 threads per row j, 8 float4s per thread for S_v=128)
kernel void gdn_recurrent_step(
    const device float* q    [[buffer(0)]], // [S_v, H_k, T]
    const device float* k    [[buffer(1)]], // [S_v, H_k, T]
    const device float* v    [[buffer(2)]], // [S_v, H_v, T]
    const device float* g    [[buffer(3)]], // [H_v, T]
    const device float* beta [[buffer(4)]], // [H_v, T]
    device float* state      [[buffer(5)]], // [S_v, S_v, H_v]
    device float* out        [[buffer(6)]], // [S_v, H_v, T]
    device float* ckpt_state [[buffer(7)]], // [MAX_CKPT, S_v, S_v, H_v]
    constant GDNStepParams& p[[buffer(8)]],
    uint hv                  [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    uint j   = tid >> 2;
    uint sub = tid & 3u;
    if (hv >= p.H_v || j >= p.S_v) return;

    uint hk = hv % p.H_k;
    uint quarter = p.S_v >> 2;
    uint n4 = p.S_v >> 4; // 8 for S_v=128, 4 for S_v=64
    uint col0 = sub * quarter;
    device float* s_row = state + (size_t(hv) * p.S_v + j) * p.S_v + col0;

    float4 sr[8];
    for (uint u = 0; u < n4; ++u) {
        sr[u] = *(const device float4*)(s_row + u * 4u);
    }

    threadgroup float tg_k[256];
    threadgroup float tg_q[256];

    for (uint t = 0; t < p.n_tokens; ++t) {
        const device float* qt = q + (size_t(t) * p.H_k + hk) * p.S_v;
        const device float* kt = k + (size_t(t) * p.H_k + hk) * p.S_v;
        const device float* vt = v + (size_t(t) * p.H_v + hv) * p.S_v;

        if (tid < p.S_v) {
            tg_k[tid] = kt[tid];
            tg_q[tid] = qt[tid] * p.scale;
        }
        float v_j   = vt[j];
        float decay = exp(g[size_t(t) * p.H_v + hv]);
        float b_val = beta[size_t(t) * p.H_v + hv];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_sk = 0.0f;
        for (uint u = 0; u < n4; ++u) {
            uint i = col0 + u * 4u;
            float4 kv = float4(tg_k[i], tg_k[i + 1], tg_k[i + 2], tg_k[i + 3]);
            sr[u] *= decay;
            dot_sk += dot(sr[u], kv);
        }
        dot_sk += simd_shuffle_xor(dot_sk, 1);
        dot_sk += simd_shuffle_xor(dot_sk, 2);

        float delta_j = (v_j - dot_sk) * b_val;

        float out_j = 0.0f;
        for (uint u = 0; u < n4; ++u) {
            uint i = col0 + u * 4u;
            float4 kv = float4(tg_k[i], tg_k[i + 1], tg_k[i + 2], tg_k[i + 3]);
            float4 qv = float4(tg_q[i], tg_q[i + 1], tg_q[i + 2], tg_q[i + 3]);
            sr[u] = fma(kv, float4(delta_j), sr[u]);
            out_j += dot(sr[u], qv);
        }
        out_j += simd_shuffle_xor(out_j, 1);
        out_j += simd_shuffle_xor(out_j, 2);

        if (sub == 0) {
            out[(size_t(t) * p.H_v + hv) * p.S_v + j] = out_j;
        }
        if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
            device float* cs_row = ckpt_state + size_t(t) * size_t(p.H_v) * p.S_v * p.S_v
                                              + (size_t(hv) * p.S_v + j) * p.S_v + col0;
            for (uint u = 0; u < n4; ++u) {
                *(device float4*)(cs_row + u * 4u) = sr[u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint u = 0; u < n4; ++u) {
        *(device float4*)(s_row + u * 4u) = sr[u];
    }
}

kernel void gdn_recurrent_step_fused(
    const device float* q        [[buffer(0)]], // [S_v, H_k, T]
    const device float* k        [[buffer(1)]], // [S_v, H_k, T]
    const device float* v        [[buffer(2)]], // [S_v, H_v, T]
    const device float* ba       [[buffer(3)]], // [2 * H_v, T]
    const device float* dt_bias  [[buffer(4)]], // [H_v]
    const device float* ssm_a    [[buffer(5)]], // [H_v]
    const device float* ssm_norm [[buffer(6)]], // [S_v]
    const device float* z        [[buffer(7)]], // [S_v, H_v, T]
    device float* state          [[buffer(8)]], // [S_v, S_v, H_v]
    device float* out_norm       [[buffer(9)]], // [S_v, H_v, T]
    device float* ckpt_state     [[buffer(10)]],// [MAX_CKPT, S_v, S_v, H_v]
    constant GDNFusedStepParams& p [[buffer(11)]],
    uint hv                      [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    uint j   = tid >> 2;
    uint sub = tid & 3u;
    if (hv >= p.H_v || j >= p.S_v) return;

    uint hk = hv % p.H_k;
    device float* s_row = state + (size_t(hv) * p.S_v + j) * p.S_v;

    threadgroup float4 tg_k4[64];
    threadgroup float4 tg_q4[64];
    threadgroup float tg_out[256];
    threadgroup float tg_sbuf[8];

    float dt_b = dt_bias[hv];
    float sa_v = ssm_a[hv];

    if (p.S_v == 128u) {
        float4 s0 = *(const device float4*)(s_row + (0u  + sub) * 4u);
        float4 s1 = *(const device float4*)(s_row + (4u  + sub) * 4u);
        float4 s2 = *(const device float4*)(s_row + (8u  + sub) * 4u);
        float4 s3 = *(const device float4*)(s_row + (12u + sub) * 4u);
        float4 s4 = *(const device float4*)(s_row + (16u + sub) * 4u);
        float4 s5 = *(const device float4*)(s_row + (20u + sub) * 4u);
        float4 s6 = *(const device float4*)(s_row + (24u + sub) * 4u);
        float4 s7 = *(const device float4*)(s_row + (28u + sub) * 4u);

        for (uint t = 0; t < p.n_tokens; ++t) {
            const device float* qt = q + (size_t(t) * p.H_k + hk) * 128u;
            const device float* kt = k + (size_t(t) * p.H_k + hk) * 128u;
            const device float* vt = v + (size_t(t) * p.H_v + hv) * 128u;

            if (tid < 32u) {
                tg_k4[tid] = ((const device float4*)kt)[tid];
                tg_q4[tid] = ((const device float4*)qt)[tid] * p.scale;
            }
            float v_j   = vt[j];
            float b_raw = ba[size_t(t) * (2u * p.H_v) + hv];
            float a_raw = ba[size_t(t) * (2u * p.H_v) + p.H_v + hv];
            float b_val = 1.0f / (1.0f + exp(-b_raw));
            float ab    = a_raw + dt_b;
            float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
            float decay = exp(sp * sa_v);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;
            float4 k0 = tg_k4[0u  + sub], k1 = tg_k4[4u  + sub], k2 = tg_k4[8u  + sub], k3 = tg_k4[12u + sub];
            float4 k4 = tg_k4[16u + sub], k5 = tg_k4[20u + sub], k6 = tg_k4[24u + sub], k7 = tg_k4[28u + sub];
            float dot_sk = (dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3))
                         + (dot(s4, k4) + dot(s5, k5) + dot(s6, k6) + dot(s7, k7));
            dot_sk += simd_shuffle_xor(dot_sk, 1);
            dot_sk += simd_shuffle_xor(dot_sk, 2);

            float delta_j = (v_j - dot_sk) * b_val;
            float4 dv = float4(delta_j);
            s0 = fma(k0, dv, s0); s1 = fma(k1, dv, s1); s2 = fma(k2, dv, s2); s3 = fma(k3, dv, s3);
            s4 = fma(k4, dv, s4); s5 = fma(k5, dv, s5); s6 = fma(k6, dv, s6); s7 = fma(k7, dv, s7);

            float out_j = (dot(s0, tg_q4[0u  + sub]) + dot(s1, tg_q4[4u  + sub]) +
                           dot(s2, tg_q4[8u  + sub]) + dot(s3, tg_q4[12u + sub]))
                        + (dot(s4, tg_q4[16u + sub]) + dot(s5, tg_q4[20u + sub]) +
                           dot(s6, tg_q4[24u + sub]) + dot(s7, tg_q4[28u + sub]));
            out_j += simd_shuffle_xor(out_j, 1);
            out_j += simd_shuffle_xor(out_j, 2);

            if (sub == 0) tg_out[j] = out_j;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float my_x = (tid < 128u) ? tg_out[tid] : 0.0f;
            float psum = simd_sum(my_x * my_x);
            if (tid < 128u && (tid & 31u) == 0) tg_sbuf[tid >> 5] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                float tot = tg_sbuf[0] + tg_sbuf[1] + tg_sbuf[2] + tg_sbuf[3];
                size_t out_off = (size_t(t) * p.H_v + hv) * 128u + tid;
                size_t z_off   = size_t(t) * p.z_stride + p.z_offset + size_t(hv) * 128u + tid;
                float inv = rsqrt(tot / 128.0f + p.eps);
                float normed = my_x * inv * ssm_norm[tid];
                float sg = 1.0f / (1.0f + exp(-z[z_off]));
                out_norm[out_off] = normed * sg;
            }

            if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
                device float* cs_row = ckpt_state + size_t(t) * size_t(p.H_v) * 128u * 128u
                                                  + (size_t(hv) * 128u + j) * 128u;
                *(device float4*)(cs_row + (0u  + sub) * 4u) = s0;
                *(device float4*)(cs_row + (4u  + sub) * 4u) = s1;
                *(device float4*)(cs_row + (8u  + sub) * 4u) = s2;
                *(device float4*)(cs_row + (12u + sub) * 4u) = s3;
                *(device float4*)(cs_row + (16u + sub) * 4u) = s4;
                *(device float4*)(cs_row + (20u + sub) * 4u) = s5;
                *(device float4*)(cs_row + (24u + sub) * 4u) = s6;
                *(device float4*)(cs_row + (28u + sub) * 4u) = s7;
            }
            if (t + 1u < p.n_tokens) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        *(device float4*)(s_row + (0u  + sub) * 4u) = s0;
        *(device float4*)(s_row + (4u  + sub) * 4u) = s1;
        *(device float4*)(s_row + (8u  + sub) * 4u) = s2;
        *(device float4*)(s_row + (12u + sub) * 4u) = s3;
        *(device float4*)(s_row + (16u + sub) * 4u) = s4;
        *(device float4*)(s_row + (20u + sub) * 4u) = s5;
        *(device float4*)(s_row + (24u + sub) * 4u) = s6;
        *(device float4*)(s_row + (28u + sub) * 4u) = s7;
        return;
    }

    uint n4 = p.S_v >> 4;     // 8 for S_v=128, 4 for S_v=64
    uint n_vec4 = p.S_v >> 2; // 32 for S_v=128, 16 for S_v=64

    // Coalesced interleaved column mapping: col = (u * 4u + sub) * 4u
    float4 sr[8];
    for (uint u = 0; u < n4; ++u) {
        uint col = (u * 4u + sub) * 4u;
        sr[u] = *(const device float4*)(s_row + col);
    }

    for (uint t = 0; t < p.n_tokens; ++t) {
        const device float* qt = q + (size_t(t) * p.H_k + hk) * p.S_v;
        const device float* kt = k + (size_t(t) * p.H_k + hk) * p.S_v;
        const device float* vt = v + (size_t(t) * p.H_v + hv) * p.S_v;

        if (tid < n_vec4) {
            tg_k4[tid] = ((const device float4*)kt)[tid];
            tg_q4[tid] = ((const device float4*)qt)[tid] * p.scale;
        }
        float v_j   = vt[j];
        float b_raw = ba[size_t(t) * (2u * p.H_v) + hv];
        float a_raw = ba[size_t(t) * (2u * p.H_v) + p.H_v + hv];
        float b_val = 1.0f / (1.0f + exp(-b_raw));
        float ab    = a_raw + dt_b;
        float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        float decay = exp(sp * sa_v);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_sk = 0.0f;
        for (uint u = 0; u < n4; ++u) {
            float4 kv = tg_k4[u * 4u + sub];
            sr[u] *= decay;
            dot_sk += dot(sr[u], kv);
        }
        dot_sk += simd_shuffle_xor(dot_sk, 1);
        dot_sk += simd_shuffle_xor(dot_sk, 2);

        float delta_j = (v_j - dot_sk) * b_val;

        float out_j = 0.0f;
        for (uint u = 0; u < n4; ++u) {
            uint idx4 = u * 4u + sub;
            float4 kv = tg_k4[idx4];
            float4 qv = tg_q4[idx4];
            sr[u] = fma(kv, float4(delta_j), sr[u]);
            out_j += dot(sr[u], qv);
        }
        out_j += simd_shuffle_xor(out_j, 1);
        out_j += simd_shuffle_xor(out_j, 2);

        if (sub == 0) {
            tg_out[j] = out_j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_x = (tid < p.S_v) ? tg_out[tid] : 0.0f;
        float psum = simd_sum(my_x * my_x);
        if (tid < p.S_v && (tid & 31u) == 0) {
            tg_sbuf[tid >> 5] = psum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.S_v) {
            float tot = 0.0f;
            uint nsg = (p.S_v + 31u) >> 5;
            for (uint s = 0; s < nsg; ++s) tot += tg_sbuf[s];
            size_t out_off = (size_t(t) * p.H_v + hv) * p.S_v + tid;
            size_t z_off   = size_t(t) * p.z_stride + p.z_offset + size_t(hv) * p.S_v + tid;
            float inv = rsqrt(tot / float(p.S_v) + p.eps);
            float normed = my_x * inv * ssm_norm[tid];
            float sg = 1.0f / (1.0f + exp(-z[z_off]));
            out_norm[out_off] = normed * sg;
        }

        if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
            device float* cs_row = ckpt_state + size_t(t) * size_t(p.H_v) * p.S_v * p.S_v
                                              + (size_t(hv) * p.S_v + j) * p.S_v;
            for (uint u = 0; u < n4; ++u) {
                uint col = (u * 4u + sub) * 4u;
                *(device float4*)(cs_row + col) = sr[u];
            }
        }
        if (t + 1u < p.n_tokens) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint u = 0; u < n4; ++u) {
        uint col = (u * 4u + sub) * 4u;
        *(device float4*)(s_row + col) = sr[u];
    }
}

// The 16-row GDN decode scan: one threadgroup per value head, the state in
// registers, and the next row's q/k prefetched into the other half of the
// threadgroup buffers while this row runs. Only one threadgroup barrier per
// row: the output RMS is reduced across the 512 threads (each of the 128
// outputs is replicated across four sub-lanes, so the sum counts it four
// times) into a double-buffered table, and that same barrier publishes the
// prefetch. Used for decode widths up to 16 rows, which the 4-barrier kernel
// (and its threadgroup round trip through tg_out) pays for every row.
kernel void gdn_recurrent_step_fused_r16(
    const device float* q        [[buffer(0)]], // [S_v, H_k, T]
    const device float* k        [[buffer(1)]], // [S_v, H_k, T]
    const device float* v        [[buffer(2)]], // [S_v, H_v, T]
    const device float* ba       [[buffer(3)]], // [2 * H_v, T]
    const device float* dt_bias  [[buffer(4)]], // [H_v]
    const device float* ssm_a    [[buffer(5)]], // [H_v]
    const device float* ssm_norm [[buffer(6)]], // [S_v]
    const device float* z        [[buffer(7)]], // [S_v, H_v, T]
    device float* state          [[buffer(8)]], // [S_v, S_v, H_v]
    device float* out_norm       [[buffer(9)]], // [S_v, H_v, T]
    device float* ckpt_state     [[buffer(10)]],// [MAX_CKPT, S_v, S_v, H_v]
    constant GDNFusedStepParams& p [[buffer(11)]],
    uint hv                      [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    if (p.S_v != 128u) return;
    uint j   = tid >> 2;
    uint sub = tid & 3u;
    if (hv >= p.H_v || j >= 128u) return;

    uint hk = hv % p.H_k;
    device float* s_row = state + (size_t(hv) * 128u + j) * 128u;

    threadgroup float4 tq[2][32];
    threadgroup float4 tk[2][32];
    threadgroup float red[2][16];

    float dt_b = dt_bias[hv];
    float sa_v = ssm_a[hv];

    float4 s0 = *(const device float4*)(s_row + (0u  + sub) * 4u);
    float4 s1 = *(const device float4*)(s_row + (4u  + sub) * 4u);
    float4 s2 = *(const device float4*)(s_row + (8u  + sub) * 4u);
    float4 s3 = *(const device float4*)(s_row + (12u + sub) * 4u);
    float4 s4 = *(const device float4*)(s_row + (16u + sub) * 4u);
    float4 s5 = *(const device float4*)(s_row + (20u + sub) * 4u);
    float4 s6 = *(const device float4*)(s_row + (24u + sub) * 4u);
    float4 s7 = *(const device float4*)(s_row + (28u + sub) * 4u);

    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;

    if (tid < 32u && p.n_tokens > 0u) {
        tk[0][tid] = ((const device float4*)(k + (size_t(0) * p.H_k + hk) * 128u))[tid];
        tq[0][tid] = ((const device float4*)(q + (size_t(0) * p.H_k + hk) * 128u))[tid] * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < p.n_tokens; ++t) {
        const uint cur = t & 1u;
        const uint nxt = cur ^ 1u;
        if (tid < 32u && (t + 1u) < p.n_tokens) {
            const uint tn = t + 1u;
            tk[nxt][tid] = ((const device float4*)(k + (size_t(tn) * p.H_k + hk) * 128u))[tid];
            tq[nxt][tid] = ((const device float4*)(q + (size_t(tn) * p.H_k + hk) * 128u))[tid] * p.scale;
        }

        const device float* vt = v + (size_t(t) * p.H_v + hv) * 128u;
        float v_j   = vt[j];
        float b_raw = ba[size_t(t) * (2u * p.H_v) + hv];
        float a_raw = ba[size_t(t) * (2u * p.H_v) + p.H_v + hv];
        float b_val = 1.0f / (1.0f + exp(-b_raw));
        float ab    = a_raw + dt_b;
        float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        float decay = exp(sp * sa_v);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;
        float4 k0 = tk[cur][0u + sub],  k1 = tk[cur][4u + sub];
        float4 k2 = tk[cur][8u + sub],  k3 = tk[cur][12u + sub];
        float4 k4 = tk[cur][16u + sub], k5 = tk[cur][20u + sub];
        float4 k6 = tk[cur][24u + sub], k7 = tk[cur][28u + sub];
        float dot_sk = (dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3))
                     + (dot(s4, k4) + dot(s5, k5) + dot(s6, k6) + dot(s7, k7));
        dot_sk += simd_shuffle_xor(dot_sk, 1);
        dot_sk += simd_shuffle_xor(dot_sk, 2);

        float delta_j = (v_j - dot_sk) * b_val;
        float4 dv = float4(delta_j);
        s0 = fma(k0, dv, s0); s1 = fma(k1, dv, s1); s2 = fma(k2, dv, s2); s3 = fma(k3, dv, s3);
        s4 = fma(k4, dv, s4); s5 = fma(k5, dv, s5); s6 = fma(k6, dv, s6); s7 = fma(k7, dv, s7);

        float4 q0 = tq[cur][0u + sub],  q1 = tq[cur][4u + sub];
        float4 q2 = tq[cur][8u + sub],  q3 = tq[cur][12u + sub];
        float4 q4 = tq[cur][16u + sub], q5 = tq[cur][20u + sub];
        float4 q6 = tq[cur][24u + sub], q7 = tq[cur][28u + sub];
        float out_j = (dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3))
                    + (dot(s4, q4) + dot(s5, q5) + dot(s6, q6) + dot(s7, q7));
        out_j += simd_shuffle_xor(out_j, 1);
        out_j += simd_shuffle_xor(out_j, 2);

        // Each of the 128 outputs is replicated across four sub-lanes, so the
        // 512-thread sum counts every output four times.
        float psum = simd_sum(out_j * out_j);
        if (lane == 0u) red[cur][sg] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint g = 0; g < 16u; ++g) tot += red[cur][g];

        if (sub == 0u) {
            size_t out_off = (size_t(t) * p.H_v + hv) * 128u + j;
            size_t z_off   = size_t(t) * p.z_stride + p.z_offset + size_t(hv) * 128u + j;
            float inv = rsqrt(tot * 0.25f / 128.0f + p.eps);
            float normed = out_j * inv * ssm_norm[j];
            float sgv = 1.0f / (1.0f + exp(-z[z_off]));
            out_norm[out_off] = normed * sgv;
        }

        if (p.save_ckpt != 0u && (t + 1u) < p.n_tokens) {
            device float* cs_row = ckpt_state + size_t(t) * size_t(p.H_v) * 128u * 128u
                                              + (size_t(hv) * 128u + j) * 128u;
            *(device float4*)(cs_row + (0u  + sub) * 4u) = s0;
            *(device float4*)(cs_row + (4u  + sub) * 4u) = s1;
            *(device float4*)(cs_row + (8u  + sub) * 4u) = s2;
            *(device float4*)(cs_row + (12u + sub) * 4u) = s3;
            *(device float4*)(cs_row + (16u + sub) * 4u) = s4;
            *(device float4*)(cs_row + (20u + sub) * 4u) = s5;
            *(device float4*)(cs_row + (24u + sub) * 4u) = s6;
            *(device float4*)(cs_row + (28u + sub) * 4u) = s7;
        }
    }

    *(device float4*)(s_row + (0u  + sub) * 4u) = s0;
    *(device float4*)(s_row + (4u  + sub) * 4u) = s1;
    *(device float4*)(s_row + (8u  + sub) * 4u) = s2;
    *(device float4*)(s_row + (12u + sub) * 4u) = s3;
    *(device float4*)(s_row + (16u + sub) * 4u) = s4;
    *(device float4*)(s_row + (20u + sub) * 4u) = s5;
    *(device float4*)(s_row + (24u + sub) * 4u) = s6;
    *(device float4*)(s_row + (28u + sub) * 4u) = s7;
}

// Tree verify: same per-row math as gdn_recurrent_step_fused_r16, but a row's
// GDN state starts from its parent row's post-row state instead of the previous
// row's. Rows are visited in ascending index order, which the contract makes
// topological (parent[r] < r, parent[0] = -1), so every parent's post state is
// already known. Only rows with a non-adjacent child are snapshotted into
// `state_rows`; a row whose parent is the row just processed keeps the state in
// registers, so a chain does no snapshot traffic at all and reproduces the
// linear kernel bit-for-bit. The stream `state` is written from the registers of
// the deepest row (max depth, ties -> largest index) - the last row of a chain -
// so a tree host must copy its accepted leaf's row into `state` afterwards.
// `state_rows` is scratch of T * H_v * S_v * S_v floats, [T][H_v][S_v][S_v].
kernel void gdn_recurrent_step_fused_tree(
    const device float* q        [[buffer(0)]], // [S_v, H_k, T]
    const device float* k        [[buffer(1)]], // [S_v, H_k, T]
    const device float* v        [[buffer(2)]], // [S_v, H_v, T]
    const device float* ba       [[buffer(3)]], // [2 * H_v, T]
    const device float* dt_bias  [[buffer(4)]], // [H_v]
    const device float* ssm_a    [[buffer(5)]], // [H_v]
    const device float* ssm_norm [[buffer(6)]], // [S_v]
    const device float* z        [[buffer(7)]], // [S_v, H_v, T]
    device float* state          [[buffer(8)]], // [S_v, S_v, H_v]
    device float* out_norm       [[buffer(9)]], // [S_v, H_v, T]
    device float* state_rows     [[buffer(10)]], // [T, S_v, S_v, H_v]
    const device int32_t* parent [[buffer(11)]], // [T]
    const device int32_t* depth  [[buffer(12)]], // [T]
    constant GDNFusedStepParams& p [[buffer(13)]],
    uint hv                      [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    if (p.S_v != 128u) return;
    uint j   = tid >> 2;
    uint sub = tid & 3u;
    if (hv >= p.H_v || j >= 128u) return;

    uint hk = hv % p.H_k;
    device float* s_row = state + (size_t(hv) * 128u + j) * 128u;

    threadgroup float4 tq[2][32];
    threadgroup float4 tk[2][32];
    threadgroup float red[2][16];
    threadgroup uint32_t tg_save[16];

    // Snapshot only rows a non-adjacent child will reload.
    if (tid < 16u) {
        uint32_t need = 0u;
        for (uint c = 0; c < p.n_tokens; ++c) {
            if (parent[c] == int32_t(tid) && c != tid + 1u) need = 1u;
        }
        tg_save[tid] = need;
    }

    float dt_b = dt_bias[hv];
    float sa_v = ssm_a[hv];

    float4 s0 = *(const device float4*)(s_row + (0u  + sub) * 4u);
    float4 s1 = *(const device float4*)(s_row + (4u  + sub) * 4u);
    float4 s2 = *(const device float4*)(s_row + (8u  + sub) * 4u);
    float4 s3 = *(const device float4*)(s_row + (12u + sub) * 4u);
    float4 s4 = *(const device float4*)(s_row + (16u + sub) * 4u);
    float4 s5 = *(const device float4*)(s_row + (20u + sub) * 4u);
    float4 s6 = *(const device float4*)(s_row + (24u + sub) * 4u);
    float4 s7 = *(const device float4*)(s_row + (28u + sub) * 4u);

    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;

    uint fin = 0u;
    for (uint r = 1u; r < p.n_tokens; ++r) {
        if (depth[r] >= depth[fin]) fin = r;
    }

    if (tid < 32u && p.n_tokens > 0u) {
        tk[0][tid] = ((const device float4*)(k + (size_t(0) * p.H_k + hk) * 128u))[tid];
        tq[0][tid] = ((const device float4*)(q + (size_t(0) * p.H_k + hk) * 128u))[tid] * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t prev = -2; // no row processed yet (rows are >= 0, parents are >= -1)
    for (uint r = 0; r < p.n_tokens; ++r) {
        const uint cur = r & 1u;
        const uint nxt = cur ^ 1u;
        if (tid < 32u && (r + 1u) < p.n_tokens) {
            const uint rn = r + 1u;
            tk[nxt][tid] = ((const device float4*)(k + (size_t(rn) * p.H_k + hk) * 128u))[tid];
            tq[nxt][tid] = ((const device float4*)(q + (size_t(rn) * p.H_k + hk) * 128u))[tid] * p.scale;
        }

        // Start this row from its parent's post-row state. Row 0 already holds
        // the incoming stream state; the registers still hold the parent's post
        // state when the parent is the row just processed.
        int32_t par = parent[r];
        if (par >= 0 && par != prev) {
            device const float* src = state_rows + ((size_t(par) * p.H_v + hv) * 128u + j) * 128u;
            s0 = *(const device float4*)(src + (0u  + sub) * 4u);
            s1 = *(const device float4*)(src + (4u  + sub) * 4u);
            s2 = *(const device float4*)(src + (8u  + sub) * 4u);
            s3 = *(const device float4*)(src + (12u + sub) * 4u);
            s4 = *(const device float4*)(src + (16u + sub) * 4u);
            s5 = *(const device float4*)(src + (20u + sub) * 4u);
            s6 = *(const device float4*)(src + (24u + sub) * 4u);
            s7 = *(const device float4*)(src + (28u + sub) * 4u);
        }

        const device float* vt = v + (size_t(r) * p.H_v + hv) * 128u;
        float v_j   = vt[j];
        float b_raw = ba[size_t(r) * (2u * p.H_v) + hv];
        float a_raw = ba[size_t(r) * (2u * p.H_v) + p.H_v + hv];
        float b_val = 1.0f / (1.0f + exp(-b_raw));
        float ab    = a_raw + dt_b;
        float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        float decay = exp(sp * sa_v);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;
        float4 k0 = tk[cur][0u + sub],  k1 = tk[cur][4u + sub];
        float4 k2 = tk[cur][8u + sub],  k3 = tk[cur][12u + sub];
        float4 k4 = tk[cur][16u + sub], k5 = tk[cur][20u + sub];
        float4 k6 = tk[cur][24u + sub], k7 = tk[cur][28u + sub];
        float dot_sk = (dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3))
                     + (dot(s4, k4) + dot(s5, k5) + dot(s6, k6) + dot(s7, k7));
        dot_sk += simd_shuffle_xor(dot_sk, 1);
        dot_sk += simd_shuffle_xor(dot_sk, 2);

        float delta_j = (v_j - dot_sk) * b_val;
        float4 dv = float4(delta_j);
        s0 = fma(k0, dv, s0); s1 = fma(k1, dv, s1); s2 = fma(k2, dv, s2); s3 = fma(k3, dv, s3);
        s4 = fma(k4, dv, s4); s5 = fma(k5, dv, s5); s6 = fma(k6, dv, s6); s7 = fma(k7, dv, s7);

        float4 q0 = tq[cur][0u + sub],  q1 = tq[cur][4u + sub];
        float4 q2 = tq[cur][8u + sub],  q3 = tq[cur][12u + sub];
        float4 q4 = tq[cur][16u + sub], q5 = tq[cur][20u + sub];
        float4 q6 = tq[cur][24u + sub], q7 = tq[cur][28u + sub];
        float out_j = (dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3))
                    + (dot(s4, q4) + dot(s5, q5) + dot(s6, q6) + dot(s7, q7));
        out_j += simd_shuffle_xor(out_j, 1);
        out_j += simd_shuffle_xor(out_j, 2);

        float psum = simd_sum(out_j * out_j);
        if (lane == 0u) red[cur][sg] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint g = 0; g < 16u; ++g) tot += red[cur][g];

        if (sub == 0u) {
            size_t out_off = (size_t(r) * p.H_v + hv) * 128u + j;
            size_t z_off   = size_t(r) * p.z_stride + p.z_offset + size_t(hv) * 128u + j;
            float inv = rsqrt(tot * 0.25f / 128.0f + p.eps);
            float normed = out_j * inv * ssm_norm[j];
            float sgv = 1.0f / (1.0f + exp(-z[z_off]));
            out_norm[out_off] = normed * sgv;
        }

        if (tg_save[r] != 0u) {
            device float* dst = state_rows + ((size_t(r) * p.H_v + hv) * 128u + j) * 128u;
            *(device float4*)(dst + (0u  + sub) * 4u) = s0;
            *(device float4*)(dst + (4u  + sub) * 4u) = s1;
            *(device float4*)(dst + (8u  + sub) * 4u) = s2;
            *(device float4*)(dst + (12u + sub) * 4u) = s3;
            *(device float4*)(dst + (16u + sub) * 4u) = s4;
            *(device float4*)(dst + (20u + sub) * 4u) = s5;
            *(device float4*)(dst + (24u + sub) * 4u) = s6;
            *(device float4*)(dst + (28u + sub) * 4u) = s7;
        }
        if (r == fin) {
            *(device float4*)(s_row + (0u  + sub) * 4u) = s0;
            *(device float4*)(s_row + (4u  + sub) * 4u) = s1;
            *(device float4*)(s_row + (8u  + sub) * 4u) = s2;
            *(device float4*)(s_row + (12u + sub) * 4u) = s3;
            *(device float4*)(s_row + (16u + sub) * 4u) = s4;
            *(device float4*)(s_row + (20u + sub) * 4u) = s5;
            *(device float4*)(s_row + (24u + sub) * 4u) = s6;
            *(device float4*)(s_row + (28u + sub) * 4u) = s7;
        }
        prev = int32_t(r);

        if (r + 1u < p.n_tokens) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gdn_norm_sigmoid_gate(
    const device float* x     [[buffer(0)]], // [head_dim, num_heads, T]
    const device float* w     [[buffer(1)]], // [head_dim]
    const device float* z     [[buffer(2)]], // [head_dim, num_heads, T]
    device float* dst         [[buffer(3)]], // [head_dim, num_heads, T]
    constant GDNOutGateParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]], // x=h, y=t
    uint  tid                 [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint h = tgid.x, t = tgid.y;
    if (h >= p.num_heads || t >= p.n_tokens) return;
    size_t off = (size_t(t) * p.num_heads + h) * p.head_dim;
    const device float* xr = x + off;
    const device float* zr = z + off;
    device float* yr = dst + off;

    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sbuf[8];
    float psum = simd_sum(ss);
    if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint nsg = (tg_size + 31u) >> 5;
        for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
        sbuf[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float normed = xr[i] * inv * w[i];
        float sg = 1.0f / (1.0f + exp(-zr[i]));
        yr[i] = normed * sg;
    }
}

// ---------------- Qwen Sparse Attention (QSA) ----------------

inline float imrope_pos_for_pair(uint pair_idx, uint sec0, uint sec1, uint sec2,
                                 int32_t pt, int32_t ph, int32_t pw) {
    uint sect_dims = sec0 + sec1 + sec2;
    uint sector = (sect_dims > 0) ? (pair_idx % sect_dims) : 0u;
    if ((sector % 3u) == 1u && sector < 3u * sec1) return float(ph);
    if ((sector % 3u) == 2u && sector < 3u * sec2) return float(pw);
    return float(pt);
}

// Splits interleaved [q|gate] per head, RMSNorms Q & K, applies partial IMRoPE, writes K & V (half) to KV cache
kernel void qsa_prepare_qkv_rope(
    const device float* q_full   [[buffer(0)]], // [2*head_dim, n_head, T]
    const device float* k_raw    [[buffer(1)]], // [head_dim, n_head_kv, T]
    const device float* v_raw    [[buffer(2)]], // [head_dim, n_head_kv, T]
    const device float* q_norm_w [[buffer(3)]], // [head_dim]
    const device float* k_norm_w [[buffer(4)]], // [head_dim]
    const device int32_t* pos4d  [[buffer(5)]], // [4, T] (row-major: t*4 + {T,H,W,E})
    device float* q_out          [[buffer(6)]], // [head_dim, n_head, T]
    device float* gate_out       [[buffer(7)]], // [head_dim, n_head, T]
    device half* kv_k_cache      [[buffer(8)]], // [head_dim, n_head_kv, max_ctx]
    device half* kv_v_cache      [[buffer(9)]], // [head_dim, n_head_kv, max_ctx]
    constant QSARopeKVParams& p  [[buffer(10)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x = head (0..n_head+n_head_kv-1), y = t
    uint  tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint h_all = tgid.x, t = tgid.y;
    if (t >= p.n_tokens) return;
    uint hd = p.n_embd_head;

    int32_t pt = pos4d[t * 4u + 0u];
    int32_t ph = pos4d[t * 4u + 1u];
    int32_t pw = pos4d[t * 4u + 2u];

    threadgroup float buf[512]; // holds up to head_dim=256 normed values
    threadgroup float sbuf[8];

    if (h_all < p.n_head) {
        uint h = h_all;
        const device float* q_src = q_full + (size_t(t) * p.n_head + h) * (2u * hd);
        const device float* g_src = q_src + hd;
        device float* q_dst = q_out    + (size_t(t) * p.n_head + h) * hd;
        device float* g_dst = gate_out + (size_t(t) * p.n_head + h) * hd;

        float ss = 0.0f;
        for (uint i = tid; i < hd; i += tg_size) {
            float v = q_src[i];
            buf[i] = v;
            ss = fma(v, v, ss);
            g_dst[i] = g_src[i];
        }
        float psum = simd_sum(ss);
        if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
            sbuf[0] = rsqrt(tot / float(hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        for (uint i = tid; i < hd; i += tg_size) {
            buf[i] = buf[i] * inv * q_norm_w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_r = p.rope_dim >> 1;
        for (uint i = tid; i < hd; i += tg_size) {
            if (i < half_r) {
                float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
                float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
                float ang = pos * freq;
                float c = cos(ang), s = sin(ang);
                float x0 = buf[i], x1 = buf[i + half_r];
                q_dst[i]          = x0 * c - x1 * s;
                q_dst[i + half_r] = x0 * s + x1 * c;
            } else if (i >= p.rope_dim) {
                q_dst[i] = buf[i];
            }
        }
    } else {
        uint hk = h_all - p.n_head;
        if (hk >= p.n_head_kv) return;
        const device float* k_src = k_raw + (size_t(t) * p.n_head_kv + hk) * hd;
        const device float* v_src = v_raw + (size_t(t) * p.n_head_kv + hk) * hd;
        size_t dst_off = (size_t(p.kv_start + t) * p.n_head_kv + hk) * hd;
        device half* k_dst = kv_k_cache + dst_off;
        device half* v_dst = kv_v_cache + dst_off;

        float ss = 0.0f;
        for (uint i = tid; i < hd; i += tg_size) {
            float v = k_src[i];
            buf[i] = v;
            ss = fma(v, v, ss);
            v_dst[i] = half(v_src[i]);
        }
        float psum = simd_sum(ss);
        if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
            sbuf[0] = rsqrt(tot / float(hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        for (uint i = tid; i < hd; i += tg_size) {
            buf[i] = buf[i] * inv * k_norm_w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_r = p.rope_dim >> 1;
        for (uint i = tid; i < hd; i += tg_size) {
            if (i < half_r) {
                float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
                float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
                float ang = pos * freq;
                float c = cos(ang), s = sin(ang);
                float x0 = buf[i], x1 = buf[i + half_r];
                k_dst[i]          = half(x0 * c - x1 * s);
                k_dst[i + half_r] = half(x0 * s + x1 * c);
            } else if (i >= p.rope_dim) {
                k_dst[i] = half(buf[i]);
            }
        }
    }
}

// QSA Indexer: store k_raw and pos4d only (when !use_sparse)
kernel void qsa_idx_store_k_only(
    const device float* k_raw_in [[buffer(0)]], // [idx_dim, T]
    const device int32_t* pos4d  [[buffer(1)]], // [4, T]
    device float* idx_k_raw_cache[[buffer(2)]], // [idx_dim, max_ctx]
    device int32_t* idx_pos_cache[[buffer(3)]], // [4, max_ctx]
    constant QSAIdxParams& p     [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=0, y=t
    uint  tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size2               [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.y;
    if (t >= p.n_tokens) return;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        idx_k_raw_cache[size_t(p.kv_start + t) * p.idx_dim + i] = k_raw_in[size_t(t) * p.idx_dim + i];
    }
    if (tid < 4u) {
        idx_pos_cache[size_t(p.kv_start + t) * 4u + tid] = pos4d[t * 4u + tid];
    }
}

// QSA Indexer: store k_raw, norm+IMRoPE q_idx, pool k_raw blocks of 4
kernel void qsa_idx_store_and_q_prep(
    const device float* k_raw_in [[buffer(0)]], // [idx_dim, T]
    const device float* q_in     [[buffer(1)]], // [idx_dim, n_idx_heads, T]
    const device float* q_norm_w [[buffer(2)]], // [idx_dim]
    const device int32_t* pos4d  [[buffer(3)]], // [4, T]
    device float* idx_k_raw_cache[[buffer(4)]], // [idx_dim, max_ctx]
    device int32_t* idx_pos_cache[[buffer(5)]], // [4, max_ctx]
    device float* q_out          [[buffer(6)]], // [idx_dim, n_idx_heads, T]
    constant QSAIdxParams& p     [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h (0..n_idx_heads), y=t
    uint  tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint h = tgid.x, t = tgid.y;
    if (t >= p.n_tokens) return;
    if (h == p.n_idx_heads) {
        // Copy k_raw and pos4d into cache
        for (uint i = tid; i < p.idx_dim; i += tg_size) {
            idx_k_raw_cache[size_t(p.kv_start + t) * p.idx_dim + i] = k_raw_in[size_t(t) * p.idx_dim + i];
        }
        if (tid < 4u) {
            idx_pos_cache[size_t(p.kv_start + t) * 4u + tid] = pos4d[t * 4u + tid];
        }
        return;
    }

    const device float* qr = q_in + (size_t(t) * p.n_idx_heads + h) * p.idx_dim;
    device float* qd = q_out + (size_t(t) * p.n_idx_heads + h) * p.idx_dim;
    threadgroup float buf[256];
    threadgroup float sbuf[8];

    float ss = 0.0f;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        float v = qr[i];
        buf[i] = v;
        ss = fma(v, v, ss);
    }
    float psum = simd_sum(ss);
    if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
        sbuf[0] = rsqrt(tot / float(p.idx_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        buf[i] = buf[i] * inv * q_norm_w[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t pt = pos4d[t * 4u + 0u];
    int32_t ph = pos4d[t * 4u + 1u];
    int32_t pw = pos4d[t * 4u + 2u];
    uint half_r = p.rope_dim >> 1;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        if (i < half_r) {
            float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
            float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            float ang = pos * freq;
            float c = cos(ang), s = sin(ang);
            float x0 = buf[i], x1 = buf[i + half_r];
            qd[i]          = x0 * c - x1 * s;
            qd[i + half_r] = x0 * s + x1 * c;
        } else if (i >= p.rope_dim) {
            qd[i] = buf[i];
        }
    }
}

kernel void qsa_idx_pool_blocks(
    const device float* idx_k_raw_cache [[buffer(0)]],
    const device int32_t* idx_pos_cache [[buffer(1)]],
    const device float* k_norm_w        [[buffer(2)]],
    device float* idx_k_pool_cache      [[buffer(3)]], // [idx_dim, max_pools]
    constant QSAIdxParams& p            [[buffer(4)]],
    uint  pool_idx                      [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  tg_size                       [[threads_per_threadgroup]])
{
    uint first_pool = p.kv_start / p.kpool;
    uint pid = first_pool + pool_idx;
    if (pid >= p.n_pool) return;
    uint cell0 = pid * p.kpool;
    if (cell0 + p.kpool > p.n_kv) return;

    threadgroup float buf[256];
    threadgroup float sbuf[8];
    float ss = 0.0f;
    float inv_k = 1.0f / float(p.kpool);
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        float avg = 0.0f;
        for (uint m = 0; m < p.kpool; ++m) {
            avg += idx_k_raw_cache[size_t(cell0 + m) * p.idx_dim + i];
        }
        avg *= inv_k;
        buf[i] = avg;
        ss = fma(avg, avg, ss);
    }
    float psum = simd_sum(ss);
    if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
        sbuf[0] = rsqrt(tot / float(p.idx_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        buf[i] = buf[i] * inv * k_norm_w[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t pt = idx_pos_cache[size_t(cell0) * 4u + 0u];
    int32_t ph = idx_pos_cache[size_t(cell0) * 4u + 1u];
    int32_t pw = idx_pos_cache[size_t(cell0) * 4u + 2u];
    device float* dst = idx_k_pool_cache + size_t(pid) * p.idx_dim;
    uint half_r = p.rope_dim >> 1;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        if (i < half_r) {
            float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
            float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            float ang = pos * freq;
            float c = cos(ang), s = sin(ang);
            float x0 = buf[i], x1 = buf[i + half_r];
            dst[i]          = x0 * c - x1 * s;
            dst[i + half_r] = x0 * s + x1 * c;
        } else if (i >= p.rope_dim) {
            dst[i] = buf[i];
        }
    }
}

kernel void qsa_idx_score_pools(
    const device float* q_idx            [[buffer(0)]], // [idx_dim, n_idx_heads, T]
    const device float* idx_k_pool_cache [[buffer(1)]], // [idx_dim, n_pool]
    device float* scores                 [[buffer(2)]], // [n_pool, T]
    constant QSAIdxParams& p             [[buffer(3)]],
    uint2 gid                            [[thread_position_in_grid]]) // x=pid, y=t
{
    uint pid = gid.x, t = gid.y;
    if (pid >= p.n_pool || t >= p.n_tokens) return;
    uint tok_kv = p.kv_start + t;
    uint block_end = (pid + 1u) * p.kpool - 1u;
    if (block_end > tok_kv) {
        scores[size_t(t) * p.n_pool + pid] = -INFINITY;
        return;
    }
    const device float* kp = idx_k_pool_cache + size_t(pid) * p.idx_dim;
    float sum = 0.0f;
    for (uint h = 0; h < p.n_idx_heads; ++h) {
        const device float* qp = q_idx + (size_t(t) * p.n_idx_heads + h) * p.idx_dim;
        float dot_qk = 0.0f;
        for (uint i = 0; i < p.idx_dim; i += 4u) {
            dot_qk += dot(*(const device float4*)(qp + i), *(const device float4*)(kp + i));
        }
        sum += max(dot_qk, 0.0f);
    }
    scores[size_t(t) * p.n_pool + pid] = sum * rsqrt(float(p.idx_dim));
}

// Per-token selection of top (top_k / kpool) pools + incomplete tail cells
kernel void qsa_idx_select_cells(
    const device float* scores [[buffer(0)]], // [n_pool, T]
    device int32_t* sel_cells  [[buffer(1)]], // [n_sel_max, T]
    device uint32_t* sel_cnt   [[buffer(2)]], // [T]
    constant QSAIdxParams& p   [[buffer(3)]],
    uint t                     [[thread_position_in_grid]])
{
    if (t >= p.n_tokens) return;
    uint tok_kv = p.kv_start + t;
    uint n_full_pools = (tok_kv + 1u) / p.kpool;
    uint tail_start   = n_full_pools * p.kpool;
    uint n_top_pools  = p.top_k / p.kpool;

    const device float* sc = scores + size_t(t) * p.n_pool;
    device int32_t* out = sel_cells + size_t(t) * p.n_sel_max;

    uint count = 0;
    if (n_full_pools <= n_top_pools) {
        for (uint c = 0; c <= tok_kv; ++c) {
            out[count++] = int32_t(c);
        }
        sel_cnt[t] = count;
        return;
    }

    // Min-heap of size n_top_pools (<= 512)
    float heap_v[512];
    int32_t heap_i[512];
    uint k_sel = min(n_top_pools, 512u);

    for (uint i = 0; i < k_sel; ++i) {
        heap_v[i] = sc[i];
        heap_i[i] = int32_t(i);
    }
    // Heapify min-heap
    for (int i = int(k_sel / 2u) - 1; i >= 0; --i) {
        uint cur = uint(i);
        while (true) {
            uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
            if (l < k_sel && heap_v[l] < heap_v[sm]) sm = l;
            if (r < k_sel && heap_v[r] < heap_v[sm]) sm = r;
            if (sm == cur) break;
            float tv = heap_v[cur]; heap_v[cur] = heap_v[sm]; heap_v[sm] = tv;
            int32_t ti = heap_i[cur]; heap_i[cur] = heap_i[sm]; heap_i[sm] = ti;
            cur = sm;
        }
    }
    for (uint pid = k_sel; pid < n_full_pools; ++pid) {
        float v = sc[pid];
        if (v > heap_v[0]) {
            heap_v[0] = v;
            heap_i[0] = int32_t(pid);
            uint cur = 0;
            while (true) {
                uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
                if (l < k_sel && heap_v[l] < heap_v[sm]) sm = l;
                if (r < k_sel && heap_v[r] < heap_v[sm]) sm = r;
                if (sm == cur) break;
                float tv = heap_v[cur]; heap_v[cur] = heap_v[sm]; heap_v[sm] = tv;
                int32_t ti = heap_i[cur]; heap_i[cur] = heap_i[sm]; heap_i[sm] = ti;
                cur = sm;
            }
        }
    }

    for (uint i = 0; i < k_sel; ++i) {
        int32_t c0 = heap_i[i] * int32_t(p.kpool);
        for (uint m = 0; m < p.kpool; ++m) {
            out[count++] = c0 + int32_t(m);
        }
    }
    for (uint c = tail_start; c <= tok_kv; ++c) {
        out[count++] = int32_t(c);
    }
    sel_cnt[t] = count;
}

// FlashAttention-style online-softmax GQA (dense causal or sparse sel_cells) + sigmoid(gate)
kernel void qsa_flash_attn_gate(
    const device float* q        [[buffer(0)]], // [head_dim, n_head, T]
    const device float* gate     [[buffer(1)]], // [head_dim, n_head, T]
    const device half* kv_k      [[buffer(2)]], // [head_dim, n_head_kv, max_ctx]
    const device half* kv_v      [[buffer(3)]], // [head_dim, n_head_kv, max_ctx]
    const device int32_t* sel    [[buffer(4)]], // [n_sel_max, T]
    const device uint32_t* sel_n [[buffer(5)]], // [T]
    device float* out            [[buffer(6)]], // [head_dim, n_head, T]
    constant QSAAttnParams& p    [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h, y=t
    uint  lane                   [[thread_index_in_threadgroup]]) // 32 threads (1 simdgroup), each handles head_dim/32 = 8 dims
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.n_head || t >= p.n_tokens) return;

    uint hd = p.head_dim; // 256 -> 8 elems per lane in 32-lane simdgroup
    uint hk = h / (p.n_head / p.n_head_kv);
    uint tok_kv = p.kv_start + t;
    uint n_attend = p.use_sparse ? sel_n[t] : (tok_kv + 1u);

    const device float* qp = q    + (size_t(t) * p.n_head + h) * hd;
    const device float* gp = gate + (size_t(t) * p.n_head + h) * hd;
    device float* op       = out  + (size_t(t) * p.n_head + h) * hd;

    float qv[8];
    float ov[8];
    uint d_per_lane = hd >> 5; // 8 for hd=256, 4 for hd=128
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        qv[i] = (d < hd) ? (qp[d] * p.kq_scale) : 0.0f;
        ov[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (hd == 256u) {
        float4 qv0 = float4(qv[0], qv[1], qv[2], qv[3]);
        float4 qv1 = float4(qv[4], qv[5], qv[6], qv[7]);
        float4 ov0 = float4(0.0f);
        float4 ov1 = float4(0.0f);
        uint l8 = lane * 8u;
        for (uint s = 0; s < n_attend; ++s) {
            uint c = p.use_sparse ? uint(sel[size_t(t) * p.n_sel_max + s]) : s;
            size_t kv_base = (size_t(c) * p.n_head_kv + hk) * 256u + l8;
            const device half4* kp4 = (const device half4*)(kv_k + kv_base);
            const device half4* vp4 = (const device half4*)(kv_v + kv_base);
            float partial = dot(qv0, float4(kp4[0])) + dot(qv1, float4(kp4[1]));
            float score = simd_sum(partial);
            float m_new = (s == 0u) ? score : max(m_max, score);
            float alpha = (s == 0u) ? 0.0f  : exp(m_max - m_new);
            float p_val = exp(score - m_new);
            l_sum = l_sum * alpha + p_val;
            ov0 = fma(float4(p_val), float4(vp4[0]), ov0 * alpha);
            ov1 = fma(float4(p_val), float4(vp4[1]), ov1 * alpha);
            m_max = m_new;
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float4 g0 = *(const device float4*)(gp + l8);
        float4 g1 = *(const device float4*)(gp + l8 + 4u);
        *(device float4*)(op + l8)      = (ov0 * inv_l) / (1.0f + exp(-g0));
        *(device float4*)(op + l8 + 4u) = (ov1 * inv_l) / (1.0f + exp(-g1));
        return;
    }

    for (uint s = 0; s < n_attend; ++s) {
        uint c = p.use_sparse ? uint(sel[size_t(t) * p.n_sel_max + s]) : s;
        const device half* kp = kv_k + (size_t(c) * p.n_head_kv + hk) * hd;
        const device half* vp = kv_v + (size_t(c) * p.n_head_kv + hk) * hd;

        float partial = 0.0f;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            partial = fma(qv[i], float(kp[d]), partial);
        }
        float score = simd_sum(partial);
        float m_new = (s == 0u) ? score : max(m_max, score);
        float alpha = (s == 0u) ? 0.0f  : exp(m_max - m_new);
        float p_val = exp(score - m_new);

        l_sum = l_sum * alpha + p_val;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            ov[i] = fma(p_val, float(vp[d]), ov[i] * alpha);
        }
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        if (d < hd) {
            float sg = 1.0f / (1.0f + exp(-gp[d]));
            op[d] = (ov[i] * inv_l) * sg;
        }
    }
}

// 4-simdgroup FlashDecoding for head_dim=256 and longer KV contexts
kernel void qsa_flash_attn_gate_hd256_4sg(
    const device float* q        [[buffer(0)]], // [256, n_head, T]
    const device float* gate     [[buffer(1)]], // [256, n_head, T]
    const device half* kv_k      [[buffer(2)]], // [256, n_head_kv, max_ctx]
    const device half* kv_v      [[buffer(3)]], // [256, n_head_kv, max_ctx]
    const device int32_t* sel    [[buffer(4)]], // [n_sel_max, T]
    const device uint32_t* sel_n [[buffer(5)]], // [T]
    device float* out            [[buffer(6)]], // [256, n_head, T]
    constant QSAAttnParams& p    [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h, y=t
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.n_head || t >= p.n_tokens) return;

    uint hk = h / (p.n_head / p.n_head_kv);
    uint tok_kv = p.kv_start + t;
    uint n_attend = p.use_sparse ? sel_n[t] : (tok_kv + 1u);
    uint l8 = lane * 8u;

    const device float* qp = q    + (size_t(t) * p.n_head + h) * 256u + l8;
    const device float* gp = gate + (size_t(t) * p.n_head + h) * 256u + l8;
    device float* op       = out  + (size_t(t) * p.n_head + h) * 256u + l8;

    float4 qv0 = *(const device float4*)qp * p.kq_scale;
    float4 qv1 = *(const device float4*)(qp + 4u) * p.kq_scale;
    float4 ov0 = float4(0.0f);
    float4 ov1 = float4(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint s = sgid; s < n_attend; s += 4u) {
        uint c = p.use_sparse ? uint(sel[size_t(t) * p.n_sel_max + s]) : s;
        size_t kv_base = (size_t(c) * p.n_head_kv + hk) * 256u + l8;
        const device half4* kp4 = (const device half4*)(kv_k + kv_base);
        const device half4* vp4 = (const device half4*)(kv_v + kv_base);
        float score = simd_sum(dot(qv0, float4(kp4[0])) + dot(qv1, float4(kp4[1])));
        float m_new = (l_sum == 0.0f) ? score : max(m_max, score);
        float alpha = (l_sum == 0.0f) ? 0.0f  : exp(m_max - m_new);
        float p_val = exp(score - m_new);
        l_sum = l_sum * alpha + p_val;
        ov0 = fma(float4(p_val), float4(vp4[0]), ov0 * alpha);
        ov1 = fma(float4(p_val), float4(vp4[1]), ov1 * alpha);
        m_max = m_new;
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float4 tg_o0[4][32];
    threadgroup float4 tg_o1[4][32];
    if (lane == 0) {
        tg_m[sgid] = m_max;
        tg_l[sgid] = l_sum;
    }
    tg_o0[sgid][lane] = ov0;
    tg_o1[sgid][lane] = ov1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float mg = -1e30f;
        for (uint s = 0; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) mg = max(mg, tg_m[s]);
        }
        float lg = 0.0f;
        float4 go0 = float4(0.0f);
        float4 go1 = float4(0.0f);
        for (uint s = 0; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float sc = exp(tg_m[s] - mg);
                lg += tg_l[s] * sc;
                go0 = fma(tg_o0[s][lane], float4(sc), go0);
                go1 = fma(tg_o1[s][lane], float4(sc), go1);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        float4 g0 = *(const device float4*)gp;
        float4 g1 = *(const device float4*)(gp + 4u);
        *(device float4*)op        = (go0 * inv_l) / (1.0f + exp(-g0));
        *(device float4*)(op + 4u) = (go1 * inv_l) / (1.0f + exp(-g1));
    }
}

// Tree verify: same online softmax as qsa_flash_attn_gate, but row r attends to
// the pre-block slots [0, kv_start) plus the in-block rows on its own ancestor
// path (itself included), visited in ascending row order. `parent` is int32 [T]
// (parent[0] = -1, parent[r] < r); row r owns kv slot kv_start + r. Dense mode
// walks the slots in positional order, so a chain-shaped tree reproduces the
// linear kernel bit-for-bit. Sparse mode keeps the selected pre-block cells
// (c < kv_start) in selection order and then appends the ancestors, replacing
// any selected in-block cell; run the indexer per row at the row's own position
// (anchor_pos + depth[r]).

// One online-softmax step of the head_dim=256 tree attention. The loop phase is
// preserved when the pre-block slots and the ancestors are walked separately, so
// the accumulation order (and the result) is unchanged.
inline void tree_attn_step_256(const device half* kv_k, const device half* kv_v,
                               uint cell, uint n_head_kv, uint hk, uint l8,
                               float4 qv0, float4 qv1,
                               thread float4& ov0, thread float4& ov1,
                               thread float& m_max, thread float& l_sum) {
    size_t kv_base = (size_t(cell) * n_head_kv + hk) * 256u + l8;
    const device half4* kp4 = (const device half4*)(kv_k + kv_base);
    const device half4* vp4 = (const device half4*)(kv_v + kv_base);
    float score = simd_sum(dot(qv0, float4(kp4[0])) + dot(qv1, float4(kp4[1])));
    float m_new = (l_sum == 0.0f) ? score : max(m_max, score);
    float alpha = (l_sum == 0.0f) ? 0.0f  : exp(m_max - m_new);
    float p_val = exp(score - m_new);
    l_sum = l_sum * alpha + p_val;
    ov0 = fma(float4(p_val), float4(vp4[0]), ov0 * alpha);
    ov1 = fma(float4(p_val), float4(vp4[1]), ov1 * alpha);
    m_max = m_new;
}

// A row's ancestors, ascending (root first, the row itself last), in threadgroup
// memory. Single simdgroup: lane 0 builds it.
inline void tree_ancestors(int32_t t, const device int32_t* parent,
                           threadgroup int32_t* tg_anc, threadgroup uint32_t* tg_n) {
    int32_t chain[16];
    uint32_t n = 0u;
    int32_t c = t;
    while (c >= 0 && n < 16u) { chain[n++] = c; c = parent[c]; }
    for (uint32_t i = 0; i < n; ++i) tg_anc[i] = chain[n - 1u - i];
    *tg_n = n;
}

kernel void qsa_flash_attn_gate_tree(
    const device float* q        [[buffer(0)]], // [head_dim, n_head, T]
    const device float* gate     [[buffer(1)]], // [head_dim, n_head, T]
    const device half* kv_k      [[buffer(2)]], // [head_dim, n_head_kv, max_ctx]
    const device half* kv_v      [[buffer(3)]], // [head_dim, n_head_kv, max_ctx]
    const device int32_t* sel    [[buffer(4)]], // [n_sel_max, T]
    const device uint32_t* sel_n [[buffer(5)]], // [T]
    device float* out            [[buffer(6)]], // [head_dim, n_head, T]
    const device int32_t* parent [[buffer(7)]], // [T]
    constant QSAAttnParams& p    [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h, y=t
    uint  lane                   [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.n_head || t >= p.n_tokens) return;

    threadgroup int32_t tg_anc[16];
    threadgroup uint32_t tg_n;
    if (lane == 0u) tree_ancestors(int32_t(t), parent, tg_anc, &tg_n);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hd = p.head_dim;
    uint hk = h / (p.n_head / p.n_head_kv);
    const uint n_anc = tg_n;
    const uint n_base = p.use_sparse ? sel_n[t] : p.kv_start;

    const device float* qp = q    + (size_t(t) * p.n_head + h) * hd;
    const device float* gp = gate + (size_t(t) * p.n_head + h) * hd;
    device float* op       = out  + (size_t(t) * p.n_head + h) * hd;

    float qv[8];
    float ov[8];
    uint d_per_lane = hd >> 5;
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        qv[i] = (d < hd) ? (qp[d] * p.kq_scale) : 0.0f;
        ov[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (hd == 256u) {
        float4 qv0 = float4(qv[0], qv[1], qv[2], qv[3]);
        float4 qv1 = float4(qv[4], qv[5], qv[6], qv[7]);
        float4 ov0 = float4(0.0f);
        float4 ov1 = float4(0.0f);
        uint l8 = lane * 8u;
        if (p.use_sparse) {
            for (uint s = 0; s < n_base; ++s) {
                int32_t cc = sel[size_t(t) * p.n_sel_max + s];
                if (cc >= int32_t(p.kv_start)) continue;
                tree_attn_step_256(kv_k, kv_v, uint(cc), p.n_head_kv, hk, l8, qv0, qv1,
                                   ov0, ov1, m_max, l_sum);
            }
        } else {
            for (uint s = 0; s < n_base; ++s) {
                tree_attn_step_256(kv_k, kv_v, s, p.n_head_kv, hk, l8, qv0, qv1,
                                   ov0, ov1, m_max, l_sum);
            }
        }
        for (uint j = 0; j < n_anc; ++j) {
            tree_attn_step_256(kv_k, kv_v, p.kv_start + uint(tg_anc[j]), p.n_head_kv, hk, l8,
                               qv0, qv1, ov0, ov1, m_max, l_sum);
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float4 g0 = *(const device float4*)(gp + l8);
        float4 g1 = *(const device float4*)(gp + l8 + 4u);
        *(device float4*)(op + l8)      = (ov0 * inv_l) / (1.0f + exp(-g0));
        *(device float4*)(op + l8 + 4u) = (ov1 * inv_l) / (1.0f + exp(-g1));
        return;
    }

    uint n_attend = n_base + n_anc;
    for (uint s = 0; s < n_attend; ++s) {
        uint c;
        if (s < n_base) {
            if (p.use_sparse) {
                int32_t cc = sel[size_t(t) * p.n_sel_max + s];
                if (cc >= int32_t(p.kv_start)) continue;
                c = uint(cc);
            } else {
                c = s;
            }
        } else {
            c = p.kv_start + uint(tg_anc[s - n_base]);
        }
        const device half* kp = kv_k + (size_t(c) * p.n_head_kv + hk) * hd;
        const device half* vp = kv_v + (size_t(c) * p.n_head_kv + hk) * hd;

        float partial = 0.0f;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            partial = fma(qv[i], float(kp[d]), partial);
        }
        float score = simd_sum(partial);
        float m_new = (l_sum == 0.0f) ? score : max(m_max, score);
        float alpha = (l_sum == 0.0f) ? 0.0f  : exp(m_max - m_new);
        float p_val = exp(score - m_new);

        l_sum = l_sum * alpha + p_val;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            ov[i] = fma(p_val, float(vp[d]), ov[i] * alpha);
        }
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        if (d < hd) {
            float sg = 1.0f / (1.0f + exp(-gp[d]));
            op[d] = (ov[i] * inv_l) * sg;
        }
    }
}

// 4-simdgroup tree variant of qsa_flash_attn_gate_tree (head_dim=256, long KV).
// The pre-block slots and the ancestors are walked as separate strided loops
// whose phases reproduce the single sequential walk, so splitting them does not
// change any simdgroup's accumulation.
kernel void qsa_flash_attn_gate_tree_hd256_4sg(
    const device float* q        [[buffer(0)]], // [256, n_head, T]
    const device float* gate     [[buffer(1)]], // [256, n_head, T]
    const device half* kv_k      [[buffer(2)]], // [256, n_head_kv, max_ctx]
    const device half* kv_v      [[buffer(3)]], // [256, n_head_kv, max_ctx]
    const device int32_t* sel    [[buffer(4)]], // [n_sel_max, T]
    const device uint32_t* sel_n [[buffer(5)]], // [T]
    device float* out            [[buffer(6)]], // [256, n_head, T]
    const device int32_t* parent [[buffer(7)]], // [T]
    constant QSAAttnParams& p    [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h, y=t
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.n_head || t >= p.n_tokens) return;

    threadgroup int32_t tg_anc[16];
    threadgroup uint32_t tg_n;
    if (sgid == 0u && lane == 0u) tree_ancestors(int32_t(t), parent, tg_anc, &tg_n);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hk = h / (p.n_head / p.n_head_kv);
    const uint n_anc = tg_n;
    const uint n_base = p.use_sparse ? sel_n[t] : p.kv_start;
    uint l8 = lane * 8u;

    const device float* qp = q    + (size_t(t) * p.n_head + h) * 256u + l8;
    const device float* gp = gate + (size_t(t) * p.n_head + h) * 256u + l8;
    device float* op       = out  + (size_t(t) * p.n_head + h) * 256u + l8;

    float4 qv0 = *(const device float4*)qp * p.kq_scale;
    float4 qv1 = *(const device float4*)(qp + 4u) * p.kq_scale;
    float4 ov0 = float4(0.0f);
    float4 ov1 = float4(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    // Virtual slot s is handled by simdgroup s & 3; the second loop keeps that
    // phase for the ancestors (s = n_base + j).
    if (p.use_sparse) {
        for (uint s = sgid; s < n_base; s += 4u) {
            int32_t cc = sel[size_t(t) * p.n_sel_max + s];
            if (cc >= int32_t(p.kv_start)) continue;
            tree_attn_step_256(kv_k, kv_v, uint(cc), p.n_head_kv, hk, l8, qv0, qv1,
                               ov0, ov1, m_max, l_sum);
        }
    } else {
        for (uint s = sgid; s < n_base; s += 4u) {
            tree_attn_step_256(kv_k, kv_v, s, p.n_head_kv, hk, l8, qv0, qv1,
                               ov0, ov1, m_max, l_sum);
        }
    }
    const uint j0 = (sgid + 4u - (n_base & 3u)) & 3u;
    for (uint j = j0; j < n_anc; j += 4u) {
        tree_attn_step_256(kv_k, kv_v, p.kv_start + uint(tg_anc[j]), p.n_head_kv, hk, l8,
                           qv0, qv1, ov0, ov1, m_max, l_sum);
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float4 tg_o0[4][32];
    threadgroup float4 tg_o1[4][32];
    if (lane == 0) {
        tg_m[sgid] = m_max;
        tg_l[sgid] = l_sum;
    }
    tg_o0[sgid][lane] = ov0;
    tg_o1[sgid][lane] = ov1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float mg = -1e30f;
        for (uint s = 0; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) mg = max(mg, tg_m[s]);
        }
        float lg = 0.0f;
        float4 go0 = float4(0.0f);
        float4 go1 = float4(0.0f);
        for (uint s = 0; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float sc = exp(tg_m[s] - mg);
                lg += tg_l[s] * sc;
                go0 = fma(tg_o0[s][lane], float4(sc), go0);
                go1 = fma(tg_o1[s][lane], float4(sc), go1);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        float4 g0 = *(const device float4*)gp;
        float4 g1 = *(const device float4*)(gp + 4u);
        *(device float4*)op        = (go0 * inv_l) / (1.0f + exp(-g0));
        *(device float4*)(op + 4u) = (go1 * inv_l) / (1.0f + exp(-g1));
    }
}

// ---------------- MoE Router Top-K Softmax (1 simdgroup per token) ----------------

kernel void moe_router_topk_softmax(
    const device float* logits   [[buffer(0)]], // [n_expert, T]
    device uint32_t* exp_ids     [[buffer(1)]], // [top_k, T]
    device float* exp_weights    [[buffer(2)]], // [top_k, T]
    constant RouterParams& p     [[buffer(3)]],
    uint  t                      [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    if (t >= p.n_tokens) return;
    const device float* lr = logits + size_t(t) * p.n_expert;

    uint n_chunks = min((p.n_expert + 31u) >> 5, 16u);
    float vals[16];
    float lmax = -INFINITY;
    for (uint c = 0; c < n_chunks; ++c) {
        uint e = c * 32u + lane;
        float v = (e < p.n_expert) ? lr[e] : -INFINITY;
        vals[c] = v;
        lmax = max(lmax, v);
    }
    float max_v = simd_max(lmax);

    float lsum = 0.0f;
    for (uint c = 0; c < n_chunks; ++c) {
        uint e = c * 32u + lane;
        float ev = (e < p.n_expert) ? exp(vals[c] - max_v) : 0.0f;
        vals[c] = ev;
        lsum += ev;
    }
    float inv_sum = 1.0f / simd_sum(lsum);
    for (uint c = 0; c < n_chunks; ++c) vals[c] *= inv_sum;

    float top_v[16];
    uint32_t top_i[16];
    for (uint k = 0; k < p.top_k; ++k) {
        float best_v = -1.0f;
        uint best_e = 0xFFFFFFFFu;
        for (uint c = 0; c < n_chunks; ++c) {
            uint e = c * 32u + lane;
            if (e < p.n_expert && vals[c] > best_v) {
                best_v = vals[c];
                best_e = e;
            }
        }
        float gmax = simd_max(best_v);
        uint cand_e = (best_v == gmax && best_v >= 0.0f) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);
        if (win_e < p.n_expert && (win_e & 31u) == lane) {
            vals[win_e >> 5] = -1.0f;
        }
        top_v[k] = gmax;
        top_i[k] = win_e;
    }

    float w_sum = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) w_sum += top_v[k];
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    if (lane < p.top_k) {
        exp_ids[size_t(t) * p.top_k + lane] = top_i[lane];
        exp_weights[size_t(t) * p.top_k + lane] = top_v[lane] * inv_w;
    }
}

kernel void moe_router_topk_softmax_grouped(
    const device float* logits   [[buffer(0)]], // [n_expert, n_tokens]
    device uint32_t* exp_ids     [[buffer(1)]], // [top_k, n_tokens]
    device float* exp_weights    [[buffer(2)]], // [top_k, n_tokens]
    device uint32_t* uniq_meta   [[buffer(3)]], // [0]=n_uniq; [4 + u*4 + {0=eid,1=mask,2=slots,3=0}]
    constant RouterParams& p     [[buffer(4)]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint t = sgid;
    threadgroup uint32_t tg_eids[64];
    if (t < p.n_tokens) {
        const device float* lr = logits + size_t(t) * p.n_expert;

        uint n_chunks = min((p.n_expert + 31u) >> 5, 16u);
        float vals[16];
        float lmax = -INFINITY;
        for (uint c = 0; c < n_chunks; ++c) {
            uint e = c * 32u + lane;
            float v = (e < p.n_expert) ? lr[e] : -INFINITY;
            vals[c] = v;
            lmax = max(lmax, v);
        }
        float max_v = simd_max(lmax);

        float lsum = 0.0f;
        for (uint c = 0; c < n_chunks; ++c) {
            uint e = c * 32u + lane;
            float ev = (e < p.n_expert) ? exp(vals[c] - max_v) : 0.0f;
            vals[c] = ev;
            lsum += ev;
        }
        float inv_sum = 1.0f / simd_sum(lsum);
        for (uint c = 0; c < n_chunks; ++c) vals[c] *= inv_sum;

        float top_v[16];
        uint32_t top_i[16];
        for (uint k = 0; k < p.top_k; ++k) {
            float best_v = -1.0f;
            uint best_e = 0xFFFFFFFFu;
            for (uint c = 0; c < n_chunks; ++c) {
                uint e = c * 32u + lane;
                if (e < p.n_expert && vals[c] > best_v) {
                    best_v = vals[c];
                    best_e = e;
                }
            }
            float gmax = simd_max(best_v);
            uint cand_e = (best_v == gmax && best_v >= 0.0f) ? best_e : 0xFFFFFFFFu;
            uint win_e = simd_min(cand_e);
            if (win_e < p.n_expert && (win_e & 31u) == lane) {
                vals[win_e >> 5] = -1.0f;
            }
            top_v[k] = gmax;
            top_i[k] = win_e;
        }

        float w_sum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) w_sum += top_v[k];
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        if (lane < p.top_k) {
            exp_ids[size_t(t) * p.top_k + lane] = top_i[lane];
            exp_weights[size_t(t) * p.top_k + lane] = top_v[lane] * inv_w;
            tg_eids[t * p.top_k + lane] = top_i[lane];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        threadgroup uint32_t u_eid[64];
        threadgroup uint32_t u_mask[64];
        threadgroup uint32_t u_slots[64];
        uint32_t n_uniq = 0u;
        for (uint ti = 0u; ti < p.n_tokens; ++ti) {
            for (uint k = 0u; k < p.top_k; ++k) {
                uint32_t eid = tg_eids[ti * p.top_k + k];
                uint32_t found = 0xFFFFFFFFu;
                for (uint u = 0u; u < n_uniq; ++u) {
                    if (u_eid[u] == eid) { found = u; break; }
                }
                if (found != 0xFFFFFFFFu) {
                    u_mask[found]  |= (1u << ti);
                    u_slots[found] |= (k << (8u * ti));
                } else {
                    u_eid[n_uniq]   = eid;
                    u_mask[n_uniq]  = (1u << ti);
                    u_slots[n_uniq] = (k << (8u * ti));
                    n_uniq++;
                }
            }
        }
        uniq_meta[0] = n_uniq;
        for (uint u = 0u; u < n_uniq; ++u) {
            uniq_meta[4u + u * 4u + 0u] = u_eid[u];
            uniq_meta[4u + u * 4u + 1u] = u_mask[u];
            uniq_meta[4u + u * 4u + 2u] = u_slots[u];
            uniq_meta[4u + u * 4u + 3u] = 0u;
        }
    }
}

// ---------------- Vision & General Ops ----------------

kernel void layernorm_f32(
    const device float* x   [[buffer(0)]],
    const device float* w   [[buffer(1)]],
    const device float* b   [[buffer(2)]],
    device float* dst       [[buffer(3)]],
    constant NormParams& p  [[buffer(4)]],
    uint  tgid              [[threadgroup_position_in_grid]],
    uint  tid               [[thread_index_in_threadgroup]],
    uint  tg_size           [[threads_per_threadgroup]])
{
    if (tgid >= p.n_rows) return;
    const device float* xr = x + size_t(tgid) * p.dim;
    device float* yr = dst + size_t(tgid) * p.dim;

    float sum = 0.0f, ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = xr[i];
        sum += v;
        ss = fma(v, v, ss);
    }
    threadgroup float s_sum[8], s_ss[8];
    float ps = simd_sum(sum), pss = simd_sum(ss);
    if ((tid & 31u) == 0) { s_sum[tid >> 5] = ps; s_ss[tid >> 5] = pss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot_s = 0.0f, tot_ss = 0.0f;
        for (uint u = 0; u < ((tg_size + 31u) >> 5); ++u) {
            tot_s += s_sum[u];
            tot_ss += s_ss[u];
        }
        float mean = tot_s / float(p.dim);
        float var  = max(tot_ss / float(p.dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_ss[0]  = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_ss[0];
    for (uint i = tid; i < p.dim; i += tg_size) {
        float bv = b ? b[i] : 0.0f;
        yr[i] = (xr[i] - mean) * inv * w[i] + bv;
    }
}

kernel void gelu_f32(
    device float* x          [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid >= count) return;
    float v = x[tid];
    // Standard tanh GELU approximation used by CLIP/Qwen-VL
    const float k0 = 0.7978845608f; // sqrt(2/pi)
    const float k1 = 0.044715f;
    float inner = clamp(k0 * (v + k1 * v * v * v), -10.0f, 10.0f);
    x[tid] = 0.5f * v * (1.0f + tanh(inner));
}

kernel void add_bias_f32(
    device float* x          [[buffer(0)]], // [dim, n_rows]
    const device float* b    [[buffer(1)]], // [dim]
    constant uint2& dims     [[buffer(2)]], // x=dim, y=n_rows
    uint2 gid                [[thread_position_in_grid]])
{
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    x[size_t(gid.y) * dims.x + gid.x] += b[gid.x];
}

struct VisionRopeParams {
    uint32_t d_head;
    uint32_t n_head;
    uint32_t n_pos;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
    uint32_t sec3;
    float freq_base;
};

// Vision 2D M-RoPE (indep_sects = true, pairs (i, i + d_head/2) for i in 0..d_head/2)
kernel void vision_rope_2d_f32(
    const device float* qkv      [[buffer(0)]], // [3 * n_head * d_head, n_pos]
    const device int32_t* pos4d  [[buffer(1)]], // [4, n_pos]
    device float* q_out          [[buffer(2)]], // [d_head, n_head, n_pos]
    device float* k_out          [[buffer(3)]], // [d_head, n_head, n_pos]
    device float* v_out          [[buffer(4)]], // [d_head, n_head, n_pos]
    constant VisionRopeParams& p [[buffer(5)]],
    uint3 gid                    [[thread_position_in_grid]]) // x=i (0..d_head/2-1), y=h, z=t
{
    uint half_d = p.d_head >> 1;
    uint i = gid.x, h = gid.y, t = gid.z;
    if (i >= half_d || h >= p.n_head || t >= p.n_pos) return;
    uint embd = p.n_head * p.d_head;

    const device float* base = qkv + size_t(t) * (3u * embd);
    float q0 = base[0u * embd + h * p.d_head + i];
    float q1 = base[0u * embd + h * p.d_head + i + half_d];
    float k0 = base[1u * embd + h * p.d_head + i];
    float k1 = base[1u * embd + h * p.d_head + i + half_d];
    float v0 = base[2u * embd + h * p.d_head + i];
    float v1 = base[2u * embd + h * p.d_head + i + half_d];

    uint local_i = (i < p.sec0) ? i : (i - p.sec0);
    float pos = (i < p.sec0) ? float(pos4d[t * 4u + 0u]) : float(pos4d[t * 4u + 1u]);
    float freq = pow(p.freq_base, -2.0f * float(local_i) / float(half_d));
    float ang = pos * freq;
    float c = cos(ang), s = sin(ang);

    size_t dst_off = (size_t(t) * p.n_head + h) * p.d_head;
    q_out[dst_off + i]          = q0 * c - q1 * s;
    q_out[dst_off + i + half_d] = q0 * s + q1 * c;
    k_out[dst_off + i]          = k0 * c - k1 * s;
    k_out[dst_off + i + half_d] = k0 * s + k1 * c;
    v_out[dst_off + i]          = v0;
    v_out[dst_off + i + half_d] = v1;
}

kernel void vision_attn_f32(
    const device float* q [[buffer(0)]], // [d_head, n_head, n_pos]
    const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    device float* out     [[buffer(3)]],
    constant uint4& p     [[buffer(4)]], // x=d_head, y=n_head, z=n_pos, w=bitcast(scale)
    uint2 tgid            [[threadgroup_position_in_grid]], // x=h, y=t
    uint  lane            [[thread_index_in_threadgroup]]) // 32 threads
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.y || t >= p.z) return;
    uint hd = p.x;
    float scale = as_type<float>(p.w);

    const device float* qp = q + (size_t(t) * p.y + h) * hd;
    device float* op       = out + (size_t(t) * p.y + h) * hd;

    uint d_per_lane = (hd + 31u) >> 5;
    float qv[4], ov[4];
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        qv[i] = (d < hd) ? (qp[d] * scale) : 0.0f;
        ov[i] = 0.0f;
    }

    float m_max = -1e30f, l_sum = 0.0f;
    for (uint s = 0; s < p.z; ++s) {
        const device float* kp = k + (size_t(s) * p.y + h) * hd;
        const device float* vp = v + (size_t(s) * p.y + h) * hd;
        float partial = 0.0f;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            if (d < hd) partial = fma(qv[i], kp[d], partial);
        }
        float score = simd_sum(partial);
        float m_new = (s == 0u) ? score : max(m_max, score);
        float alpha = (s == 0u) ? 0.0f  : exp(m_max - m_new);
        float pv    = exp(score - m_new);
        l_sum = l_sum * alpha + pv;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            if (d < hd) ov[i] = fma(pv, vp[d], ov[i] * alpha);
        }
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        if (d < hd) op[d] = ov[i] * inv_l;
    }
}

// ---------------- 2-Stage GPU Argmax ----------------

kernel void argmax_stage1_f32(
    const device float* logits    [[buffer(0)]], // [vocab_size, n_rows]
    device float* partial_v       [[buffer(1)]], // [256, n_rows]
    device uint32_t* partial_i    [[buffer(2)]], // [256, n_rows]
    constant uint2& p             [[buffer(3)]], // x=vocab_size, y=n_rows
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]])
{
    uint b = tgid.x, row = tgid.y;
    if (row >= p.y) return;
    const device float* lr = logits + size_t(row) * p.x;
    const uint stride = 256u * 256u;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint idx = b * 256u + tid; idx < p.x; idx += stride) {
        float v = lr[idx];
        if (v > best_v) {
            best_v = v;
            best_i = idx;
        }
    }
    float s_max = simd_max(best_v);
    uint32_t s_idx = simd_min((best_v == s_max && best_i != 0xFFFFFFFFu) ? best_i : 0xFFFFFFFFu);
    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    if ((tid & 31u) == 0u) {
        sg_v[tid >> 5] = s_max;
        sg_i[tid >> 5] = s_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? sg_v[tid] : -INFINITY;
        uint32_t i = (tid < 8u) ? sg_i[tid] : 0xFFFFFFFFu;
        float gmax = simd_max(v);
        uint32_t gidx = simd_min((v == gmax && i != 0xFFFFFFFFu) ? i : 0xFFFFFFFFu);
        if (tid == 0u) {
            partial_v[size_t(row) * 256u + b] = gmax;
            partial_i[size_t(row) * 256u + b] = gidx;
        }
    }
}

kernel void argmax_stage2_f32(
    const device float* partial_v    [[buffer(0)]],
    const device uint32_t* partial_i [[buffer(1)]],
    device int32_t* out_ids          [[buffer(2)]],
    constant uint32_t& n_rows        [[buffer(3)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    if (row >= n_rows) return;
    float best_v = partial_v[size_t(row) * 256u + tid];
    uint32_t best_i = partial_i[size_t(row) * 256u + tid];
    float s_max = simd_max(best_v);
    uint32_t s_idx = simd_min((best_v == s_max && best_i != 0xFFFFFFFFu) ? best_i : 0xFFFFFFFFu);
    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    if ((tid & 31u) == 0u) {
        sg_v[tid >> 5] = s_max;
        sg_i[tid >> 5] = s_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? sg_v[tid] : -INFINITY;
        uint32_t i = (tid < 8u) ? sg_i[tid] : 0xFFFFFFFFu;
        float gmax = simd_max(v);
        uint32_t gidx = simd_min((v == gmax && i != 0xFFFFFFFFu) ? i : 0xFFFFFFFFu);
        if (tid == 0u) {
            out_ids[row] = int32_t(gidx == 0xFFFFFFFFu ? 0u : gidx);
        }
    }
}

// ---------------- Large-T expert grouping for prefill MoE ----------------
// Builds the expert -> (token, slot) incidence list used by the expert-major
// MoE kernels. Single threadgroup, counting sort over n_tokens * top_k entries.

kernel void moe_build_expert_groups(
    const device uint32_t* exp_ids [[buffer(0)]],
    device uint32_t* meta          [[buffer(1)]],
    constant RouterParams& p       [[buffer(2)]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  tg_size                  [[threads_per_threadgroup]])
{
    constexpr uint32_t MAXE = 512u;
    threadgroup atomic_uint counts[MAXE];
    threadgroup atomic_uint cursor[MAXE];
    threadgroup uint32_t emap[MAXE];
    if (p.n_expert > MAXE) return;

    for (uint i = tid; i < MAXE; i += tg_size) {
        atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&cursor[i], 0u, memory_order_relaxed);
        emap[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_entries = p.n_tokens * p.top_k;
    for (uint i = tid; i < n_entries; i += tg_size) {
        uint eid = exp_ids[i];
        if (eid < p.n_expert) {
            atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint entry_base = 4u + 4u * p.n_expert;
    if (tid == 0u) {
        uint n_uniq = 0u;
        uint off = 0u;
        for (uint e = 0u; e < p.n_expert; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c == 0u) continue;
            meta[4u + n_uniq * 4u + 0u] = e;
            meta[4u + n_uniq * 4u + 1u] = c;
            meta[4u + n_uniq * 4u + 2u] = off;
            meta[4u + n_uniq * 4u + 3u] = 0u;
            emap[e] = n_uniq;
            atomic_store_explicit(&cursor[n_uniq], off, memory_order_relaxed);
            off += c;
            n_uniq++;
        }
        meta[0] = n_uniq;
        meta[1] = n_entries;
        meta[2] = entry_base;
        meta[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_entries; i += tg_size) {
        uint eid = exp_ids[i];
        uint u = emap[eid];
        uint pos = atomic_fetch_add_explicit(&cursor[u], 1u, memory_order_relaxed);
        uint tok = i / p.top_k;
        uint slot = i - tok * p.top_k;
        meta[entry_base + pos] = (tok << 8) | slot;
    }
}

kernel void moe_slots_reduce(
    const device float* slots      [[buffer(0)]],
    const device float* wts        [[buffer(1)]],
    device float* Y                [[buffer(2)]],
    constant RouterParams& p       [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]])
{
    uint row = tgid.y;
    uint col = tgid.x * 32u + tid;
    if (row >= p.n_tokens || col >= p.n_expert) return;
    float s = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        s = fma(wts[row * p.top_k + k], slots[(row * p.top_k + k) * size_t(p.n_expert) + col], s);
    }
    Y[size_t(row) * p.n_expert + col] = s;
}

// Parallel top-k pool selection for the sparse QSA indexer.
// One threadgroup per token: bitonic-sorts the pool scores in threadgroup memory,
// marks the best k_sel pools, and emits their expanded token indices in ascending
// order (better KV locality for the flash-attention pass). The old single-thread
// heap scan cost ~0.84 ms per layer at ctx=4096 and dominated long-context decode.
// Host precondition: n_pool <= 2048 and top_k/kpool <= 512.
kernel void qsa_idx_select_cells_par(
    const device float* scores [[buffer(0)]], // [n_pool, T]
    device int32_t* sel_cells  [[buffer(1)]], // [n_sel_max, T]
    device uint32_t* sel_cnt   [[buffer(2)]], // [T]
    constant QSAIdxParams& p   [[buffer(3)]],
    uint t                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    if (t >= p.n_tokens) return;
    constexpr uint N = 2048u;
    constexpr uint TG = 256u;
    threadgroup float sv[N];
    threadgroup int si[N];
    threadgroup uint8_t flags[N];
    threadgroup uint sh_sum[TG];
    threadgroup uint sh_total;

    uint tok_kv = p.kv_start + t;
    uint n_full_pools = (tok_kv + 1u) / p.kpool;
    uint tail_start   = n_full_pools * p.kpool;
    uint n_top_pools  = p.top_k / p.kpool;
    uint k_sel        = min(n_top_pools, 512u);
    const device float* sc = scores + size_t(t) * p.n_pool;
    device int32_t* out = sel_cells + size_t(t) * p.n_sel_max;

    // Degenerate dense case: all pools fit; keep the cheap copy path.
    if (n_full_pools <= n_top_pools) {
        for (uint c = tid; c <= tok_kv; c += TG) out[c] = int32_t(c);
        if (tid == 0) sel_cnt[t] = tok_kv + 1u;
        return;
    }

    for (uint i = tid; i < N; i += TG) {
        sv[i] = (i < p.n_pool) ? sc[i] : -INFINITY;
        si[i] = int(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort, overall descending (ties keep arbitrary order; scores are floats).
    for (uint k = 2u; k <= N; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < (N >> 1u); i += TG) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    bool up = ((i & k) != 0u);
                    float a = sv[i], b = sv[ixj];
                    bool sw = up ? (a > b) : (a < b);
                    if (sw) {
                        sv[i] = b; sv[ixj] = a;
                        int ti = si[i]; si[i] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < N; i += TG) flags[i] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < k_sel) flags[uint(si[tid])] = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint CH = N / TG; // 8
    uint base = tid * CH;
    uint cnt = 0u;
    for (uint i = 0; i < CH; ++i) cnt += uint(flags[base + i]);
    sh_sum[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < TG; ++i) {
            uint c = sh_sum[i];
            sh_sum[i] = acc;
            acc += c;
        }
        sh_total = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = sh_sum[tid];
    for (uint i = 0; i < CH; ++i) {
        if (flags[base + i]) {
            int32_t c0 = int32_t(base + i) * int32_t(p.kpool);
            uint dst = pos * p.kpool;
            for (uint m = 0; m < p.kpool; ++m) out[dst + m] = c0 + int32_t(m);
            ++pos;
        }
    }
    if (tid == 0u) {
        uint count = sh_total * p.kpool;
        for (uint c = tail_start; c <= tok_kv; ++c) out[count++] = int32_t(c);
        sel_cnt[t] = count;
    }
}

// ================= Batched-decode (multi-slot) variants =================
// One launch covers T independent sequences. Token t belongs to slot
// slot_ids[t] and is appended at absolute position kv_starts[t]; per-slot
// state buffers use a uniform element stride so no pointer table is needed.

kernel void ple_dilated_conv1d_silu_add_slots(
    const device float* normalized [[buffer(0)]], // [hc_dim, T]
    const device float* gated      [[buffer(1)]], // [hc_dim, T]
    const device uint8_t* w_bytes  [[buffer(2)]], // [kern, hc_dim]
    device float* conv_hist        [[buffer(3)]], // [n_slots, hist_len, hc_dim] base
    device float* hidden           [[buffer(4)]], // [hc_dim, T] (in/out)
    const device int32_t* slot_ids [[buffer(5)]],
    constant PLEParams& p          [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]], // x=ch block, y=t
    uint  tid                      [[thread_index_in_threadgroup]])
{
    uint hc_dim = p.n_embd * p.hc;
    uint t = tgid.y;
    uint ch = tgid.x * 64u + tid;
    if (ch >= hc_dim || t >= p.n_tokens) return;
    uint slot = uint(slot_ids[t]);
    device float* hrow = conv_hist + size_t(slot) * p.hist_slot_stride + size_t(ch) * p.hist_len;

    float w[8];
    if (p.w_is_bf16) {
        const device uint16_t* wb = (const device uint16_t*)w_bytes + size_t(ch) * p.kern;
        for (uint k = 0; k < p.kern; ++k) w[k] = bf16_bits_to_f32(wb[k]);
    } else {
        const device float* wf = (const device float*)w_bytes + size_t(ch) * p.kern;
        for (uint k = 0; k < p.kern; ++k) w[k] = wf[k];
    }

    float acc = 0.0f;
    for (uint k = 0; k < p.kern; ++k) {
        int offset = -int((p.kern - 1u - k) * p.dil);
        float xv = (offset < 0) ? hrow[int(p.hist_len) + offset]
                                : normalized[size_t(t) * hc_dim + ch];
        acc = fma(w[k], xv, acc);
    }
    float conv_out = acc / (1.0f + exp(-acc));
    size_t idx = size_t(t) * hc_dim + ch;
    hidden[idx] += gated[idx] + conv_out;

    // Append this token's value to the per-channel history.
    for (uint i = 0; i + 1u < p.hist_len; ++i) hrow[i] = hrow[i + 1u];
    hrow[p.hist_len - 1u] = normalized[size_t(t) * hc_dim + ch];
}

// Same math as gdn_conv1d_silu_l2norm_fused, one (head, token) per threadgroup.
kernel void gdn_conv1d_silu_l2norm_fused_slots(
    const device float* qkv_in     [[buffer(0)]], // [qkv_stride, T]
    const device float* conv_w     [[buffer(1)]], // [d_conv, conv_dim]
    device float* conv_state       [[buffer(2)]], // [n_slots, d_conv-1, conv_dim] base
    device float* q_out            [[buffer(3)]], // [head_k_dim, num_k_heads, T]
    device float* k_out            [[buffer(4)]],
    device float* v_out            [[buffer(5)]],
    const device int32_t* slot_ids [[buffer(6)]],
    constant GDNConvParams& p      [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]], // x=head, y=t
    uint  tid                      [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, t = tgid.y;
    uint hd = p.head_k_dim;
    uint ch = h * hd + tid;
    if (ch >= p.conv_dim || tid >= hd || t >= p.n_tokens) return;

    uint slot = uint(slot_ids[t]);
    uint state_cols = p.d_conv - 1u;
    device float* srow = conv_state + size_t(slot) * p.state_slot_stride
                                   + size_t(ch) * state_cols;
    const device float* wrow = conv_w + size_t(ch) * p.d_conv;
    bool is_qk = (h < 2u * p.num_k_heads);
    threadgroup float sbuf[8];

    if (p.d_conv == 4u) {
        float w0 = wrow[0], w1 = wrow[1], w2 = wrow[2], w3 = wrow[3];
        float s0 = srow[0], s1 = srow[1], s2 = srow[2];
        float x3 = qkv_in[size_t(t) * p.qkv_stride + ch];
        float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x3)));
        float val = acc / (1.0f + exp(-acc));
        if (is_qk) {
            float psum = simd_sum(val * val);
            if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            uint nsg = (hd + 31u) >> 5;
            for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
            val *= (1.0f / max(sqrt(tot), p.eps));
        }
        if (ch < p.key_dim) {
            q_out[size_t(t) * p.key_dim + ch] = val;
        } else if (ch < 2u * p.key_dim) {
            k_out[size_t(t) * p.key_dim + (ch - p.key_dim)] = val;
        } else {
            v_out[size_t(t) * p.value_dim + (ch - 2u * p.key_dim)] = val;
        }
        srow[0] = s1; srow[1] = s2; srow[2] = x3;
        return;
    }

    float w[8];
    for (uint k = 0; k < p.d_conv; ++k) w[k] = wrow[k];
    float acc = 0.0f;
    for (uint k = 0; k < p.d_conv; ++k) {
        int pos = -int(p.d_conv - 1u - k);
        float xv = (pos < 0) ? srow[int(state_cols) + pos]
                             : qkv_in[size_t(t) * p.qkv_stride + ch];
        acc = fma(w[k], xv, acc);
    }
    float val = acc / (1.0f + exp(-acc));
    if (is_qk) {
        float psum = simd_sum(val * val);
        if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        uint nsg = (hd + 31u) >> 5;
        for (uint s = 0; s < nsg; ++s) tot += sbuf[s];
        val *= (1.0f / max(sqrt(tot), p.eps));
    }
    if (ch < p.key_dim) {
        q_out[size_t(t) * p.key_dim + ch] = val;
    } else if (ch < 2u * p.key_dim) {
        k_out[size_t(t) * p.key_dim + (ch - p.key_dim)] = val;
    } else {
        v_out[size_t(t) * p.value_dim + (ch - 2u * p.key_dim)] = val;
    }
    for (uint i = 0; i + 1u < state_cols; ++i) srow[i] = srow[i + 1u];
    srow[state_cols - 1u] = qkv_in[size_t(t) * p.qkv_stride + ch];
}

// Same math as gdn_recurrent_step_fused, one (v_head, token) per threadgroup.
kernel void gdn_recurrent_step_fused_slots(
    const device float* q        [[buffer(0)]], // [S_v, H_k, T]
    const device float* k        [[buffer(1)]],
    const device float* v        [[buffer(2)]],
    const device float* ba       [[buffer(3)]], // [2 * H_v, T]
    const device float* dt_bias  [[buffer(4)]],
    const device float* ssm_a    [[buffer(5)]],
    const device float* ssm_norm [[buffer(6)]],
    const device float* z        [[buffer(7)]],
    device float* state          [[buffer(8)]], // [n_slots, S_v, S_v, H_v] base
    device float* out_norm       [[buffer(9)]], // [S_v, H_v, T]
    const device int32_t* slot_ids [[buffer(10)]],
    constant GDNFusedStepParams& p [[buffer(11)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=hv, y=t
    uint  tid                    [[thread_index_in_threadgroup]])
{
    uint hv = tgid.x, t = tgid.y;
    uint j   = tid >> 2;
    uint sub = tid & 3u;
    if (hv >= p.H_v || j >= p.S_v || t >= p.n_tokens) return;

    uint slot = uint(slot_ids[t]);
    uint hk = hv % p.H_k;
    device float* s_row = state + size_t(slot) * p.state_slot_stride
                                + (size_t(hv) * p.S_v + j) * p.S_v;

    threadgroup float4 tg_k4[64];
    threadgroup float4 tg_q4[64];
    threadgroup float tg_out[256];
    threadgroup float tg_sbuf[8];

    float dt_b = dt_bias[hv];
    float sa_v = ssm_a[hv];

    if (p.S_v == 128u) {
        float4 s0 = *(const device float4*)(s_row + (0u  + sub) * 4u);
        float4 s1 = *(const device float4*)(s_row + (4u  + sub) * 4u);
        float4 s2 = *(const device float4*)(s_row + (8u  + sub) * 4u);
        float4 s3 = *(const device float4*)(s_row + (12u + sub) * 4u);
        float4 s4 = *(const device float4*)(s_row + (16u + sub) * 4u);
        float4 s5 = *(const device float4*)(s_row + (20u + sub) * 4u);
        float4 s6 = *(const device float4*)(s_row + (24u + sub) * 4u);
        float4 s7 = *(const device float4*)(s_row + (28u + sub) * 4u);

        const device float* qt = q + (size_t(t) * p.H_k + hk) * 128u;
        const device float* kt = k + (size_t(t) * p.H_k + hk) * 128u;
        const device float* vt = v + (size_t(t) * p.H_v + hv) * 128u;

        if (tid < 32u) {
            tg_k4[tid] = ((const device float4*)kt)[tid];
            tg_q4[tid] = ((const device float4*)qt)[tid] * p.scale;
        }
        float v_j   = vt[j];
        float b_raw = ba[size_t(t) * (2u * p.H_v) + hv];
        float a_raw = ba[size_t(t) * (2u * p.H_v) + p.H_v + hv];
        float b_val = 1.0f / (1.0f + exp(-b_raw));
        float ab    = a_raw + dt_b;
        float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        float decay = exp(sp * sa_v);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;
        float4 k0 = tg_k4[0u  + sub], k1 = tg_k4[4u  + sub], k2 = tg_k4[8u  + sub], k3 = tg_k4[12u + sub];
        float4 k4 = tg_k4[16u + sub], k5 = tg_k4[20u + sub], k6 = tg_k4[24u + sub], k7 = tg_k4[28u + sub];
        float dot_sk = (dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3))
                     + (dot(s4, k4) + dot(s5, k5) + dot(s6, k6) + dot(s7, k7));
        dot_sk += simd_shuffle_xor(dot_sk, 1);
        dot_sk += simd_shuffle_xor(dot_sk, 2);

        float delta_j = (v_j - dot_sk) * b_val;
        float4 dv = float4(delta_j);
        s0 = fma(k0, dv, s0); s1 = fma(k1, dv, s1); s2 = fma(k2, dv, s2); s3 = fma(k3, dv, s3);
        s4 = fma(k4, dv, s4); s5 = fma(k5, dv, s5); s6 = fma(k6, dv, s6); s7 = fma(k7, dv, s7);

        float out_j = (dot(s0, tg_q4[0u  + sub]) + dot(s1, tg_q4[4u  + sub]) +
                       dot(s2, tg_q4[8u  + sub]) + dot(s3, tg_q4[12u + sub]))
                    + (dot(s4, tg_q4[16u + sub]) + dot(s5, tg_q4[20u + sub]) +
                       dot(s6, tg_q4[24u + sub]) + dot(s7, tg_q4[28u + sub]));
        out_j += simd_shuffle_xor(out_j, 1);
        out_j += simd_shuffle_xor(out_j, 2);

        if (sub == 0) tg_out[j] = out_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_x = (tid < 128u) ? tg_out[tid] : 0.0f;
        float psum = simd_sum(my_x * my_x);
        if (tid < 128u && (tid & 31u) == 0) tg_sbuf[tid >> 5] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            float tot = tg_sbuf[0] + tg_sbuf[1] + tg_sbuf[2] + tg_sbuf[3];
            size_t out_off = (size_t(t) * p.H_v + hv) * 128u + tid;
            size_t z_off   = size_t(t) * p.z_stride + p.z_offset + size_t(hv) * 128u + tid;
            float inv = rsqrt(tot / 128.0f + p.eps);
            float normed = my_x * inv * ssm_norm[tid];
            float sg = 1.0f / (1.0f + exp(-z[z_off]));
            out_norm[out_off] = normed * sg;
        }

        *(device float4*)(s_row + (0u  + sub) * 4u) = s0;
        *(device float4*)(s_row + (4u  + sub) * 4u) = s1;
        *(device float4*)(s_row + (8u  + sub) * 4u) = s2;
        *(device float4*)(s_row + (12u + sub) * 4u) = s3;
        *(device float4*)(s_row + (16u + sub) * 4u) = s4;
        *(device float4*)(s_row + (20u + sub) * 4u) = s5;
        *(device float4*)(s_row + (24u + sub) * 4u) = s6;
        *(device float4*)(s_row + (28u + sub) * 4u) = s7;
        return;
    }

    uint n4 = p.S_v >> 4;
    uint n_vec4 = p.S_v >> 2;
    float4 sr[8];
    for (uint u = 0; u < n4; ++u) {
        uint col = (u * 4u + sub) * 4u;
        sr[u] = *(const device float4*)(s_row + col);
    }

    const device float* qt = q + (size_t(t) * p.H_k + hk) * p.S_v;
    const device float* kt = k + (size_t(t) * p.H_k + hk) * p.S_v;
    const device float* vt = v + (size_t(t) * p.H_v + hv) * p.S_v;

    if (tid < n_vec4) {
        tg_k4[tid] = ((const device float4*)kt)[tid];
        tg_q4[tid] = ((const device float4*)qt)[tid] * p.scale;
    }
    float v_j   = vt[j];
    float b_raw = ba[size_t(t) * (2u * p.H_v) + hv];
    float a_raw = ba[size_t(t) * (2u * p.H_v) + p.H_v + hv];
    float b_val = 1.0f / (1.0f + exp(-b_raw));
    float ab    = a_raw + dt_b;
    float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
    float decay = exp(sp * sa_v);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot_sk = 0.0f;
    for (uint u = 0; u < n4; ++u) {
        float4 kv = tg_k4[u * 4u + sub];
        sr[u] *= decay;
        dot_sk += dot(sr[u], kv);
    }
    dot_sk += simd_shuffle_xor(dot_sk, 1);
    dot_sk += simd_shuffle_xor(dot_sk, 2);

    float delta_j = (v_j - dot_sk) * b_val;
    float out_j = 0.0f;
    for (uint u = 0; u < n4; ++u) {
        uint idx4 = u * 4u + sub;
        float4 kv = tg_k4[idx4];
        float4 qv = tg_q4[idx4];
        sr[u] = fma(kv, float4(delta_j), sr[u]);
        out_j += dot(sr[u], qv);
    }
    out_j += simd_shuffle_xor(out_j, 1);
    out_j += simd_shuffle_xor(out_j, 2);

    if (sub == 0) tg_out[j] = out_j;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_x = (tid < p.S_v) ? tg_out[tid] : 0.0f;
    float psum = simd_sum(my_x * my_x);
    if (tid < p.S_v && (tid & 31u) == 0) tg_sbuf[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.S_v) {
        float tot = 0.0f;
        uint nsg = (p.S_v + 31u) >> 5;
        for (uint s = 0; s < nsg; ++s) tot += tg_sbuf[s];
        size_t out_off = (size_t(t) * p.H_v + hv) * p.S_v + tid;
        size_t z_off   = size_t(t) * p.z_stride + p.z_offset + size_t(hv) * p.S_v + tid;
        float inv = rsqrt(tot / float(p.S_v) + p.eps);
        float normed = my_x * inv * ssm_norm[tid];
        float sg = 1.0f / (1.0f + exp(-z[z_off]));
        out_norm[out_off] = normed * sg;
    }

    for (uint u = 0; u < n4; ++u) {
        uint col = (u * 4u + sub) * 4u;
        *(device float4*)(s_row + col) = sr[u];
    }
}

// Same math as qsa_prepare_qkv_rope, one (head, token) per threadgroup.
kernel void qsa_prepare_qkv_rope_slots(
    const device float* q_full   [[buffer(0)]],
    const device float* k_raw    [[buffer(1)]],
    const device float* v_raw    [[buffer(2)]],
    const device float* q_norm_w [[buffer(3)]],
    const device float* k_norm_w [[buffer(4)]],
    const device int32_t* pos4d  [[buffer(5)]],
    device float* q_out          [[buffer(6)]],
    device float* gate_out       [[buffer(7)]],
    device half* kv_k_cache      [[buffer(8)]], // [n_slots, head_dim, n_head_kv, max_ctx] base
    device half* kv_v_cache      [[buffer(9)]],
    const device int32_t* slot_ids   [[buffer(10)]],
    const device int32_t* kv_starts  [[buffer(11)]],
    constant QSARopeKVParams& p  [[buffer(12)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=head, y=t
    uint  tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint h_all = tgid.x, t = tgid.y;
    if (t >= p.n_tokens) return;
    uint hd = p.n_embd_head;
    uint slot = uint(slot_ids[t]);
    uint kv0 = uint(kv_starts[t]);

    int32_t pt = pos4d[t * 4u + 0u];
    int32_t ph = pos4d[t * 4u + 1u];
    int32_t pw = pos4d[t * 4u + 2u];

    threadgroup float buf[512];
    threadgroup float sbuf[8];

    if (h_all < p.n_head) {
        uint h = h_all;
        const device float* q_src = q_full + (size_t(t) * p.n_head + h) * (2u * hd);
        const device float* g_src = q_src + hd;
        device float* q_dst = q_out    + (size_t(t) * p.n_head + h) * hd;
        device float* g_dst = gate_out + (size_t(t) * p.n_head + h) * hd;

        float ss = 0.0f;
        for (uint i = tid; i < hd; i += tg_size) {
            float v = q_src[i];
            buf[i] = v;
            ss = fma(v, v, ss);
            g_dst[i] = g_src[i];
        }
        float psum = simd_sum(ss);
        if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
            sbuf[0] = rsqrt(tot / float(hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        for (uint i = tid; i < hd; i += tg_size) {
            buf[i] = buf[i] * inv * q_norm_w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_r = p.rope_dim >> 1;
        for (uint i = tid; i < hd; i += tg_size) {
            if (i < half_r) {
                float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
                float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
                float ang = pos * freq;
                float c = cos(ang), s = sin(ang);
                float x0 = buf[i], x1 = buf[i + half_r];
                q_dst[i]          = x0 * c - x1 * s;
                q_dst[i + half_r] = x0 * s + x1 * c;
            } else if (i >= p.rope_dim) {
                q_dst[i] = buf[i];
            }
        }
    } else {
        uint hk = h_all - p.n_head;
        if (hk >= p.n_head_kv) return;
        const device float* k_src = k_raw + (size_t(t) * p.n_head_kv + hk) * hd;
        const device float* v_src = v_raw + (size_t(t) * p.n_head_kv + hk) * hd;
        device half* k_base = kv_k_cache + size_t(slot) * p.kv_slot_stride;
        device half* v_base = kv_v_cache + size_t(slot) * p.kv_slot_stride;
        size_t dst_off = (size_t(kv0) * p.n_head_kv + hk) * hd;
        device half* k_dst = k_base + dst_off;
        device half* v_dst = v_base + dst_off;

        float ss = 0.0f;
        for (uint i = tid; i < hd; i += tg_size) {
            float v = k_src[i];
            buf[i] = v;
            ss = fma(v, v, ss);
            v_dst[i] = half(v_src[i]);
        }
        float psum = simd_sum(ss);
        if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
            sbuf[0] = rsqrt(tot / float(hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        for (uint i = tid; i < hd; i += tg_size) {
            buf[i] = buf[i] * inv * k_norm_w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_r = p.rope_dim >> 1;
        for (uint i = tid; i < hd; i += tg_size) {
            if (i < half_r) {
                float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
                float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
                float ang = pos * freq;
                float c = cos(ang), s = sin(ang);
                float x0 = buf[i], x1 = buf[i + half_r];
                k_dst[i]          = half(x0 * c - x1 * s);
                k_dst[i + half_r] = half(x0 * s + x1 * c);
            } else if (i >= p.rope_dim) {
                k_dst[i] = half(buf[i]);
            }
        }
    }
}

kernel void qsa_idx_store_k_only_slots(
    const device float* k_raw_in  [[buffer(0)]],
    const device int32_t* pos4d   [[buffer(1)]],
    device float* idx_k_raw_cache [[buffer(2)]], // [n_slots, idx_dim, max_ctx] base
    device int32_t* idx_pos_cache [[buffer(3)]], // [n_slots, 4, max_ctx] base
    const device int32_t* slot_ids  [[buffer(4)]],
    const device int32_t* kv_starts [[buffer(5)]],
    constant QSAIdxParams& p      [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]], // x=0, y=t
    uint  tid                     [[thread_index_in_threadgroup]],
    uint2 tg_size2                [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.y;
    if (t >= p.n_tokens) return;
    uint slot = uint(slot_ids[t]);
    uint kv0 = uint(kv_starts[t]);
    device float* kc = idx_k_raw_cache + size_t(slot) * p.raw_slot_stride
                                     + size_t(kv0) * p.idx_dim;
    device int32_t* pc = idx_pos_cache + size_t(slot) * p.pos_slot_stride
                                       + size_t(kv0) * 4u;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        kc[i] = k_raw_in[size_t(t) * p.idx_dim + i];
    }
    if (tid < 4u) {
        pc[tid] = pos4d[t * 4u + tid];
    }
}

kernel void qsa_idx_store_and_q_prep_slots(
    const device float* k_raw_in  [[buffer(0)]],
    const device float* q_in      [[buffer(1)]],
    const device float* q_norm_w  [[buffer(2)]],
    const device int32_t* pos4d   [[buffer(3)]],
    device float* idx_k_raw_cache [[buffer(4)]],
    device int32_t* idx_pos_cache [[buffer(5)]],
    device float* q_out           [[buffer(6)]],
    const device int32_t* slot_ids  [[buffer(7)]],
    const device int32_t* kv_starts [[buffer(8)]],
    constant QSAIdxParams& p      [[buffer(9)]],
    uint2 tgid                    [[threadgroup_position_in_grid]], // x=h, y=t
    uint  tid                     [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint h = tgid.x, t = tgid.y;
    if (t >= p.n_tokens) return;
    uint slot = uint(slot_ids[t]);
    uint kv0 = uint(kv_starts[t]);
    if (h == p.n_idx_heads) {
        device float* kc = idx_k_raw_cache + size_t(slot) * p.raw_slot_stride
                                         + size_t(kv0) * p.idx_dim;
        device int32_t* pc = idx_pos_cache + size_t(slot) * p.pos_slot_stride
                                           + size_t(kv0) * 4u;
        for (uint i = tid; i < p.idx_dim; i += tg_size) {
            kc[i] = k_raw_in[size_t(t) * p.idx_dim + i];
        }
        if (tid < 4u) {
            pc[tid] = pos4d[t * 4u + tid];
        }
        return;
    }

    const device float* qr = q_in + (size_t(t) * p.n_idx_heads + h) * p.idx_dim;
    device float* qd = q_out + (size_t(t) * p.n_idx_heads + h) * p.idx_dim;
    threadgroup float buf[256];
    threadgroup float sbuf[8];

    float ss = 0.0f;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        float v = qr[i];
        buf[i] = v;
        ss = fma(v, v, ss);
    }
    float psum = simd_sum(ss);
    if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
        sbuf[0] = rsqrt(tot / float(p.idx_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        buf[i] = buf[i] * inv * q_norm_w[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t pt = pos4d[t * 4u + 0u];
    int32_t ph = pos4d[t * 4u + 1u];
    int32_t pw = pos4d[t * 4u + 2u];
    uint half_r = p.rope_dim >> 1;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        if (i < half_r) {
            float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
            float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            float ang = pos * freq;
            float c = cos(ang), s = sin(ang);
            float x0 = buf[i], x1 = buf[i + half_r];
            qd[i]          = x0 * c - x1 * s;
            qd[i + half_r] = x0 * s + x1 * c;
        } else if (i >= p.rope_dim) {
            qd[i] = buf[i];
        }
    }
}

kernel void qsa_idx_pool_blocks_slots(
    const device float* idx_k_raw_cache [[buffer(0)]], // [n_slots, idx_dim, max_ctx]
    const device int32_t* idx_pos_cache [[buffer(1)]], // [n_slots, 4, max_ctx]
    const device float* k_norm_w        [[buffer(2)]],
    device float* idx_k_pool_cache      [[buffer(3)]], // [n_slots, idx_dim, max_pools]
    const device int32_t* slot_ids      [[buffer(4)]],
    const device int32_t* kv_starts     [[buffer(5)]],
    constant QSAIdxParams& p            [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]], // x=pool offset, y=t
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 tg_size2                      [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.y;
    if (t >= p.n_tokens) return;
    uint slot = uint(slot_ids[t]);
    uint kv0 = uint(kv_starts[t]);
    uint n_kv = kv0 + 1u;
    uint first_pool = kv0 / p.kpool;
    uint n_pool = n_kv / p.kpool;
    uint pid = first_pool + tgid.x;
    if (pid >= n_pool) return;
    uint cell0 = pid * p.kpool;
    if (cell0 + p.kpool > n_kv) return;

    const device float* k_cache = idx_k_raw_cache + size_t(slot) * p.raw_slot_stride;
    const device int32_t* pos_cache = idx_pos_cache + size_t(slot) * p.pos_slot_stride;

    threadgroup float buf[256];
    threadgroup float sbuf[8];
    float ss = 0.0f;
    float inv_k = 1.0f / float(p.kpool);
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        float avg = 0.0f;
        for (uint m = 0; m < p.kpool; ++m) {
            avg += k_cache[size_t(cell0 + m) * p.idx_dim + i];
        }
        avg *= inv_k;
        buf[i] = avg;
        ss = fma(avg, avg, ss);
    }
    float psum = simd_sum(ss);
    if ((tid & 31u) == 0) sbuf[tid >> 5] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < ((tg_size + 31u) >> 5); ++s) tot += sbuf[s];
        sbuf[0] = rsqrt(tot / float(p.idx_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        buf[i] = buf[i] * inv * k_norm_w[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t pt = pos_cache[size_t(cell0) * 4u + 0u];
    int32_t ph = pos_cache[size_t(cell0) * 4u + 1u];
    int32_t pw = pos_cache[size_t(cell0) * 4u + 2u];
    device float* dst = idx_k_pool_cache + size_t(slot) * p.pool_slot_stride
                                        + size_t(pid) * p.idx_dim;
    uint half_r = p.rope_dim >> 1;
    for (uint i = tid; i < p.idx_dim; i += tg_size) {
        if (i < half_r) {
            float pos = imrope_pos_for_pair(i, p.sec0, p.sec1, p.sec2, pt, ph, pw);
            float freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            float ang = pos * freq;
            float c = cos(ang), s = sin(ang);
            float x0 = buf[i], x1 = buf[i + half_r];
            dst[i]          = x0 * c - x1 * s;
            dst[i + half_r] = x0 * s + x1 * c;
        } else if (i >= p.rope_dim) {
            dst[i] = buf[i];
        }
    }
}

kernel void qsa_idx_score_pools_slots(
    const device float* q_idx            [[buffer(0)]], // [idx_dim, n_idx_heads, T]
    const device float* idx_k_pool_cache [[buffer(1)]], // [n_slots, idx_dim, max_pools]
    device float* scores                 [[buffer(2)]], // [max_pools, T]
    const device int32_t* slot_ids       [[buffer(3)]],
    const device int32_t* kv_starts      [[buffer(4)]],
    constant QSAIdxParams& p             [[buffer(5)]],
    uint2 gid                            [[thread_position_in_grid]]) // x=pid, y=t
{
    uint pid = gid.x, t = gid.y;
    if (t >= p.n_tokens) return;
    uint slot = uint(slot_ids[t]);
    uint kv0 = uint(kv_starts[t]);
    uint n_pool = (kv0 + 1u) / p.kpool;
    if (pid >= n_pool) return;
    uint block_end = (pid + 1u) * p.kpool - 1u;
    if (block_end > kv0) {
        scores[size_t(t) * p.score_stride + pid] = -INFINITY;
        return;
    }
    const device float* kp = idx_k_pool_cache + size_t(slot) * p.pool_slot_stride
                                           + size_t(pid) * p.idx_dim;
    float sum = 0.0f;
    for (uint h = 0; h < p.n_idx_heads; ++h) {
        const device float* qp = q_idx + (size_t(t) * p.n_idx_heads + h) * p.idx_dim;
        float dot_qk = 0.0f;
        for (uint i = 0; i < p.idx_dim; i += 4u) {
            dot_qk += dot(*(const device float4*)(qp + i), *(const device float4*)(kp + i));
        }
        sum += max(dot_qk, 0.0f);
    }
    scores[size_t(t) * p.score_stride + pid] = sum * rsqrt(float(p.idx_dim));
}

kernel void qsa_idx_select_cells_slots(
    const device float* scores [[buffer(0)]],
    device int32_t* sel_cells  [[buffer(1)]],
    device uint32_t* sel_cnt   [[buffer(2)]],
    const device int32_t* kv_starts [[buffer(3)]],
    constant QSAIdxParams& p   [[buffer(4)]],
    uint t                     [[thread_position_in_grid]])
{
    if (t >= p.n_tokens) return;
    uint kv0 = uint(kv_starts[t]);
    uint tok_kv = kv0;
    uint n_full_pools = (tok_kv + 1u) / p.kpool;
    uint tail_start   = n_full_pools * p.kpool;
    uint n_top_pools  = p.top_k / p.kpool;

    const device float* sc = scores + size_t(t) * p.score_stride;
    device int32_t* out = sel_cells + size_t(t) * p.n_sel_max;

    uint count = 0;
    if (n_full_pools <= n_top_pools) {
        for (uint c = 0; c <= tok_kv; ++c) out[count++] = int32_t(c);
        sel_cnt[t] = count;
        return;
    }

    float heap_v[512];
    int32_t heap_i[512];
    uint k_sel = min(n_top_pools, 512u);
    for (uint i = 0; i < k_sel; ++i) {
        heap_v[i] = sc[i];
        heap_i[i] = int32_t(i);
    }
    for (int i = int(k_sel / 2u) - 1; i >= 0; --i) {
        uint cur = uint(i);
        while (true) {
            uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
            if (l < k_sel && heap_v[l] < heap_v[sm]) sm = l;
            if (r < k_sel && heap_v[r] < heap_v[sm]) sm = r;
            if (sm == cur) break;
            float tv = heap_v[cur]; heap_v[cur] = heap_v[sm]; heap_v[sm] = tv;
            int32_t ti = heap_i[cur]; heap_i[cur] = heap_i[sm]; heap_i[sm] = ti;
            cur = sm;
        }
    }
    for (uint pid = k_sel; pid < n_full_pools; ++pid) {
        float v = sc[pid];
        if (v > heap_v[0]) {
            heap_v[0] = v;
            heap_i[0] = int32_t(pid);
            uint cur = 0;
            while (true) {
                uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
                if (l < k_sel && heap_v[l] < heap_v[sm]) sm = l;
                if (r < k_sel && heap_v[r] < heap_v[sm]) sm = r;
                if (sm == cur) break;
                float tv = heap_v[cur]; heap_v[cur] = heap_v[sm]; heap_v[sm] = tv;
                int32_t ti = heap_i[cur]; heap_i[cur] = heap_i[sm]; heap_i[sm] = ti;
                cur = sm;
            }
        }
    }
    for (uint i = 0; i < k_sel; ++i) {
        int32_t c0 = heap_i[i] * int32_t(p.kpool);
        for (uint m = 0; m < p.kpool; ++m) out[count++] = c0 + int32_t(m);
    }
    for (uint c = tail_start; c <= tok_kv; ++c) out[count++] = int32_t(c);
    sel_cnt[t] = count;
}

kernel void qsa_idx_select_cells_par_slots(
    const device float* scores [[buffer(0)]],
    device int32_t* sel_cells  [[buffer(1)]],
    device uint32_t* sel_cnt   [[buffer(2)]],
    const device int32_t* kv_starts [[buffer(3)]],
    constant QSAIdxParams& p   [[buffer(4)]],
    uint t                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    if (t >= p.n_tokens) return;
    uint kv0 = uint(kv_starts[t]);
    uint tok_kv = kv0;
    uint n_full_pools = (tok_kv + 1u) / p.kpool;
    uint n_pool_t     = n_full_pools;
    uint tail_start   = n_full_pools * p.kpool;
    uint n_top_pools  = p.top_k / p.kpool;

    const device float* sc = scores + size_t(t) * p.score_stride;
    device int32_t* out = sel_cells + size_t(t) * p.n_sel_max;

    constexpr uint N = 2048u;
    constexpr uint TG = 256u;
    threadgroup float sv[N];
    threadgroup int si[N];
    threadgroup uint8_t flags[N];
    threadgroup uint sh_sum[TG];
    threadgroup uint sh_total;

    if (n_full_pools <= n_top_pools) {
        for (uint c = tid; c <= tok_kv; c += TG) out[c] = int32_t(c);
        if (tid == 0) sel_cnt[t] = tok_kv + 1u;
        return;
    }

    uint k_sel = min(n_top_pools, 512u);
    for (uint i = tid; i < N; i += TG) {
        sv[i] = (i < n_pool_t) ? sc[i] : -INFINITY;
        si[i] = int(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= N; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < (N >> 1u); i += TG) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    bool up = ((i & k) != 0u);
                    float a = sv[i], b = sv[ixj];
                    bool sw = up ? (a > b) : (a < b);
                    if (sw) {
                        sv[i] = b; sv[ixj] = a;
                        int ti = si[i]; si[i] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < N; i += TG) flags[i] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < k_sel) flags[uint(si[tid])] = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint CH = N / TG;
    uint base = tid * CH;
    uint cnt = 0u;
    for (uint i = 0; i < CH; ++i) cnt += uint(flags[base + i]);
    sh_sum[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < TG; ++i) {
            uint c = sh_sum[i];
            sh_sum[i] = acc;
            acc += c;
        }
        sh_total = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = sh_sum[tid];
    for (uint i = 0; i < CH; ++i) {
        if (flags[base + i]) {
            int32_t c0 = int32_t(base + i) * int32_t(p.kpool);
            uint dst = pos * p.kpool;
            for (uint m = 0; m < p.kpool; ++m) out[dst + m] = c0 + int32_t(m);
            ++pos;
        }
    }
    if (tid == 0u) {
        uint count = sh_total * p.kpool;
        for (uint c = tail_start; c <= tok_kv; ++c) out[count++] = int32_t(c);
        sel_cnt[t] = count;
    }
}

kernel void qsa_flash_attn_gate_slots(
    const device float* q        [[buffer(0)]],
    const device float* gate     [[buffer(1)]],
    const device half* kv_k      [[buffer(2)]], // [n_slots, head_dim, n_head_kv, max_ctx]
    const device half* kv_v      [[buffer(3)]],
    const device int32_t* sel    [[buffer(4)]],
    const device uint32_t* sel_n [[buffer(5)]],
    device float* out            [[buffer(6)]],
    const device int32_t* slot_ids  [[buffer(7)]],
    const device int32_t* kv_starts [[buffer(8)]],
    constant QSAAttnParams& p    [[buffer(9)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h, y=t
    uint  lane                   [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.n_head || t >= p.n_tokens) return;
    uint slot = uint(slot_ids[t]);
    uint tok_kv = uint(kv_starts[t]);
    bool sparse = (tok_kv + 1u) > p.sparse_min;
    uint n_attend = sparse ? sel_n[t] : (tok_kv + 1u);

    uint hd = p.head_dim;
    uint hk = h / (p.n_head / p.n_head_kv);
    const device float* qp = q    + (size_t(t) * p.n_head + h) * hd;
    const device float* gp = gate + (size_t(t) * p.n_head + h) * hd;
    device float* op       = out  + (size_t(t) * p.n_head + h) * hd;
    const device half* kbase = kv_k + size_t(slot) * p.kv_slot_stride;
    const device half* vbase = kv_v + size_t(slot) * p.kv_slot_stride;
    const device int32_t* selp = sel + size_t(t) * p.n_sel_max;

    float qv[8];
    float ov[8];
    uint d_per_lane = hd >> 5;
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        qv[i] = (d < hd) ? (qp[d] * p.kq_scale) : 0.0f;
        ov[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (hd == 256u) {
        float4 qv0 = float4(qv[0], qv[1], qv[2], qv[3]);
        float4 qv1 = float4(qv[4], qv[5], qv[6], qv[7]);
        float4 ov0 = float4(0.0f);
        float4 ov1 = float4(0.0f);
        uint l8 = lane * 8u;
        for (uint s = 0; s < n_attend; ++s) {
            uint c = sparse ? uint(selp[s]) : s;
            size_t kv_base = (size_t(c) * p.n_head_kv + hk) * 256u + l8;
            const device half4* kp4 = (const device half4*)(kbase + kv_base);
            const device half4* vp4 = (const device half4*)(vbase + kv_base);
            float partial = dot(qv0, float4(kp4[0])) + dot(qv1, float4(kp4[1]));
            float score = simd_sum(partial);
            float m_new = (s == 0u) ? score : max(m_max, score);
            float alpha = (s == 0u) ? 0.0f  : exp(m_max - m_new);
            float p_val = exp(score - m_new);
            l_sum = l_sum * alpha + p_val;
            ov0 = fma(float4(p_val), float4(vp4[0]), ov0 * alpha);
            ov1 = fma(float4(p_val), float4(vp4[1]), ov1 * alpha);
            m_max = m_new;
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float4 g0 = *(const device float4*)(gp + l8);
        float4 g1 = *(const device float4*)(gp + l8 + 4u);
        *(device float4*)(op + l8)      = (ov0 * inv_l) / (1.0f + exp(-g0));
        *(device float4*)(op + l8 + 4u) = (ov1 * inv_l) / (1.0f + exp(-g1));
        return;
    }

    for (uint s = 0; s < n_attend; ++s) {
        uint c = sparse ? uint(selp[s]) : s;
        const device half* kp = kbase + (size_t(c) * p.n_head_kv + hk) * hd;
        const device half* vp = vbase + (size_t(c) * p.n_head_kv + hk) * hd;
        float partial = 0.0f;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            partial = fma(qv[i], float(kp[d]), partial);
        }
        float score = simd_sum(partial);
        float m_new = (s == 0u) ? score : max(m_max, score);
        float alpha = (s == 0u) ? 0.0f  : exp(m_max - m_new);
        float p_val = exp(score - m_new);
        l_sum = l_sum * alpha + p_val;
        for (uint i = 0; i < d_per_lane; ++i) {
            uint d = lane * d_per_lane + i;
            ov[i] = fma(p_val, float(vp[d]), ov[i] * alpha);
        }
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < d_per_lane; ++i) {
        uint d = lane * d_per_lane + i;
        if (d < hd) {
            float sg = 1.0f / (1.0f + exp(-gp[d]));
            op[d] = (ov[i] * inv_l) * sg;
        }
    }
}

kernel void qsa_flash_attn_gate_hd256_4sg_slots(
    const device float* q        [[buffer(0)]],
    const device float* gate     [[buffer(1)]],
    const device half* kv_k      [[buffer(2)]],
    const device half* kv_v      [[buffer(3)]],
    const device int32_t* sel    [[buffer(4)]],
    const device uint32_t* sel_n [[buffer(5)]],
    device float* out            [[buffer(6)]],
    const device int32_t* slot_ids  [[buffer(7)]],
    const device int32_t* kv_starts [[buffer(8)]],
    constant QSAAttnParams& p    [[buffer(9)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h, y=t
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, t = tgid.y;
    if (h >= p.n_head || t >= p.n_tokens) return;
    uint slot = uint(slot_ids[t]);
    uint tok_kv = uint(kv_starts[t]);
    bool sparse = (tok_kv + 1u) > p.sparse_min;
    uint n_attend = sparse ? sel_n[t] : (tok_kv + 1u);
    uint l8 = lane * 8u;

    const device float* qp = q    + (size_t(t) * p.n_head + h) * 256u + l8;
    const device float* gp = gate + (size_t(t) * p.n_head + h) * 256u + l8;
    device float* op       = out  + (size_t(t) * p.n_head + h) * 256u + l8;
    const device half* kbase = kv_k + size_t(slot) * p.kv_slot_stride;
    const device half* vbase = kv_v + size_t(slot) * p.kv_slot_stride;
    const device int32_t* selp = sel + size_t(t) * p.n_sel_max;

    float4 qv0 = *(const device float4*)qp * p.kq_scale;
    float4 qv1 = *(const device float4*)(qp + 4u) * p.kq_scale;
    float4 ov0 = float4(0.0f);
    float4 ov1 = float4(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint s = sgid; s < n_attend; s += 4u) {
        uint c = sparse ? uint(selp[s]) : s;
        uint hk = h / (p.n_head / p.n_head_kv);
        size_t kv_base = (size_t(c) * p.n_head_kv + hk) * 256u + l8;
        const device half4* kp4 = (const device half4*)(kbase + kv_base);
        const device half4* vp4 = (const device half4*)(vbase + kv_base);
        float score = simd_sum(dot(qv0, float4(kp4[0])) + dot(qv1, float4(kp4[1])));
        float m_new = (l_sum == 0.0f) ? score : max(m_max, score);
        float alpha = (l_sum == 0.0f) ? 0.0f  : exp(m_max - m_new);
        float p_val = exp(score - m_new);
        l_sum = l_sum * alpha + p_val;
        ov0 = fma(float4(p_val), float4(vp4[0]), ov0 * alpha);
        ov1 = fma(float4(p_val), float4(vp4[1]), ov1 * alpha);
        m_max = m_new;
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float4 tg_o0[4][32];
    threadgroup float4 tg_o1[4][32];
    if (lane == 0) {
        tg_m[sgid] = m_max;
        tg_l[sgid] = l_sum;
    }
    tg_o0[sgid][lane] = ov0;
    tg_o1[sgid][lane] = ov1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float mg = -1e30f;
        for (uint s = 0; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) mg = max(mg, tg_m[s]);
        }
        float lg = 0.0f;
        float4 go0 = float4(0.0f);
        float4 go1 = float4(0.0f);
        for (uint s = 0; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float sc = exp(tg_m[s] - mg);
                lg += tg_l[s] * sc;
                go0 = fma(tg_o0[s][lane], float4(sc), go0);
                go1 = fma(tg_o1[s][lane], float4(sc), go1);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        float4 g0 = *(const device float4*)gp;
        float4 g1 = *(const device float4*)(gp + 4u);
        *(device float4*)op        = (go0 * inv_l) / (1.0f + exp(-g0));
        *(device float4*)(op + 4u) = (go1 * inv_l) / (1.0f + exp(-g1));
    }
}
