struct SelectorQParams {
    uint32_t rows;
    uint32_t rank;
    uint32_t pred_off;  // anchor * rank
};

// Shortlist stage 1: q[r, k] = predecessor_codebook[anchor, k] * h[r, k],
// with h the selector hidden projection [rows, rank] and the predecessor row
// stored bf16.
kernel void selector_q_f32(
    const device float* h          [[buffer(0)]], // [rows, rank]
    const device uint16_t* pred    [[buffer(1)]], // bf16 [vocab, rank]
    device float* q                [[buffer(2)]], // [rows, rank]
    constant SelectorQParams& p    [[buffer(3)]],
    uint tid                       [[thread_position_in_grid]])
{
    if (tid >= p.rows * p.rank) return;
    const uint32_t k = tid % p.rank;
    q[tid] = bf16_bits_to_f32(pred[p.pred_off + k]) * h[tid];
}

struct SelectorTopkParams {
    uint32_t rows;
    uint32_t stride;     // scores row stride (elements)
    uint32_t total;      // valid entries per row (scan caps here)
    uint32_t per_chunk;  // entries handled by one threadgroup chunk
    uint32_t chunks;     // threadgroups per row (grid x)
    uint32_t k;          // shortlist size, <= 16
    uint32_t use_remap;  // merge pass: ids come from remap[chunk * k + i]
};

// Shortlist stage 2: per-row top-k over scores [rows, stride].
// Pass 1 trades threadgroups for chunks of the vocabulary (one threadgroup per
// (row, chunk) is too little parallelism for a handful of rows) and writes
// each chunk's top-k; pass 2 re-runs the same kernel with `use_remap` set to
// merge those chunk lists into the final top-k. Each thread keeps a sorted
// top-k of its strided slice in registers; thread 0 merges the per-thread
// lists through shared memory (16 * 128 entries, 16 KB).
kernel void selector_topk_f32(
    const device float* scores     [[buffer(0)]], // [rows, stride]
    device float* topv             [[buffer(1)]], // [rows, chunks * k]
    device int* topi               [[buffer(2)]], // [rows, chunks * k]
    const device int* remap        [[buffer(3)]], // chunk ids for the merge pass
    constant SelectorTopkParams& p [[buffer(4)]],
    uint2 tg                       [[threadgroup_position_in_grid]], // x = chunk, y = row
    uint tid                       [[thread_index_in_threadgroup]])
{
    const uint row = tg.y;
    const uint chunk = tg.x;
    if (row >= p.rows || chunk >= p.chunks) return;
    const uint K = min(p.k, 16u);
    const uint begin = chunk * p.per_chunk;
    const uint end = min(begin + p.per_chunk, p.total);
    const device float* rowp = scores + size_t(row) * p.stride;
    // The merge pass reads the chunk ids from the pass-1 layout, whose row
    // stride is the full chunk-list length (p.total), not this launch's.
    const device int* remap_row = remap + size_t(row) * p.total;

    float tv[16];
    int ti[16];
    for (uint i = 0; i < K; ++i) { tv[i] = -1e30f; ti[i] = -1; }
    for (uint v = begin + tid; v < end; v += 128u) {
        const float x = rowp[v];
        if (x <= tv[K - 1u]) continue;
        uint j = K - 1u;
        while (j > 0u && tv[j - 1u] < x) { tv[j] = tv[j - 1u]; ti[j] = ti[j - 1u]; --j; }
        tv[j] = x;
        ti[j] = p.use_remap ? remap_row[v] : int(v);
    }

    threadgroup float shv[16 * 128];
    threadgroup int shi[16 * 128];
    for (uint i = 0; i < K; ++i) {
        shv[i * 128u + tid] = tv[i];
        shi[i * 128u + tid] = ti[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv[16];
        int bi[16];
        for (uint i = 0; i < K; ++i) { bv[i] = -1e30f; bi[i] = -1; }
        for (uint t = 0; t < 128u; ++t) {
            for (uint i = 0; i < K; ++i) {
                const float x = shv[i * 128u + t];
                if (x <= bv[K - 1u]) continue;
                const int idx = shi[i * 128u + t];
                uint j = K - 1u;
                while (j > 0u && bv[j - 1u] < x) { bv[j] = bv[j - 1u]; bi[j] = bi[j - 1u]; --j; }
                bv[j] = x;
                bi[j] = idx;
            }
        }
        const size_t base = (size_t(row) * p.chunks + chunk) * K;
        for (uint i = 0; i < K; ++i) {
            topv[base + i] = bv[i];
            topi[base + i] = bi[i];
        }
    }
}
