// Timing harness for one real DFlash2 draft forward at B=rows on the actual
// checkpoint (790 MB mmap). The target's embedding table and output head are
// synthetic GPU buffers with deterministic content; when the target GGUF is
// reachable its real token_embd/output tensor types are used so the weight
// reads match the decode loop (metadata mmap only - no target inference).
// Prints output checksums (argmax ids + logits bits) so before/after builds
// can prove the draft results are unchanged, times the default and the
// NUOMI_DFLASH_SELECTOR_SHORTLIST=1 fast path paired in one process, and
// reports the shortlist recall against the full-head argmax.
#include "nuomi/dflash.h"
#include "nuomi/gguf.h"
#include "nuomi/metal_context.h"
#include "nuomi/types.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace nuomi;
using monotonic = std::chrono::steady_clock;

namespace {

uint64_t fnv1a(const void* p, size_t bytes) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

uint64_t fnv1a64(const void* p, size_t bytes) {
    const uint64_t* w = static_cast<const uint64_t*>(p);
    uint64_t h = 1469598103934665603ull;
    size_t i = 0;
    for (; i + 8u <= bytes; i += 8u) { h ^= w[i / 8u]; h *= 1099511628211ull; }
    const uint8_t* b = static_cast<const uint8_t*>(p) + i;
    for (; i < bytes; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct Rng {
    uint32_t s = 0x9e3779b9u;
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
};

// Deterministic, finite content for every supported tensor type.
void fill_buffer(MetalBuffer& b, GGMLType t) {
    Rng r;
    switch (t) {
        case GGMLType::F32: {
            float* p = static_cast<float*>(b.cpu_ptr);
            const size_t n = b.length / sizeof(float);
            for (size_t i = 0; i < n; ++i) p[i] = float(int32_t(r.next() % 4001u)) / 2000.0f - 1.0f;
            break;
        }
        case GGMLType::BF16: {
            uint16_t* p = static_cast<uint16_t*>(b.cpu_ptr);
            const size_t n = b.length / sizeof(uint16_t);
            for (size_t i = 0; i < n; ++i) {
                const float f = float(int32_t(r.next() % 4001u)) / 2000.0f - 1.0f;
                uint32_t u;
                std::memcpy(&u, &f, sizeof(u));
                p[i] = uint16_t(u >> 16);
            }
            break;
        }
        default: {  // quantized types (Q8_0 etc.): any bytes decode to finite values
            uint8_t* p = static_cast<uint8_t*>(b.cpu_ptr);
            for (size_t i = 0; i < b.length; ++i) p[i] = uint8_t(r.next() >> 24);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string draft_dir = "models/Qwen4-35B-A3B-DFlash2";
    std::string gguf_path;
    int iters = 11;
    uint32_t rows = 5, ctx_rows = 48, recall_steps = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--draft" && i + 1 < argc) draft_dir = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx_rows = std::atoi(argv[++i]);
        else if (a == "--recall" && i + 1 < argc) recall_steps = std::atoi(argv[++i]);
    }
    if (gguf_path.empty()) {
        if (const char* e = std::getenv("NUOMI_TARGET_GGUF")) gguf_path = e;
    }

    uint32_t vocab = 248320, hidden = 2048;
    GGMLType emb_type = GGMLType::BF16, out_type = GGMLType::BF16;
    if (!gguf_path.empty()) {
        auto gf = GGUFFile::open(gguf_path);
        const GGUFTensorInfo* te = gf->find_tensor("token_embd.weight");
        const GGUFTensorInfo* ou = gf->find_tensor("output.weight");
        if (te) {
            emb_type = te->type;
            hidden = static_cast<uint32_t>(te->ne[0]);
            vocab = static_cast<uint32_t>(te->ne[1]);
        }
        out_type = ou ? ou->type : emb_type;
        std::printf("gguf: token_embd=%s output=%s vocab=%u hidden=%u\n",
                    ggml_type_name(emb_type), ggml_type_name(out_type), vocab, hidden);
    } else {
        std::printf("no target gguf: synthetic BF16 embed/output\n");
    }

    auto ctx = MetalContext::create();
    auto draft = DFlashDraft::load(*ctx, draft_dir, vocab, hidden, 2048);
    const auto& cfg = draft->config();
    if (cfg.vocab != vocab || cfg.hidden != hidden) {
        std::fprintf(stderr, "config mismatch: draft %u/%u vs %u/%u\n", cfg.vocab, cfg.hidden, vocab, hidden);
        return 1;
    }

    // Synthetic target-side buffers (deterministic; content only matters for a
    // stable checksum, not for timing).
    auto embed = ctx->alloc_shared(ggml_row_size(emb_type, hidden) * vocab);
    auto head = ctx->alloc_shared(ggml_row_size(out_type, hidden) * vocab);
    fill_buffer(*embed, emb_type);
    fill_buffer(*head, out_type);

    auto caps = ctx->alloc_shared(size_t(ctx_rows) * 5u * hidden * sizeof(float));
    {
        float* p = static_cast<float*>(caps->cpu_ptr);
        Rng r;
        for (size_t i = 0; i < size_t(ctx_rows) * 5u * hidden; ++i)
            p[i] = float(int32_t(r.next() % 4001u)) / 2000.0f - 1.0f;
    }
    draft->reset();
    draft->feed_context({caps.get(), 0}, ctx_rows);

    const uint32_t B = rows;
    const uint32_t topk = std::min(cfg.selector_top_k, 16u);
    // One draft call; `shortlist` toggles the fast path for this call only.
    auto draft_call = [&](int32_t anchor, bool shortlist) {
        if (shortlist) setenv("NUOMI_DFLASH_SELECTOR_SHORTLIST", "1", 1);
        else unsetenv("NUOMI_DFLASH_SELECTOR_SHORTLIST");
        const auto t0 = monotonic::now();
        draft->draft(anchor, B, {embed.get(), 0}, emb_type, {head.get(), 0}, out_type);
        const auto t1 = monotonic::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (int i = 0; i < 3; ++i) {
        draft_call(1000 + i, false);
        draft_call(1000 + i, true);
    }
    std::vector<double> wall_def, wall_sl, gpu_def, gpu_sl, cpu_sl;
    wall_def.reserve(iters);
    wall_sl.reserve(iters);
    gpu_def.reserve(iters);
    gpu_sl.reserve(iters);
    cpu_sl.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        wall_def.push_back(draft_call(1000, false));
        gpu_def.push_back(draft->last_gpu_ms());
        wall_sl.push_back(draft_call(1000, true));
        gpu_sl.push_back(draft->last_gpu_ms());
        cpu_sl.push_back(draft->shortlist_cpu_ms());
    }

    // feed_context(1 row): the per-step draft-side append in the decode loop.
    std::vector<double> feed;
    feed.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        unsetenv("NUOMI_DFLASH_SELECTOR_SHORTLIST");
        const auto t0 = monotonic::now();
        draft->feed_context({caps.get(), 0}, 1);
        const auto t1 = monotonic::now();
        feed.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    // Shortlist recall: does the codebook top-k contain the full-head argmax?
    uint64_t recall_hits = 0, recall_total = 0, agree = 0, agree_total = 0;
    uint64_t topk_ok = 0, topk_total = 0;
    for (uint32_t s = 0; s < recall_steps; ++s) {
        draft_call(2000 + s, false);
        int32_t full_arg[8];
        const float* lg = draft->last_logits();
        for (uint32_t r = 0; r < B; ++r) {
            const float* row = lg + size_t(r) * cfg.vocab;
            float best = -INFINITY;
            int32_t bi = 0;
            for (uint32_t v = 0; v < cfg.vocab; ++v) {
                if (row[v] > best) { best = row[v]; bi = static_cast<int32_t>(v); }
            }
            full_arg[r] = bi;
        }
        int32_t def_ids[8];
        {
            const int32_t* ids = draft->proposals() - 1;
            for (uint32_t r = 0; r < B; ++r) def_ids[r] = ids[r];
        }
        draft_call(2000 + s, true);
        const int32_t* ids = draft->proposals() - 1;
        const int32_t* top = draft->shortlist_ids();
        // Two-pass top-k sanity: the highest codebook score must match a CPU
        // argmax over the same scores (last_logits() still holds them here).
        const float* sc = draft->last_logits();
        for (uint32_t r = 0; r < B; ++r) {
            const float* row = sc + size_t(r) * cfg.vocab;
            float best = -INFINITY;
            int32_t bi = 0;
            for (uint32_t v = 0; v < cfg.vocab; ++v) {
                if (row[v] > best) { best = row[v]; bi = static_cast<int32_t>(v); }
            }
            topk_ok += (bi == top[size_t(r) * topk]) ? 1u : 0u;
            ++topk_total;
        }
        for (uint32_t r = 0; r < B; ++r) {
            bool in = false;
            for (uint32_t c = 0; c < topk; ++c) {
                if (top[size_t(r) * topk + c] == full_arg[r]) { in = true; break; }
            }
            recall_hits += in ? 1u : 0u;
            ++recall_total;
            agree += (ids[r] == def_ids[r]) ? 1u : 0u;
            ++agree_total;
        }
    }

    // Re-run one default draft so the checksummed output comes from a fixed
    // context state regardless of how many feed rows the loop appended.
    draft->reset();
    draft->feed_context({caps.get(), 0}, ctx_rows);
    draft_call(1000, false);

    const uint64_t head_bytes = uint64_t(ggml_row_size(out_type, hidden)) * vocab;
    const uint64_t succ_bytes = uint64_t(ggml_row_size(GGMLType::BF16, cfg.selector_rank)) * vocab;
    std::printf("draft B=%u ctx=%u iters=%d recall_steps=%u\n", B, ctx_rows, iters, recall_steps);
    std::printf("default   wall median %.3f ms (min %.3f max %.3f)  gpu median %.3f ms\n",
                median_ms(wall_def), *std::min_element(wall_def.begin(), wall_def.end()),
                *std::max_element(wall_def.begin(), wall_def.end()), median_ms(gpu_def));
    std::printf("shortlist wall median %.3f ms (min %.3f max %.3f)  gpu median %.3f ms  cpu %.3f ms\n",
                median_ms(wall_sl), *std::min_element(wall_sl.begin(), wall_sl.end()),
                *std::max_element(wall_sl.begin(), wall_sl.end()), median_ms(gpu_sl),
                median_ms(cpu_sl));
    std::printf("feed1     wall median %.3f ms (min %.3f max %.3f)\n",
                median_ms(feed), *std::min_element(feed.begin(), feed.end()),
                *std::max_element(feed.begin(), feed.end()));
    std::printf("bytes: full head %llu MB (%s rows) vs successor codebook %llu MB (k=%u)\n",
                static_cast<unsigned long long>(head_bytes >> 20), ggml_type_name(out_type),
                static_cast<unsigned long long>(succ_bytes >> 20), topk);
    std::printf("shortlist recall %.2f%% (%llu/%llu)  proposal agreement %.2f%% (%llu/%llu)\n",
                100.0 * double(recall_hits) / double(std::max<uint64_t>(recall_total, 1)),
                static_cast<unsigned long long>(recall_hits),
                static_cast<unsigned long long>(recall_total),
                100.0 * double(agree) / double(std::max<uint64_t>(agree_total, 1)),
                static_cast<unsigned long long>(agree),
                static_cast<unsigned long long>(agree_total));
    std::printf("topk check %llu/%llu (top-1 == cpu argmax of the same scores)\n",
                static_cast<unsigned long long>(topk_ok),
                static_cast<unsigned long long>(topk_total));

    // Output checksums: the argmax ids are what the verifier consumes; the
    // logits hash covers every upstream stage.
    const int32_t* ids = draft->proposals() - 1;
    std::printf("ids:");
    for (uint32_t i = 0; i < B; ++i) std::printf(" %d", ids[i]);
    std::printf("\n");
    std::printf("id_hash    %016llx\n", static_cast<unsigned long long>(fnv1a(ids, B * sizeof(int32_t))));
    std::printf("logit_hash %016llx\n",
                static_cast<unsigned long long>(fnv1a64(draft->last_logits(), size_t(B) * cfg.vocab * sizeof(float))));
    return 0;
}