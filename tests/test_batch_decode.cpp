// Batched decode equivalence: N independent sequence slots in one T=N forward
// vs. N single-sequence models stepped one token at a time (both prefilled
// through the same prefill path). Exercises per-slot KV/GDN/PLE state, QSA
// dense+sparse selection, and varied slot lengths. NUOMI_BATCH_TEST_SLOTS
// selects N (1..16, default 8).
#include "nuomi/metal_context.h"
#include "nuomi/qwen4_model.h"
#include "nuomi/synth.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace nuomi;

static uint64_t rng_state = 0x123456789abcdefull;
static uint32_t next_rand() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return static_cast<uint32_t>(rng_state >> 17);
}

int main() {
    const char* dir = "/tmp/nuomi_batch_test";
    std::system(("rm -rf " + std::string(dir)).c_str());
    auto paths = generate_synthetic_qwen4_suite(dir, 2026);
    auto ctx = MetalContext::create();

    uint32_t NS = 8;
    if (const char* e = std::getenv("NUOMI_BATCH_TEST_SLOTS")) {
        NS = std::max<uint32_t>(1, std::min<uint32_t>(16, static_cast<uint32_t>(std::stoul(e))));
    }
    auto batch = Qwen4ExpModel::load(*ctx, paths.model_part1, "", 512, NS);
    std::vector<std::unique_ptr<Qwen4ExpModel>> refs;
    for (uint32_t i = 0; i < NS; ++i) refs.push_back(Qwen4ExpModel::load(*ctx, paths.model_part1, "", 512, 1));

    const uint32_t vocab = batch->hparams().n_vocab;
    std::printf("n_vocab=%u n_layer=%u experts=%u top_k=%u\n", vocab, batch->hparams().n_layer,
                batch->hparams().n_expert, batch->hparams().n_expert_used);

    // tokens[s][step]
    const uint32_t warm = 24;
    std::vector<std::vector<int32_t>> toks(NS, std::vector<int32_t>(warm));
    for (uint32_t s = 0; s < NS; ++s)
        for (uint32_t t = 0; t < warm; ++t) toks[s][t] = static_cast<int32_t>(next_rand() % vocab);

    // Stagger initial lengths so slots have different kv_starts.
    uint32_t pref_cap = NS;
    if (const char* e = std::getenv("NUOMI_BATCH_TEST_MAXPREFILL")) {
        pref_cap = std::min<uint32_t>(NS, static_cast<uint32_t>(std::stoul(e)));
    }
    for (uint32_t s = 0; s < NS; ++s) {
        // Prefill the same prefix on both sides through the same prefill path, so
        // this test isolates decode-time batching (the prefill kernels themselves
        // are covered by the e2e GPU-vs-CPU suite).
        const uint32_t n_pre = std::min(s, pref_cap);
        if (n_pre > 0) {
            std::vector<int32_t> prefix(toks[s].begin(), toks[s].begin() + n_pre);
            batch->prefill_slot(prefix, s);
            refs[s]->prefill_slot(prefix, 0);
        }
    }

    double worst = 0.0, worst_ref = 0.0;
    uint32_t checked = 0;
    std::vector<double> worst_slot(NS, 0.0);
    for (uint32_t t = 0; t < warm; ++t) {
        std::vector<int32_t> bt;
        std::vector<uint32_t> bs;
        for (uint32_t s = 0; s < NS; ++s) { bt.push_back(toks[s][t]); bs.push_back(s); }
        std::vector<float> blogits;
        batch->forward_gpu_batch_decode(bt, bs, &blogits, false);
        for (uint32_t s = 0; s < NS; ++s) {
            std::vector<float> rlogits;
            refs[s]->forward_gpu({toks[s][t]}, rlogits);
            for (uint32_t v = 0; v < vocab; ++v) {
                double a = blogits[size_t(s) * vocab + v];
                double b = rlogits[v];
                double d = std::fabs(a - b);
                worst = std::max(worst, d);
                worst_slot[s] = std::max(worst_slot[s], d);
                worst_ref = std::max(worst_ref, std::fabs(b));
                checked++;
            }
        }
        if ((t + 1) % 8 == 0 || (NS > 8 && t < 3)) {
            std::printf("step %2u: max|dlogit|=%.6g (max|ref|=%.4g)\n", t + 1, worst, worst_ref);
            if (NS > 8) {
                std::printf("  per-slot:");
                for (uint32_t s = 0; s < NS; ++s) std::printf(" %.2g", worst_slot[s]);
                std::printf("\n");
            }
        }
    }

    const double rel = (worst_ref > 0) ? worst / worst_ref : worst;
    std::printf("checked %u logits, max|dlogit|=%.6g, max|ref|=%.6g, rel=%.6g\n", checked, worst, worst_ref, rel);
    if (rel > 0.02 && worst > 0.05) {
        std::printf("FAIL: batched decode diverges from single-sequence reference\n");
        return 1;
    }
    std::printf("PASS: batched decode matches %u single-sequence references\n", NS);
    return 0;
}
