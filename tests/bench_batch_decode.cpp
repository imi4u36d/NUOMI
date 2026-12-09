// Batched-decode throughput benchmark on a real checkpoint.
// Primes `--slots` independent sequences (staggered prompt lengths), then times
// steady-state one-token-per-slot decode steps. Aggregate tok/s = slots / step.
//
//   ./build/bench_batch_decode models/<model>-00001-of-00002.gguf --slots 8 --ctx 512
//   NUOMI_BATCH_LEGACY=1 ./build/bench_batch_decode ...   # per-slot state kernels (A/B)
#include "nuomi/metal_context.h"
#include "nuomi/qwen4_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace nuomi;

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint32_t next_rand() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return static_cast<uint32_t>(rng_state >> 17);
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    std::string model_path;
    uint32_t NS = 8, max_ctx = 512, prompt_len = 128, steps = 48;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--slots" && i + 1 < argc) NS = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--ctx" && i + 1 < argc) max_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--prompt" && i + 1 < argc) prompt_len = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--steps" && i + 1 < argc) steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (!a.empty() && a[0] != '-') model_path = a;
        else {
            std::printf("usage: %s <model.gguf> [--slots N] [--ctx N] [--prompt N] [--steps N]\n", argv[0]);
            return 1;
        }
    }
    if (model_path.empty()) {
        std::printf("usage: %s <model.gguf> [--slots N] [--ctx N] [--prompt N] [--steps N]\n", argv[0]);
        return 1;
    }
    NS = std::max<uint32_t>(1, std::min<uint32_t>(NS, 16));

    auto ctx = MetalContext::create();
    auto model = Qwen4ExpModel::load(*ctx, model_path, "", max_ctx, NS);
    const uint32_t vocab = model->hparams().n_vocab;
    std::printf("model loaded: slots=%u ctx=%u vocab=%u | state path=%s\n", NS, max_ctx, vocab,
                std::getenv("NUOMI_BATCH_LEGACY") ? "legacy per-slot" : "batched slots");

    // Prime each slot with a distinct random prompt (staggered lengths exercise
    // per-slot kv_start offsets).
    std::vector<int32_t> toks(NS, 0);
    for (uint32_t s = 0; s < NS; ++s) {
        const uint32_t len = prompt_len - (s * 8u) % 32u;
        std::vector<int32_t> prompt(len);
        for (uint32_t t = 0; t < len; ++t) prompt[t] = static_cast<int32_t>(next_rand() % vocab);
        model->prefill_slot(prompt, s);
        toks[s] = prompt.back();
    }

    std::vector<uint32_t> slots(NS);
    for (uint32_t s = 0; s < NS; ++s) slots[s] = s;

    auto run_step = [&]() {
        model->forward_gpu_batch_decode(toks, slots, nullptr, true);
        const int32_t* ids = model->batch_argmax_ids();
        for (uint32_t s = 0; s < NS; ++s) toks[s] = ids[s];
    };

    for (int w = 0; w < 4; ++w) run_step();

    std::vector<double> ms;
    ms.reserve(steps);
    for (uint32_t i = 0; i < steps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        run_step();
        auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    const double med = median(ms);
    double mean = 0.0;
    for (double v : ms) mean += v;
    mean /= static_cast<double>(ms.size());
    std::printf("batch decode: median %.3f ms/step, mean %.3f ms, aggregate %.1f tok/s (%u tokens/step)\n",
                med, mean, (med > 0.0) ? (1000.0 * NS / med) : 0.0, NS);
    return 0;
}
