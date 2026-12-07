#pragma once

#include <cstdint>
#include <random>

namespace nuomi {

struct SamplerConfig {
    float    temperature = 1.0f;
    float    top_p       = 0.95f;
    uint32_t top_k       = 20;
    float    min_p       = 0.0f;
    uint64_t seed        = 42;
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig& cfg = {}) : cfg_(cfg), rng_(cfg.seed) {}

    int32_t sample(const float* logits, uint32_t vocab_size);
    static int32_t argmax(const float* logits, uint32_t vocab_size);

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
};

} // namespace nuomi
