#include "nuomi/sampler.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace nuomi {

int32_t Sampler::argmax(const float* logits, uint32_t vocab_size) {
    if (vocab_size == 0) return 0;
    uint32_t i = 0;
    uint32_t bi0 = 0, bi1 = 0, bi2 = 0, bi3 = 0;
    float bv0 = logits[0], bv1 = logits[0], bv2 = logits[0], bv3 = logits[0];
    for (; i + 4u <= vocab_size; i += 4u) {
        float v0 = logits[i + 0], v1 = logits[i + 1], v2 = logits[i + 2], v3 = logits[i + 3];
        if (v0 > bv0) { bv0 = v0; bi0 = i + 0; }
        if (v1 > bv1) { bv1 = v1; bi1 = i + 1; }
        if (v2 > bv2) { bv2 = v2; bi2 = i + 2; }
        if (v3 > bv3) { bv3 = v3; bi3 = i + 3; }
    }
    float best_v = bv0;
    uint32_t best_i = bi0;
    if (bv1 > best_v || (bv1 == best_v && bi1 < best_i)) { best_v = bv1; best_i = bi1; }
    if (bv2 > best_v || (bv2 == best_v && bi2 < best_i)) { best_v = bv2; best_i = bi2; }
    if (bv3 > best_v || (bv3 == best_v && bi3 < best_i)) { best_v = bv3; best_i = bi3; }
    for (; i < vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = i;
        }
    }
    return static_cast<int32_t>(best_i);
}

int32_t Sampler::sample(const float* logits, uint32_t vocab_size) {
    if (cfg_.temperature <= 0.0f) {
        return argmax(logits, vocab_size);
    }

    const float inv_t = 1.0f / cfg_.temperature;
    uint32_t k = (cfg_.top_k > 0 && cfg_.top_k < vocab_size) ? cfg_.top_k : vocab_size;
    std::vector<std::pair<float, uint32_t>> cand;

    if (k <= 256u) {
        float hv[256];
        uint32_t hi[256];
        for (uint32_t i = 0; i < k; ++i) {
            hv[i] = logits[i];
            hi[i] = i;
        }
        // Build min-heap of size k
        for (int i = static_cast<int>(k / 2u) - 1; i >= 0; --i) {
            uint32_t cur = static_cast<uint32_t>(i);
            while (true) {
                uint32_t l = 2u * cur + 1u, r = l + 1u, sm = cur;
                if (l < k && hv[l] < hv[sm]) sm = l;
                if (r < k && hv[r] < hv[sm]) sm = r;
                if (sm == cur) break;
                std::swap(hv[cur], hv[sm]);
                std::swap(hi[cur], hi[sm]);
                cur = sm;
            }
        }
        float thresh = hv[0];
        for (uint32_t i = k; i < vocab_size; ++i) {
            float v = logits[i];
            if (v > thresh) {
                hv[0] = v;
                hi[0] = i;
                uint32_t cur = 0;
                while (true) {
                    uint32_t l = 2u * cur + 1u, r = l + 1u, sm = cur;
                    if (l < k && hv[l] < hv[sm]) sm = l;
                    if (r < k && hv[r] < hv[sm]) sm = r;
                    if (sm == cur) break;
                    std::swap(hv[cur], hv[sm]);
                    std::swap(hi[cur], hi[sm]);
                    cur = sm;
                }
                thresh = hv[0];
            }
        }
        cand.resize(k);
        for (uint32_t i = 0; i < k; ++i) {
            cand[i] = {hv[i] * inv_t, hi[i]};
        }
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    } else {
        cand.reserve(vocab_size);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            cand.push_back({logits[i] * inv_t, i});
        }
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
    }

    float mx = cand[0].first;
    float sum = 0.0f;
    for (auto& p : cand) {
        p.first = std::exp(p.first - mx);
        sum += p.first;
    }
    for (auto& p : cand) p.first /= sum;

    if (cfg_.min_p > 0.0f) {
        float thresh = cand[0].first * cfg_.min_p;
        auto it = std::find_if(cand.begin() + 1, cand.end(), [&](const auto& p) { return p.first < thresh; });
        cand.erase(it, cand.end());
    }

    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = cand.size();
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += cand[i].first;
            if (cum >= cfg_.top_p) {
                keep = i + 1;
                break;
            }
        }
        cand.resize(keep);
    }

    float rsum = 0.0f;
    for (const auto& p : cand) rsum += p.first;
    std::uniform_real_distribution<float> dist(0.0f, rsum);
    float r = dist(rng_);
    float acc = 0.0f;
    for (const auto& p : cand) {
        acc += p.first;
        if (acc >= r) return static_cast<int32_t>(p.second);
    }
    return static_cast<int32_t>(cand.back().second);
}

} // namespace nuomi
