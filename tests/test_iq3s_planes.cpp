// IQ3_S weight planes: repack a row-major tensor into Splash's MDGG0001 plane
// layout and decode it back; the decoded values must equal the GGUF blocks.
#include "nuomi/quant.h"
#include "nuomi/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace nuomi;

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static float rf() {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return static_cast<float>(static_cast<int32_t>(rng >> 40)) / 8388608.0f;
}

static int check(uint32_t N, uint32_t K) {
    const uint32_t U = K / 256, G = K / 32;
    std::vector<float> src(static_cast<size_t>(N) * K);
    for (auto& v : src) v = rf() * 2.0f - 1.0f;

    std::vector<uint8_t> blocks(static_cast<size_t>(N) * U * sizeof(block_iq3_s));
    for (uint32_t n = 0; n < N; ++n) {
        quantize_row(GGMLType::IQ3_S, src.data() + static_cast<size_t>(n) * K,
                     blocks.data() + static_cast<size_t>(n) * U * sizeof(block_iq3_s), K);
    }

    std::vector<float> ref(static_cast<size_t>(N) * K);
    dequantize_row(GGMLType::IQ3_S, blocks.data(), ref.data(), static_cast<int64_t>(N) * K);

    std::vector<uint8_t> plane0(static_cast<size_t>(N / 64) * G * 64u * 16u);
    std::vector<uint16_t> meta(static_cast<size_t>(N / 64) * U * 64u);
    repack_iq3s_planes(blocks.data(), N, K, plane0.data(), meta.data());

    std::vector<float> got(static_cast<size_t>(N) * K);
    dequant_iq3s_planes(plane0.data(), meta.data(), N, K, got.data());

    double worst = 0.0;
    for (size_t i = 0; i < src.size(); ++i)
        worst = std::max(worst, std::fabs(double(ref[i] - got[i])));

    const bool ok = worst == 0.0;
    std::printf("IQ3_S planes: N=%u K=%u max |ref-plane| %.3g  %s\n", N, K, worst,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    int bad = 0;
    // The expert tensor shapes of Qwen4 (down 512x2048, gate/up 2048x512 as
    // rows x inputs) and a small one for the tile edges.
    for (auto [n, k] : {std::pair<uint32_t, uint32_t>{512, 2048},
                        std::pair<uint32_t, uint32_t>{2048, 2048},
                        std::pair<uint32_t, uint32_t>{256, 4096},
                        std::pair<uint32_t, uint32_t>{128, 512}}) {
        bad += check(n, k);
    }
    std::printf("%s\n", bad ? "IQ3_S PLANES TEST FAILED" : "IQ3_S PLANES TEST PASSED");
    return bad ? 1 : 0;
}
