#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "nuomi/metal_context.h"
#include "nuomi/qwen4_model.h"
#include "nuomi/sampler.h"
#include "nuomi/server.h"
#include "nuomi/synth.h"
#include "nuomi/tokenizer.h"
#include "nuomi/vision.h"

#include <arpa/inet.h>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

using namespace nuomi;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK FAILED: %s (%s:%d)\n", #cond, __FILE__, __LINE__); std::abort(); } } while (0)


static std::vector<uint8_t> create_test_png_bytes(uint32_t w, uint32_t h) {
    @autoreleasepool {
        std::vector<uint8_t> rgba(w * h * 4, 180);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                size_t p = (y * w + x) * 4;
                rgba[p + 0] = static_cast<uint8_t>((x * 4) & 255);
                rgba[p + 1] = static_cast<uint8_t>((y * 4) & 255);
                rgba[p + 2] = 128;
                rgba[p + 3] = 255;
            }
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef cg = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs,
                                                kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGImageRef img = CGBitmapContextCreateImage(cg);
        NSMutableData* png_data = [NSMutableData data];
        CGImageDestinationRef dest = CGImageDestinationCreateWithData(
            (__bridge CFMutableDataRef)png_data, CFSTR("public.png"), 1, nullptr);
        CGImageDestinationAddImage(dest, img, nullptr);
        CGImageDestinationFinalize(dest);
        CFRelease(dest);
        CGImageRelease(img);
        CGContextRelease(cg);
        CGColorSpaceRelease(cs);
        std::vector<uint8_t> out(png_data.length);
        std::memcpy(out.data(), png_data.bytes, out.size());
        return out;
    }
}

static std::string http_request(uint16_t port, const std::string& method,
                                const std::string& path, const std::string& body = "") {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    CHECK(rc == 0);

    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty()) {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

int main() {
    std::string dir = "/tmp/nuomi_test_e2e_synth";
    auto paths = generate_synthetic_qwen4_suite(dir, 2026);

    auto ctx = MetalContext::create();
    auto model_gpu = Qwen4ExpModel::load(*ctx, paths.model_part1, "", 512);
    auto model_cpu = Qwen4ExpModel::load(*ctx, paths.model_part1, "", 512);
    auto tok = Tokenizer::from_gguf(model_gpu->files());
    auto vis = VisionEncoder::load(*ctx, paths.mmproj_path);

    // 1. Tokenizer + Chat Template test
    std::string chat = tok.format_chat({{"user", "Hello Qwen4!"}}, "high", true);
    auto prompt_ids = tok.encode(chat, true);
    CHECK(!prompt_ids.empty());
    std::cout << "[PASS] Tokenizer encoded chat prompt into " << prompt_ids.size() << " tokens\n";

    // 2. Greedy CPU Reference vs GPU Standard Decode vs GPU MTP Speculative Decode
    const uint32_t gen_len = 8;
    std::vector<int32_t> cpu_toks;
    {
        std::vector<float> logits;
        model_cpu->forward_cpu_ref(prompt_ids, logits);
        int32_t t = Sampler::argmax(logits.data(), model_cpu->hparams().n_vocab);
        cpu_toks.push_back(t);
        for (uint32_t i = 1; i < gen_len; ++i) {
            model_cpu->forward_cpu_ref({t}, logits);
            t = Sampler::argmax(logits.data(), model_cpu->hparams().n_vocab);
            cpu_toks.push_back(t);
        }
    }

    auto gpu_std = model_gpu->generate_speculative(
        prompt_ids, gen_len, 0,
        [](const float* l, uint32_t v) { return Sampler::argmax(l, v); },
        [](int32_t) { return true; });

    CHECK(gpu_std == cpu_toks);
    std::cout << "[PASS] GPU standard greedy decode matches CPU reference 100% (" << gen_len << " tokens)\n";

    model_gpu->cache().reset();
    SpeculativeStats mtp_stats;
    auto gpu_mtp = model_gpu->generate_speculative(
        prompt_ids, gen_len, 3,
        [](const float* l, uint32_t v) { return Sampler::argmax(l, v); },
        [](int32_t) { return true; },
        &mtp_stats);

    CHECK(gpu_mtp == cpu_toks);
    std::cout << "[PASS] GPU MTP speculative decode (draft_n=3 + rollback) matches CPU/std 100%! (accepted="
              << mtp_stats.accepted_tokens << "/" << mtp_stats.drafted_tokens << ")\n";

    // 3. Multimodal PNG Image -> VisionEncoder -> Qwen4ExpModel
    model_gpu->cache().reset();
    auto png = create_test_png_bytes(64, 64);
    auto vimg = vis->encode_image_bytes(png.data(), png.size());
    CHECK(vimg.n_tokens == 4);
    std::vector<int32_t> img_toks(vimg.n_tokens, model_gpu->hparams().ple_image_token_id);
    std::vector<int32_t> pos4d(vimg.n_tokens * 4);
    for (uint32_t y = 0; y < vimg.grid_h; ++y) {
        for (uint32_t x = 0; x < vimg.grid_w; ++x) {
            uint32_t idx = y * vimg.grid_w + x;
            pos4d[idx * 4 + 0] = 0;
            pos4d[idx * 4 + 1] = static_cast<int32_t>(y);
            pos4d[idx * 4 + 2] = static_cast<int32_t>(x);
            pos4d[idx * 4 + 3] = 0;
        }
    }
    std::vector<float> mm_logits;
    model_gpu->forward_gpu(img_toks, mm_logits, nullptr, false, vimg.embeddings.data(), &pos4d);
    CHECK(mm_logits.size() == model_gpu->hparams().n_vocab);
    for (float x : mm_logits) CHECK(std::isfinite(x));
    std::cout << "[PASS] Multimodal PNG -> VisionEncoder -> Qwen4ExpModel end-to-end\n";

    // 4. OpenAI HTTP Server Smoke Test
    ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0; // ephemeral port
    scfg.use_mtp = true;
    scfg.draft_n = 3;
    OpenAIServer srv(*model_gpu, tok, vis.get(), scfg);
    srv.start_async();
    uint16_t port = srv.bound_port();
    CHECK(port > 0);

    std::string r_health = http_request(port, "GET", "/health");
    CHECK(r_health.find("200 OK") != std::string::npos);
    CHECK(r_health.find("nuomi-metal4") != std::string::npos);

    std::string r_models = http_request(port, "GET", "/v1/models");
    CHECK(r_models.find("200 OK") != std::string::npos);

    std::string r_chat = http_request(
        port, "POST", "/v1/chat/completions",
        R"({"model":"qwen4","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0})");
    CHECK(r_chat.find("200 OK") != std::string::npos);
    CHECK(r_chat.find("\"completion_tokens\":4") != std::string::npos);

    std::string r_stream = http_request(
        port, "POST", "/v1/chat/completions",
        R"({"model":"qwen4","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0,"stream":true})");
    CHECK(r_stream.find("200 OK") != std::string::npos);
    CHECK(r_stream.find("data: [DONE]") != std::string::npos);

    srv.stop();
    std::filesystem::remove_all(dir);
    std::cout << "[PASS] OpenAI HTTP/1.1 Server (/health, /v1/models, /v1/chat/completions, SSE streaming)\n";
    std::cout << "ALL E2E TESTS PASSED!\n";
    return 0;
}
