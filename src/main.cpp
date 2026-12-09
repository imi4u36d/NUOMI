#include "nuomi/gguf.h"
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"
#include "nuomi/quant.h"
#include "nuomi/qwen4_model.h"
#include "nuomi/sampler.h"
#include "nuomi/server.h"
#include "nuomi/synth.h"
#include "nuomi/tokenizer.h"
#include "nuomi/vision.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace nuomi;

namespace {

void print_usage() {
    std::cout <<
R"(NUOMI — Native Apple M5 Max Metal 4 LLM Inference Engine (Qwen4-35B-A3B-GSQ-RCO-GGUF)

Usage:
  nuomi inspect <model.gguf> [--ple <ngram.gguf>] [--mmproj <mmproj.gguf>]
  nuomi run -m <model.gguf> [--ple <ngram.gguf>] [--mmproj <mmproj.gguf>] [--image <img.png>]
            [-p <prompt>] [--max-tokens 256] [--temp 1.0] [--top-p 0.95] [--top-k 20]
            [--mtp] [--no-mtp] [--draft-n 1] [--reasoning-effort high] [--ctx 8192] [--profile]
  nuomi serve -m <model.gguf> [--ple <ngram.gguf>] [--mmproj <mmproj.gguf>]
              [--host 127.0.0.1] [--port 8080] [--draft-n 3] [--ctx 8192] [--slots 8]
  nuomi bench [--synthetic-35b | -m <model.gguf>]
  nuomi gen-synth -o <output_dir>
)";
}

int cmd_inspect(int argc, char** argv) {
    if (argc < 3) { print_usage(); return 1; }
    std::string model_path = argv[2];
    std::string ple_path, mmproj_path;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
    }

    auto files = GGUFModelFiles::open(model_path, ple_path);
    std::cout << "Loaded " << files->files().size() << " GGUF file(s):\n";
    for (const auto& f : files->files()) {
        std::cout << "  - " << f->path() << " (" << (f->file_size() / 1e9) << " GB, "
                  << f->tensors().size() << " tensors)\n";
    }
    std::cout << "Architecture: " << files->get_str("general.architecture").value_or("unknown") << "\n";
    std::cout << "n_embd=" << files->get_u32("qwen4exp.embedding_length").value_or(0)
              << " n_head=" << files->get_u32("qwen4exp.attention.head_count").value_or(0)
              << " n_head_kv=" << files->get_u32("qwen4exp.attention.head_count_kv").value_or(0)
              << " n_expert=" << files->get_u32("qwen4exp.expert_count").value_or(0)
              << " top_k=" << files->get_u32("qwen4exp.expert_used_count").value_or(0) << "\n";

    std::map<std::string, uint32_t> counts;
    std::map<std::string, size_t> bytes;
    size_t total_bytes = 0;
    for (const auto* t : files->all_tensors()) {
        std::string tn = ggml_type_name(t->type);
        counts[tn]++;
        bytes[tn] += t->nbytes;
        total_bytes += t->nbytes;
    }
    std::cout << "Total tensors: " << files->all_tensors().size()
              << " | Total weight bytes: " << (total_bytes / 1e9) << " GB\nQuant histogram:\n";
    for (const auto& kv : counts) {
        std::cout << "  " << kv.first << ": " << kv.second << " tensors ("
                  << (bytes[kv.first] / 1e6) << " MB)\n";
    }
    if (!mmproj_path.empty()) {
        auto vf = GGUFFile::open(mmproj_path);
        const auto* pm = vf->get_meta("clip.projector_type");
        std::cout << "Vision mmproj: " << mmproj_path << " (" << vf->tensors().size() << " tensors, "
                  << (pm ? pm->as_str() : "unknown") << ")\n";
    }
    return 0;
}

int cmd_run(int argc, char** argv) {
    std::string model_path, ple_path, mmproj_path, image_path, prompt = "Hello!";
    std::string effort = "high";
    uint32_t max_tokens = 128, top_k = 20, draft_n = 3, max_ctx = 8192;
    float temp = -1.0f, top_p = 0.95f;
    bool use_mtp = true;
    bool profile = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--draft-n" && i + 1 < argc) draft_n = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--ctx" && i + 1 < argc) max_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--reasoning-effort" && i + 1 < argc) effort = argv[++i];
        else if (a == "--mtp") use_mtp = true;
        else if (a == "--no-mtp") use_mtp = false;
        else if (a == "--profile") profile = true;
    }
    if (model_path.empty()) { std::cerr << "Error: -m <model.gguf> is required\n"; return 1; }

    auto ctx = MetalContext::create();
    std::cout << "[NUOMI] Device: " << ctx->device_info().name << " | UMA=" << ctx->device_info().has_unified_memory << "\n";

    auto model = Qwen4ExpModel::load(*ctx, model_path, ple_path, max_ctx);
    auto tok = Tokenizer::from_gguf(model->files());
    if (temp < 0.0f) temp = model->hparams().default_temp;

    std::unique_ptr<VisionEncoder> vision;
    std::string user_text = prompt;
    VisionEncodedImage vimg{};
    bool has_image = (!mmproj_path.empty() && !image_path.empty());
    if (has_image) {
        vision = VisionEncoder::load(*ctx, mmproj_path);
        vimg = vision->encode_image_file(image_path);
        user_text = "<|vision_start|><|image_pad|><|vision_end|>\n" + prompt;
    }

    std::string formatted = tok.format_chat({{"user", user_text}}, effort, true);
    auto prompt_ids = tok.encode(formatted, true);
    if (prompt_ids.empty()) prompt_ids.push_back(0);

    if (has_image) {
        int32_t img_pad_id = tok.find_token("<|image_pad|>");
        if (img_pad_id < 0) img_pad_id = model->hparams().ple_image_token_id;
        auto it_pad = std::find(prompt_ids.begin(), prompt_ids.end(), img_pad_id);
        if (it_pad != prompt_ids.end()) {
            std::vector<int32_t> prefix(prompt_ids.begin(), it_pad);
            std::vector<int32_t> suffix(it_pad + 1, prompt_ids.end());

            std::vector<float> dummy_logits;
            if (!prefix.empty()) {
                model->forward_gpu(prefix, dummy_logits, nullptr, false);
            }
            const int32_t p0 = static_cast<int32_t>(prefix.size());
            std::vector<int32_t> img_toks(vimg.n_tokens, model->hparams().ple_image_token_id);
            std::vector<int32_t> pos4d(vimg.n_tokens * 4);
            for (uint32_t y = 0; y < vimg.grid_h; ++y) {
                for (uint32_t x = 0; x < vimg.grid_w; ++x) {
                    uint32_t idx = y * vimg.grid_w + x;
                    pos4d[idx * 4 + 0] = p0;
                    pos4d[idx * 4 + 1] = p0 + static_cast<int32_t>(y);
                    pos4d[idx * 4 + 2] = p0 + static_cast<int32_t>(x);
                    pos4d[idx * 4 + 3] = 0;
                }
            }
            model->forward_gpu(img_toks, dummy_logits, nullptr, false, vimg.embeddings.data(), &pos4d);
            // Adjust suffix + generated 1D positions to start after 2D grid extent
            const int32_t suf_start = p0 + static_cast<int32_t>(std::max(vimg.grid_h, vimg.grid_w));
            model->cache().set_pos_offset(suf_start - static_cast<int32_t>(model->cache().seq_len()));
            prompt_ids = std::move(suffix);
        }
    }

    Sampler sampler({temp, top_p, top_k, 0.0f, 42});
    SpeculativeStats stats;
    const bool greedy_gpu = (temp <= 0.0f);
    auto gen = model->generate_speculative(
        prompt_ids, max_tokens, use_mtp ? draft_n : 0,
        [&](const float* logits, uint32_t v) { return sampler.sample(logits, v); },
        [&](int32_t id) {
            if (tok.is_eos(id)) return false;
            std::cout << tok.decode_token(id) << std::flush;
            return true;
        },
        &stats, greedy_gpu);

    std::cout << "\n---\n[NUOMI] Prefill: " << prompt_ids.size() << " tok in " << stats.prefill_ms << " ms ("
              << (stats.prefill_ms > 0 ? prompt_ids.size() * 1000.0 / stats.prefill_ms : 0.0) << " tok/s)\n"
              << "[NUOMI] Decode:  " << gen.size() << " tok in " << stats.decode_ms << " ms ("
              << (stats.decode_ms > 0 ? gen.size() * 1000.0 / stats.decode_ms : 0.0) << " tok/s)";
    if (stats.drafted_tokens > 0) {
        std::cout << " | MTP accept: " << stats.accepted_tokens << "/" << stats.drafted_tokens;
    }
    std::cout << "\n";
    if (profile) {
        std::cout << "[NUOMI][Profile] PLE gather: " << stats.ple_gather_ms << " ms"
                  << " | GPU trunk: " << stats.gpu_trunk_ms << " ms"
                  << " | GPU MTP: " << stats.gpu_mtp_ms << " ms"
                  << " | Steps: " << stats.total_steps << "\n";
    }
    return 0;
}

int cmd_serve(int argc, char** argv) {
    ServerConfig cfg;
    std::string model_path, ple_path, mmproj_path;
    uint32_t max_ctx = 8192;
    uint32_t slots = 8;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) cfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc) cfg.port = static_cast<uint16_t>(std::stoul(argv[++i]));
        else if (a == "--draft-n" && i + 1 < argc) cfg.draft_n = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--ctx" && i + 1 < argc) max_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--slots" && i + 1 < argc) slots = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--no-mtp") cfg.use_mtp = false;
    }
    if (model_path.empty()) { std::cerr << "Error: -m <model.gguf> is required\n"; return 1; }
    slots = std::max<uint32_t>(1, std::min<uint32_t>(slots, 16));

    // slots == 1 keeps the single-sequence MTP path. slots > 1 uses one model
    // with N sequence slots and the batched-decode scheduler (dense/output weights
    // read once for all active requests; MTP is disabled in batched mode).
    auto ctx = MetalContext::create();
    auto model = Qwen4ExpModel::load(*ctx, model_path, ple_path, max_ctx,
                                     slots == 1 ? 1u : slots);
    auto tok = Tokenizer::from_gguf(model->files());

    std::unique_ptr<MetalContext> vision_ctx;
    std::unique_ptr<VisionEncoder> vision;
    if (!mmproj_path.empty()) {
        vision_ctx = MetalContext::create();
        vision = VisionEncoder::load(*vision_ctx, mmproj_path);
    }

    // Optional startup readahead: the first prefill otherwise pays ~1 s of cold
    // mmap page-in for the active weights. Opt in with NUOMI_PREFETCH=1.
    if (const char* pf = std::getenv("NUOMI_PREFETCH"); pf && std::strcmp(pf, "0") != 0) {
        Qwen4ExpModel* m = model.get();
        std::thread([m] { m->prefetch_weights(); }).detach();
        std::cout << "[NUOMI] Prefetching model weights in background (NUOMI_PREFETCH)\n";
    }

    std::cout << "[NUOMI] Serving OpenAI API on http://" << cfg.host << ":" << cfg.port
              << " with " << slots << " slot(s)"
              << (slots > 1 ? " (batched decode)" : "") << "\n";

    if (slots > 1) {
        OpenAIServer srv(std::move(model), std::move(ctx), tok, vision.get(), cfg);
        srv.run_blocking();
    } else {
        OpenAIServer srv(*model, tok, vision.get(), cfg);
        srv.run_blocking();
    }
    return 0;
}

int cmd_gen_synth(int argc, char** argv) {
    std::string out_dir = "./synth_qwen4";
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "-o" && i + 1 < argc) out_dir = argv[++i];
    }
    auto p = generate_synthetic_qwen4_suite(out_dir);
    std::cout << "Generated synthetic multi-part Qwen4Exp GGUF suite:\n"
              << "  Part 1 (model + MTP): " << p.model_part1 << "\n"
              << "  Part 2 (ngram PLE):   " << p.model_part2_ngram << "\n"
              << "  Vision mmproj:        " << p.mmproj_path << "\n";
    return 0;
}

int cmd_bench() {
    auto ctx = MetalContext::create();
    const auto& info = ctx->device_info();
    std::cout << "=== NUOMI M5 Max Micro-Benchmark ===\n";
    std::cout << "GPU: " << info.name << " | MaxWorkingSet: " << (info.recommended_max_working_set_bytes / (1024ULL * 1024ULL))
              << " MB | UMA: " << info.has_unified_memory << "\n";
    double gbps = ctx->measure_uma_bandwidth_gbps(256ULL * 1024ULL * 1024ULL, 10);
    std::cout << "Measured UMA Copy Bandwidth: " << gbps << " GB/s\n";

    // Quick MPP GEMM M=512, N=2048, K=2048
    const uint32_t M = 512, N = 2048, K = 2048;
    auto A = ctx->alloc_shared(M * K * sizeof(uint16_t));
    auto B = ctx->alloc_shared(N * K * sizeof(uint16_t));
    auto C = ctx->alloc_shared(M * N * sizeof(float));
    k_mpp_gemm_nt(*ctx, {A.get(), 0}, {B.get(), 0}, {C.get(), 0}, M, N, K);
    double total_ms = 0.0;
    for (int i = 0; i < 10; ++i) {
        ctx->begin_batch();
        k_mpp_gemm_nt(*ctx, {A.get(), 0}, {B.get(), 0}, {C.get(), 0}, M, N, K);
        ctx->end_batch_and_wait();
        total_ms += ctx->last_gpu_ms();
    }
    double tflops = (2.0 * M * N * K) / ((total_ms / 10.0) * 1e9);
    std::cout << "Metal 4 MPP matmul2d (512x2048x2048 FP16->F32): " << tflops << " TFLOPS (" << (total_ms / 10.0) << " ms)\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 1; }
    std::string cmd = argv[1];
    try {
        if (cmd == "--help" || cmd == "-h") { print_usage(); return 0; }
        if (cmd == "inspect") return cmd_inspect(argc, argv);
        if (cmd == "run") return cmd_run(argc, argv);
        if (cmd == "serve") return cmd_serve(argc, argv);
        if (cmd == "gen-synth") return cmd_gen_synth(argc, argv);
        if (cmd == "bench") return cmd_bench();
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
