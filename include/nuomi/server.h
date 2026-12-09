#pragma once

#include "nuomi/qwen4_model.h"
#include "nuomi/sampler.h"
#include "nuomi/tokenizer.h"
#include "nuomi/vision.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nuomi {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t    port = 8080;
    std::string model_name = "qwen4-35b-a3b-gsq-rco";
    uint32_t    draft_n = 3;
    bool        use_mtp = true;
};

// One in-flight request in batched-decode mode. The scheduler thread owns the
// model and fills `tokens`; the HTTP handler thread drains it and writes SSE.
struct BatchJob {
    std::vector<int32_t> prompt;
    size_t prompt_pos = 0;
    int32_t last_token = -1;
    uint32_t generated = 0;
    uint32_t max_tokens = 0;
    Sampler sampler;
    bool stream = false;
    bool greedy = true;
    bool done = false;
    std::atomic<bool> cancelled{false};
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::chrono::steady_clock::time_point t_start;
    std::chrono::steady_clock::time_point t_first;
    std::mutex m;
    std::condition_variable cv;
    std::deque<int32_t> tokens;
};

class OpenAIServer {
public:
    OpenAIServer(Qwen4ExpModel& model,
                 const Tokenizer& tokenizer,
                 VisionEncoder* vision,
                 const ServerConfig& cfg);
    // Multi-slot server: each slot owns an independent MetalContext + model
    // (separate KV cache / scratch), while GGUF files, zero-copy weight buffers,
    // shader libraries and pipeline states are shared process-wide.
    OpenAIServer(std::vector<std::unique_ptr<Qwen4ExpModel>> models,
                 std::vector<std::unique_ptr<MetalContext>> contexts,
                 const Tokenizer& tokenizer,
                 VisionEncoder* vision,
                 const ServerConfig& cfg);
    // Batched-decode server: one model whose cache has N sequence slots. The
    // scheduler prefills per slot and runs one T<=N forward per decode step, so
    // dense/output weights are read once for all active requests.
    OpenAIServer(std::unique_ptr<Qwen4ExpModel> model,
                 std::unique_ptr<MetalContext> context,
                 const Tokenizer& tokenizer,
                 VisionEncoder* vision,
                 const ServerConfig& cfg);
    ~OpenAIServer();

    void start_async();
    void run_blocking();
    void stop();

    uint16_t bound_port() const { return bound_port_; }
    bool is_running() const { return running_.load(); }

private:
    void accept_loop();
    void handle_client(int client_fd);
    void serve_batch_job(int client_fd, const std::string& path, std::shared_ptr<BatchJob> job);

    void scheduler_loop();
    void submit_batch_job(std::shared_ptr<BatchJob> job);

    int acquire_slot();
    void release_slot(int slot);
    struct SlotGuard {
        OpenAIServer* srv;
        int slot;
        ~SlotGuard() { if (srv) srv->release_slot(slot); }
    };

    // Batched-decode mode (n_slots > 1).
    bool batch_mode_ = false;
    Qwen4ExpModel* batch_model_ = nullptr;
    std::unique_ptr<Qwen4ExpModel> owned_batch_model_;
    std::unique_ptr<MetalContext> owned_batch_ctx_;
    std::thread sched_thread_;
    std::atomic<bool> batch_running_{false};
    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<BatchJob>> pending_jobs_;

    // Contexts must outlive models (declared first -> destroyed last).
    std::vector<std::unique_ptr<MetalContext>> owned_ctxs_;
    std::vector<std::unique_ptr<Qwen4ExpModel>> owned_models_;
    std::vector<Qwen4ExpModel*> slot_models_;
    std::vector<uint8_t> slot_busy_;
    std::mutex slot_mu_;
    std::condition_variable slot_cv_;

    const Tokenizer& tokenizer_;
    VisionEncoder* vision_ = nullptr;
    ServerConfig cfg_;

    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
};

} // namespace nuomi
