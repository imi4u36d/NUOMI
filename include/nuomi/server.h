#pragma once

#include "nuomi/qwen4_model.h"
#include "nuomi/sampler.h"
#include "nuomi/tokenizer.h"
#include "nuomi/vision.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace nuomi {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t    port = 8080;
    std::string model_name = "qwen4-35b-a3b-gsq-rco";
    uint32_t    draft_n = 1;
    bool        use_mtp = true;
};

class OpenAIServer {
public:
    OpenAIServer(Qwen4ExpModel& model,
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

    Qwen4ExpModel& model_;
    const Tokenizer& tokenizer_;
    VisionEncoder* vision_ = nullptr;
    ServerConfig cfg_;

    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
    std::mutex infer_mtx_;
};

} // namespace nuomi
