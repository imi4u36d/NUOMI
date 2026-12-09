#include "nuomi/server.h"

#include <arpa/inet.h>
#include <cctype>
#include <chrono>
#include <cstring>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>

namespace nuomi {

namespace {

// Minimal self-contained JSON value & recursive-descent parser
struct JsonVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        auto* p = get(k);
        return (p && p->type == STR) ? p->str : def;
    }
    double get_num(const std::string& k, double def) const {
        auto* p = get(k);
        return (p && p->type == NUM) ? p->num : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        auto* p = get(k);
        return (p && p->type == BOOL) ? p->b : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    JsonVal parse() {
        skip_ws();
        return parse_val();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    char get() { return pos_ < s_.size() ? s_[pos_++] : '\0'; }

    std::string parse_str() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 <= s_.size()) {
                            uint32_t cp = static_cast<uint32_t>(std::stoul(s_.substr(pos_, 4), nullptr, 16));
                            pos_ += 4;
                            if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
                            else if (cp <= 0x7FF) {
                                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string");
    }

    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '"') {
            JsonVal v; v.type = JsonVal::STR; v.str = parse_str(); return v;
        }
        if (c == '{') {
            get();
            JsonVal v; v.type = JsonVal::OBJ;
            skip_ws();
            if (peek() == '}') { get(); return v; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (get() != ':') throw std::runtime_error("Expected ':'");
                v.obj[k] = parse_val();
                skip_ws();
                char nxt = get();
                if (nxt == '}') break;
                if (nxt != ',') throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            get();
            JsonVal v; v.type = JsonVal::ARR;
            skip_ws();
            if (peek() == ']') { get(); return v; }
            while (pos_ < s_.size()) {
                v.arr.push_back(parse_val());
                skip_ws();
                char nxt = get();
                if (nxt == ']') break;
                if (nxt != ',') throw std::runtime_error("Expected ',' or ']'");
            }
            return v;
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; JsonVal v; v.type = JsonVal::BOOL; v.b = true; return v;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; JsonVal v; v.type = JsonVal::BOOL; v.b = false; return v;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; return JsonVal{};
        }
        size_t start = pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
               s_[pos_] == '-' || s_[pos_] == '+' || s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
        }
        if (pos_ == start) throw std::runtime_error("Invalid JSON value");
        JsonVal v; v.type = JsonVal::NUM; v.num = std::stod(s_.substr(start, pos_ - start));
        return v;
    }
};

// Length of the longest prefix of `s` that ends on a UTF-8 code-point boundary.
// Byte-level BPE tokens can split a multi-byte character; buffering the tail keeps
// each SSE event valid UTF-8 (and valid JSON) on its own.
size_t utf8_safe_len(const std::string& s) {
    size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0u) == 0x80u) continue; // continuation byte, look further back
        size_t need = (c < 0x80u) ? 1 : (c < 0xE0u) ? 2 : (c < 0xF0u) ? 3 : (c < 0xF8u) ? 4 : 1;
        if (need == 1) return n;
        return (back >= need) ? n : (n - back);
    }
    return n;
}

std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_http_response(int fd, int code, const std::string& status,
                        const std::string& content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type\r\n"
        << "Access-Control-Max-Age: 86400\r\n\r\n"
        << body;
    std::string msg = oss.str();
    send_all(fd, msg.data(), msg.size());
}

} // namespace

OpenAIServer::OpenAIServer(Qwen4ExpModel& model,
                           const Tokenizer& tokenizer,
                           VisionEncoder* vision,
                           const ServerConfig& cfg)
    : tokenizer_(tokenizer), vision_(vision), cfg_(cfg) {
    slot_models_.push_back(&model);
    slot_busy_.assign(1, 0);
}

OpenAIServer::OpenAIServer(std::vector<std::unique_ptr<Qwen4ExpModel>> models,
                           std::vector<std::unique_ptr<MetalContext>> contexts,
                           const Tokenizer& tokenizer,
                           VisionEncoder* vision,
                           const ServerConfig& cfg)
    : owned_ctxs_(std::move(contexts)),
      owned_models_(std::move(models)),
      tokenizer_(tokenizer), vision_(vision), cfg_(cfg) {
    slot_models_.reserve(owned_models_.size());
    for (auto& m : owned_models_) slot_models_.push_back(m.get());
    slot_busy_.assign(slot_models_.size(), 0);
}

OpenAIServer::OpenAIServer(std::unique_ptr<Qwen4ExpModel> model,
                           std::unique_ptr<MetalContext> context,
                           const Tokenizer& tokenizer,
                           VisionEncoder* vision,
                           const ServerConfig& cfg)
    : batch_model_(model.get()),
      owned_batch_model_(std::move(model)),
      owned_batch_ctx_(std::move(context)),
      tokenizer_(tokenizer), vision_(vision), cfg_(cfg) {
    batch_mode_ = batch_model_ && batch_model_->cache().n_slots() > 1;
}

void OpenAIServer::submit_batch_job(std::shared_ptr<BatchJob> job) {
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        pending_jobs_.push_back(std::move(job));
    }
    sched_cv_.notify_one();
}

void OpenAIServer::scheduler_loop() {
    Qwen4ExpModel& m = *batch_model_;
    const uint32_t NS = m.cache().n_slots();
    const uint32_t vocab = m.hparams().n_vocab;
    // Bound prefill work per iteration so other sequences keep decoding.
    const uint32_t chunk = 512;
    std::vector<std::shared_ptr<BatchJob>> active(NS);
    std::vector<int32_t> toks;
    std::vector<uint32_t> slots;
    std::vector<float> logits;

    while (batch_running_.load()) {
        bool work = false;

        // 1. Admit queued requests into free slots.
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            while (!pending_jobs_.empty()) {
                int free_slot = -1;
                for (uint32_t i = 0; i < NS; ++i) if (!active[i]) { free_slot = static_cast<int>(i); break; }
                if (free_slot < 0) break;
                auto job = pending_jobs_.front();
                pending_jobs_.pop_front();
                job->t_start = std::chrono::steady_clock::now();
                active[static_cast<size_t>(free_slot)] = job;
                m.cache().reset(static_cast<uint32_t>(free_slot));
                work = true;
            }
        }

        // 2. Drop cancelled jobs.
        for (uint32_t i = 0; i < NS; ++i) {
            if (active[i] && active[i]->cancelled.load() && !active[i]->done) {
                m.cache().reset(i);
                active[i].reset();
                work = true;
            }
        }

        // 3. One prefill chunk (the final prompt token is fed through the decode
        //    batch so we get logits for the first generated token).
        bool prefilled = false;
        for (uint32_t i = 0; i < NS && !prefilled; ++i) {
            auto& job = active[i];
            if (!job || job->done || job->cancelled.load()) continue;
            const size_t P = job->prompt.size();
            if (job->prompt_pos >= P) continue;
            if (P == 1u) {
                job->last_token = job->prompt[0];
                job->prompt_pos = P;
                work = true;
                continue;
            }
            if (job->prompt_pos + 1u >= P) {
                job->last_token = job->prompt[P - 1u];
                job->prompt_pos = P;
                work = true;
                continue;
            }
            const size_t n = std::min<size_t>(chunk, P - 1u - job->prompt_pos);
            std::vector<int32_t> part(job->prompt.begin() + job->prompt_pos,
                                      job->prompt.begin() + job->prompt_pos + n);
            m.prefill_slot(part, i);
            job->prompt_pos += n;
            prefilled = true;
            work = true;
        }

        // 4. Decode all ready slots in one T<=NS forward.
        toks.clear();
        slots.clear();
        bool any_sampling = false;
        for (uint32_t i = 0; i < NS; ++i) {
            auto& job = active[i];
            if (!job || job->done || job->cancelled.load()) continue;
            if (job->prompt_pos < job->prompt.size() || job->last_token < 0) continue;
            toks.push_back(job->last_token);
            slots.push_back(i);
            any_sampling = any_sampling || !job->greedy;
        }
        if (!toks.empty()) {
            m.forward_gpu_batch_decode(toks, slots, any_sampling ? &logits : nullptr, true);
            const int32_t* ids = m.batch_argmax_ids();
            for (size_t j = 0; j < toks.size(); ++j) {
                const uint32_t slot = slots[j];
                auto job = active[slot];
                int32_t next = job->greedy
                    ? ids[j]
                    : job->sampler.sample(logits.data() + j * vocab, vocab);
                auto now = std::chrono::steady_clock::now();
                if (job->generated == 0u) {
                    job->t_first = now;
                    job->prefill_ms = std::chrono::duration<double, std::milli>(now - job->t_start).count();
                }
                const bool eos = tokenizer_.is_eos(next);
                if (!eos) {
                    {
                        std::lock_guard<std::mutex> lk(job->m);
                        job->tokens.push_back(next);
                        job->generated += 1u;
                    }
                    job->cv.notify_all();
                }
                job->last_token = next;
                if (eos || job->generated >= job->max_tokens) {
                    job->decode_ms = std::chrono::duration<double, std::milli>(now - job->t_first).count();
                    {
                        std::lock_guard<std::mutex> lk(job->m);
                        job->done = true;
                    }
                    job->cv.notify_all();
                    m.cache().reset(slot);
                    active[slot].reset();
                }
            }
            work = true;
        }

        if (!work) {
            std::unique_lock<std::mutex> lk(sched_mu_);
            sched_cv_.wait_for(lk, std::chrono::milliseconds(2), [&] { return !pending_jobs_.empty(); });
        }
    }
}

int OpenAIServer::acquire_slot() {
    std::unique_lock<std::mutex> lk(slot_mu_);
    slot_cv_.wait(lk, [&] {
        for (uint8_t b : slot_busy_) if (!b) return true;
        return false;
    });
    for (size_t i = 0; i < slot_busy_.size(); ++i) {
        if (!slot_busy_[i]) {
            slot_busy_[i] = 1;
            return static_cast<int>(i);
        }
    }
    return 0;
}

void OpenAIServer::release_slot(int slot) {
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        if (slot >= 0 && static_cast<size_t>(slot) < slot_busy_.size()) slot_busy_[slot] = 0;
    }
    slot_cv_.notify_one();
}

OpenAIServer::~OpenAIServer() {
    stop();
}

void OpenAIServer::start_async() {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("socket() failed");

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("bind() failed on port " + std::to_string(cfg_.port));
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
        bound_port_ = ntohs(addr.sin_port);
    }
    if (::listen(listen_fd_, 64) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("listen() failed");
    }

    running_.store(true);
    if (batch_mode_) {
        batch_running_.store(true);
        sched_thread_ = std::thread(&OpenAIServer::scheduler_loop, this);
    }
    accept_thread_ = std::thread(&OpenAIServer::accept_loop, this);
}

void OpenAIServer::run_blocking() {
    start_async();
    if (accept_thread_.joinable()) accept_thread_.join();
}

void OpenAIServer::stop() {
    running_.store(false);
    batch_running_.store(false);
    sched_cv_.notify_all();
    if (sched_thread_.joinable()) sched_thread_.join();
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
}

void OpenAIServer::serve_batch_job(int cfd, const std::string& path, std::shared_ptr<BatchJob> job) {
    auto drain = [&]() {
        std::deque<int32_t> out;
        {
            std::unique_lock<std::mutex> lk(job->m);
            job->cv.wait_for(lk, std::chrono::milliseconds(50),
                             [&] { return !job->tokens.empty() || job->done; });
            out.swap(job->tokens);
        }
        return out;
    };

    if (job->stream) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n";
        if (!send_all(cfd, hdr.data(), hdr.size())) { job->cancelled.store(true); return; }

        uint32_t n_gen = 0;
        std::string utf8_pending;
        auto emit = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            std::string chunk;
            if (path == "/v1/chat/completions") {
                chunk = "data: {\"id\":\"nuomi-1\",\"object\":\"chat.completion.chunk\",\"model\":" +
                        json_escape(cfg_.model_name) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_escape(piece) +
                        "},\"finish_reason\":null}]}\n\n";
            } else {
                chunk = "data: {\"id\":\"nuomi-1\",\"object\":\"text_completion\",\"model\":" +
                        json_escape(cfg_.model_name) + ",\"choices\":[{\"index\":0,\"text\":" +
                        json_escape(piece) + ",\"finish_reason\":null}]}\n\n";
            }
            return send_all(cfd, chunk.data(), chunk.size());
        };
        while (true) {
            auto out = drain();
            for (int32_t tok : out) {
                n_gen += 1;
                utf8_pending += tokenizer_.decode_token(tok);
                size_t cut = utf8_safe_len(utf8_pending);
                if (cut == 0) continue;
                std::string piece = utf8_pending.substr(0, cut);
                utf8_pending.erase(0, cut);
                if (!emit(piece)) { job->cancelled.store(true); return; }
            }
            if (job->done && out.empty()) break;
            if (job->cancelled.load()) return;
        }
        if (!utf8_pending.empty()) emit(utf8_pending);
        {
            double dec_ms = job->decode_ms > 0 ? job->decode_ms : 0.0;
            double pre_ms = job->prefill_ms > 0 ? job->prefill_ms : 0.0;
            std::ostringstream met;
            met << "event: metrics\ndata: {\"usage\":{\"prompt_tokens\":" << job->prompt.size()
                << ",\"completion_tokens\":" << n_gen
                << ",\"total_tokens\":" << (job->prompt.size() + n_gen) << "}"
                << ",\"timings\":{\"prefill_ms\":" << pre_ms
                << ",\"prefill_tok_s\":" << (pre_ms > 0 ? job->prompt.size() * 1000.0 / pre_ms : 0.0)
                << ",\"decode_ms\":" << dec_ms
                << ",\"decode_tok_s\":" << (dec_ms > 0 ? n_gen * 1000.0 / dec_ms : 0.0) << "}}\n\n";
            std::string ms = met.str();
            send_all(cfd, ms.data(), ms.size());
        }
        const std::string done = "data: [DONE]\n\n";
        send_all(cfd, done.data(), done.size());
        return;
    }

    std::string full_text;
    while (true) {
        auto out = drain();
        for (int32_t tok : out) full_text += tokenizer_.decode_token(tok);
        if (job->done && out.empty()) break;
        if (job->cancelled.load()) return;
    }
    uint32_t n_gen = 0;
    {
        std::lock_guard<std::mutex> lk(job->m);
        n_gen = job->generated;
    }
    std::ostringstream out;
    if (path == "/v1/chat/completions") {
        out << "{\"id\":\"nuomi-1\",\"object\":\"chat.completion\",\"model\":" << json_escape(cfg_.model_name)
            << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
            << json_escape(full_text) << "},\"finish_reason\":\"stop\"}]";
    } else {
        out << "{\"id\":\"nuomi-1\",\"object\":\"text_completion\",\"model\":" << json_escape(cfg_.model_name)
            << ",\"choices\":[{\"index\":0,\"text\":" << json_escape(full_text)
            << ",\"finish_reason\":\"stop\"}]";
    }
    out << ",\"usage\":{\"prompt_tokens\":" << job->prompt.size()
        << ",\"completion_tokens\":" << n_gen
        << ",\"total_tokens\":" << (job->prompt.size() + n_gen) << "}";
    double dec_ms = job->decode_ms > 0 ? job->decode_ms : 0.0;
    double pre_ms = job->prefill_ms > 0 ? job->prefill_ms : 0.0;
    out << ",\"timings\":{\"prefill_ms\":" << pre_ms
        << ",\"prefill_tok_s\":" << (pre_ms > 0 ? job->prompt.size() * 1000.0 / pre_ms : 0.0)
        << ",\"decode_ms\":" << dec_ms
        << ",\"decode_tok_s\":" << (dec_ms > 0 ? n_gen * 1000.0 / dec_ms : 0.0) << "}}";
    send_http_response(cfd, 200, "OK", "application/json", out.str());
}

void OpenAIServer::accept_loop() {
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cfd < 0) {
            if (!running_.load()) break;
            continue;
        }
        std::thread(&OpenAIServer::handle_client, this, cfd).detach();
    }
}

void OpenAIServer::handle_client(int cfd) {
    struct FdGuard {
        int fd;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } guard{cfd};

    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) return;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 1024 * 1024) return;
    }

    std::string hdrs = raw.substr(0, hdr_end);
    std::string body = raw.substr(hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? hdrs.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return;
    std::string method = hdrs.substr(0, sp1);
    std::string path   = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);

    size_t content_len = 0;
    {
        std::istringstream hs(hdrs);
        std::string line;
        while (std::getline(hs, line)) {
            std::string lower = line;
            for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (lower.rfind("content-length:", 0) == 0) {
                content_len = static_cast<size_t>(std::stoul(line.substr(15)));
            }
        }
    }
    while (body.size() < content_len) {
        ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }

    if (method == "OPTIONS") {
        send_http_response(cfd, 200, "OK", "text/plain", "");
        return;
    }
    if (method == "GET" && path == "/health") {
        send_http_response(cfd, 200, "OK", "application/json", "{\"status\":\"ok\",\"engine\":\"nuomi-metal4\"}");
        return;
    }
    if (method == "GET" && path == "/v1/models") {
        std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":" + json_escape(cfg_.model_name) +
                           ",\"object\":\"model\",\"owned_by\":\"nuomi\"}]}";
        send_http_response(cfd, 200, "OK", "application/json", resp);
        return;
    }

    if (method != "POST" || (path != "/v1/chat/completions" && path != "/v1/completions")) {
        send_http_response(cfd, 404, "Not Found", "application/json", "{\"error\":\"not_found\"}");
        return;
    }

    try {
        JsonVal req = JsonParser(body).parse();
        bool stream = req.get_bool("stream", false);
        uint32_t max_tokens = static_cast<uint32_t>(std::max(1.0, req.get_num("max_tokens", 256.0)));
        const auto& hp0 = (batch_mode_ ? batch_model_ : slot_models_.front())->hparams();
        float temp = static_cast<float>(req.get_num("temperature", hp0.default_temp));
        float top_p = static_cast<float>(req.get_num("top_p", hp0.default_top_p));
        uint32_t top_k = static_cast<uint32_t>(req.get_num("top_k", hp0.default_top_k));
        std::string effort = req.get_str("reasoning_effort", "high");

        std::string prompt_text;
        if (path == "/v1/completions") {
            prompt_text = req.get_str("prompt", "");
        } else {
            std::vector<ChatMessage> msgs;
            if (const auto* marr = req.get("messages"); marr && marr->type == JsonVal::ARR) {
                for (const auto& item : marr->arr) {
                    std::string role = item.get_str("role", "user");
                    std::string content;
                    if (const auto* cv = item.get("content")) {
                        if (cv->type == JsonVal::STR) {
                            content = cv->str;
                        } else if (cv->type == JsonVal::ARR) {
                            for (const auto& part : cv->arr) {
                                if (part.get_str("type") == "text") content += part.get_str("text");
                            }
                        }
                    }
                    msgs.push_back({role, content});
                }
            }
            prompt_text = tokenizer_.format_chat(msgs, effort, true);
        }

        auto prompt_ids = tokenizer_.encode(prompt_text, true);
        if (prompt_ids.empty()) prompt_ids.push_back(0);

        Sampler sampler({temp, top_p, top_k, 0.0f, 42});
        // Greedy requests must use the GPU-resident argmax path, otherwise the MTP
        // draft chain falls back to per-draft batches and every token re-samples
        // 248k logits on the CPU.
        const bool greedy_gpu = (temp <= 0.0f);

        if (batch_mode_) {
            auto job = std::make_shared<BatchJob>();
            job->prompt = prompt_ids;
            job->max_tokens = max_tokens;
            job->greedy = greedy_gpu;
            job->stream = stream;
            job->sampler = Sampler({temp, top_p, top_k, 0.0f, 42});
            submit_batch_job(job);
            serve_batch_job(cfd, path, job);
            return;
        }

        const int slot = acquire_slot();
        SlotGuard slot_guard{this, slot};
        Qwen4ExpModel& model = *slot_models_[slot];
        model.cache().reset();

        SpeculativeStats stats;
        std::string full_text;

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n"
                "Access-Control-Allow-Origin: *\r\n\r\n";
            send_all(cfd, hdr.data(), hdr.size());

            uint32_t n_gen = 0;
            std::string utf8_pending;
            auto sse_emit = [&](const std::string& piece) -> bool {
                if (piece.empty()) return true;
                std::string chunk;
                if (path == "/v1/chat/completions") {
                    chunk = "data: {\"id\":\"nuomi-1\",\"object\":\"chat.completion.chunk\",\"model\":" +
                            json_escape(cfg_.model_name) +
                            ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_escape(piece) +
                            "},\"finish_reason\":null}]}\n\n";
                } else {
                    chunk = "data: {\"id\":\"nuomi-1\",\"object\":\"text_completion\",\"model\":" +
                            json_escape(cfg_.model_name) +
                            ",\"choices\":[{\"index\":0,\"text\":" + json_escape(piece) +
                            ",\"finish_reason\":null}]}\n\n";
                }
                return send_all(cfd, chunk.data(), chunk.size());
            };
            model.generate_speculative(
                prompt_ids, max_tokens, cfg_.use_mtp ? cfg_.draft_n : 0,
                [&](const float* logits, uint32_t vocab) { return sampler.sample(logits, vocab); },
                [&](int32_t tok) {
                    if (tokenizer_.is_eos(tok)) return false;
                    n_gen += 1;
                    std::string piece = tokenizer_.decode_token(tok);
                    full_text += piece;
                    utf8_pending += piece;
                    size_t cut = utf8_safe_len(utf8_pending);
                    if (cut == 0) return true;
                    std::string emit = utf8_pending.substr(0, cut);
                    utf8_pending.erase(0, cut);
                    return sse_emit(emit);
                },
                &stats, greedy_gpu);
            if (!utf8_pending.empty()) sse_emit(utf8_pending);

            {
                double dec_tok_s = (stats.decode_ms > 0) ? (n_gen * 1000.0 / stats.decode_ms) : 0.0;
                double pre_tok_s = (stats.prefill_ms > 0) ? (prompt_ids.size() * 1000.0 / stats.prefill_ms) : 0.0;
                std::ostringstream met;
                met << "event: metrics\ndata: {\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                    << ",\"completion_tokens\":" << n_gen
                    << ",\"total_tokens\":" << (prompt_ids.size() + n_gen) << "}"
                    << ",\"timings\":{\"prefill_ms\":" << stats.prefill_ms
                    << ",\"prefill_tok_s\":" << pre_tok_s
                    << ",\"decode_ms\":" << stats.decode_ms
                    << ",\"decode_tok_s\":" << dec_tok_s << "}}\n\n";
                std::string met_s = met.str();
                send_all(cfd, met_s.data(), met_s.size());
            }
            std::string done = "data: [DONE]\n\n";
            send_all(cfd, done.data(), done.size());
        } else {
            auto gen = model.generate_speculative(
                prompt_ids, max_tokens, cfg_.use_mtp ? cfg_.draft_n : 0,
                [&](const float* logits, uint32_t vocab) { return sampler.sample(logits, vocab); },
                [&](int32_t tok) {
                    if (tokenizer_.is_eos(tok)) return false;
                    full_text += tokenizer_.decode_token(tok);
                    return true;
                },
                &stats, greedy_gpu);

            double dec_tok_s = (stats.decode_ms > 0) ? (gen.size() * 1000.0 / stats.decode_ms) : 0.0;
            double pre_tok_s = (stats.prefill_ms > 0) ? (prompt_ids.size() * 1000.0 / stats.prefill_ms) : 0.0;
            std::ostringstream out;
            if (path == "/v1/chat/completions") {
                out << "{\"id\":\"nuomi-1\",\"object\":\"chat.completion\",\"model\":" << json_escape(cfg_.model_name)
                    << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
                    << json_escape(full_text) << "},\"finish_reason\":\"stop\"}]";
            } else {
                out << "{\"id\":\"nuomi-1\",\"object\":\"text_completion\",\"model\":" << json_escape(cfg_.model_name)
                    << ",\"choices\":[{\"index\":0,\"text\":" << json_escape(full_text)
                    << ",\"finish_reason\":\"stop\"}]";
            }
            out << ",\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                << ",\"completion_tokens\":" << gen.size()
                << ",\"total_tokens\":" << (prompt_ids.size() + gen.size()) << "}"
                << ",\"timings\":{\"prefill_ms\":" << stats.prefill_ms
                << ",\"prefill_tok_s\":" << pre_tok_s
                << ",\"decode_ms\":" << stats.decode_ms
                << ",\"decode_tok_s\":" << dec_tok_s << "}}";
            send_http_response(cfd, 200, "OK", "application/json", out.str());
        }
    } catch (const std::exception& e) {
        send_http_response(cfd, 400, "Bad Request", "application/json",
                           std::string("{\"error\":") + json_escape(e.what()) + "}");
    }
}

} // namespace nuomi
