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
    : model_(model), tokenizer_(tokenizer), vision_(vision), cfg_(cfg) {}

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
    accept_thread_ = std::thread(&OpenAIServer::accept_loop, this);
}

void OpenAIServer::run_blocking() {
    start_async();
    if (accept_thread_.joinable()) accept_thread_.join();
}

void OpenAIServer::stop() {
    running_.store(false);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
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
        float temp = static_cast<float>(req.get_num("temperature", model_.hparams().default_temp));
        float top_p = static_cast<float>(req.get_num("top_p", model_.hparams().default_top_p));
        uint32_t top_k = static_cast<uint32_t>(req.get_num("top_k", model_.hparams().default_top_k));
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
        std::lock_guard<std::mutex> lk(infer_mtx_);
        model_.cache().reset();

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
            model_.generate_speculative(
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
                &stats);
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
            auto gen = model_.generate_speculative(
                prompt_ids, max_tokens, cfg_.use_mtp ? cfg_.draft_n : 0,
                [&](const float* logits, uint32_t vocab) { return sampler.sample(logits, vocab); },
                [&](int32_t tok) {
                    if (tokenizer_.is_eos(tok)) return false;
                    full_text += tokenizer_.decode_token(tok);
                    return true;
                },
                &stats);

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
