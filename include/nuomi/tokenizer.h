#pragma once

#include "nuomi/gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nuomi {

struct ChatMessage {
    std::string role;
    std::string content;
};

class Tokenizer {
public:
    static Tokenizer from_gguf(const GGUFModelFiles& files);

    uint32_t vocab_size() const { return static_cast<uint32_t>(vocab_.size()); }
    int32_t  bos_id() const { return bos_id_; }
    int32_t  eos_id() const { return eos_id_; }
    int32_t  im_start_id() const { return im_start_id_; }
    int32_t  im_end_id() const { return im_end_id_; }
    int32_t  find_token(const std::string& tok) const;
    bool     is_eos(int32_t id) const;

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;

    // Formats chat messages into Qwen4 prompt with reasoning_effort (off/low/high/xhigh)
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const std::string& reasoning_effort = "high",
                            bool add_generation_prompt = true) const;

private:
    std::vector<std::string> vocab_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> special_tokens_;
    std::vector<std::pair<std::string, int32_t>> special_list_;
    std::unordered_map<std::string, uint32_t> bpe_ranks_;
    std::unordered_map<uint8_t, std::string> byte_to_utf8_;
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = 248044;
    int32_t eot_id_ = 248044;
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;

    void init_gpt2_byte_tables();
    std::vector<int32_t> bpe_encode_piece(const std::string& piece) const;
};

} // namespace nuomi
