#include "nuomi/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>

namespace nuomi {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string s;
    if (cp <= 0x7F) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        len = std::min(len, s.size() - i);
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

size_t utf8_next(const std::string& s, size_t i, uint32_t& cp) {
    uint8_t c0 = static_cast<uint8_t>(s[i]);
    if (c0 < 0x80) {
        cp = c0;
        return 1;
    }
    if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
        cp = ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
        uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
        cp = ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
        uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
        uint8_t c3 = static_cast<uint8_t>(s[i + 3]);
        cp = ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        return 4;
    }
    cp = c0;
    return 1;
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7) return true;
    if (cp >= 0x370 && cp <= 0x52F) return true;   // Greek, Cyrillic
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true; // Latin Ext Additional
    if (cp >= 0x3040 && cp <= 0x312F) return true; // Hiragana, Katakana, Bopomofo
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat Ideographs
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true; // Fullwidth A-Z
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true; // Fullwidth a-z
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
    return false;
}

bool is_unicode_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}

bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0xA0 || cp == 0x3000;
}

size_t match_contraction(const std::string& s, size_t i) {
    if (i + 1 >= s.size() || s[i] != '\'') return 0;
    auto lc = [](char c) -> char { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
    char c1 = lc(s[i + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (i + 2 < s.size()) {
        char c2 = lc(s[i + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

} // namespace

void Tokenizer::init_gpt2_byte_tables() {
    bool is_direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : (256u + n++);
        std::string u = codepoint_to_utf8(cp);
        byte_to_utf8_[static_cast<uint8_t>(b)] = u;
        utf8_to_byte_[u] = static_cast<uint8_t>(b);
    }
}

Tokenizer Tokenizer::from_gguf(const GGUFModelFiles& files) {
    Tokenizer tok;
    tok.init_gpt2_byte_tables();

    tok.vocab_ = files.get_str_arr("tokenizer.ggml.tokens");
    tok.token_types_ = files.get_i32_arr("tokenizer.ggml.token_type");

    tok.token_to_id_.reserve(tok.vocab_.size());
    for (size_t i = 0; i < tok.vocab_.size(); ++i) {
        int32_t id = static_cast<int32_t>(i);
        tok.token_to_id_[tok.vocab_[i]] = id;
        // Token type 3 = CONTROL, 4 = USER_DEFINED
        if (i < tok.token_types_.size() && (tok.token_types_[i] == 3 || tok.token_types_[i] == 4)) {
            tok.special_tokens_[tok.vocab_[i]] = id;
        } else if (tok.vocab_[i].size() >= 4 && tok.vocab_[i].rfind("<|", 0) == 0) {
            tok.special_tokens_[tok.vocab_[i]] = id;
        }
    }

    auto merges = files.get_str_arr("tokenizer.ggml.merges");
    tok.bpe_ranks_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        tok.bpe_ranks_[merges[i]] = static_cast<uint32_t>(i);
    }

    tok.bos_id_ = files.get_i32("tokenizer.ggml.bos_token_id").value_or(-1);
    tok.eos_id_ = files.get_i32("tokenizer.ggml.eos_token_id").value_or(
        static_cast<int32_t>(files.get_u32("qwen4exp.ple.eos_token_id").value_or(248044)));

    if (auto it = tok.token_to_id_.find("<|im_start|>"); it != tok.token_to_id_.end()) tok.im_start_id_ = it->second;
    if (auto it = tok.token_to_id_.find("<|im_end|>"); it != tok.token_to_id_.end()) tok.im_end_id_ = it->second;
    if (auto it = tok.token_to_id_.find("<|endoftext|>"); it != tok.token_to_id_.end()) {
        tok.eot_id_ = it->second;
        if (tok.eos_id_ < 0) tok.eos_id_ = it->second;
    }

    tok.special_list_.assign(tok.special_tokens_.begin(), tok.special_tokens_.end());
    std::sort(tok.special_list_.begin(), tok.special_list_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    return tok;
}

int32_t Tokenizer::find_token(const std::string& tok) const {
    auto it = token_to_id_.find(tok);
    return (it == token_to_id_.end()) ? -1 : it->second;
}

bool Tokenizer::is_eos(int32_t id) const {
    return id == eos_id_ || (im_end_id_ >= 0 && id == im_end_id_) || (eot_id_ >= 0 && id == eot_id_);
}

std::vector<int32_t> Tokenizer::bpe_encode_piece(const std::string& piece) const {
    if (piece.empty()) return {};
    std::vector<std::string> word;
    word.reserve(piece.size());
    for (unsigned char c : piece) {
        word.push_back(byte_to_utf8_.at(c));
    }

    while (word.size() > 1) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            std::string pair = word[i] + " " + word[i + 1];
            auto it = bpe_ranks_.find(pair);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::numeric_limits<size_t>::max()) break;
        word[best_idx] += word[best_idx + 1];
        word.erase(word.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> ids;
    for (const auto& w : word) {
        auto it = token_to_id_.find(w);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte fallback
            for (unsigned char c : w) {
                auto it2 = token_to_id_.find(std::string(1, static_cast<char>(c)));
                if (it2 != token_to_id_.end()) ids.push_back(it2->second);
            }
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    size_t pos = 0;
    auto flush_plain = [&](const std::string& plain) {
        size_t i = 0;
        const size_t n = plain.size();
        while (i < n) {
            size_t start = i;
            if (size_t clen = match_contraction(plain, i)) {
                i += clen;
            } else {
                uint32_t cp = 0;
                size_t step = utf8_next(plain, i, cp);
                if (is_unicode_letter(cp)) {
                    i += step;
                    while (i < n) {
                        uint32_t cp2 = 0;
                        size_t s2 = utf8_next(plain, i, cp2);
                        if (!is_unicode_letter(cp2)) break;
                        i += s2;
                    }
                } else if (is_unicode_digit(cp)) {
                    i += step; // \p{N}: single digit per piece
                } else {
                    bool not_crlf = (cp != '\r' && cp != '\n');
                    uint32_t next_cp = 0;
                    size_t next_step = (i + step < n) ? utf8_next(plain, i + step, next_cp) : 0;
                    if (not_crlf && !is_unicode_digit(cp) && next_step > 0 && is_unicode_letter(next_cp)) {
                        // [^\r\n\p{L}\p{N}]?\p{L}+
                        i += step + next_step;
                        while (i < n) {
                            uint32_t cp2 = 0;
                            size_t s2 = utf8_next(plain, i, cp2);
                            if (!is_unicode_letter(cp2)) break;
                            i += s2;
                        }
                    } else if (!is_unicode_space(cp)) {
                        // [^\s\p{L}\p{N}]+[\r\n]*
                        i += step;
                        while (i < n) {
                            uint32_t cp2 = 0;
                            size_t s2 = utf8_next(plain, i, cp2);
                            if (is_unicode_space(cp2) || is_unicode_letter(cp2) || is_unicode_digit(cp2)) break;
                            i += s2;
                        }
                        while (i < n && (plain[i] == '\r' || plain[i] == '\n')) ++i;
                    } else if (cp == ' ' && next_step > 0 && !is_unicode_space(next_cp) &&
                               !is_unicode_letter(next_cp) && !is_unicode_digit(next_cp)) {
                        //  ?[^\s\p{L}\p{N}]+[\r\n]*
                        i += step + next_step;
                        while (i < n) {
                            uint32_t cp2 = 0;
                            size_t s2 = utf8_next(plain, i, cp2);
                            if (is_unicode_space(cp2) || is_unicode_letter(cp2) || is_unicode_digit(cp2)) break;
                            i += s2;
                        }
                        while (i < n && (plain[i] == '\r' || plain[i] == '\n')) ++i;
                    } else {
                        // Whitespace run: \s*[\r\n]+ | \s+(?!\S) | \s+
                        size_t j = i + step;
                        size_t last_nl_end = 0;
                        bool saw_nl = (cp == '\r' || cp == '\n');
                        if (saw_nl) last_nl_end = j;
                        size_t space_cnt = 1;
                        size_t prev_j = i;
                        while (j < n) {
                            uint32_t cp2 = 0;
                            size_t s2 = utf8_next(plain, j, cp2);
                            if (!is_unicode_space(cp2)) break;
                            if (cp2 == '\r' || cp2 == '\n') {
                                saw_nl = true;
                                last_nl_end = j + s2;
                            }
                            prev_j = j;
                            j += s2;
                            space_cnt++;
                        }
                        if (saw_nl) {
                            i = last_nl_end;
                        } else if (j >= n || space_cnt == 1) {
                            i = j;
                        } else {
                            // Leave the last space attached to the following non-space token
                            i = prev_j;
                        }
                    }
                }
            }
            auto ids = bpe_encode_piece(plain.substr(start, i - start));
            out.insert(out.end(), ids.begin(), ids.end());
        }
    };

    if (!parse_special || special_list_.empty()) {
        flush_plain(text);
        return out;
    }

    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& kv : special_list_) {
            if (kv.first.empty()) continue;
            size_t found = text.find(kv.first, pos);
            if (found != std::string::npos &&
                (found < best_pos || (found == best_pos && kv.first.size() > best_len))) {
                best_pos = found;
                best_len = kv.first.size();
                best_id = kv.second;
            }
        }
        if (best_pos == std::string::npos) {
            flush_plain(text.substr(pos));
            break;
        }
        if (best_pos > pos) {
            flush_plain(text.substr(pos, best_pos - pos));
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
    const std::string& raw = vocab_[static_cast<size_t>(id)];
    if (special_tokens_.count(raw)) return raw;

    std::string bytes;
    for (const auto& ch : split_utf8_chars(raw)) {
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            bytes += ch;
        }
    }
    return bytes;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && id >= 0 && static_cast<size_t>(id) < vocab_.size() &&
            special_tokens_.count(vocab_[static_cast<size_t>(id)])) {
            continue;
        }
        out += decode_token(id);
    }
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                   const std::string& reasoning_effort,
                                   bool add_generation_prompt) const {
    const std::string eff = reasoning_effort.empty() ? "high" : reasoning_effort;
    std::ostringstream oss;
    // Match embedded Qwen4 Jinja template: always emit reasoning effort system block first
    oss << "<|im_start|>system\nReasoning effort is set to " << eff << ".<|im_end|>\n";

    for (const auto& m : messages) {
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            oss << "<|im_start|>" << role << "\n" << m.content << "<|im_end|>\n";
        } else if (role == "assistant") {
            oss << "<|im_start|>assistant\n<think></think>" << m.content << "<|im_end|>\n";
        } else if (role == "tool") {
            oss << "<|im_start|>tool\n" << m.content << "\n<|im_end|>\n";
        } else {
            oss << "<|im_start|>" << role << "\n" << m.content << "<|im_end|>\n";
        }
    }
    if (add_generation_prompt) {
        oss << "<|im_start|>assistant\n<think>";
        if (eff == "off") {
            oss << "</think>";
        }
    }
    return oss.str();
}

} // namespace nuomi
