#ifndef __SD_TOKENIZERS_FAST_TOKENIZER_JSON_H__
#define __SD_TOKENIZERS_FAST_TOKENIZER_JSON_H__

#include <climits>
#include <cstdint>
#include <string>
#include <vector>

#include "json.hpp"

using TokenizerJSON = nlohmann::json;

struct FastTokenizerJSON {
    struct VocabEntry {
        uint32_t offset;
        uint32_t length;
        int id;
    };
    struct MergeEntry {
        uint32_t left_offset;
        uint32_t left_length;
        uint32_t right_offset;
        uint32_t right_length;
    };

    TokenizerJSON config;
    std::string vocab_storage;
    std::vector<VocabEntry> vocab;
    std::string merge_storage;
    std::vector<MergeEntry> merges;
};

class FastTokenizerSAX {
public:
    using number_integer_t  = TokenizerJSON::number_integer_t;
    using number_unsigned_t = TokenizerJSON::number_unsigned_t;
    using number_float_t    = TokenizerJSON::number_float_t;
    using string_t          = TokenizerJSON::string_t;
    using binary_t          = TokenizerJSON::binary_t;

    explicit FastTokenizerSAX(FastTokenizerJSON& out)
        : out_(out), dom_(out.config, false) {}

    bool null() { return forward_scalar() && dom_.null(); }
    bool boolean(bool val) { return forward_scalar() && dom_.boolean(val); }
    bool binary(binary_t& val) { return forward_scalar() && dom_.binary(val); }

    bool number_integer(number_integer_t val) {
        if (!stack_.empty() && stack_.back().role == Role::Vocab) {
            if (!vocab_have_key_ || val < 0 || val > INT_MAX) {
                return false;
            }
            append_vocab(static_cast<int>(val));
            return true;
        }
        return forward_scalar() && dom_.number_integer(val);
    }

    bool number_unsigned(number_unsigned_t val) {
        if (!stack_.empty() && stack_.back().role == Role::Vocab) {
            if (!vocab_have_key_ || val > static_cast<number_unsigned_t>(INT_MAX)) {
                return false;
            }
            append_vocab(static_cast<int>(val));
            return true;
        }
        return forward_scalar() && dom_.number_unsigned(val);
    }

    bool number_float(number_float_t val, const string_t& original) {
        return forward_scalar() && dom_.number_float(val, original);
    }

    bool string(string_t& val) {
        if (stack_.empty()) {
            return false;
        }
        Frame& frame = stack_.back();
        switch (frame.role) {
            case Role::Root:
                if (!frame.key.empty()) {
                    return false;
                }
                return dom_.string(val);
            case Role::Model:
                if (frame.intercept) {
                    return false;
                }
                frame.key.clear();
                return dom_.string(val);
            case Role::Other:
                return dom_.string(val);
            case Role::Vocab:
                return false;
            case Role::Merges: {
                auto space = val.find(' ');
                if (space == std::string::npos || val.find(' ', space + 1) != std::string::npos) {
                    return false;
                }
                return append_merge(val.data(), space, val.data() + space + 1, val.size() - space - 1);
            }
            case Role::MergePair:
                if (pair_count_ >= 2) {
                    return false;
                }
                if (pair_count_ == 0) {
                    if (!append_storage(out_.merge_storage, val.data(), val.size(), pair_.left_offset, pair_.left_length)) {
                        return false;
                    }
                } else {
                    if (!append_storage(out_.merge_storage, val.data(), val.size(), pair_.right_offset, pair_.right_length)) {
                        return false;
                    }
                }
                ++pair_count_;
                return true;
        }
        return false;
    }

    bool start_object(std::size_t len) {
        if (stack_.empty()) {
            if (!dom_.start_object(len)) {
                return false;
            }
            stack_.push_back(Frame { Role::Root });
            return true;
        }
        Frame& parent = stack_.back();
        if (parent.role == Role::Root) {
            if (parent.key == "model") {
                if (!dom_.start_object(len)) {
                    return false;
                }
                parent.key.clear();
                model_seen_ = true;
                stack_.push_back(Frame { Role::Model });
                return true;
            }
            if (!dom_.start_object(len)) {
                return false;
            }
            parent.key.clear();
            stack_.push_back(Frame { Role::Other });
            return true;
        }
        if (parent.role == Role::Model) {
            if (parent.intercept) {
                if (parent.key != "vocab") {
                    return false;
                }
                parent.intercept = false;
                parent.key.clear();
                stack_.push_back(Frame { Role::Vocab });
                return true;
            }
            if (!dom_.start_object(len)) {
                return false;
            }
            parent.key.clear();
            stack_.push_back(Frame { Role::Other });
            return true;
        }
        if (parent.role == Role::Other) {
            if (!dom_.start_object(len)) {
                return false;
            }
            stack_.push_back(Frame { Role::Other });
            return true;
        }
        return false;
    }

    bool start_array(std::size_t len) {
        if (stack_.empty()) {
            return false;
        }
        Frame& parent = stack_.back();
        if (parent.role == Role::Root) {
            if (parent.key == "model") {
                return false;
            }
            if (!dom_.start_array(len)) {
                return false;
            }
            parent.key.clear();
            stack_.push_back(Frame { Role::Other });
            return true;
        }
        if (parent.role == Role::Model) {
            if (parent.intercept) {
                if (parent.key != "merges") {
                    return false;
                }
                parent.intercept = false;
                parent.key.clear();
                stack_.push_back(Frame { Role::Merges });
                return true;
            }
            if (!dom_.start_array(len)) {
                return false;
            }
            parent.key.clear();
            stack_.push_back(Frame { Role::Other });
            return true;
        }
        if (parent.role == Role::Other) {
            if (!dom_.start_array(len)) {
                return false;
            }
            stack_.push_back(Frame { Role::Other });
            return true;
        }
        if (parent.role == Role::Merges) {
            if (pair_count_ != 0) {
                return false;
            }
            stack_.push_back(Frame { Role::MergePair });
            return true;
        }
        return false;
    }

    bool key(string_t& val) {
        if (stack_.empty()) {
            return false;
        }
        Frame& frame = stack_.back();
        if (frame.role == Role::Root) {
            if (val == "model") {
                if (root_model_key_seen_) {
                    return false;
                }
                root_model_key_seen_ = true;
                frame.key = "model";
            } else {
                frame.key.clear();
            }
            return dom_.key(val);
        }
        if (frame.role == Role::Model) {
            if (val == "vocab" || val == "merges") {
                bool vocab = val == "vocab";
                if (vocab ? seen_vocab_key_ : seen_merges_key_) {
                    return false;
                }
                if (vocab) {
                    seen_vocab_key_ = true;
                } else {
                    seen_merges_key_ = true;
                }
                frame.key = vocab ? "vocab" : "merges";
                frame.intercept = true;
                return true;
            }
            frame.key.clear();
            frame.intercept = false;
            return dom_.key(val);
        }
        if (frame.role == Role::Other) {
            return dom_.key(val);
        }
        if (frame.role == Role::Vocab) {
            if (vocab_have_key_ || val.size() > static_cast<size_t>(UINT32_MAX) ||
                out_.vocab_storage.size() > static_cast<size_t>(UINT32_MAX) - val.size()) {
                return false;
            }
            pending_vocab_offset_ = static_cast<uint32_t>(out_.vocab_storage.size());
            pending_vocab_length_ = static_cast<uint32_t>(val.size());
            if (!val.empty()) {
                out_.vocab_storage.append(val);
            }
            vocab_have_key_ = true;
            return true;
        }
        return false;
    }

    bool end_object() {
        if (stack_.empty()) {
            return false;
        }
        Frame& frame = stack_.back();
        if (frame.role == Role::Vocab) {
            if (vocab_have_key_) {
                return false;
            }
            vocab_complete_ = true;
            stack_.pop_back();
            return true;
        }
        if (frame.role == Role::Merges || frame.role == Role::MergePair) {
            return false;
        }
        stack_.pop_back();
        return dom_.end_object();
    }

    bool end_array() {
        if (stack_.empty()) {
            return false;
        }
        Frame& frame = stack_.back();
        if (frame.role == Role::MergePair) {
            if (pair_count_ != 2) {
                return false;
            }
            out_.merges.push_back(pair_);
            pair_count_ = 0;
            stack_.pop_back();
            return true;
        }
        if (frame.role == Role::Merges) {
            if (pair_count_ != 0) {
                return false;
            }
            merges_complete_ = true;
            stack_.pop_back();
            return true;
        }
        if (frame.role == Role::Vocab || frame.role == Role::Model || frame.role == Role::Root) {
            return false;
        }
        stack_.pop_back();
        return dom_.end_array();
    }

    template <typename Exception>
    bool parse_error(std::size_t, const std::string&, const Exception&) {
        return false;
    }

    bool finished() const {
        return stack_.empty() && model_seen_ && vocab_complete_ && merges_complete_;
    }

private:
    enum class Role { Root, Model, Other, Vocab, Merges, MergePair };

    struct Frame {
        Role role         = Role::Other;
        std::string key;
        bool intercept    = false;
    };

    bool forward_scalar() {
        if (stack_.empty()) {
            return false;
        }
        Frame& frame = stack_.back();
        if (frame.role == Role::Root) {
            return frame.key.empty();
        }
        if (frame.role == Role::Model) {
            if (frame.intercept) {
                return false;
            }
            frame.key.clear();
            return true;
        }
        return frame.role == Role::Other;
    }

    bool append_storage(std::string& storage, const char* data, size_t length, uint32_t& offset, uint32_t& stored_length) {
        if (length > static_cast<size_t>(UINT32_MAX) ||
            storage.size() > static_cast<size_t>(UINT32_MAX) - length) {
            return false;
        }
        offset        = static_cast<uint32_t>(storage.size());
        stored_length = static_cast<uint32_t>(length);
        if (length > 0) {
            storage.append(data, length);
        }
        return true;
    }

    bool append_merge(const char* left, size_t left_length, const char* right, size_t right_length) {
        uint32_t left_offset = 0, stored_left_length = 0, right_offset = 0, stored_right_length = 0;
        if (!append_storage(out_.merge_storage, left, left_length, left_offset, stored_left_length) ||
            !append_storage(out_.merge_storage, right, right_length, right_offset, stored_right_length)) {
            return false;
        }
        out_.merges.push_back(FastTokenizerJSON::MergeEntry {
            left_offset, stored_left_length, right_offset, stored_right_length });
        return true;
    }

    void append_vocab(int id) {
        out_.vocab.push_back(FastTokenizerJSON::VocabEntry { pending_vocab_offset_, pending_vocab_length_, id });
        vocab_have_key_ = false;
    }

    FastTokenizerJSON& out_;
    nlohmann::detail::json_sax_dom_parser<TokenizerJSON> dom_;
    std::vector<Frame> stack_;
    bool root_model_key_seen_ = false;
    bool model_seen_          = false;
    bool seen_vocab_key_      = false;
    bool seen_merges_key_     = false;
    bool vocab_complete_      = false;
    bool merges_complete_     = false;
    bool vocab_have_key_      = false;
    uint32_t pending_vocab_offset_ = 0;
    uint32_t pending_vocab_length_ = 0;
    uint32_t pair_count_           = 0;
    FastTokenizerJSON::MergeEntry pair_ = { 0, 0, 0, 0 };
};

#endif  // __SD_TOKENIZERS_FAST_TOKENIZER_JSON_H__
