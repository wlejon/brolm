#include "grammar/vocab_indexer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace brolm {

namespace {

template <class Word>
Word load(const char* p) noexcept {
    Word w;
    std::memcpy(&w, p, sizeof(w));
    return w;
}

// memcmp(a, b, len) == 0. Most tokens are under 16 bytes, and same_vocab
// compares every one of them on every masked step: two overlapping words
// settle those without a call per token.
inline bool equal_bytes(const char* a, const char* b, size_t len) noexcept {
    if (len >= 8 && len <= 16) {
        return ((load<uint64_t>(a) ^ load<uint64_t>(b)) |
                (load<uint64_t>(a + len - 8) ^ load<uint64_t>(b + len - 8))) == 0;
    }
    if (len >= 4 && len < 8) {
        return ((load<uint32_t>(a) ^ load<uint32_t>(b)) |
                (load<uint32_t>(a + len - 4) ^ load<uint32_t>(b + len - 4))) == 0;
    }
    if (len < 4) {
        for (size_t i = 0; i < len; ++i) {
            if (a[i] != b[i]) return false;
        }
        return true;
    }
    return std::memcmp(a, b, len) == 0;
}

}  // namespace

VocabIndexer::VocabIndexer(const std::vector<std::string>& vocab,
                           brass::codegen::DfaFilterTokensFn filter_fn) {
    set_vocab(vocab, filter_fn);
}

bool VocabIndexer::same_vocab(const std::vector<std::string>& vocab) const noexcept {
    if (num_tokens_ == 0 || vocab.size() != num_tokens_) return false;
    for (size_t i = 0; i < vocab.size(); ++i) {
        const uint32_t off = token_offsets_[i];
        const size_t len = token_offsets_[i + 1] - off;
        if (vocab[i].size() != len) return false;
        if (!equal_bytes(vocab[i].data(), token_bytes_.data() + off, len)) return false;
    }
    return true;
}

void VocabIndexer::set_vocab(const std::vector<std::string>& vocab,
                             brass::codegen::DfaFilterTokensFn filter_fn) {
    filter_fn_ = filter_fn;
    num_tokens_ = vocab.size();
    num_words_ = (num_tokens_ + 63) / 64;
    empty_mask_.assign(num_words_, 0ULL);
    mask_cache_.clear();

    token_offsets_.clear();
    token_bytes_.clear();
    token_offsets_.reserve(num_tokens_ + 1);

    size_t total_bytes = 0;
    for (const auto& tok : vocab) {
        total_bytes += tok.size();
    }
    token_bytes_.reserve(total_bytes);

    has_text_.assign(num_words_, 0ULL);
    token_offsets_.push_back(0);
    for (size_t i = 0; i < vocab.size(); ++i) {
        const auto& tok = vocab[i];
        token_bytes_ += tok;
        token_offsets_.push_back(static_cast<uint32_t>(token_bytes_.size()));
        if (!tok.empty()) has_text_[i / 64] |= (1ULL << (i % 64));
    }
}

const std::vector<uint64_t>& VocabIndexer::get_valid_mask(int32_t state_id, const CompiledDfa& dfa) {
    if (state_id < 0 || state_id >= dfa.num_states || num_tokens_ == 0) {
        return empty_mask_;
    }

    auto it = mask_cache_.find(state_id);
    if (it != mask_cache_.end()) {
        return it->second;
    }

    std::vector<uint64_t> mask(num_words_, 0ULL);

    if (filter_fn_ && !token_offsets_.empty()) {
        filter_fn_(
            dfa.transition_table.data(),
            state_id,
            token_offsets_.data(),
            reinterpret_cast<const uint8_t*>(token_bytes_.data()),
            num_tokens_,
            mask.data()
        );
    } else {
        // Fast DFA scanning fallback
        for (uint64_t i = 0; i < num_tokens_; ++i) {
            uint32_t start = token_offsets_[i];
            uint32_t end = token_offsets_[i + 1];
            int32_t s = state_id;

            for (uint32_t j = start; j < end; ++j) {
                uint8_t b = static_cast<uint8_t>(token_bytes_[j]);
                s = dfa.transition_table[static_cast<size_t>(s) * 256 + b];
                if (s < 0) break;
            }

            if (s >= 0) {
                mask[i / 64] |= (1ULL << (i % 64));
            }
        }
    }

    for (size_t w = 0; w < num_words_; ++w) mask[w] &= has_text_[w];

    auto [insert_it, _] = mask_cache_.emplace(state_id, std::move(mask));
    return insert_it->second;
}

void VocabIndexer::precompute_all(const CompiledDfa& dfa) {
    if (!dfa.is_valid() || num_tokens_ == 0) return;
    for (int32_t s = 0; s < dfa.num_states; ++s) {
        get_valid_mask(s, dfa);
    }
}

void VocabIndexer::clear_cache() {
    mask_cache_.clear();
}

}  // namespace brolm
