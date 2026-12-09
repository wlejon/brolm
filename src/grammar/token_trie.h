#pragma once

// A byte trie over a vocabulary, so a grammar that has no DFA (rules that call
// rules) masks a step by walking the trie once: tokens sharing a prefix step
// the grammar's threads once for it, and a prefix the grammar refuses drops
// every token under it. Running each token through the grammar on its own
// cost ~300 ms a step over Qwen's 151,936 tokens; the walk visits the few
// thousand trie nodes a grammar keeps alive.

#include "grammar/grammar_types.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace brolm {

class TokenTrie {
public:
    struct Edge {
        uint8_t byte;
        int32_t child;
    };
    struct Node {
        uint32_t first_edge = 0, edge_count = 0;
        uint32_t first_token = 0, token_count = 0;  // tokens whose text ends here
    };

    explicit TokenTrie(const std::vector<std::string>& vocab) {
        // Build with per-node maps, then flatten to contiguous arrays.
        std::vector<std::map<uint8_t, int32_t>> kids(1);
        std::vector<std::vector<int32_t>> ends(1);
        for (size_t id = 0; id < vocab.size(); ++id) {
            const std::string& tok = vocab[id];
            if (tok.empty()) continue;  // no text: never advances a grammar
            int32_t cur = 0;
            for (char ch : tok) {
                const uint8_t b = static_cast<uint8_t>(ch);
                auto it = kids[cur].find(b);
                if (it == kids[cur].end()) {
                    const int32_t next = static_cast<int32_t>(kids.size());
                    kids[cur].emplace(b, next);
                    kids.emplace_back();
                    ends.emplace_back();
                    cur = next;
                } else {
                    cur = it->second;
                }
            }
            ends[cur].push_back(static_cast<int32_t>(id));
        }
        nodes_.resize(kids.size());
        for (size_t n = 0; n < kids.size(); ++n) {
            nodes_[n].first_edge = static_cast<uint32_t>(edges_.size());
            nodes_[n].edge_count = static_cast<uint32_t>(kids[n].size());
            for (const auto& [b, c] : kids[n]) edges_.push_back({b, c});
            nodes_[n].first_token = static_cast<uint32_t>(tokens_.size());
            nodes_[n].token_count = static_cast<uint32_t>(ends[n].size());
            tokens_.insert(tokens_.end(), ends[n].begin(), ends[n].end());
        }
        size_ = vocab.size();
        for (size_t k = 0; k < kSamples && size_ > 0; ++k) samples_[k] = vocab[(size_ - 1) * k / (kSamples - 1)];
    }

    // The trie for `vocab`, built once per vocabulary and shared.
    static std::shared_ptr<const TokenTrie> for_vocab(const std::vector<std::string>& vocab) {
        static std::mutex mu;
        static std::vector<std::shared_ptr<const TokenTrie>> cache;
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& t : cache) {
            if (t->matches(vocab)) return t;
        }
        auto t = std::make_shared<const TokenTrie>(vocab);
        if (cache.size() >= 4) cache.erase(cache.begin());
        cache.push_back(t);
        return t;
    }

    // Sets allowed[id] = 1 for every token the grammar's `threads` can consume
    // whole and still be alive.
    void mark_allowed(const GrammarGraph& graph, const std::vector<Thread>& threads,
                      std::vector<uint8_t>& allowed) const {
        if (threads.empty() || nodes_.empty()) return;
        walk(graph, 0, threads, allowed);
    }

private:
    static constexpr size_t kSamples = 16;

    bool matches(const std::vector<std::string>& vocab) const {
        if (vocab.size() != size_) return false;
        for (size_t k = 0; k < kSamples && size_ > 0; ++k)
            if (vocab[(size_ - 1) * k / (kSamples - 1)] != samples_[k]) return false;
        return true;
    }

    void walk(const GrammarGraph& graph, int32_t node, const std::vector<Thread>& threads,
              std::vector<uint8_t>& allowed) const {
        const Node& n = nodes_[static_cast<size_t>(node)];
        for (uint32_t k = 0; k < n.token_count; ++k) {
            const int32_t id = tokens_[n.first_token + k];
            if (static_cast<size_t>(id) < allowed.size()) allowed[static_cast<size_t>(id)] = 1;
        }
        for (uint32_t e = 0; e < n.edge_count; ++e) {
            const Edge& edge = edges_[n.first_edge + e];
            std::vector<Thread> next = step_char(graph, threads, edge.byte);
            if (!next.empty()) walk(graph, edge.child, next, allowed);
        }
    }

    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    std::vector<int32_t> tokens_;
    size_t size_ = 0;
    std::string samples_[kSamples];
};

}  // namespace brolm
