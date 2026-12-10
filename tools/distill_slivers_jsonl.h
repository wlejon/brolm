#pragma once

// JSONL loader & byte-complete shared shortlist builder for brolm_distill_slivers.

#include "brolm/qwen_tokenizer.h"
#include "brotensor/json.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sliver_data {

struct Sample {
    std::string prompt;
    std::string json;
};

struct PackedSample {
    std::vector<int32_t> ids;
    int prompt_len = 0;
    // Optional soft teacher top-8 distributions (only for response positions t in [prompt_len-1, L-2])
    std::vector<std::vector<std::pair<int32_t, float>>> teach_topk;
    bool has_teacher = false;
};

inline std::vector<Sample> load_jsonl(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open JSONL: " + path);
    std::vector<Sample> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const auto obj = brotensor::json::parse(line);
        const auto* p = obj.find("prompt");
        const auto* j = obj.find("json");
        if (!p || !j || !p->is_string() || !j->is_string()) continue;
        out.push_back({p->as_string(), j->as_string()});
    }
    return out;
}

inline void build_shared_shortlist(const brolm::qwen::Tokenizer& tok, int V, int V_short, int eos_id,
                                   const std::vector<std::vector<Sample>>& all_datasets,
                                   std::vector<int32_t>& shortlist_ids,
                                   std::vector<int32_t>& vocab_to_short) {
    shortlist_ids.clear();
    shortlist_ids.reserve(static_cast<std::size_t>(V_short));
    vocab_to_short.assign(static_cast<std::size_t>(V), -1);

    auto add_sl = [&](int32_t id) {
        if (id >= 0 && id < V && vocab_to_short[static_cast<std::size_t>(id)] < 0 &&
            static_cast<int>(shortlist_ids.size()) < V_short) {
            vocab_to_short[static_cast<std::size_t>(id)] = static_cast<int32_t>(shortlist_ids.size());
            shortlist_ids.push_back(id);
        }
    };

    add_sl(eos_id);
    // 1. All single printable ASCII characters + digits/handles 0..99 & 0.1..0.99 (byte-complete coverage!)
    for (int ch = 32; ch < 127; ++ch) {
        for (int32_t id : tok.encode(std::string(1, static_cast<char>(ch)))) add_sl(id);
    }
    for (int n = 0; n < 100; ++n) {
        for (int32_t id : tok.encode(std::to_string(n))) add_sl(id);
        for (int32_t id : tok.encode("0." + std::to_string(n))) add_sl(id);
    }
    // 2. All target JSON tokens first (guarantees 0% OOV on outputs!)
    for (const auto& ds : all_datasets) {
        for (const auto& s : ds) {
            for (int32_t id : tok.encode(s.json)) add_sl(id);
        }
    }
    // 3. All prompt tokens across datasets
    for (const auto& ds : all_datasets) {
        for (const auto& s : ds) {
            for (int32_t id : tok.encode(s.prompt)) add_sl(id);
        }
    }
    // 3.5. Add space/no-space single-token BPE peers for all corpus tokens
    const std::size_t base_n = shortlist_ids.size();
    for (std::size_t i = 0; i < base_n && static_cast<int>(shortlist_ids.size()) < V_short; ++i) {
        const std::string pc = tok.decode({shortlist_ids[i]});
        if (pc.empty()) continue;
        std::string peer_s;
        if (pc[0] == ' ' && pc.size() > 1) peer_s = pc.substr(1);
        else if (pc[0] != ' ') peer_s = " " + pc;
        else continue;
        const auto pids = tok.encode(peer_s);
        if (pids.size() == 1) add_sl(pids[0]);
    }
    // 4. Pad remaining shortlist slots from the unused high tail (V-1 downwards) so unseen English
    //    words never land in untrained shortlist rows and instead route cleanly via dynamic prompt-OOV copy.
    for (int32_t id = V - 1; static_cast<int>(shortlist_ids.size()) < V_short && id >= 0; --id) add_sl(id);
}

inline PackedSample pack_sample(const brolm::qwen::Tokenizer& tok, const Sample& s, int eos_id, int seq_T,
                                int& truncated_count) {
    auto pids = tok.encode(s.prompt);
    const auto jids = tok.encode(s.json);
    const int need_resp = static_cast<int>(jids.size()) + 1;
    const int max_prompt = seq_T - need_resp;
    if (max_prompt < 16) throw std::runtime_error("response too long for seq_T=" + std::to_string(seq_T));
    if (static_cast<int>(pids.size()) > max_prompt) {
        ++truncated_count;
        // Preserve system + GOAL/SUBGOAL header (first 112 tokens) + tail of controls
        const int head_keep = std::min(112, max_prompt / 2);
        const int tail_keep = max_prompt - head_keep;
        std::vector<int32_t> trimmed;
        trimmed.reserve(static_cast<std::size_t>(max_prompt));
        trimmed.insert(trimmed.end(), pids.begin(), pids.begin() + head_keep);
        trimmed.insert(trimmed.end(), pids.end() - tail_keep, pids.end());
        pids = std::move(trimmed);
    }
    PackedSample ps;
    ps.prompt_len = static_cast<int>(pids.size());
    ps.ids = std::move(pids);
    ps.ids.insert(ps.ids.end(), jids.begin(), jids.end());
    ps.ids.push_back(eos_id);
    return ps;
}

}  // namespace sliver_data
