#include "grammar/dfa_compiler.h"

#include <algorithm>
#include <array>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brolm {

namespace {

struct VectorThreadHash {
    std::size_t operator()(const std::vector<Thread>& vec) const {
        std::size_t h = vec.size();
        for (const auto& t : vec) {
            h ^= std::hash<int>()(t.state_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
            for (int s : t.call_stack) {
                h ^= std::hash<int>()(s) + 0x517cc1b7 + (h << 6) + (h >> 2);
            }
        }
        return h;
    }
};

}  // namespace

CompiledDfa DfaCompiler::subset_construct(const GrammarGraph& graph, int32_t max_states) {
    if (graph.rules.empty() || graph.root_rule_id < 0 ||
        graph.root_rule_id >= static_cast<int>(graph.rules.size())) {
        return CompiledDfa{};
    }

    int root_entry = graph.rules[graph.root_rule_id].entry_state;
    int root_exit  = graph.rules[graph.root_rule_id].exit_state;

    if (root_entry < 0 || root_entry >= static_cast<int>(graph.states.size())) {
        return CompiledDfa{};
    }

    std::vector<Thread> init_set = { Thread{root_entry, {}} };
    std::vector<Thread> start_threads = compute_epsilon_closure(graph, init_set);
    std::sort(start_threads.begin(), start_threads.end());
    start_threads.erase(std::unique(start_threads.begin(), start_threads.end()), start_threads.end());

    auto is_accepting = [&](const std::vector<Thread>& threads) -> bool {
        for (const auto& t : threads) {
            if (t.state_id == root_exit && t.call_stack.empty()) {
                return true;
            }
        }
        return false;
    };

    if (start_threads.empty()) {
        CompiledDfa dfa;
        dfa.num_states = 1;
        dfa.start_state = 0;
        dfa.transition_table.assign(256, -1);
        dfa.is_accept_state.assign(1, false);
        return dfa;
    }

    std::vector<std::vector<Thread>> dfa_states;
    std::map<std::vector<Thread>, int32_t> state_map;
    std::vector<int32_t> trans_table;
    std::vector<bool> accept_flags;

    dfa_states.push_back(start_threads);
    state_map[start_threads] = 0;
    accept_flags.push_back(is_accepting(start_threads));

    size_t head = 0;
    while (head < dfa_states.size()) {
        if (dfa_states.size() > static_cast<size_t>(max_states)) {
            return CompiledDfa{};
        }

        int32_t cur_dfa_id = static_cast<int32_t>(head);
        const std::vector<Thread> cur_threads = dfa_states[head++];

        size_t base_idx = static_cast<size_t>(cur_dfa_id) * 256;
        if (trans_table.size() < base_idx + 256) {
            trans_table.resize(base_idx + 256, -1);
        }

        std::unordered_map<std::vector<Thread>, int32_t, VectorThreadHash> local_next_cache;

        for (int b = 0; b < 256; ++b) {
            uint8_t byte_val = static_cast<uint8_t>(b);
            std::vector<Thread> next_raw;

            for (const auto& t : cur_threads) {
                if (t.state_id < 0 || t.state_id >= static_cast<int>(graph.states.size())) continue;
                const State& st = graph.states[t.state_id];
                for (const auto& tr : st.transitions) {
                    if (tr.type == TransType::Char && tr.chars.test(byte_val)) {
                        next_raw.push_back(Thread{tr.target_state, t.call_stack});
                    }
                }
            }

            if (next_raw.empty()) {
                trans_table[base_idx + b] = -1;
                continue;
            }

            std::sort(next_raw.begin(), next_raw.end());
            next_raw.erase(std::unique(next_raw.begin(), next_raw.end()), next_raw.end());

            auto cache_it = local_next_cache.find(next_raw);
            if (cache_it != local_next_cache.end()) {
                trans_table[base_idx + b] = cache_it->second;
                continue;
            }

            std::vector<Thread> next_threads = compute_epsilon_closure(graph, next_raw);
            std::sort(next_threads.begin(), next_threads.end());
            next_threads.erase(std::unique(next_threads.begin(), next_threads.end()), next_threads.end());

            int32_t target_dfa_id = -1;
            if (next_threads.empty()) {
                target_dfa_id = -1;
            } else {
                auto it = state_map.find(next_threads);
                if (it != state_map.end()) {
                    target_dfa_id = it->second;
                } else {
                    target_dfa_id = static_cast<int32_t>(dfa_states.size());
                    state_map[next_threads] = target_dfa_id;
                    dfa_states.push_back(next_threads);
                    accept_flags.push_back(is_accepting(next_threads));
                }
            }

            local_next_cache[next_raw] = target_dfa_id;
            trans_table[base_idx + b] = target_dfa_id;
        }
    }

    CompiledDfa dfa;
    dfa.num_states = static_cast<int32_t>(dfa_states.size());
    dfa.start_state = 0;
    dfa.transition_table = std::move(trans_table);
    dfa.is_accept_state = std::move(accept_flags);
    return dfa;
}

CompiledDfa DfaCompiler::minimize(const CompiledDfa& dfa) {
    if (!dfa.is_valid() || dfa.num_states <= 1) {
        return dfa;
    }

    // Hopcroft's partition refinement, O(S * 256 * log S). (Moore's splits a
    // counting chain one state per pass: a string bounded at 400 characters
    // took hundreds of passes over every state.) The dead transition (-1) is
    // an explicit sink state in a block of its own, so no real state merges
    // with it and the result is the one Moore's gives.
    const int32_t S = dfa.num_states;
    const int32_t N = S + 1;
    const int32_t sink = S;
    auto next_of = [&](int32_t s, int b) -> int32_t {
        if (s == sink) return sink;
        const int32_t t = dfa.transition_table[static_cast<size_t>(s) * 256 + b];
        return t < 0 ? sink : t;
    };

    // Predecessors by byte, as CSR: inv_off[b * (N + 1) + t] .. [+1].
    std::vector<int32_t> inv_off(static_cast<size_t>(256) * (N + 1) + 1, 0);
    std::vector<int32_t> inv(static_cast<size_t>(256) * N);
    for (int b = 0; b < 256; ++b) {
        int32_t* off = inv_off.data() + static_cast<size_t>(b) * (N + 1);
        for (int32_t s = 0; s < N; ++s) ++off[next_of(s, b) + 1];
        for (int32_t t = 0; t < N; ++t) off[t + 1] += off[t];
        std::vector<int32_t> fill(off, off + N);
        int32_t* out = inv.data() + static_cast<size_t>(b) * N;
        for (int32_t s = 0; s < N; ++s) out[fill[next_of(s, b)]++] = s;
    }

    // Blocks are contiguous runs of `elems`; marked states move to a block's front.
    std::vector<int32_t> elems(N), pos(N), blk(N);
    std::vector<int32_t> bstart, bend, bmark;
    std::vector<char> in_work;
    std::vector<int32_t> work;
    {
        int32_t k = 0;
        for (int cls = 0; cls < 3; ++cls) {
            const int32_t start = k;
            for (int32_t s = 0; s < N; ++s) {
                const int c = s == sink ? 2 : (dfa.is_accept_state[s] ? 1 : 0);
                if (c == cls) { elems[k] = s; pos[s] = k; blk[s] = static_cast<int32_t>(bstart.size()); ++k; }
            }
            if (k > start) {
                bstart.push_back(start); bend.push_back(k); bmark.push_back(0);
                in_work.push_back(1); work.push_back(static_cast<int32_t>(bstart.size()) - 1);
            }
        }
    }

    std::vector<int32_t> splitter, touched;
    while (!work.empty()) {
        const int32_t a = work.back();
        work.pop_back();
        in_work[a] = 0;
        splitter.assign(elems.begin() + bstart[a], elems.begin() + bend[a]);
        for (int b = 0; b < 256; ++b) {
            const int32_t* off = inv_off.data() + static_cast<size_t>(b) * (N + 1);
            const int32_t* src = inv.data() + static_cast<size_t>(b) * N;
            for (int32_t t : splitter) {
                for (int32_t i = off[t]; i < off[t + 1]; ++i) {
                    const int32_t p = src[i];
                    const int32_t y = blk[p];
                    const int32_t front = bstart[y] + bmark[y];
                    if (pos[p] < front) continue;   // already marked
                    const int32_t q = elems[front];
                    std::swap(elems[pos[p]], elems[front]);
                    pos[q] = pos[p];
                    pos[p] = front;
                    if (bmark[y]++ == 0) touched.push_back(y);
                }
            }
            for (int32_t y : touched) {
                const int32_t marked = bmark[y];
                bmark[y] = 0;
                if (marked == bend[y] - bstart[y]) continue;   // all of it: no split
                const int32_t ny = static_cast<int32_t>(bstart.size());
                bstart.push_back(bstart[y]);
                bend.push_back(bstart[y] + marked);
                bmark.push_back(0);
                bstart[y] += marked;
                for (int32_t i = bstart[ny]; i < bend[ny]; ++i) blk[elems[i]] = ny;
                const bool smaller_new = marked <= bend[y] - bstart[y];
                if (in_work[y]) {
                    in_work.push_back(1);
                    work.push_back(ny);
                } else {
                    in_work.push_back(0);
                    const int32_t add = smaller_new ? ny : y;
                    in_work[add] = 1;
                    work.push_back(add);
                }
            }
            touched.clear();
        }
    }

    std::vector<int32_t> partition(blk.begin(), blk.begin() + S);
    const int current_num_partitions = static_cast<int>(bstart.size());

    // Remap partitions so that start_state maps to minimal state 0; the
    // sink's block (only the sink) is the dead transition again.
    int old_start_part = partition[dfa.start_state];
    std::vector<int32_t> remap(current_num_partitions, -1);
    remap[old_start_part] = 0;
    int next_id = 1;
    for (int p = 0; p < current_num_partitions; ++p) {
        if (p != old_start_part && p != blk[sink]) {
            remap[p] = next_id++;
        }
    }

    CompiledDfa min_dfa;
    min_dfa.num_states = next_id;
    min_dfa.start_state = 0;
    min_dfa.transition_table.assign(static_cast<size_t>(min_dfa.num_states) * 256, -1);
    min_dfa.is_accept_state.assign(min_dfa.num_states, false);

    for (int p = 0; p < current_num_partitions; ++p) {
        if (p == blk[sink]) continue;
        const int32_t rep_s = elems[bstart[p]];   // any member stands for its block

        int32_t new_state = remap[p];
        min_dfa.is_accept_state[new_state] = dfa.is_accept_state[rep_s];

        for (int b = 0; b < 256; ++b) {
            int32_t nxt = dfa.transition_table[static_cast<size_t>(rep_s) * 256 + b];
            min_dfa.transition_table[static_cast<size_t>(new_state) * 256 + b] =
                (nxt == -1) ? -1 : remap[partition[nxt]];
        }
    }

    return min_dfa;
}

CompiledDfa DfaCompiler::compile(const GrammarGraph& graph, int32_t max_states) {
    CompiledDfa unmin = subset_construct(graph, max_states);
    if (!unmin.is_valid()) {
        return unmin;
    }
    return minimize(unmin);
}

}  // namespace brolm
