// Open-vocabulary induction-shifted pointer-generator copy head helpers for ReflexModel.

#include "brolm/hf_reflex.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace brolm::hf {

int32_t ReflexModel::resolve_ext_id(const ReflexState& s, int32_t tid) const {
    if (tid < 0 || tid >= cfg_.vocab_size) return -1;
    const int32_t si = vocab_to_short_[static_cast<std::size_t>(tid)];
    if (si >= 0) return si;
    for (std::size_t k = 0; k < s.dyn_vocab_ids.size(); ++k) {
        if (s.dyn_vocab_ids[k] == tid) return cfg_.shortlist_size + static_cast<int32_t>(k);
    }
    return -1;
}

int32_t ReflexModel::ext_to_vocab(const ReflexState& s, int32_t ext_id) const {
    if (ext_id < 0) return -1;
    if (ext_id < cfg_.shortlist_size) return shortlist_ids_[static_cast<std::size_t>(ext_id)];
    const std::size_t k = static_cast<std::size_t>(ext_id - cfg_.shortlist_size);
    return k < s.dyn_vocab_ids.size() ? s.dyn_vocab_ids[k] : -1;
}

int32_t ReflexModel::alt_of_ext(const ReflexState& s, int32_t ext_id) const {
    if (ext_id < 0) return -1;
    if (ext_id < cfg_.shortlist_size) {
        for (const auto& kv : s.short_alt_override) {
            if (kv.first == ext_id) return kv.second;
        }
        return copy_alt_short_[static_cast<std::size_t>(ext_id)];
    }
    const std::size_t k = static_cast<std::size_t>(ext_id - cfg_.shortlist_size);
    return k < s.dyn_alt_ext.size() ? s.dyn_alt_ext[k] : -1;
}

void ReflexModel::prepare_prompt_oov(
    ReflexState& s,
    const std::vector<int32_t>& prompt_ids,
    const std::vector<std::string>* sl_pieces,
    const std::function<std::string(int32_t)>& decode_fn,
    const std::function<std::vector<int32_t>(const std::string&)>& encode_fn,
    const std::vector<int32_t>* space_peers) const {
    const int V_short = cfg_.shortlist_size;
    s.dyn_vocab_ids.clear();
    s.dyn_alt_ext.clear();
    s.dyn_pieces.clear();
    s.short_alt_override.clear();

    auto intern_ext = [&](int32_t tid) -> int32_t {
        if (tid < 0 || tid >= cfg_.vocab_size) return -1;
        const int32_t ex = resolve_ext_id(s, tid);
        if (ex >= 0) return ex;
        const int32_t ne = V_short + static_cast<int32_t>(s.dyn_vocab_ids.size());
        s.dyn_vocab_ids.push_back(tid);
        s.dyn_alt_ext.push_back(-1);
        s.dyn_pieces.push_back(decode_fn ? decode_fn(tid) : std::string());
        return ne;
    };
    auto link_peer = [&](int32_t a, int32_t b) {
        if (a >= V_short) s.dyn_alt_ext[static_cast<std::size_t>(a - V_short)] = b;
        else if (alt_of_ext(s, a) < 0) s.short_alt_override.push_back({a, b});
        if (b >= V_short) s.dyn_alt_ext[static_cast<std::size_t>(b - V_short)] = a;
        else if (alt_of_ext(s, b) < 0) s.short_alt_override.push_back({b, a});
    };

    for (int32_t tid : prompt_ids) {
        const int32_t ea = intern_ext(tid);
        if (ea < 0 || alt_of_ext(s, ea) >= 0) continue;
        if (space_peers) {
            if (tid >= 0 && static_cast<std::size_t>(tid) < space_peers->size()) {
                const int32_t pid = (*space_peers)[static_cast<std::size_t>(tid)];
                if (pid >= 0 && pid < cfg_.vocab_size && pid != tid) {
                    const int32_t eb = intern_ext(pid);
                    if (eb >= 0 && eb != ea) link_peer(ea, eb);
                }
            }
            continue;
        }
        if (!encode_fn || (!decode_fn && !sl_pieces)) continue;
        const std::string pc = (ea < V_short && sl_pieces) ? (*sl_pieces)[static_cast<std::size_t>(ea)]
                             : (ea >= V_short)             ? s.dyn_pieces[static_cast<std::size_t>(ea - V_short)]
                                                           : decode_fn(tid);
        if (pc.empty()) continue;
        const std::string peer_s = (pc[0] == ' ' && pc.size() > 1) ? pc.substr(1)
                                 : (pc[0] != ' ')                   ? (" " + pc)
                                                                    : std::string();
        if (peer_s.empty()) continue;
        const auto pids = encode_fn(peer_s);
        if (pids.size() == 1 && pids[0] >= 0 && pids[0] < cfg_.vocab_size && pids[0] != tid) {
            const int32_t eb = intern_ext(pids[0]);
            if (eb >= 0 && eb != ea) link_peer(ea, eb);
        }
    }

    // Re-resolve cached prefix token IDs against the rebuilt dynamic OOV table so LCP reuse
    // is 100% identical to a fresh uncached prefill.
    const std::size_t n_cached = s.ctx_vocab_ids.size();
    s.ctx_short_ids.resize(n_cached);
    for (std::size_t j = 0; j < n_cached; ++j) {
        s.ctx_short_ids[j] = resolve_ext_id(s, s.ctx_vocab_ids[j]);
    }
}

int32_t ReflexModel::mix_copy_logits(const ReflexState& s, const float* qc, float g_logit, float gs_logit,
                                     const std::vector<float>& vocab_logits, std::vector<float>& out_logits) const {
    const int V_s = cfg_.shortlist_size;
    const int V_ext = V_s + static_cast<int>(s.dyn_vocab_ids.size());
    const int Dc = copy_dim_;
    const int n_ctx = static_cast<int>(s.ctx_short_ids.size());
    out_logits.assign(static_cast<std::size_t>(V_ext), 0.0f);

    auto tok_eq = [&](int32_t a, int32_t b) -> bool {
        if (a < 0 || b < 0 || a >= V_ext || b >= V_ext) return false;
        if (a == b) return true;
        return alt_of_ext(s, a) == b || alt_of_ext(s, b) == a;
    };

    // Softmax over shortlist vocab logits
    float vmax = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V_s; ++v) vmax = std::max(vmax, vocab_logits[static_cast<std::size_t>(v)]);
    double vsum = 0.0;
    for (int v = 0; v < V_s; ++v) {
        const float e = std::exp(vocab_logits[static_cast<std::size_t>(v)] - vmax);
        out_logits[static_cast<std::size_t>(v)] = e;
        vsum += static_cast<double>(e);
    }
    const float inv_vsum = static_cast<float>(1.0 / std::max(vsum, 1e-30));

    // Copy attention over valid context positions [0 .. n_ctx - 1]
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dc));
    std::vector<float> scores(static_cast<std::size_t>(n_ctx), -1e30f);
    float smax = -1e30f;
    int valid_cnt = 0;
    const int r = n_ctx - 1;
    const int32_t cur_r_s = (r >= 0) ? s.ctx_short_ids[static_cast<std::size_t>(r)] : -1;
    const int32_t prev_r_s = (r >= 1) ? s.ctx_short_ids[static_cast<std::size_t>(r - 1)] : -1;

    for (int j = 0; j < n_ctx; ++j) {
        if (s.ctx_short_ids[static_cast<std::size_t>(j)] < 0) continue;
        const float* kj = s.ctx_k_copy.data() + static_cast<std::size_t>(j) * Dc;
        float dot = 0.0f;
        for (int d = 0; d < Dc; ++d) dot += qc[d] * kj[d];
        float sc = dot * scale;
        if (j > 0 && j < r && tok_eq(s.ctx_short_ids[static_cast<std::size_t>(j - 1)], cur_r_s)) {
            sc += copy_ind_a1_;
            if (j > 1 && r > 0 && tok_eq(s.ctx_short_ids[static_cast<std::size_t>(j - 2)], prev_r_s)) {
                sc += copy_ind_a2_;
            }
        }
        scores[static_cast<std::size_t>(j)] = sc;
        if (sc > smax) smax = sc;
        ++valid_cnt;
    }

    double wrg_dot = 0.0;
    double c_align = 0.0;
    if (valid_cnt > 0) {
        double csum = 0.0;
        for (int j = 0; j < n_ctx; ++j) {
            if (s.ctx_short_ids[static_cast<std::size_t>(j)] < 0) continue;
            const float e = std::exp(scores[static_cast<std::size_t>(j)] - smax);
            scores[static_cast<std::size_t>(j)] = e;
            csum += static_cast<double>(e);
        }
        const double inv_csum = 1.0 / std::max(csum, 1e-30);
        std::vector<double> r_copy(static_cast<std::size_t>(Dc), 0.0);
        for (int j = 0; j < n_ctx; ++j) {
            if (s.ctx_short_ids[static_cast<std::size_t>(j)] < 0) continue;
            const double a = static_cast<double>(scores[static_cast<std::size_t>(j)]) * inv_csum;
            scores[static_cast<std::size_t>(j)] = static_cast<float>(a);
            const float* kj = s.ctx_k_copy.data() + static_cast<std::size_t>(j) * Dc;
            for (int d = 0; d < Dc; ++d) r_copy[static_cast<std::size_t>(d)] += a * static_cast<double>(kj[d]);
        }
        double q_dot_r = 0.0;
        for (int d = 0; d < Dc; ++d) {
            wrg_dot += static_cast<double>(copy_wrg_[static_cast<std::size_t>(d)]) * r_copy[static_cast<std::size_t>(d)];
            q_dot_r += static_cast<double>(qc[d]) * r_copy[static_cast<std::size_t>(d)];
        }
        c_align = q_dot_r * static_cast<double>(scale);
    }

    const float g = (valid_cnt > 0)
        ? static_cast<float>(1.0 / (1.0 + std::exp(-(static_cast<double>(g_logit + copy_bg_) + wrg_dot + static_cast<double>(copy_walign_) * c_align))))
        : 0.0f;
    const float gs = has_copy_strip_ ? (1.0f / (1.0f + std::exp(-(gs_logit + copy_bs_)))) : 0.0f;
    const float one_m_g = 1.0f - g;
    for (int v = 0; v < V_s; ++v) out_logits[static_cast<std::size_t>(v)] *= (one_m_g * inv_vsum);

    if (valid_cnt > 0) {
        for (int j = 0; j < n_ctx; ++j) {
            const int32_t sid = s.ctx_short_ids[static_cast<std::size_t>(j)];
            if (sid < 0 || sid >= V_ext) continue;
            const float mass = scores[static_cast<std::size_t>(j)] * g;
            const int32_t alt = alt_of_ext(s, sid);
            if (has_copy_strip_ && alt >= 0 && alt != sid && alt < V_ext) {
                out_logits[static_cast<std::size_t>(sid)] += mass * (1.0f - gs);
                out_logits[static_cast<std::size_t>(alt)] += mass * gs;
            } else {
                out_logits[static_cast<std::size_t>(sid)] += mass;
            }
        }
    }

    int32_t best = 0;
    float best_l = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V_ext; ++v) {
        const float p = out_logits[static_cast<std::size_t>(v)];
        const float lg = (v >= V_s && p <= 0.0f) ? -std::numeric_limits<float>::infinity()
                                                 : std::log(std::max(1e-12f, p));
        out_logits[static_cast<std::size_t>(v)] = lg;
        if (lg > best_l) {
            best_l = lg;
            best = v;
        }
    }
    return best;
}

}  // namespace brolm::hf
