// Batched shared-prefix candidate scoring (ReflexModel::score_candidates)
// and live mid-generation SMT field masking (ValidatorStreamMasker).

#include "brolm/hf_reflex.h"
#include "brolm/verified_validator.h"
#include "brolm/detail/compute.h"

#include "brotensor/json.h"
#include "brotensor/ops.h"
#include "brotensor/runtime.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace brolm::hf {

namespace bt = brotensor;

namespace {

[[noreturn]] void fail_batch(const std::string& msg) {
    throw std::runtime_error("brolm::hf::reflex: " + msg);
}

void pack_f32_to_dt(const float* src, int n, bt::Dtype dt, bt::Tensor& dst) {
    if (dt == bt::Dtype::FP32) {
        dst.copy_from_host_raw(src, static_cast<std::size_t>(n) * 4);
        return;
    }
    std::vector<uint16_t> tmp(static_cast<std::size_t>(n));
    if (dt == bt::Dtype::FP16) {
        for (int i = 0; i < n; ++i) tmp[static_cast<std::size_t>(i)] = bt::fp32_to_fp16_bits(src[i]);
    } else {
        for (int i = 0; i < n; ++i) tmp[static_cast<std::size_t>(i)] = bt::fp32_to_bf16_bits(src[i]);
    }
    dst.copy_from_host_raw(tmp.data(), tmp.size() * 2);
}

void unpack_to_f32(const uint8_t* raw, bt::Dtype dt, std::size_t n, std::vector<float>& out) {
    out.resize(n);
    if (dt == bt::Dtype::FP32) {
        std::memcpy(out.data(), raw, n * 4);
    } else if (dt == bt::Dtype::FP16) {
        const auto* s = reinterpret_cast<const uint16_t*>(raw);
        for (std::size_t i = 0; i < n; ++i) out[i] = bt::fp16_bits_to_fp32(s[i]);
    } else {
        const auto* s = reinterpret_cast<const uint16_t*>(raw);
        for (std::size_t i = 0; i < n; ++i) out[i] = bt::bf16_bits_to_fp32(s[i]);
    }
}

bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_val_char(char c) {
    const unsigned char uc = static_cast<unsigned char>(c);
    return c == '-' || std::isdigit(uc) || std::isalpha(uc);
}

bool is_delim(char c) {
    return c == ',' || c == '}' || c == ']' || is_ws(c);
}

// Extract completed `"key": <int|bool>` fields from partial or complete JSON text.
void extract_partial_fields(const std::string& text, brolm::FieldMap& out, bool allow_eof = false) {
    const std::size_t n = text.size();
    std::size_t i = 0;
    while (i < n) {
        if (text[i] != '"') { ++i; continue; }
        std::size_t ks = i + 1;
        std::size_t ke = ks;
        while (ke < n && text[ke] != '"') {
            if (text[ke] == '\\' && ke + 1 < n) ke += 2;
            else ++ke;
        }
        if (ke >= n) break;
        const std::string key = text.substr(ks, ke - ks);
        i = ke + 1;
        while (i < n && is_ws(text[i])) ++i;
        if (i >= n || text[i] != ':') continue;
        ++i;
        while (i < n && is_ws(text[i])) ++i;
        if (i >= n) break;
        if (text[i] == '"') {
            ++i;
            while (i < n && text[i] != '"') {
                if (text[i] == '\\' && i + 1 < n) i += 2;
                else ++i;
            }
            if (i < n) ++i;
            continue;
        }
        const std::size_t vs = i;
        while (i < n && is_val_char(text[i])) ++i;
        // Only treat the field as completed once a delimiter follows it (or at EOF when allow_eof).
        if (i > vs && (allow_eof ? (i == n || is_delim(text[i])) : (i < n && is_delim(text[i])))) {
            const std::string val = text.substr(vs, i - vs);
            if (val == "true") {
                out[key] = 1;
            } else if (val == "false") {
                out[key] = 0;
            } else {
                char* endp = nullptr;
                const long long v = std::strtoll(val.c_str(), &endp, 10);
                if (endp && *endp == '\0') out[key] = static_cast<int64_t>(v);
            }
        }
    }
}

bool integer_prefix_in_range(const std::string& s, int64_t lo, int64_t hi) {
    if (s.empty() || lo > hi) return false;
    if (s == "-") return lo < 0;
    size_t i = 0;
    const bool neg = (s[0] == '-');
    if (neg) {
        i = 1;
        if (i >= s.size()) return lo < 0;
    }
    // Disallow leading zeros like "00", "01", "-0" in JSON numbers.
    if (neg && s[1] == '0') return false;
    if (!neg && s.size() > 1 && s[0] == '0') return false;
    uint64_t abs_p = 0;
    for (; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        const uint64_t d = static_cast<uint64_t>(s[i] - '0');
        if (abs_p > 900000000000000000ULL) return false;
        abs_p = abs_p * 10ULL + d;
    }
    if (!neg && abs_p == 0) {
        return lo <= 0 && hi >= 0;
    }
    // Test 10^k extensions for k = 0..16 without signed 64-bit overflow.
    uint64_t mult = 1;
    for (int k = 0; k <= 16; ++k) {
        if (abs_p <= static_cast<uint64_t>(INT64_MAX) / mult) {
            const uint64_t base = abs_p * mult;
            const uint64_t span = mult - 1ULL;
            if (!neg) {
                const int64_t rlo = static_cast<int64_t>(base);
                const int64_t rhi = (base <= static_cast<uint64_t>(INT64_MAX) - span)
                    ? static_cast<int64_t>(base + span) : INT64_MAX;
                if (rlo <= hi && rhi >= lo) return true;
                if (rlo > hi) break;
            } else {
                const int64_t rhi = -static_cast<int64_t>(base);
                const int64_t rlo = (base <= static_cast<uint64_t>(INT64_MAX) - span)
                    ? -static_cast<int64_t>(base + span) : INT64_MIN;
                if (rlo <= hi && rhi >= lo) return true;
                if (rhi < lo) break;
            }
        } else {
            break;
        }
        if (mult > 100000000000000000ULL) break;
        mult *= 10ULL;
    }
    return false;
}

bool integer_value_valid(const std::string& s, int64_t lo, int64_t hi,
                         uint64_t align, uint64_t nz_mask, uint64_t z_mask) {
    if (s.empty() || s == "-") return false;
    if (s[0] == '-' && (s.size() < 2 || s[1] == '0')) return false;
    if (s[0] == '0' && s.size() > 1) return false;
    for (size_t i = (s[0] == '-' ? 1 : 0); i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    char* endp = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &endp, 10);
    if (errno != 0 || !endp || *endp != '\0') return false;
    const int64_t val = static_cast<int64_t>(v);
    if (val < lo || val > hi) return false;
    if (align > 1 && (val % static_cast<int64_t>(align)) != 0) return false;
    if (nz_mask != 0 && (static_cast<uint64_t>(val) & nz_mask) == 0) return false;
    if (z_mask != 0 && (static_cast<uint64_t>(val) & z_mask) != 0) return false;
    return true;
}

bool can_accept_field_piece(const std::string& buf,
                            const std::vector<std::string>& allowed,
                            bool has_range,
                            int64_t dom_min,
                            int64_t dom_max,
                            uint64_t dom_align,
                            uint64_t dom_nz_mask,
                            uint64_t dom_z_mask,
                            bool allow_leading_ws,
                            const std::string& piece) {
    if (piece.empty() || (!has_range && allowed.empty())) return false;
    std::size_t idx = 0;
    std::string next = buf;
    if (next.empty()) {
        while (idx < piece.size() && is_ws(piece[idx])) ++idx;
        if (idx == piece.size()) return allow_leading_ws && piece.size() == 1 && piece[0] == ' ';
    }
    while (idx < piece.size() && is_val_char(piece[idx])) {
        next.push_back(piece[idx++]);
    }
    if (idx == piece.size()) {
        if (has_range) {
            return integer_prefix_in_range(next, dom_min, dom_max);
        }
        for (const auto& av : allowed) {
            if (av.size() >= next.size() && av.compare(0, next.size(), next) == 0) return true;
        }
        return false;
    }
    // Trailing character(s) after value: must start with a JSON delimiter and `next` must be a valid complete value.
    if (!is_delim(piece[idx]) || next.empty()) return false;
    if (has_range) {
        return integer_value_valid(next, dom_min, dom_max, dom_align, dom_nz_mask, dom_z_mask);
    }
    for (const auto& av : allowed) {
        if (av == next) return true;
    }
    return false;
}

}  // namespace

CandidateScoreResult ReflexModel::score_candidates(
    std::span<const int32_t> shared_prefix,
    const std::vector<std::vector<int32_t>>& suffixes,
    int32_t pos_tok,
    int32_t neg_tok,
    const std::vector<int32_t>* space_peers) const {
    brolm::detail::ModelGateGuard<ReflexModel> gate(const_cast<ReflexModel&>(*this), 0);
    CandidateScoreResult res;
    const int N = static_cast<int>(suffixes.size());
    if (N == 0) return res;

    const int32_t pos_s = (pos_tok >= 0 && pos_tok < cfg_.vocab_size) ? vocab_to_short_[static_cast<std::size_t>(pos_tok)] : -1;
    const int32_t neg_s = (neg_tok >= 0 && neg_tok < cfg_.vocab_size) ? vocab_to_short_[static_cast<std::size_t>(neg_tok)] : -1;
    if (pos_s < 0 || neg_s < 0) fail_batch("score_candidates: pos_tok and neg_tok must be in shortlist");

    res.scores.resize(static_cast<std::size_t>(N), 0.0f);
    res.margins.resize(static_cast<std::size_t>(N), 0.0f);

    if (has_copy_head_) {
        // Copy-head models mix context copy attention on host; intern OOV tokens
        // across prefix + candidates and reuse shared prefix KV/copy state.
        const int P = static_cast<int>(shared_prefix.size());
        ReflexState st;
        int max_len = 0;
        std::size_t total_toks = shared_prefix.size();
        for (const auto& suf : suffixes) {
            const int li = P + static_cast<int>(suf.size());
            if (li <= 0) fail_batch("score_candidates: empty candidate sequence");
            max_len = std::max(max_len, li);
            total_toks += suf.size();
        }
        std::vector<int32_t> all_ids;
        all_ids.reserve(total_toks);
        all_ids.insert(all_ids.end(), shared_prefix.begin(), shared_prefix.end());
        for (const auto& suf : suffixes) all_ids.insert(all_ids.end(), suf.begin(), suf.end());

        reset(st, std::max(max_len + 8, 64));
        prepare_prompt_oov(st, all_ids, nullptr, nullptr, nullptr, space_peers);

        std::vector<float> logits;
        int32_t dummy = 0;
        const int reuse = std::max(0, P - 1);
        if (reuse > 0) {
            prefill(st, shared_prefix.data(), reuse, false, dummy, nullptr);
        }
        std::vector<int32_t> tail;
        for (int i = 0; i < N; ++i) {
            rewind(st, reuse);
            tail.clear();
            if (P > reuse) tail.push_back(shared_prefix[static_cast<std::size_t>(reuse)]);
            const auto& suf = suffixes[static_cast<std::size_t>(i)];
            tail.insert(tail.end(), suf.begin(), suf.end());
            prefill(st, tail.data(), static_cast<int>(tail.size()), false, dummy, &logits);
            const float m = logits[static_cast<std::size_t>(pos_s)] - logits[static_cast<std::size_t>(neg_s)];
            res.margins[static_cast<std::size_t>(i)] = m;
            res.scores[static_cast<std::size_t>(i)] = 1.0f / (1.0f + std::exp(-m));
            if (res.best_index < 0 || m > res.margins[static_cast<std::size_t>(res.best_index)]) res.best_index = i;
        }
        return res;
    }

    const int D = cfg_.hidden, nh = cfg_.heads, hd = cfg_.head_dim, half = hd / 2;
    const int P = static_cast<int>(shared_prefix.size());

    // Precompute shared prefix embeddings once on host and reuse across all N sequences.
    std::vector<float> pref_emb(static_cast<std::size_t>(P) * D);
    int32_t pref_prev1 = cfg_.eos_token_id;
    for (int t = 0; t < P; ++t) {
        gather_embed_f32(pref_prev1, shared_prefix[static_cast<std::size_t>(t)],
                         pref_emb.data() + static_cast<std::size_t>(t) * D);
        pref_prev1 = shared_prefix[static_cast<std::size_t>(t)];
    }

    std::vector<int32_t> cu_h(static_cast<std::size_t>(N) + 1, 0);
    std::vector<int32_t> last_rows(static_cast<std::size_t>(N), 0);
    int total_T = 0;
    int max_seqlen = 0;
    for (int i = 0; i < N; ++i) {
        const int li = P + static_cast<int>(suffixes[static_cast<std::size_t>(i)].size());
        if (li <= 0) fail_batch("score_candidates: empty candidate sequence");
        total_T += li;
        cu_h[static_cast<std::size_t>(i) + 1] = total_T;
        last_rows[static_cast<std::size_t>(i)] = total_T - 1;
        if (li > max_seqlen) max_seqlen = li;
    }

    std::vector<float> emb_h(static_cast<std::size_t>(total_T) * D);
    std::vector<float> cos_h(static_cast<std::size_t>(total_T) * half);
    std::vector<float> sin_h(static_cast<std::size_t>(total_T) * half);

    // Precompute RoPE table up to max_seqlen on host
    std::vector<float> rope_c(static_cast<std::size_t>(max_seqlen) * half);
    std::vector<float> rope_s(static_cast<std::size_t>(max_seqlen) * half);
    for (int p = 0; p < max_seqlen; ++p) {
        for (int j = 0; j < half; ++j) {
            const double ang = static_cast<double>(p) * inv_freq_[static_cast<std::size_t>(j)];
            rope_c[static_cast<std::size_t>(p) * half + j] = static_cast<float>(std::cos(ang));
            rope_s[static_cast<std::size_t>(p) * half + j] = static_cast<float>(std::sin(ang));
        }
    }

    for (int i = 0; i < N; ++i) {
        const int base_r = cu_h[static_cast<std::size_t>(i)];
        const auto& suf = suffixes[static_cast<std::size_t>(i)];
        const int li = P + static_cast<int>(suf.size());
        if (P > 0) {
            std::memcpy(emb_h.data() + static_cast<std::size_t>(base_r) * D,
                        pref_emb.data(), static_cast<std::size_t>(P) * D * sizeof(float));
        }
        int32_t prev1 = pref_prev1;
        for (int t = 0; t < static_cast<int>(suf.size()); ++t) {
            gather_embed_f32(prev1, suf[static_cast<std::size_t>(t)],
                             emb_h.data() + static_cast<std::size_t>(base_r + P + t) * D);
            prev1 = suf[static_cast<std::size_t>(t)];
        }
        std::memcpy(cos_h.data() + static_cast<std::size_t>(base_r) * half,
                    rope_c.data(), static_cast<std::size_t>(li) * half * sizeof(float));
        std::memcpy(sin_h.data() + static_cast<std::size_t>(base_r) * half,
                    rope_s.data(), static_cast<std::size_t>(li) * half * sizeof(float));
    }

    bt::Tensor u_in = bt::Tensor::empty_on(dev_, total_T, D, dt_);
    pack_f32_to_dt(emb_h.data(), total_T * D, dt_, u_in);
    bt::Tensor cu_d = bt::Tensor::empty_on(dev_, N + 1, 1, bt::Dtype::INT32);
    cu_d.copy_from_host_raw(cu_h.data(), cu_h.size() * sizeof(int32_t));
    bt::Tensor last_idx_d = bt::Tensor::empty_on(dev_, N, 1, bt::Dtype::INT32);
    last_idx_d.copy_from_host_raw(last_rows.data(), last_rows.size() * sizeof(int32_t));
    bt::Tensor cos_d = bt::Tensor::from_host_on(dev_, cos_h.data(), total_T, half);
    bt::Tensor sin_d = bt::Tensor::from_host_on(dev_, sin_h.data(), total_T, half);

    bt::Tensor p_x, p_qkv, p_attn, p_proj, p_mlp, p_mlp_act;
    bt::Tensor p_q = bt::Tensor::empty_on(dev_, total_T, D, dt_);
    bt::Tensor p_k = bt::Tensor::empty_on(dev_, total_T, D, dt_);
    bt::Tensor p_v = bt::Tensor::empty_on(dev_, total_T, D, dt_);
    const int32_t* cu_ptr = static_cast<const int32_t*>(cu_d.data);

    for (int i = 0; i < cfg_.layers; ++i) {
        const ReflexLayerW& lw = layers_[static_cast<std::size_t>(i)];
        bt::rms_norm_forward(u_in, lw.ln1_g, cfg_.rms_norm_eps, p_x);
        brolm::detail::linear_batched(lw.w_qkv, nullptr, p_x, p_qkv);
        bt::copy_d2d_strided(p_qkv, 0, 3 * D, p_q, 0, D, D, total_T);
        bt::copy_d2d_strided(p_qkv, D, 3 * D, p_k, 0, D, D, total_T);
        bt::copy_d2d_strided(p_qkv, 2 * D, 3 * D, p_v, 0, D, D, total_T);
        bt::rope_apply(p_q, cos_d, sin_d, hd, nh, p_q);
        bt::rope_apply(p_k, cos_d, sin_d, hd, nh, p_k);
        bt::flash_attention_varlen_forward(p_q, p_k, p_v, cu_ptr, cu_ptr,
                                           N, max_seqlen, max_seqlen, nh, hd, true, p_attn);
        brolm::detail::linear_batched(lw.w_o, nullptr, p_attn, p_proj);
        bt::fused_residual_rmsnorm(u_in, p_proj, lw.ln2_g, cfg_.rms_norm_eps, p_x);
        brolm::detail::linear_batched(lw.w_gate_up, nullptr, p_x, p_mlp);
        bt::swiglu_forward(p_mlp, p_mlp_act);
        brolm::detail::linear_batched(lw.w_down, nullptr, p_mlp_act, p_proj);
        bt::add_inplace(u_in, p_proj);
    }

    bt::Tensor last_u, last_x, logits;
    bt::gather_rows(u_in, last_idx_d, last_u);
    bt::rms_norm_forward(last_u, final_g_, cfg_.rms_norm_eps, last_x);
    brolm::detail::linear_batched(w_head_short_, nullptr, last_x, logits);

    std::vector<uint8_t> raw(logits.bytes());
    logits.copy_to_host_raw(raw.data(), raw.size());
    std::vector<float> log_f;
    unpack_to_f32(raw.data(), logits.dtype, static_cast<std::size_t>(N) * cfg_.shortlist_size, log_f);

    const int V_s = cfg_.shortlist_size;
    for (int i = 0; i < N; ++i) {
        const float* row = log_f.data() + static_cast<std::size_t>(i) * V_s;
        const float m = row[pos_s] - row[neg_s];
        res.margins[static_cast<std::size_t>(i)] = m;
        res.scores[static_cast<std::size_t>(i)] = 1.0f / (1.0f + std::exp(-m));
        if (res.best_index < 0 || m > res.margins[static_cast<std::size_t>(res.best_index)]) res.best_index = i;
    }
    return res;
}

// ─── ValidatorStreamMasker ───────────────────────────────────────────────────

ValidatorStreamMasker::ValidatorStreamMasker(const brolm::VerifiedValidator* validator,
                                             const std::string& context_json)
    : validator_(validator) {
    if (!validator_ || context_json.empty()) return;
    brolm::FieldMap fm;
    extract_partial_fields(context_json, fm, /*allow_eof=*/true);
    // Also parse via brotensor::json when context_json is a well-formed JSON object
    try {
        const auto root = bt::json::parse(context_json);
        if (root.is_object()) {
            for (const auto& [k, v] : root.as_object()) {
                if (v.is_number()) fm[k] = static_cast<int64_t>(std::llround(v.as_number()));
                else if (v.is_bool()) fm[k] = v.as_bool() ? 1 : 0;
            }
        }
    } catch (...) {
    }
    for (const auto& [k, v] : fm) base_ctx_.emplace_back(k, v);
}

void ValidatorStreamMasker::maybe_enter_field() {
    if (!validator_ || in_field_) return;
    // Check if generated_ ends with `"<key>"\s*:\s*`
    std::size_t i = generated_.size();
    while (i > 0 && is_ws(generated_[i - 1])) --i;
    if (i == 0 || generated_[i - 1] != ':') return;
    --i;
    while (i > 0 && is_ws(generated_[i - 1])) --i;
    if (i == 0 || generated_[i - 1] != '"') return;
    const std::size_t ke = i - 1;
    std::size_t ks = ke;
    while (ks > 0 && generated_[ks - 1] != '"') --ks;
    if (ks == 0) return;
    const std::string key = generated_.substr(ks, ke - ks);
    const brolm::FieldConstraint* fc = validator_->find_field(key);
    if (!fc) return;

    brolm::FieldMap partial;
    for (const auto& [k, v] : base_ctx_) partial[k] = v;
    extract_partial_fields(generated_, partial);
    partial.erase(key);

    const brolm::FieldDomainResult dom = validator_->valid_domain_for_field(partial, key, 32);
    if (!dom.feasible) return;

    allowed_values_.clear();
    is_bool_field_ = (fc->type == brolm::FieldType::Bool);
    has_dom_range_ = !is_bool_field_;
    dom_min_ = dom.min_val;
    dom_max_ = dom.max_val;
    dom_align_ = fc->alignment;
    dom_nonzero_mask_ = fc->nonzero_mask;
    dom_zero_mask_ = fc->zero_mask;

    if (is_bool_field_) {
        for (int64_t v : dom.sample_values) {
            allowed_values_.push_back(v != 0 ? "true" : "false");
        }
        if (allowed_values_.empty()) return;
    }
    in_field_ = true;
    active_field_ = key;
    field_buf_.clear();
}

void ValidatorStreamMasker::mask_logits(float* logits, int V_short,
                                        const std::vector<std::string>& sl_pieces,
                                        const std::vector<std::string>& dyn_pieces) const {
    if (!in_field_ || (!has_dom_range_ && allowed_values_.empty())) return;
    const int V_ext = V_short + static_cast<int>(dyn_pieces.size());
    int kept = 0;
    std::vector<uint8_t> allow(static_cast<std::size_t>(V_ext), 0);
    const bool allow_ws = !generated_.empty() && generated_.back() == ':';
    for (int v = 0; v < V_short; ++v) {
        if (logits[v] <= -1e20f) continue;
        if (v < static_cast<int>(sl_pieces.size()) &&
            can_accept_field_piece(field_buf_, allowed_values_, has_dom_range_,
                                   dom_min_, dom_max_, dom_align_, dom_nonzero_mask_, dom_zero_mask_,
                                   allow_ws, sl_pieces[static_cast<std::size_t>(v)])) {
            allow[static_cast<std::size_t>(v)] = 1;
            ++kept;
        }
    }
    for (std::size_t k = 0; k < dyn_pieces.size(); ++k) {
        const int idx = V_short + static_cast<int>(k);
        if (logits[idx] <= -1e20f) continue;
        if (can_accept_field_piece(field_buf_, allowed_values_, has_dom_range_,
                                   dom_min_, dom_max_, dom_align_, dom_nonzero_mask_, dom_zero_mask_,
                                   allow_ws, dyn_pieces[k])) {
            allow[static_cast<std::size_t>(idx)] = 1;
            ++kept;
        }
    }
    if (kept == 0) return;  // guard against exotic vocab tokenization
    for (int v = 0; v < V_ext; ++v) {
        if (!allow[static_cast<std::size_t>(v)]) {
            logits[v] = -std::numeric_limits<float>::infinity();
        }
    }
}

void ValidatorStreamMasker::accept(const std::string& text) {
    if (!validator_) return;
    generated_ += text;
    if (in_field_) {
        std::size_t idx = 0;
        if (field_buf_.empty()) {
            while (idx < text.size() && is_ws(text[idx])) ++idx;
        }
        while (idx < text.size() && is_val_char(text[idx])) {
            field_buf_.push_back(text[idx++]);
        }
        if (idx < text.size() && is_delim(text[idx])) {
            in_field_ = false;
            has_dom_range_ = false;
            is_bool_field_ = false;
            active_field_.clear();
            field_buf_.clear();
            allowed_values_.clear();
        }
    }
    maybe_enter_field();
}

}  // namespace brolm::hf
