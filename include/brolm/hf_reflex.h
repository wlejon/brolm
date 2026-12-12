#pragma once

// Standalone sub-millisecond Qwen4-distilled runtime reflex micro-decoder
// (model_type == "brolm_qwen4_reflex_micro"):
//
// Runs completely independently of Qwen4-35B-A3B (zero 35B weights in RAM/VRAM,
// ~10-25 MB total footprint, fits in L3 cache) inside a captured VulkanGraph
// for >2,000 tok/s (<0.5 ms/token) single-stream generation with full Brass-JIT
// and TokenTrie Grammar + VerifiedValidator SMT masking support over its compact
// shortlist vocabulary + open-vocab copy head.

#include "brolm/detail/generate.h"
#include "brolm/grammar.h"

#include "brotensor/cuda_graph.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace brolm::hf {

struct ReflexConfig {
    std::string model_type = "brolm_qwen4_reflex_micro";
    int hidden = 512;
    int intermediate = 1536;
    int layers = 2;
    int heads = 8;
    int head_dim = 64;
    int ple_buckets = 16384;   // first half unigram hash over full vocab, second half bigram hash
    int shortlist_size = 4096;
    int vocab_size = 248320;
    int eos_token_id = 248046;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;

    static ReflexConfig from_json(const std::string& json_text);
    std::string to_json() const;
};

// Deterministic unigram + bigram hash pair across full 248k Qwen4 vocab IDs.
inline std::pair<int32_t, int32_t> reflex_ple_hash(int32_t prev1, int32_t cur, int ple_buckets) {
    if (ple_buckets < 2) return {0, 0};
    const uint64_t half = static_cast<uint64_t>(ple_buckets / 2);
    const uint64_t h1 = static_cast<uint64_t>(static_cast<uint32_t>(cur)) * 0x9E3779B97F4A7C15ULL;
    const uint64_t h2 = (static_cast<uint64_t>(static_cast<uint32_t>(prev1)) * 0xBF58476D1CE4E5B9ULL) ^
                        (static_cast<uint64_t>(static_cast<uint32_t>(cur)) * 0x94D049BB133111EBULL);
    return {static_cast<int32_t>(h1 % half), static_cast<int32_t>(half + (h2 % half))};
}

struct ReflexLayerW {
    brotensor::Tensor ln1_g, w_qkv, w_o;
    brotensor::Tensor ln2_g, w_gate_up, w_down;
};

struct ReflexState {
    int max_seq = 0;
    int len = 0;
    int32_t ctx_prev1 = -1;

    std::vector<brotensor::Tensor> K, V;  // per layer: (max_seq, D) at dt
    brotensor::Tensor stage_f;            // (1, D) at dt: tok_embed + ple_unigram + ple_bigram
    brotensor::Tensor stage_i;            // (2, 1) INT32: [pos, pos + 1]
    brotensor::Tensor cos_t, sin_t;       // (1, hd / 2) FP32
    brotensor::Tensor x, qkv, attn, proj, mlp, mlp_act, logits_short, argmax_d;
    brotensor::Tensor copy_proj;          // (1, 3*Dc + 1 + has_strip) at dt

    // Prefill scratch (L >= 1)
    brotensor::Tensor p_x, p_qkv, p_q, p_k, p_v, p_attn, p_proj, p_mlp;

    bool captured = false;
    brotensor::CudaGraph graph;

    std::vector<float> host_f32;
    std::vector<uint16_t> host_f16;

    // Exact vocab IDs cached in K/V at positions [0 .. len-1] for LCP prefix reuse
    std::vector<int32_t> ctx_vocab_ids;

    // Optional induction-shifted pointer-generator copy head state
    std::vector<int32_t> ctx_short_ids;
    std::vector<float> ctx_kc_prev;      // (copy_dim,) W_ck_prev * x_norm[len - 1]
    std::vector<float> ctx_kc_prev_all;  // (len * copy_dim,) W_ck_prev * x_norm[0..len-1]
    std::vector<float> ctx_k_copy_base;  // (len * copy_dim,) K_copy without copy_wk_next lookahead
    std::vector<float> ctx_k_copy;       // (len * copy_dim,) active K_copy[0..len-1]
    // Open-vocab dynamic prompt-OOV extension tables (indices V_short + k)
    std::vector<int32_t> dyn_vocab_ids;
    std::vector<int32_t> dyn_alt_ext;
    std::vector<std::string> dyn_pieces;
    std::vector<std::pair<int32_t, int32_t>> short_alt_override;
};

struct CandidateScoreResult {
    int best_index = -1;
    std::vector<float> scores;   // sigmoid(logit[pos] - logit[neg]) per candidate
    std::vector<float> margins;  // raw logit[pos] - logit[neg] per candidate
};

// Incremental mid-generation SMT field masker (implemented in hf_reflex_batch.cpp).
class ValidatorStreamMasker {
public:
    ValidatorStreamMasker(const brolm::VerifiedValidator* validator, const std::string& context_json);
    bool active() const { return in_field_; }
    void mask_logits(float* logits, int V_short, const std::vector<std::string>& sl_pieces,
                     const std::vector<std::string>& dyn_pieces) const;
    void accept(const std::string& text);

private:
    void maybe_enter_field();
    const brolm::VerifiedValidator* validator_ = nullptr;
    std::vector<std::pair<std::string, int64_t>> base_ctx_;
    std::string generated_;
    bool in_field_ = false;
    std::string active_field_;
    std::string field_buf_;
    std::vector<std::string> allowed_values_;
    bool is_bool_field_ = false;
    bool has_dom_range_ = false;
    int64_t dom_min_ = 0;
    int64_t dom_max_ = 0;
    uint64_t dom_align_ = 0;
    uint64_t dom_nonzero_mask_ = 0;
    uint64_t dom_zero_mask_ = 0;
};

struct ReflexInitOptions {
    ReflexConfig config;
    bool with_copy_head = false;
    bool with_copy_next = false;
    int copy_dim = 16;
    uint64_t seed = 0x517cc1b727220a95ULL;
};

// Initialize a fresh standalone byte-level BPE ReflexModel checkpoint directory
// (config.json, tokenizer.json, model.safetensors) ready for load() & ReflexTrainer.
bool init_reflex_checkpoint(const std::string& dir,
                            const ReflexInitOptions& opts = {},
                            std::string* err = nullptr);

class ReflexModel {
    friend class ReflexTrainer;
public:
    ~ReflexModel();
    ReflexModel(const ReflexModel&) = delete;
    ReflexModel& operator=(const ReflexModel&) = delete;
    ReflexModel(ReflexModel&&) = delete;
    ReflexModel& operator=(ReflexModel&&) = delete;

    static std::unique_ptr<ReflexModel> load(const std::string& dir);
    static std::unique_ptr<ReflexModel> from_entries(
        const ReflexConfig& cfg,
        const std::vector<brotensor::safetensors::WriteEntry>& entries);

    const ReflexConfig& config() const { return cfg_; }
    brotensor::Device device() const { return dev_; }
    brotensor::Dtype compute_dtype() const { return dt_; }
    const std::vector<int32_t>& shortlist_ids() const { return shortlist_ids_; }
    const std::vector<int32_t>& vocab_to_short() const { return vocab_to_short_; }

    void reset(ReflexState& s, int max_seq) const;
    void rewind(ReflexState& s, int new_len) const;
    void reset_cache() const;
    int cache_slots() const { return cache_slot_limit_; }
    void set_cache_slots(int n) const;
    int last_prefix_hit() const { return last_prefix_hit_; }

    // Prefill prompt tokens `ids[0..L)` and return shortlist logits for the last position (or argmax).
    void prefill(ReflexState& s, const int32_t* ids, int L, bool greedy_argmax,
                 int32_t& out_short_idx, std::vector<float>* out_logits_short) const;

    // One VulkanGraph-captured decode step (`L = 1`).
    void step(ReflexState& s, int32_t tok_id, bool greedy_argmax,
              int32_t& out_short_idx, std::vector<float>* out_logits_short) const;

    // Full standalone generation (greedy, stochastic, optional Grammar + VerifiedValidator SMT masking).
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_ids,
        int eos_id,
        const brolm::detail::GenerateOptions& opts,
        const std::vector<std::string>* shortlist_pieces = nullptr,
        const std::function<std::string(int32_t)>& decode_fn = nullptr,
        brolm::detail::TokenCallback callback = nullptr,
        const std::atomic<bool>* cancel = nullptr,
        const std::function<std::vector<int32_t>(const std::string&)>& encode_fn = nullptr,
        const std::vector<int32_t>* space_peers = nullptr) const;

    // Batched shared-prefix candidate scoring in ONE packed varlen GPU forward pass.
    CandidateScoreResult score_candidates(
        std::span<const int32_t> shared_prefix,
        const std::vector<std::vector<int32_t>>& suffixes,
        int32_t pos_tok,
        int32_t neg_tok,
        const std::vector<int32_t>* space_peers = nullptr) const;

    // Isolated VulkanGraph step latency (ms/token).
    double bench_step_ms(int steps = 128) const;

    // Mean & minimum top1-top2 logit margin (nats) across multi-option choice steps of last generate().
    double last_mean_margin() const { return last_mean_margin_; }
    double last_min_margin() const { return last_min_margin_; }
    bool has_copy_head() const { return has_copy_head_; }
    bool has_copy_next() const { return has_copy_next_; }
    int copy_dim() const { return copy_dim_; }

    std::atomic<bool> busy{false};

private:
    ReflexModel() = default;
    void init_from_views(
        const std::function<const brotensor::safetensors::TensorView*(std::string_view)>& find_view,
        bool copy_host_embeds);
    void ensure_rope(int n) const;
    void gather_embed_f32(int32_t prev1, int32_t cur, float* dst_d) const;
    int32_t resolve_ext_id(const ReflexState& s, int32_t tid) const;
    int32_t ext_to_vocab(const ReflexState& s, int32_t ext_id) const;
    int32_t alt_of_ext(const ReflexState& s, int32_t ext_id) const;
    void prepare_prompt_oov(ReflexState& s,
                            const std::vector<int32_t>& prompt_ids,
                            const std::vector<std::string>* sl_pieces,
                            const std::function<std::string(int32_t)>& decode_fn,
                            const std::function<std::vector<int32_t>(const std::string&)>& encode_fn,
                            const std::vector<int32_t>* space_peers = nullptr) const;
    int32_t mix_copy_logits(const ReflexState& s, const float* qc, float g_logit, float gs_logit,
                            const std::vector<float>& vocab_logits, std::vector<float>& out_logits) const;

    ReflexConfig cfg_;
    brotensor::Device dev_;
    brotensor::Dtype dt_ = brotensor::Dtype::FP16;

    brotensor::safetensors::File st_file_;
    std::vector<uint8_t> owned_tok_bytes_;
    std::vector<uint8_t> owned_ple_bytes_;
    brotensor::safetensors::TensorView owned_tok_view_;
    brotensor::safetensors::TensorView owned_ple_view_;
    const brotensor::safetensors::TensorView* tok_view_ = nullptr;  // host-mmap'd or owned [V_short, D]
    const brotensor::safetensors::TensorView* ple_view_ = nullptr;  // host-mmap'd or owned [ple_buckets, D]

    std::vector<int32_t> shortlist_ids_;
    std::vector<int32_t> vocab_to_short_;

    std::vector<ReflexLayerW> layers_;
    brotensor::Tensor final_g_, w_head_short_;  // (V_short, D) Q4_K or dt

    bool has_copy_head_ = false;
    bool has_copy_strip_ = false;
    bool has_copy_next_ = false;
    int copy_dim_ = 0;
    int copy_proj_rows_ = 0;
    brotensor::Tensor copy_wk_, copy_wk_prev_, copy_wk_next_, copy_wall_;
    float copy_bg_ = 0.0f;
    float copy_bs_ = 0.0f;
    float copy_ind_a1_ = 0.0f;
    float copy_ind_a2_ = 0.0f;
    float copy_walign_ = 0.0f;
    std::vector<float> copy_wrg_;
    std::vector<int32_t> copy_alt_short_;

    static constexpr int kDefaultCacheSlots = 6;
    static constexpr int kMaxCacheSlots = 16;
    struct CacheSlot {
        ReflexState state;
        uint64_t lru_tick = 0;
    };

    mutable std::vector<float> inv_freq_;
    mutable brotensor::Tensor cos_all_, sin_all_;
    mutable int rope_cap_ = 0;
    mutable std::vector<CacheSlot> cache_pool_;
    mutable int cache_slot_limit_ = kDefaultCacheSlots;
    mutable uint64_t cache_clock_ = 0;
    mutable int last_prefix_hit_ = 0;
    mutable double last_mean_margin_ = 0.0;
    mutable double last_min_margin_ = 0.0;
};

}  // namespace brolm::hf
