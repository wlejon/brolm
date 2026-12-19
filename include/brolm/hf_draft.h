#pragma once

// brolm::hf self-speculative EAGLE-PLE micro-drafter:
//
// A compact (~10M GPU params + host-mmap'd hashed bigram/trigram PLE table +
// Q4_K shortlist slice of the teacher's lm_head) causal micro-model conditioned
// on the teacher's final hidden states and token embeddings. Captured as a
// VulkanGraph / CudaGraph for < 0.3 ms/token drafting and paired with exact
// lossless verification (greedy + Leviathan-Chen stochastic + Brass-JIT Grammar).

#include "brolm/detail/generate.h"
#include "brolm/hf.h"

#include "brotensor/cuda_graph.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace brolm::hf {

struct DraftConfig {
    std::string model_type = "brolm_eagle_ple_draft";
    int teacher_hidden = 2048;
    int hidden = 512;
    int intermediate = 1536;
    int layers = 2;
    int heads = 8;
    int head_dim = 64;
    int ple_buckets = 32768;   // first half bigram, second half trigram
    int shortlist_size = 16384;
    int vocab_size = 248320;
    int eos_token_id = 248046;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;

    // Qwen4-MTP compressed drafter fields (model_type == "brolm_qwen4_mtp_draft")
    int num_streams = 1;
    int hc_lowrank = 256;
    int n_q = 16;
    int n_kv = 2;
    int rotary_dim = 64;
    int shared_inter = 512;
    int distilled_inter = 2048;
    int step2_rank = 256;
    float logit_scale = 1.0f;  // calibrated shortlist logit scale for stochastic (!greedy) sampling

    static DraftConfig from_json(const std::string& json_text);
    std::string to_json() const;
};

struct MtpDraftWeights;
struct MtpDraftState;

struct SpecStats {
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t verify_steps = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    int prompt = 0;           // the prompt's tokens, a picture's rows each counted
    int reused = 0;           // of them, how many the cache already held
    double prompt_ms = 0.0;   // reading the rest

    double acceptance_rate() const {
        return drafted > 0 ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
    }
    double mean_tokens_per_step() const {
        return verify_steps > 0 ? static_cast<double>(accepted + verify_steps) / static_cast<double>(verify_steps) : 0.0;
    }
};

// Deterministic 64-bit Qwen4-style hashed bigram + trigram PLE bucket pair.
inline std::pair<int32_t, int32_t> ple_hash_pair(int32_t prev2, int32_t prev1, int32_t cur, int ple_buckets) {
    if (ple_buckets < 2) return {0, 0};
    const uint64_t half = static_cast<uint64_t>(ple_buckets / 2);
    const uint64_t m1 = (static_cast<uint64_t>(static_cast<uint32_t>(prev1)) * 0x9E3779B97F4A7C15ULL) ^
                        (static_cast<uint64_t>(static_cast<uint32_t>(cur)) * 0xBF58476D1CE4E5B9ULL);
    const uint64_t m2 = m1 ^ (static_cast<uint64_t>(static_cast<uint32_t>(prev2)) * 0x94D049BB133111EBULL);
    return {static_cast<int32_t>(m1 % half), static_cast<int32_t>(half + (m2 % half))};
}

struct DraftLayerW {
    brotensor::Tensor ln1_g, w_qkv, w_o;
    brotensor::Tensor ln2_g, w_gate_up, w_down;
};

struct DraftState {
    int max_seq = 0;
    int len = 0;
    int32_t ctx_prev2 = -1;
    int32_t ctx_prev1 = -1;

    std::vector<brotensor::Tensor> K, V;  // per layer: (max_seq, D) at dt
    brotensor::Tensor h_cur;              // (1, H) at dt
    brotensor::Tensor stage_f;            // (1, H + D) at dt: [embed(tok) | ple_sum]
    brotensor::Tensor stage_i;            // (2, 1) INT32: [pos, pos + 1]
    brotensor::Tensor cos_t, sin_t;       // (1, hd / 2) FP32
    brotensor::Tensor he_buf;             // (1, 2 * H) at dt: [rms(h_cur) | rms(e_cur)]
    brotensor::Tensor u, x, qkv, attn, proj, mlp, h_delta, logits_short, argmax_d;

    // Prefill/advance scratch (L >= 1)
    brotensor::Tensor p_hn, p_en, p_he, p_u, p_ple, p_x, p_qkv, p_q, p_k, p_v, p_attn, p_proj, p_mlp;

    bool captured = false;
    brotensor::CudaGraph graph;

    // Reusable host staging buffer (zero allocs per step)
    std::vector<float> host_f32;
    std::vector<uint16_t> host_f16;

    // Optional Qwen4-MTP backend state
    std::shared_ptr<MtpDraftState> mtp;
};

class DraftModel {
public:
    static std::unique_ptr<DraftModel> load(const std::string& dir, const Model& teacher);

    const DraftConfig& config() const { return cfg_; }
    bool uses_hyper_streams() const { return cfg_.model_type == "brolm_qwen4_mtp_draft"; }
    const std::vector<int32_t>& shortlist_ids() const { return shortlist_ids_; }
    const std::vector<int32_t>& vocab_to_short() const { return vocab_to_short_; }

    void reset(DraftState& s, int max_seq) const;
    void truncate(DraftState& s, int new_len, int32_t prev2, int32_t prev1) const;

    // Batched KV-cache advance on true teacher hidden states `h_prev` (L, H)
    // and tokens `tok_ids[0..L)`. Updates KV cache, `s.len`, and `s.ctx_*`.
    void advance(DraftState& s, const Model& teacher, const brotensor::Tensor& h_prev,
                 const int32_t* tok_ids, int L) const;

    // One VulkanGraph-captured draft step (`L = 1`):
    //   If `h_override != nullptr`, copies `h_override` (1, H) into `s.h_cur` first;
    //   otherwise feeds `s.h_cur` in-place from the previous draft step.
    //   Updates `s.h_cur` := \hat{h}_{next}, `s.len += 1`, and `s.ctx_*`.
    //   If `greedy_argmax` is true, returns the shortlist argmax index via a 4-byte read.
    //   If `out_logits_short != nullptr`, fills host FP32 shortlist logits (length V_short).
    void step_draft(DraftState& s, const Model& teacher, const brotensor::Tensor* h_override,
                    int32_t tok_id, bool greedy_argmax, int32_t& out_short_idx,
                    std::vector<float>* out_logits_short) const;

    // Measures isolated single-token draft step latency (ms/token) over `steps` steps.
    double bench_step_ms(const Model& teacher, int steps = 64) const;

private:
    DraftModel() = default;
    void ensure_rope(int n) const;
    void gather_ple_f32(int32_t prev2, int32_t prev1, int32_t cur, float* dst_d) const;

    DraftConfig cfg_;
    brotensor::Device dev_;
    brotensor::Dtype dt_ = brotensor::Dtype::FP16;

    brotensor::safetensors::File st_file_;
    const brotensor::safetensors::TensorView* ple_view_ = nullptr;  // host-mmap'd [ple_buckets, D]

    std::vector<int32_t> shortlist_ids_;
    std::vector<int32_t> vocab_to_short_;

    brotensor::Tensor g_h_, g_e_, w_he_;
    std::vector<DraftLayerW> layers_;
    brotensor::Tensor final_g_, w_out_;
    brotensor::Tensor w_head_short_;  // (V_short, H), Q4_K or dt_

    mutable std::vector<float> inv_freq_;
    mutable brotensor::Tensor cos_all_, sin_all_;
    mutable int rope_cap_ = 0;

    std::shared_ptr<MtpDraftWeights> mtp_;
};

// Lossless speculative generation using `model`'s attached `DraftModel`.
// Identical semantics to `brolm::detail::generate` (greedy, stochastic,
// penalties, Brass-JIT Grammar, EOS stopping, streaming callback, cancellation).
// Reads the prompt with Model::read_prompt, so from the longest start kept.
std::vector<int32_t> generate_speculative(
    Model& model,
    const Prompt& prompt,
    int eos_id,
    const brolm::detail::GenerateOptions& opts,
    const std::function<std::string(int32_t)>& decode_fn,
    brolm::detail::TokenCallback callback = nullptr,
    const std::atomic<bool>* cancel = nullptr,
    int draft_k_override = -1,
    SpecStats* stats_out = nullptr,
    const std::vector<std::string>* vocab_tokens = nullptr);

// The same from token ids alone.
inline std::vector<int32_t> generate_speculative(
    Model& model, const std::vector<int32_t>& prompt_ids, int eos_id,
    const brolm::detail::GenerateOptions& opts, const std::function<std::string(int32_t)>& decode_fn,
    brolm::detail::TokenCallback callback = nullptr, const std::atomic<bool>* cancel = nullptr,
    int draft_k_override = -1, SpecStats* stats_out = nullptr,
    const std::vector<std::string>* vocab_tokens = nullptr) {
    return generate_speculative(model, model.make_prompt(prompt_ids), eos_id, opts, decode_fn, std::move(callback),
                                cancel, draft_k_override, stats_out, vocab_tokens);
}

}  // namespace brolm::hf
