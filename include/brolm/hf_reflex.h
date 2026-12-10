#pragma once

// Standalone sub-millisecond Qwen4-distilled runtime reflex micro-decoder
// (model_type == "brolm_qwen4_reflex_micro"):
//
// Runs completely independently of Qwen4-35B-A3B (zero 35B weights in RAM/VRAM,
// ~10-25 MB total footprint, fits in L3 cache) inside a captured VulkanGraph
// for >2,000 tok/s (<0.5 ms/token) single-stream generation with full Brass-JIT
// and TokenTrie Grammar support over its compact shortlist vocabulary.

#include "brolm/detail/generate.h"
#include "brolm/grammar.h"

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
    brotensor::Tensor x, qkv, attn, proj, mlp, logits_short, argmax_d;

    // Prefill scratch (L >= 1)
    brotensor::Tensor p_x, p_qkv, p_q, p_k, p_v, p_attn, p_proj, p_mlp;

    bool captured = false;
    brotensor::CudaGraph graph;

    std::vector<float> host_f32;
    std::vector<uint16_t> host_f16;
};

class ReflexModel {
public:
    static std::unique_ptr<ReflexModel> load(const std::string& dir);

    const ReflexConfig& config() const { return cfg_; }
    brotensor::Device device() const { return dev_; }
    brotensor::Dtype compute_dtype() const { return dt_; }
    const std::vector<int32_t>& shortlist_ids() const { return shortlist_ids_; }
    const std::vector<int32_t>& vocab_to_short() const { return vocab_to_short_; }

    void reset(ReflexState& s, int max_seq) const;

    // Prefill prompt tokens `ids[0..L)` and return shortlist logits for the last position (or argmax).
    void prefill(ReflexState& s, const int32_t* ids, int L, bool greedy_argmax,
                 int32_t& out_short_idx, std::vector<float>* out_logits_short) const;

    // One VulkanGraph-captured decode step (`L = 1`).
    void step(ReflexState& s, int32_t tok_id, bool greedy_argmax,
              int32_t& out_short_idx, std::vector<float>* out_logits_short) const;

    // Full standalone generation (greedy, stochastic, optional Grammar masked over shortlist!).
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_ids,
        int eos_id,
        const brolm::detail::GenerateOptions& opts,
        const std::vector<std::string>* shortlist_pieces = nullptr,
        const std::function<std::string(int32_t)>& decode_fn = nullptr,
        brolm::detail::TokenCallback callback = nullptr,
        const std::atomic<bool>* cancel = nullptr) const;

    // Isolated VulkanGraph step latency (ms/token).
    double bench_step_ms(int steps = 128) const;

    // Mean & minimum top1-top2 logit margin (nats) across multi-option choice steps of last generate().
    double last_mean_margin() const { return last_mean_margin_; }
    double last_min_margin() const { return last_min_margin_; }

    std::atomic<bool> busy{false};

private:
    ReflexModel() = default;
    void ensure_rope(int n) const;
    void gather_embed_f32(int32_t prev1, int32_t cur, float* dst_d) const;

    ReflexConfig cfg_;
    brotensor::Device dev_;
    brotensor::Dtype dt_ = brotensor::Dtype::FP16;

    brotensor::safetensors::File st_file_;
    const brotensor::safetensors::TensorView* tok_view_ = nullptr;  // host-mmap'd [V_short, D]
    const brotensor::safetensors::TensorView* ple_view_ = nullptr;  // host-mmap'd [ple_buckets, D]

    std::vector<int32_t> shortlist_ids_;
    std::vector<int32_t> vocab_to_short_;

    std::vector<ReflexLayerW> layers_;
    brotensor::Tensor final_g_, w_head_short_;  // (V_short, D) Q4_K or dt

    mutable std::vector<float> inv_freq_;
    mutable brotensor::Tensor cos_all_, sin_all_;
    mutable int rope_cap_ = 0;
    mutable double last_mean_margin_ = 0.0;
    mutable double last_min_margin_ = 0.0;
};

}  // namespace brolm::hf
