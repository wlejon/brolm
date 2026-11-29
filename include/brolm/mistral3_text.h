#pragma once

// Mistral 3.1 text decoder — inference-only, KV-cached.
//
// The text backbone of `Mistral3ForConditionalGeneration` (and, used
// standalone, a plain Mistral causal LM). Forward-only. Runs on whichever
// backend brotensor resolves at runtime — FP32 on CPU, FP16 on a GPU backend.
//
// The typed face of brolm::hf::Model (the generic decoder, see hf.h): this
// class owns the Mistral3Config::Text; the layers, KV cache, CUDA-graph decode
// step and weight load are the generic model's.
//
// Tensor names follow the standalone HF Mistral convention rooted at `model.`
// (`model.embed_tokens.weight`, `model.layers.N.self_attn.q_proj.weight`,
// `model.norm.weight`) with a top-level `lm_head.weight`; pass a `prefix` to
// rebase them (the VLM checkpoint nests the text backbone under
// `language_model.`). GGUF files load through llama.cpp's names.

#include "brolm/hf.h"
#include "brolm/mistral3_config.h"
#include "brotensor/tensor.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brotensor::safetensors { class File; }
namespace brotensor::gguf { class File; }

namespace brolm::mistral3 {

class TextModel {
public:
    explicit TextModel(const Mistral3Config::Text& cfg);
    ~TextModel();

    TextModel(const TextModel&)            = delete;
    TextModel& operator=(const TextModel&) = delete;
    TextModel(TextModel&&) noexcept            = default;
    TextModel& operator=(TextModel&&) noexcept = default;

    // Load all weights from a single safetensors file under `prefix`. Tensor
    // names follow the HF convention; source tensors may be F16, F32, or BF16.
    // An untied checkpoint carries `lm_head.weight`; a tied one omits it and
    // the embedding matrix is reused (Mistral 3.1 is untied). Throws
    // std::runtime_error on a missing name or shape mismatch.
    void load_weights(const brotensor::safetensors::File& f,
                      const std::string& prefix = "");

    // Sharded overload: a tensor is resolved by scanning the shards in order,
    // first match wins (Mistral-Small-3.1 ships several safetensors shards).
    void load_weights(
        const std::vector<const brotensor::safetensors::File*>& shards,
        const std::string& prefix = "");

    // GGUF overloads. Tensor names follow the ggml/llama.cpp convention
    // (`token_embd.weight`, `blk.N.attn_q.weight`, `output.weight`, ...).
    // Quantized weights (Q4_K / Q6_K / Q8_0) keep their on-disk dtype and
    // dispatch through brotensor's fused-dequant matmuls.
    void load_weights(const brotensor::gguf::File& f);
    void load_weights(const std::vector<const brotensor::gguf::File*>& shards);

    // Allocate the per-layer K/V cache for sequences up to `max_seq_len`
    // tokens. Sized once; resets cache_len to 0.
    void allocate_cache(int max_seq_len) { core().allocate_cache(max_seq_len); }

    // Reset the cache length to 0, keeping the allocation.
    void reset_cache() { core().reset_cache(); }

    int cache_len() const { return core().cache_len(); }

    // Append L tokens at absolute positions [cache_len, cache_len + L), run the
    // decoder, and write `logits_out` := (L, vocab_size) at the compute dtype.
    // Advances cache_len by L. Prefill = one call with the whole prompt;
    // decode = a call with L == 1.
    //   ids: host pointer to L int32 token IDs in [0, vocab_size).
    // brotensor::init() must have been called once before any forward.
    void forward(const int32_t* ids, int L, brotensor::Tensor& logits_out) {
        core().forward(ids, L, logits_out);
    }

    // Like forward(), but `logits_out` := (1, vocab_size) — logits for the
    // last appended token only. The KV cache still ingests all L tokens. The
    // generate loop's prefill path: a sampler never reads the L-1
    // intermediate logit rows, and at prompt lengths the skipped lm_head rows
    // dominate the whole forward (vocab >> hidden).
    void forward_last(const int32_t* ids, int L, brotensor::Tensor& logits_out) {
        core().forward_last(ids, L, logits_out);
    }

    // Embedding lookup only: `out` := (L, hidden_size) input embeddings, no KV
    // cache touched. The VL path uses this to build the input stream before
    // overwriting [IMG] rows with projector embeddings.
    void embed_tokens(const int32_t* ids, int L, brotensor::Tensor& out) {
        core().embed_tokens(ids, L, out);
    }

    // Forward from precomputed (L, hidden_size) input embeddings (e.g. text
    // embeddings with image rows spliced in). Appends at [cache_len, +L).
    void forward_embeds(const brotensor::Tensor& embeds, int L,
                        brotensor::Tensor& logits_out) {
        core().forward_embeds(embeds, L, logits_out);
    }

    const Mistral3Config::Text& config() const { return cfg_; }

    // The generic decoder underneath (throws until load_weights).
    brolm::hf::Model& core() const;

private:
    Mistral3Config::Text cfg_;
    std::unique_ptr<brolm::hf::Model> core_;
};

}  // namespace brolm::mistral3
