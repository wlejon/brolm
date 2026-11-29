#pragma once

// Gemma-2 decoder transformer — inference-only, KV-cached.
//
// Hugging Face `Gemma2ForCausalLM`: the pre-norm GQA / RoPE causal decoder
// with Gemma's deltas (the sqrt(hidden) embedding scale, (1 + w) RMSNorm
// gains, sandwich norms around both sublayers, alternating sliding-window /
// global attention with tanh logit soft-capping, gelu-tanh GeGLU, a soft-cap
// on the final logits). Runs on whichever backend brotensor resolves at
// runtime — FP32 on CPU, FP16 on a GPU.
//
// The typed face of brolm::hf::Model (the generic decoder, see hf.h), which
// reads all of the above from the checkpoint: this class owns the
// Gemma2Config; the layers, KV cache, CUDA-graph decode step and weight load
// are the generic model's.

#include "brolm/gemma2_config.h"
#include "brolm/hf.h"
#include "brotensor/tensor.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brotensor::safetensors { class File; }
namespace brotensor::gguf { class File; }

namespace brolm::gemma {

class Gemma2Model {
public:
    explicit Gemma2Model(const Gemma2Config& cfg);
    ~Gemma2Model();

    // Non-copyable; movable.
    Gemma2Model(const Gemma2Model&)            = delete;
    Gemma2Model& operator=(const Gemma2Model&) = delete;
    Gemma2Model(Gemma2Model&&) noexcept;
    Gemma2Model& operator=(Gemma2Model&&) noexcept;

    // Load all weights from a single safetensors file under `prefix`. Tensor
    // names follow the HF convention (`model.embed_tokens.weight`,
    // `model.layers.N.self_attn.{q,k,v,o}_proj.weight`, the four
    // layernorms, `model.layers.N.mlp.{gate,up,down}_proj.weight`,
    // `model.norm.weight`). Source tensors may be F16/F32/BF16. Without
    // `lm_head.weight` the embedding matrix is the head. Throws on a missing
    // name or shape mismatch.
    void load_weights(const brotensor::safetensors::File& f,
                      const std::string& prefix = "");
    void load_weights(
        const std::vector<const brotensor::safetensors::File*>& shards,
        const std::string& prefix = "");

    // GGUF overloads (llama.cpp's names; its converter has already folded the
    // + 1 into every norm gain). Quantized weights (Q4_K / Q6_K / Q8_0) keep
    // their on-disk dtype and dispatch through brotensor's fused-dequant
    // matmuls.
    void load_weights(const brotensor::gguf::File& f);
    void load_weights(const std::vector<const brotensor::gguf::File*>& shards);

    // Allocate the per-layer K/V cache for sequences up to `max_seq_len`
    // tokens. Sized once; resets cache_len to 0.
    void allocate_cache(int max_seq_len) { core().allocate_cache(max_seq_len); }

    // Reset the cache length to 0, keeping the allocation.
    void reset_cache() { core().reset_cache(); }

    // Roll the cache length back to `len` (0 <= len <= cache_len). The next
    // forward appends at [len, len + L); RoPE positions restart from `len`.
    void truncate_cache(int len) { core().truncate_cache(len); }

    int cache_len() const { return core().cache_len(); }

    // Append L tokens at absolute positions [cache_len, cache_len + L), run the
    // decoder, and write `logits_out` := (L, vocab_size) at the compute dtype.
    // Advances cache_len by L. When `hidden_out` is non-null it receives the
    // (L, hidden_size) post-final-norm hidden states.
    void forward(const int32_t* ids, int L, brotensor::Tensor& logits_out,
                 brotensor::Tensor* hidden_out = nullptr) {
        core().forward(ids, L, logits_out, hidden_out);
    }

    // Like forward(), but `logits_out` := (1, vocab_size) — logits for the last
    // appended token only. The KV cache still ingests all L tokens.
    void forward_last(const int32_t* ids, int L, brotensor::Tensor& logits_out) {
        core().forward_last(ids, L, logits_out);
    }

    // Embedding lookup only (NO embedding scale, NO cache touch): write
    // `out` := (L, hidden_size) raw input embeddings for `ids`. The
    // sqrt(hidden_size) scale is applied by forward_embeds, so
    // forward(ids) == forward_embeds(embed_tokens(ids)).
    void embed_tokens(const int32_t* ids, int L, brotensor::Tensor& out) {
        core().embed_tokens(ids, L, out);
    }

    // Like forward(), but starts from (L, hidden_size) input embeddings.
    void forward_embeds(const brotensor::Tensor& embeds, int L,
                        brotensor::Tensor& logits_out,
                        brotensor::Tensor* hidden_out = nullptr) {
        core().forward_embeds(embeds, L, logits_out, hidden_out);
    }

    const Gemma2Config& config() const { return cfg_; }

    // The generic decoder underneath (throws until load_weights).
    brolm::hf::Model& core() const;

private:
    Gemma2Config cfg_;
    std::unique_ptr<brolm::hf::Model> core_;
};

}  // namespace brolm::gemma
