#pragma once

// Qwen3 decoder transformer — inference-only, KV-cached.
//
// Faithful port of Hugging Face `Qwen3ForCausalLM`. Forward-only. Runs on
// whichever backend brotensor resolves at runtime — CPU by default, CUDA when
// available — at that backend's compute dtype (FP32 on CPU, FP16 on a GPU).
//
// The typed face of brolm::hf::Model (the generic decoder, see hf.h): this
// class owns the Qwen3Config and its gguf parsing; the layers, KV cache,
// CUDA-graph decode step and weight load are the generic model's.

#include "brolm/hf.h"
#include "brotensor/tensor.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brotensor::safetensors { class File; struct TensorView; }
namespace brotensor::gguf { class File; }

namespace brolm::qwen {

struct Qwen3Config {
    int   vocab_size            = 151936;
    int   hidden_size           = 1024;
    int   intermediate_size     = 3072;
    int   num_hidden_layers     = 28;
    int   num_attention_heads   = 16;     // query heads
    int   num_key_value_heads   = 8;      // KV heads (GQA)
    int   head_dim              = 128;    // independent of hidden_size/num_heads
    float rms_norm_eps          = 1e-6f;
    float rope_theta            = 1000000.0f;
    bool  tie_word_embeddings   = true;
    int   max_position_embeddings = 40960;

    // Populate a Qwen3Config from the metadata of a Qwen3 .gguf file. Reads
    // the llama.cpp-convention keys (`qwen3.embedding_length`,
    // `qwen3.attention.head_count`, ...) plus the tokenizer vocab length for
    // `vocab_size`. `tie_word_embeddings` is set from whether the file
    // contains an `output.weight` tensor (absent = tied). Throws
    // std::runtime_error on missing required metadata or an architecture
    // mismatch (`general.architecture` != "qwen3").
    static Qwen3Config from_gguf(const brotensor::gguf::File& f);
};

class Qwen3Model {
public:
    explicit Qwen3Model(const Qwen3Config& cfg);
    ~Qwen3Model();

    // Non-copyable; movable.
    Qwen3Model(const Qwen3Model&) = delete;
    Qwen3Model& operator=(const Qwen3Model&) = delete;
    Qwen3Model(Qwen3Model&&) noexcept = default;
    Qwen3Model& operator=(Qwen3Model&&) noexcept = default;

    // Load all weights from a single safetensors file under `prefix`. Tensor
    // names follow the HF convention (`model.embed_tokens.weight`,
    // `model.layers.N.self_attn.q_proj.weight`, ...). Source tensors may be
    // F16, F32, or BF16. Without `lm_head.weight` the embedding matrix is the
    // head. Throws std::runtime_error on a missing name or shape mismatch.
    void load_weights(const brotensor::safetensors::File& f,
                      const std::string& prefix = "");

    // Sharded overload: a tensor is resolved by scanning the shards in order,
    // first match wins.
    void load_weights(
        const std::vector<const brotensor::safetensors::File*>& shards,
        const std::string& prefix = "");

    // GGUF overloads. Tensor names follow the ggml/llama.cpp Qwen3 convention
    // (`token_embd.weight`, `blk.N.attn_q.weight`, ...). Quantized weights
    // (Q4_K / Q6_K / Q8_0) keep their on-disk dtype and dispatch through
    // brotensor's fused-dequant matmuls. Without `output.weight` the
    // embedding matrix is the head.
    void load_weights(const brotensor::gguf::File& f);
    void load_weights(
        const std::vector<const brotensor::gguf::File*>& shards);

    // Allocate the per-layer K/V cache for sequences up to `max_seq_len`
    // tokens. Sized once; resets cache_len to 0.
    void allocate_cache(int max_seq_len) { core().allocate_cache(max_seq_len); }

    // Reset the cache length to 0, keeping the allocation.
    void reset_cache() { core().reset_cache(); }

    // Roll the cache length back to `len` (0 <= len <= cache_len). The next
    // forward appends at [len, len + L), overwriting any rows written past
    // `len`; RoPE positions restart from `len`. This is the speculative-draft
    // rollback seam: draft K tokens, inspect, truncate_cache(len), continue —
    // bit-identical to the never-drafted continuation. Throws if len is out of
    // range.
    void truncate_cache(int len) { core().truncate_cache(len); }

    int cache_len() const { return core().cache_len(); }

    // Append L tokens at absolute positions [cache_len, cache_len + L), run the
    // decoder, and write `logits_out` := (L, vocab_size) at the compute dtype.
    // Advances cache_len by L. Prefill = one call with the whole prompt;
    // decode = a call with L == 1.
    //   ids: host pointer to L int32 token IDs in [0, vocab_size).
    // When `hidden_out` is non-null it receives the (L, hidden_size)
    // post-final-norm hidden states (the lm_head input) — the control readout
    // and any bridge training need the last row alongside the logits.
    // brotensor::init() must have been called once before any forward.
    void forward(const int32_t* ids, int L, brotensor::Tensor& logits_out,
                 brotensor::Tensor* hidden_out = nullptr) {
        core().forward(ids, L, logits_out, hidden_out);
    }

    // Like forward(), but `logits_out` := (1, vocab_size) — logits for the
    // last appended token only. The KV cache still ingests all L tokens. The
    // generate loop's prefill path: a sampler never reads the L-1
    // intermediate logit rows, and at prompt lengths the skipped lm_head rows
    // dominate the whole forward (vocab >> hidden).
    void forward_last(const int32_t* ids, int L, brotensor::Tensor& logits_out) {
        core().forward_last(ids, L, logits_out);
    }

    // Embedding lookup only: write `out` := (L, hidden_size) input embeddings
    // for `ids` at the compute dtype. Does NOT touch the KV cache. Lets a
    // bridge harness splice continuous (non-text) embeddings into the input
    // stream before running forward_embeds — the same seam the VL models use.
    void embed_tokens(const int32_t* ids, int L, brotensor::Tensor& out) {
        core().embed_tokens(ids, L, out);
    }

    // Like forward(), but starts from precomputed input embeddings rather than
    // token ids — `embeds` must be (L, hidden_size) at the compute dtype (e.g.
    // embed_tokens() output with selected rows overwritten by spliced
    // embeddings). forward(ids,...) == forward_embeds(embed_tokens(ids),...).
    void forward_embeds(const brotensor::Tensor& embeds, int L,
                        brotensor::Tensor& logits_out,
                        brotensor::Tensor* hidden_out = nullptr) {
        core().forward_embeds(embeds, L, logits_out, hidden_out);
    }

    const Qwen3Config& config() const { return cfg_; }

    // The generic decoder underneath (throws until load_weights).
    brolm::hf::Model& core() const;

private:
    Qwen3Config cfg_;
    std::unique_ptr<brolm::hf::Model> core_;
};

}  // namespace brolm::qwen
