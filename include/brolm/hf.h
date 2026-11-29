#pragma once

// brolm::hf — run a Hugging Face transformer checkpoint with no model-specific
// code: a directory holding config.json and *.safetensors.
//
// The architecture is read from the checkpoint itself. The layer stack is
// found from the tensor names (the `<prefix>.<N>.` run every layer shares),
// each tensor's role from its suffix within the layer (q_proj / query /
// q, fused qkv_proj / query_key_value, gate_up_proj, fc1 / intermediate.dense,
// ...), the norm kind from the norms' tensors (a bias makes it LayerNorm),
// the norm placement from which norms a layer carries (pre-norm, Gemma-2's
// sandwich, BERT's post-norm), and the numbers from config.json under any of
// their usual spellings. Model-family facts no tensor shows (Gemma's 1 + w
// norm gain and sqrt(hidden) embedding scale, RoBERTa's position offset) come
// from config.json's model_type.
//
// What runs: causal decoders (LLaMA, Mistral, Qwen2/3, Gemma 1/2, Phi-3,
// OLMo, Granite and their kin) with a KV cache, generation through
// brolm::detail::generate and a CUDA-graph decode step; bidirectional
// encoders (BERT, RoBERTa, XLM-R, ELECTRA, and any of the decoders run
// bidirectionally, as LLM2Vec does). Everything runs on brotensor's fused
// ops at the compute dtype (FP16 on a GPU): flash attention with GQA,
// soft-capping and sliding windows, fused residual + RMSNorm, the 16-bit
// GEMV / tensor-core GEMM linears. A checkpoint the reader cannot place
// (an unknown tensor role, partial rotary, an unsupported rope_scaling) is
// refused at load with what it could not place.

//
// GGUF checkpoints run the same way: the config comes from the file's
// metadata (`<arch>.embedding_length`, ...), llama.cpp's tensor names
// (`blk.N.attn_q`, `ffn_norm`, ...) map back to the Hugging Face ones, and
// quantized weights (Q4_K / Q6_K / Q8_0) keep their on-disk dtype and run
// through the fused-dequant matmuls; tensors whose op has no quantized
// kernel (the embedding lookup, norm gains) are dequantized at load.
//
// brolm's named decoders (qwen::Qwen3Model, mistral3::TextModel,
// gemma::Gemma2Model, llm2vec::Encoder) are this model behind their typed
// configs.

#include "brotensor/tensor.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brotensor::safetensors { class File; }
namespace brotensor::gguf { class File; }

namespace brolm::hf {

enum class NormKind { RMS, Layer };
enum class Placement {
    Pre,        // x + f(norm(x))                       (LLaMA)
    Sandwich,   // x + post_norm(f(norm(x)))            (Gemma 2/3)
    Post,       // norm(x + f(x))                       (BERT)
};
enum class Act { SiLU, GeluTanh, GeluExact, ReLU };
enum class PosKind { Rope, Learned, None };

// What the reader made of a checkpoint. Every field is filled at load.
struct Arch {
    std::string model_type;
    std::string architecture;     // config.json architectures[0], if any
    bool causal = true;           // false: an encoder (bidirectional)

    int vocab_size = 0, hidden = 0, intermediate = 0, layers = 0;
    int n_q = 0, n_kv = 0, head_dim = 0;
    float eps = 1e-6f;

    NormKind norm = NormKind::RMS;
    bool norm_plus_one = false;   // gain is 1 + w (Gemma)
    Placement placement = Placement::Pre;
    bool embed_norm = false;      // a norm right after the embeddings (BERT)
    bool final_norm = true;

    Act act = Act::SiLU;
    bool gated = true;            // act(gate(x)) * up(x), else act(fc1(x))

    PosKind pos = PosKind::Rope;
    float rope_theta = 10000.0f;
    std::string rope_scaling;     // "", "linear", "llama3"
    int max_positions = 0;
    int position_offset = 0;      // learned positions start here (RoBERTa: pad + 1)
    bool token_types = false;     // token_type_embeddings (row 0 added)

    bool qk_norm = false;
    bool attn_bias = false;       // q/k/v biases
    bool out_bias = false;
    bool mlp_bias = false;
    float query_scale = 1.0f;     // extra factor on q (Gemma's query_pre_attn_scalar)
    float attn_softcap = 0.0f;
    float final_softcap = 0.0f;
    int sliding_window = 0;
    std::vector<int> layer_window;  // per layer: 0 = global
    float embed_scale = 1.0f;
    bool tied_lm_head = false;
    bool has_lm_head = false;

    std::string layer_prefix;     // "model.layers." — tensors of layer i: prefix + i + "."

    // A readable account of everything above.
    std::string describe() const;
};

struct LoadOptions {
    // Run a decoder bidirectionally, as an encoder (LLM2Vec).
    bool bidirectional = false;
    // Weights stay at the compute dtype (FP16 on a GPU) by default; BF16
    // keeps checkpoints whose activations overflow FP16 in range.
    bool bf16 = false;
};

class Model {
public:
    // `path` is a directory holding config.json and *.safetensors, a .gguf
    // file, or a directory holding one .gguf model (shards included). Throws
    // std::runtime_error with what could not be placed.
    static std::unique_ptr<Model> load(const std::string& path, const LoadOptions& opts = {});

    // Safetensors shards the caller owns (read during the call only), with
    // config.json's text. Only tensors under `prefix` are seen, with the
    // prefix taken off ("language_model." of a VL checkpoint).
    static std::unique_ptr<Model> load(const std::vector<const brotensor::safetensors::File*>& shards,
                                       const std::string& config_json, const std::string& prefix = "",
                                       const LoadOptions& opts = {});

    // GGUF shards the caller owns; the config is the first shard's metadata.
    static std::unique_ptr<Model> load(const std::vector<const brotensor::gguf::File*>& shards,
                                       const LoadOptions& opts = {});
    ~Model();

    const Arch& arch() const;

    // ── causal decoding (the surface brolm::detail::generate drives) ──
    struct Config { int vocab_size = 0; };
    const Config& config() const { return config_; }
    void allocate_cache(int max_seq_len);
    void reset_cache();
    int cache_len() const;
    // Rolls the cache back to `len` (0 <= len <= cache_len): the next forward
    // appends at `len`, positions restarting there (speculative drafts).
    void truncate_cache(int len);
    // Appends L tokens and writes `logits` := (1, vocab) for the last one.
    void forward_last(const int32_t* ids, int L, brotensor::Tensor& logits);
    // Appends L tokens and writes `logits` := (L, vocab). `hidden`, when
    // given, receives the (L, hidden) final hidden states (the lm_head input).
    void forward(const int32_t* ids, int L, brotensor::Tensor& logits, brotensor::Tensor* hidden = nullptr);
    // The raw embedding rows of `ids` (no embedding scale, no positions):
    // `out` := (L, hidden). forward(ids) == forward_embeds(embed_tokens(ids)),
    // so a caller can splice other rows (image tokens) in between.
    void embed_tokens(const int32_t* ids, int L, brotensor::Tensor& out);
    void forward_embeds(const brotensor::Tensor& embeds, int L, brotensor::Tensor& logits,
                        brotensor::Tensor* hidden = nullptr);

    // ── encoding ──
    // `hidden` := (L, hidden) final hidden states (after the final norm when
    // the model has one), attending bidirectionally; no cache is touched.
    void encode(const int32_t* ids, int L, brotensor::Tensor& hidden);

    std::atomic<bool> busy{false};

private:
    Model();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Config config_;
};

}  // namespace brolm::hf
