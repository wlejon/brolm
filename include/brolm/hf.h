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
// Encoder-decoder checkpoints (M2M100 / NLLB) hold two layer stacks; each
// loads as its own Model (LoadOptions::stack): the encoder runs encode(), the
// decoder's cross-attention reads the encoder rows given to its State
// (set_memory), and a State can hold several hypotheses for beam search.
//
// brolm's named decoders (qwen::Qwen3Model, mistral3::TextModel,
// gemma::Gemma2Model, llm2vec::Encoder, nllb::Translator) are this model
// behind their typed configs.

#include "brotensor/tensor.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brotensor::safetensors { class File; }
namespace brotensor::gguf { class File; }

namespace brolm::hf {

class DraftModel;
struct SpecStats;

enum class NormKind { RMS, Layer };
enum class Placement {
    Pre,        // x + f(norm(x))                       (LLaMA)
    Sandwich,   // x + post_norm(f(norm(x)))            (Gemma 2/3)
    Post,       // norm(x + f(x))                       (BERT)
};
enum class Act { SiLU, GeluTanh, GeluExact, ReLU };
enum class PosKind { Rope, Learned, Sinusoidal, None };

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

    bool cross_attn = false;      // attends an encoder's rows (State's memory)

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
    // Tensors under these prefixes (after the load prefix comes off) are not
    // the model's: another tower sharing the checkpoint ("audio_tower.").
    std::vector<std::string> skip_prefixes;
    // Of an encoder-decoder checkpoint: "encoder" or "decoder" (the default).
    std::string stack;
    // Optional EAGLE-PLE speculative draft checkpoint directory & draft horizon K.
    std::string draft_path;
    int draft_k = 4;
    // Quantize large hybrid trunk projections (and lm_head when enabled) to Q4_K
    // instead of Q8_0 to cut per-token DRAM bandwidth on unified-memory GPUs.
    bool q4_trunk = false;
    // Load the vision tower of a hybrid checkpoint directory that holds one.
    bool vision = true;
};

class Model;
struct DraftState;

// A picture as the vision tower sees it: h x w merged patches, a row
// (hidden, FP32) each, row-major.
struct Picture {
    int h = 0, w = 0;
    uint64_t key = 0;  // of its pixels
    std::vector<float> rows;
};

// What a decode starts from (Model::make_prompt).
struct Prompt {
    std::vector<int32_t> ids;  // a picture's placeholder stands once per row
    std::vector<std::shared_ptr<const Picture>> pictures;
    std::vector<int> at;       // the first row of each
    // The first `keep` ids begin later prompts too, which then read on from
    // there. 0: none do.
    int keep = 0;
};

// One sequence's running state: its KV cache, the scratch its forwards use
// and its captured decode step. A Model's weights are read-only, so any
// number of States (streams, sessions) run on one Model; one State is used
// by one thread at a time.
class State {
public:
    ~State();
    State(State&&) noexcept;
    State& operator=(State&&) noexcept;
    int len() const;       // tokens cached (per hypothesis)
    int capacity() const;  // tokens it can hold (per hypothesis)
    int beams() const;     // hypotheses it holds

private:
    friend class Model;
    State();
    struct Impl;
    std::unique_ptr<Impl> impl_;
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

    // ── explicit states ──
    // `beams` hypotheses of up to max_seq_len tokens each. forward /
    // forward_last / forward_embeds run on hypothesis 0 (the shared prefix);
    // reorder and step_beams run them all.
    State make_state(int max_seq_len, int beams = 1) const;
    // Hypothesis b continues hypothesis parent[b]'s cache (b < parent.size()).
    void reorder(State& s, const std::vector<int>& parent) const;
    // Appends tokens[b] to hypothesis b for b < n, all at one position:
    // `logits` := (n, vocab). On CUDA a captured graph per n.
    void step_beams(State& s, const int32_t* tokens, int n, brotensor::Tensor& logits) const;
    // A cross-attending decoder: the encoder's final rows (M, hidden) its
    // cross-attention reads, for every hypothesis of `s`.
    void set_memory(State& s, const brotensor::Tensor& memory) const;
    // Rolls `s` back to `len` tokens (0 <= len <= s.len()).
    void truncate(State& s, int len) const;
    void forward_last(State& s, const int32_t* ids, int L, brotensor::Tensor& logits,
                      brotensor::Tensor* hidden = nullptr) const;
    void forward(State& s, const int32_t* ids, int L, brotensor::Tensor& logits,
                 brotensor::Tensor* hidden = nullptr) const;
    // `last_only`: `logits` := (1, vocab) for the last row (a prefill).
    void forward_embeds(State& s, const brotensor::Tensor& embeds, int L, brotensor::Tensor& logits,
                        brotensor::Tensor* hidden = nullptr, bool last_only = false) const;
    void encode(State& s, const int32_t* ids, int L, brotensor::Tensor& hidden) const;

    // ── the model's own state (one sequence at a time) ──
    // ── causal decoding (the surface brolm::detail::generate drives) ──
    struct Config { int vocab_size = 0; };
    const Config& config() const { return config_; }
    void allocate_cache(int max_seq_len);
    void reset_cache();
    int cache_len() const;
    // Rolls the cache back to `len` (0 <= len <= cache_len): the next forward
    // appends at `len`, positions restarting there (speculative drafts).
    void truncate_cache(int len);

    // ── prompts and pictures ──
    // Whether the checkpoint's vision tower was loaded (a Qwen4 hybrid's).
    bool has_vision() const;
    // A picture of 3 x H x W floats in [0, 1], scaled down to at most
    // `max_pixels`; with `next`, two frames of a video, one after the other.
    std::shared_ptr<const Picture> see(const float* chw, int H, int W, int max_pixels, const float* next = nullptr);
    // `ids` holds one image or video placeholder token for each picture, in
    // order; `keep` counts ids as given.
    Prompt make_prompt(const std::vector<int32_t>& ids, std::vector<std::shared_ptr<const Picture>> pictures = {},
                       int keep = 0) const;
    // Makes the cache hold the prompt, with room for `capacity` tokens (more
    // when it has a start to keep, so that longer ones find room too), and
    // writes `logits` := (1, vocab) for its last one. Goes back to the longest
    // start kept from the prompts before that begins this one, and returns
    // that length: only what follows was read. `last_hidden` also takes the
    // drafter (draft_state()) through the prompt, and receives the last
    // token's hidden row.
    int read_prompt(const Prompt& p, int capacity, brotensor::Tensor& logits,
                    brotensor::Tensor* last_hidden = nullptr);
    DraftState& draft_state();

    // Appends L tokens and writes `logits` := (1, vocab) for the last one.
    // `hidden`, when given, receives all (L, hidden) final hidden states.
    void forward_last(const int32_t* ids, int L, brotensor::Tensor& logits,
                      brotensor::Tensor* hidden = nullptr);
    // Appends L tokens and writes `logits` := (L, vocab). `hidden`, when
    // given, receives the (L, hidden) final hidden states (the lm_head input).
    void forward(const int32_t* ids, int L, brotensor::Tensor& logits, brotensor::Tensor* hidden = nullptr);
    // The raw embedding rows of `ids` (no embedding scale, no positions):
    // `out` := (L, hidden). forward(ids) == forward_embeds(embed_tokens(ids)),
    // so a caller can splice other rows (image tokens) in between.
    void embed_tokens(const int32_t* ids, int L, brotensor::Tensor& out) const;
    // Device-resident token embedding lookup supporting both dense and hybrid
    // (host-mmap'd) checkpoints, converted to `out_dt` (FP16 / BF16 / FP32).
    void lookup_token_embeds(const int32_t* host_ids, int L, brotensor::Dtype out_dt,
                             brotensor::Tensor& out) const;
    // Fast host-side FP32 copy for host-mmap'd embedding tables (returns false
    // if embeddings live on device, so caller can fall back to lookup_token_embeds).
    bool copy_token_embeds_f32(const int32_t* host_ids, int L, float* out_f32) const;
    // Gathers `V_short` rows of `lm_head` (at `host_shortlist_ids`) into `out`
    // at `out_dt` (FP32 / FP16 / BF16 / Q4_K / Q8_0), for speculative drafters.
    void slice_lm_head(const int32_t* host_shortlist_ids, int V_short, brotensor::Dtype out_dt,
                       brotensor::Tensor& out) const;
    brotensor::Device device() const;
    brotensor::Dtype compute_dtype() const;

    // ── speculative drafting (optional EAGLE-PLE / Qwen4-MTP micro-drafter) ──
    void load_draft(const std::string& dir, int draft_k = 4);
    bool has_draft() const;
    int draft_k() const;
    void set_draft_k(int k);
    const DraftModel* draft_model() const;
    SpecStats last_spec_stats() const;
    void set_last_spec_stats(const SpecStats& s);
    // When true on a hybrid model, forward(..., &hidden) and forward_last(..., &hidden)
    // output the pre-mixer multi-stream residual (L, S * H) FP32 instead of (L, H).
    void set_capture_hyper_streams(bool v);
    bool capture_hyper_streams() const;
    void forward_embeds(const brotensor::Tensor& embeds, int L, brotensor::Tensor& logits,
                        brotensor::Tensor* hidden = nullptr);

    // ── encoding ──
    // `hidden` := (L, hidden) final hidden states (after the final norm when
    // the model has one), attending bidirectionally; no cache is touched.
    void encode(const int32_t* ids, int L, brotensor::Tensor& hidden);

    std::atomic<bool> busy{false};

    struct Impl;

private:
    friend struct Hybrid* hybrid_of(Model& m);
    Model();
    State& own();
    // The cache no longer holds the last prompt past `len`.
    void forget_prompt(int len);
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<State> own_;
    Config config_;
};

}  // namespace brolm::hf
