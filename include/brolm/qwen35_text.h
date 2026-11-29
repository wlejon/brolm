#pragma once

// Qwen3.5 hybrid text decoder — inference-only, KV-cached.
//
// Faithful port of Hugging Face `Qwen3_5TextModel` (the text backbone consumed
// by `Qwen3_5ForConditionalGeneration`). Forward-only. Runs on whichever
// brotensor backend is resolved at runtime — FP32 on CPU, FP16 on GPU.
//
// Hybrid layer schedule. The text backbone alternates two layer types per a
// fixed `layer_types` schedule (for the 0.8B release: [L,L,L,F] x 6):
//
//   * "full_attention" (F) — standard softmax GQA attention with an output
//                            gate (`attn_output_gate=true`). Implemented here.
//
//   * "linear_attention" (L) — Gated DeltaNet (Mamba-2-family) recurrence:
//                              depthwise causal conv1d over the q||k||v stream
//                              + gated delta-rule state update, FP32
//                              end-to-end (the recurrence and conv-update
//                              kernels are FP32-only; the block casts at its
//                              boundaries). Prefill (T > 1) runs the chunked
//                              rule + one bulk conv pass; decode (T == 1)
//                              runs the per-step rule + streaming conv update
//                              against the same persistent state, so the two
//                              paths reproduce one continuous recurrence.
//                              See linear_attn block in qwen35_text.cpp for
//                              the full per-token math.
//
// Full-attention block (one F layer, residual stream `h` of width hidden_size):
//
//   residual = h
//   h = rms_norm(h, input_layernorm.weight, eps)
//     qg = q_proj(h)                                  (L, 2 * n_q * head_dim)
//         per head, qg is laid out [q (head_dim), gate (head_dim)] so we
//         split at load time into Wq (n_q*head_dim, hidden) and Wg of the
//         same shape, then run two batched linears.
//     q    = Wq @ h
//     gate = Wg @ h
//     k    = k_proj(h)                                (L, n_kv * head_dim)
//     v    = v_proj(h)                                (L, n_kv * head_dim)
//     q = per_head_rmsnorm(q, q_norm.weight, head_dim)
//     k = per_head_rmsnorm(k, k_norm.weight, head_dim)
//     q = mrope_partial(q, rotary_dim, t,h,w, sections)   partial M-RoPE
//     k = mrope_partial(k, rotary_dim, t,h,w, sections)
//     kv_cache_append(k, v, cache_len, K_cache, V_cache)   n_kv-width cache
//     attn = flash_attention_decode(q, K_cache, V_cache, cache_len + L, n_q, n_kv)
//     attn = attn * sigmoid(gate)            ← attn_output_gate (PRE-o_proj)
//     attn = o_proj(attn)                           (L, hidden)
//   h = residual + attn
//   residual = h
//   h = rms_norm(h, post_attention_layernorm.weight, eps)
//     h_mlp = down_proj( silu(gate_proj(h)) * up_proj(h) )       SwiGLU
//   h = residual + h_mlp
//
// After all layers: h = rms_norm(h, language_model.norm.weight, eps);
//                   logits = embed_tokens.weight @ h    (tied lm_head).
//
// RoPE convention. Qwen3.5 uses partial multi-axis RoPE: only the first
// `rotary_dim = round(head_dim * partial_rotary_factor) = 64` dims of each
// 256-dim head are rotated; the remaining 192 pass through. Within the rotary
// subrange, HF interleaves three per-axis position streams (t, h, w) per
// `mrope_section = [11, 11, 10]` (in PAIRS — 2 * sum = rotary_dim).
//
// brotensor's `rope_apply_mrope` rotates ADJACENT pairs (interleaved
// convention). HF's `apply_rotary_pos_emb` uses rotate_half. We follow the
// qwen.cpp trick: permute the rotated subrange of q_proj/k_proj rows and of
// q_norm/k_norm at load time so that after projection + QK-norm the head_dim
// already lands in interleaved-pair order in dims [0, rotary_dim). The
// pass-through tail (dims [rotary_dim, head_dim)) is left untouched.

#include "brolm/qwen35_config.h"
#include "brotensor/tensor.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brotensor::safetensors { class File; struct TensorView; }
namespace brotensor::gguf { class File; }
namespace brolm::detail::weights { class Source; }

namespace brolm::qwen35 {

// Per-layer KV-cache slot (full_attention layers).
struct FullAttnKVCache {
    brotensor::Tensor k;   // (max_seq, n_q * head_dim) — KV expanded to q heads
    brotensor::Tensor v;
    int len = 0;
};

// Per-layer recurrent state slot (linear_attention layers).
//
//   recurrent : (num_heads, value_head_dim * key_head_dim) FP32
//               Row h holds S_h in row-major v,k order: state[h,v*d_k+k].
//               brotensor::gated_delta_rule_step reads + overwrites this in place.
//
//   conv_state: (1, qkv_channels * (kernel_dim - 1)) FP32
//               Rolling left-context shift register for the depthwise causal
//               conv1d that runs over the concatenated q||k||v stream
//               (qkv_channels == 3 * num_heads * head_dim). Read + overwritten
//               in place by brotensor::causal_conv1d_update.
//
//   len       : number of tokens absorbed into the state since the last
//               reset — maintained by forward(). truncate_cache() uses it to
//               detect (and reject) genuine rollback of linear-attention
//               state, which is impossible without per-token snapshots.
//
// `initialized` is true once make_cache() has zeroed both buffers. Allocated
// only for linear-attention layer slots; full-attention slots leave it false.
struct LinearAttnState {
    brotensor::Tensor recurrent;
    brotensor::Tensor conv_state;
    int len = 0;
    bool initialized = false;
};

struct LayerCache {
    FullAttnKVCache full;
    LinearAttnState lin;
};

class TextModel {
public:
    explicit TextModel(const Qwen35Config::Text& cfg);
    ~TextModel();
    TextModel(const TextModel&) = delete;
    TextModel& operator=(const TextModel&) = delete;
    TextModel(TextModel&&) noexcept;
    TextModel& operator=(TextModel&&) noexcept;

    // Load weights from one or more safetensors shards. Tensor keys follow the
    // HF convention `model.language_model.<...>`. Pass the matching prefix.
    // For the real checkpoint use the default ("model.language_model."). For
    // a synthetic test fixture rooted at the same path, pass "".
    void load_weights(const brotensor::safetensors::File& f,
                      const std::string& prefix = "model.language_model.");
    void load_weights(
        const std::vector<const brotensor::safetensors::File*>& shards,
        const std::string& prefix = "model.language_model.");

    // Load weights from one or more GGUF file shards.
    void load_weights(const brotensor::gguf::File& f);
    void load_weights(const std::vector<const brotensor::gguf::File*>& shards);

    // Allocate per-layer caches sized for `max_seq` tokens. Full-attn layers
    // get K/V at the compute dtype; linear-attn slots get zero-filled FP32
    // recurrent + conv-state buffers (their size is independent of max_seq).
    std::vector<LayerCache> make_cache(int max_seq) const;

    // Roll the per-layer caches back to `len` tokens — the speculative-decode
    // rollback seam (draft K tokens, inspect, truncate, continue).
    //
    // Full-attention layers truncate their KV length (len must not exceed the
    // current one). Linear-attention layers CANNOT roll back: the Gated
    // DeltaNet recurrent state and conv shift register are lossy running
    // summaries with no per-token history, so any truncation to a length
    // other than the tokens already absorbed (LinearAttnState::len) THROWS
    // std::runtime_error rather than silently decoding from a state that
    // still contains the rolled-back tokens. With the hybrid [L,L,L,F]
    // schedule this means truncate_cache is only usable as a full-stack
    // no-op check until linear-state snapshotting exists.
    void truncate_cache(std::vector<LayerCache>& cache, int len) const;

    // Run the decoder over `token_ids` (length T) at the per-token M-RoPE
    // positions (mrope_t/h/w each length T). For pure-text decoding pass the
    // same value on all three axes (positions 0..T-1, or cache_len..cache_len+T-1
    // for an offset prefill).
    //   cache: per-layer caches built via make_cache(), updated in place.
    //   logits_out: (T, vocab_size), resized; values at the model's compute
    //               dtype.
    void forward(const std::vector<int>& token_ids,
                 const std::vector<int64_t>& mrope_t,
                 const std::vector<int64_t>& mrope_h,
                 const std::vector<int64_t>& mrope_w,
                 std::vector<LayerCache>& cache,
                 brotensor::Tensor& logits_out);

    // Same forward, but starts from already-embedded inputs. `embeds` is a
    // (T, hidden) tensor at the compute dtype (typically produced by
    // `embed_tokens(...)` and then sliced/overwritten by the VLM glue to
    // splice vision-tower outputs into <|image_pad|> positions). The token-id
    // forward(...) above internally calls this after its own embedding lookup,
    // so `forward(ids,...) == forward_embeds(embed_tokens(ids),...)` exactly.
    void forward_embeds(const brotensor::Tensor& embeds,
                        const std::vector<int64_t>& mrope_t,
                        const std::vector<int64_t>& mrope_h,
                        const std::vector<int64_t>& mrope_w,
                        std::vector<LayerCache>& cache,
                        brotensor::Tensor& logits_out);

    // Embed a sequence of token ids via the tied embedding table, returning a
    // freshly-allocated (T, hidden) tensor at the compute dtype. Exposed so
    // the VLM glue can splice vision-tower embeddings into image-pad slots
    // before running forward_embeds.
    brotensor::Tensor embed_tokens(const std::vector<int>& token_ids) const;

    // Read-only handle to the embedding table (vocab, hidden) on device.
    const brotensor::Tensor& embed_table() const { return embed_; }

    const Qwen35Config::Text& config() const { return cfg_; }

    // Multi-device pipeline device placement helpers.
    brotensor::Device stage_device(int stage_idx) const;
    brotensor::Device layer_device(int layer_idx) const;
    brotensor::Device embed_device() const;
    brotensor::Device final_device() const;

private:
    // Per-layer weight bundle for a full_attention layer.
    struct FullAttnLayer {
        brotensor::Tensor Wq;       // (n_q * head_dim, hidden) — rotary-permuted
        brotensor::Tensor Wg;       // (n_q * head_dim, hidden) — gate half
        brotensor::Tensor Wk;       // (n_kv * head_dim, hidden) — rotary-permuted
        brotensor::Tensor Wv;       // (n_kv * head_dim, hidden)
        brotensor::Tensor Wo;       // (hidden, n_q * head_dim)
        brotensor::Tensor q_norm;   // (head_dim,) — rotary-permuted in [0, rotary_dim)
        brotensor::Tensor k_norm;   // (head_dim,)
    };

    // Per-layer weight bundle for a linear_attention layer. Every tensor is
    // uploaded as FP32 regardless of the pipeline compute dtype — the whole
    // linear-attn block runs FP32 (see the loader note in qwen35_text.cpp).
    struct LinearAttnLayer {
        brotensor::Tensor A_log;
        brotensor::Tensor conv1d;
        brotensor::Tensor dt_bias;
        brotensor::Tensor in_proj_a;
        brotensor::Tensor in_proj_b;
        brotensor::Tensor in_proj_qkv;
        brotensor::Tensor in_proj_z;
        brotensor::Tensor in_proj_all;  // (qkv_ch + vdim + 2*lin_h_v, H) fused projection
        brotensor::Tensor norm;
        brotensor::Tensor out_proj;
    };

    struct MLP {
        brotensor::Tensor gate_W;      // (intermediate, hidden)
        brotensor::Tensor up_W;        // (intermediate, hidden)
        brotensor::Tensor gate_up_W;   // (2*intermediate, hidden) fused gate + up
        brotensor::Tensor down_W;      // (hidden, intermediate)
    };

    struct LayerSlot {
        LayerType type;
        brotensor::Tensor in_norm;          // (hidden,)
        brotensor::Tensor post_attn_norm;   // (hidden,)
        FullAttnLayer  full;
        LinearAttnLayer lin;
        MLP mlp;
    };

    void load_weights_impl_(const brolm::detail::weights::Source& src);

    // Run the MLP sub-layer in place on h_.
    void mlp_block_(const MLP& mlp, int L);

    // Per-forward M-RoPE setup: upload the three position streams once and
    // make sure the cached per-axis cos/sin tables (members below) cover the
    // call's peak position. Tables only depend on the model's rope geometry,
    // so they are built to a bucketed capacity and reused across forwards —
    // the per-layer / per-token host rebuild they replace dominated decode.
    void prepare_mrope_(const std::vector<int32_t>& pos_t,
                        const std::vector<int32_t>& pos_h,
                        const std::vector<int32_t>& pos_w, int L);

    // Apply partial M-RoPE in place on `qk` viewed as (L, num_heads *
    // head_dim), using the tables + position streams prepare_mrope_ staged.
    // Only dims [0, rotary_dim) per head are rotated; pass-through dims are
    // untouched.
    struct DecodeGraph;
    // With a decode graph the positions are its staged (1, 1) rows and the
    // tables are not regrown (the graph sized them at setup).
    void apply_partial_mrope_(brotensor::Tensor& qk, int num_heads, int L, DecodeGraph* g = nullptr);

    // The per-device M-RoPE tables grown to cover max_pos (bucketed); returns
    // the index of the device's entry in mrope_states_.
    int ensure_mrope_tables_(brotensor::Device dev, int max_pos);

    // The layer stack + final norm + LM head over h_ (L rows already in it).
    // With a decode graph, the three ops that take a host scalar read device
    // state instead (M-RoPE positions, the KV append row, the attention
    // length) and the cache lengths are left to the caller, so the body can
    // be captured once and replayed.
    void run_stack_(int L, std::vector<LayerCache>& cache, DecodeGraph* g, brotensor::Tensor& logits_out);

    // A single-token decode replayed as one CUDA graph; false when this step
    // must run eagerly (not CUDA, a pipeline, profiling, positions past the
    // tables, mismatched full-attention lengths).
    bool try_graph_step_(const brotensor::Tensor& embeds, int32_t pos_t, int32_t pos_h, int32_t pos_w,
                         std::vector<LayerCache>& cache, brotensor::Tensor& logits_out);
    std::unique_ptr<DecodeGraph> graph_;

    Qwen35Config::Text cfg_;
    int rotary_dim_ = 0;
    int d_t_ = 0, d_h_ = 0, d_w_ = 0;     // mrope_section in PAIRS

    // Weights.
    brotensor::Tensor embed_;       // (vocab, hidden)
    brotensor::Tensor final_norm_;  // (hidden,)
    brotensor::Tensor lm_head_;     // (vocab, hidden) on final_device()
    std::vector<LayerSlot> layers_;

    // Per-call scratch buffers, kept alive across forwards to avoid realloc.
    brotensor::Tensor ids_dev_;     // (L,1) INT32
    brotensor::Tensor h_;           // (L, hidden) residual stream
    brotensor::Tensor norm_;        // (L, hidden) post-RMSNorm
    brotensor::Tensor q_, k_, v_;   // projected q/k/v
    brotensor::Tensor gate_;        // attn output gate, (L, n_q*head_dim)
    brotensor::Tensor qn_, kn_;     // QK-normed q/k
    brotensor::Tensor q_rot_, k_rot_;     // rotary subrange (L, n_q*rotary_dim) / (L, n_kv*rotary_dim)
    brotensor::Tensor attn_;
    brotensor::Tensor gate_sig_;    // sigmoid(gate)
    brotensor::Tensor proj_;        // o_proj / down_proj output
    brotensor::Tensor mlp_gate_, mlp_up_;   // mlp_gate_ becomes the SwiGLU
                                            // activation in place
    brotensor::Tensor mlp_gate_up_; // fused gate+up GEMV output (L, 2*intermediate)

    // M-RoPE state staged by prepare_mrope_: per-axis cos/sin tables cached
    // per device to `tbl_max_pos` (inclusive), and the call's device-resident
    // int32 position streams.
    struct MRopeDeviceState {
        brotensor::Device device;
        brotensor::Tensor cos_t, sin_t;
        brotensor::Tensor cos_h, sin_h;
        brotensor::Tensor cos_w, sin_w;
        int tbl_max_pos = -1;
        brotensor::Tensor pos_t_dev, pos_h_dev, pos_w_dev;
    };
    std::vector<MRopeDeviceState> mrope_states_;
    std::vector<int32_t> pos_t_host_, pos_h_host_, pos_w_host_;
    int mrope_max_pos_ = 0;
    // The device the scratch below lives on; a layer on another device drops it.
    brotensor::Device scratch_dev_ = brotensor::Device::CPU;

    // Linear-attention scratch (see qwen35_text.cpp linear_attn_block_).
    brotensor::Tensor lin_in_all_;     // (T, qkv_ch + vdim + 2*lin_h_v) fused input GEMV
    brotensor::Tensor lin_qkv_;        // (T, 3*num_heads*head_dim)
    brotensor::Tensor lin_qkv_ncl_;    // (1, C*T) NCL transpose for prefill conv
    brotensor::Tensor lin_conv_ncl_;   // (1, C*T) NCL conv output (prefill)
    brotensor::Tensor lin_qkv_conv_;   // (T, 3*num_heads*head_dim) after conv + silu
    brotensor::Tensor lin_q_, lin_k_, lin_v_;   // (T, num_heads*head_dim) each
    brotensor::Tensor lin_a_raw_;      // (T, num_heads) FP32
    brotensor::Tensor lin_beta_;       // (T, num_heads) FP32
    brotensor::Tensor lin_z_;          // (T, num_heads*value_head_dim)
    brotensor::Tensor lin_z_fp32_;     // FP32 cast of lin_z_
    brotensor::Tensor lin_zsilu_;      // silu(z)
    brotensor::Tensor lin_O_;          // (T, num_heads*value_head_dim) recurrence out
    brotensor::Tensor lin_O_norm_;     // per-head RMSNormed O
    brotensor::Tensor lin_O_cast_;     // FP16 cast of lin_O_norm_ for quantized out_proj
    brotensor::Tensor lin_log_A_;      // (num_heads, 1) FP32 — cached per layer view
    brotensor::Tensor lin_x_fp32_;     // FP32 cast of norm_ for the linear-attn block
    brotensor::Tensor lin_proj_cast_;  // compute-dtype cast of out_proj output
    brotensor::Tensor lin_q_exp_, lin_k_exp_; // GQA expanded q/k if num_key_heads < num_value_heads
    brotensor::Tensor lin_qkv_fp32_;   // FP32 cast of lin_qkv_
};

}  // namespace brolm::qwen35
