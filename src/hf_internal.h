#pragma once

// brolm::hf internals shared by the reader's translation units: the
// checkpoint's tensors (hf_checkpoint.cpp), the layout and architecture read
// from them (hf_arch.cpp), the weights (hf_build.cpp) and the forward
// (hf_forward.cpp). Not installed.

#include "brolm/hf.h"
#include "brolm/hf_draft.h"

#include "brolm/detail/compute.h"
#include "brolm/detail/device.h"

#include "brotensor/cuda_graph.h"
#include "brotensor/gguf.h"
#include "brotensor/json.h"
#include "brotensor/ops.h"
#include "brotensor/ops/fused.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brolm::hf {

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace gg = brotensor::gguf;
namespace json = brotensor::json;
namespace fs = std::filesystem;

namespace impl {

[[noreturn]] inline void fail(const std::string& msg) { throw std::runtime_error("brolm::hf: " + msg); }

inline bool ends_with(std::string_view s, std::string_view t) {
    return s.size() >= t.size() && s.substr(s.size() - t.size()) == t;
}
inline bool starts_with(std::string_view s, std::string_view t) {
    return s.size() >= t.size() && s.substr(0, t.size()) == t;
}

// ─── config.json ───────────────────────────────────────────────────────────

// config.json, with the text tower's config standing in when the numbers live
// under text_config (Gemma 3, the VL wrappers).
struct HfConfig {
    json::Value root;
    const json::Value* text = nullptr;

    const json::Value* get(std::initializer_list<const char*> keys) const {
        for (const char* k : keys) {
            if (text) {
                if (const json::Value* v = text->find(k); v && !v->is_null()) return v;
            }
            if (const json::Value* v = root.find(k); v && !v->is_null()) return v;
        }
        return nullptr;
    }
    double num(std::initializer_list<const char*> keys, double def) const {
        const json::Value* v = get(keys);
        return v && v->is_number() ? v->as_number() : def;
    }
    int integer(std::initializer_list<const char*> keys, int def) const {
        return static_cast<int>(num(keys, def));
    }
    std::string str(std::initializer_list<const char*> keys, const std::string& def = "") const {
        const json::Value* v = get(keys);
        return v && v->is_string() ? v->as_string() : def;
    }
    bool flag(std::initializer_list<const char*> keys, bool def) const {
        const json::Value* v = get(keys);
        return v && v->is_bool() ? v->as_bool() : def;
    }
};

HfConfig parse_config(const std::string& text);
std::string read_file(const fs::path& p);

// ─── the checkpoint's tensors ──────────────────────────────────────────────

// One tensor, from a safetensors file or a GGUF file, under its Hugging Face
// name. `shape` is outermost-first either way.
struct Entry {
    const st::TensorView* sv = nullptr;
    const gg::TensorInfo* gv = nullptr;
    std::vector<int64_t> shape;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    bool quant() const { return gv && bt::dtype_is_quant(gv->dtype); }
    const std::string& name() const { return sv ? sv->name : gv->name; }
};

struct Tensors {
    std::vector<st::File> st_owned;
    std::vector<gg::File> gg_owned;
    std::unordered_map<std::string, Entry> by_name;
    std::string gguf_arch;                       // set: a GGUF checkpoint
    const gg::TensorInfo* rope_freqs = nullptr;  // GGUF: per-frequency divisors (llama 3)

    const Entry* find(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : &it->second;
    }
};

void add_safetensors(Tensors& t, const st::File& f, const std::string& prefix, const std::vector<std::string>& skip);
// TF-era checkpoints (the original BERTs) name a LayerNorm's gain and shift
// gamma / beta.
void alias_gamma_beta(Tensors& t);
void add_gguf(Tensors& t, const gg::File& f);
std::string gguf_arch_of(const gg::File& f);
// The config.json a GGUF file's metadata stands for, under the usual HF keys.
std::string gguf_config(const gg::File& f, const std::string& arch);
// The .gguf files of one model: `p` and, when its name says it is shard i of
// n ("-00001-of-00003.gguf"), its sibling shards.
std::vector<fs::path> gguf_shards(const fs::path& p);

// ─── the layer layout ──────────────────────────────────────────────────────

// Every role a tensor inside a layer can play.
enum Role {
    R_ATTN_NORM, R_Q, R_K, R_V, R_QKV, R_O, R_Q_NORM, R_K_NORM,
    R_POST_ATTN, R_PRE_FF, R_POST_FF, R_MLP_NORM,
    R_ATTN_RES_NORM, R_MLP_RES_NORM,
    R_GATE, R_UP, R_GATE_UP, R_DOWN, R_FC1, R_FC2,
    R_X_NORM, R_XQ, R_XK, R_XV, R_XO,
    R_COUNT
};

struct Layout {
    std::string layer_prefix;  // "model.layers."
    std::string base;          // what precedes the layer container ("model.", "bert.encoder." ...)
    int layers = 0;
    std::string suffix[R_COUNT];  // the name each role has in this checkpoint ("" = absent)
    bool has_bias[R_COUNT] = {};
};

// The run "<prefix><N>.<rest>" most tensors share is the layer stack; of a
// checkpoint with an encoder and a decoder stack, the one `stack` names.
Layout read_layout(const Tensors& t, const std::string& stack);

// The model-level (non-layer) tensors: the first of `names` present under
// the checkpoint's base, the root, or the usual wrappers.
std::string find_root(const Tensors& t, const Layout& L, std::initializer_list<const char*> names);

// roots: [embedding, learned positions, final norm, embedding norm].
Arch read_arch(const HfConfig& cfg, const Tensors& t, const Layout& L, std::string roots[4], const LoadOptions& opts);

// ─── rope ──────────────────────────────────────────────────────────────────

// The source row of each destination row for HF's rotate_half -> brotensor's
// interleaved pairs, over num_heads * head_dim rows.
std::vector<int32_t> rope_rows(int num_heads, int head_dim);
// Rows r0 + order[i] (or r0 + i without an order) for i in [0, n).
std::vector<int32_t> rows_of(int r0, int n, const std::vector<int32_t>* order = nullptr);
std::vector<float> inv_freqs(const Arch& a, const HfConfig& cfg);

// ─── weights ───────────────────────────────────────────────────────────────

struct Norm {
    bt::Tensor gamma, beta;  // beta empty for RMS
    bool present() const { return gamma.size() > 0; }
};

struct Lin {
    bt::Tensor W, b;
    const bt::Tensor* bias() const { return b.size() > 0 ? &b : nullptr; }
};

struct LayerW {
    Norm attn_in, attn_out, attn_res, mlp_in, mlp_out, mlp_res;
    Lin q, k, v, o;
    Norm q_norm, k_norm;
    Lin gate, up, down, fc1, fc2;
    Norm x_in;           // cross-attention: its input norm and projections
    Lin xq, xk, xv, xo;
    int window = 0;
};

bt::Tensor gather(const bt::Tensor& m, const std::vector<int32_t>& order);
// Rows [r0, r0 + n) of a row-major matrix as their own tensor.
bt::Tensor row_slice(const bt::Tensor& m, int r0, int n);
bt::Tensor idx_tensor(const int32_t* ids, int n, bt::Device dev);
// Rows [r0, r0 + n) of `t`, viewed in place.
bt::Tensor row_view(const bt::Tensor& t, int r0, int n);

// Reads the checkpoint's tensors onto the device.
class Loader {
public:
    Loader(const Tensors& t, bt::Dtype dt, bool transposed) : t_(t), dt_(dt), transposed_(transposed) {}

    const Entry& view(const std::string& n) const;
    // A (rows, cols) matrix. Dense tensors land at the compute dtype; a
    // quantized one keeps its dtype when `keep_quant` (a matmul weight) and is
    // dequantized otherwise. Conv1D checkpoints (GPT-2) store linears as
    // (in, out): `transpose` flips them on the host.
    bt::Tensor mat(const std::string& n, int rows, int cols, bool transpose = false, bool keep_quant = false) const;
    // Rows `sel` of the (rows, cols) matrix `n`, in that order: a slice of a
    // fused projection, RoPE's row permutation, or both.
    bt::Tensor mat_rows(const std::string& n, int rows, int cols, const std::vector<int32_t>& sel,
                        bool transpose = false, bool keep_quant = false) const;
    // A vector (gain / bias) as (n, 1), optionally + `add` (Gemma's 1 + w).
    bt::Tensor vec(const std::string& n, int len, float add = 0.0f) const;
    static std::vector<float> host_f32(const Entry& e);

private:
    bt::Tensor dequant(const bt::Tensor& raw, const std::string& n) const;

    const Tensors& t_;
    bt::Dtype dt_;
    bool transposed_;
};

}  // namespace impl

// The hybrid stack (hf_hybrid.h) and its per-sequence state.
struct Hybrid;
struct HyState;

// ─── a sequence's state ────────────────────────────────────────────────────

// The buffers a forward computes in. A captured step owns its own (its graph
// holds their addresses), apart from the prefill's, which grow with L.
struct Scratch {
    bt::Tensor ids_dev, pos_idx, h, x, q, k, v, qn, kn, attn, head, proj, gate, up, tmp, logits;
    bt::Tensor cos_step, sin_step;
};

struct GraphStep {
    int cap = 0, rows = 1;
    bool captured = false;
    bt::CudaGraph graph;
    bt::Tensor stage;           // idx_tok .. d_len view it
    bt::Tensor idx_tok, idx_row, idx_pos, d_len, mask, ones;
    bool use_len = true;
    int mask_len = -1;
    Scratch w;
};

// A sequence's (or `beams` hypotheses') KV cache, scratch and captured steps.
struct State::Impl {
    // One buffer of every layer's K and V; K[i] / V[i] view its rows as
    // (beams * max_seq, n_kv * head_dim), hypothesis b's rows from b * max_seq.
    bt::Tensor kv, moved;
    std::vector<bt::Tensor> K, V;
    int max_seq = 0, cache_len = 0, beams = 1;
    std::vector<bt::Tensor> XK, XV;  // cross-attention memory, per layer (M, n_kv * head_dim)
    int mem_len = 0;
    const void* mem_ptr = nullptr;
    std::vector<std::unique_ptr<GraphStep>> graphs;  // the captured step of n rows, at [n - 1]
    GraphStep* graph = nullptr;                       // the one a step runs
    Scratch main;                                     // the prefill / encode buffers
    std::shared_ptr<HyState> hy;                      // a hybrid model's state instead
};

// ─── the model ─────────────────────────────────────────────────────────────

struct Sight;
struct Reading;

struct Model::Impl {
    using S = State::Impl;
    using Norm = impl::Norm;
    using Lin = impl::Lin;

    Arch a;
    bt::Dtype dt = bt::Dtype::FP32;
    bt::Device dev;

    bt::Tensor embed, pos_embed, type_row, lm_head, logits_bias;
    Norm embed_norm, final_norm;
    std::vector<impl::LayerW> layers;
    std::shared_ptr<Hybrid> hy;  // a hybrid stack runs instead of `layers`
    std::shared_ptr<DraftModel> draft;
    int draft_k = 4;
    bool capture_hyper_streams = false;
    SpecStats last_spec_stats;
    std::shared_ptr<Sight> sight;      // the vision tower, if there is one (hf_prompt.cpp)
    std::shared_ptr<Reading> reading;  // what the model's own cache was read from (hf_prompt.cpp)
    float q_scale = 1.0f;  // a query scale left to run time (its weights are quantized)

    // rope tables over positions [0, rope_cap): (cap, head_dim / 2) FP32.
    // They grow under the lock; replaced tables stay alive, as another
    // State's forward may be reading them.
    std::vector<float> inv_freq;
    bt::Tensor cos_all, sin_all;
    std::vector<bt::Tensor> old_tables;
    int rope_cap = 0;
    std::mutex rope_mu;

    // How each forward finds positions and writes / reads the KV cache.
    enum class Mode { Prefill, Step, Encode };

    void ensure_rope(int n);
    void norm(const bt::Tensor& X, const Norm& n, bt::Tensor& Y) const;
    void headnorm(const bt::Tensor& X, int heads, const Norm& n, bt::Tensor& Y) const;
    void act(bt::Tensor& t) const;
    static void lin(const Lin& l, const bt::Tensor& X, bt::Tensor& Y) {
        brolm::detail::linear_batched(l.W, l.bias(), X, Y);
    }

    // w.h holds the L embedded rows. Runs the stack; afterwards w.x holds
    // the final hidden states (normed when the model has a final norm). In
    // Step mode the L rows are hypotheses 0..L-1, one token each.
    void stack(S& s, Scratch& w, int L, Mode mode);
    // w.h holds L raw embedding rows: scale them and add positions / token
    // types / the embedding norm, positions from `pos0` (Step mode reads the
    // one position its rows share from the graph's idx_pos).
    void embed_finish(S& s, Scratch& w, int L, Mode mode, int pos0) const;
    void embed_rows(S& s, const int32_t* ids, int L, Mode mode, int pos0) const;
    void head(Scratch& w, bool last_only, bt::Tensor& out) const;

    void check_memory(const S& s) const {
        if (a.cross_attn && s.mem_len == 0) impl::fail("forward: a cross-attending decoder needs set_memory first");
    }
    bool has_table() const { return a.pos == PosKind::Learned || a.pos == PosKind::Sinusoidal; }
    void check_room(const S& s, int L) const {
        if (!a.causal) impl::fail("forward: an encoder has no cache (use encode)");
        if (L <= 0) impl::fail("forward: L must be positive");
        if (s.cache_len + L > s.max_seq) impl::fail("forward: the cache is full (allocate_cache / make_state larger)");
        if (has_table() && s.cache_len + L > a.max_positions) impl::fail("forward: past the model's positions");
    }

    // A prefill over the L rows in s.main.h (already embedded): the stack,
    // then the logits and the hidden states the caller asked for.
    void prefill(S& s, int L, bool last_only, bt::Tensor& logits_out, bt::Tensor* hidden);
    // One token for each of n hypotheses, captured where the device can.
    void step(S& s, const int32_t* tokens, int n, bt::Tensor& out);

    void build(const impl::HfConfig& cfg, const impl::Tensors& t, const LoadOptions& opts, Config& out_cfg);
};

// Loads a hybrid checkpoint's vision tower, if its shards hold one.
void load_sight(Model::Impl& I, const impl::HfConfig& cfg, const std::vector<const st::File*>& shards);

}  // namespace brolm::hf
