#pragma once

// brolm::hf's hybrid stack: a decoder whose residual is hyper-connected
// (S streams mixed into each sublayer's input and the output injected back
// into every stream), whose layers alternate Gated DeltaNet linear attention
// with gated full attention, whose MLPs are top-k mixtures of experts with a
// shared expert, and whose chosen layers add hashed n-gram embeddings (PLE).
// Qwen4 (qwen4_moe) is the checkpoint family. Not installed.
//
// The residual streams stay FP32; sublayers run at the compute dtype.
// Expert weights are quantized at load (Q4_K, or Q8_0 where a row is not
// whole 256-blocks), as are the other matmul weights of a checkpoint over
// 8 B parameters (Q8_0). The token and n-gram embedding tables stay in the
// memory-mapped checkpoint; their rows are gathered on the host.

#include "hf_internal.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brolm::hf {

namespace hy {

inline void lin(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y, const bt::Tensor* bias = nullptr) {
    brolm::detail::linear_batched(W, bias, X, Y);
}

// `rows` x `cols` of t's storage from element `elem_off`, viewed in place.
inline bt::Tensor flat_view(const bt::Tensor& t, std::size_t elem_off, int rows, int cols) {
    return bt::Tensor::view(t.device,
                            static_cast<char*>(t.data) + elem_off * static_cast<std::size_t>(bt::dtype_size_bytes(t.dtype)),
                            rows, cols, t.dtype);
}

// RMS norm of each hd-wide head of X with one gain.
inline void headnorm(const bt::Tensor& X, int heads, int hd, const bt::Tensor& g, float eps, bt::Tensor& Y) {
    const bt::Tensor xv = bt::Tensor::view(X.device, X.data, X.rows * heads, hd, X.dtype);
    const int rows = X.rows;
    bt::rms_norm_forward(xv, g, eps, Y);
    Y.rows = rows;
    Y.cols = heads * hd;
}

}  // namespace hy

struct HyArch {
    int H = 0, layers = 0, vocab = 0, S = 0, lowrank = 0;
    float eps = 1e-6f;
    std::vector<bool> full;  // per layer: full attention, else linear
    // full attention
    int n_q = 0, n_kv = 0, hd = 0, rot = 0;
    float theta = 10000.0f;
    // QSA indexer
    int ix_heads = 0, ix_hd = 0, ix_budget = 0, ix_ratio = 1;
    // Gated DeltaNet
    int lk_heads = 0, lv_heads = 0, lk_dim = 0, lv_dim = 0, conv_k = 0;
    bool norm_gate_sigmoid = true;
    // experts
    int E = 0, topk = 0, inter = 0;
    bool norm_topk = true;
    // PLE
    std::vector<int> ple_layers;  // 0-based
    int ngram = 0, heads_per_ngram = 0, ple_dim = 0, ple_conv_k = 0;
    int eos = -1;
};

// An n-gram embedding: its hash parameters and its host table.
struct HyNgram {
    std::vector<int64_t> mult, vsize, offset;  // mult per n-gram position, vsize / offset per head
    std::vector<const uint8_t*> shard;         // rows (BF16, or F32 when f32), `shard_rows` each
    std::vector<int64_t> shard_rows;
    bool f32 = false;
    int head_dim = 0;
};

struct HyLayer {
    bool full = false;
    // hyper-connections before the attention and the MLP: the stream norm's
    // gain (FP32, 1 + w), down (pre-scaled 1 / S), up, inject (pre-scaled 1 / S)
    struct Hc {
        bt::Tensor gamma, down, up, inject;
    } ahc, mhc;
    // full attention: stacked [q (rotary interleaved); gate; k (rotary); v; ix_k (if QSA)],
    // output proj o, and head norms' gains (FP32, 1 + w, permuted like q / k)
    bt::Tensor qgkvi, o, q_norm, k_norm;
    // its QSA indexer: query projection (rotary rows interleaved; key lives in qgkvi),
    // their norms' gains (FP32, 1 + w, permuted alike)
    bt::Tensor ix_q, ix_qn, ix_kn;
    // Gated DeltaNet: stacked [qkv; z], stacked [a; b] + [dt_bias; 0], out,
    // depthwise conv (C, K) FP32, A_log and output norm's gain (FP32)
    bt::Tensor qkvz, ab, ab_bias, out, conv, A_log, norm;
    // experts: router rows [E experts; shared gate], [gate; up] and down of
    // the E experts and the shared one (expert E)
    bt::Tensor router, gate_up, down;
    // PLE (index into Hybrid::ple, or -1)
    int ple = -1;
};

struct HyPle {
    HyNgram ng;
    bt::Tensor key, value, norm_key, norm_query, norm_conv, conv;  // norms FP32 (1 + w), conv (S*H, K) FP32
};

// One sequence's state: KV caches of the full layers, conv and recurrent
// states of the linear ones, the PLE convs' states and the n-gram context.
struct HyState {
    int max_seq = 0, len = 0;
    std::vector<bt::Tensor> K, V;          // per layer (full only)
    std::vector<bt::Tensor> ixk, ixg;      // the indexer's raw keys (max_seq, ix_hd), its group keys (groups, ix_hd)
    std::vector<bt::Tensor> conv, rec;     // per layer (linear only)
    std::vector<bt::Tensor> ple_conv;      // per PLE layer
    std::vector<int32_t> ctx;              // the last ngram - 1 tokens (eos-padded)

    // scratch
    bt::Tensor h, h_pre_mixer, hn, d, u, x, inj, qgkvi, q, g, k, v, attn, o, qn, kn;
    bt::Tensor lqkvz, lqkv, lqkv32, lncl, lconv, lv, lqke, lab, lab32, la32, lb32, lO, lOn, lz, lz32, lo16;
    bt::Tensor lqki;  // the conv rows each (row, v-head)'s q then k come from, for lrep_rows rows
    int lrep_rows = -1;
    bt::Tensor rl, rl32, idx, wt, y1, y2;
    bt::Tensor pe, pk, pkn, pv, pqn, pg, pgn, pncl, pcv, pseq, pg32;
    bt::Tensor emb, logits, cos_t, sin_t, cos_cur, sin_cur;
    // the indexer's: query, key, group means, scores, selection; its rotary
    // tables (the first ix_hd / 2 columns) at the rows' and the groups' positions
    bt::Tensor iq, iqn, ik, gin, gm, gmn, sc, scs, sc32, sel, wsum, pos_d;
    bt::Tensor icos, isin, gcos, gsin;
    bool sparse = false;  // this forward's full layers attend over the selection
    bt::Tensor kg, vg;    // a sparse step's selected cache rows

    // the captured one-token step: it shares the scratch above, so a prefill
    // (which resizes it) drops the graph and the next step captures anew, as
    // does the step that first attends sparsely
    bool captured = false, graph_sparse = false;
    bt::CudaGraph graph;
    // [embedding row | PLE rows] FP32; INT32 [cache row, attention length,
    // its group, the sparse step's selected count, then the ratio - 1 rows
    // from its unfinished group (clamped to the cache row)]
    bt::Tensor stage_f, stage_i;

    // Positions. Until a picture is read a row's position is its index and the
    // rotary rows come from the model's tables. From then on `placed` is set:
    // cos_s / sin_s (max_seq, hd / 2) hold each cached row's own rotary rows,
    // and a text row at index i stands at position i + delta.
    bool placed = false;
    int delta = 0;
    bt::Tensor cos_s, sin_s;

    // Lengths the state can be taken back to: the caches of the full layers
    // only ever grow by rows, so a mark is the recurrent states at its length.
    struct Mark {
        int len = 0, delta = 0;
        bool placed = false;
        std::vector<int32_t> ctx;
        std::vector<bt::Tensor> conv, rec, ple_conv;
    };
    std::vector<Mark> marks;

    // One-window speculative rollback checkpoint (populated on !last_only
    // forwards with 1 <= L <= kSpecMaxL, replayed on truncate() with zero
    // extra matmuls).
    int spec_base_len = -1, spec_len = -1;
    std::vector<int32_t> spec_ctx, spec_ids;
    std::vector<bt::Tensor> snap_conv, snap_rec, snap_ple_conv;
    std::vector<bt::Tensor> spec_lqkv32, spec_lab32, spec_pgn;
};

// What a forward reads beside its ids when pictures stand among them: where
// each row stands (t, h, w; L each), and the embedding rows (FP32, H each)
// that take the place of the ids' own at rows `at`. The n-gram embeddings
// still read the ids, placeholders included.
struct HyPictures {
    std::vector<int32_t> t, h, w;
    std::vector<int> at;
    std::vector<const float*> rows;
};

struct Hybrid {
    HyArch a;
    bt::Dtype dt = bt::Dtype::FP16;
    bt::Device dev;
    // The checkpoint's files when the model owns them (loaded from a path):
    // the embedding and n-gram tables point into their mappings.
    std::vector<st::File> files;
    const st::TensorView* embed = nullptr;  // (vocab, H)
    bt::Tensor lm_head;
    HyLayer::Hc mixer;  // the final stream mixer (no inject)
    std::vector<HyLayer> layers;
    std::vector<HyPle> ple;
    std::vector<float> inv_freq;  // rot / 2 frequencies, 0 past them
    std::vector<int> rope_axis;   // which of (t, h, w) turns each frequency; all t without mrope_section
    bt::Tensor cos_all, sin_all;  // (rope_cap, hd / 2)
    int rope_cap = 0;
    bt::Tensor ix_mean;           // (ix_hd, ratio * ix_hd): a group's mean key

    // config.json says the checkpoint is a hybrid of this kind.
    static bool detect(const impl::HfConfig& cfg, const impl::Tensors& t);
    static std::unique_ptr<Hybrid> build(const impl::HfConfig& cfg, const impl::Tensors& t, const LoadOptions& opts,
                                         Arch& arch, Model::Config& out_cfg);

    void make_state(HyState& s, int max_seq) const;
    // Appends L tokens; `logits` := (1, vocab) for the last one, or (L, vocab).
    void forward(HyState& s, const int32_t* ids, int L, bool last_only, bt::Tensor& logits,
                 bt::Tensor* hidden, bool capture_streams = false, const HyPictures* pics = nullptr);
    void reset(HyState& s) const;
    // Back to `len` tokens: 0, a mark's length, or one within the last
    // speculative window. Marks past it are dropped.
    void truncate(HyState& s, int len) const;
    // Makes the present length one truncate() can return to.
    void mark(HyState& s) const;
    void copy_embeds_f32(const int32_t* ids, int L, float* out) const;
    void lookup_embeds(const int32_t* ids, int L, bt::Dtype out_dt, bt::Tensor& out) const;

private:
    enum class Mode { Prefill, Step };
    void ensure_rope(int n);
    // Puts the rotary rows of the next L rows in place (from `c0` of pics).
    void place(HyState& s, int L, const HyPictures* pics, int c0);
    // The rotary tables by cache row.
    const bt::Tensor& cos_rows(const HyState& s) const { return s.placed ? s.cos_s : cos_all; }
    const bt::Tensor& sin_rows(const HyState& s) const { return s.placed ? s.sin_s : sin_all; }
    void truncate_window(HyState& s, int len) const;
    void ensure_lrep(HyState& s, int L) const;
    // Host rows: the embedding rows of ids (L, H) and each PLE layer's
    // n-gram rows (L, ple_dim), appended to `out` FP32; advances s.ctx.
    void host_rows(HyState& s, const int32_t* ids, int L, std::vector<float>& out) const;
    void ngram_rows(const HyNgram& ng, const std::vector<int32_t>& hist, int L, float* out) const;
    // `in` holds [embedding rows (L, H) | each PLE layer's rows (L, ple_dim)] FP32.
    void run(HyState& s, const bt::Tensor& in, int L, Mode mode, bool record_spec = false,
             bool capture_streams = false);
    void hyper_in(HyState& s, const HyLayer::Hc& hc, bool inject);
    void attention(HyState& s, const HyLayer& lw, std::size_t li, int L, Mode mode);
    // The QSA indexer of a full layer: appends the rows' keys, compresses the
    // groups they complete, and when s.sparse selects each row's cache rows
    // into s.sel. The rotary tables of the rows / groups are in place.
    void indexer(HyState& s, const HyLayer& lw, std::size_t li, int L, Mode mode, const bt::Tensor& ik);
    // Before a forward of L rows: the indexer's rotary tables (Prefill), s.sparse.
    void indexer_tables(HyState& s, int L, Mode mode);
    void linear_attention(HyState& s, const HyLayer& lw, std::size_t li, int L, bool record_spec = false);
    void experts(HyState& s, const HyLayer& lw, int L);
    void ple_layer(HyState& s, const HyPle& p, std::size_t pi, int L, const bt::Tensor& rows,
                   bool record_spec = false);
    void step(HyState& s, const int32_t* tok, bt::Tensor& logits, bt::Tensor* hidden,
              bool capture_streams = false);
};

// The stack of a hybrid model, null for another.
Hybrid* hybrid_of(Model& m);

}  // namespace brolm::hf
