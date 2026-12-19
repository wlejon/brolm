// brolm::hf — the public surface: loading a checkpoint, a sequence's states,
// and the forwards (the stack itself is hf_forward.cpp).

#include "hf_hybrid.h"
#include "hf_internal.h"

#include <algorithm>

namespace brolm::hf {

using namespace impl;

State::State() : impl_(std::make_unique<Impl>()) {}
State::~State() = default;
State::State(State&&) noexcept = default;
State& State::operator=(State&&) noexcept = default;
int State::len() const { return impl_->cache_len; }
int State::capacity() const { return impl_->max_seq; }
int State::beams() const { return impl_->beams; }

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;

const Arch& Model::arch() const { return impl_->a; }

std::unique_ptr<Model> Model::load(const std::string& path_s, const LoadOptions& opts) {
    bt::init();
    const fs::path path(path_s);
    Tensors t;

    fs::path gguf;
    if (fs::is_regular_file(path)) {
        if (path.extension() != ".gguf") fail(path.string() + " is neither a directory nor a .gguf file");
        gguf = path;
    } else if (!fs::exists(path / "config.json")) {
        std::vector<fs::path> found;
        for (const auto& e : fs::directory_iterator(path)) {
            const std::string n = e.path().filename().string();
            if (e.path().extension() == ".gguf" && !starts_with(n, "mmproj")) found.push_back(e.path());
        }
        if (found.empty()) fail("no config.json or .gguf in " + path.string());
        std::sort(found.begin(), found.end());
        gguf = found[0];
        if (gguf_shards(gguf).size() != found.size()) {
            fail(path.string() + " holds several .gguf models; name the file");
        }
    }

    if (!gguf.empty()) {
        for (const auto& s : gguf_shards(gguf)) t.gg_owned.push_back(gg::File::open(s.string()));
        std::vector<const gg::File*> ptrs;
        for (const auto& f : t.gg_owned) ptrs.push_back(&f);
        return load(ptrs, opts);
    }

    const HfConfig cfg = parse_config(read_file(path / "config.json"));
    std::vector<fs::path> paths;
    for (const auto& e : fs::directory_iterator(path)) {
        if (e.path().extension() == ".safetensors") paths.push_back(e.path());
    }
    if (paths.empty()) fail("no *.safetensors in " + path.string());
    std::sort(paths.begin(), paths.end());
    t.st_owned.reserve(paths.size());
    for (const auto& p : paths) t.st_owned.push_back(st::File::open(p.string()));
    for (const auto& f : t.st_owned) add_safetensors(t, f, "", opts.skip_prefixes);
    alias_gamma_beta(t);
    std::unique_ptr<Model> m(new Model());
    m->impl_->build(cfg, t, opts, m->config_);
    if (opts.vision) {
        std::vector<const st::File*> shards;
        for (const auto& f : t.st_owned) shards.push_back(&f);
        load_sight(*m->impl_, cfg, shards);
    }
    if (m->impl_->hy) m->impl_->hy->files = std::move(t.st_owned);  // its host tables point into them
    if (!opts.draft_path.empty()) m->load_draft(opts.draft_path, opts.draft_k);
    return m;
}

std::unique_ptr<Model> Model::load(const std::vector<const st::File*>& shards, const std::string& config_json,
                                   const std::string& prefix, const LoadOptions& opts) {
    bt::init();
    if (shards.empty()) fail("no safetensors shards");
    Tensors t;
    for (const st::File* f : shards) add_safetensors(t, *f, prefix, opts.skip_prefixes);
    alias_gamma_beta(t);
    std::unique_ptr<Model> m(new Model());
    m->impl_->build(parse_config(config_json), t, opts, m->config_);
    if (!opts.draft_path.empty()) m->load_draft(opts.draft_path, opts.draft_k);
    return m;
}

std::unique_ptr<Model> Model::load(const std::vector<const gg::File*>& shards, const LoadOptions& opts) {
    bt::init();
    if (shards.empty()) fail("no GGUF shards");
    Tensors t;
    t.gguf_arch = gguf_arch_of(*shards[0]);
    for (const gg::File* f : shards) add_gguf(t, *f);
    std::unique_ptr<Model> m(new Model());
    m->impl_->build(parse_config(gguf_config(*shards[0], t.gguf_arch)), t, opts, m->config_);
    if (!opts.draft_path.empty()) m->load_draft(opts.draft_path, opts.draft_k);
    return m;
}

// ── explicit states ──

State Model::make_state(int max_seq_len, int beams) const {
    const Impl& I = *impl_;
    if (max_seq_len < 0) fail("make_state: max_seq_len must be non-negative");
    if (beams < 1) fail("make_state: beams must be positive");
    if (max_seq_len > 0 && !I.a.causal) fail("make_state: an encoder has no cache");
    State s;
    State::Impl& S = *s.impl_;
    S.max_seq = max_seq_len;
    S.beams = beams;
    if (I.hy) {
        if (beams != 1) fail("make_state: a hybrid model runs one hypothesis");
        S.hy = std::make_shared<HyState>();
        I.hy->make_state(*S.hy, max_seq_len);
        return s;
    }
    if (max_seq_len > 0) {
        const int kd = I.a.n_kv * I.a.head_dim;
        const int per = beams * max_seq_len;
        const int n = static_cast<int>(I.layers.size());
        S.kv = bt::Tensor::empty_on(I.dev, 2 * n * per, kd, I.dt);
        S.K.resize(I.layers.size());
        S.V.resize(I.layers.size());
        for (int i = 0; i < n; ++i) {
            S.K[static_cast<std::size_t>(i)] = row_view(S.kv, 2 * i * per, per);
            S.V[static_cast<std::size_t>(i)] = row_view(S.kv, (2 * i + 1) * per, per);
        }
    }
    return s;
}

void Model::truncate(State& s, int len) const {
    if (len < 0 || len > s.impl_->cache_len) fail("truncate: len out of range");
    if (s.impl_->hy && len != s.impl_->cache_len) {
        impl_->hy->truncate(*s.impl_->hy, len);
    }
    s.impl_->cache_len = len;
}

void Model::reorder(State& s, const std::vector<int>& parent) const {
    const Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (static_cast<int>(parent.size()) > S.beams) fail("reorder: more hypotheses than beams");
    bool identity = true;
    for (std::size_t b = 0; b < parent.size(); ++b) {
        if (parent[b] < 0 || parent[b] >= S.beams) fail("reorder: parent out of range");
        identity = identity && parent[b] == static_cast<int>(b);
    }
    if (identity || S.cache_len == 0) return;
    // The cached rows [0, len) of each hypothesis that changes parent, in
    // every layer's K and V: gathered out first, then scattered into place,
    // so any permutation is safe. Two kernels, whatever the layer count.
    const int per = S.beams * S.max_seq;
    std::vector<int32_t> src, dst;
    for (int blk = 0; blk < 2 * static_cast<int>(I.layers.size()); ++blk) {
        for (std::size_t b = 0; b < parent.size(); ++b) {
            if (parent[b] == static_cast<int>(b)) continue;
            for (int r = 0; r < S.cache_len; ++r) {
                src.push_back(blk * per + parent[b] * S.max_seq + r);
                dst.push_back(blk * per + static_cast<int>(b) * S.max_seq + r);
            }
        }
    }
    const int n = static_cast<int>(src.size());
    bt::gather_rows(S.kv, idx_tensor(src.data(), n, I.dev), S.moved);
    bt::scatter_rows(S.moved, idx_tensor(dst.data(), n, I.dev), S.kv);
}

void Model::step_beams(State& s, const int32_t* tokens, int n, bt::Tensor& logits) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (n < 1 || n > S.beams) fail("step_beams: n must be in [1, beams]");
    if (I.hy) {
        forward_last(s, tokens, 1, logits);
        return;
    }
    I.check_room(S, 1);
    I.step(S, tokens, n, logits);
}

void Model::set_memory(State& s, const bt::Tensor& memory) const {
    const Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (!I.a.cross_attn) fail("set_memory: the model has no cross-attention");
    if (memory.cols != I.a.hidden || memory.rows <= 0) fail("set_memory: memory must be (M, hidden)");
    bt::Tensor m;
    if (memory.dtype == I.dt) m = memory;
    else bt::cast(memory, m, I.dt);
    S.XK.resize(I.layers.size());
    S.XV.resize(I.layers.size());
    for (std::size_t i = 0; i < I.layers.size(); ++i) {
        Impl::lin(I.layers[i].xk, m, S.XK[i]);
        Impl::lin(I.layers[i].xv, m, S.XV[i]);
    }
    // A captured step bakes the memory's length and address in.
    if (memory.rows != S.mem_len || S.XK[0].data != S.mem_ptr) {
        S.graphs.clear();
        S.graph = nullptr;
    }
    S.mem_len = memory.rows;
    S.mem_ptr = S.XK[0].data;
}

void Model::forward_last(State& s, const int32_t* ids, int L, bt::Tensor& logits, bt::Tensor* hidden) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (I.hy) {
        I.hy->forward(*S.hy, ids, L, true, logits, hidden, I.capture_hyper_streams);
        S.cache_len = S.hy->len;
        return;
    }
    I.check_room(S, L);
    if (L == 1 && S.beams == 1 && !hidden && bt::graph_capture_available(I.dev)) {
        I.step(S, ids, 1, logits);
        return;
    }
    I.embed_rows(S, ids, L, Impl::Mode::Prefill, S.cache_len);
    I.prefill(S, L, true, logits, hidden);
}

void Model::forward(State& s, const int32_t* ids, int L, bt::Tensor& logits, bt::Tensor* hidden) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (I.hy) {
        I.hy->forward(*S.hy, ids, L, false, logits, hidden, I.capture_hyper_streams);
        S.cache_len = S.hy->len;
        return;
    }
    I.check_room(S, L);
    I.embed_rows(S, ids, L, Impl::Mode::Prefill, S.cache_len);
    I.prefill(S, L, false, logits, hidden);
}

void Model::forward_embeds(State& s, const bt::Tensor& embeds, int L, bt::Tensor& logits, bt::Tensor* hidden,
                           bool last_only) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (I.hy) fail("forward_embeds: a hybrid model's n-gram embeddings need token ids");
    I.check_room(S, L);
    if (embeds.rows != L || embeds.cols != I.a.hidden) fail("forward_embeds: embeds must be (L, hidden)");
    if (embeds.dtype == I.dt) S.main.h = embeds.clone();
    else bt::cast(embeds, S.main.h, I.dt);
    I.embed_finish(S, S.main, L, Impl::Mode::Prefill, S.cache_len);
    I.prefill(S, L, last_only, logits, hidden);
}

void Model::encode(State& s, const int32_t* ids, int L, bt::Tensor& hidden) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (I.hy) fail("encode: a hybrid model is a decoder");
    if (L <= 0) fail("encode: L must be positive");
    if (I.has_table() && L > I.a.max_positions) fail("encode: longer than the model's positions");
    I.embed_rows(S, ids, L, Impl::Mode::Encode, 0);
    I.stack(S, S.main, L, Impl::Mode::Encode);
    hidden = S.main.x.clone();
}

void Model::embed_tokens(const int32_t* ids, int L, bt::Tensor& out) const {
    const Impl& I = *impl_;
    if (L <= 0) fail("embed_tokens: L must be positive");
    if (I.hy) fail("embed_tokens: a hybrid model's embedding stays on the host");
    const bt::Tensor d = idx_tensor(ids, L, I.dev);
    bt::embedding_lookup_forward(I.embed, static_cast<const int32_t*>(d.data), L, out);
}

bt::Device Model::device() const { return impl_->hy ? impl_->hy->dev : impl_->dev; }
bt::Dtype Model::compute_dtype() const { return impl_->hy ? impl_->hy->dt : impl_->dt; }

void Model::lookup_token_embeds(const int32_t* host_ids, int L, bt::Dtype out_dt, bt::Tensor& out) const {
    const Impl& I = *impl_;
    if (L <= 0) fail("lookup_token_embeds: L must be positive");
    if (I.hy) {
        I.hy->lookup_embeds(host_ids, L, out_dt, out);
        return;
    }
    const bt::Tensor d = idx_tensor(host_ids, L, I.dev);
    bt::Tensor tmp;
    bt::embedding_lookup_forward(I.embed, static_cast<const int32_t*>(d.data), L, tmp);
    if (tmp.dtype == out_dt) out = std::move(tmp);
    else bt::cast(tmp, out, out_dt);
}

bool Model::copy_token_embeds_f32(const int32_t* host_ids, int L, float* out_f32) const {
    const Impl& I = *impl_;
    if (!I.hy || L <= 0) return false;
    I.hy->copy_embeds_f32(host_ids, L, out_f32);
    return true;
}

void Model::load_draft(const std::string& dir, int draft_k) {
    impl_->draft = DraftModel::load(dir, *this);
    impl_->draft_k = std::max(0, draft_k);
    impl_->capture_hyper_streams = impl_->draft->uses_hyper_streams();
}

bool Model::has_draft() const { return impl_->draft != nullptr; }
int Model::draft_k() const { return impl_->draft_k; }
void Model::set_draft_k(int k) { impl_->draft_k = std::max(0, k); }
const DraftModel* Model::draft_model() const { return impl_->draft.get(); }
SpecStats Model::last_spec_stats() const { return impl_->last_spec_stats; }
void Model::set_last_spec_stats(const SpecStats& s) { impl_->last_spec_stats = s; }
void Model::set_capture_hyper_streams(bool v) { impl_->capture_hyper_streams = v; }
bool Model::capture_hyper_streams() const { return impl_->capture_hyper_streams; }

void Model::slice_lm_head(const int32_t* host_shortlist_ids, int V_short, bt::Dtype out_dt, bt::Tensor& out) const {
    const Impl& I = *impl_;
    if (V_short <= 0) fail("slice_lm_head: V_short must be positive");
    const bt::Device dev = device();
    const bt::Tensor& W = I.hy ? I.hy->lm_head : (I.lm_head.size() ? I.lm_head : I.embed);
    if (W.rows <= 0 || W.cols <= 0) fail("slice_lm_head: model has no lm_head");
    const bt::Tensor idx = idx_tensor(host_shortlist_ids, V_short, dev);
    const bool is_quant = W.dtype == bt::Dtype::Q8_0 || W.dtype == bt::Dtype::Q4_K || W.dtype == bt::Dtype::Q6_K;
    bt::Tensor dense;
    if (is_quant) {
        const int rb = (W.cols / bt::dtype_block_size(W.dtype)) * bt::dtype_block_bytes(W.dtype);
        const bt::Tensor wv = bt::Tensor::view(dev, W.data, W.rows, rb / 2, bt::Dtype::FP16);
        bt::Tensor g16;
        bt::gather_rows(wv, idx, g16);
        const bt::Tensor gq = bt::Tensor::view(dev, g16.data, V_short, W.cols, W.dtype);
        if (out_dt == W.dtype) {
            out = bt::Tensor::empty_on(dev, V_short, W.cols, W.dtype);
            bt::Tensor ov = bt::Tensor::view(dev, out.data, V_short, rb / 2, bt::Dtype::FP16);
            bt::copy_d2d(g16, 0, ov, 0, V_short * (rb / 2));
            return;
        }
        if (W.dtype == bt::Dtype::Q8_0) bt::dequant_q8_0_to_fp16(gq, dense);
        else if (W.dtype == bt::Dtype::Q4_K) bt::dequant_q4k_to_fp16(gq, dense);
        else bt::dequant_q6k_to_fp16(gq, dense);
    } else {
        bt::gather_rows(W, idx, dense);
    }
    if (out_dt == bt::Dtype::Q4_K || out_dt == bt::Dtype::Q8_0) {
        bt::quantize_gguf(dense, out_dt, out);
    } else if (dense.dtype == out_dt) {
        out = std::move(dense);
    } else {
        bt::cast(dense, out, out_dt);
    }
}

// ── the model's own state ──

State& Model::own() {
    if (!own_) own_ = std::make_unique<State>(make_state(0));
    return *own_;
}

int Model::cache_len() const { return own_ ? own_->len() : 0; }

void Model::allocate_cache(int max_seq_len) {
    if (!impl_->a.causal) fail("allocate_cache: an encoder has no cache");
    if (max_seq_len <= 0) fail("allocate_cache: max_seq_len must be positive");
    forget_prompt(0);
    if (own_ && own_->capacity() == max_seq_len) {
        truncate(*own_, 0);
        return;
    }
    own_ = std::make_unique<State>(make_state(max_seq_len));
}

void Model::reset_cache() {
    forget_prompt(0);
    if (own_) truncate(*own_, 0);
}
void Model::truncate_cache(int len) {
    truncate(own(), len);
    forget_prompt(len);
}
void Model::forward_last(const int32_t* ids, int L, bt::Tensor& logits, bt::Tensor* hidden) {
    forward_last(own(), ids, L, logits, hidden);
}
void Model::forward(const int32_t* ids, int L, bt::Tensor& logits, bt::Tensor* hidden) {
    forward(own(), ids, L, logits, hidden);
}
void Model::forward_embeds(const bt::Tensor& embeds, int L, bt::Tensor& logits, bt::Tensor* hidden) {
    forward_embeds(own(), embeds, L, logits, hidden);
}
void Model::encode(const int32_t* ids, int L, bt::Tensor& hidden) { encode(own(), ids, L, hidden); }

}  // namespace brolm::hf
