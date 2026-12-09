// brolm::hf — the forward: the layer stack over brotensor's fused ops, the
// prefill, and the one-token step captured as a graph where the device can.

#include "hf_internal.h"

#include <algorithm>
#include <cmath>

namespace brolm::hf {

using namespace impl;

void Model::Impl::ensure_rope(int n) {
    if (a.pos != PosKind::Rope) return;
    std::lock_guard<std::mutex> lk(rope_mu);
    if (n <= rope_cap) return;
    n = std::max(n, 2 * rope_cap);
    const int half = a.head_dim / 2;
    std::vector<float> c(static_cast<std::size_t>(n) * half), s(c.size());
    for (int p = 0; p < n; ++p)
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[static_cast<std::size_t>(i)];
            c[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
            s[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
        }
    if (cos_all.size()) {
        old_tables.push_back(std::move(cos_all));
        old_tables.push_back(std::move(sin_all));
    }
    cos_all = bt::Tensor::from_host_on(dev, c.data(), n, half);
    sin_all = bt::Tensor::from_host_on(dev, s.data(), n, half);
    rope_cap = n;
}

void Model::Impl::norm(const bt::Tensor& X, const Norm& n, bt::Tensor& Y) const {
    if (a.norm == NormKind::RMS) bt::rms_norm_forward(X, n.gamma, a.eps, Y);
    else brolm::detail::layernorm_batched(X, n.gamma, n.beta, Y, a.eps);
}

void Model::Impl::headnorm(const bt::Tensor& X, int heads, const Norm& n, bt::Tensor& Y) const {
    const bt::Tensor xv = bt::Tensor::view(X.device, X.data, X.rows * heads, a.head_dim, X.dtype);
    const int rows = X.rows;
    norm(xv, n, Y);
    Y.rows = rows;
    Y.cols = heads * a.head_dim;
}

void Model::Impl::act(bt::Tensor& t) const {
    switch (a.act) {
        case Act::SiLU: bt::silu_forward(t, t); break;
        case Act::GeluTanh: bt::gelu_forward(t, t); break;
        case Act::GeluExact: bt::gelu_exact_forward(t, t); break;
        case Act::ReLU: bt::relu_forward(t, t); break;
    }
}

void Model::Impl::stack(S& s, Scratch& w, int L, Mode mode) {
    const int HD = a.head_dim;
    bt::Tensor cos_t, sin_t;
    if (a.pos == PosKind::Rope) {
        if (mode == Mode::Step) {
            cos_t = w.cos_step; sin_t = w.sin_step;
        } else {
            const int off = mode == Mode::Prefill ? s.cache_len : 0;
            ensure_rope(off + L);
            std::lock_guard<std::mutex> lk(rope_mu);
            cos_t = row_view(cos_all, off, L);
            sin_t = row_view(sin_all, off, L);
        }
    }

    bt::Tensor &h = w.h, &x = w.x, &tmp = w.tmp, &q = w.q, &k = w.k, &v = w.v, &attn = w.attn,
               &proj = w.proj, &gate = w.gate;
    bool x_ready = false;  // x already holds the next sublayer's normed input
    auto input = [&](const Norm& in) -> const bt::Tensor& {
        if (!in.present()) return h;
        if (!x_ready) norm(h, in, x);
        x_ready = false;
        return x;
    };
    // Adds sublayer output `o` into the residual, norming as the layout
    // asks; fuses the add with the next RMS norm when nothing sits between.
    auto finish = [&](bt::Tensor& o, const Norm& out, const Norm& res, const Norm* next) {
        if (out.present()) {
            norm(o, out, tmp);
            std::swap(o, tmp);
        }
        if (res.present()) {
            bt::add_inplace(h, o);
            norm(h, res, tmp);
            std::swap(h, tmp);
            return;
        }
        if (next && next->present() && a.norm == NormKind::RMS) {
            bt::fused_residual_rmsnorm(h, o, next->gamma, a.eps, x);
            x_ready = true;
        } else {
            bt::add_inplace(h, o);
        }
    };

    for (std::size_t li = 0; li < layers.size(); ++li) {
        const LayerW& lw = layers[li];
        const bt::Tensor& xin = input(lw.attn_in);
        lin(lw.q, xin, q);
        lin(lw.k, xin, k);
        lin(lw.v, xin, v);
        if (q_scale != 1.0f) bt::scale_inplace(q, q_scale);
        bt::Tensor* qa = &q;
        bt::Tensor* ka = &k;
        if (a.qk_norm) {
            headnorm(q, a.n_q, lw.q_norm, w.qn);
            headnorm(k, a.n_kv, lw.k_norm, w.kn);
            qa = &w.qn;
            ka = &w.kn;
        }
        if (a.pos == PosKind::Rope) {
            bt::rope_apply(*qa, cos_t, sin_t, HD, a.n_q, *qa);
            bt::rope_apply(*ka, cos_t, sin_t, HD, a.n_kv, *ka);
        }
        switch (mode) {
            case Mode::Encode:
                bt::flash_attention_gqa_forward(*qa, *ka, v, nullptr, a.n_q, a.n_kv, false, attn);
                break;
            case Mode::Prefill:
                bt::kv_cache_append(*ka, v, s.cache_len, s.K[li], s.V[li]);
                bt::flash_attention_decode(*qa, s.K[li], s.V[li], s.cache_len + L, a.n_q, a.n_kv, attn,
                                           a.attn_softcap, lw.window);
                break;
            case Mode::Step: {
                // Hypothesis b: its token's k / v into its cache block,
                // then its query over that block.
                const GraphStep& g = *s.graph;
                if (L > 1) brolm::detail::resize_like(attn, L, a.n_q * HD, dt, dev);
                for (int b = 0; b < L; ++b) {
                    bt::Tensor kc = row_view(s.K[li], b * s.max_seq, s.max_seq);
                    bt::Tensor vc = row_view(s.V[li], b * s.max_seq, s.max_seq);
                    bt::scatter_rows(row_view(*ka, b, 1), g.idx_row, kc);
                    bt::scatter_rows(row_view(v, b, 1), g.idx_row, vc);
                    const bt::Tensor qb = row_view(*qa, b, 1);
                    bt::Tensor& o = L == 1 ? attn : w.head;
                    if (g.use_len) {
                        bt::flash_attention_decode_len(qb, kc, vc, static_cast<const int32_t*>(g.d_len.data),
                                                       a.n_q, a.n_kv, o);
                    } else {
                        bt::flash_attention_decode_masked(qb, kc, vc, static_cast<const float*>(g.mask.data),
                                                          a.n_q, a.n_kv, o, a.attn_softcap, lw.window);
                    }
                    if (L > 1) bt::copy_d2d(w.head, 0, attn, b * a.n_q * HD, a.n_q * HD);
                }
                break;
            }
        }
        lin(lw.o, attn, proj);
        finish(proj, lw.attn_out, lw.attn_res, a.cross_attn ? &lw.x_in : &lw.mlp_in);

        if (a.cross_attn) {
            const bt::Tensor& xc = input(lw.x_in);
            lin(lw.xq, xc, q);
            bt::flash_attention_gqa_forward(q, s.XK[li], s.XV[li], nullptr, a.n_q, a.n_kv, false, attn);
            lin(lw.xo, attn, proj);
            finish(proj, Norm{}, Norm{}, &lw.mlp_in);
        }

        const bt::Tensor& xm = input(lw.mlp_in);
        if (a.gated) {
            lin(lw.gate, xm, gate);
            lin(lw.up, xm, w.up);
            act(gate);
            bt::mul_inplace(gate, w.up);
            lin(lw.down, gate, proj);
        } else {
            lin(lw.fc1, xm, gate);
            act(gate);
            lin(lw.fc2, gate, proj);
        }
        const Norm* next = li + 1 < layers.size() ? &layers[li + 1].attn_in : &final_norm;
        finish(proj, lw.mlp_out, lw.mlp_res, next);
    }
    if (!x_ready) {
        if (final_norm.present()) norm(h, final_norm, x);
        else x = h.clone();
    }
}

void Model::Impl::embed_finish(S& s, Scratch& w, int L, Mode mode, int pos0) const {
    if (a.embed_scale != 1.0f) bt::scale_inplace(w.h, a.embed_scale);
    if (a.pos == PosKind::Learned || a.pos == PosKind::Sinusoidal) {
        if (mode == Mode::Step) {
            bt::gather_rows(pos_embed, s.graph->idx_pos, w.tmp);
            bt::add_row_bias_inplace(w.h, w.tmp);
        } else {
            std::vector<int32_t> p(static_cast<std::size_t>(L));
            for (int i = 0; i < L; ++i) p[static_cast<std::size_t>(i)] = pos0 + i + a.position_offset;
            w.pos_idx = idx_tensor(p.data(), L, dev);
            bt::gather_rows(pos_embed, w.pos_idx, w.tmp);
            bt::add_inplace(w.h, w.tmp);
        }
    }
    if (a.token_types) bt::add_row_bias_inplace(w.h, type_row);
    if (a.embed_norm) {
        norm(w.h, embed_norm, w.tmp);
        std::swap(w.h, w.tmp);
    }
}

void Model::Impl::embed_rows(S& s, const int32_t* ids, int L, Mode mode, int pos0) const {
    Scratch& w = s.main;
    w.ids_dev = idx_tensor(ids, L, dev);
    bt::embedding_lookup_forward(embed, static_cast<const int32_t*>(w.ids_dev.data), L, w.h);
    embed_finish(s, w, L, mode, pos0);
}

void Model::Impl::head(Scratch& w, bool last_only, bt::Tensor& out) const {
    const int L = w.x.rows;
    const bt::Tensor src = last_only && L > 1 ? row_view(w.x, L - 1, 1) : w.x;
    brolm::detail::linear_batched(lm_head, nullptr, src, out);
    if (logits_bias.size()) bt::add_row_bias_inplace(out, logits_bias);
    if (a.final_softcap > 0.0f) {
        bt::scale_inplace(out, 1.0f / a.final_softcap);
        bt::tanh_forward(out, out);
        bt::scale_inplace(out, a.final_softcap);
    }
}

void Model::Impl::prefill(S& s, int L, bool last_only, bt::Tensor& logits_out, bt::Tensor* hidden) {
    check_memory(s);
    stack(s, s.main, L, Mode::Prefill);
    head(s.main, last_only, logits_out);
    if (hidden) *hidden = s.main.x.clone();
    s.cache_len += L;
}

void Model::Impl::step(S& s, const int32_t* tokens, int n, bt::Tensor& out) {
    check_memory(s);
    const int pos = s.cache_len;
    const int half = a.head_dim / 2;
    const bool capture = bt::graph_capture_available(dev);
    const std::size_t at = static_cast<std::size_t>(n - 1);
    if (s.graphs.size() <= at) s.graphs.resize(at + 1);
    std::unique_ptr<GraphStep>& slot = s.graphs[at];
    if (!slot || slot->cap != s.max_seq) {
        auto g = std::make_unique<GraphStep>();
        g->cap = s.max_seq;
        g->rows = n;
        // The step's inputs, staged by one upload: n tokens, the cache
        // row, the position (+ offset), the attention length.
        g->stage = bt::Tensor::empty_on(dev, n + 3, 1, bt::Dtype::INT32);
        g->idx_tok = row_view(g->stage, 0, n);
        g->idx_row = row_view(g->stage, n, 1);
        g->idx_pos = row_view(g->stage, n + 1, 1);
        g->d_len = row_view(g->stage, n + 2, 1);
        bool any_window = false;
        for (const auto& l : layers) any_window |= l.window > 0;
        g->use_len = a.attn_softcap == 0.0f && !any_window && a.head_dim % 32 == 0 && a.head_dim <= 256;
        if (!g->use_len) {
            g->mask = bt::Tensor::zeros_on(dev, s.max_seq, 1, bt::Dtype::FP32);
            const float one = 1.0f;
            g->ones = bt::Tensor::from_host_on(dev, &one, 1, 1);
        }
        if (a.pos == PosKind::Rope) {
            ensure_rope(s.max_seq);
            brolm::detail::resize_like(g->w.cos_step, n, half, bt::Dtype::FP32, dev);
            brolm::detail::resize_like(g->w.sin_step, n, half, bt::Dtype::FP32, dev);
        }
        slot = std::move(g);
    }
    GraphStep& g = *slot;
    s.graph = &g;
    if (!g.use_len && g.mask_len != pos) {
        std::vector<float> m(static_cast<std::size_t>(g.cap), 0.0f);
        std::fill(m.begin(), m.begin() + pos, 1.0f);
        bt::Tensor hm = bt::Tensor::from_host_on(dev, m.data(), g.cap, 1);
        bt::copy_d2d(hm, 0, g.mask, 0, g.cap);
    }
    {
        std::vector<int32_t> in(tokens, tokens + n);
        in.push_back(pos);
        in.push_back(pos + a.position_offset);
        in.push_back(pos + 1);
        g.stage.copy_from_host_raw(in.data(), in.size() * sizeof(int32_t));
    }
    if (!g.use_len) bt::copy_d2d(g.ones, 0, g.mask, pos, 1);
    if (a.pos == PosKind::Rope) {
        std::lock_guard<std::mutex> lk(rope_mu);
        for (int b = 0; b < n; ++b) {
            bt::copy_d2d(cos_all, pos * half, g.w.cos_step, b * half, half);
            bt::copy_d2d(sin_all, pos * half, g.w.sin_step, b * half, half);
        }
    }
    auto body = [&] {
        bt::embedding_lookup_forward(embed, static_cast<const int32_t*>(g.idx_tok.data), n, g.w.h);
        embed_finish(s, g.w, n, Mode::Step, pos);
        stack(s, g.w, n, Mode::Step);
        head(g.w, false, g.w.logits);
    };
    if (!capture) {
        body();
    } else if (!g.captured) {
        body();  // sizes every buffer, and is this token's step
        bt::sync_all();
        bt::CudaGraphCapture cap(dev);
        body();
        g.graph = cap.finish();
        g.captured = true;
    } else {
        g.graph.launch();
    }
    brolm::detail::resize_like(out, n, a.vocab_size, g.w.logits.dtype, dev);
    bt::copy_d2d(g.w.logits, 0, out, 0, n * a.vocab_size);
    s.cache_len += 1;
    g.mask_len = pos + 1;
}

}  // namespace brolm::hf
