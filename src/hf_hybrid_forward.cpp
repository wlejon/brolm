// brolm::hf's hybrid stack — the forward: per layer an optional PLE
// injection, then attention (gated full or Gated DeltaNet) and the experts,
// each between a hyper-connection mix and its injection back into the
// streams; the final mixer feeds the LM head. A prefill runs chunks of up to
// 1024 tokens; the one-token step is captured as a graph where the device can.

#include "hf_hybrid.h"

#include <algorithm>
#include <cmath>

namespace brolm::hf {

using namespace impl;

namespace {

// a prefill's rows per forward: bounds the scratch (Qwen4 35B-A3B's experts
// leave ~2 GB of a 24 GB card), while each chunk's GEMMs stay large
constexpr int kChunk = 1024;

using hy::flat_view;
using hy::headnorm;
using hy::lin;

// A depthwise causal conv over L rows (L, C) FP32 against its rolling state.
void conv_rows(const bt::Tensor& X, const bt::Tensor& W, int C, int K, int dil, int L, bt::Tensor& state,
               bt::Tensor& ncl, bt::Tensor& tmp, bt::Tensor& Y) {
    if (L == 1) {
        bt::causal_conv1d_update(X, W, nullptr, 1, C, 1, K, dil, state, Y);
        return;
    }
    bt::sequence_to_nchw(X, 1, C, 1, L, ncl);
    bt::causal_conv1d_update(ncl, W, nullptr, 1, C, L, K, dil, state, tmp);
    bt::nchw_to_sequence(tmp, 1, C, 1, L, Y);
}

void zero(bt::Tensor& t) {
    const std::vector<uint8_t> z(t.bytes(), 0);
    t.copy_from_host_raw(z.data(), z.size());
}

}  // namespace

void Hybrid::ensure_rope(int n) {
    if (n <= rope_cap) return;
    n = std::max(n, 2 * rope_cap);
    const int half = a.hd / 2;
    std::vector<float> c(static_cast<std::size_t>(n) * half), s(c.size());
    for (int p = 0; p < n; ++p)
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[static_cast<std::size_t>(i)];
            c[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
            s[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
        }
    cos_all = bt::Tensor::from_host_on(dev, c.data(), n, half);
    sin_all = bt::Tensor::from_host_on(dev, s.data(), n, half);
    rope_cap = n;
}

void Hybrid::make_state(HyState& s, int max_seq) const {
    s = HyState{};
    s.max_seq = max_seq;
    const std::size_t n = static_cast<std::size_t>(a.layers);
    s.K.resize(n);
    s.V.resize(n);
    s.ixk.resize(n);
    s.ixg.resize(n);
    s.conv.resize(n);
    s.rec.resize(n);
    const int C = 2 * a.lk_heads * a.lk_dim + a.lv_heads * a.lv_dim;
    for (std::size_t i = 0; i < n; ++i) {
        if (layers[i].full) {
            if (max_seq == 0) continue;
            s.K[i] = bt::Tensor::zeros_on(dev, max_seq, a.n_kv * a.hd, dt);
            s.V[i] = bt::Tensor::zeros_on(dev, max_seq, a.n_kv * a.hd, dt);
            if (a.ix_heads > 0) {
                const int groups = max_seq / a.ix_ratio + 1;
                s.ixk[i] = bt::Tensor::zeros_on(dev, groups * a.ix_ratio, a.ix_hd, dt);
                s.ixg[i] = bt::Tensor::zeros_on(dev, groups, a.ix_hd, dt);
            }
        } else {
            s.conv[i] = bt::Tensor::zeros_on(dev, 1, C * (a.conv_k - 1), bt::Dtype::FP32);
            s.rec[i] = bt::Tensor::zeros_on(dev, a.lv_heads, a.lv_dim * a.lk_dim, bt::Dtype::FP32);
        }
    }
    for (std::size_t p = 0; p < ple.size(); ++p)
        s.ple_conv.push_back(
            bt::Tensor::zeros_on(dev, 1, a.S * a.H * (a.ple_conv_k - 1) * a.ngram, bt::Dtype::FP32));
    s.ctx.assign(static_cast<std::size_t>(std::max(0, a.ngram - 1)), a.eos);
    s.stage_f = bt::Tensor::zeros_on(dev, 1, a.H + static_cast<int>(ple.size()) * a.ple_dim, bt::Dtype::FP32);
    s.stage_i = bt::Tensor::zeros_on(dev, 4 + std::max(0, a.ix_ratio - 1), 1, bt::Dtype::INT32);
    s.cos_t = bt::Tensor::zeros_on(dev, 1, a.hd / 2, bt::Dtype::FP32);
    s.sin_t = bt::Tensor::zeros_on(dev, 1, a.hd / 2, bt::Dtype::FP32);
}

void Hybrid::reset(HyState& s) const {
    for (auto* v : {&s.conv, &s.rec, &s.ple_conv})
        for (bt::Tensor& t : *v)
            if (t.size()) zero(t);
    s.ctx.assign(s.ctx.size(), a.eos);
    s.len = 0;
}

void Hybrid::hyper_in(HyState& s, const HyLayer::Hc& hc, bool inject) {
    bt::hyper_norm(s.h, hc.gamma, a.H, a.eps, dt, s.hn);
    lin(hc.down, s.hn, s.d);
    bt::silu_forward(s.d, s.d);
    lin(hc.up, s.d, s.u);
    bt::hyper_mix(s.u, s.hn, a.S, s.x);
    if (inject) lin(hc.inject, s.hn, s.inj);
}

void Hybrid::attention(HyState& s, const HyLayer& lw, std::size_t li, int L, Mode mode) {
    lin(lw.q, s.x, s.q);
    headnorm(s.q, a.n_q, a.hd, lw.q_norm, a.eps, s.qn);
    bt::rope_apply(s.qn, s.cos_cur, s.sin_cur, a.hd, a.n_q, s.qn);
    lin(lw.k, s.x, s.k);
    headnorm(s.k, a.n_kv, a.hd, lw.k_norm, a.eps, s.kn);
    bt::rope_apply(s.kn, s.cos_cur, s.sin_cur, a.hd, a.n_kv, s.kn);
    lin(lw.v, s.x, s.v);
    if (mode == Mode::Prefill) {
        bt::kv_cache_append(s.kn, s.v, s.len, s.K[li], s.V[li]);
    } else {
        const bt::Tensor row = flat_view(s.stage_i, 0, 1, 1);
        bt::scatter_rows(s.kn, row, s.K[li]);
        bt::scatter_rows(s.v, row, s.V[li]);
    }
    if (a.ix_heads > 0) indexer(s, lw, li, L, mode);
    if (s.sparse && mode == Mode::Step) {
        // the selection's rows gathered, then split-key flash decode over
        // them: the tail slots name the unfinished group's rows (staged), and
        // the staged count stops before the rows past the cache row
        const int R = a.ix_ratio, n = s.sel.cols, full = n - (R - 1);
        bt::copy_d2d(s.stage_i, 4, s.sel, full, R - 1);
        const bt::Tensor ids = bt::Tensor::view(dev, s.sel.data, n, 1, bt::Dtype::INT32);
        bt::gather_rows(s.K[li], ids, s.kg);
        bt::gather_rows(s.V[li], ids, s.vg);
        bt::flash_attention_decode_len(s.qn, s.kg, s.vg, static_cast<const int32_t*>(s.stage_i.data) + 3, a.n_q,
                                       a.n_kv, s.attn);
    } else if (s.sparse) {
        bt::attention_indexed(s.qn, s.K[li], s.V[li], s.sel, a.n_q, a.n_kv, s.attn);
    } else if (mode == Mode::Prefill) {
        bt::flash_attention_decode(s.qn, s.K[li], s.V[li], s.len + L, a.n_q, a.n_kv, s.attn);
    } else {
        bt::flash_attention_decode_len(s.qn, s.K[li], s.V[li], static_cast<const int32_t*>(s.stage_i.data) + 1,
                                       a.n_q, a.n_kv, s.attn);
    }
    lin(lw.gate, s.x, s.g);
    bt::sigmoid_forward(s.g, s.g);
    bt::mul_inplace(s.attn, s.g);
    lin(lw.o, s.attn, s.o);
}

void Hybrid::linear_attention(HyState& s, const HyLayer& lw, std::size_t li, int L) {
    const int KD = a.lk_heads * a.lk_dim, VD = a.lv_heads * a.lv_dim, C = 2 * KD + VD;
    const int KV = a.lv_heads * a.lk_dim, rep = a.lv_heads / a.lk_heads;
    lin(lw.qkv, s.x, s.lqkv);
    bt::cast(s.lqkv, s.lqkv32, bt::Dtype::FP32);
    conv_rows(s.lqkv32, lw.conv, C, a.conv_k, 1, L, s.conv[li], s.lncl, s.pcv, s.lconv);
    bt::silu_forward(s.lconv, s.lconv);
    // q and k one head per row, each v-head's k-head (hk serves v-heads
    // hk*rep .. hk*rep+rep-1) gathered from the conv's rows of lk_dim
    if (s.lrep_rows != L) {
        const int per = C / a.lk_dim;
        std::vector<int32_t> qi(static_cast<std::size_t>(L) * a.lv_heads), ki(qi.size());
        for (int l = 0; l < L; ++l)
            for (int hv = 0; hv < a.lv_heads; ++hv) {
                qi[static_cast<std::size_t>(l) * a.lv_heads + hv] = l * per + hv / rep;
                ki[static_cast<std::size_t>(l) * a.lv_heads + hv] = l * per + a.lk_heads + hv / rep;
            }
        s.lqi = bt::Tensor::from_raw_bytes_on(dev, qi.data(), L * a.lv_heads, 1, bt::Dtype::INT32, qi.size() * 4);
        s.lki = bt::Tensor::from_raw_bytes_on(dev, ki.data(), L * a.lv_heads, 1, bt::Dtype::INT32, ki.size() * 4);
        s.lrep_rows = L;
    }
    const bt::Tensor heads = bt::Tensor::view(dev, s.lconv.data, L * (C / a.lk_dim), a.lk_dim, bt::Dtype::FP32);
    for (auto [idx, out] : {std::pair{&s.lqi, &s.lqe}, std::pair{&s.lki, &s.lke}}) {
        brolm::detail::resize_like(*out, L, KV, bt::Dtype::FP32, dev);
        bt::Tensor rows = bt::Tensor::view(dev, out->data, L * a.lv_heads, a.lk_dim, bt::Dtype::FP32);
        bt::gather_rows(heads, *idx, rows);
    }
    brolm::detail::resize_like(s.lv, L, VD, bt::Dtype::FP32, dev);
    bt::copy_d2d_strided(s.lconv, 2 * KD, C, s.lv, 0, VD, VD, L);
    bt::l2_norm_forward(s.lqe, a.lk_dim, a.lv_heads, 1e-6f, s.lqe);
    bt::l2_norm_forward(s.lke, a.lk_dim, a.lv_heads, 1e-6f, s.lke);
    bt::scale_inplace(s.lqe, 1.0f / std::sqrt(static_cast<float>(a.lk_dim)));
    const bt::Tensor* qr = &s.lqe;
    const bt::Tensor* kr = &s.lke;
    lin(lw.a, s.x, s.la, &lw.dt_bias);  // a_raw = a + dt_bias
    bt::cast(s.la, s.la32, bt::Dtype::FP32);
    lin(lw.b, s.x, s.lb);
    bt::cast(s.lb, s.lb32, bt::Dtype::FP32);
    const bt::Tensor logA = bt::Tensor::view(dev, lw.A_log.data, a.lv_heads, 1, bt::Dtype::FP32);
    if (L == 1)
        bt::gated_delta_rule_step(*qr, *kr, s.lv, s.la32, s.lb32, logA, a.lv_heads, a.lk_dim, a.lv_dim, s.rec[li], s.lO);
    else
        bt::gated_delta_rule_chunked(*qr, *kr, s.lv, s.la32, s.lb32, logA, a.lv_heads, a.lk_dim, a.lv_dim, s.rec[li],
                                     s.lO);
    const bt::Tensor ov = bt::Tensor::view(dev, s.lO.data, L * a.lv_heads, a.lv_dim, bt::Dtype::FP32);
    bt::rms_norm_forward(ov, lw.norm, a.eps, s.lOn);
    s.lOn.rows = L;
    s.lOn.cols = VD;
    lin(lw.z, s.x, s.lz);
    bt::cast(s.lz, s.lz32, bt::Dtype::FP32);
    if (a.norm_gate_sigmoid) bt::sigmoid_forward(s.lz32, s.lz32);
    else bt::silu_forward(s.lz32, s.lz32);
    bt::mul_inplace(s.lOn, s.lz32);
    bt::cast(s.lOn, s.lo16, dt);
    lin(lw.out, s.lo16, s.o);
}

void Hybrid::experts(HyState& s, const HyLayer& lw, int L) {
    (void)L;
    lin(lw.router, s.x, s.rl);
    bt::cast(s.rl, s.rl32, bt::Dtype::FP32);
    bt::moe_route(s.rl32, a.E, a.topk, a.norm_topk, s.idx, s.wt);
    bt::moe_linear(lw.gate_up, a.E + 1, s.idx, s.x, true, s.y1);
    bt::moe_linear(lw.down, a.E + 1, s.idx, s.y1, false, s.y2);
    bt::moe_combine(s.y2, s.wt, s.o);
}

void Hybrid::ple_layer(HyState& s, const HyPle& p, std::size_t pi, int L, const bt::Tensor& rows) {
    const int SH = a.S * a.H;
    bt::cast(rows, s.pe, dt);
    lin(p.key, s.pe, s.pk);
    bt::hyper_norm(s.pk, p.norm_key, a.H, a.eps, dt, s.pkn);
    lin(p.value, s.pe, s.pv);
    bt::hyper_norm(s.h, p.norm_query, a.H, a.eps, dt, s.pqn);
    bt::ple_gate(s.pkn, s.pqn, s.pv, a.S, s.pg);
    bt::hyper_norm(s.pg, p.norm_conv, a.H, a.eps, bt::Dtype::FP32, s.pgn);
    conv_rows(s.pgn, p.conv, SH, a.ple_conv_k, a.ngram, L, s.ple_conv[pi], s.pncl, s.pcv, s.pseq);
    bt::silu_forward(s.pseq, s.pseq);
    bt::cast(s.pg, s.pg32, bt::Dtype::FP32);
    bt::add_inplace(s.h, s.pg32);
    bt::add_inplace(s.h, s.pseq);
}

void Hybrid::run(HyState& s, const bt::Tensor& in, int L, Mode mode) {
    const int H = a.H, SH = a.S * a.H, P = a.ple_dim;
    brolm::detail::resize_like(s.h, L, SH, bt::Dtype::FP32, dev);
    for (int st = 0; st < a.S; ++st) bt::copy_d2d_strided(in, 0, H, s.h, st * H, SH, H, L);
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const HyLayer& lw = layers[li];
        if (lw.ple >= 0) {
            const std::size_t pi = static_cast<std::size_t>(lw.ple);
            ple_layer(s, ple[pi], pi, L, flat_view(in, static_cast<std::size_t>(L) * (H + pi * P), L, P));
        }
        hyper_in(s, lw.ahc, true);
        if (lw.full) attention(s, lw, li, L, mode);
        else linear_attention(s, lw, li, L);
        bt::hyper_inject(s.h, s.o, s.inj, a.S);
        hyper_in(s, lw.mhc, true);
        experts(s, lw, L);
        bt::hyper_inject(s.h, s.o, s.inj, a.S);
    }
    hyper_in(s, mixer, false);
}

void Hybrid::forward(HyState& s, const int32_t* ids, int L, bool last_only, bt::Tensor& logits,
                     bt::Tensor* hidden) {
    if (L <= 0) fail("forward: L must be positive");
    if (s.len + L > s.max_seq) fail("forward: the cache is full (allocate_cache / make_state larger)");
    if (L == 1 && !hidden && bt::graph_capture_available(dev)) {
        step(s, ids, logits);
        return;
    }
    bt::Tensor all_logits, all_hidden;
    for (int c0 = 0; c0 < L; c0 += kChunk) {
        const int n = std::min(kChunk, L - c0);
        const bool last_chunk = c0 + n == L;
        std::vector<float> rows;
        host_rows(s, ids + c0, n, rows);
        s.emb = bt::Tensor::from_host_on(dev, rows.data(), 1, static_cast<int>(rows.size()));
        ensure_rope(s.len + n);
        s.cos_cur = impl::row_view(cos_all, s.len, n);
        s.sin_cur = impl::row_view(sin_all, s.len, n);
        indexer_tables(s, n, Mode::Prefill);
        s.captured = false;  // the step graph holds this scratch's old buffers
        s.graph = bt::CudaGraph{};
        run(s, s.emb, n, Mode::Prefill);
        s.len += n;
        if (hidden) {
            if (c0 == 0) all_hidden = bt::Tensor::empty_on(dev, L, a.H, dt);
            bt::copy_d2d(s.x, 0, all_hidden, c0 * a.H, n * a.H);
        }
        if (last_only) {
            if (last_chunk) lin(lm_head, impl::row_view(s.x, n - 1, 1), logits);
        } else {
            bt::Tensor part;
            lin(lm_head, s.x, part);
            if (c0 == 0) all_logits = bt::Tensor::empty_on(dev, L, a.vocab, part.dtype);
            bt::copy_d2d(part, 0, all_logits, c0 * a.vocab, n * a.vocab);
        }
    }
    if (!last_only) logits = std::move(all_logits);
    if (hidden) *hidden = std::move(all_hidden);
}

void Hybrid::step(HyState& s, const int32_t* tok, bt::Tensor& logits) {
    const int pos = s.len, half = a.hd / 2;
    std::vector<float> rows;
    host_rows(s, tok, 1, rows);
    s.stage_f.copy_from_host_raw(rows.data(), rows.size() * sizeof(float));
    const int R = std::max(1, a.ix_ratio), cg = (pos + 1) / R;
    std::vector<int32_t> si = {pos, pos + 1, pos / R, a.ix_budget / R * R + (pos + 1) % R};
    for (int t = 0; t < R - 1; ++t) si.push_back(std::min(cg * R + t, pos));
    s.stage_i.copy_from_host_raw(si.data(), si.size() * sizeof(int32_t));
    ensure_rope(pos + 1);
    bt::copy_d2d(cos_all, pos * half, s.cos_t, 0, half);
    bt::copy_d2d(sin_all, pos * half, s.sin_t, 0, half);
    // views, not copies (Tensor's copy-assign deep-copies): the graph reads
    // the staged tables each replay
    s.cos_cur = bt::Tensor::view(dev, s.cos_t.data, 1, half, bt::Dtype::FP32);
    s.sin_cur = bt::Tensor::view(dev, s.sin_t.data, 1, half, bt::Dtype::FP32);
    indexer_tables(s, 1, Mode::Step);
    if (s.captured && s.graph_sparse != s.sparse) s.captured = false;
    s.graph_sparse = s.sparse;
    auto body = [&] {
        run(s, s.stage_f, 1, Mode::Step);
        lin(lm_head, s.x, s.logits);
    };
    if (!s.captured) {
        body();  // sizes every buffer, and is this token's step
        bt::sync_all();
        bt::CudaGraphCapture cap(dev);
        body();
        s.graph = cap.finish();
        s.captured = true;
    } else {
        s.graph.launch();
    }
    brolm::detail::resize_like(logits, 1, a.vocab, s.logits.dtype, dev);
    bt::copy_d2d(s.logits, 0, logits, 0, a.vocab);
    s.len += 1;
}

}  // namespace brolm::hf
