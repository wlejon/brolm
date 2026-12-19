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
// maximum batch size for one-window speculative rollback checkpointing
constexpr int kSpecMaxL = 16;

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
    s.snap_conv.resize(n);
    s.snap_rec.resize(n);
    s.spec_lqkv32.resize(n);
    s.spec_lab32.resize(n);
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
    s.snap_ple_conv.resize(ple.size());
    s.spec_pgn.resize(ple.size());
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
    s.placed = false;
    s.delta = 0;
    s.marks.clear();
    s.spec_base_len = -1;
    s.spec_len = -1;
}

void Hybrid::ensure_lrep(HyState& s, int L) const {
    if (s.lrep_rows == L) return;
    const int KD = a.lk_heads * a.lk_dim, VD = a.lv_heads * a.lv_dim, C = 2 * KD + VD;
    const int rep = a.lv_heads / a.lk_heads;
    const int per = C / a.lk_dim;
    const std::size_t nh = static_cast<std::size_t>(L) * a.lv_heads;
    std::vector<int32_t> qki(2 * nh);
    for (int l = 0; l < L; ++l)
        for (int hv = 0; hv < a.lv_heads; ++hv) {
            const std::size_t at = static_cast<std::size_t>(l) * a.lv_heads + hv;
            qki[at] = l * per + hv / rep;
            qki[nh + at] = l * per + a.lk_heads + hv / rep;
        }
    s.lqki = bt::Tensor::from_raw_bytes_on(dev, qki.data(), 2 * L * a.lv_heads, 1, bt::Dtype::INT32, qki.size() * 4);
    s.lrep_rows = L;
}

void Hybrid::truncate_window(HyState& s, int len) const {
    if (s.spec_base_len < 0 || len < s.spec_base_len || len > s.spec_len) {
        fail("truncate: a hybrid model's state goes back only to a mark, within the last speculative window, or to empty");
    }
    const int keep = len - s.spec_base_len;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].full) continue;
        bt::copy_d2d(s.snap_conv[i], 0, s.conv[i], 0, s.conv[i].size());
        bt::copy_d2d(s.snap_rec[i], 0, s.rec[i], 0, s.rec[i].size());
    }
    for (std::size_t pi = 0; pi < ple.size(); ++pi) {
        bt::copy_d2d(s.snap_ple_conv[pi], 0, s.ple_conv[pi], 0, s.ple_conv[pi].size());
    }
    if (!s.ctx.empty()) {
        std::vector<int32_t> hist = s.spec_ctx;
        hist.insert(hist.end(), s.spec_ids.begin(), s.spec_ids.begin() + keep);
        s.ctx.assign(hist.end() - static_cast<std::ptrdiff_t>(s.ctx.size()), hist.end());
    }
    if (keep > 0) {
        const int SH = a.S * a.H;
        for (std::size_t pi = 0; pi < ple.size(); ++pi) {
            conv_rows(impl::row_view(s.spec_pgn[pi], 0, keep), ple[pi].conv, SH, a.ple_conv_k, a.ngram, keep,
                      s.ple_conv[pi], s.pncl, s.pcv, s.pseq);
        }
        const int KD = a.lk_heads * a.lk_dim, VD = a.lv_heads * a.lv_dim, C = 2 * KD + VD;
        const int KV = a.lv_heads * a.lk_dim;
        ensure_lrep(s, keep);
        for (std::size_t li = 0; li < layers.size(); ++li) {
            if (layers[li].full) continue;
            const HyLayer& lw = layers[li];
            conv_rows(impl::row_view(s.spec_lqkv32[li], 0, keep), lw.conv, C, a.conv_k, 1, keep, s.conv[li], s.lncl,
                      s.pcv, s.lconv);
            bt::silu_forward(s.lconv, s.lconv);
            const bt::Tensor heads =
                bt::Tensor::view(dev, s.lconv.data, keep * (C / a.lk_dim), a.lk_dim, bt::Dtype::FP32);
            brolm::detail::resize_like(s.lqke, 2 * keep, KV, bt::Dtype::FP32, dev);
            bt::Tensor qk_rows = bt::Tensor::view(dev, s.lqke.data, 2 * keep * a.lv_heads, a.lk_dim, bt::Dtype::FP32);
            bt::gather_rows(heads, s.lqki, qk_rows);
            bt::Tensor lv_v;
            if (keep == 1) {
                lv_v = flat_view(s.lconv, 2 * KD, 1, VD);
            } else {
                brolm::detail::resize_like(s.lv, keep, VD, bt::Dtype::FP32, dev);
                bt::copy_d2d_strided(s.lconv, 2 * KD, C, s.lv, 0, VD, VD, keep);
                lv_v = flat_view(s.lv, 0, keep, VD);
            }
            bt::l2_norm_forward(s.lqke, a.lk_dim, a.lv_heads, 1e-6f, s.lqke);
            bt::Tensor qr = flat_view(s.lqke, 0, keep, KV);
            bt::Tensor kr = flat_view(s.lqke, static_cast<std::size_t>(keep) * KV, keep, KV);
            bt::scale_inplace(qr, 1.0f / std::sqrt(static_cast<float>(a.lk_dim)));
            const bt::Tensor lab_k = impl::row_view(s.spec_lab32[li], 0, keep);
            bt::Tensor la32_v, lb32_v;
            if (keep == 1) {
                la32_v = flat_view(lab_k, 0, 1, a.lv_heads);
                lb32_v = flat_view(lab_k, a.lv_heads, 1, a.lv_heads);
            } else {
                brolm::detail::resize_like(s.la32, keep, a.lv_heads, bt::Dtype::FP32, dev);
                brolm::detail::resize_like(s.lb32, keep, a.lv_heads, bt::Dtype::FP32, dev);
                bt::copy_d2d_strided(lab_k, 0, 2 * a.lv_heads, s.la32, 0, a.lv_heads, a.lv_heads, keep);
                bt::copy_d2d_strided(lab_k, a.lv_heads, 2 * a.lv_heads, s.lb32, 0, a.lv_heads, a.lv_heads, keep);
                la32_v = flat_view(s.la32, 0, keep, a.lv_heads);
                lb32_v = flat_view(s.lb32, 0, keep, a.lv_heads);
            }
            const bt::Tensor logA = bt::Tensor::view(dev, lw.A_log.data, a.lv_heads, 1, bt::Dtype::FP32);
            if (keep == 1)
                bt::gated_delta_rule_step(qr, kr, lv_v, la32_v, lb32_v, logA, a.lv_heads, a.lk_dim, a.lv_dim,
                                          s.rec[li], s.lO);
            else
                bt::gated_delta_rule_chunked(qr, kr, lv_v, la32_v, lb32_v, logA, a.lv_heads, a.lk_dim, a.lv_dim,
                                             s.rec[li], s.lO);
        }
    }
    s.len = len;
    s.spec_len = len;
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
    const int QD = a.n_q * a.hd, KVD = a.n_kv * a.hd, IX = a.ix_heads > 0 ? a.ix_hd : 0;
    const int W = 2 * QD + 2 * KVD + IX;
    lin(lw.qgkvi, s.x, s.qgkvi);
    bt::Tensor qv, gv, kv, vv, ikv;
    if (L == 1) {
        qv = flat_view(s.qgkvi, 0, 1, QD);
        gv = flat_view(s.qgkvi, QD, 1, QD);
        kv = flat_view(s.qgkvi, 2 * QD, 1, KVD);
        vv = flat_view(s.qgkvi, 2 * QD + KVD, 1, KVD);
        if (IX > 0) ikv = flat_view(s.qgkvi, 2 * QD + 2 * KVD, 1, IX);
    } else {
        brolm::detail::resize_like(s.q, L, QD, dt, dev);
        brolm::detail::resize_like(s.g, L, QD, dt, dev);
        brolm::detail::resize_like(s.k, L, KVD, dt, dev);
        brolm::detail::resize_like(s.v, L, KVD, dt, dev);
        bt::copy_d2d_strided(s.qgkvi, 0, W, s.q, 0, QD, QD, L);
        bt::copy_d2d_strided(s.qgkvi, QD, W, s.g, 0, QD, QD, L);
        bt::copy_d2d_strided(s.qgkvi, 2 * QD, W, s.k, 0, KVD, KVD, L);
        bt::copy_d2d_strided(s.qgkvi, 2 * QD + KVD, W, s.v, 0, KVD, KVD, L);
        qv = flat_view(s.q, 0, L, QD);
        gv = flat_view(s.g, 0, L, QD);
        kv = flat_view(s.k, 0, L, KVD);
        vv = flat_view(s.v, 0, L, KVD);
        if (IX > 0) {
            brolm::detail::resize_like(s.ik, L, IX, dt, dev);
            bt::copy_d2d_strided(s.qgkvi, 2 * QD + 2 * KVD, W, s.ik, 0, IX, IX, L);
            ikv = flat_view(s.ik, 0, L, IX);
        }
    }
    headnorm(qv, a.n_q, a.hd, lw.q_norm, a.eps, s.qn);
    bt::rope_apply(s.qn, s.cos_cur, s.sin_cur, a.hd, a.n_q, s.qn);
    headnorm(kv, a.n_kv, a.hd, lw.k_norm, a.eps, s.kn);
    bt::rope_apply(s.kn, s.cos_cur, s.sin_cur, a.hd, a.n_kv, s.kn);
    if (mode == Mode::Prefill) {
        bt::kv_cache_append(s.kn, vv, s.len, s.K[li], s.V[li]);
    } else {
        const bt::Tensor row = flat_view(s.stage_i, 0, 1, 1);
        bt::scatter_rows(s.kn, row, s.K[li]);
        bt::scatter_rows(vv, row, s.V[li]);
    }
    if (a.ix_heads > 0) indexer(s, lw, li, L, mode, ikv);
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
    bt::sigmoid_forward(gv, gv);
    bt::mul_inplace(s.attn, gv);
    lin(lw.o, s.attn, s.o);
}

void Hybrid::linear_attention(HyState& s, const HyLayer& lw, std::size_t li, int L, bool record_spec) {
    const int KD = a.lk_heads * a.lk_dim, VD = a.lv_heads * a.lv_dim, C = 2 * KD + VD;
    const int KV = a.lv_heads * a.lk_dim;
    lin(lw.qkvz, s.x, s.lqkvz);
    bt::Tensor qkv_v, z_v;
    if (L == 1) {
        qkv_v = flat_view(s.lqkvz, 0, 1, C);
        z_v = flat_view(s.lqkvz, C, 1, VD);
    } else {
        brolm::detail::resize_like(s.lqkv, L, C, dt, dev);
        brolm::detail::resize_like(s.lz, L, VD, dt, dev);
        bt::copy_d2d_strided(s.lqkvz, 0, C + VD, s.lqkv, 0, C, C, L);
        bt::copy_d2d_strided(s.lqkvz, C, C + VD, s.lz, 0, VD, VD, L);
        qkv_v = flat_view(s.lqkv, 0, L, C);
        z_v = flat_view(s.lz, 0, L, VD);
    }
    bt::cast(qkv_v, s.lqkv32, bt::Dtype::FP32);
    if (record_spec) {
        brolm::detail::resize_like(s.spec_lqkv32[li], L, C, bt::Dtype::FP32, dev);
        bt::copy_d2d(s.lqkv32, 0, s.spec_lqkv32[li], 0, L * C);
    }
    conv_rows(s.lqkv32, lw.conv, C, a.conv_k, 1, L, s.conv[li], s.lncl, s.pcv, s.lconv);
    bt::silu_forward(s.lconv, s.lconv);
    // q and k one head per row, each v-head's k-head (hk serves v-heads
    // hk*rep .. hk*rep+rep-1) gathered together from the conv's rows of lk_dim
    ensure_lrep(s, L);
    const bt::Tensor heads = bt::Tensor::view(dev, s.lconv.data, L * (C / a.lk_dim), a.lk_dim, bt::Dtype::FP32);
    brolm::detail::resize_like(s.lqke, 2 * L, KV, bt::Dtype::FP32, dev);
    bt::Tensor qk_rows = bt::Tensor::view(dev, s.lqke.data, 2 * L * a.lv_heads, a.lk_dim, bt::Dtype::FP32);
    bt::gather_rows(heads, s.lqki, qk_rows);
    bt::Tensor lv_v;
    if (L == 1) {
        lv_v = flat_view(s.lconv, 2 * KD, 1, VD);
    } else {
        brolm::detail::resize_like(s.lv, L, VD, bt::Dtype::FP32, dev);
        bt::copy_d2d_strided(s.lconv, 2 * KD, C, s.lv, 0, VD, VD, L);
        lv_v = flat_view(s.lv, 0, L, VD);
    }
    bt::l2_norm_forward(s.lqke, a.lk_dim, a.lv_heads, 1e-6f, s.lqke);
    bt::Tensor qr = flat_view(s.lqke, 0, L, KV);
    bt::Tensor kr = flat_view(s.lqke, static_cast<std::size_t>(L) * KV, L, KV);
    bt::scale_inplace(qr, 1.0f / std::sqrt(static_cast<float>(a.lk_dim)));
    lin(lw.ab, s.x, s.lab, &lw.ab_bias);  // [a + dt_bias, b]
    bt::cast(s.lab, s.lab32, bt::Dtype::FP32);
    if (record_spec) {
        brolm::detail::resize_like(s.spec_lab32[li], L, 2 * a.lv_heads, bt::Dtype::FP32, dev);
        bt::copy_d2d(s.lab32, 0, s.spec_lab32[li], 0, L * 2 * a.lv_heads);
    }
    bt::Tensor la32_v, lb32_v;
    if (L == 1) {
        la32_v = flat_view(s.lab32, 0, 1, a.lv_heads);
        lb32_v = flat_view(s.lab32, a.lv_heads, 1, a.lv_heads);
    } else {
        brolm::detail::resize_like(s.la32, L, a.lv_heads, bt::Dtype::FP32, dev);
        brolm::detail::resize_like(s.lb32, L, a.lv_heads, bt::Dtype::FP32, dev);
        bt::copy_d2d_strided(s.lab32, 0, 2 * a.lv_heads, s.la32, 0, a.lv_heads, a.lv_heads, L);
        bt::copy_d2d_strided(s.lab32, a.lv_heads, 2 * a.lv_heads, s.lb32, 0, a.lv_heads, a.lv_heads, L);
        la32_v = flat_view(s.la32, 0, L, a.lv_heads);
        lb32_v = flat_view(s.lb32, 0, L, a.lv_heads);
    }
    const bt::Tensor logA = bt::Tensor::view(dev, lw.A_log.data, a.lv_heads, 1, bt::Dtype::FP32);
    if (L == 1)
        bt::gated_delta_rule_step(qr, kr, lv_v, la32_v, lb32_v, logA, a.lv_heads, a.lk_dim, a.lv_dim, s.rec[li], s.lO);
    else
        bt::gated_delta_rule_chunked(qr, kr, lv_v, la32_v, lb32_v, logA, a.lv_heads, a.lk_dim, a.lv_dim, s.rec[li],
                                     s.lO);
    const bt::Tensor ov = bt::Tensor::view(dev, s.lO.data, L * a.lv_heads, a.lv_dim, bt::Dtype::FP32);
    bt::rms_norm_forward(ov, lw.norm, a.eps, s.lOn);
    s.lOn.rows = L;
    s.lOn.cols = VD;
    bt::cast(z_v, s.lz32, bt::Dtype::FP32);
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

void Hybrid::ple_layer(HyState& s, const HyPle& p, std::size_t pi, int L, const bt::Tensor& rows,
                       bool record_spec) {
    const int SH = a.S * a.H;
    bt::cast(rows, s.pe, dt);
    lin(p.key, s.pe, s.pk);
    bt::hyper_norm(s.pk, p.norm_key, a.H, a.eps, dt, s.pkn);
    lin(p.value, s.pe, s.pv);
    bt::hyper_norm(s.h, p.norm_query, a.H, a.eps, dt, s.pqn);
    bt::ple_gate(s.pkn, s.pqn, s.pv, a.S, s.pg);
    bt::hyper_norm(s.pg, p.norm_conv, a.H, a.eps, bt::Dtype::FP32, s.pgn);
    if (record_spec) {
        brolm::detail::resize_like(s.spec_pgn[pi], L, SH, bt::Dtype::FP32, dev);
        bt::copy_d2d(s.pgn, 0, s.spec_pgn[pi], 0, L * SH);
    }
    conv_rows(s.pgn, p.conv, SH, a.ple_conv_k, a.ngram, L, s.ple_conv[pi], s.pncl, s.pcv, s.pseq);
    bt::silu_forward(s.pseq, s.pseq);
    bt::cast(s.pg, s.pg32, bt::Dtype::FP32);
    bt::add_inplace(s.h, s.pg32);
    bt::add_inplace(s.h, s.pseq);
}

void Hybrid::run(HyState& s, const bt::Tensor& in, int L, Mode mode, bool record_spec, bool capture_streams) {
    const int H = a.H, SH = a.S * a.H, P = a.ple_dim;
    brolm::detail::resize_like(s.h, L, SH, bt::Dtype::FP32, dev);
    for (int st = 0; st < a.S; ++st) bt::copy_d2d_strided(in, 0, H, s.h, st * H, SH, H, L);
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const HyLayer& lw = layers[li];
        if (lw.ple >= 0) {
            const std::size_t pi = static_cast<std::size_t>(lw.ple);
            ple_layer(s, ple[pi], pi, L, flat_view(in, static_cast<std::size_t>(L) * (H + pi * P), L, P),
                      record_spec);
        }
        hyper_in(s, lw.ahc, true);
        if (lw.full) attention(s, lw, li, L, mode);
        else linear_attention(s, lw, li, L, record_spec);
        bt::hyper_inject(s.h, s.o, s.inj, a.S);
        hyper_in(s, lw.mhc, true);
        experts(s, lw, L);
        bt::hyper_inject(s.h, s.o, s.inj, a.S);
    }
    if (capture_streams) {
        brolm::detail::resize_like(s.h_pre_mixer, L, SH, bt::Dtype::FP32, dev);
        bt::copy_d2d(s.h, 0, s.h_pre_mixer, 0, L * SH);
    }
    hyper_in(s, mixer, false);
}

void Hybrid::forward(HyState& s, const int32_t* ids, int L, bool last_only, bt::Tensor& logits,
                     bt::Tensor* hidden, bool capture_streams, const HyPictures* pics) {
    if (L <= 0) fail("forward: L must be positive");
    if (s.len + L > s.max_seq) fail("forward: the cache is full (allocate_cache / make_state larger)");
    if (pics && (!last_only || static_cast<int>(pics->t.size()) != L || pics->h.size() != pics->t.size() ||
                 pics->w.size() != pics->t.size() || pics->at.size() != pics->rows.size()))
        fail("forward: pictures come with a position for every row, and the last row's logits only");
    if (L == 1 && last_only && !pics && bt::graph_capture_available(dev)) {
        step(s, ids, logits, hidden, capture_streams);
        return;
    }
    const bool record_spec = !last_only && L <= kSpecMaxL;
    if (record_spec) {
        s.spec_base_len = s.len;
        s.spec_len = s.len + L;
        s.spec_ctx = s.ctx;
        s.spec_ids.assign(ids, ids + L);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (layers[i].full) continue;
            brolm::detail::resize_like(s.snap_conv[i], s.conv[i].rows, s.conv[i].cols, bt::Dtype::FP32, dev);
            bt::copy_d2d(s.conv[i], 0, s.snap_conv[i], 0, s.conv[i].size());
            brolm::detail::resize_like(s.snap_rec[i], s.rec[i].rows, s.rec[i].cols, bt::Dtype::FP32, dev);
            bt::copy_d2d(s.rec[i], 0, s.snap_rec[i], 0, s.rec[i].size());
        }
        for (std::size_t pi = 0; pi < ple.size(); ++pi) {
            brolm::detail::resize_like(s.snap_ple_conv[pi], s.ple_conv[pi].rows, s.ple_conv[pi].cols, bt::Dtype::FP32,
                                       dev);
            bt::copy_d2d(s.ple_conv[pi], 0, s.snap_ple_conv[pi], 0, s.ple_conv[pi].size());
        }
    } else {
        s.spec_base_len = -1;
        s.spec_len = -1;
    }
    bt::Tensor all_logits, all_hidden;
    for (int c0 = 0; c0 < L; c0 += kChunk) {
        const int n = std::min(kChunk, L - c0);
        const bool last_chunk = c0 + n == L;
        std::vector<float> rows;
        host_rows(s, ids + c0, n, rows);
        if (pics)
            for (std::size_t i = 0; i < pics->at.size(); ++i) {
                const int r = pics->at[i] - c0;
                if (r >= 0 && r < n)
                    std::copy_n(pics->rows[i], a.H, rows.begin() + static_cast<std::ptrdiff_t>(r) * a.H);
            }
        s.emb = bt::Tensor::from_host_on(dev, rows.data(), 1, static_cast<int>(rows.size()));
        place(s, n, pics, c0);
        s.cos_cur = impl::row_view(cos_rows(s), s.len, n);
        s.sin_cur = impl::row_view(sin_rows(s), s.len, n);
        indexer_tables(s, n, Mode::Prefill);
        s.captured = false;  // the step graph holds this scratch's old buffers
        s.graph = bt::CudaGraph{};
        run(s, s.emb, n, Mode::Prefill, record_spec, hidden != nullptr && capture_streams);
        s.len += n;
        if (hidden) {
            if (capture_streams) {
                const int SH = a.S * a.H;
                if (c0 == 0) all_hidden = bt::Tensor::empty_on(dev, L, SH, bt::Dtype::FP32);
                bt::copy_d2d(s.h_pre_mixer, 0, all_hidden, c0 * SH, n * SH);
            } else {
                if (c0 == 0) all_hidden = bt::Tensor::empty_on(dev, L, a.H, dt);
                bt::copy_d2d(s.x, 0, all_hidden, c0 * a.H, n * a.H);
            }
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
    if (pics) {
        int32_t top = 0;
        for (const auto* ax : {&pics->t, &pics->h, &pics->w}) top = std::max(top, *std::max_element(ax->begin(), ax->end()));
        s.delta = top + 1 - s.len;
    }
    if (!last_only) logits = std::move(all_logits);
    if (hidden) *hidden = std::move(all_hidden);
}

void Hybrid::step(HyState& s, const int32_t* tok, bt::Tensor& logits, bt::Tensor* hidden,
                  bool capture_streams) {
    s.spec_base_len = -1;
    s.spec_len = -1;
    const int pos = s.len, half = a.hd / 2;
    std::vector<float> rows;
    host_rows(s, tok, 1, rows);
    s.stage_f.copy_from_host_raw(rows.data(), rows.size() * sizeof(float));
    const int R = std::max(1, a.ix_ratio), cg = (pos + 1) / R;
    std::vector<int32_t> si = {pos, pos + 1, pos / R, a.ix_budget / R * R + (pos + 1) % R};
    for (int t = 0; t < R - 1; ++t) si.push_back(std::min(cg * R + t, pos));
    s.stage_i.copy_from_host_raw(si.data(), si.size() * sizeof(int32_t));
    place(s, 1, nullptr, 0);
    bt::copy_d2d(cos_rows(s), pos * half, s.cos_t, 0, half);
    bt::copy_d2d(sin_rows(s), pos * half, s.sin_t, 0, half);
    // views, not copies (Tensor's copy-assign deep-copies): the graph reads
    // the staged tables each replay
    s.cos_cur = bt::Tensor::view(dev, s.cos_t.data, 1, half, bt::Dtype::FP32);
    s.sin_cur = bt::Tensor::view(dev, s.sin_t.data, 1, half, bt::Dtype::FP32);
    indexer_tables(s, 1, Mode::Step);
    if (s.captured && s.graph_sparse != s.sparse) s.captured = false;
    s.graph_sparse = s.sparse;
    auto body = [&] {
        run(s, s.stage_f, 1, Mode::Step, false, false);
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
    if (hidden) {
        if (capture_streams) {
            const int SH = a.S * a.H;
            brolm::detail::resize_like(*hidden, 1, SH, bt::Dtype::FP32, dev);
            bt::copy_d2d(s.h, 0, *hidden, 0, SH);
        } else {
            brolm::detail::resize_like(*hidden, 1, a.H, s.x.dtype, dev);
            bt::copy_d2d(s.x, 0, *hidden, 0, a.H);
        }
    }
    s.len += 1;
}

}  // namespace brolm::hf
