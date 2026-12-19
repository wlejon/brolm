// brolm::hf's hybrid stack — the QSA indexer of the full-attention layers.
//
// Every `ratio` tokens form a group whose key is the mean of the tokens'
// index keys, RMS-normed and rotated to the group's first position. A query
// scores each complete group by the sum over its index heads of
// relu(q_h . k_g) / sqrt(ix_hd), attends the `budget / ratio` best groups and
// its own unfinished group, and so all of its context while at most that
// many groups are complete (a prefill then takes the dense path). The decode
// step always selects, so one captured graph serves every length.

#include "hf_hybrid.h"

#include <algorithm>
#include <cmath>

namespace brolm::hf {

using namespace impl;
using hy::flat_view;
using hy::headnorm;
using hy::lin;

namespace {

// Scores are computed for this many (row, head, group) triples at a time.
constexpr long long kScoreBlock = 1LL << 26;

bt::Tensor int_at(const bt::Tensor& t, int i) {
    return bt::Tensor::view(t.device, static_cast<int32_t*>(t.data) + i, 1, 1, bt::Dtype::INT32);
}

}  // namespace

void Hybrid::indexer_tables(HyState& s, int L, Mode mode) {
    if (a.ix_heads == 0) {
        s.sparse = false;
        return;
    }
    const int R = a.ix_ratio, half = a.hd / 2, ih = a.ix_hd / 2;
    const bt::Tensor &cos_of = cos_rows(s), &sin_of = sin_rows(s);
    if (mode == Mode::Step) {
        const int g = s.len / R;
        for (bt::Tensor* t : {&s.icos, &s.isin, &s.gcos, &s.gsin})
            brolm::detail::resize_like(*t, 1, ih, bt::Dtype::FP32, dev);
        bt::copy_d2d(cos_of, s.len * half, s.icos, 0, ih);
        bt::copy_d2d(sin_of, s.len * half, s.isin, 0, ih);
        bt::copy_d2d(cos_of, g * R * half, s.gcos, 0, ih);
        bt::copy_d2d(sin_of, g * R * half, s.gsin, 0, ih);
        s.sparse = (s.len + 1) / R > a.ix_budget / R;
        return;
    }
    const int g0 = s.len / R, g1 = (s.len + L) / R;
    brolm::detail::resize_like(s.icos, L, ih, bt::Dtype::FP32, dev);
    brolm::detail::resize_like(s.isin, L, ih, bt::Dtype::FP32, dev);
    bt::copy_d2d_strided(cos_of, s.len * half, half, s.icos, 0, ih, ih, L);
    bt::copy_d2d_strided(sin_of, s.len * half, half, s.isin, 0, ih, ih, L);
    if (g1 > g0) {
        brolm::detail::resize_like(s.gcos, g1 - g0, ih, bt::Dtype::FP32, dev);
        brolm::detail::resize_like(s.gsin, g1 - g0, ih, bt::Dtype::FP32, dev);
        bt::copy_d2d_strided(cos_of, g0 * R * half, R * half, s.gcos, 0, ih, ih, g1 - g0);
        bt::copy_d2d_strided(sin_of, g0 * R * half, R * half, s.gsin, 0, ih, ih, g1 - g0);
    }
    s.sparse = g1 > a.ix_budget / R;
}

void Hybrid::indexer(HyState& s, const HyLayer& lw, std::size_t li, int L, Mode mode, const bt::Tensor& ik) {
    const int IX = a.ix_hd, NH = a.ix_heads, R = a.ix_ratio, KG = a.ix_budget / R;
    bt::Tensor& raw = s.ixk[li];
    bt::Tensor& grp = s.ixg[li];

    // Append the rows' raw keys (projected alongside q/gate/k/v); compress
    // the groups they complete (the step recompresses its own group,
    // unfinished ones never being read).
    auto compress = [&](const bt::Tensor& rows) {
        lin(ix_mean, rows, s.gm);
        bt::rms_norm_forward(s.gm, lw.ix_kn, a.eps, s.gmn);
        bt::rope_apply(s.gmn, s.gcos, s.gsin, IX, 1, s.gmn);
    };
    if (mode == Mode::Prefill) {
        bt::copy_d2d(ik, 0, raw, s.len * IX, L * IX);
        const int g0 = s.len / R, g1 = (s.len + L) / R;
        if (g1 > g0) {
            compress(flat_view(raw, static_cast<std::size_t>(g0) * R * IX, g1 - g0, R * IX));
            bt::copy_d2d(s.gmn, 0, grp, g0 * IX, (g1 - g0) * IX);
        }
    } else {
        bt::scatter_rows(ik, int_at(s.stage_i, 0), raw);
        const bt::Tensor grouped = bt::Tensor::view(dev, raw.data, raw.rows / R, R * IX, raw.dtype);
        bt::gather_rows(grouped, int_at(s.stage_i, 2), s.gin);
        compress(s.gin);
        bt::scatter_rows(s.gmn, int_at(s.stage_i, 2), grp);
    }
    if (!s.sparse) return;

    // Score the complete groups (masked past them by qsa_select) and select.
    lin(lw.ix_q, s.x, s.iq);
    headnorm(s.iq, NH, IX, lw.ix_qn, a.eps, s.iqn);
    bt::rope_apply(s.iqn, s.icos, s.isin, IX, NH, s.iqn);
    const int G = mode == Mode::Prefill ? (s.len + L) / R : grp.rows;
    const bt::Tensor keys = flat_view(grp, 0, G, IX);
    const int rb = static_cast<int>(std::clamp<long long>(kScoreBlock / (static_cast<long long>(NH) * G), 1, L));
    if (s.wsum.rows < rb || s.wsum.cols != NH) {
        const std::vector<float> w(static_cast<std::size_t>(rb) * NH, 1.0f / std::sqrt(static_cast<float>(IX)));
        s.wsum = bt::Tensor::from_host_on(dev, w.data(), rb, NH);
    }
    const int ncol = KG * R + R - 1;
    brolm::detail::resize_like(s.sel, L, ncol, bt::Dtype::INT32, dev);
    for (int r0 = 0; r0 < L; r0 += rb) {
        const int n = std::min(rb, L - r0);
        lin(keys, flat_view(s.iqn, static_cast<std::size_t>(r0) * NH * IX, n * NH, IX), s.sc);
        bt::relu_forward(s.sc, s.sc);
        bt::moe_combine(s.sc, flat_view(s.wsum, 0, n, NH), s.scs);
        bt::cast(s.scs, s.sc32, bt::Dtype::FP32);
        bt::Tensor pos;
        if (mode == Mode::Prefill) {
            const int32_t p0 = s.len + r0;
            s.pos_d = bt::Tensor::zeros_on(dev, 1, 1, bt::Dtype::INT32);
            s.pos_d.copy_from_host_raw(&p0, sizeof(p0));
            pos = int_at(s.pos_d, 0);
        } else {
            pos = int_at(s.stage_i, 0);
        }
        if (n == L) {
            bt::qsa_select(s.sc32, pos, R, KG, s.sel);
        } else {
            bt::Tensor part;
            bt::qsa_select(s.sc32, pos, R, KG, part);
            bt::copy_d2d(part, 0, s.sel, r0 * ncol, n * ncol);
        }
    }
}

}  // namespace brolm::hf
