// brolm::hf's hybrid stack: where a state's rows stand, and the lengths it
// can be taken back to.
//
// Text stands at one position per row on all three axes. A picture's rows
// stand on a grid: one t, and h and w by its merged patches, from the position
// the text had reached; the text after it goes on from past the grid's longer
// side. So after a picture a row's position is no longer its index, and the
// state keeps its own table of rotary rows, which the attention, the QSA
// indexer (a group is turned by its first row) and the captured step read by
// cache row.

#include "hf_hybrid.h"

#include <algorithm>
#include <cmath>

namespace brolm::hf {

using namespace impl;

void Hybrid::place(HyState& s, int L, const HyPictures* pics, int c0) {
    const int half = a.hd / 2;
    if (!pics && !s.placed) {
        ensure_rope(s.len + L);
        return;
    }
    if (!s.placed) {
        if (s.cos_s.rows != s.max_seq) {
            s.cos_s = bt::Tensor::zeros_on(dev, s.max_seq, half, bt::Dtype::FP32);
            s.sin_s = bt::Tensor::zeros_on(dev, s.max_seq, half, bt::Dtype::FP32);
        }
        if (s.len > 0) {
            ensure_rope(s.len);
            bt::copy_d2d(cos_all, 0, s.cos_s, 0, s.len * half);
            bt::copy_d2d(sin_all, 0, s.sin_s, 0, s.len * half);
        }
        s.delta = 0;
        s.placed = true;
    }
    if (!pics) {
        const int p0 = s.len + s.delta;
        ensure_rope(p0 + L);
        bt::copy_d2d(cos_all, p0 * half, s.cos_s, s.len * half, L * half);
        bt::copy_d2d(sin_all, p0 * half, s.sin_s, s.len * half, L * half);
        return;
    }
    const std::vector<int32_t>* axes[3] = {&pics->t, &pics->h, &pics->w};
    std::vector<float> c(static_cast<std::size_t>(L) * half), n(c.size());
    for (int r = 0; r < L; ++r)
        for (int i = 0; i < half; ++i) {
            const int32_t p = (*axes[rope_axis[static_cast<std::size_t>(i)]])[static_cast<std::size_t>(c0 + r)];
            const double ang = static_cast<double>(p) * inv_freq[static_cast<std::size_t>(i)];
            c[static_cast<std::size_t>(r) * half + i] = static_cast<float>(std::cos(ang));
            n[static_cast<std::size_t>(r) * half + i] = static_cast<float>(std::sin(ang));
        }
    bt::copy_d2d(bt::Tensor::from_host_on(dev, c.data(), L, half), 0, s.cos_s, s.len * half, L * half);
    bt::copy_d2d(bt::Tensor::from_host_on(dev, n.data(), L, half), 0, s.sin_s, s.len * half, L * half);
}

void Hybrid::mark(HyState& s) const {
    for (const HyState::Mark& m : s.marks)
        if (m.len == s.len) return;
    HyState::Mark m;
    m.len = s.len;
    m.delta = s.delta;
    m.placed = s.placed;
    m.ctx = s.ctx;
    const auto save = [](const std::vector<bt::Tensor>& from, std::vector<bt::Tensor>& to) {
        to.resize(from.size());
        for (std::size_t i = 0; i < from.size(); ++i)
            if (from[i].size()) to[i] = from[i].clone();
    };
    save(s.conv, m.conv);
    save(s.rec, m.rec);
    save(s.ple_conv, m.ple_conv);
    s.marks.push_back(std::move(m));
}

void Hybrid::truncate(HyState& s, int len) const {
    if (len == s.len) return;
    if (len == 0) {
        reset(s);
        return;
    }
    const auto at = std::find_if(s.marks.begin(), s.marks.end(), [&](const HyState::Mark& m) { return m.len == len; });
    if (at == s.marks.end()) {
        truncate_window(s, len);
    } else {
        const auto load = [](const std::vector<bt::Tensor>& from, std::vector<bt::Tensor>& to) {
            for (std::size_t i = 0; i < from.size(); ++i)
                if (from[i].size()) bt::copy_d2d(from[i], 0, to[i], 0, from[i].size());
        };
        load(at->conv, s.conv);
        load(at->rec, s.rec);
        load(at->ple_conv, s.ple_conv);
        s.ctx = at->ctx;
        s.delta = at->delta;
        s.placed = at->placed;
        s.len = len;
        s.spec_base_len = -1;
        s.spec_len = -1;
    }
    std::erase_if(s.marks, [&](const HyState::Mark& m) { return m.len > len; });
}

}  // namespace brolm::hf
