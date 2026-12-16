// brolm::hf's hybrid stack — the host side of the inputs: token embedding
// rows and the PLE layers' hashed n-gram rows, gathered from the memory-
// mapped checkpoint (the n-gram tables run to tens of GB, so they stay there).
//
// An n-gram of a token is it and the tokens before it within its segment
// (segments end at eos; positions before a segment's start read as eos).
// Each n-gram hashes to one row per head:
//   mixed = XOR over positions i < n of token[-i] * mult[i]   (64-bit wrap)
//   row   = (mixed mod vsize[h]) + offset[h]                  (mod >= 0)
// and the token's PLE input is the heads' rows side by side, bigram heads first.

#include "hf_hybrid.h"

#include <cstring>

namespace brolm::hf {

using namespace impl;

void Hybrid::ngram_rows(const HyNgram& ng, const std::vector<int32_t>& hist, int L, float* out) const {
    const int c = a.ngram - 1, hd = ng.head_dim, hpn = a.heads_per_ngram;
    const int P = (a.ngram - 1) * hpn * hd;
    std::vector<int64_t> sh(static_cast<std::size_t>(a.ngram));
    for (int t = 0; t < L; ++t) {
        const int p = t + c;
        sh[0] = hist[static_cast<std::size_t>(p)];
        bool blocked = false;
        for (int s = 1; s <= c; ++s) {
            const int32_t tok = hist[static_cast<std::size_t>(p - s)];
            if (tok == a.eos) blocked = true;
            sh[static_cast<std::size_t>(s)] = blocked ? a.eos : tok;
        }
        uint64_t mixed = static_cast<uint64_t>(sh[0]) * static_cast<uint64_t>(ng.mult[0]);
        for (int n = 2; n <= a.ngram; ++n) {
            mixed ^= static_cast<uint64_t>(sh[static_cast<std::size_t>(n - 1)]) *
                     static_cast<uint64_t>(ng.mult[static_cast<std::size_t>(n - 1)]);
            const int64_t m = static_cast<int64_t>(mixed);
            for (int j = 0; j < hpn; ++j) {
                const std::size_t h = static_cast<std::size_t>((n - 2) * hpn + j);
                int64_t r = m % ng.vsize[h];
                if (r < 0) r += ng.vsize[h];
                int64_t row = r + ng.offset[h];
                std::size_t si = 0;
                while (si < ng.shard.size() && row >= ng.shard_rows[si]) row -= ng.shard_rows[si++];
                if (si == ng.shard.size()) fail("hybrid: an n-gram row lies past the PLE table");
                float* dst = out + static_cast<std::size_t>(t) * P + h * hd;
                if (ng.f32) {
                    std::memcpy(dst, ng.shard[si] + row * hd * 4, static_cast<std::size_t>(hd) * 4);
                } else {
                    const uint8_t* src = ng.shard[si] + static_cast<std::size_t>(row) * hd * sizeof(uint16_t);
                    for (int d = 0; d < hd; ++d) {
                        uint16_t bits = 0;
                        std::memcpy(&bits, src + static_cast<std::size_t>(d) * sizeof(uint16_t), sizeof(uint16_t));
                        dst[d] = bt::bf16_bits_to_fp32(bits);
                    }
                }
            }
        }
    }
}

void Hybrid::copy_embeds_f32(const int32_t* ids, int L, float* out) const {
    const int H = a.H;
    const st::TensorView& ev = *embed;
    for (int t = 0; t < L; ++t) {
        const int32_t id = ids[t];
        if (id < 0 || id >= a.vocab) fail("hybrid: token id " + std::to_string(id) + " is outside the vocabulary");
        float* dst = out + static_cast<std::size_t>(t) * H;
        const std::size_t off = static_cast<std::size_t>(id) * H;
        if (ev.dtype == st::Dtype::F32) {
            std::memcpy(dst, ev.data + off * 4, static_cast<std::size_t>(H) * 4);
        } else {
            const uint8_t* src = ev.data + off * sizeof(uint16_t);
            const bool is_bf16 = (ev.dtype == st::Dtype::BF16);
            for (int d = 0; d < H; ++d) {
                uint16_t bits = 0;
                std::memcpy(&bits, src + static_cast<std::size_t>(d) * sizeof(uint16_t), sizeof(uint16_t));
                dst[d] = is_bf16 ? bt::bf16_bits_to_fp32(bits) : bt::fp16_bits_to_fp32(bits);
            }
        }
    }
}

void Hybrid::lookup_embeds(const int32_t* ids, int L, bt::Dtype out_dt, bt::Tensor& out) const {
    const int H = a.H;
    std::vector<float> buf(static_cast<std::size_t>(L) * H);
    copy_embeds_f32(ids, L, buf.data());
    bt::Tensor f = bt::Tensor::from_host_on(dev, buf.data(), L, H);
    if (out_dt == bt::Dtype::FP32) out = std::move(f);
    else bt::cast(f, out, out_dt);
}

void Hybrid::host_rows(HyState& s, const int32_t* ids, int L, std::vector<float>& out) const {
    const int H = a.H, P = a.ple_dim;
    out.assign(static_cast<std::size_t>(L) * (H + ple.size() * P), 0.0f);
    const st::TensorView& ev = *embed;
    for (int t = 0; t < L; ++t) {
        const int32_t id = ids[t];
        if (id < 0 || id >= a.vocab) fail("hybrid: token id " + std::to_string(id) + " is outside the vocabulary");
        float* dst = out.data() + static_cast<std::size_t>(t) * H;
        const std::size_t off = static_cast<std::size_t>(id) * H;
        if (ev.dtype == st::Dtype::F32) {
            std::memcpy(dst, ev.data + off * 4, static_cast<std::size_t>(H) * 4);
        } else {
            const uint8_t* src = ev.data + off * sizeof(uint16_t);
            const bool is_bf16 = (ev.dtype == st::Dtype::BF16);
            for (int d = 0; d < H; ++d) {
                uint16_t bits = 0;
                std::memcpy(&bits, src + static_cast<std::size_t>(d) * sizeof(uint16_t), sizeof(uint16_t));
                dst[d] = is_bf16 ? bt::bf16_bits_to_fp32(bits) : bt::fp16_bits_to_fp32(bits);
            }
        }
    }
    if (ple.empty()) return;
    std::vector<int32_t> hist(s.ctx);
    hist.insert(hist.end(), ids, ids + L);
    for (std::size_t pi = 0; pi < ple.size(); ++pi)
        ngram_rows(ple[pi].ng, hist, L, out.data() + static_cast<std::size_t>(L) * (H + pi * P));
    s.ctx.assign(hist.end() - static_cast<std::ptrdiff_t>(s.ctx.size()), hist.end());
}

}  // namespace brolm::hf
