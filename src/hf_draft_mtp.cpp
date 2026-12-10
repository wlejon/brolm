// Compressed Qwen4-MTP micro-drafter backend for DraftModel
// (model_type == "brolm_qwen4_mtp_draft"):
//
// Pretrained Qwen4 MTP input fusion + 4-stream hyper-connections + gated GQA
// attention + pretrained shared expert + GPU-distilled compact dense SwiGLU
// expert (replacing the 805M-param 256-expert MoE) + distilled Step-2+
// self-feeding 4-stream adapter, captured as two VulkanGraphs (step-0 and
// self-fed step >= 1) for ~0.35 ms/token drafting.

#include "brolm/hf_draft.h"

#include "brolm/detail/compute.h"
#include "brolm/detail/device.h"

#include "brotensor/cuda_graph.h"
#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace brolm::hf {

namespace bt = brotensor;
namespace st = brotensor::safetensors;
using clk = std::chrono::steady_clock;

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("brolm::hf::draft_mtp: " + msg); }

bt::Tensor flat_view(const bt::Tensor& t, std::size_t elem_off, int rows, int cols) {
    return bt::Tensor::view(t.device,
                            static_cast<char*>(t.data) + elem_off * static_cast<std::size_t>(bt::dtype_size_bytes(t.dtype)),
                            rows, cols, t.dtype);
}

bt::Tensor row_view(const bt::Tensor& t, int r0, int rows) {
    return flat_view(t, static_cast<std::size_t>(r0) * static_cast<std::size_t>(t.cols), rows, t.cols);
}

void lin(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y) {
    brolm::detail::linear_batched(W, nullptr, X, Y);
}

void headnorm(const bt::Tensor& X, int heads, int hd, const bt::Tensor& g, float eps, bt::Tensor& Y) {
    const bt::Tensor xv = bt::Tensor::view(X.device, X.data, X.rows * heads, hd, X.dtype);
    const int rows = X.rows;
    bt::rms_norm_forward(xv, g, eps, Y);
    Y.rows = rows;
    Y.cols = heads * hd;
}

bt::Tensor load_f32_vec(const st::File& sf, const std::string& name, int len, bt::Device dev) {
    const st::TensorView& v = sf.get(name);
    if (v.numel() != len) fail("tensor '" + name + "' wrong length");
    std::vector<float> h(static_cast<std::size_t>(len));
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(h.data(), v.data, h.size() * 4);
    } else if (v.dtype == st::Dtype::F16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (int i = 0; i < len; ++i) h[static_cast<std::size_t>(i)] = bt::fp16_bits_to_fp32(s[i]);
    } else if (v.dtype == st::Dtype::BF16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (int i = 0; i < len; ++i) h[static_cast<std::size_t>(i)] = bt::bf16_bits_to_fp32(s[i]);
    } else {
        fail("tensor '" + name + "' unsupported dtype");
    }
    return bt::Tensor::from_host_on(dev, h.data(), len, 1);
}

bt::Tensor load_mat(const st::File& sf, const std::string& name, int rows, int cols, bt::Device dev,
                    bt::Dtype dt, bt::Dtype quant_dt = bt::Dtype::FP16) {
    const st::TensorView& v = sf.get(name);
    if (v.numel() != static_cast<int64_t>(rows) * cols) fail("tensor '" + name + "' wrong shape");
    bt::Tensor tmp;
    {
        bt::DeviceScope scope(dev);
        st::upload_as(v, rows, cols, dt, tmp);
    }
    if (dev.is_gpu() && dt == bt::Dtype::FP16) {
        if (quant_dt == bt::Dtype::Q4_K && cols % 256 == 0) {
            bt::Tensor q;
            bt::quantize_gguf(tmp, bt::Dtype::Q4_K, q);
            return q;
        }
        if (quant_dt == bt::Dtype::Q8_0 && cols % 32 == 0) {
            bt::Tensor q;
            bt::quantize_gguf(tmp, bt::Dtype::Q8_0, q);
            return q;
        }
    }
    return tmp;
}

void pack_host_f32_to_dt(const float* src, int n, bt::Dtype dt, bt::Tensor& dst, std::vector<uint16_t>& scratch16) {
    if (dt == bt::Dtype::FP32) {
        dst.copy_from_host_raw(src, static_cast<std::size_t>(n) * 4);
        return;
    }
    scratch16.resize(static_cast<std::size_t>(n));
    if (dt == bt::Dtype::FP16) {
        for (int i = 0; i < n; ++i) scratch16[static_cast<std::size_t>(i)] = bt::fp32_to_fp16_bits(src[i]);
    } else {
        for (int i = 0; i < n; ++i) scratch16[static_cast<std::size_t>(i)] = bt::fp32_to_bf16_bits(src[i]);
    }
    dst.copy_from_host_raw(scratch16.data(), scratch16.size() * 2);
}

void unpack_row_to_f32(const uint8_t* raw, bt::Dtype dt, int cols, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(cols));
    if (dt == bt::Dtype::FP32) {
        std::memcpy(out.data(), raw, static_cast<std::size_t>(cols) * 4);
    } else if (dt == bt::Dtype::FP16) {
        const auto* s = reinterpret_cast<const uint16_t*>(raw);
        for (int i = 0; i < cols; ++i) out[static_cast<std::size_t>(i)] = bt::fp16_bits_to_fp32(s[i]);
    } else {
        const auto* s = reinterpret_cast<const uint16_t*>(raw);
        for (int i = 0; i < cols; ++i) out[static_cast<std::size_t>(i)] = bt::bf16_bits_to_fp32(s[i]);
    }
}

}  // namespace

struct MtpHc {
    bt::Tensor gamma, down, up, inject;
};

struct MtpDraftWeights {
    bt::Device dev;
    bt::Dtype dt = bt::Dtype::FP16;

    bt::Tensor pre_fc_norm_hidden, pre_fc_norm_embedding;
    bt::Tensor fc_hidden, fc_embedding;

    MtpHc ahc, mhc, mixer;
    bt::Tensor qgkv, o, q_norm, k_norm;
    bt::Tensor shared_gate, shared_gate_up, shared_down;
    bt::Tensor distilled_gate_up, distilled_down;
    bt::Tensor step2_norm_g, step2_wa, step2_wb;
    bool has_step2 = false;

    mutable std::vector<float> inv_freq;
    mutable bt::Tensor cos_all, sin_all;
    mutable int rope_cap = 0;

    void ensure_rope(const DraftConfig& cfg, int n) const {
        if (n <= rope_cap) return;
        n = std::max(n, std::max(256, 2 * rope_cap));
        const int half = cfg.head_dim / 2;
        std::vector<float> c(static_cast<std::size_t>(n) * half), s(c.size());
        for (int p = 0; p < n; ++p) {
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(p) * inv_freq[static_cast<std::size_t>(i)];
                c[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
                s[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
            }
        }
        cos_all = bt::Tensor::from_host_on(dev, c.data(), n, half);
        sin_all = bt::Tensor::from_host_on(dev, s.data(), n, half);
        rope_cap = n;
    }
};

struct MtpDraftState {
    int max_seq = 0;
    bt::Tensor K, V;                // (max_seq, n_kv * hd) at dt
    bt::Tensor h_cur;               // (1, S * H) FP32
    bt::Tensor stage_e;             // (1, H) at dt
    bt::Tensor stage_i;             // (2, 1) INT32: [pos, pos + 1]
    bt::Tensor cos_t, sin_t;        // (1, hd / 2) FP32

    // Step scratch (L = 1, graph-captured)
    bt::Tensor hn, hp_s, en, ep;
    bt::Tensor s2_in, s2_n, s2_a, s2_b;
    bt::Tensor hc_hn, hc_d, hc_u, x, inj;
    bt::Tensor qgkv, qn, kn, attn, o, d_gu, d_mid, s_gu, s_mid, sg, sg32, o_sh;
    bt::Tensor logits_short, argmax_d;

    // Prefill/advance scratch (L >= 1)
    bt::Tensor p_h, p_hn, p_hp, p_en, p_ep, p_ep4;
    bt::Tensor p_hc_hn, p_hc_d, p_hc_u, p_x, p_inj;
    bt::Tensor p_qgkv, p_q, p_g, p_k, p_v, p_qn, p_kn, p_attn, p_o, p_dmid, p_smid, p_sg, p_sg32, p_osh;

    bool cap0 = false, cap_self = false;
    bt::CudaGraph graph0, graph_self;
};

static void run_hc(const MtpHc& hc, const bt::Tensor& h32, int S, int H, float eps, bt::Dtype dt,
                   bt::Tensor& hn, bt::Tensor& d, bt::Tensor& u, bt::Tensor& x, bt::Tensor* inj) {
    bt::hyper_norm(h32, hc.gamma, H, eps, dt, hn);
    lin(hc.down, hn, d);
    bt::silu_forward(d, d);
    lin(hc.up, d, u);
    bt::hyper_mix(u, hn, S, x);
    if (inj) lin(hc.inject, hn, *inj);
}

std::shared_ptr<MtpDraftWeights> mtp_load_weights(const DraftConfig& cfg, const st::File& sf,
                                                  bt::Device dev, bt::Dtype dt) {
    const int H = cfg.teacher_hidden, S = cfg.num_streams, SH = S * H, R = cfg.hc_lowrank;
    const int QD = cfg.n_q * cfg.head_dim, KVD = cfg.n_kv * cfg.head_dim;
    auto w = std::make_shared<MtpDraftWeights>();
    w->dev = dev;
    w->dt = dt;

    auto load_hc = [&](const std::string& pre, MtpHc& hc, bool has_inject) {
        hc.gamma = load_f32_vec(sf, pre + "gamma", SH, dev);
        hc.down = load_mat(sf, pre + "down.weight", R, SH, dev, dt, bt::Dtype::Q8_0);
        hc.up = load_mat(sf, pre + "up.weight", SH, R, dev, dt, bt::Dtype::Q8_0);
        if (has_inject) hc.inject = load_mat(sf, pre + "inject.weight", S, SH, dev, dt, bt::Dtype::Q8_0);
    };

    w->pre_fc_norm_hidden = load_f32_vec(sf, "pre_fc_norm_hidden", SH, dev);
    w->pre_fc_norm_embedding = load_f32_vec(sf, "pre_fc_norm_embedding", H, dev);
    w->fc_hidden = load_mat(sf, "fc_hidden.weight", H, H, dev, dt, bt::Dtype::Q8_0);
    w->fc_embedding = load_mat(sf, "fc_embedding.weight", H, H, dev, dt, bt::Dtype::Q8_0);

    load_hc("ahc.", w->ahc, true);
    load_hc("mhc.", w->mhc, true);
    load_hc("mixer.", w->mixer, false);

    w->qgkv = load_mat(sf, "qgkv.weight", 2 * QD + 2 * KVD, H, dev, dt, bt::Dtype::Q8_0);
    w->o = load_mat(sf, "o.weight", H, QD, dev, dt, bt::Dtype::Q8_0);
    w->q_norm = load_f32_vec(sf, "q_norm", cfg.head_dim, dev);
    w->k_norm = load_f32_vec(sf, "k_norm", cfg.head_dim, dev);

    w->shared_gate = load_mat(sf, "shared_gate.weight", 1, H, dev, dt, bt::Dtype::FP16);
    w->shared_gate_up = load_mat(sf, "shared_gate_up.weight", 2 * cfg.shared_inter, H, dev, dt, bt::Dtype::Q4_K);
    w->shared_down = load_mat(sf, "shared_down.weight", H, cfg.shared_inter, dev, dt, bt::Dtype::Q4_K);

    if (cfg.distilled_inter > 0) {
        w->distilled_gate_up =
            load_mat(sf, "distilled_gate_up.weight", 2 * cfg.distilled_inter, H, dev, dt, bt::Dtype::Q4_K);
        w->distilled_down =
            load_mat(sf, "distilled_down.weight", H, cfg.distilled_inter, dev, dt, bt::Dtype::Q4_K);
    }
    if (cfg.step2_rank > 0) {
        const st::TensorView& wb_v = sf.get("step2_wb.weight");
        bool nonzero = false;
        const auto* bytes = wb_v.data;
        for (std::size_t i = 0; i < wb_v.nbytes; ++i) {
            if (bytes[i] != 0) { nonzero = true; break; }
        }
        if (nonzero) {
            w->step2_norm_g = load_f32_vec(sf, "step2_norm_g", SH, dev);
            w->step2_wa = load_mat(sf, "step2_wa.weight", cfg.step2_rank, SH, dev, dt, bt::Dtype::FP16);
            w->step2_wb = load_mat(sf, "step2_wb.weight", SH, cfg.step2_rank, dev, dt, bt::Dtype::FP16);
            w->has_step2 = true;
        }
    }

    w->inv_freq.assign(static_cast<std::size_t>(cfg.head_dim / 2), 0.0f);
    for (int i = 0; i < cfg.rotary_dim / 2; ++i) {
        w->inv_freq[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta), -2.0 * i / cfg.rotary_dim));
    }
    return w;
}

void mtp_reset_state(const DraftConfig& cfg, const MtpDraftWeights& w, DraftState& s, int max_seq) {
    s.len = 0;
    s.ctx_prev2 = cfg.eos_token_id;
    s.ctx_prev1 = cfg.eos_token_id;
    if (!s.mtp) s.mtp = std::make_shared<MtpDraftState>();
    MtpDraftState& ms = *s.mtp;
    if (ms.max_seq >= max_seq) return;
    const int H = cfg.teacher_hidden, SH = cfg.num_streams * H, KVD = cfg.n_kv * cfg.head_dim;
    ms.max_seq = max_seq;
    ms.cap0 = false;
    ms.cap_self = false;
    ms.graph0 = bt::CudaGraph{};
    ms.graph_self = bt::CudaGraph{};
    ms.K = bt::Tensor::zeros_on(w.dev, max_seq, KVD, w.dt);
    ms.V = bt::Tensor::zeros_on(w.dev, max_seq, KVD, w.dt);
    ms.h_cur = bt::Tensor::zeros_on(w.dev, 1, SH, bt::Dtype::FP32);
    ms.stage_e = bt::Tensor::zeros_on(w.dev, 1, H, w.dt);
    ms.stage_i = bt::Tensor::zeros_on(w.dev, 2, 1, bt::Dtype::INT32);
    ms.cos_t = bt::Tensor::zeros_on(w.dev, 1, cfg.head_dim / 2, bt::Dtype::FP32);
    ms.sin_t = bt::Tensor::zeros_on(w.dev, 1, cfg.head_dim / 2, bt::Dtype::FP32);
    ms.argmax_d = bt::Tensor::zeros_on(w.dev, 1, 1, bt::Dtype::INT32);
    s.host_f32.resize(static_cast<std::size_t>(H));
    w.ensure_rope(cfg, max_seq);
}

void mtp_advance(const DraftConfig& cfg, const MtpDraftWeights& w, DraftState& s, const Model& teacher,
                 const bt::Tensor& h_prev, const int32_t* tok_ids, int L) {
    if (L <= 0) return;
    MtpDraftState& ms = *s.mtp;
    if (s.len + L > ms.max_seq) fail("MtpDraftState KV cache overflow");
    w.ensure_rope(cfg, s.len + L);

    const int H = cfg.teacher_hidden, S = cfg.num_streams, SH = S * H;
    const int QD = cfg.n_q * cfg.head_dim, KVD = cfg.n_kv * cfg.head_dim, W = 2 * QD + 2 * KVD;

    bt::Tensor e_cur;
    teacher.lookup_token_embeds(tok_ids, L, w.dt, e_cur);

    bt::hyper_norm(h_prev, w.pre_fc_norm_hidden, H, cfg.rms_norm_eps, w.dt, ms.p_hn);
    const bt::Tensor hn_sl = bt::Tensor::view(w.dev, ms.p_hn.data, L * S, H, w.dt);
    lin(w.fc_hidden, hn_sl, ms.p_hp);
    ms.p_hp.rows = L;
    ms.p_hp.cols = SH;

    bt::rms_norm_forward(e_cur, w.pre_fc_norm_embedding, cfg.rms_norm_eps, ms.p_en);
    lin(w.fc_embedding, ms.p_en, ms.p_ep);
    brolm::detail::resize_like(ms.p_ep4, L, SH, w.dt, w.dev);
    for (int st = 0; st < S; ++st) bt::copy_d2d_strided(ms.p_ep, 0, H, ms.p_ep4, st * H, SH, H, L);
    bt::add_inplace(ms.p_hp, ms.p_ep4);
    bt::cast(ms.p_hp, ms.p_h, bt::Dtype::FP32);

    run_hc(w.ahc, ms.p_h, S, H, cfg.rms_norm_eps, w.dt, ms.p_hc_hn, ms.p_hc_d, ms.p_hc_u, ms.p_x, &ms.p_inj);
    lin(w.qgkv, ms.p_x, ms.p_qgkv);
    bt::Tensor qv, gv, kv, vv;
    if (L == 1) {
        qv = flat_view(ms.p_qgkv, 0, 1, QD);
        gv = flat_view(ms.p_qgkv, QD, 1, QD);
        kv = flat_view(ms.p_qgkv, 2 * QD, 1, KVD);
        vv = flat_view(ms.p_qgkv, 2 * QD + KVD, 1, KVD);
    } else {
        brolm::detail::resize_like(ms.p_q, L, QD, w.dt, w.dev);
        brolm::detail::resize_like(ms.p_g, L, QD, w.dt, w.dev);
        brolm::detail::resize_like(ms.p_k, L, KVD, w.dt, w.dev);
        brolm::detail::resize_like(ms.p_v, L, KVD, w.dt, w.dev);
        bt::copy_d2d_strided(ms.p_qgkv, 0, W, ms.p_q, 0, QD, QD, L);
        bt::copy_d2d_strided(ms.p_qgkv, QD, W, ms.p_g, 0, QD, QD, L);
        bt::copy_d2d_strided(ms.p_qgkv, 2 * QD, W, ms.p_k, 0, KVD, KVD, L);
        bt::copy_d2d_strided(ms.p_qgkv, 2 * QD + KVD, W, ms.p_v, 0, KVD, KVD, L);
        qv = flat_view(ms.p_q, 0, L, QD);
        gv = flat_view(ms.p_g, 0, L, QD);
        kv = flat_view(ms.p_k, 0, L, KVD);
        vv = flat_view(ms.p_v, 0, L, KVD);
    }
    const bt::Tensor cos_c = row_view(w.cos_all, s.len, L);
    const bt::Tensor sin_c = row_view(w.sin_all, s.len, L);
    headnorm(qv, cfg.n_q, cfg.head_dim, w.q_norm, cfg.rms_norm_eps, ms.p_qn);
    bt::rope_apply(ms.p_qn, cos_c, sin_c, cfg.head_dim, cfg.n_q, ms.p_qn);
    headnorm(kv, cfg.n_kv, cfg.head_dim, w.k_norm, cfg.rms_norm_eps, ms.p_kn);
    bt::rope_apply(ms.p_kn, cos_c, sin_c, cfg.head_dim, cfg.n_kv, ms.p_kn);
    bt::kv_cache_append(ms.p_kn, vv, s.len, ms.K, ms.V);
    // Notice: advance only needs K/V in cache (it doesn't output logits or h_next!).
    s.len += L;
    for (int t = 0; t < L; ++t) {
        s.ctx_prev2 = s.ctx_prev1;
        s.ctx_prev1 = tok_ids[t];
    }
}

void mtp_step_draft(const DraftConfig& cfg, const MtpDraftWeights& w, const bt::Tensor& w_head_short,
                    DraftState& s, const Model& teacher, const bt::Tensor* h_override,
                    int32_t tok_id, bool greedy_argmax, int32_t& out_short_idx,
                    std::vector<float>* out_logits_short) {
    MtpDraftState& ms = *s.mtp;
    const int pos = s.len;
    if (pos >= ms.max_seq) fail("MtpDraftState KV cache overflow");
    w.ensure_rope(cfg, pos + 1);

    const int H = cfg.teacher_hidden, S = cfg.num_streams, SH = S * H;
    const int QD = cfg.n_q * cfg.head_dim, KVD = cfg.n_kv * cfg.head_dim;
    const bool self_fed = (h_override == nullptr);

    if (h_override) {
        if (h_override->dtype == bt::Dtype::FP32) {
            bt::copy_d2d(*h_override, 0, ms.h_cur, 0, SH);
        } else {
            bt::Tensor tmp;
            bt::cast(*h_override, tmp, bt::Dtype::FP32);
            bt::copy_d2d(tmp, 0, ms.h_cur, 0, SH);
        }
    }

    s.host_f32.resize(static_cast<std::size_t>(H));
    if (teacher.copy_token_embeds_f32(&tok_id, 1, s.host_f32.data())) {
        pack_host_f32_to_dt(s.host_f32.data(), H, w.dt, ms.stage_e, s.host_f16);
    } else {
        bt::Tensor e_dev;
        teacher.lookup_token_embeds(&tok_id, 1, w.dt, e_dev);
        bt::copy_d2d(e_dev, 0, ms.stage_e, 0, H);
    }

    const int32_t si[2] = {pos, pos + 1};
    ms.stage_i.copy_from_host_raw(si, sizeof(si));
    const int half = cfg.head_dim / 2;
    bt::copy_d2d(w.cos_all, pos * half, ms.cos_t, 0, half);
    bt::copy_d2d(w.sin_all, pos * half, ms.sin_t, 0, half);

    auto body = [&](bool apply_step2) {
        bt::hyper_norm(ms.h_cur, w.pre_fc_norm_hidden, H, cfg.rms_norm_eps, w.dt, ms.hn);
        const bt::Tensor hn_s = flat_view(ms.hn, 0, S, H);
        lin(w.fc_hidden, hn_s, ms.hp_s);
        if (apply_step2 && w.has_step2) {
            bt::cast(ms.h_cur, ms.s2_in, w.dt);
            bt::rms_norm_forward(ms.s2_in, w.step2_norm_g, cfg.rms_norm_eps, ms.s2_n);
            lin(w.step2_wa, ms.s2_n, ms.s2_a);
            bt::silu_forward(ms.s2_a, ms.s2_a);
            lin(w.step2_wb, ms.s2_a, ms.s2_b);
            bt::Tensor hp_1x = flat_view(ms.hp_s, 0, 1, SH);
            bt::add_inplace(hp_1x, ms.s2_b);
        }
        bt::rms_norm_forward(ms.stage_e, w.pre_fc_norm_embedding, cfg.rms_norm_eps, ms.en);
        lin(w.fc_embedding, ms.en, ms.ep);
        bt::add_row_bias_inplace(ms.hp_s, ms.ep);
        const bt::Tensor hp_1x = flat_view(ms.hp_s, 0, 1, SH);
        bt::cast(hp_1x, ms.h_cur, bt::Dtype::FP32);

        run_hc(w.ahc, ms.h_cur, S, H, cfg.rms_norm_eps, w.dt, ms.hc_hn, ms.hc_d, ms.hc_u, ms.x, &ms.inj);
        lin(w.qgkv, ms.x, ms.qgkv);
        bt::Tensor qv = flat_view(ms.qgkv, 0, 1, QD);
        bt::Tensor gv = flat_view(ms.qgkv, QD, 1, QD);
        bt::Tensor kv = flat_view(ms.qgkv, 2 * QD, 1, KVD);
        bt::Tensor vv = flat_view(ms.qgkv, 2 * QD + KVD, 1, KVD);
        headnorm(qv, cfg.n_q, cfg.head_dim, w.q_norm, cfg.rms_norm_eps, ms.qn);
        bt::rope_apply(ms.qn, ms.cos_t, ms.sin_t, cfg.head_dim, cfg.n_q, ms.qn);
        headnorm(kv, cfg.n_kv, cfg.head_dim, w.k_norm, cfg.rms_norm_eps, ms.kn);
        bt::rope_apply(ms.kn, ms.cos_t, ms.sin_t, cfg.head_dim, cfg.n_kv, ms.kn);
        const bt::Tensor row_id = flat_view(ms.stage_i, 0, 1, 1);
        const int32_t* d_len = static_cast<const int32_t*>(ms.stage_i.data) + 1;
        bt::scatter_rows(ms.kn, row_id, ms.K);
        bt::scatter_rows(vv, row_id, ms.V);
        bt::flash_attention_decode_len(ms.qn, ms.K, ms.V, d_len, cfg.n_q, cfg.n_kv, ms.attn);
        bt::sigmoid_forward(gv, gv);
        bt::mul_inplace(ms.attn, gv);
        lin(w.o, ms.attn, ms.o);
        bt::hyper_inject(ms.h_cur, ms.o, ms.inj, S);

        run_hc(w.mhc, ms.h_cur, S, H, cfg.rms_norm_eps, w.dt, ms.hc_hn, ms.hc_d, ms.hc_u, ms.x, &ms.inj);
        if (cfg.distilled_inter > 0) {
            lin(w.distilled_gate_up, ms.x, ms.d_gu);
            bt::swiglu_forward(ms.d_gu, ms.d_mid);
            lin(w.distilled_down, ms.d_mid, ms.o);
        }
        lin(w.shared_gate, ms.x, ms.sg);
        bt::cast(ms.sg, ms.sg32, bt::Dtype::FP32);
        bt::sigmoid_forward(ms.sg32, ms.sg32);
        lin(w.shared_gate_up, ms.x, ms.s_gu);
        bt::swiglu_forward(ms.s_gu, ms.s_mid);
        lin(w.shared_down, ms.s_mid, ms.o_sh);
        bt::moe_combine(ms.o_sh, ms.sg32, ms.o, /*accumulate=*/cfg.distilled_inter > 0);
        bt::hyper_inject(ms.h_cur, ms.o, ms.inj, S);

        run_hc(w.mixer, ms.h_cur, S, H, cfg.rms_norm_eps, w.dt, ms.hc_hn, ms.hc_d, ms.hc_u, ms.x, nullptr);
        lin(w_head_short, ms.x, ms.logits_short);
        bt::argmax_rows(ms.logits_short, ms.argmax_d);
    };

    const bool use_graph = bt::graph_capture_available(w.dev);
    const bool use_self_graph = self_fed && w.has_step2;
    if (!use_graph) {
        body(use_self_graph);
    } else if (!use_self_graph) {
        if (!ms.cap0) {
            body(false);
            bt::sync_all();
            bt::CudaGraphCapture cap(w.dev);
            body(false);
            ms.graph0 = cap.finish();
            ms.cap0 = true;
        } else {
            ms.graph0.launch();
        }
    } else {
        if (!ms.cap_self) {
            body(true);
            bt::sync_all();
            bt::CudaGraphCapture cap(w.dev);
            body(true);
            ms.graph_self = cap.finish();
            ms.cap_self = true;
        } else {
            ms.graph_self.launch();
        }
    }

    s.len += 1;
    s.ctx_prev2 = s.ctx_prev1;
    s.ctx_prev1 = tok_id;

    if (greedy_argmax) {
        int32_t idx = 0;
        ms.argmax_d.copy_to_host_raw(&idx, sizeof(idx));
        out_short_idx = idx;
    }
    if (out_logits_short) {
        std::vector<uint8_t> raw(ms.logits_short.bytes());
        ms.logits_short.copy_to_host_raw(raw.data(), raw.size());
        unpack_row_to_f32(raw.data(), ms.logits_short.dtype, cfg.shortlist_size, *out_logits_short);
        if (!greedy_argmax) {
            int best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < cfg.shortlist_size; ++i) {
                if ((*out_logits_short)[static_cast<std::size_t>(i)] > bv) {
                    bv = (*out_logits_short)[static_cast<std::size_t>(i)];
                    best = i;
                }
            }
            out_short_idx = best;
        }
    }
}

double mtp_bench_step_ms(const DraftConfig& cfg, const MtpDraftWeights& w, const bt::Tensor& w_head_short,
                         const Model& teacher, int steps) {
    DraftState s;
    mtp_reset_state(cfg, w, s, steps + 16);
    bt::Tensor h0 = bt::Tensor::zeros_on(w.dev, 1, cfg.num_streams * cfg.teacher_hidden, bt::Dtype::FP32);
    int32_t idx = 0;
    // Warm up + capture both step0 and self-fed graphs
    mtp_step_draft(cfg, w, w_head_short, s, teacher, &h0, 10, true, idx, nullptr);
    mtp_step_draft(cfg, w, w_head_short, s, teacher, nullptr, 11, true, idx, nullptr);
    bt::sync_all();
    const auto t0 = clk::now();
    for (int i = 0; i < steps; ++i) {
        mtp_step_draft(cfg, w, w_head_short, s, teacher, (i % 4 == 0) ? &h0 : nullptr,
                       (12 + i) % cfg.vocab_size, true, idx, nullptr);
    }
    bt::sync_all();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count() / static_cast<double>(steps);
}

}  // namespace brolm::hf
