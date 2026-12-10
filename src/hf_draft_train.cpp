// FP32 GPU distillation trainer for brolm::hf's EAGLE-PLE micro-drafter.

#include "brolm/hf_draft_train.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace brolm::hf {

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("brolm::hf::draft_train: " + msg); }

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

bt::Tensor make_xavier_on(bt::Device dev, int rows, int cols, uint64_t& rng, float scale = 1.0f) {
    std::vector<float> h(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    const float lim = scale * std::sqrt(6.0f / static_cast<float>(rows + cols));
    for (float& v : h) {
        const float u = static_cast<float>(splitmix64(rng) & 0xffffff) / static_cast<float>(0x1000000);
        v = (u * 2.0f - 1.0f) * lim;
    }
    return bt::Tensor::from_host_on(dev, h.data(), rows, cols);
}

bt::Tensor make_const_on(bt::Device dev, int rows, int cols, float val) {
    std::vector<float> h(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), val);
    return bt::Tensor::from_host_on(dev, h.data(), rows, cols);
}

bt::Tensor flat_view(const bt::Tensor& t, std::size_t elem_off, int rows, int cols) {
    return bt::Tensor::view(t.device,
                            static_cast<char*>(t.data) + elem_off * static_cast<std::size_t>(bt::dtype_size_bytes(t.dtype)),
                            rows, cols, t.dtype);
}

bt::Tensor row_view(const bt::Tensor& t, int r0, int rows) {
    return flat_view(t, static_cast<std::size_t>(r0) * static_cast<std::size_t>(t.cols), rows, t.cols);
}

void lin_f32(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y) {
    bt::linear_forward_batched_ex(W, nullptr, X, 0, bt::kLinearEpiStore, nullptr, Y);
}

std::vector<float> download_f32(const bt::Tensor& t) {
    std::vector<float> out(static_cast<std::size_t>(t.size()));
    t.copy_to_host_raw(out.data(), out.size() * sizeof(float));
    return out;
}

std::vector<uint16_t> to_f16_vec(const std::vector<float>& f) {
    std::vector<uint16_t> out(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) out[i] = bt::fp32_to_fp16_bits(f[i]);
    return out;
}

}  // namespace

DraftTrainer::DraftTrainer(const DraftConfig& cfg,
                           const std::vector<int32_t>& shortlist_ids,
                           const bt::Tensor& w_head_short_f32,
                           bt::Device dev,
                           const DraftTrainConfig& tcfg)
    : cfg_(cfg), tcfg_(tcfg), dev_(dev), shortlist_ids_(shortlist_ids), rng_state_(tcfg.seed) {
    if (static_cast<int>(shortlist_ids_.size()) != cfg_.shortlist_size) fail("shortlist_ids size mismatch");
    if (w_head_short_f32.rows != cfg_.shortlist_size || w_head_short_f32.cols != cfg_.teacher_hidden) {
        fail("w_head_short shape mismatch");
    }
    if (w_head_short_f32.dtype == bt::Dtype::FP32 && w_head_short_f32.device == dev_) {
        w_head_short_ = w_head_short_f32.clone();
    } else {
        bt::Tensor tmp = w_head_short_f32.to(dev_);
        if (tmp.dtype == bt::Dtype::FP32) w_head_short_ = std::move(tmp);
        else bt::cast(tmp, w_head_short_, bt::Dtype::FP32);
    }

    const int H = cfg_.teacher_hidden, D = cfg_.hidden, I = cfg_.intermediate;
    const float res_scale = 0.5f / std::sqrt(static_cast<float>(std::max(1, 2 * cfg_.layers)));

    g_h_ = make_const_on(dev_, H, 1, 1.0f);
    g_e_ = make_const_on(dev_, H, 1, 1.0f);
    w_h_ = make_xavier_on(dev_, D, H, rng_state_, 0.5f);
    w_e_ = make_xavier_on(dev_, D, H, rng_state_, 0.5f);
    if (cfg_.ple_buckets >= 2) {
        ple_table_ = make_xavier_on(dev_, cfg_.ple_buckets, D, rng_state_, 0.01f);
    }
    layers_.resize(static_cast<std::size_t>(cfg_.layers));
    dlayers_.resize(static_cast<std::size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
        auto& L = layers_[static_cast<std::size_t>(l)];
        L.ln1_g = make_const_on(dev_, D, 1, 1.0f);
        L.w_q = make_xavier_on(dev_, D, D, rng_state_, 1.0f);
        L.w_k = make_xavier_on(dev_, D, D, rng_state_, 1.0f);
        L.w_v = make_xavier_on(dev_, D, D, rng_state_, 1.0f);
        L.w_o = make_xavier_on(dev_, D, D, rng_state_, res_scale);
        L.ln2_g = make_const_on(dev_, D, 1, 1.0f);
        L.w_gate_up = make_xavier_on(dev_, 2 * I, D, rng_state_, 1.0f);
        L.w_down = make_xavier_on(dev_, D, I, rng_state_, res_scale);
    }
    final_g_ = make_const_on(dev_, D, 1, 1.0f);
    w_out_ = make_xavier_on(dev_, H, D, rng_state_, 1.0f);

    // Allocate grads and AdamW moments
    auto reg = [&](const std::string& name, bt::Tensor& p, bt::Tensor& g, bool is_ple, bool decay) {
        g = bt::Tensor::zeros_on(dev_, p.rows, p.cols, bt::Dtype::FP32);
        DraftParamSlot sl;
        sl.name = name;
        sl.param = &p;
        sl.grad = &g;
        sl.m = bt::Tensor::zeros_on(dev_, p.rows, p.cols, bt::Dtype::FP32);
        sl.v = bt::Tensor::zeros_on(dev_, p.rows, p.cols, bt::Dtype::FP32);
        sl.is_ple = is_ple;
        sl.decay = decay;
        slots_.push_back(std::move(sl));
    };

    reg("g_h", g_h_, dg_h_, false, false);
    reg("g_e", g_e_, dg_e_, false, false);
    reg("w_h", w_h_, dw_h_, false, true);
    reg("w_e", w_e_, dw_e_, false, true);
    if (cfg_.ple_buckets >= 2) reg("ple_table", ple_table_, dple_table_, true, true);
    for (int l = 0; l < cfg_.layers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        auto& L = layers_[static_cast<std::size_t>(l)];
        auto& dL = dlayers_[static_cast<std::size_t>(l)];
        reg(pre + "ln1_g", L.ln1_g, dL.ln1_g, false, false);
        reg(pre + "w_q", L.w_q, dL.w_q, false, true);
        reg(pre + "w_k", L.w_k, dL.w_k, false, true);
        reg(pre + "w_v", L.w_v, dL.w_v, false, true);
        reg(pre + "w_o", L.w_o, dL.w_o, false, true);
        reg(pre + "ln2_g", L.ln2_g, dL.ln2_g, false, false);
        reg(pre + "w_gate_up", L.w_gate_up, dL.w_gate_up, false, true);
        reg(pre + "w_down", L.w_down, dL.w_down, false, true);
    }
    reg("final_g", final_g_, dfinal_g_, false, false);
    reg("w_out", w_out_, dw_out_, false, true);

    db_H_ = bt::Tensor::zeros_on(dev_, H, 1, bt::Dtype::FP32);
    db_D_ = bt::Tensor::zeros_on(dev_, D, 1, bt::Dtype::FP32);
    db_2I_ = bt::Tensor::zeros_on(dev_, 2 * I, 1, bt::Dtype::FP32);

    const int32_t ho[2] = {0, cfg_.shortlist_size};
    head_offsets_ = bt::Tensor::empty_on(dev_, 2, 1, bt::Dtype::INT32);
    head_offsets_.copy_from_host_raw(ho, sizeof(ho));

    inv_freq_.resize(static_cast<std::size_t>(cfg_.head_dim / 2));
    for (int i = 0; i < cfg_.head_dim / 2; ++i) {
        inv_freq_[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta), -2.0 * i / cfg_.head_dim));
    }
}

void DraftTrainer::ensure_packed_tables(int B, int T) {
    if (B == cached_B_ && T == cached_T_) return;
    cached_B_ = B;
    cached_T_ = T;
    const int N = B * T;
    const int half = cfg_.head_dim / 2;
    std::vector<float> c(static_cast<std::size_t>(N) * half), s(c.size());
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const std::size_t row = static_cast<std::size_t>(b * T + t) * half;
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(t) * inv_freq_[static_cast<std::size_t>(i)];
                c[row + i] = static_cast<float>(std::cos(ang));
                s[row + i] = static_cast<float>(std::sin(ang));
            }
        }
    }
    cos_rep_ = bt::Tensor::from_host_on(dev_, c.data(), N, half);
    sin_rep_ = bt::Tensor::from_host_on(dev_, s.data(), N, half);

    std::vector<int32_t> cu(static_cast<std::size_t>(B + 1));
    for (int b = 0; b <= B; ++b) cu[static_cast<std::size_t>(b)] = b * T;
    cu_seqlens_ = bt::Tensor::empty_on(dev_, B + 1, 1, bt::Dtype::INT32);
    cu_seqlens_.copy_from_host_raw(cu.data(), cu.size() * sizeof(int32_t));
}

void DraftTrainer::zero_grads() {
    for (auto& sl : slots_) sl.grad->zero();
}

void DraftTrainer::forward_pass(int B, int T, const bt::Tensor& h_in, const bt::Tensor& e_in,
                                const bt::Tensor& b0_dev, const bt::Tensor& b1_dev,
                                bool apply_ple_dropout, PassCache& c) {
    const int N = B * T;
    const int heads = cfg_.heads, hd = cfg_.head_dim, D = cfg_.hidden;
    const int Lcnt = cfg_.layers;
    c.u_in.resize(static_cast<std::size_t>(Lcnt + 1));
    c.u_mid.resize(static_cast<std::size_t>(Lcnt));
    c.x1.resize(static_cast<std::size_t>(Lcnt));
    c.q_raw.resize(static_cast<std::size_t>(Lcnt));
    c.k_raw.resize(static_cast<std::size_t>(Lcnt));
    c.q.resize(static_cast<std::size_t>(Lcnt));
    c.k.resize(static_cast<std::size_t>(Lcnt));
    c.v.resize(static_cast<std::size_t>(Lcnt));
    c.attn.resize(static_cast<std::size_t>(Lcnt));
    c.x2.resize(static_cast<std::size_t>(Lcnt));
    c.gu.resize(static_cast<std::size_t>(Lcnt));
    c.mlp.resize(static_cast<std::size_t>(Lcnt));

    bt::rms_norm_forward(h_in, g_h_, cfg_.rms_norm_eps, c.hn);
    bt::rms_norm_forward(e_in, g_e_, cfg_.rms_norm_eps, c.en);
    bt::Tensor ue;
    lin_f32(w_h_, c.hn, c.u_in[0]);
    lin_f32(w_e_, c.en, ue);
    bt::add_inplace(c.u_in[0], ue);
    c.ple_keep = bt::Tensor{};
    if (cfg_.ple_buckets >= 2) {
        bt::Tensor ple0, ple1;
        bt::embedding_lookup_forward(ple_table_, static_cast<const int32_t*>(b0_dev.data), N, ple0);
        bt::embedding_lookup_forward(ple_table_, static_cast<const int32_t*>(b1_dev.data), N, ple1);
        bt::add_inplace(ple0, ple1);
        if (apply_ple_dropout && tcfg_.ple_dropout > 0.0f && tcfg_.ple_dropout < 1.0f) {
            const float keep_scale = 1.0f / (1.0f - tcfg_.ple_dropout);
            std::vector<float> mk(static_cast<std::size_t>(N) * static_cast<std::size_t>(D), 0.0f);
            for (int r = 0; r < N; ++r) {
                const float u = static_cast<float>(splitmix64(rng_state_) & 0xffffff) / static_cast<float>(0x1000000);
                if (u >= tcfg_.ple_dropout) {
                    std::fill_n(mk.data() + static_cast<std::size_t>(r) * D, D, keep_scale);
                }
            }
            c.ple_keep = bt::Tensor::from_host_on(dev_, mk.data(), N, D);
            bt::mul_inplace(ple0, c.ple_keep);
        }
        bt::add_inplace(c.u_in[0], ple0);
    }

    const int32_t* cu_ptr = static_cast<const int32_t*>(cu_seqlens_.data);
    for (int l = 0; l < Lcnt; ++l) {
        const std::size_t li = static_cast<std::size_t>(l);
        const auto& L = layers_[li];
        bt::rms_norm_forward(c.u_in[li], L.ln1_g, cfg_.rms_norm_eps, c.x1[li]);
        lin_f32(L.w_q, c.x1[li], c.q_raw[li]);
        lin_f32(L.w_k, c.x1[li], c.k_raw[li]);
        lin_f32(L.w_v, c.x1[li], c.v[li]);
        bt::rope_apply(c.q_raw[li], cos_rep_, sin_rep_, hd, heads, c.q[li]);
        bt::rope_apply(c.k_raw[li], cos_rep_, sin_rep_, hd, heads, c.k[li]);
        bt::flash_attention_varlen_forward(c.q[li], c.k[li], c.v[li], cu_ptr, cu_ptr, B, T, T, heads, hd,
                                           /*causal=*/true, c.attn[li]);
        bt::Tensor attn_proj;
        lin_f32(L.w_o, c.attn[li], attn_proj);
        c.u_mid[li] = c.u_in[li].clone();
        bt::add_inplace(c.u_mid[li], attn_proj);

        bt::rms_norm_forward(c.u_mid[li], L.ln2_g, cfg_.rms_norm_eps, c.x2[li]);
        lin_f32(L.w_gate_up, c.x2[li], c.gu[li]);
        bt::swiglu_forward(c.gu[li], c.mlp[li]);
        bt::Tensor mlp_proj;
        lin_f32(L.w_down, c.mlp[li], mlp_proj);
        c.u_in[li + 1] = c.u_mid[li].clone();
        bt::add_inplace(c.u_in[li + 1], mlp_proj);
    }

    bt::rms_norm_forward(c.u_in[static_cast<std::size_t>(Lcnt)], final_g_, cfg_.rms_norm_eps, c.x_fin);
    lin_f32(w_out_, c.x_fin, c.h_hat);
}

void DraftTrainer::backward_pass(int B, int T, const bt::Tensor& h_in, const bt::Tensor& e_in,
                                 const bt::Tensor& b0_dev, const bt::Tensor& b1_dev, const PassCache& c,
                                 const bt::Tensor& d_h_hat, bt::Tensor& d_h_in_out) {
    const int N = B * T;
    const int heads = cfg_.heads, hd = cfg_.head_dim;
    const int Lcnt = cfg_.layers;

    bt::Tensor d_x_fin, d_u;
    bt::linear_backward_batched(w_out_, c.x_fin, d_h_hat, d_x_fin, dw_out_, db_H_);
    bt::rms_norm_backward(c.u_in[static_cast<std::size_t>(Lcnt)], final_g_, d_x_fin, cfg_.rms_norm_eps, d_u, dfinal_g_);

    const int32_t* cu_ptr = static_cast<const int32_t*>(cu_seqlens_.data);
    for (int l = Lcnt - 1; l >= 0; --l) {
        const std::size_t li = static_cast<std::size_t>(l);
        const auto& L = layers_[li];
        auto& dL = dlayers_[li];

        bt::Tensor d_mlp, d_gu, d_x2, d_u_mid_b;
        bt::linear_backward_batched(L.w_down, c.mlp[li], d_u, d_mlp, dL.w_down, db_D_);
        bt::swiglu_backward(c.gu[li], d_mlp, d_gu);
        bt::linear_backward_batched(L.w_gate_up, c.x2[li], d_gu, d_x2, dL.w_gate_up, db_2I_);
        bt::rms_norm_backward(c.u_mid[li], L.ln2_g, d_x2, cfg_.rms_norm_eps, d_u_mid_b, dL.ln2_g);
        bt::add_inplace(d_u, d_u_mid_b);

        bt::Tensor d_attn, d_q, d_k, d_v, d_q_raw, d_k_raw, d_x1_q, d_x1_k, d_x1_v, d_u_in_b;
        bt::linear_backward_batched(L.w_o, c.attn[li], d_u, d_attn, dL.w_o, db_D_);
        bt::flash_attention_varlen_backward(c.q[li], c.k[li], c.v[li], c.attn[li], d_attn, cu_ptr, cu_ptr, B, T, T,
                                            heads, hd, /*causal=*/true, d_q, d_k, d_v);
        bt::rope_apply_backward(d_q, cos_rep_, sin_rep_, hd, heads, d_q_raw);
        bt::rope_apply_backward(d_k, cos_rep_, sin_rep_, hd, heads, d_k_raw);
        bt::linear_backward_batched(L.w_q, c.x1[li], d_q_raw, d_x1_q, dL.w_q, db_D_);
        bt::linear_backward_batched(L.w_k, c.x1[li], d_k_raw, d_x1_k, dL.w_k, db_D_);
        bt::linear_backward_batched(L.w_v, c.x1[li], d_v, d_x1_v, dL.w_v, db_D_);
        bt::add_inplace(d_x1_q, d_x1_k);
        bt::add_inplace(d_x1_q, d_x1_v);
        bt::rms_norm_backward(c.u_in[li], L.ln1_g, d_x1_q, cfg_.rms_norm_eps, d_u_in_b, dL.ln1_g);
        bt::add_inplace(d_u, d_u_in_b);
    }

    if (cfg_.ple_buckets >= 2) {
        if (c.ple_keep.size() > 0) {
            bt::Tensor d_u_ple = d_u.clone();
            bt::mul_inplace(d_u_ple, c.ple_keep);
            bt::embedding_lookup_backward(d_u_ple, static_cast<const int32_t*>(b0_dev.data), N, dple_table_);
            bt::embedding_lookup_backward(d_u_ple, static_cast<const int32_t*>(b1_dev.data), N, dple_table_);
        } else {
            bt::embedding_lookup_backward(d_u, static_cast<const int32_t*>(b0_dev.data), N, dple_table_);
            bt::embedding_lookup_backward(d_u, static_cast<const int32_t*>(b1_dev.data), N, dple_table_);
        }
    }
    bt::Tensor d_hn, d_en, d_e_unused;
    bt::linear_backward_batched(w_h_, c.hn, d_u, d_hn, dw_h_, db_D_);
    bt::linear_backward_batched(w_e_, c.en, d_u, d_en, dw_e_, db_D_);
    bt::rms_norm_backward(h_in, g_h_, d_hn, cfg_.rms_norm_eps, d_h_in_out, dg_h_);
    bt::rms_norm_backward(e_in, g_e_, d_en, cfg_.rms_norm_eps, d_e_unused, dg_e_);
}

void DraftTrainer::loss_for_pass(int N, const bt::Tensor& h_hat, const bt::Tensor& h_target,
                                 const bt::Tensor& p_teach, const std::vector<int32_t>& teach_argmax,
                                 float loss_scale, bool need_grad, double& kl_out, double& mse_out, float& top1_out,
                                 bt::Tensor& d_h_hat_out) {
    const float temp = tcfg_.kl_temp;
    bt::Tensor z_pred, p_pred, dz_s, loss_rows, pred_arg_d;
    lin_f32(w_head_short_, h_hat, z_pred);
    bt::argmax_rows(z_pred, pred_arg_d);
    std::vector<int32_t> pred_arg(static_cast<std::size_t>(N));
    pred_arg_d.copy_to_host_raw(pred_arg.data(), pred_arg.size() * sizeof(int32_t));
    int matches = 0;
    for (int i = 0; i < N; ++i) {
        if (pred_arg[static_cast<std::size_t>(i)] == teach_argmax[static_cast<std::size_t>(i)]) ++matches;
    }
    top1_out = static_cast<float>(matches) / static_cast<float>(std::max(1, N));

    bt::scale_inplace(z_pred, 1.0f / temp);
    bt::softmax_xent_fused_batched(z_pred, p_teach, nullptr,
                                   static_cast<const int*>(head_offsets_.data), 1,
                                   p_pred, dz_s, loss_rows);
    const std::vector<float> lr_h = download_f32(loss_rows);
    double ce_sum = 0.0;
    for (float v : lr_h) ce_sum += static_cast<double>(v);
    kl_out = static_cast<double>(temp) * static_cast<double>(temp) * ce_sum / static_cast<double>(N);
    mse_out = static_cast<double>(bt::mse_vec_forward(h_hat, h_target));

    if (need_grad) {
        bt::scale_inplace(dz_s, loss_scale * temp / static_cast<float>(N));
        bt::matmul(dz_s, w_head_short_, d_h_hat_out);
        if (tcfg_.feat_weight != 0.0f) {
            bt::Tensor d_mse;
            bt::mse_vec_backward(h_hat, h_target, d_mse);
            bt::axpby_inplace(d_h_hat_out, d_mse, 1.0f, loss_scale * tcfg_.feat_weight);
        }
    }
}

DraftTrainMetrics DraftTrainer::forward_backward(int B, int T,
                                                 const bt::Tensor& h_in_f32,
                                                 const bt::Tensor& h_target_f32,
                                                 const bt::Tensor& e_in_f32,
                                                 const int32_t* host_b0_idx,
                                                 const int32_t* host_b1_idx,
                                                 const uint8_t* host_mix_mask,
                                                 bool compute_grad) {
    const int N = B * T;
    if (N <= 0 || h_in_f32.rows != N || h_target_f32.rows != N || e_in_f32.rows != N) {
        fail("forward_backward: batch row count mismatch");
    }
    ensure_packed_tables(B, T);
    if (compute_grad) zero_grads();

    bt::Tensor b0_dev = bt::Tensor::empty_on(dev_, N, 1, bt::Dtype::INT32);
    bt::Tensor b1_dev = bt::Tensor::empty_on(dev_, N, 1, bt::Dtype::INT32);
    b0_dev.copy_from_host_raw(host_b0_idx, static_cast<std::size_t>(N) * sizeof(int32_t));
    b1_dev.copy_from_host_raw(host_b1_idx, static_cast<std::size_t>(N) * sizeof(int32_t));

    // Teacher shortlist distribution & top-1 targets (shared across Pass 1 and Pass 2)
    bt::Tensor z_teach, p_teach, teach_arg_d;
    lin_f32(w_head_short_, h_target_f32, z_teach);
    bt::argmax_rows(z_teach, teach_arg_d);
    std::vector<int32_t> teach_arg(static_cast<std::size_t>(N));
    teach_arg_d.copy_to_host_raw(teach_arg.data(), teach_arg.size() * sizeof(int32_t));
    bt::scale_inplace(z_teach, 1.0f / tcfg_.kl_temp);
    bt::softmax_rows_forward(z_teach, p_teach, N, cfg_.shortlist_size);

    DraftTrainMetrics m;
    PassCache c1;
    forward_pass(B, T, h_in_f32, e_in_f32, b0_dev, b1_dev, compute_grad, c1);
    bt::Tensor d_h_hat1;
    loss_for_pass(N, c1.h_hat, h_target_f32, p_teach, teach_arg, 1.0f, compute_grad,
                  m.kl_loss_1, m.feat_mse_1, m.top1_agree_1, d_h_hat1);
    m.total_loss = m.kl_loss_1 + tcfg_.feat_weight * m.feat_mse_1;

    // Optional Step-2 EAGLE self-feeding rollout pass
    if (tcfg_.step2_weight > 0.0f && T >= 2) {
        std::vector<int32_t> gather_idx(static_cast<std::size_t>(N));
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const int row = b * T + t;
                bool use_pred = false;
                if (t > 0) {
                    if (host_mix_mask) {
                        use_pred = host_mix_mask[row] != 0;
                    } else {
                        const float u = static_cast<float>(splitmix64(rng_state_) & 0xffffff) /
                                        static_cast<float>(0x1000000);
                        use_pred = u < tcfg_.step2_mix_prob;
                    }
                }
                gather_idx[static_cast<std::size_t>(row)] = use_pred ? (N + row - 1) : row;
            }
        }
        bt::Tensor idx_dev = bt::Tensor::empty_on(dev_, N, 1, bt::Dtype::INT32);
        idx_dev.copy_from_host_raw(gather_idx.data(), gather_idx.size() * sizeof(int32_t));

        const int H = cfg_.teacher_hidden;
        bt::Tensor h_cat = bt::Tensor::empty_on(dev_, 2 * N, H, bt::Dtype::FP32);
        bt::copy_d2d(h_in_f32, 0, h_cat, 0, N * H);
        bt::copy_d2d(c1.h_hat, 0, h_cat, N * H, N * H);
        bt::Tensor h_in2;
        bt::gather_rows(h_cat, idx_dev, h_in2);

        PassCache c2;
        forward_pass(B, T, h_in2, e_in_f32, b0_dev, b1_dev, compute_grad, c2);
        bt::Tensor d_h_hat2;
        loss_for_pass(N, c2.h_hat, h_target_f32, p_teach, teach_arg, tcfg_.step2_weight, compute_grad,
                      m.kl_loss_2, m.feat_mse_2, m.top1_agree_2, d_h_hat2);
        m.total_loss += tcfg_.step2_weight * (m.kl_loss_2 + tcfg_.feat_weight * m.feat_mse_2);

        if (compute_grad) {
            bt::Tensor d_h_in2, d_h_cat;
            backward_pass(B, T, h_in2, e_in_f32, b0_dev, b1_dev, c2, d_h_hat2, d_h_in2);
            bt::scatter_rows_add(d_h_in2, idx_dev, 2 * N, d_h_cat);
            bt::add_inplace(d_h_hat1, row_view(d_h_cat, N, N));
        }
    }

    if (compute_grad) {
        bt::Tensor d_h_in1_unused;
        backward_pass(B, T, h_in_f32, e_in_f32, b0_dev, b1_dev, c1, d_h_hat1, d_h_in1_unused);
    }
    return m;
}

float DraftTrainer::step_adamw(float lr_scale) {
    ++adam_step_;
    // Compute global gradient L2 norm on GPU (via host sum of per-slot dot/sqnorm — tiny ~15 tensors,
    // or download small grads? Wait: ple_table is 64 MB so compute squared norm cleanly via sum_sq!)
    double sq_sum = 0.0;
    for (auto& sl : slots_) {
        if (sl.is_ple) continue;  // clip dense model params; PLE gradients are sparse per-bucket
        const std::vector<float> gh = download_f32(*sl.grad);
        for (float v : gh) sq_sum += static_cast<double>(v) * static_cast<double>(v);
    }
    const float gnorm = static_cast<float>(std::sqrt(sq_sum));
    const float clip_scale = (tcfg_.grad_clip > 0.0f && gnorm > tcfg_.grad_clip) ? (tcfg_.grad_clip / gnorm) : 1.0f;

    for (auto& sl : slots_) {
        const float lr = (sl.is_ple ? tcfg_.lr_ple : tcfg_.lr) * lr_scale;
        if (!sl.is_ple && clip_scale < 1.0f) {
            bt::scale_inplace(*sl.grad, clip_scale);
        }
        if (sl.decay) {
            const float wd = sl.is_ple ? tcfg_.ple_weight_decay : tcfg_.weight_decay;
            if (wd > 0.0f) bt::scale_inplace(*sl.param, 1.0f - lr * wd);
        }
        bt::adam_step(*sl.param, *sl.grad, sl.m, sl.v, lr, tcfg_.beta1, tcfg_.beta2, tcfg_.eps, adam_step_);
    }
    return gnorm;
}

void DraftTrainer::save_checkpoint(const std::string& dir) const {
    const fs::path p(dir);
    fs::create_directories(p);
    {
        std::ofstream f(p / "config.json");
        if (!f) fail("cannot write config.json in " + dir);
        f << cfg_.to_json();
    }

    const int H = cfg_.teacher_hidden, D = cfg_.hidden;
    std::vector<std::vector<float>> f32_bufs;
    std::vector<std::vector<uint16_t>> f16_bufs;
    std::vector<st::WriteEntry> entries;
    f32_bufs.reserve(64);
    f16_bufs.reserve(64);

    auto add_f32_vec = [&](const std::string& name, const bt::Tensor& t) {
        f32_bufs.push_back(download_f32(t));
        entries.push_back({name, st::Dtype::F32, {static_cast<int64_t>(f32_bufs.back().size())},
                           f32_bufs.back().data(), f32_bufs.back().size() * sizeof(float)});
    };
    auto add_f16_mat = [&](const std::string& name, const bt::Tensor& t) {
        f16_bufs.push_back(to_f16_vec(download_f32(t)));
        entries.push_back({name, st::Dtype::F16, {t.rows, t.cols},
                           f16_bufs.back().data(), f16_bufs.back().size() * sizeof(uint16_t)});
    };

    entries.push_back({"shortlist_ids", st::Dtype::I32, {static_cast<int64_t>(shortlist_ids_.size())},
                       shortlist_ids_.data(), shortlist_ids_.size() * sizeof(int32_t)});
    if (cfg_.ple_buckets >= 2) add_f16_mat("ple_table.weight", ple_table_);
    add_f32_vec("g_h", g_h_);
    add_f32_vec("g_e", g_e_);

    // Pack [w_h (D, H) | w_e (D, H)] column-wise into w_he.weight (D, 2*H) FP16
    {
        const auto wh = download_f32(w_h_);
        const auto we = download_f32(w_e_);
        std::vector<uint16_t> whe(static_cast<std::size_t>(D) * static_cast<std::size_t>(2 * H));
        for (int r = 0; r < D; ++r) {
            for (int c = 0; c < H; ++c) {
                whe[static_cast<std::size_t>(r) * (2 * H) + c] = bt::fp32_to_fp16_bits(wh[static_cast<std::size_t>(r) * H + c]);
                whe[static_cast<std::size_t>(r) * (2 * H) + H + c] = bt::fp32_to_fp16_bits(we[static_cast<std::size_t>(r) * H + c]);
            }
        }
        f16_bufs.push_back(std::move(whe));
        entries.push_back({"w_he.weight", st::Dtype::F16, {D, 2 * H},
                           f16_bufs.back().data(), f16_bufs.back().size() * sizeof(uint16_t)});
    }

    for (int l = 0; l < cfg_.layers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        const auto& L = layers_[static_cast<std::size_t>(l)];
        add_f32_vec(pre + "ln1_g", L.ln1_g);
        // Pack [w_q; w_k; w_v] row-wise into w_qkv.weight (3*D, D) FP16
        {
            const auto wq = to_f16_vec(download_f32(L.w_q));
            const auto wk = to_f16_vec(download_f32(L.w_k));
            const auto wv = to_f16_vec(download_f32(L.w_v));
            std::vector<uint16_t> wqkv;
            wqkv.reserve(wq.size() + wk.size() + wv.size());
            wqkv.insert(wqkv.end(), wq.begin(), wq.end());
            wqkv.insert(wqkv.end(), wk.begin(), wk.end());
            wqkv.insert(wqkv.end(), wv.begin(), wv.end());
            f16_bufs.push_back(std::move(wqkv));
            entries.push_back({pre + "w_qkv.weight", st::Dtype::F16, {3 * D, D},
                               f16_bufs.back().data(), f16_bufs.back().size() * sizeof(uint16_t)});
        }
        add_f16_mat(pre + "w_o.weight", L.w_o);
        add_f32_vec(pre + "ln2_g", L.ln2_g);
        add_f16_mat(pre + "w_gate_up.weight", L.w_gate_up);
        add_f16_mat(pre + "w_down.weight", L.w_down);
    }
    add_f32_vec("final_g", final_g_);
    add_f16_mat("w_out.weight", w_out_);

    st::write_file((p / "model.safetensors").string(), entries);
}

}  // namespace brolm::hf
