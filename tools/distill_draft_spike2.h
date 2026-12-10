#pragma once

// Spike 2 helpers for brolm_distill_draft:
//   2A. Exact Leviathan-Chen stochastic logit_scale calibration on held-out val sequences.
//   2B. Single-pass parallel multi-offset block lookahead probe (k = 1, 2, 3) vs
//       token-conditioned self-fed MTP rollout on the exact same held-out val chunks.

#include "distill_draft_mtp.h"
#include "brolm/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

namespace distill_mtp {

struct SeqCacheRec {
    std::vector<uint16_t> h_bf16;   // (L, SH) BF16
    std::vector<uint16_t> e_f16;    // (L - 1, H) FP16
    std::vector<uint16_t> xt_f16;   // (L - 1, H) FP16 (teacher post-mixer x[1..L-1])
};

// Grid-search optimal scalar `logit_scale` maximizing expected Leviathan-Chen
// stochastic acceptance E[min(1, p/q)] = sum_i min(p_i, q_i) at T=0.7, topK=40, topP=0.9.
inline float calibrate_logit_scale(
    NativeMtp& mtp,
    const std::vector<SeqCacheRec>& va_seqs,
    int seq_T, int H, int V_short,
    const bt::Tensor& d_gu16, const bt::Tensor& d_dn16,
    const bt::Tensor& w_head_short,
    bt::Device dev) {
    const int n_eval = std::min<int>(static_cast<int>(va_seqs.size()), 8);
    const int L = seq_T + 1;
    std::vector<std::vector<float>> pred_rows, teach_rows;
    pred_rows.reserve(static_cast<std::size_t>(n_eval) * 32);
    teach_rows.reserve(static_cast<std::size_t>(n_eval) * 32);

    for (int ci = 0; ci < n_eval; ++ci) {
        const auto& sr = va_seqs[static_cast<std::size_t>(ci)];
        bt::Tensor h_bf = bt::Tensor::from_raw_bytes_on(dev, sr.h_bf16.data(), L, mtp.SH, bt::Dtype::BF16, sr.h_bf16.size() * 2);
        bt::Tensor h32;
        bt::cast(h_bf, h32, bt::Dtype::FP32);
        bt::Tensor e1 = bt::Tensor::from_raw_bytes_on(dev, sr.e_f16.data(), seq_T, H, bt::Dtype::FP16, sr.e_f16.size() * 2);
        bt::Tensor xt = bt::Tensor::from_raw_bytes_on(dev, sr.xt_f16.data(), seq_T, H, bt::Dtype::FP16, sr.xt_f16.size() * 2);
        bt::Tensor h_in = flat_view(h32, 0, seq_T, mtp.SH);
        bt::Tensor h_out, x_pred;
        mtp.forward_seq(h_in, e1, false, &d_gu16, &d_dn16, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, h_out, x_pred);

        bt::Tensor zp, zt;
        lin(w_head_short, x_pred, zp);
        lin(w_head_short, xt, zt);
        std::vector<uint16_t> zp16(static_cast<std::size_t>(seq_T) * V_short);
        std::vector<uint16_t> zt16(static_cast<std::size_t>(seq_T) * V_short);
        zp.copy_to_host_raw(zp16.data(), zp16.size() * 2);
        zt.copy_to_host_raw(zt16.data(), zt16.size() * 2);

        // Subsample every 8th position (32 positions x 8 chunks = 256 held-out positions)
        for (int t = 0; t < seq_T; t += 8) {
            std::vector<float> pr(static_cast<std::size_t>(V_short)), tr(static_cast<std::size_t>(V_short));
            const std::size_t off = static_cast<std::size_t>(t) * V_short;
            for (int v = 0; v < V_short; ++v) {
                pr[static_cast<std::size_t>(v)] = bt::fp16_bits_to_fp32(zp16[off + v]);
                tr[static_cast<std::size_t>(v)] = bt::fp16_bits_to_fp32(zt16[off + v]);
            }
            pred_rows.push_back(std::move(pr));
            teach_rows.push_back(std::move(tr));
        }
    }

    brolm::SamplingParams sp;
    sp.temperature = 0.7f;
    sp.top_p = 0.9f;
    sp.top_k = 40;

    std::vector<std::vector<float>> p_rows(teach_rows.size());
    for (std::size_t i = 0; i < teach_rows.size(); ++i) {
        p_rows[i] = brolm::compute_sampling_probs(teach_rows[i].data(), V_short, sp);
    }

    const float scales[] = {0.60f, 0.70f, 0.80f, 0.85f, 0.90f, 0.95f, 1.00f, 1.05f, 1.10f, 1.20f, 1.35f};
    float best_scale = 1.0f;
    double best_acc = -1.0;
    std::vector<float> scaled(static_cast<std::size_t>(V_short));
    for (float sc : scales) {
        double acc_sum = 0.0;
        for (std::size_t i = 0; i < pred_rows.size(); ++i) {
            for (int v = 0; v < V_short; ++v) scaled[static_cast<std::size_t>(v)] = pred_rows[i][static_cast<std::size_t>(v)] * sc;
            const auto q = brolm::compute_sampling_probs(scaled.data(), V_short, sp);
            double overlap = 0.0;
            for (int v = 0; v < V_short; ++v) overlap += std::min(p_rows[i][static_cast<std::size_t>(v)], q[static_cast<std::size_t>(v)]);
            acc_sum += overlap;
        }
        const double mean_acc = acc_sum / static_cast<double>(std::max<std::size_t>(1, pred_rows.size()));
        std::printf("  [calibrate T=0.7] scale=%.2f -> expected Leviathan-Chen accept=%.2f%%\n", sc, mean_acc * 100.0);
        if (mean_acc > best_acc) {
            best_acc = mean_acc;
            best_scale = sc;
        }
    }
    std::printf("[calibrate] selected logit_scale=%.2f (expected T=0.7 accept=%.2f%%)\n", best_scale, best_acc * 100.0);
    std::fflush(stdout);
    return best_scale;
}

// Probe 2B: Train 3 lightweight single-pass parallel offset heads (k = 1, 2, 3) mapping
// x_j0[t] -> x_teach[t + k] WITHOUT intermediate token conditioning, and compare held-out
// per-offset Top-1 and expected tau against token-conditioned self-fed MTP (j = 0, 1, 2, 3).
inline void run_parallel_lookahead_probe(
    NativeMtp& mtp,
    const std::vector<SeqCacheRec>& tr_seqs,
    const std::vector<SeqCacheRec>& va_seqs,
    int seq_T, int H,
    const bt::Tensor& d_gu16, const bt::Tensor& d_dn16,
    const bt::Tensor& s2_g, const bt::Tensor& s2_wa16, const bt::Tensor& s2_wb16,
    const bt::Tensor& w_head_short,
    bt::Device dev, bt::Dtype dt, uint64_t& rng) {
    const int L = seq_T + 1;
    const int n_va = static_cast<int>(va_seqs.size());
    const int n_tr = std::min<int>(static_cast<int>(tr_seqs.size()), 96);
    const auto t0 = clk::now();

    // 1. Measure sequential self-fed MTP Top-1 across j = 0, 1, 2, 3 on held-out val
    double seq_top1[4] = {0, 0, 0, 0};
    std::vector<std::vector<uint16_t>> va_x0(static_cast<std::size_t>(n_va));
    for (int ci = 0; ci < n_va; ++ci) {
        const auto& sr = va_seqs[static_cast<std::size_t>(ci)];
        bt::Tensor h_bf = bt::Tensor::from_raw_bytes_on(dev, sr.h_bf16.data(), L, mtp.SH, bt::Dtype::BF16, sr.h_bf16.size() * 2);
        bt::Tensor h32;
        bt::cast(h_bf, h32, bt::Dtype::FP32);
        bt::Tensor e_all = bt::Tensor::from_raw_bytes_on(dev, sr.e_f16.data(), seq_T, H, bt::Dtype::FP16, sr.e_f16.size() * 2);
        bt::Tensor xt_all = bt::Tensor::from_raw_bytes_on(dev, sr.xt_f16.data(), seq_T, H, bt::Dtype::FP16, sr.xt_f16.size() * 2);

        bt::Tensor h_cur = flat_view(h32, 0, seq_T, mtp.SH);
        for (int j = 0; j < 4; ++j) {
            const int Tj = seq_T - j;
            bt::Tensor h_in = flat_view(h_cur, 0, Tj, mtp.SH);
            bt::Tensor ej = flat_view(e_all, static_cast<std::size_t>(j) * H, Tj, H);
            bt::Tensor xtj = flat_view(xt_all, static_cast<std::size_t>(j) * H, Tj, H);
            bt::Tensor h_next, xj;
            mtp.forward_seq(h_in, ej, false, &d_gu16, &d_dn16,
                            j == 0 ? nullptr : &s2_g,
                            j == 0 ? nullptr : &s2_wa16,
                            j == 0 ? nullptr : &s2_wb16,
                            nullptr, nullptr, nullptr, h_next, xj);
            seq_top1[j] += eval_top1_vs_teacher(xj, xtj, w_head_short);
            if (j == 0) {
                va_x0[static_cast<std::size_t>(ci)].resize(static_cast<std::size_t>(seq_T) * H);
                xj.copy_to_host_raw(va_x0[static_cast<std::size_t>(ci)].data(), va_x0[static_cast<std::size_t>(ci)].size() * 2);
            }
            h_cur = std::move(h_next);
        }
    }
    for (int j = 0; j < 4; ++j) seq_top1[j] /= std::max(1, n_va);

    // 2. Collect x0[t] and x_target[t+k] on n_tr chunks using teacher MTP x0 as proxy for xt
    std::vector<std::vector<uint16_t>> tr_x0(static_cast<std::size_t>(n_tr));
    for (int ci = 0; ci < n_tr; ++ci) {
        const auto& sr = tr_seqs[static_cast<std::size_t>(ci)];
        bt::Tensor h_bf = bt::Tensor::from_raw_bytes_on(dev, sr.h_bf16.data(), L, mtp.SH, bt::Dtype::BF16, sr.h_bf16.size() * 2);
        bt::Tensor h32;
        bt::cast(h_bf, h32, bt::Dtype::FP32);
        bt::Tensor e1 = bt::Tensor::from_raw_bytes_on(dev, sr.e_f16.data(), seq_T, H, bt::Dtype::FP16, sr.e_f16.size() * 2);
        bt::Tensor h_out, x0;
        mtp.forward_seq(flat_view(h32, 0, seq_T, mtp.SH), e1, false, &d_gu16, &d_dn16,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, h_out, x0);
        tr_x0[static_cast<std::size_t>(ci)].resize(static_cast<std::size_t>(seq_T) * H);
        x0.copy_to_host_raw(tr_x0[static_cast<std::size_t>(ci)].data(), tr_x0[static_cast<std::size_t>(ci)].size() * 2);
    }

    // Train 3 parallel unconditioned offset heads (k = 1, 2, 3): x_pred_k = x0 + Wb(SiLU(Wa(x0)))
    const int R = 512;
    double par_top1[4] = {seq_top1[0], 0, 0, 0};
    for (int k = 1; k <= 3; ++k) {
        bt::Tensor wa = make_xavier(dev, R, H, rng, 0.5f);
        bt::Tensor wb = bt::Tensor::zeros_on(dev, H, R, bt::Dtype::FP32);
        bt::Tensor dwa = bt::Tensor::zeros_on(dev, R, H, bt::Dtype::FP32);
        bt::Tensor dwb = bt::Tensor::zeros_on(dev, H, R, bt::Dtype::FP32);
        bt::Tensor mwa = bt::Tensor::zeros_on(dev, R, H, bt::Dtype::FP32), vwa = bt::Tensor::zeros_on(dev, R, H, bt::Dtype::FP32);
        bt::Tensor mwb = bt::Tensor::zeros_on(dev, H, R, bt::Dtype::FP32), vwb = bt::Tensor::zeros_on(dev, H, R, bt::Dtype::FP32);
        bt::Tensor db_r = bt::Tensor::zeros_on(dev, R, 1, bt::Dtype::FP32), db_h = bt::Tensor::zeros_on(dev, H, 1, bt::Dtype::FP32);

        const int Tk = seq_T - k;
        int step = 0;
        for (int ep = 0; ep < 6; ++ep) {
            for (int ci = 0; ci < n_tr; ++ci) {
                ++step;
                const auto& xseq = tr_x0[static_cast<std::size_t>(ci)];
                bt::Tensor x16_in = bt::Tensor::from_raw_bytes_on(dev, xseq.data(), Tk, H, bt::Dtype::FP16, static_cast<std::size_t>(Tk) * H * 2);
                bt::Tensor x16_tg = bt::Tensor::from_raw_bytes_on(dev, xseq.data() + static_cast<std::size_t>(k) * H, Tk, H, bt::Dtype::FP16, static_cast<std::size_t>(Tk) * H * 2);
                bt::Tensor xin, xtg;
                bt::cast(x16_in, xin, bt::Dtype::FP32);
                bt::cast(x16_tg, xtg, bt::Dtype::FP32);
                bt::axpby_inplace(xtg, xin, 1.0f, -1.0f);  // delta target

                bt::Tensor h1, a1, pred, dp, da1, dh1, dx_un;
                lin_f32(wa, xin, h1);
                bt::silu_forward(h1, a1);
                lin_f32(wb, a1, pred);
                bt::mse_vec_backward(pred, xtg, dp);
                dwa.zero(); dwb.zero();
                bt::linear_backward_batched(wb, a1, dp, da1, dwb, db_h);
                bt::silu_backward(h1, da1, dh1);
                bt::linear_backward_batched(wa, xin, dh1, dx_un, dwa, db_r);
                bt::adam_step(wa, dwa, mwa, vwa, 1e-3f, 0.9f, 0.95f, 1e-8f, step);
                bt::adam_step(wb, dwb, mwb, vwb, 1e-3f, 0.9f, 0.95f, 1e-8f, step);
            }
        }
        bt::Tensor wa16, wb16;
        bt::cast(wa, wa16, dt);
        bt::cast(wb, wb16, dt);
        double t1 = 0.0;
        for (int ci = 0; ci < n_va; ++ci) {
            const auto& xseq = va_x0[static_cast<std::size_t>(ci)];
            const auto& sr = va_seqs[static_cast<std::size_t>(ci)];
            bt::Tensor xin = bt::Tensor::from_raw_bytes_on(dev, xseq.data(), Tk, H, dt, static_cast<std::size_t>(Tk) * H * 2);
            bt::Tensor xtg = bt::Tensor::from_raw_bytes_on(dev, sr.xt_f16.data() + static_cast<std::size_t>(k) * H, Tk, H, dt, static_cast<std::size_t>(Tk) * H * 2);
            bt::Tensor h1, pred;
            lin(wa16, xin, h1);
            bt::silu_forward(h1, h1);
            lin(wb16, h1, pred);
            bt::add_inplace(pred, xin);
            t1 += eval_top1_vs_teacher(pred, xtg, w_head_short);
        }
        par_top1[k] = t1 / std::max(1, n_va);
    }

    auto expected_tau = [](const double p[4]) {
        double tau = 1.0, prod = 1.0;
        for (int j = 0; j < 4; ++j) { prod *= p[j]; tau += prod; }
        return tau;
    };
    std::printf("\n[Probe 2B | %.1fs] Token-Conditioned Self-Fed MTP vs Single-Pass Parallel Block Lookahead (val 8,192 tok):\n",
                sec_since(t0));
    std::printf("  Self-Fed MTP (conditioned):  j=0: %.2f%% | j=1: %.2f%% | j=2: %.2f%% | j=3: %.2f%%  => E[tok/step]=%.2f\n",
                seq_top1[0] * 100.0, seq_top1[1] * 100.0, seq_top1[2] * 100.0, seq_top1[3] * 100.0, expected_tau(seq_top1));
    std::printf("  Parallel Block (uncond.):    j=0: %.2f%% | j=1: %.2f%% | j=2: %.2f%% | j=3: %.2f%%  => E[tok/step]=%.2f\n\n",
                par_top1[0] * 100.0, par_top1[1] * 100.0, par_top1[2] * 100.0, par_top1[3] * 100.0, expected_tau(par_top1));
    std::fflush(stdout);
}

}  // namespace distill_mtp
