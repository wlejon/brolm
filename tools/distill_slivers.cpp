// brolm_distill_slivers — Fast unpadded packed-varlen GPU distillation of
// cache-resident ReflexModel slivers with configurable per-model layer depth (`name:layers`)
// and Qwen4-35B-A3B projection cache (`teacher_init.safetensors`, `--reuse-init`).

#include "distill_copy_head.h"
#include "distill_slivers_init.h"
#include "distill_slivers_jsonl.h"

#include "brolm/detail/compute.h"
#include "brolm/hf.h"
#include "brolm/hf_reflex.h"
#include "brolm/qwen_tokenizer.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

double sec_since(clk::time_point t0) { return std::chrono::duration<double>(clk::now() - t0).count(); }

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void lin_f32(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y) {
    bt::linear_forward_batched_ex(W, nullptr, X, 0, bt::kLinearEpiStore, nullptr, Y);
}

bt::Tensor make_xavier(bt::Device dev, int rows, int cols, uint64_t& rng, float scale = 1.0f) {
    std::vector<float> h(static_cast<std::size_t>(rows) * cols);
    const float lim = scale * std::sqrt(6.0f / static_cast<float>(rows + cols));
    for (float& v : h) {
        const float u = static_cast<float>(splitmix64(rng) & 0xffffff) / static_cast<float>(0x1000000);
        v = (u * 2.0f - 1.0f) * lim;
    }
    return bt::Tensor::from_host_on(dev, h.data(), rows, cols);
}

std::vector<float> download_f32(const bt::Tensor& t) {
    std::vector<float> out(static_cast<std::size_t>(t.size()));
    t.copy_to_host_raw(out.data(), out.size() * 4);
    return out;
}

std::vector<uint16_t> to_f16_vec(const std::vector<float>& f) {
    std::vector<uint16_t> out(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) out[i] = bt::fp32_to_fp16_bits(f[i]);
    return out;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

struct LayerW {
    bt::Tensor ln1_g, w_q, w_k, w_v, w_o;
    bt::Tensor ln2_g, w_gate_up, w_down;
};

struct ModelTask {
    std::string name;
    int layers = 0;
    bool use_copy = false;
    std::vector<sliver_data::Sample> tr_raw, va_raw;
    std::vector<sliver_data::PackedSample> tr_pack;
};

void train_one_sliver(const std::string& name,
                      const std::string& out_dir,
                      const std::string& tok_path,
                      const brolm::qwen::Tokenizer& tok,
                      bt::Device dev,
                      int V, int V_short, int eos_id,
                      int D, int I, int Lcnt, int heads, int hd, int ple_buckets, int seq_T,
                      bool use_copy, int epochs, int batch_size, float lr_max,
                      const std::vector<int32_t>& shortlist_ids,
                      const std::vector<int32_t>& vocab_to_short,
                      const std::vector<int32_t>& alt_short,
                      const bt::Tensor& init_tok_emb,
                      const bt::Tensor& init_head,
                      const std::vector<sliver_data::PackedSample>& tr_pack,
                      const std::vector<sliver_data::Sample>& va_raw,
                      const std::vector<uint8_t>& is_entity_oov,
                      const std::string& init_from_dir,
                      uint64_t seed) {
    const auto t0 = clk::now();
    uint64_t rng = seed;
    const int eff_B = std::min<int>(batch_size, std::max<int>(1, static_cast<int>(tr_pack.size())));
    const int half = hd / 2;

    bt::Tensor tok_embed = init_tok_emb.clone();
    bt::Tensor ple_table = bt::Tensor::zeros_on(dev, ple_buckets, D, bt::Dtype::FP32);
    std::vector<LayerW> L(Lcnt), dL(Lcnt), mL(Lcnt), vL(Lcnt);
    std::vector<float> ones_d(static_cast<std::size_t>(D), 1.0f);
    for (int l = 0; l < Lcnt; ++l) {
        L[l].ln1_g = bt::Tensor::from_host_on(dev, ones_d.data(), D, 1);
        L[l].w_q = make_xavier(dev, D, D, rng, 0.5f);
        L[l].w_k = make_xavier(dev, D, D, rng, 0.5f);
        L[l].w_v = make_xavier(dev, D, D, rng, 0.5f);
        L[l].w_o = make_xavier(dev, D, D, rng, 0.5f);
        L[l].ln2_g = bt::Tensor::from_host_on(dev, ones_d.data(), D, 1);
        L[l].w_gate_up = make_xavier(dev, 2 * I, D, rng, 0.5f);
        L[l].w_down = make_xavier(dev, D, I, rng, 0.5f);
    }
    bt::Tensor final_g = bt::Tensor::from_host_on(dev, ones_d.data(), D, 1);
    bt::Tensor w_head = init_head.clone();

    constexpr int Dc = 256;
    bt::Tensor w_cq, w_ck, w_ck_prev, w_cg, b_cg, w_cs, b_cs, copy_ind, w_rg, w_align;
    bt::Tensor d_cq, m_cq, v_cq, d_ck, m_ck, v_ck, d_ckp, m_ckp, v_ckp;
    bt::Tensor d_cg, m_cg, v_cg, d_bcg, m_bcg, v_bcg;
    bt::Tensor d_cs, m_cs, v_cs, d_bcs, m_bcs, v_bcs, d_ind, m_ind, v_ind;
    bt::Tensor d_wrg, m_wrg, v_wrg, d_walign, m_walign, v_walign;
    if (use_copy) {
        w_cq = make_xavier(dev, Dc, D, rng, 0.5f);
        w_ck = make_xavier(dev, Dc, D, rng, 0.5f);
        w_ck_prev = make_xavier(dev, Dc, D, rng, 0.5f);
        w_cg = bt::Tensor::zeros_on(dev, 1, D, bt::Dtype::FP32);
        b_cg = bt::Tensor::zeros_on(dev, 1, 1, bt::Dtype::FP32);
        w_cs = bt::Tensor::zeros_on(dev, 1, D, bt::Dtype::FP32);
        b_cs = bt::Tensor::zeros_on(dev, 1, 1, bt::Dtype::FP32);
        const float init_ind[2] = {2.5f, 2.5f};
        copy_ind = bt::Tensor::from_host_on(dev, init_ind, 2, 1);
        w_rg = bt::Tensor::zeros_on(dev, 1, Dc, bt::Dtype::FP32);
        w_align = bt::Tensor::zeros_on(dev, 1, 1, bt::Dtype::FP32);
    }
    sliver_init::try_load_warm_start(
        init_from_dir, name, dev, D, I, Lcnt, V_short, ple_buckets, Dc, use_copy, shortlist_ids,
        tok_embed, ple_table, L, final_g, w_head,
        w_cq, w_ck, w_ck_prev, w_cg, b_cg, w_cs, b_cs, copy_ind, w_rg, w_align);

    struct Slot { bt::Tensor *w, *g, *m, *v; bool decay; };
    std::vector<Slot> slots;
    auto reg = [&](bt::Tensor& w, bt::Tensor& g, bt::Tensor& m, bt::Tensor& v, bool decay) {
        g = bt::Tensor::zeros_on(dev, w.rows, w.cols, bt::Dtype::FP32);
        m = bt::Tensor::zeros_on(dev, w.rows, w.cols, bt::Dtype::FP32);
        v = bt::Tensor::zeros_on(dev, w.rows, w.cols, bt::Dtype::FP32);
        slots.push_back({&w, &g, &m, &v, decay});
    };
    bt::Tensor d_tok, m_tok, v_tok, d_ple, m_ple, v_ple, d_fg, m_fg, v_fg, d_hd, m_hd, v_hd;
    reg(tok_embed, d_tok, m_tok, v_tok, true);
    reg(ple_table, d_ple, m_ple, v_ple, true);
    for (int l = 0; l < Lcnt; ++l) {
        reg(L[l].ln1_g, dL[l].ln1_g, mL[l].ln1_g, vL[l].ln1_g, false);
        reg(L[l].w_q, dL[l].w_q, mL[l].w_q, vL[l].w_q, true);
        reg(L[l].w_k, dL[l].w_k, mL[l].w_k, vL[l].w_k, true);
        reg(L[l].w_v, dL[l].w_v, mL[l].w_v, vL[l].w_v, true);
        reg(L[l].w_o, dL[l].w_o, mL[l].w_o, vL[l].w_o, true);
        reg(L[l].ln2_g, dL[l].ln2_g, mL[l].ln2_g, vL[l].ln2_g, false);
        reg(L[l].w_gate_up, dL[l].w_gate_up, mL[l].w_gate_up, vL[l].w_gate_up, true);
        reg(L[l].w_down, dL[l].w_down, mL[l].w_down, vL[l].w_down, true);
    }
    reg(final_g, d_fg, m_fg, v_fg, false);
    reg(w_head, d_hd, m_hd, v_hd, true);
    if (use_copy) {
        reg(w_cq, d_cq, m_cq, v_cq, true);
        reg(w_ck, d_ck, m_ck, v_ck, true);
        reg(w_ck_prev, d_ckp, m_ckp, v_ckp, true);
        reg(w_cg, d_cg, m_cg, v_cg, false);
        reg(b_cg, d_bcg, m_bcg, v_bcg, false);
        reg(w_cs, d_cs, m_cs, v_cs, false);
        reg(b_cs, d_bcs, m_bcs, v_bcs, false);
        reg(copy_ind, d_ind, m_ind, v_ind, false);
        reg(w_rg, d_wrg, m_wrg, v_wrg, false);
        reg(w_align, d_walign, m_walign, v_walign, false);
    }

    // Precompute single [seq_T, hd/2] RoPE table; each batch packs exact unpadded positions!
    std::vector<float> cos_base(static_cast<std::size_t>(seq_T) * half), sin_base(cos_base.size());
    for (int t = 0; t < seq_T; ++t) {
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(t) * std::pow(10000.0, -2.0 * i / hd);
            cos_base[static_cast<std::size_t>(t) * half + i] = static_cast<float>(std::cos(ang));
            sin_base[static_cast<std::size_t>(t) * half + i] = static_cast<float>(std::sin(ang));
        }
    }
    int32_t ho[2] = {0, V_short};
    bt::Tensor head_off_d = bt::Tensor::empty_on(dev, 2, 1, bt::Dtype::INT32);
    head_off_d.copy_from_host_raw(ho, sizeof(ho));
    bt::Tensor db_D = bt::Tensor::zeros_on(dev, D, 1, bt::Dtype::FP32);
    bt::Tensor db_2I = bt::Tensor::zeros_on(dev, 2 * I, 1, bt::Dtype::FP32);
    bt::Tensor db_V = bt::Tensor::zeros_on(dev, V_short, 1, bt::Dtype::FP32);
    bt::Tensor db_Dc = bt::Tensor::zeros_on(dev, Dc, 1, bt::Dtype::FP32);
    bt::Tensor db_1 = bt::Tensor::zeros_on(dev, 1, 1, bt::Dtype::FP32);

    double avg_len = 0.0;
    for (const auto& ps : tr_pack) avg_len += static_cast<double>(ps.ids.size());
    avg_len /= std::max<std::size_t>(1, tr_pack.size());

    std::vector<int> perm(tr_pack.size());
    std::iota(perm.begin(), perm.end(), 0);
    const int n_batches = std::max<int>(1, static_cast<int>(tr_pack.size()) / eff_B);
    const int total_steps = n_batches * epochs;
    int gstep = 0;

    std::printf("[sliver:%s] training %dL%s D=%d I=%d V_short=%d avg_len=%.0f (train=%zu, val=%zu, %d ep x %d batches, unpadded)...\n",
                name.c_str(), Lcnt, use_copy ? "+copy" : "", D, I, V_short, avg_len, tr_pack.size(), va_raw.size(), epochs, n_batches);
    std::fflush(stdout);

    for (int ep = 1; ep <= epochs; ++ep) {
        for (std::size_t i = perm.size(); i > 1; --i) {
            std::swap(perm[i - 1], perm[static_cast<std::size_t>(splitmix64(rng) % i)]);
        }
        double ep_loss = 0.0;
        int ep_active = 0;

        for (int bi = 0; bi < n_batches; ++bi) {
            ++gstep;
            const float prog = static_cast<float>(gstep) / static_cast<float>(std::max(1, total_steps));
            const float lr = lr_max * (gstep <= 20 ? static_cast<float>(gstep) / 20.0f
                                                   : (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * prog))));

            // Pack true unpadded sequences for this batch
            std::vector<int32_t> cu_h(static_cast<std::size_t>(eff_B + 1), 0);
            int max_seqlen = 1;
            for (int b = 0; b < eff_B; ++b) {
                const auto& ps = tr_pack[static_cast<std::size_t>(perm[(static_cast<std::size_t>(bi) * eff_B + b) % tr_pack.size()])];
                const int lb = std::max(1, static_cast<int>(ps.ids.size()) - 1);
                cu_h[static_cast<std::size_t>(b + 1)] = cu_h[static_cast<std::size_t>(b)] + lb;
                if (lb > max_seqlen) max_seqlen = lb;
            }
            const int N_b = cu_h.back();

            std::vector<int32_t> sl_idx_h(static_cast<std::size_t>(N_b)), sl_raw_h(static_cast<std::size_t>(N_b), -1),
                b0_h(static_cast<std::size_t>(N_b)), b1_h(static_cast<std::size_t>(N_b));
            std::vector<uint8_t> zero_tok_h(static_cast<std::size_t>(N_b), 0);
            std::vector<float> c_h(static_cast<std::size_t>(N_b) * half), s_h(static_cast<std::size_t>(N_b) * half);
            std::vector<int32_t> act_rows, act_seq_base, act_ns;
            std::vector<std::pair<int32_t, const std::vector<std::pair<int32_t, float>>*>> act_tgts;
            act_rows.reserve(static_cast<std::size_t>(eff_B) * 32);
            act_seq_base.reserve(static_cast<std::size_t>(eff_B) * 32);
            act_ns.reserve(static_cast<std::size_t>(eff_B) * 32);
            act_tgts.reserve(static_cast<std::size_t>(eff_B) * 32);

            auto is_sim_oov_tok = [&](int32_t vid, uint64_t oov_salt) -> bool {
                const int32_t sidx = (vid >= 0 && vid < V) ? vocab_to_short[static_cast<std::size_t>(vid)] : -1;
                if (sidx < 0) return true;
                if (!use_copy || is_entity_oov.empty() || vid < 0 || vid >= V) return false;
                const int32_t peer_sidx = (sidx < V_short) ? alt_short[static_cast<std::size_t>(sidx)] : -1;
                const int32_t peer_vid = (peer_sidx >= 0) ? shortlist_ids[static_cast<std::size_t>(peer_sidx)] : -1;
                const bool ent = (is_entity_oov[static_cast<std::size_t>(vid)] != 0) ||
                                 (peer_vid >= 0 && peer_vid < V && is_entity_oov[static_cast<std::size_t>(peer_vid)] != 0);
                if (!ent) return false;
                const int32_t canon = (peer_vid >= 0) ? std::min(vid, peer_vid) : vid;
                uint64_t oov_k = oov_salt ^ static_cast<uint64_t>(static_cast<uint32_t>(canon));
                return (splitmix64(oov_k) & 1ULL) == 0ULL;
            };

            for (int b = 0; b < eff_B; ++b) {
                const auto& ps = tr_pack[static_cast<std::size_t>(perm[(static_cast<std::size_t>(bi) * eff_B + b) % tr_pack.size()])];
                const int seqL = static_cast<int>(ps.ids.size());
                const int lb = std::max(1, seqL - 1);
                const int base_r = cu_h[static_cast<std::size_t>(b)];
                const uint64_t oov_salt = splitmix64(rng);
                int32_t prev = eos_id;
                for (int t = 0; t < lb; ++t) {
                    const int r = base_r + t;
                    const int32_t cur = ps.ids[static_cast<std::size_t>(t)];
                    const int32_t raw_sidx = (cur >= 0 && cur < V) ? vocab_to_short[static_cast<std::size_t>(cur)] : -1;
                    sl_raw_h[static_cast<std::size_t>(r)] = raw_sidx;
                    sl_idx_h[static_cast<std::size_t>(r)] = (raw_sidx >= 0) ? raw_sidx : 0;
                    zero_tok_h[static_cast<std::size_t>(r)] = is_sim_oov_tok(cur, oov_salt) ? 1 : 0;
                    const auto [hb0, hb1] = brolm::hf::reflex_ple_hash(prev, cur, ple_buckets);
                    b0_h[static_cast<std::size_t>(r)] = hb0;
                    b1_h[static_cast<std::size_t>(r)] = hb1;
                    prev = cur;
                    std::memcpy(c_h.data() + static_cast<std::size_t>(r) * half,
                                cos_base.data() + static_cast<std::size_t>(t) * half, static_cast<std::size_t>(half) * 4);
                    std::memcpy(s_h.data() + static_cast<std::size_t>(r) * half,
                                sin_base.data() + static_cast<std::size_t>(t) * half, static_cast<std::size_t>(half) * 4);

                    if (t >= ps.prompt_len - 1 && t < seqL - 1) {
                        const int32_t nxt = ps.ids[static_cast<std::size_t>(t + 1)];
                        const int32_t ns = (nxt >= 0 && nxt < V) ? vocab_to_short[static_cast<std::size_t>(nxt)] : -1;
                        if (ns >= 0) {
                            act_rows.push_back(r);
                            act_seq_base.push_back(base_r);
                            act_ns.push_back(ns);
                            const auto* soft = (ps.has_teacher && t < static_cast<int>(ps.teach_topk.size()) && !ps.teach_topk[static_cast<std::size_t>(t)].empty())
                                                   ? &ps.teach_topk[static_cast<std::size_t>(t)]
                                                   : nullptr;
                            act_tgts.push_back({ns, soft});
                        }
                    }
                }
            }
            const int K_act = static_cast<int>(act_rows.size());
            if (K_act == 0) continue;

            bt::Tensor p_act_d;
            if (!use_copy) {
                std::vector<float> p_act_h(static_cast<std::size_t>(K_act) * V_short, 0.0f);
                for (int k = 0; k < K_act; ++k) {
                    float* row = p_act_h.data() + static_cast<std::size_t>(k) * V_short;
                    const int32_t ns = act_tgts[static_cast<std::size_t>(k)].first;
                    const auto* soft = act_tgts[static_cast<std::size_t>(k)].second;
                    if (soft) {
                        row[ns] += 0.85f;
                        for (const auto& [tid, tp] : *soft) row[tid] += 0.15f * tp;
                    } else {
                        const float ls = 0.02f / static_cast<float>(V_short);
                        for (int vv = 0; vv < V_short; ++vv) row[vv] = ls;
                        row[ns] += 0.98f;
                    }
                }
                p_act_d = bt::Tensor::from_host_on(dev, p_act_h.data(), K_act, V_short);
            }

            bt::Tensor cu_d = bt::Tensor::empty_on(dev, eff_B + 1, 1, bt::Dtype::INT32);
            cu_d.copy_from_host_raw(cu_h.data(), cu_h.size() * 4);
            const int32_t* cu_ptr = static_cast<const int32_t*>(cu_d.data);
            bt::Tensor cos_rep = bt::Tensor::from_host_on(dev, c_h.data(), N_b, half);
            bt::Tensor sin_rep = bt::Tensor::from_host_on(dev, s_h.data(), N_b, half);
            bt::Tensor sl_idx_d = bt::Tensor::empty_on(dev, N_b, 1, bt::Dtype::INT32);
            bt::Tensor b0_d = bt::Tensor::empty_on(dev, N_b, 1, bt::Dtype::INT32);
            bt::Tensor b1_d = bt::Tensor::empty_on(dev, N_b, 1, bt::Dtype::INT32);
            sl_idx_d.copy_from_host_raw(sl_idx_h.data(), sl_idx_h.size() * 4);
            b0_d.copy_from_host_raw(b0_h.data(), b0_h.size() * 4);
            b1_d.copy_from_host_raw(b1_h.data(), b1_h.size() * 4);
            bt::Tensor act_idx_d = bt::Tensor::empty_on(dev, K_act, 1, bt::Dtype::INT32);
            act_idx_d.copy_from_host_raw(act_rows.data(), act_rows.size() * 4);

            // Forward
            std::vector<bt::Tensor> u_in(Lcnt + 1), u_mid(Lcnt), x1(Lcnt), q_raw(Lcnt), k_raw(Lcnt), q(Lcnt), k(Lcnt), v(Lcnt), attn(Lcnt), x2(Lcnt), gu(Lcnt), mlp(Lcnt);
            bt::Tensor ple0, ple1, tok_keep, ple_keep;
            bt::embedding_lookup_forward(tok_embed, static_cast<const int32_t*>(sl_idx_d.data), N_b, u_in[0]);
            bt::embedding_lookup_forward(ple_table, static_cast<const int32_t*>(b0_d.data), N_b, ple0);
            bt::embedding_lookup_forward(ple_table, static_cast<const int32_t*>(b1_d.data), N_b, ple1);
            bt::add_inplace(ple0, ple1);
            {
                std::vector<float> tm(static_cast<std::size_t>(N_b) * D, 1.0f);
                std::vector<float> mk(static_cast<std::size_t>(N_b) * D, 0.0f);
                for (int r = 0; r < N_b; ++r) {
                    if (zero_tok_h[static_cast<std::size_t>(r)]) {
                        std::fill_n(tm.data() + static_cast<std::size_t>(r) * D, D, 0.0f);
                        std::fill_n(mk.data() + static_cast<std::size_t>(r) * D, D, 1.0f);
                    } else if ((splitmix64(rng) & 3ULL) != 0ULL) {
                        std::fill_n(mk.data() + static_cast<std::size_t>(r) * D, D, 1.3333333f);
                    }
                }
                tok_keep = bt::Tensor::from_host_on(dev, tm.data(), N_b, D);
                ple_keep = bt::Tensor::from_host_on(dev, mk.data(), N_b, D);
                bt::mul_inplace(u_in[0], tok_keep);
                bt::mul_inplace(ple0, ple_keep);
            }
            bt::add_inplace(u_in[0], ple0);

            for (int l = 0; l < Lcnt; ++l) {
                bt::rms_norm_forward(u_in[l], L[l].ln1_g, 1e-6f, x1[l]);
                lin_f32(L[l].w_q, x1[l], q_raw[l]);
                lin_f32(L[l].w_k, x1[l], k_raw[l]);
                lin_f32(L[l].w_v, x1[l], v[l]);
                bt::rope_apply(q_raw[l], cos_rep, sin_rep, hd, heads, q[l]);
                bt::rope_apply(k_raw[l], cos_rep, sin_rep, hd, heads, k[l]);
                bt::flash_attention_varlen_forward(q[l], k[l], v[l], cu_ptr, cu_ptr, eff_B, max_seqlen, max_seqlen, heads, hd, true, attn[l]);
                bt::Tensor ap;
                lin_f32(L[l].w_o, attn[l], ap);
                u_mid[l] = u_in[l].clone();
                bt::add_inplace(u_mid[l], ap);
                bt::rms_norm_forward(u_mid[l], L[l].ln2_g, 1e-6f, x2[l]);
                lin_f32(L[l].w_gate_up, x2[l], gu[l]);
                bt::swiglu_forward(gu[l], mlp[l]);
                bt::Tensor mp;
                lin_f32(L[l].w_down, mlp[l], mp);
                u_in[l + 1] = u_mid[l].clone();
                bt::add_inplace(u_in[l + 1], mp);
            }

            bt::Tensor x_fin, x_act, z_act, d_xfin, d_u;
            bt::rms_norm_forward(u_in[Lcnt], final_g, 1e-6f, x_fin);
            bt::gather_rows(x_fin, act_idx_d, x_act);
            lin_f32(w_head, x_act, z_act);

            for (auto& sl : slots) sl.g->zero();
            if (use_copy) {
                bt::Tensor qc_act_t, kc_cur_t, kc_prev_t, gc_act_t, gs_act_t;
                lin_f32(w_cq, x_act, qc_act_t);
                lin_f32(w_ck, x_fin, kc_cur_t);
                lin_f32(w_ck_prev, x_fin, kc_prev_t);
                lin_f32(w_cg, x_act, gc_act_t);
                lin_f32(w_cs, x_act, gs_act_t);

                const auto z_h = download_f32(z_act);
                const auto qc_h = download_f32(qc_act_t);
                const auto kcur_h = download_f32(kc_cur_t);
                const auto kprev_h = download_f32(kc_prev_t);
                const auto gc_h = download_f32(gc_act_t);
                const auto gs_h = download_f32(gs_act_t);
                const auto bg_h = download_f32(b_cg);
                const auto bs_h = download_f32(b_cs);
                const auto ind_h = download_f32(copy_ind);
                const auto wrg_h = download_f32(w_rg);
                const auto walign_h = download_f32(w_align);

                const auto cstep = sliver_copy::copy_head_forward_backward(
                    N_b, K_act, V_short, Dc, sl_raw_h, alt_short, act_rows, act_seq_base, act_ns,
                    z_h, qc_h, kcur_h, kprev_h, gc_h, gs_h, bg_h[0], bs_h[0], ind_h[0], ind_h[1],
                    1.0f / static_cast<float>(K_act), wrg_h, walign_h[0]);
                if (!std::isfinite(cstep.loss_sum)) throw std::runtime_error("NaN/Inf copy loss training sliver:" + name);
                ep_loss += cstep.loss_sum;
                ep_active += K_act;

                bt::Tensor dz_act_d = bt::Tensor::from_host_on(dev, cstep.dZ_act.data(), K_act, V_short);
                bt::Tensor dqc_d = bt::Tensor::from_host_on(dev, cstep.d_qc_act.data(), K_act, Dc);
                bt::Tensor dkcur_d = bt::Tensor::from_host_on(dev, cstep.d_kc_cur.data(), N_b, Dc);
                bt::Tensor dkprev_d = bt::Tensor::from_host_on(dev, cstep.d_kc_prev.data(), N_b, Dc);
                bt::Tensor dgc_d = bt::Tensor::from_host_on(dev, cstep.d_gc_act.data(), K_act, 1);
                bt::Tensor dgs_d = bt::Tensor::from_host_on(dev, cstep.d_gs_act.data(), K_act, 1);
                d_bcg.copy_from_host_raw(&cstep.d_bg, sizeof(float));
                d_bcs.copy_from_host_raw(&cstep.d_bcs, sizeof(float));
                const float dind2[2] = {cstep.d_ind_a1, cstep.d_ind_a2};
                d_ind.copy_from_host_raw(dind2, sizeof(dind2));
                d_wrg.copy_from_host_raw(cstep.d_w_rg.data(), cstep.d_w_rg.size() * sizeof(float));
                d_walign.copy_from_host_raw(&cstep.d_w_align, sizeof(float));

                bt::Tensor dx_hd, dx_cq, dx_cg, dx_cs, dx_ck, dx_ckp;
                bt::linear_backward_batched(w_head, x_act, dz_act_d, dx_hd, d_hd, db_V);
                bt::linear_backward_batched(w_cq, x_act, dqc_d, dx_cq, d_cq, db_Dc);
                bt::linear_backward_batched(w_cg, x_act, dgc_d, dx_cg, d_cg, db_1);
                bt::linear_backward_batched(w_cs, x_act, dgs_d, dx_cs, d_cs, db_1);
                bt::add_inplace(dx_hd, dx_cq);
                bt::add_inplace(dx_hd, dx_cg);
                bt::add_inplace(dx_hd, dx_cs);
                bt::scatter_rows_add(dx_hd, act_idx_d, N_b, d_xfin);

                bt::linear_backward_batched(w_ck, x_fin, dkcur_d, dx_ck, d_ck, db_Dc);
                bt::linear_backward_batched(w_ck_prev, x_fin, dkprev_d, dx_ckp, d_ckp, db_Dc);
                bt::add_inplace(d_xfin, dx_ck);
                bt::add_inplace(d_xfin, dx_ckp);
            } else {
                bt::Tensor p_act, dz_act, loss_act, d_xact;
                bt::softmax_xent_fused_batched(z_act, p_act_d, nullptr,
                                               static_cast<const int*>(head_off_d.data), 1,
                                               p_act, dz_act, loss_act);
                const std::vector<float> lr_v = download_f32(loss_act);
                for (float vloss : lr_v) {
                    if (!std::isfinite(vloss)) throw std::runtime_error("NaN/Inf loss training sliver:" + name);
                    ep_loss += static_cast<double>(vloss);
                }
                ep_active += K_act;
                bt::scale_inplace(dz_act, 1.0f / static_cast<float>(K_act));
                bt::linear_backward_batched(w_head, x_act, dz_act, d_xact, d_hd, db_V);
                bt::scatter_rows_add(d_xact, act_idx_d, N_b, d_xfin);
            }
            bt::rms_norm_backward(u_in[Lcnt], final_g, d_xfin, 1e-6f, d_u, d_fg);

            for (int l = Lcnt - 1; l >= 0; --l) {
                bt::Tensor d_mlp, d_gu, d_x2, d_umid_b;
                bt::linear_backward_batched(L[l].w_down, mlp[l], d_u, d_mlp, dL[l].w_down, db_D);
                bt::swiglu_backward(gu[l], d_mlp, d_gu);
                bt::linear_backward_batched(L[l].w_gate_up, x2[l], d_gu, d_x2, dL[l].w_gate_up, db_2I);
                bt::rms_norm_backward(u_mid[l], L[l].ln2_g, d_x2, 1e-6f, d_umid_b, dL[l].ln2_g);
                bt::add_inplace(d_u, d_umid_b);

                bt::Tensor d_attn, d_q, d_k, d_v, d_qr, d_kr, d_x1q, d_x1k, d_x1v, d_uin_b;
                bt::linear_backward_batched(L[l].w_o, attn[l], d_u, d_attn, dL[l].w_o, db_D);
                bt::flash_attention_varlen_backward(q[l], k[l], v[l], attn[l], d_attn, cu_ptr, cu_ptr, eff_B, max_seqlen, max_seqlen, heads, hd, true, d_q, d_k, d_v);
                bt::rope_apply_backward(d_q, cos_rep, sin_rep, hd, heads, d_qr);
                bt::rope_apply_backward(d_k, cos_rep, sin_rep, hd, heads, d_kr);
                bt::linear_backward_batched(L[l].w_q, x1[l], d_qr, d_x1q, dL[l].w_q, db_D);
                bt::linear_backward_batched(L[l].w_k, x1[l], d_kr, d_x1k, dL[l].w_k, db_D);
                bt::linear_backward_batched(L[l].w_v, x1[l], d_v, d_x1v, dL[l].w_v, db_D);
                bt::add_inplace(d_x1q, d_x1k);
                bt::add_inplace(d_x1q, d_x1v);
                bt::rms_norm_backward(u_in[l], L[l].ln1_g, d_x1q, 1e-6f, d_uin_b, dL[l].ln1_g);
                bt::add_inplace(d_u, d_uin_b);
            }
            bt::Tensor d_ple_in = d_u.clone();
            bt::mul_inplace(d_u, tok_keep);
            bt::embedding_lookup_backward(d_u, static_cast<const int32_t*>(sl_idx_d.data), N_b, d_tok);
            bt::mul_inplace(d_ple_in, ple_keep);
            bt::embedding_lookup_backward(d_ple_in, static_cast<const int32_t*>(b0_d.data), N_b, d_ple);
            bt::embedding_lookup_backward(d_ple_in, static_cast<const int32_t*>(b1_d.data), N_b, d_ple);

            for (auto& sl : slots) {
                if (sl.decay) bt::scale_inplace(*sl.w, 1.0f - lr * 0.01f);
                bt::adam_step(*sl.w, *sl.g, *sl.m, *sl.v, lr, 0.9f, 0.95f, 1e-8f, gstep);
            }
        }
        if (ep == 1 || ep % 3 == 0 || ep == epochs) {
            std::printf("  [sliver:%s ep %2d/%d | %5.1fs] train_loss=%.4f\n",
                        name.c_str(), ep, epochs, sec_since(t0), ep_loss / std::max(1, ep_active));
            std::fflush(stdout);
        }
    }

    // Export standalone ReflexModel checkpoint
    const fs::path out_p = fs::path(out_dir) / name;
    fs::create_directories(out_p);
    brolm::hf::ReflexConfig rcfg;
    rcfg.hidden = D; rcfg.intermediate = I; rcfg.layers = Lcnt;
    rcfg.heads = heads; rcfg.head_dim = hd; rcfg.ple_buckets = ple_buckets;
    rcfg.shortlist_size = V_short; rcfg.vocab_size = V; rcfg.eos_token_id = eos_id;
    { std::ofstream cf(out_p / "config.json"); cf << rcfg.to_json(); }
    fs::copy_file(tok_path, out_p / "tokenizer.json", fs::copy_options::overwrite_existing);

    std::vector<std::vector<float>> f32_keep;
    std::vector<std::vector<uint16_t>> f16_keep;
    std::vector<st::WriteEntry> entries;
    f32_keep.reserve(static_cast<std::size_t>(Lcnt) * 3 + 8);
    f16_keep.reserve(static_cast<std::size_t>(Lcnt) * 5 + 10);
    auto add_f32 = [&](const std::string& tname, const bt::Tensor& t) {
        f32_keep.push_back(download_f32(t));
        entries.push_back({tname, st::Dtype::F32, {t.rows}, f32_keep.back().data(), f32_keep.back().size() * 4});
    };
    auto add_f16 = [&](const std::string& tname, const bt::Tensor& t) {
        f16_keep.push_back(to_f16_vec(download_f32(t)));
        entries.push_back({tname, st::Dtype::F16, {t.rows, t.cols}, f16_keep.back().data(), f16_keep.back().size() * 2});
    };

    entries.push_back({"shortlist_ids", st::Dtype::I32, {V_short}, shortlist_ids.data(), shortlist_ids.size() * 4});
    add_f16("tok_embed.weight", tok_embed);
    add_f16("ple_table.weight", ple_table);
    for (int l = 0; l < Lcnt; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        add_f32(pre + "ln1.weight", L[l].ln1_g);
        const auto hq = download_f32(L[l].w_q);
        const auto hk = download_f32(L[l].w_k);
        const auto hv = download_f32(L[l].w_v);
        std::vector<float> qkv;
        qkv.reserve(hq.size() + hk.size() + hv.size());
        qkv.insert(qkv.end(), hq.begin(), hq.end());
        qkv.insert(qkv.end(), hk.begin(), hk.end());
        qkv.insert(qkv.end(), hv.begin(), hv.end());
        f16_keep.push_back(to_f16_vec(qkv));
        entries.push_back({pre + "qkv.weight", st::Dtype::F16, {3 * D, D}, f16_keep.back().data(), f16_keep.back().size() * 2});
        add_f16(pre + "o.weight", L[l].w_o);
        add_f32(pre + "ln2.weight", L[l].ln2_g);
        add_f16(pre + "gate_up.weight", L[l].w_gate_up);
        add_f16(pre + "down.weight", L[l].w_down);
    }
    add_f32("final_norm.weight", final_g);
    add_f16("lm_head_short.weight", w_head);
    if (use_copy) {
        add_f16("copy_wq", w_cq);
        add_f16("copy_wk", w_ck);
        add_f16("copy_wk_prev", w_ck_prev);
        add_f16("copy_wg", w_cg);
        f32_keep.push_back(download_f32(b_cg));
        entries.push_back({"copy_bg", st::Dtype::F32, {1, 1}, f32_keep.back().data(), 4});
        add_f16("copy_ws", w_cs);
        f32_keep.push_back(download_f32(b_cs));
        entries.push_back({"copy_bs", st::Dtype::F32, {1, 1}, f32_keep.back().data(), 4});
        f32_keep.push_back(download_f32(copy_ind));
        entries.push_back({"copy_ind", st::Dtype::F32, {2, 1}, f32_keep.back().data(), 8});
        f32_keep.push_back(download_f32(w_rg));
        entries.push_back({"copy_wrg", st::Dtype::F32, {Dc}, f32_keep.back().data(), static_cast<std::size_t>(Dc) * 4});
        f32_keep.push_back(download_f32(w_align));
        entries.push_back({"copy_walign", st::Dtype::F32, {1}, f32_keep.back().data(), 4});
        entries.push_back({"copy_alt_short", st::Dtype::I32, {V_short}, alt_short.data(), alt_short.size() * 4});
    }
    st::write_file((out_p / "model.safetensors").string(), entries);
    const double disk_mb = static_cast<double>(fs::file_size(out_p / "model.safetensors")) / (1024.0 * 1024.0);

    auto rm = brolm::hf::ReflexModel::load(out_p.string());
    const double step_ms = rm->bench_step_ms(256);
    int val_exact = 0;
    for (const auto& vs : va_raw) {
        auto pids = tok.encode(vs.prompt);
        brolm::detail::GenerateOptions go;
        go.max_new_tokens = 64;
        go.stop_on_eos = true;
        go.sampling.temperature = 0.0f;
        const auto gen = rm->generate(pids, eos_id, go);
        if (tok.decode(gen) == vs.json) ++val_exact;
    }
    std::printf("[sliver:%s] SAVED %.1f MB disk | step=%.3f ms (%.0f tok/s) | val_exact=%d/%zu (%.1f%%) | total=%.1fs\n",
                name.c_str(), disk_mb, step_ms, 1000.0 / std::max(step_ms, 1e-6),
                val_exact, va_raw.size(), va_raw.empty() ? 0.0 : 100.0 * val_exact / va_raw.size(), sec_since(t0));
    std::fflush(stdout);
}

int run(int argc, char** argv) {
    std::string teacher_dir = "/home/j/projects/brolm/weights/Qwen4-35B-A3B";
    std::string data_dir = "/home/j/projects/brolm/weights/hierarchy/data";
    std::string out_dir = "/home/j/projects/brolm/weights/hierarchy";
    std::string models_csv = "l1_act:4,l1_critic:4,l1_observe:6,l2_skill:6,l3_meta:8";
    std::string oov_ids_path;
    std::string init_from_dir;
    int Lcnt = 6, D = 512, I = 1536, heads = 8, V_short = 16384, ple_buckets = 16384, seq_T = 512;
    int epochs = 22, batch_size = 16, anchor_samples = 16;
    float lr_max = 1.2e-3f;
    bool reuse_init = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--teacher") teacher_dir = next();
        else if (a == "--data-dir") data_dir = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--models") models_csv = next();
        else if (a == "--layers") Lcnt = std::stoi(next());
        else if (a == "--hidden") D = std::stoi(next());
        else if (a == "--inter") I = std::stoi(next());
        else if (a == "--heads") heads = std::stoi(next());
        else if (a == "--shortlist") V_short = std::stoi(next());
        else if (a == "--seq") seq_T = std::stoi(next());
        else if (a == "--epochs") epochs = std::stoi(next());
        else if (a == "--batch") batch_size = std::stoi(next());
        else if (a == "--anchor-samples") anchor_samples = std::stoi(next());
        else if (a == "--lr") lr_max = std::stof(next());
        else if (a == "--reuse-init") reuse_init = true;
        else if (a == "--oov-ids") oov_ids_path = next();
        else if (a == "--init-from") init_from_dir = next();
        else throw std::runtime_error("unknown option " + a);
    }

    bt::init();
    const auto t_all = clk::now();
    std::string tok_path = (fs::path(teacher_dir) / "tokenizer.json").string();
    if (!fs::exists(tok_path)) tok_path = (fs::path(teacher_dir) / "tokenizer-compat" / "tokenizer.json").string();
    auto tok = brolm::qwen::Tokenizer::from_tokenizer_json(tok_path);
    int eos_id = 248046;
    if (auto v = tok.encode("<|im_end|>"); v.size() == 1) eos_id = v[0];
    const int V = 248320;
    const int hd = D / heads;

    const auto model_specs = split_csv(models_csv);
    std::vector<ModelTask> tasks;
    std::vector<std::vector<sliver_data::Sample>> all_ds;
    for (const auto& spec : model_specs) {
        ModelTask mt;
        std::string s = spec;
        const auto plus = s.find("+copy");
        if (plus != std::string::npos) {
            mt.use_copy = true;
            s.erase(plus, 5);
        }
        const auto colon = s.find(':');
        if (colon != std::string::npos) {
            mt.name = s.substr(0, colon);
            mt.layers = std::stoi(s.substr(colon + 1));
        } else {
            mt.name = s;
            mt.layers = Lcnt;
        }
        mt.tr_raw = sliver_data::load_jsonl((fs::path(data_dir) / (mt.name + "_train.jsonl")).string());
        mt.va_raw = sliver_data::load_jsonl((fs::path(data_dir) / (mt.name + "_val.jsonl")).string());
        all_ds.push_back(mt.tr_raw);
        all_ds.push_back(mt.va_raw);
        tasks.push_back(std::move(mt));
    }

    const fs::path cache_p = fs::path(out_dir) / "teacher_init.safetensors";
    const fs::path warm_p = (!init_from_dir.empty() && !tasks.empty())
                                ? (fs::path(init_from_dir) / tasks[0].name / "model.safetensors")
                                : fs::path{};
    std::vector<int32_t> shortlist_ids, vocab_to_short;
    bt::Device dev = bt::default_device();
    bt::Tensor init_tok_emb, init_head;

    if (!warm_p.empty() && fs::exists(warm_p)) {
        st::File wf = st::File::open(warm_p.string());
        const auto* slv = wf.find("shortlist_ids");
        const auto* emv = wf.find("tok_embed.weight");
        const auto* hdv = wf.find("lm_head_short.weight");
        if (slv && emv && hdv && static_cast<std::size_t>(emv->numel()) == static_cast<std::size_t>(slv->numel()) * static_cast<std::size_t>(D)) {
            V_short = static_cast<int>(slv->numel());
            shortlist_ids.resize(static_cast<std::size_t>(V_short));
            std::memcpy(shortlist_ids.data(), slv->data, shortlist_ids.size() * 4);
            vocab_to_short.assign(static_cast<std::size_t>(V), -1);
            for (int i = 0; i < V_short; ++i) vocab_to_short[static_cast<std::size_t>(shortlist_ids[static_cast<std::size_t>(i)])] = i;
            const auto eh = sliver_init::view_to_f32(*emv);
            const auto hh = sliver_init::view_to_f32(*hdv);
            init_tok_emb = bt::Tensor::from_host_on(dev, eh.data(), V_short, D);
            init_head = bt::Tensor::from_host_on(dev, hh.data(), V_short, D);
            reuse_init = true;
            std::printf("[distill-slivers] reused shortlist & base embeddings from %s (%d shortlist, D=%d) in %.2fs\n",
                        warm_p.c_str(), V_short, D, sec_since(t_all));
        } else {
            sliver_data::build_shared_shortlist(tok, V, V_short, eos_id, all_ds, shortlist_ids, vocab_to_short);
        }
    } else if (reuse_init && fs::exists(cache_p)) {
        st::File cf = st::File::open(cache_p.string());
        const auto& slv = cf.get("shortlist_ids");
        const auto& emv = cf.get("init_tok_emb");
        const int cached_v = static_cast<int>(slv.numel());
        if (static_cast<std::size_t>(emv.numel()) == static_cast<std::size_t>(cached_v) * static_cast<std::size_t>(D)) {
            V_short = cached_v;
            shortlist_ids.resize(static_cast<std::size_t>(V_short));
            std::memcpy(shortlist_ids.data(), slv.data, shortlist_ids.size() * 4);
            vocab_to_short.assign(static_cast<std::size_t>(V), -1);
            for (int i = 0; i < V_short; ++i) vocab_to_short[static_cast<std::size_t>(shortlist_ids[static_cast<std::size_t>(i)])] = i;
            st::upload_as(emv, V_short, D, bt::Dtype::FP32, init_tok_emb);
            st::upload_as(cf.get("init_head"), V_short, D, bt::Dtype::FP32, init_head);
            std::printf("[distill-slivers] reused cached Qwen4 teacher projection (%d shortlist, D=%d) in %.2fs\n",
                        V_short, D, sec_since(t_all));
        } else {
            std::printf("[distill-slivers] cached teacher_init hidden/shortlist mismatch; rebuilding...\n");
            reuse_init = false;
            sliver_data::build_shared_shortlist(tok, V, V_short, eos_id, all_ds, shortlist_ids, vocab_to_short);
        }
    } else {
        sliver_data::build_shared_shortlist(tok, V, V_short, eos_id, all_ds, shortlist_ids, vocab_to_short);
    }

    int oov_targets = 0;
    for (auto& mt : tasks) {
        for (const auto& s : mt.tr_raw) {
            for (int32_t id : tok.encode(s.json)) if (vocab_to_short[static_cast<std::size_t>(id)] < 0) ++oov_targets;
        }
    }
    if (reuse_init && oov_targets > 0) {
        std::printf("[distill-slivers] cached shortlist had %d OOV targets for updated schemas; rebuilding shortlist & teacher init...\n", oov_targets);
        reuse_init = false;
        sliver_data::build_shared_shortlist(tok, V, V_short, eos_id, all_ds, shortlist_ids, vocab_to_short);
        oov_targets = 0;
        for (auto& mt : tasks) {
            for (const auto& s : mt.tr_raw) {
                for (int32_t id : tok.encode(s.json)) if (vocab_to_short[static_cast<std::size_t>(id)] < 0) ++oov_targets;
            }
        }
    }
    for (auto& mt : tasks) {
        int trunc = 0;
        for (const auto& s : mt.tr_raw) {
            mt.tr_pack.push_back(sliver_data::pack_sample(tok, s, eos_id, seq_T, trunc));
        }
        std::printf("[distill-slivers] loaded %s: train=%zu val=%zu (trimmed=%d)\n",
                    mt.name.c_str(), mt.tr_raw.size(), mt.va_raw.size(), trunc);
    }
    std::printf("[distill-slivers] shared shortlist=%zu tokens (target OOV=%d)\n", shortlist_ids.size(), oov_targets);
    if (oov_targets > 0) throw std::runtime_error("shortlist missed target JSON tokens!");
    std::fflush(stdout);

    if (!reuse_init || !fs::exists(cache_p)) {
        // Ensure space/no-space single-token BPE peers exist in shortlist BEFORE projecting teacher embeds/head.
        std::vector<uint8_t> protected_slot(static_cast<std::size_t>(V_short), 0);
        for (const auto& mt : tasks) {
            for (const auto& s : mt.tr_raw) {
                for (int32_t id : tok.encode(s.json)) {
                    const int32_t si = (id >= 0 && id < V) ? vocab_to_short[static_cast<std::size_t>(id)] : -1;
                    if (si >= 0) protected_slot[static_cast<std::size_t>(si)] = 1;
                }
            }
        }
        int swap_pos = V_short - 1;
        int added_peers = 0;
        const int scan_lim = std::max(0, V_short - 2048);
        for (int s = 0; s < scan_lim && swap_pos >= scan_lim; ++s) {
            const std::string pc = tok.decode({shortlist_ids[static_cast<std::size_t>(s)]});
            if (pc.empty()) continue;
            std::string peer_s;
            if (pc[0] == ' ' && pc.size() > 1) peer_s = pc.substr(1);
            else if (pc[0] != ' ') peer_s = " " + pc;
            else continue;
            const auto pids = tok.encode(peer_s);
            if (pids.size() != 1) continue;
            const int32_t pvid = pids[0];
            if (pvid < 0 || pvid >= V || vocab_to_short[static_cast<std::size_t>(pvid)] >= 0) continue;
            while (swap_pos >= scan_lim && protected_slot[static_cast<std::size_t>(swap_pos)]) --swap_pos;
            if (swap_pos < scan_lim) break;
            const int32_t old_vid = shortlist_ids[static_cast<std::size_t>(swap_pos)];
            vocab_to_short[static_cast<std::size_t>(old_vid)] = -1;
            shortlist_ids[static_cast<std::size_t>(swap_pos)] = pvid;
            vocab_to_short[static_cast<std::size_t>(pvid)] = swap_pos;
            protected_slot[static_cast<std::size_t>(swap_pos)] = 1;
            --swap_pos;
            ++added_peers;
        }
        std::printf("[distill-slivers] added %d space/no-space BPE peer tokens into shortlist\n", added_peers);

        brolm::hf::LoadOptions lopts;
        lopts.q4_trunk = true;
        auto teacher = brolm::hf::Model::load(teacher_dir, lopts);
        dev = teacher->device();
        const int H_t = teacher->arch().hidden;
        std::printf("[distill-slivers] Qwen4-35B-A3B teacher loaded in %.1fs (H=%d)\n", sec_since(t_all), H_t);
        std::fflush(stdout);

        uint64_t rng = 0x51a7e5c10c4ULL;
        bt::Tensor proj_mat = make_xavier(dev, D, H_t, rng, 1.0f);
        bt::Tensor t_emb16, t_emb32, t_head16, t_head32;
        teacher->lookup_token_embeds(shortlist_ids.data(), V_short, teacher->compute_dtype(), t_emb16);
        bt::cast(t_emb16, t_emb32, bt::Dtype::FP32);
        lin_f32(proj_mat, t_emb32, init_tok_emb);
        teacher->slice_lm_head(shortlist_ids.data(), V_short, bt::Dtype::FP16, t_head16);
        bt::cast(t_head16, t_head32, bt::Dtype::FP32);
        lin_f32(proj_mat, t_head32, init_head);

        // Save projection cache for instant 40s --reuse-init re-distillation iterations!
        fs::create_directories(out_dir);
        const auto h_emb = download_f32(init_tok_emb);
        const auto h_hd = download_f32(init_head);
        std::vector<st::WriteEntry> ce = {
            {"shortlist_ids", st::Dtype::I32, {V_short}, shortlist_ids.data(), shortlist_ids.size() * 4},
            {"init_tok_emb", st::Dtype::F32, {V_short, D}, h_emb.data(), h_emb.size() * 4},
            {"init_head", st::Dtype::F32, {V_short, D}, h_hd.data(), h_hd.size() * 4},
        };
        st::write_file(cache_p.string(), ce);

        if (anchor_samples > 0) {
            const auto te0 = clk::now();
            teacher->allocate_cache(seq_T + 8);
            int tot_ext = 0;
            for (auto& mt : tasks) {
                const int n_take = std::min<int>(anchor_samples, static_cast<int>(mt.tr_pack.size()));
                const int stride = std::max<int>(1, static_cast<int>(mt.tr_pack.size()) / std::max(1, n_take));
                int took = 0;
                for (std::size_t si = 0; si < mt.tr_pack.size() && took < n_take; si += static_cast<std::size_t>(stride)) {
                    auto& ps = mt.tr_pack[si];
                    const int L = static_cast<int>(ps.ids.size());
                    bt::Tensor log_unused, hid;
                    teacher->reset_cache();
                    teacher->forward_last(ps.ids.data(), L, log_unused, &hid);
                    const int r0 = ps.prompt_len - 1;
                    const int n_resp = L - 1 - r0;
                    if (n_resp <= 0) continue;
                    const bt::Tensor hid_resp = bt::Tensor::view(
                        hid.device,
                        static_cast<char*>(hid.data) + static_cast<std::size_t>(r0) * H_t * bt::dtype_size_bytes(hid.dtype),
                        n_resp, H_t, hid.dtype);
                    bt::Tensor z16, z32;
                    brolm::detail::linear_batched(t_head16, nullptr, hid_resp, z16);
                    bt::cast(z16, z32, bt::Dtype::FP32);
                    const auto zh = download_f32(z32);
                    ps.teach_topk.resize(static_cast<std::size_t>(L - 1));
                    for (int ri = 0; ri < n_resp; ++ri) {
                        const float* row = zh.data() + static_cast<std::size_t>(ri) * V_short;
                        constexpr float T_kl = 1.5f;
                        float mx = -1e30f;
                        for (int v = 0; v < V_short; ++v) mx = std::max(mx, row[v] / T_kl);
                        double sum_e = 0.0;
                        int32_t top_i[8] = {0};
                        float top_v[8];
                        std::fill_n(top_v, 8, -1e30f);
                        for (int v = 0; v < V_short; ++v) {
                            const float sv = row[v] / T_kl;
                            sum_e += std::exp(static_cast<double>(sv - mx));
                            if (sv > top_v[7]) {
                                int k = 7;
                                while (k > 0 && sv > top_v[k - 1]) { top_v[k] = top_v[k - 1]; top_i[k] = top_i[k - 1]; --k; }
                                top_v[k] = sv; top_i[k] = v;
                            }
                        }
                        auto& dst = ps.teach_topk[static_cast<std::size_t>(r0 + ri)];
                        double ts = 0.0;
                        for (int k = 0; k < 8; ++k) {
                            const float p = static_cast<float>(std::exp(static_cast<double>(top_v[k] - mx)) / sum_e);
                            dst.push_back({top_i[k], p});
                            ts += p;
                        }
                        if (ts > 1e-8) for (auto& kv : dst) kv.second = static_cast<float>(kv.second / ts);
                    }
                    ps.has_teacher = true;
                    ++took;
                    ++tot_ext;
                }
            }
            std::printf("[distill-slivers] extracted Qwen4 soft teacher logits on %d anchor samples in %.1fs; unloading 35B teacher...\n",
                        tot_ext, sec_since(te0));
            std::fflush(stdout);
        }
        teacher.reset();
    }

    std::vector<int32_t> alt_short(static_cast<std::size_t>(V_short), -1);
    int peer_pairs = 0;
    for (int s = 0; s < V_short; ++s) {
        const std::string pc = tok.decode({shortlist_ids[static_cast<std::size_t>(s)]});
        if (pc.empty()) continue;
        std::string peer_s;
        if (pc[0] == ' ' && pc.size() > 1) peer_s = pc.substr(1);
        else if (pc[0] != ' ') peer_s = " " + pc;
        else continue;
        const auto pids = tok.encode(peer_s);
        if (pids.size() == 1 && pids[0] >= 0 && pids[0] < V) {
            const int32_t ps = vocab_to_short[static_cast<std::size_t>(pids[0])];
            if (ps >= 0 && ps != s) {
                alt_short[static_cast<std::size_t>(s)] = ps;
                ++peer_pairs;
            }
        }
    }
    std::printf("[distill-slivers] mapped %d BPE leading-space peer links across shortlist=%d\n", peer_pairs, V_short);

    std::vector<uint8_t> is_entity_oov(static_cast<std::size_t>(V), 0);
    if (!oov_ids_path.empty()) {
        std::ifstream of(oov_ids_path);
        if (!of) throw std::runtime_error("cannot open --oov-ids file: " + oov_ids_path);
        std::string txt((std::istreambuf_iterator<char>(of)), std::istreambuf_iterator<char>());
        const auto jv = bt::json::parse(txt);
        int cnt = 0;
        if (jv.is_array()) {
            for (const auto& el : jv.as_array()) {
                if (!el.is_number()) continue;
                const int32_t id = static_cast<int32_t>(el.as_number());
                if (id >= 0 && id < V && !is_entity_oov[static_cast<std::size_t>(id)]) {
                    is_entity_oov[static_cast<std::size_t>(id)] = 1;
                    ++cnt;
                }
            }
        }
        std::printf("[distill-slivers] loaded %d entity OOV-simulation token IDs from %s\n", cnt, oov_ids_path.c_str());
    }

    for (std::size_t ti = 0; ti < tasks.size(); ++ti) {
        const auto& mt = tasks[ti];
        train_one_sliver(mt.name, out_dir, tok_path, tok, dev, V, V_short, eos_id,
                         D, I, mt.layers, heads, hd, ple_buckets, seq_T,
                         mt.use_copy, epochs, batch_size, lr_max,
                         shortlist_ids, vocab_to_short, alt_short, init_tok_emb, init_head,
                         mt.tr_pack, mt.va_raw, is_entity_oov, init_from_dir, 0x900100ULL + ti * 1337ULL);
    }
    std::printf("[distill-slivers] ALL %zu slivers distilled in %.1fs!\n", tasks.size(), sec_since(t_all));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brolm_distill_slivers: %s\n", e.what());
        return 1;
    }
}
