// In-library online DAgger / micro-fine-tuning trainer for standalone ReflexModel checkpoints.

#include "brolm/hf_reflex_train.h"

#include "brolm/detail/compute.h"
#include "brolm/detail/reflex_copy_head.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brolm::hf {

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;

namespace {

[[noreturn]] void fail_train(const std::string& msg) {
    throw std::runtime_error("brolm::hf::ReflexTrainer: " + msg);
}

std::string read_file_text(const fs::path& p) {
    std::ifstream f(p);
    if (!f) fail_train("cannot open " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<float> view_to_f32(const st::TensorView& v) {
    const std::size_t n = static_cast<std::size_t>(v.numel());
    std::vector<float> out(n);
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else if (v.dtype == st::Dtype::F16) {
        for (std::size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, v.data + i * 2, 2);
            out[i] = bt::fp16_bits_to_fp32(b);
        }
    } else if (v.dtype == st::Dtype::BF16) {
        for (std::size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, v.data + i * 2, 2);
            out[i] = bt::bf16_bits_to_fp32(b);
        }
    } else {
        fail_train("unsupported tensor dtype");
    }
    return out;
}

std::vector<float> download_f32(const bt::Tensor& t) {
    return t.to_host_vector();
}

std::vector<uint16_t> to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = bt::fp32_to_fp16_bits(src[i]);
    return out;
}

void lin_f32(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y) {
    brolm::detail::linear_batched(W, nullptr, X, Y);
}

}  // namespace

void ReflexTrainer::register_slot(bt::Tensor& w, bt::Tensor& g, bool decay) {
    g = bt::Tensor::zeros_on(dev_, w.rows, w.cols, bt::Dtype::FP32);
    AdamSlot sl;
    sl.w = &w;
    sl.g = &g;
    sl.m = bt::Tensor::zeros_on(dev_, w.rows, w.cols, bt::Dtype::FP32);
    sl.v = bt::Tensor::zeros_on(dev_, w.rows, w.cols, bt::Dtype::FP32);
    sl.decay = decay;
    slots_.push_back(std::move(sl));
}

std::unique_ptr<ReflexTrainer> ReflexTrainer::from_checkpoint(
    const std::string& dir,
    const ReflexTrainConfig& cfg) {
    bt::init();
    const fs::path p(dir);
    ReflexConfig rcfg = ReflexConfig::from_json(read_file_text(p / "config.json"));
    if (rcfg.heads * rcfg.head_dim != rcfg.hidden) fail_train("heads * head_dim != hidden");

    std::unique_ptr<ReflexTrainer> tr(new ReflexTrainer());
    tr->cfg_ = rcfg;
    tr->tcfg_ = cfg;
    tr->dev_ = bt::default_device();
    tr->src_dir_ = dir;

    const st::File sf = st::File::open((p / "model.safetensors").string());
    const st::TensorView& slv = sf.get("shortlist_ids");
    if (slv.dtype != st::Dtype::I32 || slv.numel() != rcfg.shortlist_size)
        fail_train("shortlist_ids mismatch");
    tr->shortlist_ids_.resize(static_cast<std::size_t>(rcfg.shortlist_size));
    std::memcpy(tr->shortlist_ids_.data(), slv.data, tr->shortlist_ids_.size() * sizeof(int32_t));
    tr->vocab_to_short_.assign(static_cast<std::size_t>(rcfg.vocab_size), -1);
    for (int i = 0; i < rcfg.shortlist_size; ++i) {
        const int32_t vid = tr->shortlist_ids_[static_cast<std::size_t>(i)];
        if (vid < 0 || vid >= rcfg.vocab_size) fail_train("shortlist_ids out of vocab range");
        tr->vocab_to_short_[static_cast<std::size_t>(vid)] = i;
    }

    auto load_t = [&](const std::string& name, int rows, int cols) -> bt::Tensor {
        const st::TensorView& v = sf.get(name);
        if (v.numel() != static_cast<int64_t>(rows) * cols) fail_train("shape mismatch for " + name);
        const auto h = view_to_f32(v);
        return bt::Tensor::from_host_on(tr->dev_, h.data(), rows, cols);
    };

    const int D = rcfg.hidden, I = rcfg.intermediate, Lcnt = rcfg.layers;
    const int V_short = rcfg.shortlist_size, ple_b = rcfg.ple_buckets;
    tr->tok_embed_ = load_t("tok_embed.weight", V_short, D);
    if (ple_b > 0) tr->ple_table_ = load_t("ple_table.weight", ple_b, D);

    tr->layers_.resize(static_cast<std::size_t>(Lcnt));
    tr->d_layers_.resize(static_cast<std::size_t>(Lcnt));
    for (int l = 0; l < Lcnt; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        LayerTrain& lw = tr->layers_[static_cast<std::size_t>(l)];
        lw.ln1_g = load_t(pre + "ln1.weight", D, 1);
        const st::TensorView& qkv_v = sf.get(pre + "qkv.weight");
        if (qkv_v.numel() != static_cast<int64_t>(3 * D) * D) fail_train("qkv shape mismatch");
        const auto qkv = view_to_f32(qkv_v);
        const std::size_t blk = static_cast<std::size_t>(D) * D;
        lw.w_q = bt::Tensor::from_host_on(tr->dev_, qkv.data(), D, D);
        lw.w_k = bt::Tensor::from_host_on(tr->dev_, qkv.data() + blk, D, D);
        lw.w_v = bt::Tensor::from_host_on(tr->dev_, qkv.data() + 2 * blk, D, D);
        lw.w_o = load_t(pre + "o.weight", D, D);
        lw.ln2_g = load_t(pre + "ln2.weight", D, 1);
        lw.w_gate_up = load_t(pre + "gate_up.weight", 2 * I, D);
        lw.w_down = load_t(pre + "down.weight", D, I);
    }
    tr->final_g_ = load_t("final_norm.weight", D, 1);
    tr->w_head_ = load_t("lm_head_short.weight", V_short, D);

    if (const st::TensorView* cwq = sf.find("copy_wq")) {
        if (cwq->shape.size() != 2 || cwq->shape[1] != D) fail_train("copy_wq shape mismatch");
        const int Dc = static_cast<int>(cwq->shape[0]);
        tr->has_copy_head_ = true;
        tr->copy_dim_ = Dc;
        tr->w_cq_ = load_t("copy_wq", Dc, D);
        tr->w_ck_ = load_t("copy_wk", Dc, D);
        tr->w_ck_prev_ = load_t("copy_wk_prev", Dc, D);
        if (sf.find("copy_wk_next")) {
            tr->has_copy_next_ = true;
            tr->w_ck_next_ = load_t("copy_wk_next", Dc, D);
        }
        tr->w_cg_ = load_t("copy_wg", 1, D);
        if (sf.find("copy_bg")) tr->b_cg_ = load_t("copy_bg", 1, 1);
        else tr->b_cg_ = bt::Tensor::zeros_on(tr->dev_, 1, 1, bt::Dtype::FP32);

        if (sf.find("copy_ws")) {
            tr->has_copy_strip_ = true;
            tr->w_cs_ = load_t("copy_ws", 1, D);
        } else {
            tr->w_cs_ = bt::Tensor::zeros_on(tr->dev_, 1, D, bt::Dtype::FP32);
        }
        if (sf.find("copy_bs")) tr->b_cs_ = load_t("copy_bs", 1, 1);
        else tr->b_cs_ = bt::Tensor::zeros_on(tr->dev_, 1, 1, bt::Dtype::FP32);

        if (sf.find("copy_ind")) tr->copy_ind_ = load_t("copy_ind", 2, 1);
        else tr->copy_ind_ = bt::Tensor::zeros_on(tr->dev_, 2, 1, bt::Dtype::FP32);

        if (sf.find("copy_wrg")) tr->w_rg_ = load_t("copy_wrg", 1, Dc);
        else tr->w_rg_ = bt::Tensor::zeros_on(tr->dev_, 1, Dc, bt::Dtype::FP32);

        if (sf.find("copy_walign")) tr->w_align_ = load_t("copy_walign", 1, 1);
        else tr->w_align_ = bt::Tensor::zeros_on(tr->dev_, 1, 1, bt::Dtype::FP32);

        tr->alt_short_.assign(static_cast<std::size_t>(V_short), -1);
        if (const st::TensorView* calt = sf.find("copy_alt_short")) {
            if (calt->dtype == st::Dtype::I32 && calt->numel() == V_short) {
                std::memcpy(tr->alt_short_.data(), calt->data, tr->alt_short_.size() * sizeof(int32_t));
            }
        }
    }

    tr->register_slot(tr->tok_embed_, tr->d_tok_, false);
    if (ple_b > 0) tr->register_slot(tr->ple_table_, tr->d_ple_, false);
    for (int l = 0; l < Lcnt; ++l) {
        auto& lw = tr->layers_[static_cast<std::size_t>(l)];
        auto& dl = tr->d_layers_[static_cast<std::size_t>(l)];
        tr->register_slot(lw.ln1_g, dl.ln1_g, false);
        tr->register_slot(lw.w_q, dl.w_q, true);
        tr->register_slot(lw.w_k, dl.w_k, true);
        tr->register_slot(lw.w_v, dl.w_v, true);
        tr->register_slot(lw.w_o, dl.w_o, true);
        tr->register_slot(lw.ln2_g, dl.ln2_g, false);
        tr->register_slot(lw.w_gate_up, dl.w_gate_up, true);
        tr->register_slot(lw.w_down, dl.w_down, true);
    }
    tr->register_slot(tr->final_g_, tr->d_fg_, false);
    tr->register_slot(tr->w_head_, tr->d_hd_, true);
    if (tr->has_copy_head_) {
        tr->register_slot(tr->w_cq_, tr->d_cq_, true);
        tr->register_slot(tr->w_ck_, tr->d_ck_, true);
        tr->register_slot(tr->w_ck_prev_, tr->d_ckp_, true);
        if (tr->has_copy_next_) tr->register_slot(tr->w_ck_next_, tr->d_ckn_, true);
        tr->register_slot(tr->w_cg_, tr->d_cg_, true);
        tr->register_slot(tr->b_cg_, tr->d_bcg_, false);
        if (tr->has_copy_strip_) {
            tr->register_slot(tr->w_cs_, tr->d_cs_, true);
            tr->register_slot(tr->b_cs_, tr->d_bcs_, false);
        }
        tr->register_slot(tr->copy_ind_, tr->d_ind_, false);
        tr->register_slot(tr->w_rg_, tr->d_wrg_, false);
        tr->register_slot(tr->w_align_, tr->d_walign_, false);
    }

    int32_t ho[2] = {0, V_short};
    tr->head_off_d_ = bt::Tensor::empty_on(tr->dev_, 2, 1, bt::Dtype::INT32);
    tr->head_off_d_.copy_from_host_raw(ho, sizeof(ho));
    tr->db_D_ = bt::Tensor::zeros_on(tr->dev_, D, 1, bt::Dtype::FP32);
    tr->db_2I_ = bt::Tensor::zeros_on(tr->dev_, 2 * I, 1, bt::Dtype::FP32);
    tr->db_V_ = bt::Tensor::zeros_on(tr->dev_, V_short, 1, bt::Dtype::FP32);
    tr->db_Dc_ = bt::Tensor::zeros_on(tr->dev_, std::max(1, tr->copy_dim_), 1, bt::Dtype::FP32);
    tr->db_1_ = bt::Tensor::zeros_on(tr->dev_, 1, 1, bt::Dtype::FP32);
    bt::sync_all();
    return tr;
}

ReflexTrainMetrics ReflexTrainer::train_step(
    const std::vector<std::vector<int32_t>>& sequences,
    const std::vector<int>& prompt_lens,
    float lr_override,
    const std::vector<int32_t>* space_peers) {
    bt::DeviceScope scope(dev_);
    if (sequences.empty() || sequences.size() != prompt_lens.size())
        fail_train("train_step: sequences and prompt_lens must be non-empty and equal length");

    const int B = static_cast<int>(sequences.size());
    const int D = cfg_.hidden, heads = cfg_.heads, hd = cfg_.head_dim, half = hd / 2;
    const int Lcnt = cfg_.layers, V_short = cfg_.shortlist_size, ple_b = cfg_.ple_buckets;
    const float lr = (lr_override > 0.0f) ? lr_override : tcfg_.lr;

    std::vector<int32_t> cu_h(static_cast<std::size_t>(B) + 1, 0);
    int max_seqlen = 1;
    for (int b = 0; b < B; ++b) {
        const int lb = std::max(1, static_cast<int>(sequences[static_cast<std::size_t>(b)].size()) - 1);
        cu_h[static_cast<std::size_t>(b) + 1] = cu_h[static_cast<std::size_t>(b)] + lb;
        if (lb > max_seqlen) max_seqlen = lb;
    }
    const int N_b = cu_h.back();

    std::vector<int32_t> sl_idx_h(static_cast<std::size_t>(N_b), 0);
    std::vector<int32_t> sl_raw_h(static_cast<std::size_t>(N_b), -1);
    std::vector<int32_t> b0_h(static_cast<std::size_t>(N_b), 0);
    std::vector<int32_t> b1_h(static_cast<std::size_t>(N_b), 0);
    std::vector<uint8_t> zero_tok_h(static_cast<std::size_t>(N_b), 0);
    std::vector<int32_t> row_pe(static_cast<std::size_t>(N_b), 0);
    std::vector<float> c_h(static_cast<std::size_t>(N_b) * half);
    std::vector<float> s_h(static_cast<std::size_t>(N_b) * half);
    std::vector<int32_t> act_rows, act_seq_base, act_ns;
    std::vector<uint8_t> force_copy_only;
    std::vector<int32_t> alt_ext = alt_short_;
    std::unordered_map<int32_t, int32_t> oov_to_ext;

    auto resolve_or_intern = [&](int32_t vid) -> int32_t {
        if (vid < 0 || vid >= cfg_.vocab_size) return -1;
        const int32_t si = vocab_to_short_[static_cast<std::size_t>(vid)];
        if (si >= 0) return si;
        if (!has_copy_head_) return -1;
        auto it = oov_to_ext.find(vid);
        if (it != oov_to_ext.end()) return it->second;
        const int32_t ext_id = static_cast<int32_t>(alt_ext.size());
        oov_to_ext[vid] = ext_id;
        alt_ext.push_back(-1);
        if (space_peers && static_cast<std::size_t>(vid) < space_peers->size()) {
            const int32_t pid = (*space_peers)[static_cast<std::size_t>(vid)];
            if (pid >= 0 && pid < cfg_.vocab_size && pid != vid) {
                const int32_t psi = vocab_to_short_[static_cast<std::size_t>(pid)];
                int32_t p_ext = -1;
                if (psi >= 0) {
                    p_ext = psi;
                } else {
                    auto pit = oov_to_ext.find(pid);
                    if (pit != oov_to_ext.end()) {
                        p_ext = pit->second;
                    } else {
                        p_ext = static_cast<int32_t>(alt_ext.size());
                        oov_to_ext[pid] = p_ext;
                        alt_ext.push_back(-1);
                    }
                }
                alt_ext[static_cast<std::size_t>(ext_id)] = p_ext;
                if (alt_ext[static_cast<std::size_t>(p_ext)] < 0) alt_ext[static_cast<std::size_t>(p_ext)] = ext_id;
            }
        }
        return ext_id;
    };

    std::vector<float> inv_freq(static_cast<std::size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta), -2.0 * i / hd));
    }

    for (int b = 0; b < B; ++b) {
        const auto& seq = sequences[static_cast<std::size_t>(b)];
        const int base_r = cu_h[static_cast<std::size_t>(b)];
        const int lb = cu_h[static_cast<std::size_t>(b) + 1] - base_r;
        const int plen = std::clamp(prompt_lens[static_cast<std::size_t>(b)], 1, static_cast<int>(seq.size()));
        const int pe_row = base_r + std::min(plen, lb);
        int32_t prev1 = cfg_.eos_token_id;
        std::unordered_set<int32_t> seen_ext;
        for (int t = 0; t < lb; ++t) {
            const int r = base_r + t;
            const int32_t cur = (t < static_cast<int>(seq.size())) ? seq[static_cast<std::size_t>(t)] : cfg_.eos_token_id;
            const int32_t sidx = (cur >= 0 && cur < cfg_.vocab_size) ? vocab_to_short_[static_cast<std::size_t>(cur)] : -1;
            const int32_t ext_cur = (sidx >= 0) ? sidx : resolve_or_intern(cur);
            sl_raw_h[static_cast<std::size_t>(r)] = ext_cur;
            if (ext_cur >= 0) {
                seen_ext.insert(ext_cur);
                if (ext_cur < static_cast<int32_t>(alt_ext.size()) && alt_ext[static_cast<std::size_t>(ext_cur)] >= 0) {
                    seen_ext.insert(alt_ext[static_cast<std::size_t>(ext_cur)]);
                }
            }
            if (sidx >= 0) {
                sl_idx_h[static_cast<std::size_t>(r)] = sidx;
            } else {
                sl_idx_h[static_cast<std::size_t>(r)] = 0;
                zero_tok_h[static_cast<std::size_t>(r)] = 1;
            }
            if (ple_b >= 2) {
                const auto [h1, h2] = reflex_ple_hash(prev1, cur, ple_b);
                b0_h[static_cast<std::size_t>(r)] = h1;
                b1_h[static_cast<std::size_t>(r)] = h2;
            }
            row_pe[static_cast<std::size_t>(r)] = pe_row;
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(t) * inv_freq[static_cast<std::size_t>(i)];
                c_h[static_cast<std::size_t>(r) * half + i] = static_cast<float>(std::cos(ang));
                s_h[static_cast<std::size_t>(r) * half + i] = static_cast<float>(std::sin(ang));
            }
            prev1 = cur;
            if (t >= plen - 1 && t + 1 < static_cast<int>(seq.size())) {
                const int32_t nxt = seq[static_cast<std::size_t>(t + 1)];
                const int32_t ns = (nxt >= 0 && nxt < cfg_.vocab_size) ? vocab_to_short_[static_cast<std::size_t>(nxt)] : -1;
                if (ns >= 0) {
                    act_rows.push_back(r);
                    act_seq_base.push_back(base_r);
                    act_ns.push_back(ns);
                    force_copy_only.push_back(0);
                } else if (has_copy_head_) {
                    const int32_t ext_nxt = resolve_or_intern(nxt);
                    if (ext_nxt >= V_short && seen_ext.count(ext_nxt) > 0) {
                        act_rows.push_back(r);
                        act_seq_base.push_back(base_r);
                        act_ns.push_back(ext_nxt);
                        force_copy_only.push_back(1);
                    }
                }
            }
        }
    }

    const int K_act = static_cast<int>(act_rows.size());
    if (K_act == 0) return {0.0, 0, step_};

    bt::Tensor cu_d = bt::Tensor::empty_on(dev_, B + 1, 1, bt::Dtype::INT32);
    cu_d.copy_from_host_raw(cu_h.data(), cu_h.size() * sizeof(int32_t));
    const int32_t* cu_ptr = static_cast<const int32_t*>(cu_d.data);
    bt::Tensor cos_d = bt::Tensor::from_host_on(dev_, c_h.data(), N_b, half);
    bt::Tensor sin_d = bt::Tensor::from_host_on(dev_, s_h.data(), N_b, half);
    bt::Tensor sl_idx_d = bt::Tensor::empty_on(dev_, N_b, 1, bt::Dtype::INT32);
    sl_idx_d.copy_from_host_raw(sl_idx_h.data(), sl_idx_h.size() * sizeof(int32_t));
    bt::Tensor act_idx_d = bt::Tensor::empty_on(dev_, K_act, 1, bt::Dtype::INT32);
    act_idx_d.copy_from_host_raw(act_rows.data(), act_rows.size() * sizeof(int32_t));
    bt::Tensor b0_d, b1_d;
    if (ple_b >= 2) {
        b0_d = bt::Tensor::empty_on(dev_, N_b, 1, bt::Dtype::INT32);
        b1_d = bt::Tensor::empty_on(dev_, N_b, 1, bt::Dtype::INT32);
        b0_d.copy_from_host_raw(b0_h.data(), b0_h.size() * sizeof(int32_t));
        b1_d.copy_from_host_raw(b1_h.data(), b1_h.size() * sizeof(int32_t));
    }

    std::vector<bt::Tensor> u_in(Lcnt + 1), u_mid(Lcnt), x1(Lcnt), q_raw(Lcnt), k_raw(Lcnt),
        q(Lcnt), k(Lcnt), v(Lcnt), attn(Lcnt), x2(Lcnt), gu(Lcnt), mlp(Lcnt);

    bt::embedding_lookup_forward(tok_embed_, static_cast<const int32_t*>(sl_idx_d.data), N_b, u_in[0]);
    std::vector<float> tm(static_cast<std::size_t>(N_b) * D, 1.0f);
    for (int r = 0; r < N_b; ++r) {
        if (zero_tok_h[static_cast<std::size_t>(r)]) {
            std::fill_n(tm.data() + static_cast<std::size_t>(r) * D, D, 0.0f);
        }
    }
    bt::Tensor tok_keep = bt::Tensor::from_host_on(dev_, tm.data(), N_b, D);
    bt::mul_inplace(u_in[0], tok_keep);
    if (ple_b >= 2) {
        bt::Tensor ple0, ple1;
        bt::embedding_lookup_forward(ple_table_, static_cast<const int32_t*>(b0_d.data), N_b, ple0);
        bt::embedding_lookup_forward(ple_table_, static_cast<const int32_t*>(b1_d.data), N_b, ple1);
        bt::add_inplace(ple0, ple1);
        bt::add_inplace(u_in[0], ple0);
    }

    for (int l = 0; l < Lcnt; ++l) {
        const auto& lw = layers_[static_cast<std::size_t>(l)];
        bt::rms_norm_forward(u_in[l], lw.ln1_g, cfg_.rms_norm_eps, x1[l]);
        lin_f32(lw.w_q, x1[l], q_raw[l]);
        lin_f32(lw.w_k, x1[l], k_raw[l]);
        lin_f32(lw.w_v, x1[l], v[l]);
        bt::rope_apply(q_raw[l], cos_d, sin_d, hd, heads, q[l]);
        bt::rope_apply(k_raw[l], cos_d, sin_d, hd, heads, k[l]);
        bt::flash_attention_varlen_forward(q[l], k[l], v[l], cu_ptr, cu_ptr, B, max_seqlen, max_seqlen, heads, hd, true, attn[l]);
        bt::Tensor ap;
        lin_f32(lw.w_o, attn[l], ap);
        u_mid[l] = u_in[l].clone();
        bt::add_inplace(u_mid[l], ap);
        bt::rms_norm_forward(u_mid[l], lw.ln2_g, cfg_.rms_norm_eps, x2[l]);
        lin_f32(lw.w_gate_up, x2[l], gu[l]);
        bt::swiglu_forward(gu[l], mlp[l]);
        bt::Tensor mp;
        lin_f32(lw.w_down, mlp[l], mp);
        u_in[l + 1] = u_mid[l].clone();
        bt::add_inplace(u_in[l + 1], mp);
    }

    bt::Tensor x_fin, x_act, z_act, d_xfin, d_u;
    bt::rms_norm_forward(u_in[Lcnt], final_g_, cfg_.rms_norm_eps, x_fin);
    bt::gather_rows(x_fin, act_idx_d, x_act);
    lin_f32(w_head_, x_act, z_act);

    for (auto& sl : slots_) sl.g->zero();
    double loss_sum = 0.0;

    if (has_copy_head_) {
        const int Dc = copy_dim_;
        bt::Tensor qc_act_t, kc_cur_t, kc_prev_t, kc_next_t, gc_act_t, gs_act_t;
        lin_f32(w_cq_, x_act, qc_act_t);
        lin_f32(w_ck_, x_fin, kc_cur_t);
        lin_f32(w_ck_prev_, x_fin, kc_prev_t);
        if (has_copy_next_) lin_f32(w_ck_next_, x_fin, kc_next_t);
        lin_f32(w_cg_, x_act, gc_act_t);
        lin_f32(w_cs_, x_act, gs_act_t);

        const auto z_h = download_f32(z_act);
        const auto qc_h = download_f32(qc_act_t);
        const auto kcur_h = download_f32(kc_cur_t);
        const auto kprev_h = download_f32(kc_prev_t);
        const auto knext_h = has_copy_next_ ? download_f32(kc_next_t) : std::vector<float>();
        const auto gc_h = download_f32(gc_act_t);
        const auto gs_h = download_f32(gs_act_t);
        const auto bg_h = download_f32(b_cg_);
        const auto bs_h = download_f32(b_cs_);
        const auto ind_h = download_f32(copy_ind_);
        const auto wrg_h = download_f32(w_rg_);
        const auto walign_h = download_f32(w_align_);

        const auto cstep = sliver_copy::copy_head_forward_backward(
            N_b, K_act, V_short, Dc, sl_raw_h, alt_ext, act_rows, act_seq_base, act_ns,
            z_h, qc_h, kcur_h, kprev_h, gc_h, gs_h, bg_h[0], bs_h[0], ind_h[0], ind_h[1],
            1.0f / static_cast<float>(K_act), wrg_h, walign_h[0], 0, force_copy_only,
            has_copy_next_ ? std::span<const float>(knext_h) : std::span<const float>{},
            has_copy_next_ ? std::span<const int32_t>(row_pe) : std::span<const int32_t>{});
        if (!std::isfinite(cstep.loss_sum)) fail_train("NaN/Inf copy loss");
        loss_sum = cstep.loss_sum;

        bt::Tensor dz_act_d = bt::Tensor::from_host_on(dev_, cstep.dZ_act.data(), K_act, V_short);
        bt::Tensor dqc_d = bt::Tensor::from_host_on(dev_, cstep.d_qc_act.data(), K_act, Dc);
        bt::Tensor dkcur_d = bt::Tensor::from_host_on(dev_, cstep.d_kc_cur.data(), N_b, Dc);
        bt::Tensor dkprev_d = bt::Tensor::from_host_on(dev_, cstep.d_kc_prev.data(), N_b, Dc);
        bt::Tensor dgc_d = bt::Tensor::from_host_on(dev_, cstep.d_gc_act.data(), K_act, 1);
        d_bcg_.copy_from_host_raw(&cstep.d_bg, sizeof(float));
        const float dind2[2] = {cstep.d_ind_a1, cstep.d_ind_a2};
        d_ind_.copy_from_host_raw(dind2, sizeof(dind2));
        d_wrg_.copy_from_host_raw(cstep.d_w_rg.data(), cstep.d_w_rg.size() * sizeof(float));
        d_walign_.copy_from_host_raw(&cstep.d_w_align, sizeof(float));

        bt::Tensor dx_hd, dx_cq, dx_cg, dx_ck, dx_ckp;
        bt::linear_backward_batched(w_head_, x_act, dz_act_d, dx_hd, d_hd_, db_V_);
        bt::linear_backward_batched(w_cq_, x_act, dqc_d, dx_cq, d_cq_, db_Dc_);
        bt::linear_backward_batched(w_cg_, x_act, dgc_d, dx_cg, d_cg_, db_1_);
        bt::add_inplace(dx_hd, dx_cq);
        bt::add_inplace(dx_hd, dx_cg);
        if (has_copy_strip_) {
            bt::Tensor dgs_d = bt::Tensor::from_host_on(dev_, cstep.d_gs_act.data(), K_act, 1);
            d_bcs_.copy_from_host_raw(&cstep.d_bcs, sizeof(float));
            bt::Tensor dx_cs;
            bt::linear_backward_batched(w_cs_, x_act, dgs_d, dx_cs, d_cs_, db_1_);
            bt::add_inplace(dx_hd, dx_cs);
        }
        bt::scatter_rows_add(dx_hd, act_idx_d, N_b, d_xfin);
        bt::linear_backward_batched(w_ck_, x_fin, dkcur_d, dx_ck, d_ck_, db_Dc_);
        bt::linear_backward_batched(w_ck_prev_, x_fin, dkprev_d, dx_ckp, d_ckp_, db_Dc_);
        bt::add_inplace(d_xfin, dx_ck);
        bt::add_inplace(d_xfin, dx_ckp);
        if (has_copy_next_) {
            bt::Tensor dknext_d = bt::Tensor::from_host_on(dev_, cstep.d_kc_next.data(), N_b, Dc);
            bt::Tensor dx_ckn;
            bt::linear_backward_batched(w_ck_next_, x_fin, dknext_d, dx_ckn, d_ckn_, db_Dc_);
            bt::add_inplace(d_xfin, dx_ckn);
        }
    } else {
        const float ls = std::clamp(tcfg_.label_smoothing, 0.0f, 0.25f);
        const float ls_each = ls / static_cast<float>(V_short);
        std::vector<float> p_act_h(static_cast<std::size_t>(K_act) * V_short, ls_each);
        for (int k_i = 0; k_i < K_act; ++k_i) {
            p_act_h[static_cast<std::size_t>(k_i) * V_short + act_ns[static_cast<std::size_t>(k_i)]] += (1.0f - ls);
        }
        bt::Tensor p_act_d = bt::Tensor::from_host_on(dev_, p_act_h.data(), K_act, V_short);
        bt::Tensor p_act, dz_act, loss_act, d_xact;
        bt::softmax_xent_fused_batched(z_act, p_act_d, nullptr,
                                       static_cast<const int*>(head_off_d_.data), 1,
                                       p_act, dz_act, loss_act);
        for (float vl : download_f32(loss_act)) {
            if (!std::isfinite(vl)) fail_train("NaN/Inf loss");
            loss_sum += static_cast<double>(vl);
        }
        bt::scale_inplace(dz_act, 1.0f / static_cast<float>(K_act));
        bt::linear_backward_batched(w_head_, x_act, dz_act, d_xact, d_hd_, db_V_);
        bt::scatter_rows_add(d_xact, act_idx_d, N_b, d_xfin);
    }

    bt::rms_norm_backward(u_in[Lcnt], final_g_, d_xfin, cfg_.rms_norm_eps, d_u, d_fg_);
    for (int l = Lcnt - 1; l >= 0; --l) {
        const auto& lw = layers_[static_cast<std::size_t>(l)];
        auto& dl = d_layers_[static_cast<std::size_t>(l)];
        bt::Tensor d_mlp, d_gu, d_x2, d_umid_b;
        bt::linear_backward_batched(lw.w_down, mlp[l], d_u, d_mlp, dl.w_down, db_D_);
        bt::swiglu_backward(gu[l], d_mlp, d_gu);
        bt::linear_backward_batched(lw.w_gate_up, x2[l], d_gu, d_x2, dl.w_gate_up, db_2I_);
        bt::rms_norm_backward(u_mid[l], lw.ln2_g, d_x2, cfg_.rms_norm_eps, d_umid_b, dl.ln2_g);
        bt::add_inplace(d_u, d_umid_b);

        bt::Tensor d_attn, d_q, d_k, d_v, d_qr, d_kr, d_x1q, d_x1k, d_x1v, d_uin_b;
        bt::linear_backward_batched(lw.w_o, attn[l], d_u, d_attn, dl.w_o, db_D_);
        bt::flash_attention_varlen_backward(q[l], k[l], v[l], attn[l], d_attn, cu_ptr, cu_ptr, B, max_seqlen, max_seqlen, heads, hd, true, d_q, d_k, d_v);
        bt::rope_apply_backward(d_q, cos_d, sin_d, hd, heads, d_qr);
        bt::rope_apply_backward(d_k, cos_d, sin_d, hd, heads, d_kr);
        bt::linear_backward_batched(lw.w_q, x1[l], d_qr, d_x1q, dl.w_q, db_D_);
        bt::linear_backward_batched(lw.w_k, x1[l], d_kr, d_x1k, dl.w_k, db_D_);
        bt::linear_backward_batched(lw.w_v, x1[l], d_v, d_x1v, dl.w_v, db_D_);
        bt::add_inplace(d_x1q, d_x1k);
        bt::add_inplace(d_x1q, d_x1v);
        bt::rms_norm_backward(u_in[l], lw.ln1_g, d_x1q, cfg_.rms_norm_eps, d_uin_b, dl.ln1_g);
        bt::add_inplace(d_u, d_uin_b);
    }

    if (ple_b >= 2) {
        bt::embedding_lookup_backward(d_u, static_cast<const int32_t*>(b0_d.data), N_b, d_ple_);
        bt::embedding_lookup_backward(d_u, static_cast<const int32_t*>(b1_d.data), N_b, d_ple_);
    }
    bt::mul_inplace(d_u, tok_keep);
    bt::embedding_lookup_backward(d_u, static_cast<const int32_t*>(sl_idx_d.data), N_b, d_tok_);

    ++step_;
    for (auto& sl : slots_) {
        if (sl.decay && tcfg_.weight_decay > 0.0f) {
            bt::scale_inplace(*sl.w, 1.0f - lr * tcfg_.weight_decay);
        }
        bt::adam_step(*sl.w, *sl.g, sl.m, sl.v, lr, 0.9f, 0.95f, 1e-8f, step_);
    }
    bt::sync_all();
    return {loss_sum / static_cast<double>(K_act), K_act, step_};
}

void ReflexTrainer::build_entries(
    std::deque<std::vector<float>>& f32_keep,
    std::deque<std::vector<uint16_t>>& f16_keep,
    std::vector<st::WriteEntry>& entries) const {
    auto add_f32 = [&](const std::string& name, const bt::Tensor& t, std::vector<int64_t> shape) {
        f32_keep.push_back(download_f32(t));
        entries.push_back({name, st::Dtype::F32, std::move(shape), f32_keep.back().data(), f32_keep.back().size() * 4});
    };
    auto add_f16 = [&](const std::string& name, const bt::Tensor& t) {
        f16_keep.push_back(to_f16_vec(download_f32(t)));
        entries.push_back({name, st::Dtype::F16, {t.rows, t.cols}, f16_keep.back().data(), f16_keep.back().size() * 2});
    };

    const int D = cfg_.hidden;
    entries.push_back({"shortlist_ids", st::Dtype::I32, {cfg_.shortlist_size},
                       shortlist_ids_.data(), shortlist_ids_.size() * sizeof(int32_t)});
    add_f16("tok_embed.weight", tok_embed_);
    if (cfg_.ple_buckets > 0) add_f16("ple_table.weight", ple_table_);

    for (int l = 0; l < cfg_.layers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        const auto& lw = layers_[static_cast<std::size_t>(l)];
        add_f32(pre + "ln1.weight", lw.ln1_g, {D});
        const auto hq = download_f32(lw.w_q);
        const auto hk = download_f32(lw.w_k);
        const auto hv = download_f32(lw.w_v);
        std::vector<float> qkv;
        qkv.reserve(hq.size() + hk.size() + hv.size());
        qkv.insert(qkv.end(), hq.begin(), hq.end());
        qkv.insert(qkv.end(), hk.begin(), hk.end());
        qkv.insert(qkv.end(), hv.begin(), hv.end());
        f16_keep.push_back(to_f16_vec(qkv));
        entries.push_back({pre + "qkv.weight", st::Dtype::F16, {3 * D, D},
                           f16_keep.back().data(), f16_keep.back().size() * 2});
        add_f16(pre + "o.weight", lw.w_o);
        add_f32(pre + "ln2.weight", lw.ln2_g, {D});
        add_f16(pre + "gate_up.weight", lw.w_gate_up);
        add_f16(pre + "down.weight", lw.w_down);
    }
    add_f32("final_norm.weight", final_g_, {D});
    add_f16("lm_head_short.weight", w_head_);

    if (has_copy_head_) {
        add_f16("copy_wq", w_cq_);
        add_f16("copy_wk", w_ck_);
        add_f16("copy_wk_prev", w_ck_prev_);
        if (has_copy_next_) add_f16("copy_wk_next", w_ck_next_);
        add_f16("copy_wg", w_cg_);
        add_f32("copy_bg", b_cg_, {1, 1});
        if (has_copy_strip_) {
            add_f16("copy_ws", w_cs_);
            add_f32("copy_bs", b_cs_, {1, 1});
        }
        add_f32("copy_ind", copy_ind_, {2, 1});
        add_f32("copy_wrg", w_rg_, {copy_dim_});
        add_f32("copy_walign", w_align_, {1});
        entries.push_back({"copy_alt_short", st::Dtype::I32, {cfg_.shortlist_size},
                           alt_short_.data(), alt_short_.size() * sizeof(int32_t)});
    }
}

void ReflexTrainer::save(const std::string& out_dir) const {
    bt::DeviceScope scope(dev_);
    const fs::path out_p(out_dir);
    fs::create_directories(out_p);
    {
        std::ofstream cf(out_p / "config.json");
        cf << cfg_.to_json();
    }
    const fs::path src_tok = fs::path(src_dir_) / "tokenizer.json";
    const fs::path dst_tok = out_p / "tokenizer.json";
    std::error_code ec;
    if (fs::exists(src_tok) && (!fs::exists(dst_tok) || !fs::equivalent(src_tok, dst_tok, ec))) {
        fs::copy_file(src_tok, dst_tok, fs::copy_options::overwrite_existing);
    }

    std::deque<std::vector<float>> f32_keep;
    std::deque<std::vector<uint16_t>> f16_keep;
    std::vector<st::WriteEntry> entries;
    build_entries(f32_keep, f16_keep, entries);
    st::write_file((out_p / "model.safetensors").string(), entries);
}

std::unique_ptr<ReflexModel> ReflexTrainer::load_model() const {
    bt::DeviceScope scope(dev_);
    std::deque<std::vector<float>> f32_keep;
    std::deque<std::vector<uint16_t>> f16_keep;
    std::vector<st::WriteEntry> entries;
    build_entries(f32_keep, f16_keep, entries);
    return ReflexModel::from_entries(cfg_, entries);
}

}  // namespace brolm::hf
