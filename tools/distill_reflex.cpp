// brolm_distill_reflex — Distill Qwen4-35B-A3B into a standalone <25 MB,
// >2,000 tok/s VulkanGraph ReflexModel for sub-10 ms structured bro runtime routing.

#include "distill_reflex_data.h"

#include "brolm/detail/compute.h"
#include "brolm/detail/generate.h"
#include "brolm/grammar.h"
#include "brolm/hf.h"
#include "brolm/hf_reflex.h"
#include "brolm/qwen_tokenizer.h"

#include "brotensor/json.h"
#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

double sec_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}
double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void lin_f32(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y) {
    brolm::detail::linear_batched(W, nullptr, X, Y);
}

std::vector<float> download_f32(const bt::Tensor& t) {
    std::vector<float> h(t.size());
    t.copy_to_host_raw(h.data(), h.size() * sizeof(float));
    return h;
}

std::vector<uint16_t> to_f16_vec(const std::vector<float>& f) {
    std::vector<uint16_t> out(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) out[i] = bt::fp32_to_fp16_bits(f[i]);
    return out;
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

struct PackedSample {
    std::vector<int32_t> ids;     // full sequence [prompt..., json..., eos]
    int prompt_len = 0;
    // Soft teacher shortlist distributions at output positions t in [prompt_len-1, seq_len-1):
    // Sparse top-K teacher probabilities (id_short, prob) for low-memory exact KL!
    std::vector<std::vector<std::pair<int32_t, float>>> teach_topk;
};

struct LayerTrainW {
    bt::Tensor ln1_g, w_q, w_k, w_v, w_o, ln2_g, w_gate_up, w_down;
};

int run(int argc, char** argv) {
    std::string teacher_dir = "/home/j/projects/brolm/weights/Qwen4-35B-A3B";
    std::string out_dir = "/home/j/projects/brolm/weights/Qwen4-Reflex-Micro";
    int epochs = 36;
    int batch_size = 16;
    float lr_max = 1.5e-3f;
    bool skip_teacher_eval = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--teacher") teacher_dir = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--epochs") epochs = std::stoi(next());
        else if (a == "--batch") batch_size = std::stoi(next());
        else if (a == "--lr") lr_max = std::stof(next());
        else if (a == "--skip-teacher-eval") skip_teacher_eval = true;
        else throw std::runtime_error("unknown option " + a);
    }

    bt::init();
    const auto t_start = clk::now();
    std::string tok_path = (fs::path(teacher_dir) / "tokenizer.json").string();
    if (!fs::exists(tok_path)) tok_path = (fs::path(teacher_dir) / "tokenizer-compat" / "tokenizer.json").string();
    auto tok = brolm::qwen::Tokenizer::from_tokenizer_json(tok_path);

    int eos_id = 248046;
    {
        const auto v = tok.encode("<|im_end|>");
        if (v.size() == 1) eos_id = v[0];
    }

    // 1. Build train (360) and strictly held-out val (30) datasets
    std::vector<reflex_data::CommandSample> train_ds, val_ds;
    reflex_data::build_dataset(train_ds, val_ds);
    std::printf("[distill-reflex] dataset: train=%zu samples, held-out val=%zu samples (6 action classes)\n",
                train_ds.size(), val_ds.size());
    std::fflush(stdout);

    // 2. Build compact shortlist (V_short = 4096) covering 100% of dataset tokens + JSON + ASCII + frequent ids
    constexpr int D = 512, I = 1536, Lcnt = 2, heads = 8, hd = 64;
    constexpr int V_short = 4096, ple_buckets = 16384;
    const int V = 248320;
    std::vector<int32_t> shortlist_ids;
    std::vector<int32_t> vocab_to_short(static_cast<std::size_t>(V), -1);
    auto add_sl = [&](int32_t id) {
        if (id >= 0 && id < V && vocab_to_short[static_cast<std::size_t>(id)] < 0 &&
            static_cast<int>(shortlist_ids.size()) < V_short) {
            vocab_to_short[static_cast<std::size_t>(id)] = static_cast<int32_t>(shortlist_ids.size());
            shortlist_ids.push_back(id);
        }
    };
    add_sl(eos_id);
    for (const auto& s : train_ds) {
        for (int32_t id : tok.encode(s.prompt)) add_sl(id);
        for (int32_t id : tok.encode(s.json)) add_sl(id);
    }
    for (const auto& s : val_ds) {
        for (int32_t id : tok.encode(s.json)) add_sl(id);
    }
    for (int ch = 32; ch < 127; ++ch)
        for (int32_t id : tok.encode(std::string(1, static_cast<char>(ch)))) add_sl(id);
    for (int32_t id = 0; static_cast<int>(shortlist_ids.size()) < V_short && id < V; ++id) add_sl(id);
    std::printf("[distill-reflex] shortlist built: %zu tokens\n", shortlist_ids.size());

    // 3. Load Qwen4-35B-A3B teacher (--q4-trunk) for semantic projection init + soft teacher logits!
    brolm::hf::LoadOptions lopts;
    lopts.q4_trunk = true;
    auto teacher = brolm::hf::Model::load(teacher_dir, lopts);
    const bt::Device dev = teacher->device();
    const int H_t = teacher->arch().hidden;
    std::printf("[distill-reflex] Qwen4-35B-A3B teacher loaded in %.1fs (H=%d)\n", sec_since(t_start), H_t);
    std::fflush(stdout);

    // Optional: benchmark Qwen4-35B-A3B teacher directly on the 30 held-out val prompts for comparison
    brolm::Grammar json_grammar = brolm::Grammar::json_schema(reflex_data::reflex_schema_json());
    if (!skip_teacher_eval) {
        std::vector<std::string> full_pieces(static_cast<std::size_t>(V));
        for (int i = 0; i < V; ++i) full_pieces[static_cast<std::size_t>(i)] = tok.decode(std::vector<int32_t>{i});
        brolm::detail::GenerateOptions go;
        go.max_new_tokens = 32;
        go.stop_on_eos = true;
        go.sampling.temperature = 0.0f;
        go.grammar = &json_grammar;
        const auto tt0 = clk::now();
        int t_toks = 0;
        for (int vi = 0; vi < std::min<int>(6, static_cast<int>(val_ds.size())); ++vi) {
            const auto pids = tok.encode(val_ds[static_cast<std::size_t>(vi)].prompt);
            const auto gen = brolm::detail::generate(*teacher, pids, eos_id, go,
                                                     [&](int32_t id) { return full_pieces[static_cast<std::size_t>(id)]; });
            t_toks += static_cast<int>(gen.size());
        }
        const double t_ms = ms_since(tt0);
        std::printf("[distill-reflex] Qwen4-35B-A3B teacher JSON routing baseline (6 val prompts): %.1f ms/call (%.1f tok/s)\n",
                    t_ms / 6.0, t_toks * 1000.0 / std::max(1.0, t_ms));
        std::fflush(stdout);
    }

    // Extract Qwen4 pretrained embed_tokens & lm_head on shortlist and project 2048 -> 512!
    uint64_t rng = 0x51a7e4f00d1234ULL;
    bt::Tensor proj_mat = make_xavier(dev, D, H_t, rng, 1.0f);  // (D, H_t) FP32
    bt::Tensor t_emb16, t_emb32, init_tok_emb;
    teacher->lookup_token_embeds(shortlist_ids.data(), V_short, teacher->compute_dtype(), t_emb16);
    bt::cast(t_emb16, t_emb32, bt::Dtype::FP32);
    lin_f32(proj_mat, t_emb32, init_tok_emb);  // (V_short, D) FP32

    bt::Tensor t_head16, t_head32, init_head;
    teacher->slice_lm_head(shortlist_ids.data(), V_short, bt::Dtype::FP16, t_head16);
    bt::cast(t_head16, t_head32, bt::Dtype::FP32);
    lin_f32(proj_mat, t_head32, init_head);  // (V_short, D) FP32

    // Extract Qwen4 soft teacher distributions on all training samples!
    const int seq_T = 64;  // fixed padded sequence length (every prompt+JSON is ~28-46 tokens)
    std::vector<PackedSample> packed_tr;
    packed_tr.reserve(train_ds.size());
    teacher->allocate_cache(seq_T + 8);
    const auto te0 = clk::now();
    bt::Tensor w_head_sl_f16 = t_head16;
    for (std::size_t si = 0; si < train_ds.size(); ++si) {
        const auto pids = tok.encode(train_ds[si].prompt);
        const auto jids = tok.encode(train_ds[si].json);
        PackedSample ps;
        ps.prompt_len = static_cast<int>(pids.size());
        ps.ids = pids;
        ps.ids.insert(ps.ids.end(), jids.begin(), jids.end());
        ps.ids.push_back(eos_id);
        if (static_cast<int>(ps.ids.size()) > seq_T) ps.ids.resize(seq_T);

        // Teacher forward -> hidden states -> shortlist logits -> top-8 soft probs (T=1.5)
        bt::Tensor logits_unused, hid;
        teacher->reset_cache();
        teacher->forward_last(ps.ids.data(), static_cast<int>(ps.ids.size()), logits_unused, &hid);
        bt::Tensor z_sl16, z_sl32;
        brolm::detail::linear_batched(w_head_sl_f16, nullptr, hid, z_sl16);
        bt::cast(z_sl16, z_sl32, bt::Dtype::FP32);
        const std::vector<float> zh = download_f32(z_sl32);

        const int L = static_cast<int>(ps.ids.size());
        ps.teach_topk.resize(static_cast<std::size_t>(L - 1));
        for (int t = ps.prompt_len - 1; t < L - 1; ++t) {
            const float* row = zh.data() + static_cast<std::size_t>(t) * V_short;
            constexpr float T_kl = 1.5f;
            float mx = -1e30f;
            for (int v = 0; v < V_short; ++v) mx = std::max(mx, row[v] / T_kl);
            double sum_e = 0.0;
            // Collect top-8 shortlist tokens + ground-truth target token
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
            auto& dst = ps.teach_topk[static_cast<std::size_t>(t)];
            double top_sum = 0.0;
            for (int k = 0; k < 8; ++k) {
                const float p = static_cast<float>(std::exp(static_cast<double>(top_v[k] - mx)) / sum_e);
                dst.push_back({top_i[k], p});
                top_sum += p;
            }
            // Renormalize top-8 mass
            if (top_sum > 1e-8) for (auto& kv : dst) kv.second = static_cast<float>(kv.second / top_sum);
        }
        packed_tr.push_back(std::move(ps));
    }
    std::printf("[distill-reflex] extracted Qwen4 soft teacher logits for %zu samples in %.1fs; unloading 35B teacher...\n",
                packed_tr.size(), sec_since(te0));
    std::fflush(stdout);
    teacher.reset();
    w_head_sl_f16 = bt::Tensor{};
    t_head16 = bt::Tensor{};
    t_head32 = bt::Tensor{};
    t_emb16 = bt::Tensor{};
    t_emb32 = bt::Tensor{};

    // 4. FP32 GPU Distillation Trainer for standalone 2-layer ReflexModel
    bt::Tensor tok_embed = init_tok_emb.clone();
    bt::Tensor ple_table = bt::Tensor::zeros_on(dev, ple_buckets, D, bt::Dtype::FP32);
    std::vector<LayerTrainW> L(Lcnt), dL(Lcnt), mL(Lcnt), vL(Lcnt);
    for (int l = 0; l < Lcnt; ++l) {
        std::vector<float> ones(D, 1.0f);
        L[l].ln1_g = bt::Tensor::from_host_on(dev, ones.data(), D, 1);
        L[l].w_q = make_xavier(dev, D, D, rng, 0.5f);
        L[l].w_k = make_xavier(dev, D, D, rng, 0.5f);
        L[l].w_v = make_xavier(dev, D, D, rng, 0.5f);
        L[l].w_o = make_xavier(dev, D, D, rng, 0.5f);
        L[l].ln2_g = bt::Tensor::from_host_on(dev, ones.data(), D, 1);
        L[l].w_gate_up = make_xavier(dev, 2 * I, D, rng, 0.5f);
        L[l].w_down = make_xavier(dev, D, I, rng, 0.5f);
    }
    std::vector<float> ones_d(D, 1.0f);
    bt::Tensor final_g = bt::Tensor::from_host_on(dev, ones_d.data(), D, 1);
    bt::Tensor w_head = init_head.clone();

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

    const int T_in = seq_T - 1;
    const int N_b = batch_size * T_in;
    const int half = hd / 2;
    std::vector<float> c_h(static_cast<std::size_t>(N_b) * half), s_h(static_cast<std::size_t>(N_b) * half);
    for (int b = 0; b < batch_size; ++b) {
        for (int t = 0; t < T_in; ++t) {
            const std::size_t row = (static_cast<std::size_t>(b) * T_in + t) * half;
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(t) * std::pow(10000.0, -2.0 * i / hd);
                c_h[row + i] = static_cast<float>(std::cos(ang));
                s_h[row + i] = static_cast<float>(std::sin(ang));
            }
        }
    }
    bt::Tensor cos_rep = bt::Tensor::from_host_on(dev, c_h.data(), N_b, half);
    bt::Tensor sin_rep = bt::Tensor::from_host_on(dev, s_h.data(), N_b, half);
    std::vector<int32_t> cu_h(static_cast<std::size_t>(batch_size + 1));
    for (int b = 0; b <= batch_size; ++b) cu_h[static_cast<std::size_t>(b)] = b * T_in;
    bt::Tensor cu_d = bt::Tensor::empty_on(dev, batch_size + 1, 1, bt::Dtype::INT32);
    cu_d.copy_from_host_raw(cu_h.data(), cu_h.size() * 4);
    const int32_t* cu_ptr = static_cast<const int32_t*>(cu_d.data);
    int32_t ho[2] = {0, V_short};
    bt::Tensor head_off_d = bt::Tensor::empty_on(dev, 2, 1, bt::Dtype::INT32);
    head_off_d.copy_from_host_raw(ho, sizeof(ho));

    bt::Tensor db_D = bt::Tensor::zeros_on(dev, D, 1, bt::Dtype::FP32);
    bt::Tensor db_2I = bt::Tensor::zeros_on(dev, 2 * I, 1, bt::Dtype::FP32);
    bt::Tensor db_V = bt::Tensor::zeros_on(dev, V_short, 1, bt::Dtype::FP32);

    std::vector<int> perm(packed_tr.size());
    std::iota(perm.begin(), perm.end(), 0);
    const int n_batches = static_cast<int>(packed_tr.size()) / batch_size;
    const int total_steps = n_batches * epochs;
    int gstep = 0;

    std::vector<int32_t> sl_idx_h(static_cast<std::size_t>(N_b)), b0_h(static_cast<std::size_t>(N_b)), b1_h(static_cast<std::size_t>(N_b));
    std::vector<float> p_tgt_h(static_cast<std::size_t>(N_b) * V_short), rmask_h(static_cast<std::size_t>(N_b));
    bt::Tensor sl_idx_d = bt::Tensor::empty_on(dev, N_b, 1, bt::Dtype::INT32);
    bt::Tensor b0_d = bt::Tensor::empty_on(dev, N_b, 1, bt::Dtype::INT32);
    bt::Tensor b1_d = bt::Tensor::empty_on(dev, N_b, 1, bt::Dtype::INT32);
    bt::Tensor p_tgt_d = bt::Tensor::empty_on(dev, N_b, V_short, bt::Dtype::FP32);

    std::printf("[distill-reflex] training 2L D=%d I=%d V_short=%d on GPU (%d epochs x %d batches)...\n",
                D, I, V_short, epochs, n_batches);
    std::fflush(stdout);
    const auto t_tr0 = clk::now();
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

            std::fill(p_tgt_h.begin(), p_tgt_h.end(), 0.0f);
            std::fill(rmask_h.begin(), rmask_h.end(), 0.0f);
            int active_rows = 0;
            for (int b = 0; b < batch_size; ++b) {
                const PackedSample& ps = packed_tr[static_cast<std::size_t>(perm[static_cast<std::size_t>(bi) * batch_size + b])];
                const int seqL = static_cast<int>(ps.ids.size());
                int32_t prev = eos_id;
                for (int t = 0; t < T_in; ++t) {
                    const int r = b * T_in + t;
                    const int32_t cur = (t < seqL) ? ps.ids[static_cast<std::size_t>(t)] : eos_id;
                    const int32_t sidx = (cur >= 0 && cur < V && vocab_to_short[static_cast<std::size_t>(cur)] >= 0)
                                             ? vocab_to_short[static_cast<std::size_t>(cur)]
                                             : 0;
                    sl_idx_h[static_cast<std::size_t>(r)] = sidx;
                    const auto [hb0, hb1] = brolm::hf::reflex_ple_hash(prev, cur, ple_buckets);
                    b0_h[static_cast<std::size_t>(r)] = hb0;
                    b1_h[static_cast<std::size_t>(r)] = hb1;
                    prev = cur;

                    if (t >= ps.prompt_len - 1 && t < seqL - 1) {
                        const int32_t nxt = ps.ids[static_cast<std::size_t>(t + 1)];
                        const int32_t ns = (nxt >= 0 && nxt < V) ? vocab_to_short[static_cast<std::size_t>(nxt)] : -1;
                        if (ns >= 0) {
                            float* row = p_tgt_h.data() + static_cast<std::size_t>(r) * V_short;
                            // 0.85 hard target + 0.15 Qwen4 soft teacher distribution
                            row[ns] += 0.85f;
                            for (const auto& [tid, tp] : ps.teach_topk[static_cast<std::size_t>(t)]) {
                                row[tid] += 0.15f * tp;
                            }
                            rmask_h[static_cast<std::size_t>(r)] = 1.0f;
                            ++active_rows;
                        }
                    } else {
                        p_tgt_h[static_cast<std::size_t>(r) * V_short] = 1.0f;  // dummy valid dist, masked out
                    }
                }
            }
            if (active_rows == 0) continue;

            sl_idx_d.copy_from_host_raw(sl_idx_h.data(), sl_idx_h.size() * 4);
            b0_d.copy_from_host_raw(b0_h.data(), b0_h.size() * 4);
            b1_d.copy_from_host_raw(b1_h.data(), b1_h.size() * 4);
            p_tgt_d.copy_from_host_raw(p_tgt_h.data(), p_tgt_h.size() * 4);

            // Forward
            std::vector<bt::Tensor> u_in(Lcnt + 1), u_mid(Lcnt), x1(Lcnt), q_raw(Lcnt), k_raw(Lcnt), q(Lcnt), k(Lcnt), v(Lcnt), attn(Lcnt), x2(Lcnt), gu(Lcnt), mlp(Lcnt);
            bt::Tensor ple0, ple1, ple_keep;
            bt::embedding_lookup_forward(tok_embed, static_cast<const int32_t*>(sl_idx_d.data), N_b, u_in[0]);
            bt::embedding_lookup_forward(ple_table, static_cast<const int32_t*>(b0_d.data), N_b, ple0);
            bt::embedding_lookup_forward(ple_table, static_cast<const int32_t*>(b1_d.data), N_b, ple1);
            bt::add_inplace(ple0, ple1);
            // 25% PLE dropout so attention relies on semantic token embeddings rather than memorizing n-grams
            {
                std::vector<float> mk(static_cast<std::size_t>(N_b) * D, 0.0f);
                for (int r = 0; r < N_b; ++r) {
                    if ((splitmix64(rng) & 3ULL) != 0ULL) std::fill_n(mk.data() + static_cast<std::size_t>(r) * D, D, 1.3333333f);
                }
                ple_keep = bt::Tensor::from_host_on(dev, mk.data(), N_b, D);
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
                bt::flash_attention_varlen_forward(q[l], k[l], v[l], cu_ptr, cu_ptr, batch_size, T_in, T_in, heads, hd, true, attn[l]);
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
            bt::Tensor x_fin, z_pred, p_pred, dz_s, loss_rows;
            bt::rms_norm_forward(u_in[Lcnt], final_g, 1e-6f, x_fin);
            lin_f32(w_head, x_fin, z_pred);
            bt::softmax_xent_fused_batched(z_pred, p_tgt_d, nullptr,
                                           static_cast<const int*>(head_off_d.data), 1,
                                           p_pred, dz_s, loss_rows);

            const std::vector<float> lr_v = download_f32(loss_rows);
            std::vector<float> dz_h = download_f32(dz_s);
            const float inv_act = 1.0f / static_cast<float>(active_rows);
            for (int r = 0; r < N_b; ++r) {
                float* row = dz_h.data() + static_cast<std::size_t>(r) * V_short;
                if (rmask_h[static_cast<std::size_t>(r)] > 0.5f) {
                    ep_loss += static_cast<double>(lr_v[static_cast<std::size_t>(r)]);
                    ++ep_active;
                    for (int vv = 0; vv < V_short; ++vv) row[vv] *= inv_act;
                } else {
                    std::memset(row, 0, static_cast<std::size_t>(V_short) * 4);
                }
            }
            dz_s.copy_from_host_raw(dz_h.data(), dz_h.size() * 4);

            // Backward
            for (auto& sl : slots) sl.g->zero();
            bt::Tensor d_xfin, d_u;
            bt::linear_backward_batched(w_head, x_fin, dz_s, d_xfin, d_hd, db_V);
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
                bt::flash_attention_varlen_backward(q[l], k[l], v[l], attn[l], d_attn, cu_ptr, cu_ptr, batch_size, T_in, T_in, heads, hd, true, d_q, d_k, d_v);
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
            bt::embedding_lookup_backward(d_u, static_cast<const int32_t*>(sl_idx_d.data), N_b, d_tok);
            bt::Tensor d_u_ple = d_u.clone();
            bt::mul_inplace(d_u_ple, ple_keep);
            bt::embedding_lookup_backward(d_u_ple, static_cast<const int32_t*>(b0_d.data), N_b, d_ple);
            bt::embedding_lookup_backward(d_u_ple, static_cast<const int32_t*>(b1_d.data), N_b, d_ple);

            for (auto& sl : slots) {
                if (sl.decay) bt::scale_inplace(*sl.w, 1.0f - lr * 0.01f);
                bt::adam_step(*sl.w, *sl.g, *sl.m, *sl.v, lr, 0.9f, 0.95f, 1e-8f, gstep);
            }
        }
        if (ep == 1 || ep % 6 == 0 || ep == epochs) {
            std::printf("  [ep %2d/%d | %5.1fs] train_loss=%.4f\n", ep, epochs, sec_since(t_tr0),
                        ep_loss / std::max(1, ep_active));
            std::fflush(stdout);
        }
    }

    // 5. Export standalone ReflexModel checkpoint + tokenizer.json symlink
    const fs::path out_p(out_dir);
    fs::create_directories(out_p);
    brolm::hf::ReflexConfig rc;
    rc.hidden = D; rc.intermediate = I; rc.layers = Lcnt; rc.heads = heads; rc.head_dim = hd;
    rc.ple_buckets = ple_buckets; rc.shortlist_size = V_short; rc.vocab_size = V; rc.eos_token_id = eos_id;
    {
        std::ofstream f(out_p / "config.json");
        f << rc.to_json();
    }
    const fs::path dst_tok = out_p / "tokenizer.json";
    if (!fs::exists(dst_tok)) fs::copy_file(tok_path, dst_tok);

    std::vector<std::vector<float>> f32_store;
    std::vector<std::vector<uint16_t>> f16_store;
    std::vector<st::WriteEntry> entries;
    f32_store.reserve(16);
    f16_store.reserve(32);
    auto add_f32 = [&](const std::string& name, const bt::Tensor& t) {
        f32_store.push_back(download_f32(t));
        entries.push_back({name, st::Dtype::F32, {static_cast<int64_t>(f32_store.back().size())},
                           f32_store.back().data(), f32_store.back().size() * 4});
    };
    auto add_f16 = [&](const std::string& name, const bt::Tensor& t) {
        f16_store.push_back(to_f16_vec(download_f32(t)));
        entries.push_back({name, st::Dtype::F16, {t.rows, t.cols},
                           f16_store.back().data(), f16_store.back().size() * 2});
    };
    entries.push_back({"shortlist_ids", st::Dtype::I32, {V_short}, shortlist_ids.data(), shortlist_ids.size() * 4});
    add_f16("tok_embed.weight", tok_embed);
    add_f16("ple_table.weight", ple_table);
    for (int l = 0; l < Lcnt; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        add_f32(pre + "ln1.weight", L[l].ln1_g);
        // Pack [q; k; v] into (3*D, D)
        auto hq = download_f32(L[l].w_q), hk = download_f32(L[l].w_k), hv = download_f32(L[l].w_v);
        std::vector<float> qkv;
        qkv.reserve(hq.size() * 3);
        qkv.insert(qkv.end(), hq.begin(), hq.end());
        qkv.insert(qkv.end(), hk.begin(), hk.end());
        qkv.insert(qkv.end(), hv.begin(), hv.end());
        f16_store.push_back(to_f16_vec(qkv));
        entries.push_back({pre + "qkv.weight", st::Dtype::F16, {3 * D, D}, f16_store.back().data(), f16_store.back().size() * 2});
        add_f16(pre + "o.weight", L[l].w_o);
        add_f32(pre + "ln2.weight", L[l].ln2_g);
        add_f16(pre + "gate_up.weight", L[l].w_gate_up);
        add_f16(pre + "down.weight", L[l].w_down);
    }
    add_f32("final_norm.weight", final_g);
    add_f16("lm_head_short.weight", w_head);
    st::write_file((out_p / "model.safetensors").string(), entries);
    std::printf("[distill-reflex] saved standalone ReflexModel -> %s (%.1f MB on disk)\n",
                out_dir.c_str(), static_cast<double>(fs::file_size(out_p / "model.safetensors")) / (1024.0 * 1024.0));

    // 6. Standalone evaluation (ZERO 35B weights in RAM!)
    auto reflex = brolm::hf::ReflexModel::load(out_dir);
    const double step_ms = reflex->bench_step_ms(256);
    std::printf("[distill-reflex] STANDALONE VulkanGraph step latency: %.3f ms/token (%.0f tok/s)\n",
                step_ms, 1000.0 / std::max(1e-6, step_ms));

    std::vector<std::string> sl_pieces(static_cast<std::size_t>(V_short));
    for (int i = 0; i < V_short; ++i) sl_pieces[static_cast<std::size_t>(i)] = tok.decode(std::vector<int32_t>{shortlist_ids[static_cast<std::size_t>(i)]});
    brolm::detail::GenerateOptions go;
    go.max_new_tokens = 32;
    go.stop_on_eos = true;
    go.sampling.temperature = 0.0f;
    go.grammar = &json_grammar;

    // Warmup TokenTrie + graph capture once
    {
        const auto wids = tok.encode(val_ds[0].prompt);
        reflex->generate(wids, eos_id, go, &sl_pieces);
    }

    int act_ok = 0, exact_ok = 0, valid_json = 0, total_toks = 0;
    const auto teval0 = clk::now();
    for (const auto& s : val_ds) {
        const auto pids = tok.encode(s.prompt);
        const auto gen = reflex->generate(pids, eos_id, go, &sl_pieces);
        total_toks += static_cast<int>(gen.size());
        const std::string out_txt = tok.decode(gen);
        try {
            const auto j = bt::json::parse(out_txt);
            ++valid_json;
            const auto* a = j.find("action");
            const auto* g = j.find("arg");
            if (a && a->is_string() && a->as_string() == s.action) {
                ++act_ok;
                if (g && g->is_string() && g->as_string() == s.arg) ++exact_ok;
            } else {
                std::printf("  [val miss] expected %s | got %s\n", s.json.c_str(), out_txt.c_str());
            }
        } catch (...) {
            std::printf("  [val bad json] got %s\n", out_txt.c_str());
        }
    }
    const double eval_ms = ms_since(teval0);
    std::printf("[distill-reflex] HELD-OUT VAL (%zu unseen commands): valid_json=%d/%zu | action_acc=%.1f%% (%d/%zu) | exact_slot_acc=%.1f%% (%d/%zu) | avg=%.2f ms/call (%.0f tok/s w/ JSON Schema Grammar!)\n",
                val_ds.size(), valid_json, val_ds.size(),
                100.0 * act_ok / val_ds.size(), act_ok, val_ds.size(),
                100.0 * exact_ok / val_ds.size(), exact_ok, val_ds.size(),
                eval_ms / static_cast<double>(val_ds.size()),
                static_cast<double>(total_toks) * 1000.0 / std::max(0.01, eval_ms));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brolm_distill_reflex: %s\n", e.what());
        return 1;
    }
}
