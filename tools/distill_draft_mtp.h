#pragma once

// brolm_distill_draft — Extract Qwen4-35B-A3B's pretrained 1-layer MTP backbone
// (`mtp.*`) and distill its 805M-param 256-expert MoE into a compact 12.6M-param
// dense SwiGLU expert (64x MoE compression) + 4.2M-param Step-2+ self-feeding
// 4-stream adapter -> standalone `brolm_qwen4_mtp_draft` checkpoint.

#include "brolm/detail/compute.h"
#include "brolm/detail/device.h"
#include "brolm/detail/generate.h"
#include "brolm/hf.h"
#include "brolm/hf_draft.h"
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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace distill_mtp {

double sec_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void lin(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y) {
    brolm::detail::linear_batched(W, nullptr, X, Y);
}

void lin_f32(const bt::Tensor& W, const bt::Tensor& X, bt::Tensor& Y) {
    bt::linear_forward_batched_ex(W, nullptr, X, 0, bt::kLinearEpiStore, nullptr, Y);
}

bt::Tensor flat_view(const bt::Tensor& t, std::size_t elem_off, int rows, int cols) {
    return bt::Tensor::view(t.device,
                            static_cast<char*>(t.data) + elem_off * static_cast<std::size_t>(bt::dtype_size_bytes(t.dtype)),
                            rows, cols, t.dtype);
}

void headnorm(const bt::Tensor& X, int heads, int hd, const bt::Tensor& g, float eps, bt::Tensor& Y) {
    const bt::Tensor xv = bt::Tensor::view(X.device, X.data, X.rows * heads, hd, X.dtype);
    const int rows = X.rows;
    bt::rms_norm_forward(xv, g, eps, Y);
    Y.rows = rows;
    Y.cols = heads * hd;
}

std::vector<int32_t> rot_rows(int heads, int hd, int rot, int stride, int r0) {
    std::vector<int32_t> out;
    for (int h = 0; h < heads; ++h) {
        const int b = r0 + h * stride;
        for (int j = 0; j < rot / 2; ++j) {
            out.push_back(b + j);
            out.push_back(b + j + rot / 2);
        }
        for (int m = rot; m < hd; ++m) out.push_back(b + m);
    }
    return out;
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

// ─── Native Qwen4 MTP teacher block (loaded from teacher shards) ───────────

struct HcHost {
    std::vector<float> gamma, down, up, inject;
    bt::Tensor d_gamma, d_down, d_up, d_inject;
};

struct NativeMtp {
    int H = 2048, S = 4, SH = 8192, R = 256;
    int n_q = 16, n_kv = 2, hd = 256, rot = 64;
    int E = 256, topk = 8, inter = 512;
    float eps = 1e-6f, theta = 1e7f;
    bt::Device dev;
    bt::Dtype dt = bt::Dtype::FP16;

    // Host FP32 copies (for lossless export to Qwen4-35B-A3B-draft/model.safetensors)
    std::vector<float> h_pre_nh, h_pre_ne, h_fc_h, h_fc_e;
    std::vector<float> h_qgkv, h_o, h_qn, h_kn;
    std::vector<float> h_sg, h_sgu, h_sdown;
    HcHost ahc, mhc, mixer;

    // Device weights
    bt::Tensor pre_nh, pre_ne, fc_h, fc_e;
    bt::Tensor qgkv, o, q_norm, k_norm;
    bt::Tensor shared_gate, shared_gate_up, shared_down;
    bt::Tensor router_only, experts_gate_up, experts_down;  // freed after extraction!
    bt::Tensor cos_all, sin_all;

    void load(const std::string& teacher_dir, bt::Device d, bt::Dtype compute_dt, bool load_routed_experts) {
        dev = d;
        dt = compute_dt;
        std::vector<st::File> shards;
        std::unordered_map<std::string, const st::TensorView*> by_name;
        for (const auto& e : fs::directory_iterator(teacher_dir)) {
            if (e.path().extension() == ".safetensors") {
                shards.push_back(st::File::open(e.path().string()));
            }
        }
        for (const auto& f : shards) {
            for (const auto& tv : f.tensors()) {
                if (tv.name.rfind("mtp.", 0) == 0) by_name[tv.name] = &tv;
            }
        }
        auto get_v = [&](const std::string& n) -> const st::TensorView& {
            auto it = by_name.find(n);
            if (it == by_name.end()) throw std::runtime_error("missing MTP tensor: " + n);
            return *it->second;
        };
        auto read_f32 = [&](const std::string& n, int64_t expect) {
            const st::TensorView& v = get_v(n);
            if (v.numel() != expect) throw std::runtime_error("wrong size for " + n);
            std::vector<float> out(static_cast<std::size_t>(expect));
            if (v.dtype == st::Dtype::F32) {
                std::memcpy(out.data(), v.data, out.size() * 4);
            } else if (v.dtype == st::Dtype::BF16) {
                const auto* s = reinterpret_cast<const uint16_t*>(v.data);
                for (int64_t i = 0; i < expect; ++i) out[static_cast<std::size_t>(i)] = bt::bf16_bits_to_fp32(s[i]);
            } else {
                const auto* s = reinterpret_cast<const uint16_t*>(v.data);
                for (int64_t i = 0; i < expect; ++i) out[static_cast<std::size_t>(i)] = bt::fp16_bits_to_fp32(s[i]);
            }
            return out;
        };
        auto up_vec = [&](const std::vector<float>& v) {
            return bt::Tensor::from_host_on(dev, v.data(), static_cast<int>(v.size()), 1);
        };
        auto up_mat = [&](const std::vector<float>& v, int rows, int cols, bool q8 = true) {
            bt::Tensor f = bt::Tensor::from_host_on(dev, v.data(), rows, cols), out;
            if (dev.is_gpu() && dt == bt::Dtype::FP16 && q8 && cols % 32 == 0) {
                bt::quantize_gguf(f, bt::Dtype::Q8_0, out);
            } else {
                bt::cast(f, out, dt);
            }
            return out;
        };
        auto load_hc = [&](const std::string& p, HcHost& hc, bool has_inj) {
            hc.gamma = read_f32(p + "hc_norm.weight", SH);
            for (float& x : hc.gamma) x += 1.0f;
            hc.down = read_f32(p + "input_mix_weight_down.weight", static_cast<int64_t>(R) * SH);
            for (float& x : hc.down) x *= (1.0f / S);
            hc.up = read_f32(p + "input_mix_weight_up.weight", static_cast<int64_t>(SH) * R);
            hc.d_gamma = up_vec(hc.gamma);
            hc.d_down = up_mat(hc.down, R, SH);
            hc.d_up = up_mat(hc.up, SH, R);
            if (has_inj) {
                hc.inject = read_f32(p + "block_inject_weight.weight", static_cast<int64_t>(S) * SH);
                for (float& x : hc.inject) x *= (1.0f / S);
                hc.d_inject = up_mat(hc.inject, S, SH, false);
            }
        };

        h_pre_nh = read_f32("mtp.pre_fc_norm_hidden.weight", SH);
        for (float& x : h_pre_nh) x += 1.0f;
        h_pre_ne = read_f32("mtp.pre_fc_norm_embedding.weight", H);
        for (float& x : h_pre_ne) x += 1.0f;
        h_fc_h = read_f32("mtp.fc_hidden.weight", static_cast<int64_t>(H) * H);
        h_fc_e = read_f32("mtp.fc_embedding.weight", static_cast<int64_t>(H) * H);
        pre_nh = up_vec(h_pre_nh);
        pre_ne = up_vec(h_pre_ne);
        fc_h = up_mat(h_fc_h, H, H);
        fc_e = up_mat(h_fc_e, H, H);

        load_hc("mtp.layers.0.attn_hyper_connection.", ahc, true);
        load_hc("mtp.layers.0.mlp_hyper_connection.", mhc, true);
        load_hc("mtp.hyper_connection_mixer.", mixer, false);

        const int QD = n_q * hd, KVD = n_kv * hd;
        const auto hd_perm = rot_rows(1, hd, rot, hd, 0);
        std::vector<int32_t> q_rows, g_rows;
        for (int h = 0; h < n_q; ++h) {
            for (int32_t r : rot_rows(1, hd, rot, hd, h * 2 * hd)) q_rows.push_back(r);
            for (int j = 0; j < hd; ++j) g_rows.push_back(h * 2 * hd + hd + j);
        }
        const auto k_rows = rot_rows(n_kv, hd, rot, hd, 0);
        auto append_sel = [&](std::vector<float>& dst, const std::vector<float>& src, const std::vector<int32_t>* sel) {
            if (!sel) {
                dst.insert(dst.end(), src.begin(), src.end());
            } else {
                for (int32_t r : *sel) {
                    const auto* p = src.data() + static_cast<std::size_t>(r) * H;
                    dst.insert(dst.end(), p, p + H);
                }
            }
        };
        const auto qh = read_f32("mtp.layers.0.self_attn.q_proj.weight", static_cast<int64_t>(2 * QD) * H);
        h_qgkv.clear();
        h_qgkv.reserve(static_cast<std::size_t>(2 * QD + 2 * KVD) * H);
        append_sel(h_qgkv, qh, &q_rows);
        append_sel(h_qgkv, qh, &g_rows);
        append_sel(h_qgkv, read_f32("mtp.layers.0.self_attn.k_proj.weight", static_cast<int64_t>(KVD) * H), &k_rows);
        append_sel(h_qgkv, read_f32("mtp.layers.0.self_attn.v_proj.weight", static_cast<int64_t>(KVD) * H), nullptr);
        h_o = read_f32("mtp.layers.0.self_attn.o_proj.weight", static_cast<int64_t>(H) * QD);

        auto perm_gain = [&](const std::string& n) {
            auto g = read_f32(n, hd);
            for (float& x : g) x += 1.0f;
            std::vector<float> out(g.size());
            for (std::size_t i = 0; i < out.size(); ++i) out[i] = g[static_cast<std::size_t>(hd_perm[i])];
            return out;
        };
        h_qn = perm_gain("mtp.layers.0.self_attn.q_norm.weight");
        h_kn = perm_gain("mtp.layers.0.self_attn.k_norm.weight");
        qgkv = up_mat(h_qgkv, 2 * QD + 2 * KVD, H);
        o = up_mat(h_o, H, QD);
        q_norm = up_vec(h_qn);
        k_norm = up_vec(h_kn);

        h_sg = read_f32("mtp.layers.0.mlp.shared_expert_gate.weight", H);
        auto sh_g = read_f32("mtp.layers.0.mlp.shared_expert.gate_proj.weight", static_cast<int64_t>(inter) * H);
        auto sh_u = read_f32("mtp.layers.0.mlp.shared_expert.up_proj.weight", static_cast<int64_t>(inter) * H);
        h_sgu = std::move(sh_g);
        h_sgu.insert(h_sgu.end(), sh_u.begin(), sh_u.end());
        h_sdown = read_f32("mtp.layers.0.mlp.shared_expert.down_proj.weight", static_cast<int64_t>(H) * inter);
        shared_gate = up_mat(h_sg, 1, H, false);
        shared_gate_up = up_mat(h_sgu, 2 * inter, H);
        shared_down = up_mat(h_sdown, H, inter);

        if (load_routed_experts) {
            const auto rg = read_f32("mtp.layers.0.mlp.gate.weight", static_cast<int64_t>(E) * H);
            router_only = up_mat(rg, E, H, false);
            auto quant_exp = [&](const std::string& name, int N, int K) {
                const st::TensorView& v = get_v(name);
                const bt::Dtype sd = v.dtype == st::Dtype::BF16 ? bt::Dtype::BF16
                                     : v.dtype == st::Dtype::F16 ? bt::Dtype::FP16
                                                                 : bt::Dtype::FP32;
                const bt::Tensor raw = bt::Tensor::from_raw_bytes_on(dev, v.data, E * N, K, sd, v.nbytes);
                bt::Tensor q;
                bt::quantize_gguf(raw, bt::Dtype::Q4_K, q);
                return q;
            };
            experts_gate_up = quant_exp("mtp.layers.0.mlp.experts.gate_up_proj", 2 * inter, H);
            experts_down = quant_exp("mtp.layers.0.mlp.experts.down_proj", H, inter);
        }

        // Precompute RoPE up to 512 positions
        const int cap = 512, half = hd / 2;
        std::vector<float> c(static_cast<std::size_t>(cap) * half), s(c.size());
        for (int p = 0; p < cap; ++p) {
            for (int i = 0; i < rot / 2; ++i) {
                const double ang = static_cast<double>(p) * std::pow(static_cast<double>(theta), -2.0 * i / rot);
                c[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
                s[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
            }
            for (int i = rot / 2; i < half; ++i) {
                c[static_cast<std::size_t>(p) * half + i] = 1.0f;
                s[static_cast<std::size_t>(p) * half + i] = 0.0f;
            }
        }
        cos_all = bt::Tensor::from_host_on(dev, c.data(), cap, half);
        sin_all = bt::Tensor::from_host_on(dev, s.data(), cap, half);
    }

    void free_routed_experts() {
        router_only = bt::Tensor{};
        experts_gate_up = bt::Tensor{};
        experts_down = bt::Tensor{};
    }

    void run_hc(const HcHost& hc, const bt::Tensor& h32, bt::Tensor& x, bt::Tensor* inj) const {
        bt::Tensor hn, d, u;
        bt::hyper_norm(h32, hc.d_gamma, H, eps, dt, hn);
        lin(hc.d_down, hn, d);
        bt::silu_forward(d, d);
        lin(hc.d_up, d, u);
        bt::hyper_mix(u, hn, S, x);
        if (inj) lin(hc.d_inject, hn, *inj);
    }

    // Runs MTP on (h_prev [L, SH] FP32, e_cur [L, H] dt) for positions 0..L-1:
    //   - `use_routed`: use 256 routed experts
    //   - `d_gu, d_dn`: optional distilled dense expert (used when non-null)
    //   - `s2_g, s2_wa, s2_wb`: optional step2 adapter applied to hp
    // Outputs: x_mhc (L, H), y_routed (L, H, if use_routed), h_out (L, SH FP32), x_final (L, H dt).
    void forward_seq(const bt::Tensor& h_prev, const bt::Tensor& e_cur, bool use_routed,
                     const bt::Tensor* d_gu, const bt::Tensor* d_dn,
                     const bt::Tensor* s2_g, const bt::Tensor* s2_wa, const bt::Tensor* s2_wb,
                     bt::Tensor* out_hp_before_e, bt::Tensor* out_x_mhc, bt::Tensor* out_y_routed,
                     bt::Tensor& h_out, bt::Tensor& x_final) const {
        const int L = h_prev.rows;
        const int QD = n_q * hd, KVD = n_kv * hd, W = 2 * QD + 2 * KVD;

        bt::Tensor hn, hp;
        bt::hyper_norm(h_prev, pre_nh, H, eps, dt, hn);
        const bt::Tensor hn_sl = bt::Tensor::view(dev, hn.data, L * S, H, dt);
        lin(fc_h, hn_sl, hp);
        hp.rows = L;
        hp.cols = SH;
        if (out_hp_before_e) *out_hp_before_e = hp.clone();

        if (s2_g && s2_wa && s2_wb) {
            bt::Tensor h_dt, s2n, s2a, s2b;
            bt::cast(h_prev, h_dt, dt);
            bt::rms_norm_forward(h_dt, *s2_g, eps, s2n);
            lin(*s2_wa, s2n, s2a);
            bt::silu_forward(s2a, s2a);
            lin(*s2_wb, s2a, s2b);
            bt::add_inplace(hp, s2b);
        }

        bt::Tensor en, ep;
        bt::rms_norm_forward(e_cur, pre_ne, eps, en);
        lin(fc_e, en, ep);
        bt::Tensor ep4 = bt::Tensor::empty_on(dev, L, SH, dt);
        for (int st = 0; st < S; ++st) bt::copy_d2d_strided(ep, 0, H, ep4, st * H, SH, H, L);
        bt::add_inplace(hp, ep4);
        bt::cast(hp, h_out, bt::Dtype::FP32);

        // Attention sublayer
        bt::Tensor x, inj, qgkv_b;
        run_hc(ahc, h_out, x, &inj);
        lin(qgkv, x, qgkv_b);
        bt::Tensor q = bt::Tensor::empty_on(dev, L, QD, dt);
        bt::Tensor g = bt::Tensor::empty_on(dev, L, QD, dt);
        bt::Tensor k = bt::Tensor::empty_on(dev, L, KVD, dt);
        bt::Tensor v = bt::Tensor::empty_on(dev, L, KVD, dt);
        bt::copy_d2d_strided(qgkv_b, 0, W, q, 0, QD, QD, L);
        bt::copy_d2d_strided(qgkv_b, QD, W, g, 0, QD, QD, L);
        bt::copy_d2d_strided(qgkv_b, 2 * QD, W, k, 0, KVD, KVD, L);
        bt::copy_d2d_strided(qgkv_b, 2 * QD + KVD, W, v, 0, KVD, KVD, L);
        bt::Tensor qn, kn, attn, o_b;
        const bt::Tensor cos_c = flat_view(cos_all, 0, L, hd / 2);
        const bt::Tensor sin_c = flat_view(sin_all, 0, L, hd / 2);
        headnorm(q, n_q, hd, q_norm, eps, qn);
        bt::rope_apply(qn, cos_c, sin_c, hd, n_q, qn);
        headnorm(k, n_kv, hd, k_norm, eps, kn);
        bt::rope_apply(kn, cos_c, sin_c, hd, n_kv, kn);
        bt::flash_attention_decode(qn, kn, v, L, n_q, n_kv, attn);
        bt::sigmoid_forward(g, g);
        bt::mul_inplace(attn, g);
        lin(o, attn, o_b);
        bt::hyper_inject(h_out, o_b, inj, S);

        // MLP sublayer
        run_hc(mhc, h_out, x, &inj);
        if (out_x_mhc) *out_x_mhc = x.clone();

        bt::Tensor mlp_o;
        bool has_base = false;
        if (use_routed) {
            bt::Tensor rl, rl32, idx, wt, y1, y2;
            lin(router_only, x, rl);
            bt::cast(rl, rl32, bt::Dtype::FP32);
            bt::moe_route(rl32, E, topk, true, idx, wt);
            bt::moe_linear(experts_gate_up, E, idx, x, true, y1);
            bt::moe_linear(experts_down, E, idx, y1, false, y2);
            bt::moe_combine(y2, wt, mlp_o);
            if (out_y_routed) *out_y_routed = mlp_o.clone();
            has_base = true;
        } else if (d_gu && d_dn) {
            bt::Tensor dgu, dm;
            lin(*d_gu, x, dgu);
            bt::swiglu_forward(dgu, dm);
            lin(*d_dn, dm, mlp_o);
            has_base = true;
        }
        // Always add pretrained shared expert
        bt::Tensor sg, sg32, sgu, sm, o_sh;
        lin(shared_gate, x, sg);
        bt::cast(sg, sg32, bt::Dtype::FP32);
        bt::sigmoid_forward(sg32, sg32);
        lin(shared_gate_up, x, sgu);
        bt::swiglu_forward(sgu, sm);
        lin(shared_down, sm, o_sh);
        bt::moe_combine(o_sh, sg32, mlp_o, /*accumulate=*/has_base);
        bt::hyper_inject(h_out, mlp_o, inj, S);

        run_hc(mixer, h_out, x_final, nullptr);
    }
};

// ─── Corpus helpers ────────────────────────────────────────────────────────

std::vector<std::string> extract_arrow_utf8_spans(const fs::path& arrow_path, std::size_t max_bytes_out) {
    std::ifstream f(arrow_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open pile arrow file: " + arrow_path.string());
    std::vector<uint8_t> buf(4 << 20);
    std::vector<std::string> docs;
    std::string cur;
    std::size_t total = 0;
    auto flush_cur = [&]() {
        if (cur.size() >= 600) {
            int alpha = 0;
            for (unsigned char c : cur) if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) ++alpha;
            if (alpha * 100 / static_cast<int>(cur.size()) >= 45) {
                total += cur.size();
                docs.push_back(std::move(cur));
            }
        }
        cur.clear();
    };
    while (f && total < max_bytes_out) {
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::size_t n = static_cast<std::size_t>(f.gcount());
        std::size_t i = 0;
        while (i < n && total < max_bytes_out) {
            const uint8_t b = buf[i];
            if ((b >= 0x20 && b <= 0x7e) || b == '\n' || b == '\r' || b == '\t') {
                cur.push_back(static_cast<char>(b));
                ++i;
            } else if ((b & 0xe0) == 0xc0 && i + 1 < n && (buf[i + 1] & 0xc0) == 0x80) {
                cur.push_back(static_cast<char>(b));
                cur.push_back(static_cast<char>(buf[i + 1]));
                i += 2;
            } else if ((b & 0xf0) == 0xe0 && i + 2 < n && (buf[i + 1] & 0xc0) == 0x80 && (buf[i + 2] & 0xc0) == 0x80) {
                cur.push_back(static_cast<char>(b));
                cur.push_back(static_cast<char>(buf[i + 1]));
                cur.push_back(static_cast<char>(buf[i + 2]));
                i += 3;
            } else {
                flush_cur();
                ++i;
            }
        }
    }
    flush_cur();
    return docs;
}

std::vector<std::string> load_local_code_docs(const std::vector<std::string>& dirs, std::size_t max_bytes_out) {
    static const std::unordered_set<std::string> exts = {".cpp", ".h", ".hpp", ".js", ".ts", ".md", ".json"};
    std::vector<fs::path> files;
    for (const auto& d : dirs) {
        if (!fs::exists(d)) continue;
        for (const auto& e : fs::recursive_directory_iterator(d)) {
            if (!e.is_regular_file()) continue;
            const auto sz = e.file_size();
            if (sz < 512 || sz > 256 * 1024) continue;
            if (exts.count(e.path().extension().string())) files.push_back(e.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<std::string> docs;
    std::size_t total = 0;
    for (const auto& p : files) {
        if (total >= max_bytes_out) break;
        std::ifstream f(p);
        if (!f) continue;
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string s = ss.str();
        if (s.size() >= 400) {
            total += s.size();
            docs.push_back(std::move(s));
        }
    }
    return docs;
}

struct PromptItem { std::string sys, user; bool think; };

std::vector<PromptItem> on_policy_prompts() {
    const std::string sd = "You are a helpful, concise AI assistant.";
    const std::string sc = "You are an expert C++20, Vulkan, and JavaScript systems engineer.";
    const std::string sj = "Respond ONLY with valid compact JSON matching the user's request.";
    const std::string sm = "Solve step by step carefully and state the final numeric answer clearly.";
    return {
        {sd, "Explain speculative decoding and why rejection sampling preserves the exact target distribution.", false},
        {sd, "Compare RMSNorm and LayerNorm mathematically and explain why LLMs prefer RMSNorm.", false},
        {sd, "Describe how Gated DeltaNet combines linear recurrence with delta-rule state updates.", false},
        {sd, "How does FlashAttention avoid materializing the N x N attention matrix in HBM?", false},
        {sd, "Explain why LPDDR5X unified memory benefits Mixture-of-Experts language models.", false},
        {sd, "Summarize how Vulkan command buffers and timeline semaphores coordinate GPU compute.", false},
        {sd, "Explain how BPE tokenization handles UTF-8 bytes, whitespace, and special control tokens.", false},
        {sd, "What are the tradeoffs between Q4_K, Q8_0, and FP16 quantization for LLM weights?", false},
        {sc, "Write a lock-free single-producer single-consumer ring buffer in C++20 with acquire/release atomics.", false},
        {sc, "Implement a C++20 LRU cache class template with O(1) get and put.", false},
        {sc, "Write a JavaScript async work queue that limits concurrency to N tasks and preserves order.", false},
        {sc, "Implement top-p (nucleus) and min-p token sampling in C++20 over a float logits array.", false},
        {sc, "Write a C++20 thread pool with std::packaged_task futures and clean shutdown.", false},
        {sc, "Write a JavaScript recursive descent arithmetic expression evaluator with + - * / and parentheses.", false},
        {sc, "Implement radix sort for 32-bit unsigned integers in C++20.", false},
        {sc, "Write a C++20 constexpr CRC32 lookup table generator and checksum function.", false},
        {sj, "Return a JSON object describing a Vulkan compute pipeline with name, workgroupSize, bindings array, and pushConstantBytes.", false},
        {sj, "Return a JSON tool call object with tool, arguments (path, lineStart, lineEnd, pattern), and timeoutMs.", false},
        {sj, "Return a JSON array of 5 GPU benchmark records with model, contextLen, prefillTokPerSec, and decodeTokPerSec.", false},
        {sj, "Return a JSON schema for a desktop window manager config with theme, keybindings array, and workspaces.", false},
        {sj, "Return a JSON object representing a build DAG with 4 targets, dependencies, and compiler flags.", false},
        {sj, "Return a JSON manifest for a desktop app with id, name, version, permissions array, and window size.", false},
        {sm, "A train leaves A at 9:00 AM at 75 km/h. Another leaves B 420 km away at 10:00 AM at 95 km/h toward A. When and where do they meet?", true},
        {sm, "Compute the sum of all positive integers n <= 100 divisible by 3 or 5 but not 15.", true},
        {sm, "If a speculative drafter proposes K=4 tokens with per-token acceptance p=0.75, what is the expected number of accepted tokens?", true},
        {sm, "Find all real solutions to x^3 - 6x^2 + 11x - 6 = 0 and verify each root.", true},
        {sm, "A fair 6-sided die is rolled 3 times. What is the exact probability the sum is at least 15?", true},
        {sm, "Compute the determinant of [[2, 1, 3], [0, -1, 4], [5, 2, 1]] step by step.", true},
        {sc, "Debug why a lock-free ring buffer fails intermittently on ARM64 with memory_order_relaxed.", true},
        {sd, "Explain why B-trees are preferred over red-black trees for on-disk database indexes.", false},
        {sd, "List 6 practical tips for profiling GPU compute shaders on AMD RDNA architectures.", false},
        {sc, "Write a C++20 memory-mapped file RAII wrapper for POSIX mmap.", false},
        // Last 8 reserved strictly for held-out validation!
        {sd, "Explain how knowledge distillation transfers dark knowledge from a teacher to a student.", false},
        {sc, "Write a C++20 function that computes prefix sums over int32_t using std::exclusive_scan.", false},
        {sj, "Return a JSON object describing a neural layer with type, inputDim, outputDim, activation, and dtype.", false},
        {sm, "A GPU executes 25 TFLOP/s and has 256 GB/s bandwidth. What is its ridge-point arithmetic intensity?", true},
        {sd, "Compare depthwise 1D causal convolution with standard self-attention for local token mixing.", false},
        {sc, "Write a JavaScript debounce function supporting leading and trailing invocation.", false},
        {sj, "Return a JSON array of 4 color palette entries with hex, rgb array, and semantic role.", false},
        {sm, "Solve the recurrence T(n) = 2*T(n/2) + n for n = 2^k with T(1) = 1.", true},
    };
}

std::string render_chat(const std::string& sys, const std::string& user, bool think) {
    std::string s = "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
    if (!think) s += "<think>\n\n</think>\n\n";
    return s;
}

void slice_chunks(const std::vector<int32_t>& toks, int L, int stride,
                  std::vector<std::vector<int32_t>>& out, int max_add) {
    int added = 0;
    for (int i = 0; i + L <= static_cast<int>(toks.size()) && added < max_add; i += stride) {
        out.emplace_back(toks.begin() + i, toks.begin() + i + L);
        ++added;
    }
}

float eval_top1_vs_teacher(const bt::Tensor& x_pred, const bt::Tensor& x_teach, const bt::Tensor& w_head) {
    bt::Tensor zp, zt, ap, at;
    lin(w_head, x_pred, zp);
    lin(w_head, x_teach, zt);
    bt::argmax_rows(zp, ap);
    bt::argmax_rows(zt, at);
    const int n = x_pred.rows;
    std::vector<int32_t> hp(static_cast<std::size_t>(n)), ht(static_cast<std::size_t>(n));
    ap.copy_to_host_raw(hp.data(), hp.size() * 4);
    at.copy_to_host_raw(ht.data(), ht.size() * 4);
    int m = 0;
    for (int i = 0; i < n; ++i) if (hp[static_cast<std::size_t>(i)] == ht[static_cast<std::size_t>(i)]) ++m;
    return static_cast<float>(m) / static_cast<float>(std::max(1, n));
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


}  // namespace distill_mtp
