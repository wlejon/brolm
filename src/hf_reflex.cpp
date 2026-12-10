// Standalone sub-millisecond Qwen4-distilled runtime reflex micro-decoder.

#include "brolm/hf_reflex.h"

#include "brolm/detail/compute.h"
#include "brolm/detail/device.h"
#include "brolm/sampler.h"

#include "brotensor/json.h"
#include "brotensor/ops.h"
#include "brotensor/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace brolm::hf {

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("brolm::hf::reflex: " + msg); }

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

std::string read_text(const fs::path& p) {
    std::ifstream f(p);
    if (!f) fail("cannot open " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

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

bt::Tensor upload_f32_vec(const st::File& f, const std::string& name, int len, bt::Device dev) {
    const st::TensorView& v = f.get(name);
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

bt::Tensor upload_mat(const st::File& f, const std::string& name, int rows, int cols, bt::Device dev,
                      bt::Dtype dt, bool quant_q4k) {
    const st::TensorView& v = f.get(name);
    if (v.numel() != static_cast<int64_t>(rows) * cols) fail("tensor '" + name + "' wrong shape");
    bt::Tensor tmp;
    {
        bt::DeviceScope scope(dev);
        st::upload_as(v, rows, cols, dt, tmp);
    }
    if (quant_q4k && dev.is_gpu() && dt == bt::Dtype::FP16 && cols % 256 == 0) {
        bt::Tensor q;
        bt::quantize_gguf(tmp, bt::Dtype::Q4_K, q);
        return q;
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

void add_row_from_view(const st::TensorView* v, int row, int cols, float* dst, bool accumulate) {
    if (!v) {
        if (!accumulate) std::memset(dst, 0, static_cast<std::size_t>(cols) * sizeof(float));
        return;
    }
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
    if (v->dtype == st::Dtype::F32) {
        const float* s = reinterpret_cast<const float*>(v->data) + off;
        if (accumulate) for (int d = 0; d < cols; ++d) dst[d] += s[d];
        else std::memcpy(dst, s, static_cast<std::size_t>(cols) * 4);
    } else if (v->dtype == st::Dtype::F16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(v->data) + off;
        if (accumulate) for (int d = 0; d < cols; ++d) dst[d] += bt::fp16_bits_to_fp32(s[d]);
        else for (int d = 0; d < cols; ++d) dst[d] = bt::fp16_bits_to_fp32(s[d]);
    } else {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(v->data) + off;
        if (accumulate) for (int d = 0; d < cols; ++d) dst[d] += bt::bf16_bits_to_fp32(s[d]);
        else for (int d = 0; d < cols; ++d) dst[d] = bt::bf16_bits_to_fp32(s[d]);
    }
}

}  // namespace

ReflexConfig ReflexConfig::from_json(const std::string& json_text) {
    const auto root = bt::json::parse(json_text);
    auto gi = [&](const char* k, int def) {
        const auto* v = root.find(k);
        return (v && v->is_number()) ? static_cast<int>(v->as_number()) : def;
    };
    auto gf = [&](const char* k, float def) {
        const auto* v = root.find(k);
        return (v && v->is_number()) ? static_cast<float>(v->as_number()) : def;
    };
    auto gs = [&](const char* k, const std::string& def) {
        const auto* v = root.find(k);
        return (v && v->is_string()) ? v->as_string() : def;
    };
    ReflexConfig c;
    c.model_type = gs("model_type", c.model_type);
    c.hidden = gi("hidden", c.hidden);
    c.intermediate = gi("intermediate", c.intermediate);
    c.layers = gi("layers", c.layers);
    c.heads = gi("heads", c.heads);
    c.head_dim = gi("head_dim", c.heads > 0 ? c.hidden / c.heads : 64);
    c.ple_buckets = gi("ple_buckets", c.ple_buckets);
    c.shortlist_size = gi("shortlist_size", c.shortlist_size);
    c.vocab_size = gi("vocab_size", c.vocab_size);
    c.eos_token_id = gi("eos_token_id", c.eos_token_id);
    c.rope_theta = gf("rope_theta", c.rope_theta);
    c.rms_norm_eps = gf("rms_norm_eps", c.rms_norm_eps);
    return c;
}

std::string ReflexConfig::to_json() const {
    std::ostringstream ss;
    ss << "{\n"
       << "  \"model_type\": \"" << model_type << "\",\n"
       << "  \"hidden\": " << hidden << ",\n"
       << "  \"intermediate\": " << intermediate << ",\n"
       << "  \"layers\": " << layers << ",\n"
       << "  \"heads\": " << heads << ",\n"
       << "  \"head_dim\": " << head_dim << ",\n"
       << "  \"ple_buckets\": " << ple_buckets << ",\n"
       << "  \"shortlist_size\": " << shortlist_size << ",\n"
       << "  \"vocab_size\": " << vocab_size << ",\n"
       << "  \"eos_token_id\": " << eos_token_id << ",\n"
       << "  \"rope_theta\": " << rope_theta << ",\n"
       << "  \"rms_norm_eps\": " << rms_norm_eps << "\n"
       << "}\n";
    return ss.str();
}

std::unique_ptr<ReflexModel> ReflexModel::load(const std::string& dir) {
    bt::init();
    const fs::path p(dir);
    ReflexConfig cfg = ReflexConfig::from_json(read_text(p / "config.json"));
    if (cfg.heads * cfg.head_dim != cfg.hidden) fail("heads * head_dim != hidden");

    std::unique_ptr<ReflexModel> m(new ReflexModel());
    m->cfg_ = cfg;
    m->dev_ = bt::default_device();
    m->dt_ = brolm::compute_dtype();
    m->st_file_ = st::File::open((p / "model.safetensors").string());
    const st::File& sf = m->st_file_;

    const st::TensorView& slv = sf.get("shortlist_ids");
    if (slv.dtype != st::Dtype::I32 || slv.numel() != cfg.shortlist_size)
        fail("shortlist_ids must be I32 of length shortlist_size");
    m->shortlist_ids_.resize(static_cast<std::size_t>(cfg.shortlist_size));
    std::memcpy(m->shortlist_ids_.data(), slv.data, m->shortlist_ids_.size() * sizeof(int32_t));
    m->vocab_to_short_.assign(static_cast<std::size_t>(cfg.vocab_size), -1);
    for (int i = 0; i < cfg.shortlist_size; ++i) {
        const int32_t vid = m->shortlist_ids_[static_cast<std::size_t>(i)];
        if (vid < 0 || vid >= cfg.vocab_size) fail("shortlist_ids out of vocab range");
        m->vocab_to_short_[static_cast<std::size_t>(vid)] = i;
    }

    const int D = cfg.hidden, I = cfg.intermediate;
    m->tok_view_ = &sf.get("tok_embed.weight");
    if (m->tok_view_->numel() != static_cast<int64_t>(cfg.shortlist_size) * D)
        fail("tok_embed.weight shape mismatch");
    if (cfg.ple_buckets > 0) {
        m->ple_view_ = &sf.get("ple_table.weight");
        if (m->ple_view_->numel() != static_cast<int64_t>(cfg.ple_buckets) * D)
            fail("ple_table.weight shape mismatch");
    }

    m->layers_.resize(static_cast<std::size_t>(cfg.layers));
    for (int i = 0; i < cfg.layers; ++i) {
        const std::string pre = "layers." + std::to_string(i) + ".";
        ReflexLayerW& lw = m->layers_[static_cast<std::size_t>(i)];
        lw.ln1_g = upload_f32_vec(sf, pre + "ln1.weight", D, m->dev_);
        lw.w_qkv = upload_mat(sf, pre + "qkv.weight", 3 * D, D, m->dev_, m->dt_, true);
        lw.w_o = upload_mat(sf, pre + "o.weight", D, D, m->dev_, m->dt_, true);
        lw.ln2_g = upload_f32_vec(sf, pre + "ln2.weight", D, m->dev_);
        lw.w_gate_up = upload_mat(sf, pre + "gate_up.weight", 2 * I, D, m->dev_, m->dt_, true);
        lw.w_down = upload_mat(sf, pre + "down.weight", D, I, m->dev_, m->dt_, true);
    }
    m->final_g_ = upload_f32_vec(sf, "final_norm.weight", D, m->dev_);
    m->w_head_short_ = upload_mat(sf, "lm_head_short.weight", cfg.shortlist_size, D, m->dev_, m->dt_, true);

    const int half = cfg.head_dim / 2;
    m->inv_freq_.resize(static_cast<std::size_t>(half));
    for (int i = 0; i < half; ++i) {
        m->inv_freq_[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta), -2.0 * i / cfg.head_dim));
    }
    bt::sync_all();
    return m;
}

void ReflexModel::ensure_rope(int n) const {
    if (n <= rope_cap_) return;
    n = std::max(n, std::max(256, 2 * rope_cap_));
    const int half = cfg_.head_dim / 2;
    std::vector<float> c(static_cast<std::size_t>(n) * half), s(c.size());
    for (int p = 0; p < n; ++p) {
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv_freq_[static_cast<std::size_t>(i)];
            c[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
            s[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
        }
    }
    cos_all_ = bt::Tensor::from_host_on(dev_, c.data(), n, half);
    sin_all_ = bt::Tensor::from_host_on(dev_, s.data(), n, half);
    rope_cap_ = n;
}

void ReflexModel::gather_embed_f32(int32_t prev1, int32_t cur, float* dst_d) const {
    const int D = cfg_.hidden;
    const int32_t sidx = (cur >= 0 && cur < cfg_.vocab_size) ? vocab_to_short_[static_cast<std::size_t>(cur)] : -1;
    if (sidx >= 0) {
        add_row_from_view(tok_view_, sidx, D, dst_d, false);
    } else {
        std::memset(dst_d, 0, static_cast<std::size_t>(D) * sizeof(float));
    }
    if (ple_view_ && cfg_.ple_buckets >= 2) {
        const auto [b1, b2] = reflex_ple_hash(prev1, cur, cfg_.ple_buckets);
        add_row_from_view(ple_view_, b1, D, dst_d, true);
        add_row_from_view(ple_view_, b2, D, dst_d, true);
    }
}

void ReflexModel::reset(ReflexState& s, int max_seq) const {
    const int D = cfg_.hidden;
    const bool realloc = (s.max_seq < max_seq || static_cast<int>(s.K.size()) != cfg_.layers);
    if (realloc) {
        s = ReflexState{};
        s.max_seq = max_seq;
        s.K.resize(static_cast<std::size_t>(cfg_.layers));
        s.V.resize(static_cast<std::size_t>(cfg_.layers));
        for (int i = 0; i < cfg_.layers; ++i) {
            s.K[static_cast<std::size_t>(i)] = bt::Tensor::zeros_on(dev_, max_seq, D, dt_);
            s.V[static_cast<std::size_t>(i)] = bt::Tensor::zeros_on(dev_, max_seq, D, dt_);
        }
        s.stage_f = bt::Tensor::zeros_on(dev_, 1, D, dt_);
        s.stage_i = bt::Tensor::zeros_on(dev_, 2, 1, bt::Dtype::INT32);
        s.cos_t = bt::Tensor::zeros_on(dev_, 1, cfg_.head_dim / 2, bt::Dtype::FP32);
        s.sin_t = bt::Tensor::zeros_on(dev_, 1, cfg_.head_dim / 2, bt::Dtype::FP32);
        s.argmax_d = bt::Tensor::zeros_on(dev_, 1, 1, bt::Dtype::INT32);
        s.host_f32.resize(static_cast<std::size_t>(D));
    }
    s.len = 0;
    s.ctx_prev1 = cfg_.eos_token_id;
}

void ReflexModel::prefill(ReflexState& s, const int32_t* ids, int L, bool greedy_argmax,
                          int32_t& out_short_idx, std::vector<float>* out_logits_short) const {
    if (L <= 0) return;
    if (s.len + L > s.max_seq) fail("prefill exceeds ReflexState max_seq");
    ensure_rope(s.len + L);

    const int D = cfg_.hidden, nh = cfg_.heads, hd = cfg_.head_dim;
    std::vector<float> emb_h(static_cast<std::size_t>(L) * D);
    for (int t = 0; t < L; ++t) {
        gather_embed_f32(s.ctx_prev1, ids[t], emb_h.data() + static_cast<std::size_t>(t) * D);
        s.ctx_prev1 = ids[t];
    }
    bt::Tensor u_in = bt::Tensor::empty_on(dev_, L, D, dt_);
    pack_host_f32_to_dt(emb_h.data(), L * D, dt_, u_in, s.host_f16);

    const bt::Tensor cos_c = row_view(cos_all_, s.len, L);
    const bt::Tensor sin_c = row_view(sin_all_, s.len, L);

    brolm::detail::resize_like(s.p_q, L, D, dt_, dev_);
    brolm::detail::resize_like(s.p_k, L, D, dt_, dev_);
    brolm::detail::resize_like(s.p_v, L, D, dt_, dev_);

    for (int i = 0; i < cfg_.layers; ++i) {
        const ReflexLayerW& lw = layers_[static_cast<std::size_t>(i)];
        bt::rms_norm_forward(u_in, lw.ln1_g, cfg_.rms_norm_eps, s.p_x);
        lin(lw.w_qkv, s.p_x, s.p_qkv);
        bt::copy_d2d_strided(s.p_qkv, 0, 3 * D, s.p_q, 0, D, D, L);
        bt::copy_d2d_strided(s.p_qkv, D, 3 * D, s.p_k, 0, D, D, L);
        bt::copy_d2d_strided(s.p_qkv, 2 * D, 3 * D, s.p_v, 0, D, D, L);
        bt::rope_apply(s.p_q, cos_c, sin_c, hd, nh, s.p_q);
        bt::rope_apply(s.p_k, cos_c, sin_c, hd, nh, s.p_k);
        bt::kv_cache_append(s.p_k, s.p_v, s.len, s.K[static_cast<std::size_t>(i)], s.V[static_cast<std::size_t>(i)]);
        bt::flash_attention_decode(s.p_q, s.K[static_cast<std::size_t>(i)], s.V[static_cast<std::size_t>(i)],
                                   s.len + L, nh, nh, s.p_attn);
        lin(lw.w_o, s.p_attn, s.p_proj);
        bt::fused_residual_rmsnorm(u_in, s.p_proj, lw.ln2_g, cfg_.rms_norm_eps, s.p_x);
        lin(lw.w_gate_up, s.p_x, s.p_mlp);
        bt::swiglu_forward(s.p_mlp, s.p_x);
        lin(lw.w_down, s.p_x, s.p_proj);
        bt::add_inplace(u_in, s.p_proj);
    }
    s.len += L;

    bt::Tensor last_u = row_view(u_in, L - 1, 1);
    bt::rms_norm_forward(last_u, final_g_, cfg_.rms_norm_eps, s.p_x);
    bt::Tensor logits;
    lin(w_head_short_, s.p_x, logits);
    if (greedy_argmax) {
        bt::argmax_rows(logits, s.argmax_d);
        s.argmax_d.copy_to_host_raw(&out_short_idx, sizeof(int32_t));
    }
    if (out_logits_short) {
        std::vector<uint8_t> raw(logits.bytes());
        logits.copy_to_host_raw(raw.data(), raw.size());
        unpack_row_to_f32(raw.data(), logits.dtype, cfg_.shortlist_size, *out_logits_short);
        if (!greedy_argmax) {
            int best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < cfg_.shortlist_size; ++i) {
                if ((*out_logits_short)[static_cast<std::size_t>(i)] > bv) {
                    bv = (*out_logits_short)[static_cast<std::size_t>(i)];
                    best = i;
                }
            }
            out_short_idx = best;
        }
    }
}

void ReflexModel::step(ReflexState& s, int32_t tok_id, bool greedy_argmax,
                       int32_t& out_short_idx, std::vector<float>* out_logits_short) const {
    if (s.len >= s.max_seq) fail("step exceeds ReflexState max_seq");
    const int pos = s.len;
    const int D = cfg_.hidden, nh = cfg_.heads, hd = cfg_.head_dim, half = hd / 2;
    ensure_rope(pos + 1);

    gather_embed_f32(s.ctx_prev1, tok_id, s.host_f32.data());
    s.ctx_prev1 = tok_id;
    pack_host_f32_to_dt(s.host_f32.data(), D, dt_, s.stage_f, s.host_f16);
    const int32_t iv[2] = {pos, pos + 1};
    s.stage_i.copy_from_host_raw(iv, sizeof(iv));
    bt::copy_d2d(cos_all_, static_cast<std::size_t>(pos) * half, s.cos_t, 0, half);
    bt::copy_d2d(sin_all_, static_cast<std::size_t>(pos) * half, s.sin_t, 0, half);

    const bt::Tensor idx_pos = row_view(s.stage_i, 0, 1);
    const bt::Tensor d_len = row_view(s.stage_i, 1, 1);

    auto body = [&]() {
        bt::Tensor u = s.stage_f;
        for (int i = 0; i < cfg_.layers; ++i) {
            const ReflexLayerW& lw = layers_[static_cast<std::size_t>(i)];
            bt::rms_norm_forward(u, lw.ln1_g, cfg_.rms_norm_eps, s.x);
            lin(lw.w_qkv, s.x, s.qkv);
            bt::Tensor q = flat_view(s.qkv, 0, 1, D);
            bt::Tensor k = flat_view(s.qkv, D, 1, D);
            bt::Tensor v = flat_view(s.qkv, 2 * D, 1, D);
            bt::rope_apply(q, s.cos_t, s.sin_t, hd, nh, q);
            bt::rope_apply(k, s.cos_t, s.sin_t, hd, nh, k);
            bt::scatter_rows(k, idx_pos, s.K[static_cast<std::size_t>(i)]);
            bt::scatter_rows(v, idx_pos, s.V[static_cast<std::size_t>(i)]);
            bt::flash_attention_decode_len(q, s.K[static_cast<std::size_t>(i)], s.V[static_cast<std::size_t>(i)],
                                           static_cast<const int32_t*>(d_len.data), nh, nh, s.attn);
            lin(lw.w_o, s.attn, s.proj);
            bt::fused_residual_rmsnorm(u, s.proj, lw.ln2_g, cfg_.rms_norm_eps, s.x);
            lin(lw.w_gate_up, s.x, s.mlp);
            bt::swiglu_forward(s.mlp, s.x);
            lin(lw.w_down, s.x, s.proj);
            bt::add_inplace(u, s.proj);
        }
        bt::rms_norm_forward(u, final_g_, cfg_.rms_norm_eps, s.x);
        lin(w_head_short_, s.x, s.logits_short);
        bt::argmax_rows(s.logits_short, s.argmax_d);
    };

    const bool can_cap = bt::graph_capture_available(dev_);
    if (!can_cap) {
        body();
    } else if (!s.captured) {
        body();
        bt::sync_all();
        bt::CudaGraphCapture cap(dev_);
        body();
        s.graph = cap.finish();
        s.captured = true;
    } else {
        s.graph.launch();
    }
    s.len = pos + 1;

    if (greedy_argmax) {
        s.argmax_d.copy_to_host_raw(&out_short_idx, sizeof(int32_t));
    }
    if (out_logits_short) {
        std::vector<uint8_t> raw(s.logits_short.bytes());
        s.logits_short.copy_to_host_raw(raw.data(), raw.size());
        unpack_row_to_f32(raw.data(), s.logits_short.dtype, cfg_.shortlist_size, *out_logits_short);
        if (!greedy_argmax) {
            int best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < cfg_.shortlist_size; ++i) {
                if ((*out_logits_short)[static_cast<std::size_t>(i)] > bv) {
                    bv = (*out_logits_short)[static_cast<std::size_t>(i)];
                    best = i;
                }
            }
            out_short_idx = best;
        }
    }
}

std::vector<int32_t> ReflexModel::generate(
    const std::vector<int32_t>& prompt_ids,
    int eos_id,
    const brolm::detail::GenerateOptions& opts,
    const std::vector<std::string>* shortlist_pieces,
    const std::function<std::string(int32_t)>& decode_fn,
    brolm::detail::TokenCallback callback,
    const std::atomic<bool>* cancel) const {
    brolm::detail::ModelGateGuard<ReflexModel> gate(const_cast<ReflexModel&>(*this), 0);
    std::vector<int32_t> out;
    if (prompt_ids.empty() || opts.max_new_tokens <= 0) return out;

    const int V_short = cfg_.shortlist_size;
    const bool stop = opts.stop_on_eos && eos_id >= 0;
    const int short_eos = (stop && eos_id >= 0 && eos_id < cfg_.vocab_size)
                              ? vocab_to_short_[static_cast<std::size_t>(eos_id)]
                              : -1;
    const bool has_grammar = opts.grammar != nullptr;
    const auto& sp = opts.sampling;
    const bool greedy = (sp.temperature <= 0.0f || sp.top_k == 1);
    const bool fast_greedy = greedy && !has_grammar;
    auto effective_cb = callback ? callback : opts.on_token;

    std::mt19937_64 rng(sp.seed);
    Grammar g_state;
    std::vector<std::string> owned_sl_pieces;
    const std::vector<std::string>* sl_pieces = shortlist_pieces;
    if (has_grammar) {
        g_state = opts.grammar->clone();
        if (!sl_pieces) {
            owned_sl_pieces.resize(static_cast<std::size_t>(V_short));
            for (int i = 0; i < V_short; ++i) {
                owned_sl_pieces[static_cast<std::size_t>(i)] = decode_fn ? decode_fn(shortlist_ids_[static_cast<std::size_t>(i)]) : std::string();
            }
            sl_pieces = &owned_sl_pieces;
        }
    }

    ReflexState rs;
    reset(rs, static_cast<int>(prompt_ids.size()) + opts.max_new_tokens + 4);
    std::vector<float> logits_s;
    double margin_sum = 0.0;
    double margin_min = std::numeric_limits<double>::infinity();
    int margin_cnt = 0;

    auto pick_token = [&](int32_t arg_sidx) -> int32_t {
        if (fast_greedy) return shortlist_ids_[static_cast<std::size_t>(arg_sidx)];
        if (has_grammar) {
            g_state.mask_logits(logits_s.data(), V_short, *sl_pieces, short_eos);
            if (!brolm::detail::any_allowed(logits_s.data(), V_short)) return -1;
        }
        float b1 = -std::numeric_limits<float>::infinity();
        float b2 = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V_short; ++i) {
            const float v = logits_s[static_cast<std::size_t>(i)];
            if (v > b1) { b2 = b1; b1 = v; }
            else if (v > b2) { b2 = v; }
        }
        if (std::isfinite(b1) && b2 > -1e20f) {
            const double m = static_cast<double>(b1 - b2);
            margin_sum += m;
            if (m < margin_min) margin_min = m;
            ++margin_cnt;
        }
        const int sidx = sample_token(logits_s.data(), V_short, sp, rng);
        return shortlist_ids_[static_cast<std::size_t>(sidx)];
    };

    int32_t sidx = 0;
    prefill(rs, prompt_ids.data(), static_cast<int>(prompt_ids.size()), fast_greedy,
            sidx, fast_greedy ? nullptr : &logits_s);
    for (int t = 0; t < opts.max_new_tokens; ++t) {
        if (cancel && cancel->load(std::memory_order_acquire)) break;
        const int32_t tok = pick_token(sidx);
        if (tok < 0 || (stop && tok == eos_id)) break;
        const std::string text = (has_grammar || effective_cb)
                                     ? (sl_pieces ? (*sl_pieces)[static_cast<std::size_t>(vocab_to_short_[static_cast<std::size_t>(tok)])]
                                                  : (decode_fn ? decode_fn(tok) : std::string()))
                                     : std::string();
        if (has_grammar) g_state.accept(text);
        out.push_back(tok);
        if (effective_cb && !effective_cb(tok, text)) break;
        if (t + 1 >= opts.max_new_tokens) break;
        step(rs, tok, fast_greedy, sidx, fast_greedy ? nullptr : &logits_s);
    }
    last_mean_margin_ = margin_cnt > 0 ? (margin_sum / static_cast<double>(margin_cnt)) : 0.0;
    last_min_margin_ = margin_cnt > 0 ? margin_min : 0.0;
    return out;
}

double ReflexModel::bench_step_ms(int steps) const {
    ReflexState s;
    reset(s, steps + 16);
    int32_t idx = 0;
    step(s, shortlist_ids_[0], true, idx, nullptr);
    step(s, shortlist_ids_[1 % cfg_.shortlist_size], true, idx, nullptr);
    bt::sync_all();
    const auto t0 = clk::now();
    for (int i = 0; i < steps; ++i) {
        step(s, shortlist_ids_[static_cast<std::size_t>((i + 2) % cfg_.shortlist_size)], true, idx, nullptr);
    }
    bt::sync_all();
    return ms_since(t0) / static_cast<double>(steps);
}

}  // namespace brolm::hf
