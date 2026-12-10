// brolm::hf self-speculative EAGLE-PLE micro-drafter + lossless verification.

#include "brolm/hf_draft.h"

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

// Internal hooks implemented in src/hf_draft_mtp.cpp for model_type == "brolm_qwen4_mtp_draft".
std::shared_ptr<MtpDraftWeights> mtp_load_weights(const DraftConfig& cfg,
                                                  const brotensor::safetensors::File& sf,
                                                  brotensor::Device dev,
                                                  brotensor::Dtype dt);
void mtp_reset_state(const DraftConfig& cfg, const MtpDraftWeights& w, DraftState& s, int max_seq);
void mtp_advance(const DraftConfig& cfg, const MtpDraftWeights& w, DraftState& s, const Model& teacher,
                 const brotensor::Tensor& h_prev, const int32_t* tok_ids, int L);
void mtp_step_draft(const DraftConfig& cfg, const MtpDraftWeights& w, const brotensor::Tensor& w_head_short,
                    DraftState& s, const Model& teacher, const brotensor::Tensor* h_override,
                    int32_t tok_id, bool greedy_argmax, int32_t& out_short_idx,
                    std::vector<float>* out_logits_short);
double mtp_bench_step_ms(const DraftConfig& cfg, const MtpDraftWeights& w, const brotensor::Tensor& w_head_short,
                         const Model& teacher, int steps);

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("brolm::hf::draft: " + msg); }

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

bt::Tensor upload_mat(const st::File& f, const std::string& name, int rows, int cols, bt::Device dev, bt::Dtype dt) {
    const st::TensorView& v = f.get(name);
    if (v.numel() != static_cast<int64_t>(rows) * cols) fail("tensor '" + name + "' wrong shape");
    bt::Tensor out;
    bt::DeviceScope scope(dev);
    st::upload_as(v, rows, cols, dt, out);
    return out;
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

void unpack_row_to_f32(const uint8_t* raw, bt::Dtype dt, int row, int cols, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(cols));
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
    if (dt == bt::Dtype::FP32) {
        std::memcpy(out.data(), raw + off * 4, static_cast<std::size_t>(cols) * 4);
    } else if (dt == bt::Dtype::FP16) {
        const auto* s = reinterpret_cast<const uint16_t*>(raw) + off;
        for (int i = 0; i < cols; ++i) out[static_cast<std::size_t>(i)] = bt::fp16_bits_to_fp32(s[i]);
    } else {
        const auto* s = reinterpret_cast<const uint16_t*>(raw) + off;
        for (int i = 0; i < cols; ++i) out[static_cast<std::size_t>(i)] = bt::bf16_bits_to_fp32(s[i]);
    }
}

void download_raw_rows(const bt::Tensor& t, std::vector<uint8_t>& raw) {
    raw.resize(t.bytes());
    t.copy_to_host_raw(raw.data(), raw.size());
}

}  // namespace

DraftConfig DraftConfig::from_json(const std::string& json_text) {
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
    DraftConfig c;
    c.model_type = gs("model_type", c.model_type);
    c.teacher_hidden = gi("teacher_hidden", c.teacher_hidden);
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
    c.num_streams = gi("num_streams", c.num_streams);
    c.hc_lowrank = gi("hc_lowrank", c.hc_lowrank);
    c.n_q = gi("n_q", c.n_q);
    c.n_kv = gi("n_kv", c.n_kv);
    c.rotary_dim = gi("rotary_dim", c.rotary_dim);
    c.shared_inter = gi("shared_inter", c.shared_inter);
    c.distilled_inter = gi("distilled_inter", c.distilled_inter);
    c.step2_rank = gi("step2_rank", c.step2_rank);
    return c;
}

std::string DraftConfig::to_json() const {
    std::ostringstream ss;
    ss << "{\n"
       << "  \"model_type\": \"" << model_type << "\",\n"
       << "  \"teacher_hidden\": " << teacher_hidden << ",\n"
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
       << "  \"rms_norm_eps\": " << rms_norm_eps << ",\n"
       << "  \"num_streams\": " << num_streams << ",\n"
       << "  \"hc_lowrank\": " << hc_lowrank << ",\n"
       << "  \"n_q\": " << n_q << ",\n"
       << "  \"n_kv\": " << n_kv << ",\n"
       << "  \"rotary_dim\": " << rotary_dim << ",\n"
       << "  \"shared_inter\": " << shared_inter << ",\n"
       << "  \"distilled_inter\": " << distilled_inter << ",\n"
       << "  \"step2_rank\": " << step2_rank << "\n"
       << "}\n";
    return ss.str();
}

std::unique_ptr<DraftModel> DraftModel::load(const std::string& dir, const Model& teacher) {
    const fs::path p(dir);
    DraftConfig cfg = DraftConfig::from_json(read_text(p / "config.json"));
    if (cfg.teacher_hidden != teacher.arch().hidden) {
        fail("draft teacher_hidden (" + std::to_string(cfg.teacher_hidden) + ") != teacher hidden (" +
             std::to_string(teacher.arch().hidden) + ")");
    }
    if (cfg.vocab_size != teacher.arch().vocab_size) {
        fail("draft vocab_size (" + std::to_string(cfg.vocab_size) + ") != teacher vocab_size (" +
             std::to_string(teacher.arch().vocab_size) + ")");
    }
    const bool is_mtp = (cfg.model_type == "brolm_qwen4_mtp_draft");
    if (!is_mtp && cfg.heads * cfg.head_dim != cfg.hidden) fail("draft heads * head_dim != hidden");

    std::unique_ptr<DraftModel> m(new DraftModel());
    m->cfg_ = cfg;
    m->dev_ = teacher.device();
    m->dt_ = teacher.compute_dtype();
    m->st_file_ = st::File::open((p / "model.safetensors").string());
    const st::File& sf = m->st_file_;

    const st::TensorView& sv_ids = sf.get("shortlist_ids");
    if (sv_ids.dtype != st::Dtype::I32 || sv_ids.numel() != cfg.shortlist_size) {
        fail("shortlist_ids must be I32 of length shortlist_size");
    }
    m->shortlist_ids_.resize(static_cast<std::size_t>(cfg.shortlist_size));
    std::memcpy(m->shortlist_ids_.data(), sv_ids.data, m->shortlist_ids_.size() * 4);
    m->vocab_to_short_.assign(static_cast<std::size_t>(cfg.vocab_size), -1);
    for (int i = 0; i < cfg.shortlist_size; ++i) {
        const int32_t id = m->shortlist_ids_[static_cast<std::size_t>(i)];
        if (id < 0 || id >= cfg.vocab_size) fail("shortlist_id out of range");
        m->vocab_to_short_[static_cast<std::size_t>(id)] = i;
    }

    const int H = cfg.teacher_hidden;
    const bt::Dtype head_dt = (m->dev_.is_gpu() && H % 256 == 0 && m->dt_ == bt::Dtype::FP16) ? bt::Dtype::Q4_K : m->dt_;
    teacher.slice_lm_head(m->shortlist_ids_.data(), cfg.shortlist_size, head_dt, m->w_head_short_);

    if (is_mtp) {
        m->mtp_ = mtp_load_weights(cfg, sf, m->dev_, m->dt_);
        return m;
    }

    if (cfg.ple_buckets > 0) {
        m->ple_view_ = &sf.get("ple_table.weight");
        if (m->ple_view_->numel() != static_cast<int64_t>(cfg.ple_buckets) * cfg.hidden) {
            fail("ple_table.weight wrong shape");
        }
    }

    const int D = cfg.hidden, I = cfg.intermediate;
    m->g_h_ = upload_f32_vec(sf, "g_h", H, m->dev_);
    m->g_e_ = upload_f32_vec(sf, "g_e", H, m->dev_);
    m->w_he_ = upload_mat(sf, "w_he.weight", D, 2 * H, m->dev_, m->dt_);
    m->layers_.resize(static_cast<std::size_t>(cfg.layers));
    for (int l = 0; l < cfg.layers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        DraftLayerW& lw = m->layers_[static_cast<std::size_t>(l)];
        lw.ln1_g = upload_f32_vec(sf, pre + "ln1_g", D, m->dev_);
        lw.w_qkv = upload_mat(sf, pre + "w_qkv.weight", 3 * D, D, m->dev_, m->dt_);
        lw.w_o = upload_mat(sf, pre + "w_o.weight", D, D, m->dev_, m->dt_);
        lw.ln2_g = upload_f32_vec(sf, pre + "ln2_g", D, m->dev_);
        lw.w_gate_up = upload_mat(sf, pre + "w_gate_up.weight", 2 * I, D, m->dev_, m->dt_);
        lw.w_down = upload_mat(sf, pre + "w_down.weight", D, I, m->dev_, m->dt_);
    }
    m->final_g_ = upload_f32_vec(sf, "final_g", D, m->dev_);
    m->w_out_ = upload_mat(sf, "w_out.weight", H, D, m->dev_, m->dt_);

    m->inv_freq_.resize(static_cast<std::size_t>(cfg.head_dim / 2));
    for (int i = 0; i < cfg.head_dim / 2; ++i) {
        m->inv_freq_[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta), -2.0 * i / cfg.head_dim));
    }
    return m;
}

void DraftModel::ensure_rope(int n) const {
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

void DraftModel::gather_ple_f32(int32_t prev2, int32_t prev1, int32_t cur, float* dst_d) const {
    const int D = cfg_.hidden;
    if (!ple_view_ || cfg_.ple_buckets < 2) {
        std::memset(dst_d, 0, static_cast<std::size_t>(D) * 4);
        return;
    }
    const auto [b0, b1] = ple_hash_pair(prev2, prev1, cur, cfg_.ple_buckets);
    auto add_row = [&](int32_t row, bool first) {
        const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(D);
        if (ple_view_->dtype == st::Dtype::F32) {
            const float* src = reinterpret_cast<const float*>(ple_view_->data) + off;
            if (first) std::memcpy(dst_d, src, static_cast<std::size_t>(D) * 4);
            else for (int d = 0; d < D; ++d) dst_d[d] += src[d];
        } else if (ple_view_->dtype == st::Dtype::F16) {
            const auto* src = reinterpret_cast<const uint16_t*>(ple_view_->data) + off;
            if (first) for (int d = 0; d < D; ++d) dst_d[d] = bt::fp16_bits_to_fp32(src[d]);
            else for (int d = 0; d < D; ++d) dst_d[d] += bt::fp16_bits_to_fp32(src[d]);
        } else {
            const auto* src = reinterpret_cast<const uint16_t*>(ple_view_->data) + off;
            if (first) for (int d = 0; d < D; ++d) dst_d[d] = bt::bf16_bits_to_fp32(src[d]);
            else for (int d = 0; d < D; ++d) dst_d[d] += bt::bf16_bits_to_fp32(src[d]);
        }
    };
    add_row(b0, true);
    add_row(b1, false);
}

void DraftModel::reset(DraftState& s, int max_seq) const {
    if (mtp_) {
        mtp_reset_state(cfg_, *mtp_, s, max_seq);
        return;
    }
    const int H = cfg_.teacher_hidden, D = cfg_.hidden, hd = cfg_.head_dim;
    const bool realloc = s.max_seq < max_seq || static_cast<int>(s.K.size()) != cfg_.layers;
    s.len = 0;
    s.ctx_prev2 = cfg_.eos_token_id;
    s.ctx_prev1 = cfg_.eos_token_id;
    if (!realloc) return;
    s.max_seq = max_seq;
    s.captured = false;
    s.graph = bt::CudaGraph{};
    s.K.resize(static_cast<std::size_t>(cfg_.layers));
    s.V.resize(static_cast<std::size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
        s.K[static_cast<std::size_t>(l)] = bt::Tensor::zeros_on(dev_, max_seq, D, dt_);
        s.V[static_cast<std::size_t>(l)] = bt::Tensor::zeros_on(dev_, max_seq, D, dt_);
    }
    s.h_cur = bt::Tensor::zeros_on(dev_, 1, H, dt_);
    s.stage_f = bt::Tensor::zeros_on(dev_, 1, H + D, dt_);
    s.stage_i = bt::Tensor::zeros_on(dev_, 2, 1, bt::Dtype::INT32);
    s.cos_t = bt::Tensor::zeros_on(dev_, 1, hd / 2, bt::Dtype::FP32);
    s.sin_t = bt::Tensor::zeros_on(dev_, 1, hd / 2, bt::Dtype::FP32);
    s.he_buf = bt::Tensor::zeros_on(dev_, 1, 2 * H, dt_);
    s.argmax_d = bt::Tensor::zeros_on(dev_, 1, 1, bt::Dtype::INT32);
    s.host_f32.resize(static_cast<std::size_t>(H + D));
    ensure_rope(max_seq);
}

void DraftModel::truncate(DraftState& s, int new_len, int32_t prev2, int32_t prev1) const {
    s.len = new_len;
    s.ctx_prev2 = prev2;
    s.ctx_prev1 = prev1;
}

void DraftModel::advance(DraftState& s, const Model& teacher, const bt::Tensor& h_prev,
                         const int32_t* tok_ids, int L) const {
    if (L <= 0) return;
    if (mtp_) {
        mtp_advance(cfg_, *mtp_, s, teacher, h_prev, tok_ids, L);
        return;
    }
    const int H = cfg_.teacher_hidden, D = cfg_.hidden, hd = cfg_.head_dim, heads = cfg_.heads;
    if (s.len + L > s.max_seq) fail("DraftState KV cache overflow");
    ensure_rope(s.len + L);

    bt::Tensor e_cur;
    teacher.lookup_token_embeds(tok_ids, L, dt_, e_cur);

    // Gather PLE rows on host for L tokens
    std::vector<float> ple_f(static_cast<std::size_t>(L) * D);
    int32_t p2 = s.ctx_prev2, p1 = s.ctx_prev1;
    for (int t = 0; t < L; ++t) {
        gather_ple_f32(p2, p1, tok_ids[t], ple_f.data() + static_cast<std::size_t>(t) * D);
        p2 = p1;
        p1 = tok_ids[t];
    }
    brolm::detail::resize_like(s.p_ple, L, D, dt_, dev_);
    pack_host_f32_to_dt(ple_f.data(), L * D, dt_, s.p_ple, s.host_f16);

    bt::Tensor h_in;
    if (h_prev.dtype == dt_) h_in = h_prev;
    else bt::cast(h_prev, h_in, dt_);

    bt::rms_norm_forward(h_in, g_h_, cfg_.rms_norm_eps, s.p_hn);
    bt::rms_norm_forward(e_cur, g_e_, cfg_.rms_norm_eps, s.p_en);
    brolm::detail::resize_like(s.p_he, L, 2 * H, dt_, dev_);
    if (L == 1) {
        bt::copy_d2d(s.p_hn, 0, s.p_he, 0, H);
        bt::copy_d2d(s.p_en, 0, s.p_he, H, H);
    } else {
        bt::copy_d2d_strided(s.p_hn, 0, H, s.p_he, 0, 2 * H, H, L);
        bt::copy_d2d_strided(s.p_en, 0, H, s.p_he, H, 2 * H, H, L);
    }
    lin(w_he_, s.p_he, s.p_u);
    bt::add_inplace(s.p_u, s.p_ple);

    const bt::Tensor cos_c = row_view(cos_all_, s.len, L);
    const bt::Tensor sin_c = row_view(sin_all_, s.len, L);
    for (int l = 0; l < cfg_.layers; ++l) {
        const DraftLayerW& lw = layers_[static_cast<std::size_t>(l)];
        bt::rms_norm_forward(s.p_u, lw.ln1_g, cfg_.rms_norm_eps, s.p_x);
        lin(lw.w_qkv, s.p_x, s.p_qkv);
        bt::Tensor qv, kv, vv;
        if (L == 1) {
            qv = flat_view(s.p_qkv, 0, 1, D);
            kv = flat_view(s.p_qkv, D, 1, D);
            vv = flat_view(s.p_qkv, 2 * D, 1, D);
        } else {
            brolm::detail::resize_like(s.p_q, L, D, dt_, dev_);
            brolm::detail::resize_like(s.p_k, L, D, dt_, dev_);
            brolm::detail::resize_like(s.p_v, L, D, dt_, dev_);
            bt::copy_d2d_strided(s.p_qkv, 0, 3 * D, s.p_q, 0, D, D, L);
            bt::copy_d2d_strided(s.p_qkv, D, 3 * D, s.p_k, 0, D, D, L);
            bt::copy_d2d_strided(s.p_qkv, 2 * D, 3 * D, s.p_v, 0, D, D, L);
            qv = flat_view(s.p_q, 0, L, D);
            kv = flat_view(s.p_k, 0, L, D);
            vv = flat_view(s.p_v, 0, L, D);
        }
        bt::rope_apply(qv, cos_c, sin_c, hd, heads, qv);
        bt::rope_apply(kv, cos_c, sin_c, hd, heads, kv);
        bt::kv_cache_append(kv, vv, s.len, s.K[static_cast<std::size_t>(l)], s.V[static_cast<std::size_t>(l)]);
        bt::flash_attention_decode(qv, s.K[static_cast<std::size_t>(l)], s.V[static_cast<std::size_t>(l)],
                                   s.len + L, heads, heads, s.p_attn);
        lin(lw.w_o, s.p_attn, s.p_proj);
        bt::add_inplace(s.p_u, s.p_proj);

        bt::rms_norm_forward(s.p_u, lw.ln2_g, cfg_.rms_norm_eps, s.p_x);
        bt::linear_forward_batched_ex(lw.w_gate_up, nullptr, s.p_x, 0, bt::kLinearEpiSwiglu, nullptr, s.p_mlp);
        lin(lw.w_down, s.p_mlp, s.p_proj);
        bt::add_inplace(s.p_u, s.p_proj);
    }
    s.len += L;
    s.ctx_prev2 = p2;
    s.ctx_prev1 = p1;
}

void DraftModel::step_draft(DraftState& s, const Model& teacher, const bt::Tensor* h_override,
                            int32_t tok_id, bool greedy_argmax, int32_t& out_short_idx,
                            std::vector<float>* out_logits_short) const {
    if (mtp_) {
        mtp_step_draft(cfg_, *mtp_, w_head_short_, s, teacher, h_override, tok_id, greedy_argmax,
                       out_short_idx, out_logits_short);
        return;
    }
    const int H = cfg_.teacher_hidden, D = cfg_.hidden, hd = cfg_.head_dim, heads = cfg_.heads;
    const int pos = s.len;
    if (pos >= s.max_seq) fail("DraftState KV cache overflow");
    ensure_rope(pos + 1);

    if (h_override) {
        if (h_override->dtype == dt_) {
            bt::copy_d2d(*h_override, 0, s.h_cur, 0, H);
        } else {
            bt::Tensor tmp;
            bt::cast(*h_override, tmp, dt_);
            bt::copy_d2d(tmp, 0, s.h_cur, 0, H);
        }
    }

    // Stage [embed(tok_id) | ple_sum] into s.stage_f
    s.host_f32.resize(static_cast<std::size_t>(H + D));
    const bool host_emb = teacher.copy_token_embeds_f32(&tok_id, 1, s.host_f32.data());
    gather_ple_f32(s.ctx_prev2, s.ctx_prev1, tok_id, s.host_f32.data() + H);
    if (host_emb) {
        pack_host_f32_to_dt(s.host_f32.data(), H + D, dt_, s.stage_f, s.host_f16);
    } else {
        bt::Tensor e_dev;
        teacher.lookup_token_embeds(&tok_id, 1, dt_, e_dev);
        bt::copy_d2d(e_dev, 0, s.stage_f, 0, H);
        bt::Tensor ple_v = flat_view(s.stage_f, H, 1, D);
        pack_host_f32_to_dt(s.host_f32.data() + H, D, dt_, ple_v, s.host_f16);
    }

    const int32_t si[2] = {pos, pos + 1};
    s.stage_i.copy_from_host_raw(si, sizeof(si));
    const int half = hd / 2;
    bt::copy_d2d(cos_all_, pos * half, s.cos_t, 0, half);
    bt::copy_d2d(sin_all_, pos * half, s.sin_t, 0, half);

    const bool use_graph = bt::graph_capture_available(dev_);
    auto body = [&] {
        bt::Tensor e_v = flat_view(s.stage_f, 0, 1, H);
        bt::Tensor ple_v = flat_view(s.stage_f, H, 1, D);
        bt::Tensor hn_v = flat_view(s.he_buf, 0, 1, H);
        bt::Tensor en_v = flat_view(s.he_buf, H, 1, H);
        bt::rms_norm_forward(s.h_cur, g_h_, cfg_.rms_norm_eps, hn_v);
        bt::rms_norm_forward(e_v, g_e_, cfg_.rms_norm_eps, en_v);
        lin(w_he_, s.he_buf, s.u);
        bt::add_inplace(s.u, ple_v);

        const bt::Tensor row_id = flat_view(s.stage_i, 0, 1, 1);
        const int32_t* d_len = static_cast<const int32_t*>(s.stage_i.data) + 1;
        for (int l = 0; l < cfg_.layers; ++l) {
            const DraftLayerW& lw = layers_[static_cast<std::size_t>(l)];
            bt::rms_norm_forward(s.u, lw.ln1_g, cfg_.rms_norm_eps, s.x);
            lin(lw.w_qkv, s.x, s.qkv);
            bt::Tensor qv = flat_view(s.qkv, 0, 1, D);
            bt::Tensor kv = flat_view(s.qkv, D, 1, D);
            bt::Tensor vv = flat_view(s.qkv, 2 * D, 1, D);
            bt::rope_apply(qv, s.cos_t, s.sin_t, hd, heads, qv);
            bt::rope_apply(kv, s.cos_t, s.sin_t, hd, heads, kv);
            bt::scatter_rows(kv, row_id, s.K[static_cast<std::size_t>(l)]);
            bt::scatter_rows(vv, row_id, s.V[static_cast<std::size_t>(l)]);
            bt::flash_attention_decode_len(qv, s.K[static_cast<std::size_t>(l)], s.V[static_cast<std::size_t>(l)],
                                           d_len, heads, heads, s.attn);
            lin(lw.w_o, s.attn, s.proj);
            bt::add_inplace(s.u, s.proj);

            bt::rms_norm_forward(s.u, lw.ln2_g, cfg_.rms_norm_eps, s.x);
            bt::linear_forward_batched_ex(lw.w_gate_up, nullptr, s.x, 0, bt::kLinearEpiSwiglu, nullptr, s.mlp);
            lin(lw.w_down, s.mlp, s.proj);
            bt::add_inplace(s.u, s.proj);
        }
        bt::rms_norm_forward(s.u, final_g_, cfg_.rms_norm_eps, s.x);
        lin(w_out_, s.x, s.h_cur);
        lin(w_head_short_, s.h_cur, s.logits_short);
        bt::argmax_rows(s.logits_short, s.argmax_d);
    };

    if (!use_graph) {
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

    s.len += 1;
    s.ctx_prev2 = s.ctx_prev1;
    s.ctx_prev1 = tok_id;

    if (greedy_argmax) {
        int32_t idx = 0;
        s.argmax_d.copy_to_host_raw(&idx, sizeof(idx));
        out_short_idx = idx;
    }
    if (out_logits_short) {
        std::vector<uint8_t> raw;
        download_raw_rows(s.logits_short, raw);
        unpack_row_to_f32(raw.data(), s.logits_short.dtype, 0, cfg_.shortlist_size, *out_logits_short);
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

double DraftModel::bench_step_ms(const Model& teacher, int steps) const {
    if (mtp_) {
        return mtp_bench_step_ms(cfg_, *mtp_, w_head_short_, teacher, steps);
    }
    DraftState s;
    reset(s, steps + 16);
    bt::Tensor h0 = bt::Tensor::zeros_on(dev_, 1, cfg_.teacher_hidden, dt_);
    int32_t idx = 0;
    // Warmup + graph capture
    step_draft(s, teacher, &h0, 10, true, idx, nullptr);
    step_draft(s, teacher, nullptr, 11, true, idx, nullptr);
    bt::sync_all();
    const auto t0 = clk::now();
    for (int i = 0; i < steps; ++i) {
        step_draft(s, teacher, nullptr, (12 + i) % cfg_.vocab_size, true, idx, nullptr);
    }
    bt::sync_all();
    return ms_since(t0) / static_cast<double>(steps);
}

std::vector<int32_t> generate_speculative(
    Model& model,
    const std::vector<int32_t>& prompt_ids,
    int eos_id,
    const brolm::detail::GenerateOptions& opts,
    const std::function<std::string(int32_t)>& decode_fn,
    brolm::detail::TokenCallback callback,
    const std::atomic<bool>* cancel,
    int draft_k_override,
    SpecStats* stats_out,
    const std::vector<std::string>* vocab_tokens) {
    brolm::detail::ModelGateGuard<Model> gateGuard(model, 0);
    std::vector<int32_t> generated;
    SpecStats stats;
    auto finish = [&]() {
        model.set_last_spec_stats(stats);
        if (stats_out) *stats_out = stats;
        return generated;
    };

    if (prompt_ids.empty() || opts.max_new_tokens <= 0) return finish();

    const DraftModel* dm = model.draft_model();
    const int eff_k = draft_k_override >= 0 ? draft_k_override : model.draft_k();
    const int vocab = model.config().vocab_size;
    const bool stop = opts.stop_on_eos && eos_id >= 0;
    const int grammar_eos = stop ? eos_id : -1;
    const bool has_grammar = opts.grammar != nullptr;
    const auto& sp = opts.sampling;
    const bool greedy = (sp.temperature <= 0.0f || sp.top_k == 1);
    const bool has_penalties = (sp.repetition_penalty != 1.0f || sp.frequency_penalty != 0.0f ||
                                sp.presence_penalty != 0.0f || sp.dry_multiplier > 0.0f);

    std::mt19937_64 rng(sp.seed);
    std::vector<int32_t> context = prompt_ids;
    Grammar grammar_state;
    if (has_grammar) grammar_state = opts.grammar->clone();

    auto get_token_str = [&](int32_t id) -> std::string {
        return decode_fn ? decode_fn(id) : std::string();
    };
    std::vector<std::string> owned_vocab;
    const std::vector<std::string>* vocab_ptr = vocab_tokens;
    if (has_grammar && !vocab_ptr) {
        owned_vocab.resize(static_cast<std::size_t>(vocab));
        for (int i = 0; i < vocab; ++i) {
            owned_vocab[static_cast<std::size_t>(i)] = get_token_str(static_cast<int32_t>(i));
        }
        vocab_ptr = &owned_vocab;
    }
    auto mask_row = [&](Grammar& g, std::vector<float>& row) -> bool {
        g.mask_logits(row.data(), vocab, *vocab_ptr, grammar_eos);
        return brolm::detail::any_allowed(row.data(), vocab);
    };

    auto effective_cb = callback ? callback : opts.on_token;
    const int max_k = (dm && eff_k > 0) ? std::min(eff_k, 8) : 0;
    const int max_seq = static_cast<int>(prompt_ids.size()) + opts.max_new_tokens + max_k + 2;
    model.allocate_cache(max_seq);

    // 1. Prompt prefill (with hidden states when drafting is active)
    bt::Tensor logits, hidden_prompt;
    model.forward_last(prompt_ids.data(), static_cast<int>(prompt_ids.size()), logits,
                       max_k > 0 ? &hidden_prompt : nullptr);
    if (cancel && cancel->load(std::memory_order_acquire)) return finish();

    std::vector<float> row = brolm::detail::last_row_fp32(logits);
    if (has_grammar && !mask_row(grammar_state, row)) return finish();
    int next = sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size()));
    if (stop && next == eos_id) return finish();

    std::string next_text = get_token_str(static_cast<int32_t>(next));
    if (has_grammar) grammar_state.accept(next_text);
    generated.push_back(static_cast<int32_t>(next));
    context.push_back(static_cast<int32_t>(next));
    if (effective_cb && !effective_cb(static_cast<int32_t>(next), next_text)) return finish();
    if (static_cast<int>(generated.size()) >= opts.max_new_tokens) return finish();

    // Non-speculative fallback when draft is disabled
    if (max_k <= 0) {
        while (static_cast<int>(generated.size()) < opts.max_new_tokens) {
            if (cancel && cancel->load(std::memory_order_acquire)) break;
            int32_t cur = generated.back();
            model.forward_last(&cur, 1, logits);
            row = brolm::detail::last_row_fp32(logits);
            if (has_grammar && !mask_row(grammar_state, row)) break;
            next = sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size()));
            if (stop && next == eos_id) break;
            next_text = get_token_str(static_cast<int32_t>(next));
            if (has_grammar) grammar_state.accept(next_text);
            generated.push_back(static_cast<int32_t>(next));
            context.push_back(static_cast<int32_t>(next));
            if (effective_cb && !effective_cb(static_cast<int32_t>(next), next_text)) break;
        }
        return finish();
    }

    // 2. Initialize & prefill DraftState on prompt transitions
    DraftState ds;
    dm->reset(ds, max_seq);
    const int Lp = static_cast<int>(prompt_ids.size());
    ds.ctx_prev2 = dm->config().eos_token_id;
    ds.ctx_prev1 = prompt_ids[0];
    if (Lp >= 2) {
        dm->advance(ds, model, row_view(hidden_prompt, 0, Lp - 1), prompt_ids.data() + 1, Lp - 1);
    }

    bt::Tensor h_frontier = row_view(hidden_prompt, Lp - 1, 1).clone();
    int32_t tok_frontier = static_cast<int32_t>(next);

    const auto& sl_ids = dm->shortlist_ids();
    const int V_short = dm->config().shortlist_size;
    std::vector<float> draft_logits_short;
    std::vector<float> full_draft_logits;
    if (has_grammar || has_penalties) full_draft_logits.resize(static_cast<std::size_t>(vocab));

    // Pre-allocated vectors for speculative cycle
    std::vector<int32_t> draft_toks;
    std::vector<std::vector<float>> draft_q_short;  // only used when !greedy
    std::vector<int32_t> verify_batch;
    std::vector<uint8_t> raw_logits;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    Grammar draft_grammar;
    if (has_grammar) draft_grammar = grammar_state.clone();

    // 3. Speculative decode loop
    while (static_cast<int>(generated.size()) < opts.max_new_tokens) {
        if (cancel && cancel->load(std::memory_order_acquire)) break;
        const int rem = opts.max_new_tokens - static_cast<int>(generated.size());
        const int K = std::min(max_k, rem - 1);

        if (K <= 0) {
            // Only 1 token left: single target forward
            model.forward_last(&tok_frontier, 1, logits);
            row = brolm::detail::last_row_fp32(logits);
            if (has_grammar && !mask_row(grammar_state, row)) break;
            next = sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size()));
            if (stop && next == eos_id) break;
            next_text = get_token_str(static_cast<int32_t>(next));
            if (has_grammar) grammar_state.accept(next_text);
            generated.push_back(static_cast<int32_t>(next));
            context.push_back(static_cast<int32_t>(next));
            if (effective_cb) effective_cb(static_cast<int32_t>(next), next_text);
            break;
        }

        // Step A: Draft K tokens with DraftModel
        const auto td0 = clk::now();
        const int base_len = model.cache_len();  // target_len before feeding tok_frontier
        draft_toks.clear();
        draft_q_short.clear();

        if (has_grammar) draft_grammar.sync_state_from(grammar_state);
        std::vector<int32_t> draft_ctx;
        if (has_penalties) draft_ctx = context;

        int32_t cur_tok = tok_frontier;
        int32_t post_step1_prev2 = ds.ctx_prev1;
        int32_t post_step1_prev1 = tok_frontier;

        for (int j = 0; j < K; ++j) {
            int32_t short_idx = 0;
            const bool fast_greedy = greedy && !has_grammar && !has_penalties;
            dm->step_draft(ds, model, j == 0 ? &h_frontier : nullptr, cur_tok, fast_greedy, short_idx,
                           fast_greedy ? nullptr : &draft_logits_short);
            if (j == 0) {
                post_step1_prev2 = ds.ctx_prev2;
                post_step1_prev1 = ds.ctx_prev1;
            }
            int32_t d_tok = sl_ids[static_cast<std::size_t>(short_idx)];
            if (!fast_greedy) {
                if (!greedy && !has_grammar && !has_penalties) {
                    std::vector<float> q_sl = compute_sampling_probs(draft_logits_short.data(), V_short, sp);
                    double r = u01(rng), acc = 0.0;
                    d_tok = sl_ids[0];
                    for (int i = 0; i < V_short; ++i) {
                        acc += q_sl[static_cast<std::size_t>(i)];
                        if (r < acc) { d_tok = sl_ids[static_cast<std::size_t>(i)]; break; }
                    }
                    draft_q_short.push_back(std::move(q_sl));
                } else {
                    std::fill(full_draft_logits.begin(), full_draft_logits.end(),
                              -std::numeric_limits<float>::infinity());
                    for (int i = 0; i < V_short; ++i) {
                        full_draft_logits[static_cast<std::size_t>(sl_ids[static_cast<std::size_t>(i)])] =
                            draft_logits_short[static_cast<std::size_t>(i)];
                    }
                    if (has_grammar && !mask_row(draft_grammar, full_draft_logits)) {
                        break;  // no allowed shortlist continuation; verify what we have
                    }
                    if (greedy) {
                        d_tok = sample_token(full_draft_logits.data(), vocab, sp, rng,
                                             has_penalties ? draft_ctx.data() : nullptr,
                                             has_penalties ? static_cast<int>(draft_ctx.size()) : 0);
                    } else {
                        std::vector<float> q_full = compute_sampling_probs(
                            full_draft_logits.data(), vocab, sp,
                            has_penalties ? draft_ctx.data() : nullptr,
                            has_penalties ? static_cast<int>(draft_ctx.size()) : 0);
                        // Sample d_tok from q_full over shortlist
                        double r = u01(rng), acc = 0.0;
                        d_tok = sl_ids[0];
                        for (int i = 0; i < V_short; ++i) {
                            const int32_t vid = sl_ids[static_cast<std::size_t>(i)];
                            acc += q_full[static_cast<std::size_t>(vid)];
                            if (r < acc) { d_tok = vid; break; }
                        }
                        std::vector<float> q_sl(static_cast<std::size_t>(V_short));
                        for (int i = 0; i < V_short; ++i) {
                            q_sl[static_cast<std::size_t>(i)] = q_full[static_cast<std::size_t>(sl_ids[static_cast<std::size_t>(i)])];
                        }
                        draft_q_short.push_back(std::move(q_sl));
                    }
                    if (has_grammar) {
                        if (stop && d_tok == eos_id) {
                            draft_toks.push_back(d_tok);
                            break;
                        }
                        draft_grammar.accept(get_token_str(d_tok));
                    }
                    if (has_penalties) draft_ctx.push_back(d_tok);
                }
            }
            draft_toks.push_back(d_tok);
            cur_tok = d_tok;
            if (stop && d_tok == eos_id) break;
        }
        const int K_act = static_cast<int>(draft_toks.size());
        stats.drafted += K_act;
        stats.draft_ms += ms_since(td0);

        // Step B: Single target verification forward on [tok_frontier, d_1, ..., d_{K_act}]
        const auto tv0 = clk::now();
        verify_batch.clear();
        verify_batch.push_back(tok_frontier);
        verify_batch.insert(verify_batch.end(), draft_toks.begin(), draft_toks.end());
        const int M = static_cast<int>(verify_batch.size());

        bt::Tensor logits_M, hidden_M;
        model.forward(verify_batch.data(), M, logits_M, &hidden_M);
        download_raw_rows(logits_M, raw_logits);
        stats.verify_steps += 1;
        stats.verify_ms += ms_since(tv0);

        // Step C: Exact lossless verification of positions 0 .. K_act - 1 (+ bonus position K_act)
        int accepted = 0;
        bool stopped = false;
        int32_t next_frontier_tok = -1;

        for (int j = 0; j < K_act; ++j) {
            unpack_row_to_f32(raw_logits.data(), logits_M.dtype, j, vocab, row);
            if (has_grammar && !mask_row(grammar_state, row)) {
                stopped = true;
                break;
            }
            const int32_t d_tok = draft_toks[static_cast<std::size_t>(j)];
            int32_t chosen = -1;
            bool match = false;

            if (greedy) {
                chosen = static_cast<int32_t>(
                    sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size())));
                match = (chosen == d_tok);
            } else {
                const std::vector<float> p = compute_sampling_probs(
                    row.data(), vocab, sp, context.data(), static_cast<int>(context.size()));
                const auto& q_sl = draft_q_short[static_cast<std::size_t>(j)];
                const int32_t s_idx = dm->vocab_to_short()[static_cast<std::size_t>(d_tok)];
                const float qd = s_idx >= 0 ? q_sl[static_cast<std::size_t>(s_idx)] : 0.0f;
                const float pd = p[static_cast<std::size_t>(d_tok)];
                if (qd > 0.0f && u01(rng) < std::min(1.0, static_cast<double>(pd) / static_cast<double>(qd))) {
                    chosen = d_tok;
                    match = true;
                } else {
                    // Sample exact residual distribution normalize(max(0, p - q))
                    std::vector<float> resid = p;
                    for (int i = 0; i < V_short; ++i) {
                        const std::size_t vid = static_cast<std::size_t>(sl_ids[static_cast<std::size_t>(i)]);
                        resid[vid] = std::max(0.0f, resid[vid] - q_sl[static_cast<std::size_t>(i)]);
                    }
                    double rsum = 0.0;
                    for (float v : resid) rsum += v;
                    if (rsum > 1e-12) {
                        double r = u01(rng) * rsum, acc = 0.0;
                        chosen = 0;
                        for (int i = 0; i < vocab; ++i) {
                            acc += resid[static_cast<std::size_t>(i)];
                            if (r < acc) { chosen = i; break; }
                        }
                    } else {
                        chosen = static_cast<int32_t>(
                            sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size())));
                    }
                    match = false;
                }
            }

            if (stop && chosen == eos_id) {
                stopped = true;
                break;
            }
            const std::string ctext = get_token_str(chosen);
            if (has_grammar) grammar_state.accept(ctext);
            generated.push_back(chosen);
            context.push_back(chosen);
            if (effective_cb && !effective_cb(chosen, ctext)) {
                stopped = true;
                break;
            }
            if (static_cast<int>(generated.size()) >= opts.max_new_tokens) {
                stopped = true;
                break;
            }
            if (match) {
                ++accepted;
                stats.accepted += 1;
            } else {
                next_frontier_tok = chosen;
                break;
            }
        }

        if (stopped) break;

        if (accepted == K_act) {
            // All K_act draft tokens accepted -> sample bonus token from logits_M[K_act]
            unpack_row_to_f32(raw_logits.data(), logits_M.dtype, K_act, vocab, row);
            if (has_grammar && !mask_row(grammar_state, row)) break;
            const int32_t bonus = static_cast<int32_t>(
                sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size())));
            if (stop && bonus == eos_id) break;
            const std::string btext = get_token_str(bonus);
            if (has_grammar) grammar_state.accept(btext);
            generated.push_back(bonus);
            context.push_back(bonus);
            if (effective_cb && !effective_cb(bonus, btext)) break;
            if (static_cast<int>(generated.size()) >= opts.max_new_tokens) break;
            next_frontier_tok = bonus;
        }

        // Step D: Roll target back to base_len + accepted + 1 and sync DraftState on TRUE teacher hidden states!
        model.truncate_cache(base_len + accepted + 1);
        // DraftState already ran step 1 (h_frontier, tok_frontier) cleanly up to length `base_len`.
        dm->truncate(ds, base_len, post_step1_prev2, post_step1_prev1);
        if (accepted > 0) {
            dm->advance(ds, model, row_view(hidden_M, 0, accepted), draft_toks.data(), accepted);
        }
        h_frontier = row_view(hidden_M, accepted, 1).clone();
        tok_frontier = next_frontier_tok;
    }

    return finish();
}

std::vector<int32_t> generate_speculative_dispatch(
    Model& model,
    const std::vector<int32_t>& prompt_ids,
    int eos_id,
    const brolm::detail::GenerateOptions& opts,
    const std::function<std::string(int32_t)>& decode_fn,
    brolm::detail::TokenCallback callback) {
    return generate_speculative(model, prompt_ids, eos_id, opts, decode_fn, std::move(callback));
}

}  // namespace brolm::hf
