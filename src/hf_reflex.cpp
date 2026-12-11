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
#include <string_view>
#include <unordered_map>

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

void read_view_f32_checked(const st::TensorView& v, int expected_len, float* dst) {
    if (v.numel() != expected_len) fail("tensor '" + v.name + "' wrong length");
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(dst, v.data, static_cast<std::size_t>(expected_len) * 4);
    } else if (v.dtype == st::Dtype::F16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (int i = 0; i < expected_len; ++i) dst[i] = bt::fp16_bits_to_fp32(s[i]);
    } else if (v.dtype == st::Dtype::BF16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (int i = 0; i < expected_len; ++i) dst[i] = bt::bf16_bits_to_fp32(s[i]);
    } else {
        fail("tensor '" + v.name + "' unsupported dtype");
    }
}

bt::Tensor upload_f32_vec(const st::TensorView& v, int len, bt::Device dev) {
    std::vector<float> h(static_cast<std::size_t>(len));
    read_view_f32_checked(v, len, h.data());
    return bt::Tensor::from_host_on(dev, h.data(), len, 1);
}

bt::Tensor upload_mat(const st::TensorView& v, int rows, int cols, bt::Device dev,
                      bt::Dtype dt, bool quant_q4k) {
    if (v.numel() != static_cast<int64_t>(rows) * cols) fail("tensor '" + v.name + "' wrong shape");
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

ReflexModel::~ReflexModel() {
    tok_view_ = nullptr;
    ple_view_ = nullptr;
    st_file_ = st::File{};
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
    m->init_from_views([&](std::string_view name) { return sf.find(name); }, false);
    return m;
}

std::unique_ptr<ReflexModel> ReflexModel::from_entries(
    const ReflexConfig& cfg,
    const std::vector<st::WriteEntry>& entries) {
    bt::init();
    if (cfg.heads * cfg.head_dim != cfg.hidden) fail("heads * head_dim != hidden");

    std::unordered_map<std::string_view, st::TensorView> views;
    views.reserve(entries.size());
    for (const auto& e : entries) {
        st::TensorView tv;
        tv.name = e.name;
        tv.dtype = e.dtype;
        tv.shape = e.shape;
        tv.data = static_cast<const uint8_t*>(e.host_data);
        tv.nbytes = e.bytes;
        views.emplace(e.name, std::move(tv));
    }

    std::unique_ptr<ReflexModel> m(new ReflexModel());
    m->cfg_ = cfg;
    m->dev_ = bt::default_device();
    m->dt_ = brolm::compute_dtype();
    m->init_from_views(
        [&](std::string_view name) -> const st::TensorView* {
            auto it = views.find(name);
            return it != views.end() ? &it->second : nullptr;
        },
        true);
    return m;
}

void ReflexModel::init_from_views(
    const std::function<const st::TensorView*(std::string_view)>& find_view,
    bool copy_host_embeds) {
    auto req = [&](std::string_view name) -> const st::TensorView& {
        const st::TensorView* v = find_view(name);
        if (!v) fail("missing tensor '" + std::string(name) + "'");
        return *v;
    };

    const st::TensorView& slv = req("shortlist_ids");
    if (slv.dtype != st::Dtype::I32 || slv.numel() != cfg_.shortlist_size)
        fail("shortlist_ids must be I32 of length shortlist_size");
    shortlist_ids_.resize(static_cast<std::size_t>(cfg_.shortlist_size));
    std::memcpy(shortlist_ids_.data(), slv.data, shortlist_ids_.size() * sizeof(int32_t));
    vocab_to_short_.assign(static_cast<std::size_t>(cfg_.vocab_size), -1);
    for (int i = 0; i < cfg_.shortlist_size; ++i) {
        const int32_t vid = shortlist_ids_[static_cast<std::size_t>(i)];
        if (vid < 0 || vid >= cfg_.vocab_size) fail("shortlist_ids out of vocab range");
        vocab_to_short_[static_cast<std::size_t>(vid)] = i;
    }

    const int D = cfg_.hidden, I = cfg_.intermediate;
    const st::TensorView& tv = req("tok_embed.weight");
    if (tv.numel() != static_cast<int64_t>(cfg_.shortlist_size) * D)
        fail("tok_embed.weight shape mismatch");
    if (copy_host_embeds) {
        owned_tok_bytes_.assign(tv.data, tv.data + tv.nbytes);
        owned_tok_view_ = tv;
        owned_tok_view_.data = owned_tok_bytes_.data();
        tok_view_ = &owned_tok_view_;
    } else {
        tok_view_ = &tv;
    }
    if (cfg_.ple_buckets > 0) {
        const st::TensorView& pv = req("ple_table.weight");
        if (pv.numel() != static_cast<int64_t>(cfg_.ple_buckets) * D)
            fail("ple_table.weight shape mismatch");
        if (copy_host_embeds) {
            owned_ple_bytes_.assign(pv.data, pv.data + pv.nbytes);
            owned_ple_view_ = pv;
            owned_ple_view_.data = owned_ple_bytes_.data();
            ple_view_ = &owned_ple_view_;
        } else {
            ple_view_ = &pv;
        }
    }

    layers_.resize(static_cast<std::size_t>(cfg_.layers));
    for (int i = 0; i < cfg_.layers; ++i) {
        const std::string pre = "layers." + std::to_string(i) + ".";
        ReflexLayerW& lw = layers_[static_cast<std::size_t>(i)];
        lw.ln1_g = upload_f32_vec(req(pre + "ln1.weight"), D, dev_);
        lw.w_qkv = upload_mat(req(pre + "qkv.weight"), 3 * D, D, dev_, dt_, true);
        lw.w_o = upload_mat(req(pre + "o.weight"), D, D, dev_, dt_, true);
        lw.ln2_g = upload_f32_vec(req(pre + "ln2.weight"), D, dev_);
        lw.w_gate_up = upload_mat(req(pre + "gate_up.weight"), 2 * I, D, dev_, dt_, true);
        lw.w_down = upload_mat(req(pre + "down.weight"), D, I, dev_, dt_, true);
    }
    final_g_ = upload_f32_vec(req("final_norm.weight"), D, dev_);
    w_head_short_ = upload_mat(req("lm_head_short.weight"), cfg_.shortlist_size, D, dev_, dt_, true);

    if (const st::TensorView* cwq = find_view("copy_wq")) {
        if (cwq->shape.size() != 2 || cwq->shape[1] != D) fail("copy_wq shape mismatch");
        const int Dc = static_cast<int>(cwq->shape[0]);
        has_copy_head_ = true;
        copy_dim_ = Dc;
        const st::TensorView& v_wk = req("copy_wk");
        const st::TensorView& v_wkp = req("copy_wk_prev");
        const st::TensorView& v_wg = req("copy_wg");
        const st::TensorView* v_ws = find_view("copy_ws");
        copy_wk_ = upload_mat(v_wk, Dc, D, dev_, dt_, false);
        copy_wk_prev_ = upload_mat(v_wkp, Dc, D, dev_, dt_, false);
        if (const st::TensorView* v_wkn = find_view("copy_wk_next")) {
            has_copy_next_ = true;
            copy_wk_next_ = upload_mat(*v_wkn, Dc, D, dev_, dt_, false);
        }
        if (v_wg.numel() != D) fail("copy_wg shape mismatch");
        has_copy_strip_ = (v_ws != nullptr);
        if (v_ws && v_ws->numel() != D) fail("copy_ws shape mismatch");
        copy_proj_rows_ = 3 * Dc + 1 + (has_copy_strip_ ? 1 : 0);

        // Stack [copy_wk; copy_wk_prev; copy_wq; copy_wg; (copy_ws)] into ONE fused matrix
        // so single-token decode runs inside a single captured CudaGraph/VulkanGraph!
        std::vector<float> wall_h(static_cast<std::size_t>(copy_proj_rows_) * D);
        auto copy_view_rows = [&](const st::TensorView& src, int rows, int dst_row0) {
            for (int r = 0; r < rows; ++r) {
                add_row_from_view(&src, r, D, wall_h.data() + static_cast<std::size_t>(dst_row0 + r) * D, false);
            }
        };
        copy_view_rows(v_wk, Dc, 0);
        copy_view_rows(v_wkp, Dc, Dc);
        copy_view_rows(*cwq, Dc, 2 * Dc);
        copy_view_rows(v_wg, 1, 3 * Dc);
        if (v_ws) copy_view_rows(*v_ws, 1, 3 * Dc + 1);
        copy_wall_ = bt::Tensor::empty_on(dev_, copy_proj_rows_, D, dt_);
        std::vector<uint16_t> tmp16;
        pack_host_f32_to_dt(wall_h.data(), copy_proj_rows_ * D, dt_, copy_wall_, tmp16);

        if (const st::TensorView* cbg = find_view("copy_bg")) read_view_f32_checked(*cbg, 1, &copy_bg_);
        copy_alt_short_.assign(static_cast<std::size_t>(cfg_.shortlist_size), -1);
        if (const st::TensorView* calt = find_view("copy_alt_short")) {
            if (calt->dtype == st::Dtype::I32 && calt->numel() == cfg_.shortlist_size) {
                std::memcpy(copy_alt_short_.data(), calt->data, copy_alt_short_.size() * sizeof(int32_t));
            }
        }
        if (has_copy_strip_) {
            if (const st::TensorView* cbs = find_view("copy_bs")) read_view_f32_checked(*cbs, 1, &copy_bs_);
        }
        if (const st::TensorView* cind = find_view("copy_ind")) {
            float ind2[2] = {0.0f, 0.0f};
            read_view_f32_checked(*cind, 2, ind2);
            copy_ind_a1_ = ind2[0];
            copy_ind_a2_ = ind2[1];
        }
        copy_wrg_.assign(static_cast<std::size_t>(Dc), 0.0f);
        if (const st::TensorView* cwrg = find_view("copy_wrg")) read_view_f32_checked(*cwrg, Dc, copy_wrg_.data());
        if (const st::TensorView* cwa = find_view("copy_walign")) read_view_f32_checked(*cwa, 1, &copy_walign_);
    }

    const int half = cfg_.head_dim / 2;
    inv_freq_.resize(static_cast<std::size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq_[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta), -2.0 * i / cfg_.head_dim));
    }
    bt::sync_all();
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
    const int D = cfg_.hidden, I = cfg_.intermediate;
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
        s.x = bt::Tensor::zeros_on(dev_, 1, D, dt_);
        s.qkv = bt::Tensor::zeros_on(dev_, 1, 3 * D, dt_);
        s.attn = bt::Tensor::zeros_on(dev_, 1, D, dt_);
        s.proj = bt::Tensor::zeros_on(dev_, 1, D, dt_);
        s.mlp = bt::Tensor::zeros_on(dev_, 1, 2 * I, dt_);
        s.mlp_act = bt::Tensor::zeros_on(dev_, 1, I, dt_);
        s.logits_short = bt::Tensor::zeros_on(dev_, 1, cfg_.shortlist_size, dt_);
        s.argmax_d = bt::Tensor::zeros_on(dev_, 1, 1, bt::Dtype::INT32);
        if (has_copy_head_) {
            s.copy_proj = bt::Tensor::zeros_on(dev_, 1, copy_proj_rows_, dt_);
        }
        s.host_f32.resize(static_cast<std::size_t>(D));
    }
    s.len = 0;
    s.ctx_prev1 = cfg_.eos_token_id;
    s.ctx_vocab_ids.clear();
    s.ctx_vocab_ids.reserve(static_cast<std::size_t>(max_seq));
    s.ctx_short_ids.clear();
    s.ctx_k_copy_base.clear();
    s.ctx_k_copy.clear();
    s.ctx_kc_prev_all.clear();
    s.dyn_vocab_ids.clear();
    s.dyn_alt_ext.clear();
    s.dyn_pieces.clear();
    s.short_alt_override.clear();
    if (has_copy_head_) {
        s.ctx_short_ids.reserve(static_cast<std::size_t>(max_seq));
        s.ctx_k_copy.reserve(static_cast<std::size_t>(max_seq) * static_cast<std::size_t>(copy_dim_));
        if (has_copy_next_) {
            s.ctx_k_copy_base.reserve(static_cast<std::size_t>(max_seq) * static_cast<std::size_t>(copy_dim_));
        }
        s.ctx_kc_prev_all.reserve(static_cast<std::size_t>(max_seq) * static_cast<std::size_t>(copy_dim_));
        s.ctx_kc_prev.assign(static_cast<std::size_t>(copy_dim_), 0.0f);
    }
}

void ReflexModel::rewind(ReflexState& s, int new_len) const {
    const int n = std::clamp(new_len, 0, s.len);
    s.len = n;
    s.ctx_vocab_ids.resize(static_cast<std::size_t>(n));
    s.ctx_prev1 = (n > 0) ? s.ctx_vocab_ids[static_cast<std::size_t>(n - 1)] : cfg_.eos_token_id;
    if (has_copy_head_) {
        const int Dc = copy_dim_;
        s.ctx_short_ids.resize(static_cast<std::size_t>(n));
        s.ctx_k_copy.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(Dc));
        if (has_copy_next_) {
            s.ctx_k_copy_base.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(Dc));
            if (n > 0) {
                // Remove any stale lookahead on boundary position n-1 before a new suffix is prefilled.
                const std::size_t off = static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(Dc);
                std::memcpy(s.ctx_k_copy.data() + off, s.ctx_k_copy_base.data() + off,
                            static_cast<std::size_t>(Dc) * sizeof(float));
            }
        }
        s.ctx_kc_prev_all.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(Dc));
        if (n > 0) {
            std::memcpy(s.ctx_kc_prev.data(),
                        s.ctx_kc_prev_all.data() + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(Dc),
                        static_cast<std::size_t>(Dc) * sizeof(float));
        } else {
            s.ctx_kc_prev.assign(static_cast<std::size_t>(Dc), 0.0f);
        }
    }
}

void ReflexModel::set_cache_slots(int n) const {
    cache_slot_limit_ = std::clamp(n, 1, kMaxCacheSlots);
    if (static_cast<int>(cache_pool_.size()) > cache_slot_limit_) {
        std::sort(cache_pool_.begin(), cache_pool_.end(),
                  [](const CacheSlot& a, const CacheSlot& b) { return a.lru_tick > b.lru_tick; });
        cache_pool_.resize(static_cast<std::size_t>(cache_slot_limit_));
    }
}

void ReflexModel::reset_cache() const {
    for (auto& slot : cache_pool_) {
        rewind(slot.state, 0);
        slot.state.dyn_vocab_ids.clear();
        slot.state.dyn_alt_ext.clear();
        slot.state.dyn_pieces.clear();
        slot.state.short_alt_override.clear();
        slot.lru_tick = 0;
    }
    last_prefix_hit_ = 0;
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
    const int old_len = s.len;
    s.len += L;
    for (int t = 0; t < L; ++t) s.ctx_vocab_ids.push_back(ids[t]);

    if (has_copy_head_) {
        bt::Tensor all_x_norm, kc_cur_t, kc_prev_t, last_proj_t, logits;
        bt::rms_norm_forward(u_in, final_g_, cfg_.rms_norm_eps, all_x_norm);
        bt::Tensor last_x_norm = row_view(all_x_norm, L - 1, 1);
        lin(w_head_short_, last_x_norm, logits);
        lin(copy_wk_, all_x_norm, kc_cur_t);
        lin(copy_wk_prev_, all_x_norm, kc_prev_t);
        lin(copy_wall_, last_x_norm, last_proj_t);
        bt::Tensor kc_next_t;
        if (has_copy_next_) lin(copy_wk_next_, all_x_norm, kc_next_t);

        std::vector<uint8_t> raw_kcur(kc_cur_t.bytes()), raw_kprev(kc_prev_t.bytes()),
            raw_proj(last_proj_t.bytes()), raw_log(logits.bytes()), raw_knext;
        kc_cur_t.copy_to_host_raw(raw_kcur.data(), raw_kcur.size());
        kc_prev_t.copy_to_host_raw(raw_kprev.data(), raw_kprev.size());
        last_proj_t.copy_to_host_raw(raw_proj.data(), raw_proj.size());
        logits.copy_to_host_raw(raw_log.data(), raw_log.size());
        if (has_copy_next_) {
            raw_knext.resize(kc_next_t.bytes());
            kc_next_t.copy_to_host_raw(raw_knext.data(), raw_knext.size());
        }

        std::vector<float> kcur_f, kprev_f, knext_f, proj_f, v_log;
        unpack_row_to_f32(raw_kcur.data(), kc_cur_t.dtype, L * copy_dim_, kcur_f);
        unpack_row_to_f32(raw_kprev.data(), kc_prev_t.dtype, L * copy_dim_, kprev_f);
        unpack_row_to_f32(raw_proj.data(), last_proj_t.dtype, copy_proj_rows_, proj_f);
        unpack_row_to_f32(raw_log.data(), logits.dtype, cfg_.shortlist_size, v_log);
        if (has_copy_next_) {
            unpack_row_to_f32(raw_knext.data(), kc_next_t.dtype, L * copy_dim_, knext_f);
        }

        const int Dc = copy_dim_;
        const std::size_t base_k = s.ctx_k_copy.size();
        s.ctx_k_copy.resize(base_k + static_cast<std::size_t>(L) * Dc);
        if (has_copy_next_) {
            s.ctx_k_copy_base.resize(base_k + static_cast<std::size_t>(L) * Dc);
            if (old_len > 0) {
                const std::size_t prev_off = static_cast<std::size_t>(old_len - 1) * static_cast<std::size_t>(Dc);
                for (int d = 0; d < Dc; ++d) {
                    s.ctx_k_copy[prev_off + static_cast<std::size_t>(d)] =
                        s.ctx_k_copy_base[prev_off + static_cast<std::size_t>(d)] + knext_f[static_cast<std::size_t>(d)];
                }
            }
        }
        s.ctx_kc_prev_all.insert(s.ctx_kc_prev_all.end(), kprev_f.begin(), kprev_f.end());
        for (int t = 0; t < L; ++t) {
            s.ctx_short_ids.push_back(resolve_ext_id(s, ids[t]));
            float* dst = s.ctx_k_copy.data() + base_k + static_cast<std::size_t>(t) * Dc;
            const float* cur_p = kcur_f.data() + static_cast<std::size_t>(t) * Dc;
            if (old_len + t == 0) {
                std::memcpy(dst, cur_p, static_cast<std::size_t>(Dc) * sizeof(float));
            } else {
                const float* prev_p = (t == 0) ? s.ctx_kc_prev.data()
                                               : (kprev_f.data() + static_cast<std::size_t>(t - 1) * Dc);
                for (int d = 0; d < Dc; ++d) dst[d] = cur_p[d] + prev_p[d];
            }
            if (has_copy_next_) {
                float* bdst = s.ctx_k_copy_base.data() + base_k + static_cast<std::size_t>(t) * Dc;
                std::memcpy(bdst, dst, static_cast<std::size_t>(Dc) * sizeof(float));
                if (t + 1 < L) {
                    const float* nxt_p = knext_f.data() + static_cast<std::size_t>(t + 1) * Dc;
                    for (int d = 0; d < Dc; ++d) dst[d] += nxt_p[d];
                }
            }
        }
        std::memcpy(s.ctx_kc_prev.data(), kprev_f.data() + static_cast<std::size_t>(L - 1) * Dc,
                    static_cast<std::size_t>(Dc) * sizeof(float));

        const float* qc_p = proj_f.data() + 2 * Dc;
        const float g_val = proj_f[static_cast<std::size_t>(3 * Dc)];
        const float gs_val = has_copy_strip_ ? proj_f[static_cast<std::size_t>(3 * Dc + 1)] : 0.0f;

        std::vector<float> mixed;
        out_short_idx = mix_copy_logits(s, qc_p, g_val, gs_val, v_log, mixed);
        if (out_logits_short) *out_logits_short = std::move(mixed);
        return;
    }

    bt::Tensor last_u = row_view(u_in, L - 1, 1);
    bt::rms_norm_forward(last_u, final_g_, cfg_.rms_norm_eps, s.p_x);
    bt::Tensor logits;
    lin(w_head_short_, s.p_x, logits);
    if (greedy_argmax || !out_logits_short) {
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
            bt::swiglu_forward(s.mlp, s.mlp_act);
            lin(lw.w_down, s.mlp_act, s.proj);
            bt::add_inplace(u, s.proj);
        }
        bt::rms_norm_forward(u, final_g_, cfg_.rms_norm_eps, s.x);
        lin(w_head_short_, s.x, s.logits_short);
        if (has_copy_head_) {
            lin(copy_wall_, s.x, s.copy_proj);
        } else {
            bt::argmax_rows(s.logits_short, s.argmax_d);
        }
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
    s.ctx_vocab_ids.push_back(tok_id);

    if (has_copy_head_) {
        std::vector<uint8_t> raw_proj(s.copy_proj.bytes()), raw_log(s.logits_short.bytes());
        s.copy_proj.copy_to_host_raw(raw_proj.data(), raw_proj.size());
        s.logits_short.copy_to_host_raw(raw_log.data(), raw_log.size());

        std::vector<float> proj_f, v_log;
        unpack_row_to_f32(raw_proj.data(), s.copy_proj.dtype, copy_proj_rows_, proj_f);
        unpack_row_to_f32(raw_log.data(), s.logits_short.dtype, cfg_.shortlist_size, v_log);

        const int Dc = copy_dim_;
        const float* kcur_p = proj_f.data();
        const float* kprev_p = proj_f.data() + Dc;
        const float* qc_p = proj_f.data() + 2 * Dc;
        const float g_val = proj_f[static_cast<std::size_t>(3 * Dc)];
        const float gs_val = has_copy_strip_ ? proj_f[static_cast<std::size_t>(3 * Dc + 1)] : 0.0f;

        s.ctx_short_ids.push_back(resolve_ext_id(s, tok_id));
        const std::size_t base_k = s.ctx_k_copy.size();
        s.ctx_k_copy.resize(base_k + static_cast<std::size_t>(Dc));
        float* dst = s.ctx_k_copy.data() + base_k;
        if (pos == 0) {
            std::memcpy(dst, kcur_p, static_cast<std::size_t>(Dc) * sizeof(float));
        } else {
            for (int d = 0; d < Dc; ++d) dst[d] = kcur_p[d] + s.ctx_kc_prev[static_cast<std::size_t>(d)];
        }
        if (has_copy_next_) {
            s.ctx_k_copy_base.insert(s.ctx_k_copy_base.end(), dst, dst + Dc);
        }
        s.ctx_kc_prev_all.insert(s.ctx_kc_prev_all.end(), kprev_p, kprev_p + Dc);
        std::memcpy(s.ctx_kc_prev.data(), kprev_p, static_cast<std::size_t>(Dc) * sizeof(float));

        std::vector<float> mixed;
        out_short_idx = mix_copy_logits(s, qc_p, g_val, gs_val, v_log, mixed);
        if (out_logits_short) *out_logits_short = std::move(mixed);
        return;
    }

    if (greedy_argmax || !out_logits_short) {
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
    const std::atomic<bool>* cancel,
    const std::function<std::vector<int32_t>(const std::string&)>& encode_fn,
    const std::vector<int32_t>* space_peers) const {
    brolm::detail::ModelGateGuard<ReflexModel> gate(const_cast<ReflexModel&>(*this), 0);
    std::vector<int32_t> out;
    if (prompt_ids.empty() || opts.max_new_tokens <= 0) return out;

    const int V_short = cfg_.shortlist_size;
    const bool stop = opts.stop_on_eos && eos_id >= 0;
    const int short_eos = (stop && eos_id >= 0 && eos_id < cfg_.vocab_size)
                              ? vocab_to_short_[static_cast<std::size_t>(eos_id)]
                              : -1;
    const bool has_grammar = opts.grammar != nullptr;
    const bool has_validator = opts.validator != nullptr;
    const auto& sp = opts.sampling;
    const bool greedy = (sp.temperature <= 0.0f || sp.top_k == 1);
    auto effective_cb = callback ? callback : opts.on_token;

    std::mt19937_64 rng(sp.seed);
    Grammar g_state;
    ValidatorStreamMasker val_masker(opts.validator, opts.validator_context);
    std::vector<std::string> owned_sl_pieces;
    const std::vector<std::string>* sl_pieces = shortlist_pieces;
    if (has_grammar) {
        g_state = opts.grammar->clone();
    }
    if ((has_grammar || has_validator) && !sl_pieces) {
        owned_sl_pieces.resize(static_cast<std::size_t>(V_short));
        for (int i = 0; i < V_short; ++i) {
            owned_sl_pieces[static_cast<std::size_t>(i)] =
                decode_fn ? decode_fn(shortlist_ids_[static_cast<std::size_t>(i)]) : std::string();
        }
        sl_pieces = &owned_sl_pieces;
    }

    // Multi-slot LRU prefix cache: pick the slot with the longest common prefix (>= 4),
    // else an empty slot, else grow up to cache_slot_limit_, else evict the LRU slot.
    int best_slot = -1;
    int best_common = 0;
    for (int si = 0; si < static_cast<int>(cache_pool_.size()); ++si) {
        const ReflexState& st = cache_pool_[static_cast<std::size_t>(si)].state;
        const int max_c = std::min(st.len, static_cast<int>(prompt_ids.size()) - 1);
        int c = 0;
        while (c < max_c &&
               st.ctx_vocab_ids[static_cast<std::size_t>(c)] == prompt_ids[static_cast<std::size_t>(c)]) {
            ++c;
        }
        if (c >= 4 && c > best_common) {
            best_common = c;
            best_slot = si;
        }
    }
    int slot_idx = best_slot;
    int common = best_common;
    if (slot_idx < 0) {
        for (int si = 0; si < static_cast<int>(cache_pool_.size()); ++si) {
            if (cache_pool_[static_cast<std::size_t>(si)].state.len == 0) {
                slot_idx = si;
                break;
            }
        }
        if (slot_idx < 0 && static_cast<int>(cache_pool_.size()) < cache_slot_limit_) {
            slot_idx = static_cast<int>(cache_pool_.size());
            cache_pool_.emplace_back();
        }
        if (slot_idx < 0) {
            slot_idx = 0;
            for (int si = 1; si < static_cast<int>(cache_pool_.size()); ++si) {
                if (cache_pool_[static_cast<std::size_t>(si)].lru_tick <
                    cache_pool_[static_cast<std::size_t>(slot_idx)].lru_tick) {
                    slot_idx = si;
                }
            }
        }
    }
    cache_pool_[static_cast<std::size_t>(slot_idx)].lru_tick = ++cache_clock_;
    ReflexState& rs = cache_pool_[static_cast<std::size_t>(slot_idx)].state;
    const int need_seq = static_cast<int>(prompt_ids.size()) + opts.max_new_tokens + 16;
    if (rs.max_seq < need_seq || static_cast<int>(rs.K.size()) != cfg_.layers) {
        reset(rs, std::max(need_seq, 768));
        common = 0;
    }

    last_prefix_hit_ = common;
    rewind(rs, common);
    if (has_copy_head_) {
        prepare_prompt_oov(rs, prompt_ids, sl_pieces, decode_fn, encode_fn, space_peers);
    }

    std::vector<float> logits_s;
    double margin_sum = 0.0;
    double margin_min = std::numeric_limits<double>::infinity();
    int margin_cnt = 0;

    auto pick_token = [&]() -> int32_t {
        const int V_ext = static_cast<int>(logits_s.size());
        if (has_grammar) {
            g_state.mask_logits(logits_s.data(), V_short, *sl_pieces, short_eos);
            for (std::size_t k = 0; k < rs.dyn_pieces.size(); ++k) {
                if (rs.dyn_pieces[k].empty() || !g_state.can_accept(rs.dyn_pieces[k])) {
                    logits_s[static_cast<std::size_t>(V_short) + k] = -std::numeric_limits<float>::infinity();
                }
            }
            if (!brolm::detail::any_allowed(logits_s.data(), V_ext)) return -1;
        }
        if (has_validator && val_masker.active() && sl_pieces) {
            val_masker.mask_logits(logits_s.data(), V_short, *sl_pieces, rs.dyn_pieces);
            if (!brolm::detail::any_allowed(logits_s.data(), V_ext)) return -1;
        }
        float b1 = -std::numeric_limits<float>::infinity();
        float b2 = -std::numeric_limits<float>::infinity();
        int best_idx = -1;
        for (int i = 0; i < V_ext; ++i) {
            const float v = logits_s[static_cast<std::size_t>(i)];
            if (v > b1) { b2 = b1; b1 = v; best_idx = i; }
            else if (v > b2) { b2 = v; }
        }
        if (std::isfinite(b1) && b2 > -1e20f) {
            const double m = static_cast<double>(b1 - b2);
            margin_sum += m;
            if (m < margin_min) margin_min = m;
            ++margin_cnt;
        }
        if (greedy) return (std::isfinite(b1) && best_idx >= 0) ? ext_to_vocab(rs, best_idx) : -1;
        const int sidx = sample_token(logits_s.data(), V_ext, sp, rng);
        return ext_to_vocab(rs, sidx);
    };

    int32_t sidx = 0;
    prefill(rs, prompt_ids.data() + common, static_cast<int>(prompt_ids.size()) - common, false,
            sidx, &logits_s);
    for (int t = 0; t < opts.max_new_tokens; ++t) {
        if (cancel && cancel->load(std::memory_order_acquire)) break;
        const int32_t tok = pick_token();
        if (tok < 0 || (stop && tok == eos_id)) break;
        std::string text;
        if (has_grammar || has_validator || effective_cb) {
            const int32_t ex = resolve_ext_id(rs, tok);
            if (ex >= 0 && ex < V_short && sl_pieces) text = (*sl_pieces)[static_cast<std::size_t>(ex)];
            else if (ex >= V_short) text = rs.dyn_pieces[static_cast<std::size_t>(ex - V_short)];
            else if (decode_fn) text = decode_fn(tok);
        }
        if (has_grammar) g_state.accept(text);
        if (has_validator) val_masker.accept(text);
        out.push_back(tok);
        if (effective_cb && !effective_cb(tok, text)) break;
        if (t + 1 >= opts.max_new_tokens) break;
        step(rs, tok, false, sidx, &logits_s);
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
