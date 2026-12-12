// Standalone ReflexModel checkpoint initializer (`init_reflex_checkpoint`) and
// zero-disk in-place GPU D2D weight synchronization (`ReflexTrainer::sync_to_model`).

#include "brolm/hf_reflex.h"
#include "brolm/hf_reflex_train.h"
#include "brolm/detail/byte_level_bpe.h"
#include "brolm/detail/compute.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace brolm::hf {

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed ? seed : 0x517cc1b727220a95ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float scale) {
        return (static_cast<float>(next() & 0xffffffu) / static_cast<float>(0x1000000u) * 2.0f - 1.0f) * scale;
    }
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void write_byte_bpe_tokenizer(const fs::path& tok_path, int& out_vocab_size, int& out_eos_id) {
    std::string b2u[256];
    brolm::detail::bpe::build_byte_to_unicode(b2u);

    std::vector<std::pair<std::string, int>> vocab;
    vocab.reserve(280);
    for (int b = 0; b < 256; ++b) {
        vocab.emplace_back(b2u[b], b);
    }
    const std::string sp = b2u[0x20];  // "Ġ"
    int next_id = 256;
    auto add_tok = [&](const std::string& piece) {
        const int id = next_id++;
        vocab.emplace_back(piece, id);
        return id;
    };

    // Intermediate + full BPE tokens so " yes", " no", "true", "false" each encode as a single token.
    add_tok(sp + "y");
    add_tok(sp + "ye");
    add_tok(sp + "yes");
    add_tok(sp + "n");
    add_tok(sp + "no");
    add_tok("tr");
    add_tok("tru");
    add_tok("true");
    add_tok("fa");
    add_tok("fal");
    add_tok("fals");
    add_tok("false");
    const int eos_id = add_tok("<|im_end|>");

    const std::vector<std::string> merges = {
        sp + " y",
        sp + "y e",
        sp + "ye s",
        sp + " n",
        sp + "n o",
        "t r",
        "tr u",
        "tru e",
        "f a",
        "fa l",
        "fal s",
        "fals e",
    };

    std::ofstream f(tok_path);
    f << "{\n"
      << "  \"model\": {\n"
      << "    \"type\": \"BPE\",\n"
      << "    \"vocab\": {\n";
    for (size_t i = 0; i < vocab.size(); ++i) {
        f << "      \"" << json_escape(vocab[i].first) << "\": " << vocab[i].second
          << (i + 1 < vocab.size() ? ",\n" : "\n");
    }
    f << "    },\n"
      << "    \"merges\": [\n";
    for (size_t i = 0; i < merges.size(); ++i) {
        f << "      \"" << json_escape(merges[i]) << "\""
          << (i + 1 < merges.size() ? ",\n" : "\n");
    }
    f << "    ]\n"
      << "  },\n"
      << "  \"added_tokens\": [\n"
      << "    {\"id\": " << eos_id << ", \"content\": \"<|im_end|>\", \"special\": true}\n"
      << "  ]\n"
      << "}\n";

    out_vocab_size = next_id;
    out_eos_id = eos_id;
}

void sync_weight_gpu(const bt::Tensor& src_f32, bt::Tensor& dst_w) {
    if (dst_w.dtype == bt::Dtype::FP32) {
        bt::copy_d2d(src_f32, 0, dst_w, 0, src_f32.size());
        return;
    }
    bt::Tensor tmp;
    bt::cast(src_f32, tmp, dst_w.dtype);
    bt::copy_d2d(tmp, 0, dst_w, 0, tmp.size());
}

void sync_host_f16_table(const bt::Tensor& src_f32,
                         std::vector<uint8_t>& owned_bytes,
                         st::TensorView& owned_view,
                         const st::TensorView*& view_ptr) {
    std::vector<float> h(static_cast<std::size_t>(src_f32.size()));
    src_f32.copy_to_host_raw(h.data(), h.size() * sizeof(float));
    owned_bytes.resize(h.size() * sizeof(uint16_t));
    auto* dst16 = reinterpret_cast<uint16_t*>(owned_bytes.data());
    for (std::size_t i = 0; i < h.size(); ++i) {
        dst16[i] = bt::fp32_to_fp16_bits(h[i]);
    }
    owned_view.dtype = st::Dtype::F16;
    owned_view.shape = {src_f32.rows, src_f32.cols};
    owned_view.data = owned_bytes.data();
    owned_view.nbytes = owned_bytes.size();
    view_ptr = &owned_view;
}

}  // namespace

bool init_reflex_checkpoint(const std::string& dir,
                            const ReflexInitOptions& opts,
                            std::string* err) {
    try {
        const fs::path out_dir(dir);
        fs::create_directories(out_dir);

        int tok_vocab = 0;
        int tok_eos = 0;
        write_byte_bpe_tokenizer(out_dir / "tokenizer.json", tok_vocab, tok_eos);

        ReflexConfig cfg = opts.config;
        if (cfg.hidden <= 0) cfg.hidden = 64;
        if (cfg.heads <= 0) cfg.heads = 4;
        cfg.head_dim = std::max(8, cfg.hidden / cfg.heads);
        cfg.hidden = cfg.heads * cfg.head_dim;
        if (cfg.intermediate <= 0) cfg.intermediate = cfg.hidden * 2;
        if (cfg.layers <= 0) cfg.layers = 2;
        if (cfg.ple_buckets <= 0) cfg.ple_buckets = 128;
        cfg.vocab_size = std::max(cfg.vocab_size, tok_vocab);
        cfg.shortlist_size = std::clamp(std::max(cfg.shortlist_size, tok_vocab), tok_vocab, cfg.vocab_size);
        cfg.eos_token_id = tok_eos;

        {
            std::ofstream cf(out_dir / "config.json");
            cf << cfg.to_json();
        }

        SplitMix64 rng(opts.seed);
        std::deque<std::vector<float>> f32s;
        std::deque<std::vector<uint16_t>> f16s;
        std::deque<std::vector<int32_t>> i32s;
        std::vector<st::WriteEntry> entries;

        auto add_i32 = [&](const std::string& name, std::vector<int32_t> vals) {
            i32s.push_back(std::move(vals));
            entries.push_back({name, st::Dtype::I32, {static_cast<int64_t>(i32s.back().size())},
                               i32s.back().data(), i32s.back().size() * sizeof(int32_t)});
        };
        auto add_f32_const = [&](const std::string& name, std::vector<int64_t> shape, float v) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            f32s.emplace_back(static_cast<std::size_t>(n), v);
            entries.push_back({name, st::Dtype::F32, std::move(shape),
                               f32s.back().data(), f32s.back().size() * sizeof(float)});
        };
        auto add_f16_rand = [&](const std::string& name, std::vector<int64_t> shape, float scale) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            std::vector<uint16_t> v(static_cast<std::size_t>(n));
            for (uint16_t& x : v) x = bt::fp32_to_fp16_bits(rng.uniform(scale));
            f16s.push_back(std::move(v));
            entries.push_back({name, st::Dtype::F16, std::move(shape),
                               f16s.back().data(), f16s.back().size() * sizeof(uint16_t)});
        };

        std::vector<int32_t> sl(static_cast<std::size_t>(cfg.shortlist_size));
        for (int i = 0; i < cfg.shortlist_size; ++i) sl[static_cast<std::size_t>(i)] = i;
        add_i32("shortlist_ids", std::move(sl));

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg.hidden));
        add_f16_rand("tok_embed.weight", {cfg.shortlist_size, cfg.hidden}, 0.12f);
        add_f16_rand("ple_table.weight", {cfg.ple_buckets, cfg.hidden}, 0.04f);

        for (int l = 0; l < cfg.layers; ++l) {
            const std::string pre = "layers." + std::to_string(l) + ".";
            add_f32_const(pre + "ln1.weight", {cfg.hidden}, 1.0f);
            add_f16_rand(pre + "qkv.weight", {3 * cfg.hidden, cfg.hidden}, 0.7f * inv_sqrt_d);
            add_f16_rand(pre + "o.weight", {cfg.hidden, cfg.hidden}, 0.7f * inv_sqrt_d);
            add_f32_const(pre + "ln2.weight", {cfg.hidden}, 1.0f);
            add_f16_rand(pre + "gate_up.weight", {2 * cfg.intermediate, cfg.hidden}, 0.7f * inv_sqrt_d);
            add_f16_rand(pre + "down.weight", {cfg.hidden, cfg.intermediate}, 0.7f * inv_sqrt_d);
        }
        add_f32_const("final_norm.weight", {cfg.hidden}, 1.0f);
        add_f16_rand("lm_head_short.weight", {cfg.shortlist_size, cfg.hidden}, 0.6f * inv_sqrt_d);

        if (opts.with_copy_head) {
            const int Dc = std::max(8, opts.copy_dim);
            add_f16_rand("copy_wq", {Dc, cfg.hidden}, 0.1f);
            add_f16_rand("copy_wk", {Dc, cfg.hidden}, 0.1f);
            add_f16_rand("copy_wk_prev", {Dc, cfg.hidden}, 0.1f);
            if (opts.with_copy_next) {
                add_f16_rand("copy_wk_next", {Dc, cfg.hidden}, 0.1f);
            }
            add_f16_rand("copy_wg", {1, cfg.hidden}, 0.1f);
            add_f32_const("copy_bg", {1}, -0.5f);
            add_f32_const("copy_ind", {2}, 0.5f);
            add_f32_const("copy_wrg", {Dc}, 0.1f);
            add_f32_const("copy_walign", {1}, 0.2f);
            add_i32("copy_alt_short", std::vector<int32_t>(static_cast<std::size_t>(cfg.shortlist_size), -1));
        }

        st::write_file((out_dir / "model.safetensors").string(), entries);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

bool ReflexTrainer::sync_to_model(ReflexModel& dst, std::string* err) const {
    if (dst.cfg_.hidden != cfg_.hidden ||
        dst.cfg_.intermediate != cfg_.intermediate ||
        dst.cfg_.layers != cfg_.layers ||
        dst.cfg_.heads != cfg_.heads ||
        dst.cfg_.shortlist_size != cfg_.shortlist_size ||
        dst.cfg_.ple_buckets != cfg_.ple_buckets ||
        dst.has_copy_head_ != has_copy_head_ ||
        dst.has_copy_next_ != has_copy_next_) {
        if (err) *err = "sync_to_model: model architecture mismatch with trainer";
        return false;
    }
    if (!(dst.dev_ == dev_)) {
        if (err) *err = "sync_to_model: model and trainer must reside on the same device";
        return false;
    }
    if (dst.w_head_short_.dtype != bt::Dtype::FP32 &&
        dst.w_head_short_.dtype != bt::Dtype::FP16 &&
        dst.w_head_short_.dtype != bt::Dtype::BF16) {
        if (err) *err = "sync_to_model: quantized destination models cannot be updated in-place";
        return false;
    }

    try {
        brolm::detail::ModelGateGuard<ReflexModel> gate(dst, 0);
        bt::DeviceScope scope(dev_);

        // 1. Update host embedding & PLE tables in-place (read by gather_embed_f32).
        sync_host_f16_table(tok_embed_, dst.owned_tok_bytes_, dst.owned_tok_view_, dst.tok_view_);
        if (cfg_.ple_buckets > 0) {
            sync_host_f16_table(ple_table_, dst.owned_ple_bytes_, dst.owned_ple_view_, dst.ple_view_);
        }

        // 2. Update all transformer layer weights directly on-GPU (D2D cast + copy).
        const int D = cfg_.hidden;
        const int dd = D * D;
        for (int l = 0; l < cfg_.layers; ++l) {
            const auto& src = layers_[static_cast<std::size_t>(l)];
            auto& dl = dst.layers_[static_cast<std::size_t>(l)];
            sync_weight_gpu(src.ln1_g, dl.ln1_g);
            if (dl.w_qkv.dtype == bt::Dtype::FP32) {
                bt::copy_d2d(src.w_q, 0, dl.w_qkv, 0, dd);
                bt::copy_d2d(src.w_k, 0, dl.w_qkv, dd, dd);
                bt::copy_d2d(src.w_v, 0, dl.w_qkv, 2 * dd, dd);
            } else {
                bt::Tensor q_dt, k_dt, v_dt;
                bt::cast(src.w_q, q_dt, dl.w_qkv.dtype);
                bt::cast(src.w_k, k_dt, dl.w_qkv.dtype);
                bt::cast(src.w_v, v_dt, dl.w_qkv.dtype);
                bt::copy_d2d(q_dt, 0, dl.w_qkv, 0, dd);
                bt::copy_d2d(k_dt, 0, dl.w_qkv, dd, dd);
                bt::copy_d2d(v_dt, 0, dl.w_qkv, 2 * dd, dd);
            }
            sync_weight_gpu(src.w_o, dl.w_o);
            sync_weight_gpu(src.ln2_g, dl.ln2_g);
            sync_weight_gpu(src.w_gate_up, dl.w_gate_up);
            sync_weight_gpu(src.w_down, dl.w_down);
        }

        sync_weight_gpu(final_g_, dst.final_g_);
        sync_weight_gpu(w_head_, dst.w_head_short_);

        // 3. Optional copy-head weights.
        if (has_copy_head_) {
            sync_weight_gpu(w_ck_, dst.copy_wk_);
            sync_weight_gpu(w_ck_prev_, dst.copy_wk_prev_);
            if (has_copy_next_) sync_weight_gpu(w_ck_next_, dst.copy_wk_next_);

            // Rebuild packed copy_wall_ = [w_cq; w_ck; w_ck_prev; w_cg; optional w_cs].
            const int Dc = copy_dim_;
            int row_off = 0;
            auto copy_rows = [&](const bt::Tensor& t) {
                const int n = t.size();
                if (dst.copy_wall_.dtype == bt::Dtype::FP32) {
                    bt::copy_d2d(t, 0, dst.copy_wall_, row_off, n);
                } else {
                    bt::Tensor tmp;
                    bt::cast(t, tmp, dst.copy_wall_.dtype);
                    bt::copy_d2d(tmp, 0, dst.copy_wall_, row_off, n);
                }
                row_off += n;
            };
            copy_rows(w_cq_);
            copy_rows(w_ck_);
            copy_rows(w_ck_prev_);
            copy_rows(w_cg_);
            if (has_copy_strip_) copy_rows(w_cs_);

            auto read_scalar = [](const bt::Tensor& t) {
                float v = 0.0f;
                t.copy_to_host_raw(&v, sizeof(float));
                return v;
            };
            dst.copy_bg_ = read_scalar(b_cg_);
            if (has_copy_strip_) dst.copy_bs_ = read_scalar(b_cs_);
            float ind[2] = {0.0f, 0.0f};
            copy_ind_.copy_to_host_raw(ind, sizeof(ind));
            dst.copy_ind_a1_ = ind[0];
            dst.copy_ind_a2_ = ind[1];
            dst.copy_walign_ = read_scalar(w_align_);
            dst.copy_wrg_.resize(static_cast<std::size_t>(Dc));
            w_rg_.copy_to_host_raw(dst.copy_wrg_.data(), static_cast<std::size_t>(Dc) * sizeof(float));
        }

        // 4. Flush stale KV prefix caches & synchronize GPU work.
        dst.reset_cache();
        bt::sync_all();
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

}  // namespace brolm::hf
