#pragma once

// Warm-start checkpoint loader for brolm_distill_slivers (--init-from <weights_dir>).
// Loads existing ReflexModel safetensors weights into FP32 training tensors when
// shortlist_ids and layer/hidden dimensions match, enabling rapid 3-4 epoch DAgger refinement.

#include "brolm/hf_reflex.h"
#include "brotensor/json.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sliver_init {

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;

inline std::vector<float> view_to_f32(const st::TensorView& v) {
    const std::size_t n = static_cast<std::size_t>(v.numel());
    std::vector<float> out(n);
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else if (v.dtype == st::Dtype::F16) {
        for (std::size_t i = 0; i < n; ++i) {
            uint16_t b16 = 0;
            std::memcpy(&b16, v.data + i * 2, 2);
            out[i] = bt::fp16_bits_to_fp32(b16);
        }
    } else if (v.dtype == st::Dtype::BF16) {
        for (std::size_t i = 0; i < n; ++i) {
            uint16_t b16 = 0;
            std::memcpy(&b16, v.data + i * 2, 2);
            const uint32_t bits = static_cast<uint32_t>(b16) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            out[i] = f;
        }
    }
    return out;
}

template <typename LayerVec>
inline bool try_load_warm_start(
    const std::string& init_dir,
    const std::string& name,
    bt::Device dev,
    int D, int I, int Lcnt, int V_short, int ple_buckets, int Dc,
    bool use_copy,
    const std::vector<int32_t>& shortlist_ids,
    bt::Tensor& tok_embed,
    bt::Tensor& ple_table,
    LayerVec& L,
    bt::Tensor& final_g,
    bt::Tensor& w_head,
    bt::Tensor& w_cq, bt::Tensor& w_ck, bt::Tensor& w_ck_prev,
    bt::Tensor& w_cg, bt::Tensor& b_cg,
    bt::Tensor& w_cs, bt::Tensor& b_cs,
    bt::Tensor& copy_ind, bt::Tensor& w_rg, bt::Tensor& w_align,
    bt::Tensor* w_ck_next = nullptr) {
    if (init_dir.empty()) return false;
    const fs::path sp = fs::path(init_dir) / name / "model.safetensors";
    if (!fs::exists(sp)) {
        std::printf("[sliver:%s] --init-from: %s not found; training from scratch\n", name.c_str(), sp.c_str());
        return false;
    }

    st::File sf = st::File::open(sp.string());
    const auto* slv = sf.find("shortlist_ids");
    if (!slv || slv->dtype != st::Dtype::I32 || static_cast<int>(slv->numel()) != V_short) {
        std::printf("[sliver:%s] --init-from: shortlist size mismatch; training from scratch\n", name.c_str());
        return false;
    }
    if (std::memcmp(slv->data, shortlist_ids.data(), shortlist_ids.size() * sizeof(int32_t)) != 0) {
        std::printf("[sliver:%s] --init-from: shortlist_ids content mismatch; training from scratch\n", name.c_str());
        return false;
    }
    const auto* tok_v = sf.find("tok_embed.weight");
    const auto* ple_v = sf.find("ple_table.weight");
    if (!tok_v || tok_v->numel() != static_cast<int64_t>(V_short) * D ||
        !ple_v || ple_v->numel() != static_cast<int64_t>(ple_buckets) * D) {
        std::printf("[sliver:%s] --init-from: embed/ple shape mismatch; training from scratch\n", name.c_str());
        return false;
    }

    auto load_mat = [&](const std::string& key, int rows, int cols, bt::Tensor& dst) -> bool {
        const auto* v = sf.find(key);
        if (!v || v->numel() != static_cast<int64_t>(rows) * cols) return false;
        const auto h = view_to_f32(*v);
        dst = bt::Tensor::from_host_on(dev, h.data(), rows, cols);
        return true;
    };

    if (!load_mat("tok_embed.weight", V_short, D, tok_embed) ||
        !load_mat("ple_table.weight", ple_buckets, D, ple_table) ||
        !load_mat("final_norm.weight", D, 1, final_g) ||
        !load_mat("lm_head_short.weight", V_short, D, w_head)) {
        std::printf("[sliver:%s] --init-from: core tensor mismatch; training from scratch\n", name.c_str());
        return false;
    }

    for (int l = 0; l < Lcnt; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        const auto* qkv_v = sf.find(pre + "qkv.weight");
        if (!qkv_v || qkv_v->numel() != static_cast<int64_t>(3 * D) * D) {
            std::printf("[sliver:%s] --init-from: layer %d qkv mismatch; training from scratch\n", name.c_str(), l);
            return false;
        }
        const auto qkv = view_to_f32(*qkv_v);
        const std::size_t blk = static_cast<std::size_t>(D) * D;
        L[l].w_q = bt::Tensor::from_host_on(dev, qkv.data(), D, D);
        L[l].w_k = bt::Tensor::from_host_on(dev, qkv.data() + blk, D, D);
        L[l].w_v = bt::Tensor::from_host_on(dev, qkv.data() + 2 * blk, D, D);
        if (!load_mat(pre + "ln1.weight", D, 1, L[l].ln1_g) ||
            !load_mat(pre + "o.weight", D, D, L[l].w_o) ||
            !load_mat(pre + "ln2.weight", D, 1, L[l].ln2_g) ||
            !load_mat(pre + "gate_up.weight", 2 * I, D, L[l].w_gate_up) ||
            !load_mat(pre + "down.weight", D, I, L[l].w_down)) {
            std::printf("[sliver:%s] --init-from: layer %d mismatch; training from scratch\n", name.c_str(), l);
            return false;
        }
    }

    if (use_copy) {
        load_mat("copy_wq", Dc, D, w_cq);
        load_mat("copy_wk", Dc, D, w_ck);
        load_mat("copy_wk_prev", Dc, D, w_ck_prev);
        load_mat("copy_wg", 1, D, w_cg);
        load_mat("copy_bg", 1, 1, b_cg);
        load_mat("copy_ws", 1, D, w_cs);
        load_mat("copy_bs", 1, 1, b_cs);
        load_mat("copy_ind", 2, 1, copy_ind);
        load_mat("copy_wrg", 1, Dc, w_rg);
        load_mat("copy_walign", 1, 1, w_align);
        if (w_ck_next) load_mat("copy_wk_next", Dc, D, *w_ck_next);
    }

    std::printf("[sliver:%s] warm-started from %s (exact shortlist & %dL match)\n", name.c_str(), sp.c_str(), Lcnt);
    std::fflush(stdout);
    return true;
}

struct SliverCliArgs {
    std::string teacher_dir = "weights/Qwen4-35B-A3B";
    std::string data_dir;
    std::string out_dir;
    std::string models_csv;
    std::string oov_ids_path;
    std::string init_from_dir;
    int Lcnt = 6, D = 512, I = 1536, heads = 8, V_short = 16384, ple_buckets = 16384, seq_T = 512;
    int epochs = 22, batch_size = 16, anchor_samples = 16;
    float lr_max = 1.2e-3f;
    bool reuse_init = false;
    bool copy_next = false;
};

inline SliverCliArgs parse_cli_args(int argc, char** argv) {
    SliverCliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(f + " needs a value");
            return argv[++i];
        };
        if (f == "--teacher") a.teacher_dir = next();
        else if (f == "--data-dir") a.data_dir = next();
        else if (f == "--out-dir") a.out_dir = next();
        else if (f == "--models") a.models_csv = next();
        else if (f == "--layers") a.Lcnt = std::stoi(next());
        else if (f == "--hidden") a.D = std::stoi(next());
        else if (f == "--inter") a.I = std::stoi(next());
        else if (f == "--heads") a.heads = std::stoi(next());
        else if (f == "--shortlist") a.V_short = std::stoi(next());
        else if (f == "--seq") a.seq_T = std::stoi(next());
        else if (f == "--epochs") a.epochs = std::stoi(next());
        else if (f == "--batch") a.batch_size = std::stoi(next());
        else if (f == "--anchor-samples") a.anchor_samples = std::stoi(next());
        else if (f == "--lr") a.lr_max = std::stof(next());
        else if (f == "--reuse-init") a.reuse_init = true;
        else if (f == "--copy-next") a.copy_next = true;
        else if (f == "--oov-ids") a.oov_ids_path = next();
        else if (f == "--init-from") a.init_from_dir = next();
        else throw std::runtime_error("unknown option " + f);
    }
    if (a.data_dir.empty() || a.out_dir.empty() || a.models_csv.empty()) {
        throw std::runtime_error(
            "usage: brolm_distill_slivers --data-dir <dir> --out-dir <dir> "
            "--models <name[:layers][+copy],...> [--teacher <dir>]");
    }
    return a;
}

template <typename LayerVec>
inline double export_reflex_checkpoint(
    const fs::path& out_p,
    const std::string& tok_path,
    int V, int V_short, int eos_id,
    int D, int I, int Lcnt, int heads, int hd, int ple_buckets, int Dc,
    bool use_copy, bool use_copy_next,
    const std::vector<int32_t>& shortlist_ids,
    const std::vector<int32_t>& alt_short,
    const bt::Tensor& tok_embed,
    const bt::Tensor& ple_table,
    const LayerVec& L,
    const bt::Tensor& final_g,
    const bt::Tensor& w_head,
    const bt::Tensor& w_cq, const bt::Tensor& w_ck, const bt::Tensor& w_ck_prev,
    const bt::Tensor* w_ck_next,
    const bt::Tensor& w_cg, const bt::Tensor& b_cg,
    const bt::Tensor& w_cs, const bt::Tensor& b_cs,
    const bt::Tensor& copy_ind, const bt::Tensor& w_rg, const bt::Tensor& w_align) {
    fs::create_directories(out_p);
    brolm::hf::ReflexConfig rcfg;
    rcfg.hidden = D; rcfg.intermediate = I; rcfg.layers = Lcnt;
    rcfg.heads = heads; rcfg.head_dim = hd; rcfg.ple_buckets = ple_buckets;
    rcfg.shortlist_size = V_short; rcfg.vocab_size = V; rcfg.eos_token_id = eos_id;
    { std::ofstream cf(out_p / "config.json"); cf << rcfg.to_json(); }
    fs::copy_file(tok_path, out_p / "tokenizer.json", fs::copy_options::overwrite_existing);

    auto dl_f32 = [](const bt::Tensor& t) { return t.to_host_vector(); };
    auto to_f16 = [](const std::vector<float>& src) {
        std::vector<uint16_t> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) out[i] = bt::fp32_to_fp16_bits(src[i]);
        return out;
    };

    std::deque<std::vector<float>> f32_keep;
    std::deque<std::vector<uint16_t>> f16_keep;
    std::vector<st::WriteEntry> entries;
    auto add_f32 = [&](const std::string& tname, const bt::Tensor& t, std::vector<int64_t> shape) {
        f32_keep.push_back(dl_f32(t));
        entries.push_back({tname, st::Dtype::F32, std::move(shape), f32_keep.back().data(), f32_keep.back().size() * 4});
    };
    auto add_f16 = [&](const std::string& tname, const bt::Tensor& t) {
        f16_keep.push_back(to_f16(dl_f32(t)));
        entries.push_back({tname, st::Dtype::F16, {t.rows, t.cols}, f16_keep.back().data(), f16_keep.back().size() * 2});
    };

    entries.push_back({"shortlist_ids", st::Dtype::I32, {V_short}, shortlist_ids.data(), shortlist_ids.size() * 4});
    add_f16("tok_embed.weight", tok_embed);
    add_f16("ple_table.weight", ple_table);
    for (int l = 0; l < Lcnt; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        add_f32(pre + "ln1.weight", L[l].ln1_g, {D});
        const auto hq = dl_f32(L[l].w_q);
        const auto hk = dl_f32(L[l].w_k);
        const auto hv = dl_f32(L[l].w_v);
        std::vector<float> qkv;
        qkv.reserve(hq.size() + hk.size() + hv.size());
        qkv.insert(qkv.end(), hq.begin(), hq.end());
        qkv.insert(qkv.end(), hk.begin(), hk.end());
        qkv.insert(qkv.end(), hv.begin(), hv.end());
        f16_keep.push_back(to_f16(qkv));
        entries.push_back({pre + "qkv.weight", st::Dtype::F16, {3 * D, D}, f16_keep.back().data(), f16_keep.back().size() * 2});
        add_f16(pre + "o.weight", L[l].w_o);
        add_f32(pre + "ln2.weight", L[l].ln2_g, {D});
        add_f16(pre + "gate_up.weight", L[l].w_gate_up);
        add_f16(pre + "down.weight", L[l].w_down);
    }
    add_f32("final_norm.weight", final_g, {D});
    add_f16("lm_head_short.weight", w_head);
    if (use_copy) {
        add_f16("copy_wq", w_cq);
        add_f16("copy_wk", w_ck);
        add_f16("copy_wk_prev", w_ck_prev);
        if (use_copy_next && w_ck_next) add_f16("copy_wk_next", *w_ck_next);
        add_f16("copy_wg", w_cg);
        add_f32("copy_bg", b_cg, {1, 1});
        add_f16("copy_ws", w_cs);
        add_f32("copy_bs", b_cs, {1, 1});
        add_f32("copy_ind", copy_ind, {2, 1});
        add_f32("copy_wrg", w_rg, {Dc});
        add_f32("copy_walign", w_align, {1});
        entries.push_back({"copy_alt_short", st::Dtype::I32, {V_short}, alt_short.data(), alt_short.size() * 4});
    }
    st::write_file((out_p / "model.safetensors").string(), entries);
    return static_cast<double>(fs::file_size(out_p / "model.safetensors")) / (1024.0 * 1024.0);
}

inline std::vector<uint8_t> load_entity_oov_flags(const std::string& oov_ids_path, int V) {
    std::vector<uint8_t> is_entity_oov(static_cast<std::size_t>(V), 0);
    if (oov_ids_path.empty()) return is_entity_oov;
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
    return is_entity_oov;
}

}  // namespace sliver_init
