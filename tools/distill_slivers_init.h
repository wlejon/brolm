#pragma once

// Warm-start checkpoint loader for brolm_distill_slivers (--init-from <weights_dir>).
// Loads existing ReflexModel safetensors weights into FP32 training tensors when
// shortlist_ids and layer/hidden dimensions match, enabling rapid 3-4 epoch DAgger refinement.

#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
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
    bt::Tensor& copy_ind, bt::Tensor& w_rg, bt::Tensor& w_align) {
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
    }

    std::printf("[sliver:%s] warm-started from %s (exact shortlist & %dL match)\n", name.c_str(), sp.c_str(), Lcnt);
    std::fflush(stdout);
    return true;
}

}  // namespace sliver_init
