// brolm::hf — the weights: the checkpoint's tensors read onto the device at
// the compute dtype (quantized matmul weights keep their type), fused
// projections split, RoPE rows permuted into brotensor's interleaved pairs.

#include "hf_hybrid.h"
#include "hf_internal.h"

#include <algorithm>
#include <cmath>

namespace brolm::hf {

namespace impl {

namespace {

st::Dtype st_dtype(bt::Dtype d) {
    switch (d) {
        case bt::Dtype::FP32: return st::Dtype::F32;
        case bt::Dtype::FP16: return st::Dtype::F16;
        case bt::Dtype::BF16: return st::Dtype::BF16;
        default: return st::Dtype::Unknown;
    }
}

void check(const Entry& e, const std::string& n, int rows, int cols) {
    if (e.numel() != static_cast<int64_t>(rows) * cols) {
        fail("tensor '" + n + "' has " + std::to_string(e.numel()) + " elements, expected " + std::to_string(rows) +
             "x" + std::to_string(cols));
    }
}

// A dense entry as a safetensors view (a GGUF tensor's bytes are the same).
st::TensorView st_view(const Entry& e) {
    if (e.sv) return *e.sv;
    st::TensorView v;
    v.name = e.gv->name;
    v.dtype = st_dtype(e.gv->dtype);
    if (v.dtype == st::Dtype::Unknown) fail("GGUF tensor '" + e.gv->name + "' has an unsupported dtype");
    v.shape = e.shape;
    v.data = e.gv->data;
    v.nbytes = e.gv->nbytes;
    return v;
}

}  // namespace

bt::Tensor gather(const bt::Tensor& m, const std::vector<int32_t>& order) {
    const bt::Tensor idx = bt::Tensor::from_raw_bytes_on(m.device, order.data(), static_cast<int>(order.size()), 1,
                                                         bt::Dtype::INT32, order.size() * sizeof(int32_t));
    bt::Tensor out;
    bt::gather_rows(m, idx, out);
    return out;
}

bt::Tensor row_slice(const bt::Tensor& m, int r0, int n) {
    bt::Tensor out = bt::Tensor::empty_on(m.device, n, m.cols, m.dtype);
    bt::copy_d2d(m, r0 * m.cols, out, 0, n * m.cols);
    return out;
}

bt::Tensor idx_tensor(const int32_t* ids, int n, bt::Device dev) {
    return bt::Tensor::from_raw_bytes_on(dev, ids, n, 1, bt::Dtype::INT32, static_cast<std::size_t>(n) * sizeof(int32_t));
}

bt::Tensor row_view(const bt::Tensor& t, int r0, int n) {
    return bt::Tensor::view(t.device,
                            static_cast<char*>(t.data) + static_cast<std::size_t>(r0) * t.cols *
                                                             static_cast<std::size_t>(bt::dtype_size_bytes(t.dtype)),
                            n, t.cols, t.dtype);
}

const Entry& Loader::view(const std::string& n) const {
    const Entry* e = t_.find(n);
    if (!e) fail("missing tensor '" + n + "'");
    return *e;
}

bt::Tensor Loader::mat(const std::string& n, int rows, int cols, bool transpose, bool keep_quant) const {
    const Entry& e = view(n);
    check(e, n, rows, cols);
    bt::Tensor out;
    if (e.quant()) {
        gg::upload_raw(*e.gv, rows, cols, out);
        if (!keep_quant) out = dequant(out, n);
        return out;
    }
    if (transpose && transposed_) {
        const std::vector<float> src = host_f32(e);
        std::vector<float> tr(src.size());
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                tr[static_cast<std::size_t>(r) * cols + c] = src[static_cast<std::size_t>(c) * rows + r];
        bt::Tensor f = bt::Tensor::from_host_on(bt::default_device(), tr.data(), rows, cols);
        bt::cast(f, out, dt_);
        return out;
    }
    st::upload_as(st_view(e), rows, cols, dt_, out);
    return out;
}

bt::Tensor Loader::mat_rows(const std::string& n, int rows, int cols, const std::vector<int32_t>& sel,
                            bool transpose, bool keep_quant) const {
    const Entry& e = view(n);
    check(e, n, rows, cols);
    if (e.quant() && keep_quant) {
        // A quantized row is a contiguous run of whole blocks.
        const std::size_t bpr = bt::dtype_storage_bytes(e.gv->dtype, cols);
        std::vector<uint8_t> bytes(bpr * sel.size());
        for (std::size_t i = 0; i < sel.size(); ++i)
            std::memcpy(bytes.data() + i * bpr, e.gv->data + static_cast<std::size_t>(sel[i]) * bpr, bpr);
        return bt::Tensor::from_raw_bytes_on(bt::default_device(), bytes.data(), static_cast<int>(sel.size()), cols,
                                             e.gv->dtype, bytes.size());
    }
    bool identity = static_cast<int>(sel.size()) == rows;
    for (std::size_t i = 0; identity && i < sel.size(); ++i) identity = sel[i] == static_cast<int32_t>(i);
    bt::Tensor full = mat(n, rows, cols, transpose, false);
    return identity ? full : gather(full, sel);
}

bt::Tensor Loader::vec(const std::string& n, int len, float add) const {
    if (add == 0.0f) return mat(n, len, 1);
    std::vector<float> h = host_f32(view(n));
    for (float& x : h) x += add;
    bt::Tensor f = bt::Tensor::from_host_on(bt::default_device(), h.data(), len, 1), out;
    bt::cast(f, out, dt_);
    return out;
}

std::vector<float> Loader::host_f32(const Entry& e) {
    if (e.quant()) fail("tensor '" + e.name() + "' is quantized where a dense one is needed");
    const st::TensorView v = st_view(e);
    const std::size_t n = static_cast<std::size_t>(v.numel());
    std::vector<float> h(n);
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(h.data(), v.data, n * sizeof(float));
    } else if (v.dtype == st::Dtype::F16 || v.dtype == st::Dtype::BF16) {
        const bool f16 = v.dtype == st::Dtype::F16;
        for (std::size_t i = 0; i < n; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, v.data + i * sizeof(uint16_t), sizeof(uint16_t));
            h[i] = f16 ? bt::fp16_bits_to_fp32(bits) : bt::bf16_bits_to_fp32(bits);
        }
    } else {
        fail("tensor '" + v.name + "' has an unsupported dtype");
    }
    return h;
}

bt::Tensor Loader::dequant(const bt::Tensor& raw, const std::string& n) const {
    bt::Tensor f16;
    switch (raw.dtype) {
        case bt::Dtype::Q8_0: bt::dequant_q8_0_to_fp16(raw, f16); break;
        case bt::Dtype::Q4_K: bt::dequant_q4k_to_fp16(raw, f16); break;
        case bt::Dtype::Q6_K: bt::dequant_q6k_to_fp16(raw, f16); break;
        default: fail("tensor '" + n + "': no dequantization for its type (Q4_K / Q6_K / Q8_0 are)");
    }
    if (dt_ == bt::Dtype::FP16) return f16;
    bt::Tensor out;
    bt::cast(f16, out, dt_);
    return out;
}

}  // namespace impl

using namespace impl;

void Model::Impl::build(const HfConfig& cfg, const Tensors& t, const LoadOptions& opts, Config& out_cfg) {
    if (Hybrid::detect(cfg, t)) {
        hy = Hybrid::build(cfg, t, opts, a, out_cfg);
        dev = hy->dev;
        dt = hy->dt;
        return;
    }
    const Layout L = read_layout(t, opts.stack);
    std::string roots[4];
    a = read_arch(cfg, t, L, roots, opts);
    dev = bt::default_device();
    dt = brolm::compute_dtype();
    if (opts.bf16 && dev.is_gpu()) dt = bt::Dtype::BF16;
    if (a.pos == PosKind::Rope) {
        inv_freq = inv_freqs(a, cfg);
        if (t.rope_freqs) {
            // llama.cpp stores Llama 3's frequency scaling as divisors.
            if (t.rope_freqs->dtype != bt::Dtype::FP32 || t.rope_freqs->numel != static_cast<int64_t>(inv_freq.size())) {
                fail("GGUF rope_freqs must be head_dim / 2 FP32 values");
            }
            for (std::size_t i = 0; i < inv_freq.size(); ++i) {
                float div = 1.0f;
                std::memcpy(&div, t.rope_freqs->data + i * sizeof(float), sizeof(float));
                inv_freq[i] /= div;
            }
        }
    }

    const bool conv1d = a.model_type == "gpt2";
    const Loader ld(t, dt, conv1d);
    const int H = a.hidden, HD = a.head_dim, QD = a.n_q * HD, KD = a.n_kv * HD, F = a.intermediate;
    const float plus = a.norm_plus_one ? 1.0f : 0.0f;

    auto load_norm = [&](const std::string& base, int len, Norm& n) {
        n.gamma = ld.vec(base + ".weight", len, plus);
        if (a.norm == NormKind::Layer) {
            if (t.find(base + ".bias")) n.beta = ld.vec(base + ".bias", len);
            else n.beta = bt::Tensor::zeros_on(dev, len, 1, dt);
        }
    };
    // Rows `sel` of the (total, in) projection `base` (and of its bias).
    auto load_lin = [&](const std::string& base, int total, int in, const std::vector<int32_t>& sel, Lin& l) {
        l.W = ld.mat_rows(base + ".weight", total, in, sel, /*transpose=*/true, /*keep_quant=*/true);
        if (t.find(base + ".bias")) l.b = ld.mat_rows(base + ".bias", total, 1, sel);
    };

    a.vocab_size = static_cast<int>(ld.view(roots[0] + ".weight").shape[0]);
    out_cfg.vocab_size = a.vocab_size;
    const std::string embed_name = roots[0] + ".weight";
    embed = ld.mat(embed_name, a.vocab_size, H);
    if (a.pos == PosKind::Learned) {
        const Entry& pv = ld.view(roots[1] + ".weight");
        pos_embed = ld.mat(roots[1] + ".weight", static_cast<int>(pv.shape[0]), H);
        a.max_positions = static_cast<int>(pv.shape[0]) - a.position_offset;
    } else if (a.pos == PosKind::Sinusoidal) {
        // M2M100's table: row p is [sin(p f_j) | cos(p f_j)], f_j = 10000^(-j / (half - 1)).
        const int rows = a.max_positions + a.position_offset, half = H / 2;
        const double step = std::log(10000.0) / std::max(1, half - 1);
        std::vector<float> tab(static_cast<std::size_t>(rows) * H, 0.0f);
        for (int p = 0; p < rows; ++p)
            for (int j = 0; j < half; ++j) {
                const double ang = p * std::exp(-j * step);
                tab[static_cast<std::size_t>(p) * H + j] = static_cast<float>(std::sin(ang));
                tab[static_cast<std::size_t>(p) * H + half + j] = static_cast<float>(std::cos(ang));
            }
        const bt::Tensor f = bt::Tensor::from_host_on(dev, tab.data(), rows, H);
        bt::cast(f, pos_embed, dt);
    }
    if (a.causal && t.find("final_logits_bias")) logits_bias = ld.mat("final_logits_bias", 1, a.vocab_size);
    if (a.token_types) {
        const std::string tt = find_root(t, L, {"embeddings.token_type_embeddings"}) + ".weight";
        type_row = row_slice(ld.mat(tt, static_cast<int>(ld.view(tt).shape[0]), H), 0, 1);
    }
    if (a.embed_norm) load_norm(roots[3], H, embed_norm);
    if (a.final_norm) load_norm(roots[2], H, final_norm);
    if (a.causal || a.has_lm_head) {
        const char* head_name = t.find("lm_head.weight") ? "lm_head.weight"
                                : t.find("embed_out.weight") ? "embed_out.weight" : nullptr;
        if (head_name) lm_head = ld.mat(head_name, a.vocab_size, H, false, /*keep_quant=*/true);
        else if (ld.view(embed_name).quant()) lm_head = ld.mat(embed_name, a.vocab_size, H, false, true);
        else lm_head = embed;
    }

    // RoPE's rotate_half order -> brotensor's interleaved pairs, except where
    // llama.cpp's converter already stored the pairs interleaved (its "llama"
    // rope: LLaMA / Mistral GGUFs).
    const bool rope = a.pos == PosKind::Rope;
    const bool interleaved = t.gguf_arch == "llama" || t.gguf_arch == "mistral3";
    const bool permute = rope && !interleaved;
    const std::vector<int32_t> q_perm = rope_rows(a.n_q, HD);
    const std::vector<int32_t> k_perm = rope_rows(a.n_kv, HD);
    const std::vector<int32_t> hd_perm = rope_rows(1, HD);

    layers.resize(static_cast<std::size_t>(a.layers));
    for (int i = 0; i < a.layers; ++i) {
        LayerW& lw = layers[static_cast<std::size_t>(i)];
        lw.window = a.layer_window[static_cast<std::size_t>(i)];
        const std::string p = L.layer_prefix + std::to_string(i) + ".";
        auto has = [&](Role r) { return !L.suffix[r].empty(); };
        auto nm = [&](Role r) { return p + L.suffix[r]; };

        // Norms by placement.
        if (has(R_ATTN_NORM)) load_norm(nm(R_ATTN_NORM), H, lw.attn_in);
        if (has(R_ATTN_RES_NORM)) load_norm(nm(R_ATTN_RES_NORM), H, lw.attn_res);
        if (has(R_MLP_RES_NORM)) load_norm(nm(R_MLP_RES_NORM), H, lw.mlp_res);
        if (a.placement == Placement::Sandwich) {
            if (has(R_POST_ATTN)) load_norm(nm(R_POST_ATTN), H, lw.attn_out);
            if (has(R_PRE_FF)) load_norm(nm(R_PRE_FF), H, lw.mlp_in);
            if (has(R_POST_FF)) load_norm(nm(R_POST_FF), H, lw.mlp_out);
        } else {
            if (has(R_POST_ATTN)) load_norm(nm(R_POST_ATTN), H, lw.mlp_in);
            if (has(R_MLP_NORM)) load_norm(nm(R_MLP_NORM), H, lw.mlp_in);
        }

        // Attention projections: separate, or one fused [q; k; v].
        const std::vector<int32_t>* qp = permute ? &q_perm : nullptr;
        const std::vector<int32_t>* kp = permute ? &k_perm : nullptr;
        if (has(R_QKV)) {
            const int T = QD + 2 * KD;
            load_lin(nm(R_QKV), T, H, rows_of(0, QD, qp), lw.q);
            load_lin(nm(R_QKV), T, H, rows_of(QD, KD, kp), lw.k);
            load_lin(nm(R_QKV), T, H, rows_of(QD + KD, KD), lw.v);
        } else {
            load_lin(nm(R_Q), QD, H, rows_of(0, QD, qp), lw.q);
            load_lin(nm(R_K), KD, H, rows_of(0, KD, kp), lw.k);
            load_lin(nm(R_V), KD, H, rows_of(0, KD), lw.v);
        }
        load_lin(nm(R_O), H, QD, rows_of(0, H), lw.o);
        if (a.cross_attn) {
            if (has(R_X_NORM)) load_norm(nm(R_X_NORM), H, lw.x_in);
            load_lin(nm(R_XQ), QD, H, rows_of(0, QD), lw.xq);
            load_lin(nm(R_XK), KD, H, rows_of(0, KD), lw.xk);
            load_lin(nm(R_XV), KD, H, rows_of(0, KD), lw.xv);
            load_lin(nm(R_XO), H, QD, rows_of(0, H), lw.xo);
        }
        if (a.qk_norm) {
            load_norm(nm(R_Q_NORM), HD, lw.q_norm);
            load_norm(nm(R_K_NORM), HD, lw.k_norm);
            if (permute) {
                for (Norm* n : {&lw.q_norm, &lw.k_norm}) {
                    n->gamma = gather(n->gamma, hd_perm);
                    if (n->beta.size()) n->beta = gather(n->beta, hd_perm);
                }
            }
        }
        if (a.query_scale != 1.0f) {
            // Fold the extra query scale into what q is last linear in; a
            // quantized q projection scales q at run time instead.
            if (a.qk_norm) {
                bt::scale_inplace(lw.q_norm.gamma, a.query_scale);
                if (lw.q_norm.beta.size()) bt::scale_inplace(lw.q_norm.beta, a.query_scale);
            } else if (bt::dtype_is_quant(lw.q.W.dtype)) {
                q_scale = a.query_scale;
            } else {
                bt::scale_inplace(lw.q.W, a.query_scale);
                if (lw.q.b.size()) bt::scale_inplace(lw.q.b, a.query_scale);
            }
        }

        // MLP.
        if (has(R_GATE_UP)) {
            load_lin(nm(R_GATE_UP), 2 * F, H, rows_of(0, F), lw.gate);
            load_lin(nm(R_GATE_UP), 2 * F, H, rows_of(F, F), lw.up);
            load_lin(nm(R_DOWN), H, F, rows_of(0, H), lw.down);
        } else if (a.gated) {
            load_lin(nm(R_GATE), F, H, rows_of(0, F), lw.gate);
            load_lin(nm(R_UP), F, H, rows_of(0, F), lw.up);
            load_lin(nm(R_DOWN), H, F, rows_of(0, H), lw.down);
        } else {
            load_lin(nm(R_FC1), F, H, rows_of(0, F), lw.fc1);
            load_lin(nm(R_FC2), H, F, rows_of(0, H), lw.fc2);
        }
    }
    bt::sync_all();
}

}  // namespace brolm::hf
