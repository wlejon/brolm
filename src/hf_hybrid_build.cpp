// brolm::hf's hybrid stack — reading the checkpoint: the config, the weights
// (norm gains folded to FP32, the rotary rows interleaved, the hyper-
// connection scales folded in, the experts uploaded as stored and quantized
// on the device), the host embedding tables.

#include "hf_hybrid.h"

#include <algorithm>
#include <cmath>

namespace brolm::hf {

using namespace impl;

namespace {

const st::TensorView& sv_of(const Entry& e) {
    if (!e.sv) fail("hybrid: tensor '" + e.name() + "' must come from safetensors");
    return *e.sv;
}

// FP32 copy of `n` elements from element `off` of an entry.
void copy_f32(const Entry& e, int64_t off, int64_t n, float* out) {
    const st::TensorView& v = sv_of(e);
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(out, v.data + off * 4, static_cast<std::size_t>(n) * 4);
        return;
    }
    if (v.dtype != st::Dtype::BF16 && v.dtype != st::Dtype::F16) fail("hybrid: tensor '" + v.name + "' is not F32/BF16/F16");
    const uint8_t* base = v.data + static_cast<std::size_t>(off) * sizeof(uint16_t);
    const bool is_bf16 = (v.dtype == st::Dtype::BF16);
    for (int64_t i = 0; i < n; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, base + static_cast<std::size_t>(i) * sizeof(uint16_t), sizeof(uint16_t));
        out[i] = is_bf16 ? bt::bf16_bits_to_fp32(bits) : bt::fp16_bits_to_fp32(bits);
    }
}

std::vector<int64_t> i64s(const Entry& e) {
    const st::TensorView& v = sv_of(e);
    if (v.dtype != st::Dtype::I64) fail("hybrid: tensor '" + v.name + "' is not I64");
    std::vector<int64_t> out(static_cast<std::size_t>(v.numel()));
    std::memcpy(out.data(), v.data, out.size() * sizeof(int64_t));
    return out;
}

std::size_t row_bytes(bt::Dtype q, int cols) {
    return static_cast<std::size_t>(cols / bt::dtype_block_size(q)) * bt::dtype_block_bytes(q);
}

struct Reader {
    const Tensors& t;
    std::string base;  // "model.language_model." or "model."
    bt::Device dev;
    bt::Dtype dt;
    bool q8 = false;        // dense matmuls at Q8_0
    bool q4_trunk = false;  // large trunk matmuls at Q4_K when cols >= 2048 && cols % 256 == 0

    const Entry& e(const std::string& n) const {
        const Entry* x = t.find(n);
        if (!x) fail("hybrid: missing tensor '" + n + "'");
        return *x;
    }
    const Entry& L(int i, const std::string& n) const { return e(base + "layers." + std::to_string(i) + "." + n); }

    std::vector<float> f32(const Entry& x, int64_t expect) const {
        if (x.numel() != expect) fail("hybrid: tensor '" + x.name() + "' has " + std::to_string(x.numel()) + " elements, expected " + std::to_string(expect));
        std::vector<float> h(static_cast<std::size_t>(expect));
        copy_f32(x, 0, expect, h.data());
        return h;
    }
    // A gain vector as FP32, + `add`, in `perm`'s order when given (repeated per block).
    bt::Tensor gain(const Entry& x, int len, float add, const std::vector<int32_t>* perm = nullptr) const {
        std::vector<float> h = f32(x, len);
        for (float& v : h) v += add;
        if (perm) {
            std::vector<float> p(h.size());
            for (std::size_t i = 0; i < p.size(); ++i) p[i] = h[static_cast<std::size_t>((*perm)[i])];
            h.swap(p);
        }
        return bt::Tensor::from_host_on(dev, h.data(), len, 1);
    }
    // A matmul weight from host rows: Q4_K (when `prefer_q4 && q4_trunk`), Q8_0 when `q8`, else compute dtype.
    bt::Tensor matmul(const std::vector<float>& h, int rows, int cols, bool allow_q8 = true,
                      bool prefer_q4 = false) const {
        bt::Tensor f = bt::Tensor::from_host_on(dev, h.data(), rows, cols), out;
        if (prefer_q4 && q4_trunk && allow_q8 && cols >= 2048 && cols % 256 == 0)
            bt::quantize_gguf(f, bt::Dtype::Q4_K, out);
        else if (q8 && allow_q8 && cols % 32 == 0) bt::quantize_gguf(f, bt::Dtype::Q8_0, out);
        else bt::cast(f, out, dt);
        return out;
    }
    // Rows `sel` of (rows, cols) entry x, scaled.
    bt::Tensor mm(const Entry& x, int rows, int cols, const std::vector<int32_t>* sel = nullptr, float scale = 1.0f,
                  bool allow_q8 = true, bool prefer_q4 = false) const {
        std::vector<float> h = f32(x, static_cast<int64_t>(rows) * cols);
        if (scale != 1.0f)
            for (float& v : h) v *= scale;
        if (!sel) return matmul(h, rows, cols, allow_q8, prefer_q4);
        std::vector<float> o(sel->size() * static_cast<std::size_t>(cols));
        for (std::size_t i = 0; i < sel->size(); ++i)
            std::memcpy(o.data() + i * cols, h.data() + static_cast<std::size_t>((*sel)[i]) * cols, cols * sizeof(float));
        return matmul(o, static_cast<int>(sel->size()), cols, allow_q8, prefer_q4);
    }
    void append_rows(std::vector<float>& dst, const std::vector<float>& h, int cols,
                     const std::vector<int32_t>* sel = nullptr) const {
        if (!sel) {
            dst.insert(dst.end(), h.begin(), h.end());
            return;
        }
        const std::size_t base = dst.size();
        dst.resize(base + sel->size() * static_cast<std::size_t>(cols));
        for (std::size_t i = 0; i < sel->size(); ++i)
            std::memcpy(dst.data() + base + i * static_cast<std::size_t>(cols),
                        h.data() + static_cast<std::size_t>((*sel)[i]) * static_cast<std::size_t>(cols),
                        static_cast<std::size_t>(cols) * sizeof(float));
    }
    bt::Tensor plain(const Entry& x, int rows, int cols) const {
        std::vector<float> h = f32(x, static_cast<int64_t>(rows) * cols);
        return bt::Tensor::from_host_on(dev, h.data(), rows, cols);
    }

    // The experts' (E, N, K) weight with the shared expert's rows `shared`
    // (N of them, from one or two entries) appended as expert E, quantized.
    bt::Tensor experts(const Entry& x, int E, int N, int K, const std::vector<const Entry*>& shared) const {
        if (x.numel() != static_cast<int64_t>(E) * N * K) fail("hybrid: tensor '" + x.name() + "' has the wrong size");
        const bt::Dtype q = K % 256 == 0 ? bt::Dtype::Q4_K : bt::Dtype::Q8_0;
        if (K % 32 != 0) fail("hybrid: expert rows of " + std::to_string(K) + " are not whole Q8_0 blocks");
        const std::size_t rb = row_bytes(q, K);
        bt::Tensor out = bt::Tensor::empty_on(dev, (E + 1) * N, K, q);
        // rows [r0, r0 + n) of `out` from an entry's raw rows, quantized on the device
        auto put = [&](const Entry& src, int r0, int n) {
            const st::TensorView& v = sv_of(src);
            bt::Tensor dst = bt::Tensor::view(dev, static_cast<uint8_t*>(out.data) + r0 * rb, n, K, q);
            if (!dev.is_gpu()) {  // the CPU quantizes FP32 only
                std::vector<float> h = f32(src, static_cast<int64_t>(n) * K);
                bt::quantize_gguf(bt::Tensor::from_host_on(dev, h.data(), n, K), q, dst);
                return;
            }
            const bt::Dtype sd = v.dtype == st::Dtype::BF16  ? bt::Dtype::BF16
                                 : v.dtype == st::Dtype::F16 ? bt::Dtype::FP16
                                                             : bt::Dtype::FP32;
            const bt::Tensor raw = bt::Tensor::from_raw_bytes_on(dev, v.data, n, K, sd, v.nbytes);
            bt::quantize_gguf(raw, q, dst);
        };
        put(x, 0, E * N);
        int at = E * N;
        for (const Entry* s : shared) {
            put(*s, at, static_cast<int>(s->numel() / K));
            at += static_cast<int>(s->numel() / K);
        }
        if (at != (E + 1) * N) fail("hybrid: the shared expert's width differs from the experts'");
        return out;
    }
};

// HF's rotate_half over the first `rot` dims of each head -> brotensor's
// interleaved pairs; the rest of the head in place.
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

int ival(const json::Value* v, int def) {
    if (!v) return def;
    if (v->is_number()) return static_cast<int>(v->as_number());
    if (v->is_array() && !v->as_array().empty()) return static_cast<int>(v->as_array()[0].as_number());
    return def;
}

}  // namespace

bool Hybrid::detect(const HfConfig& cfg, const Tensors& t) {
    (void)t;
    return cfg.get({"hc_count"}) != nullptr && cfg.get({"layer_types"}) != nullptr;
}

std::unique_ptr<Hybrid> Hybrid::build(const HfConfig& cfg, const Tensors& t, const LoadOptions& opts,
                                      Arch& arch, Model::Config& out_cfg) {
    auto y = std::make_unique<Hybrid>();
    HyArch& a = y->a;
    Reader rd{t, t.find("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.",
              bt::default_device(), brolm::compute_dtype()};
    y->dev = rd.dev;
    y->dt = rd.dt;

    a.H = cfg.integer({"hidden_size"}, 0);
    a.layers = cfg.integer({"num_hidden_layers"}, 0);
    a.vocab = cfg.integer({"vocab_size"}, 0);
    a.eps = static_cast<float>(cfg.num({"rms_norm_eps"}, 1e-6));
    a.S = cfg.integer({"hc_count"}, 0);
    a.lowrank = cfg.integer({"hc_lowrank"}, 0);
    a.n_q = cfg.integer({"num_attention_heads"}, 0);
    a.n_kv = cfg.integer({"num_key_value_heads"}, a.n_q);
    a.hd = cfg.integer({"head_dim"}, a.n_q ? a.H / a.n_q : 0);
    const json::Value* rp = cfg.get({"rope_parameters"});
    auto rnum = [&](const char* k, double def) {
        if (rp && rp->find(k) && rp->find(k)->is_number()) return rp->find(k)->as_number();
        return cfg.num({k}, def);
    };
    a.theta = static_cast<float>(rnum("rope_theta", 10000.0));
    a.rot = static_cast<int>(a.hd * rnum("partial_rotary_factor", 1.0));
    a.ix_heads = cfg.integer({"indexer_n_heads"}, 0);
    a.ix_hd = cfg.integer({"indexer_head_dim"}, 0);
    a.ix_budget = cfg.integer({"indexer_budget"}, 0);
    a.ix_ratio = cfg.integer({"indexer_compress_ratio"}, 1);
    a.lk_heads = cfg.integer({"linear_num_key_heads"}, 0);
    a.lv_heads = cfg.integer({"linear_num_value_heads"}, 0);
    a.lk_dim = cfg.integer({"linear_key_head_dim"}, 0);
    a.lv_dim = cfg.integer({"linear_value_head_dim"}, 0);
    a.conv_k = cfg.integer({"linear_conv_kernel_dim"}, 4);
    const std::string gate_act = cfg.str({"output_gate_type"}, cfg.str({"hidden_act"}, "silu"));
    a.norm_gate_sigmoid = gate_act == "sigmoid";
    a.E = cfg.integer({"num_experts"}, 0);
    a.topk = cfg.integer({"num_experts_per_tok"}, 0);
    a.inter = cfg.integer({"moe_intermediate_size"}, 0);
    a.norm_topk = cfg.flag({"norm_topk_prob"}, true);
    a.ngram = cfg.integer({"ngram_size"}, 0);
    a.heads_per_ngram = cfg.integer({"heads_per_ngram"}, 0);
    a.ple_dim = cfg.integer({"ple_embed_dim"}, a.H);
    a.ple_conv_k = cfg.integer({"ple_conv_kernel_size"}, 4);
    a.eos = ival(cfg.get({"eos_token_id"}), -1);
    if (cfg.integer({"shared_expert_intermediate_size"}, a.inter) != a.inter)
        fail("hybrid: the shared expert's width must equal the experts'");
    if (a.H <= 0 || a.layers <= 0 || a.S <= 1 || a.E <= 0 || a.topk <= 0 || a.rot % 2 != 0)
        fail("hybrid: config.json lacks the hybrid's sizes");
    const auto& lt = cfg.get({"layer_types"})->as_array();
    if (static_cast<int>(lt.size()) < a.layers) fail("hybrid: layer_types is shorter than num_hidden_layers");
    for (int i = 0; i < a.layers; ++i) {
        const std::string k = lt[static_cast<std::size_t>(i)].as_string();
        if (k != "linear_attention" && k != "full_attention" && k != "indexed_attention")
            fail("hybrid: unknown layer type '" + k + "'");
        a.full.push_back(k != "linear_attention");
    }
    if (const json::Value* pl = cfg.get({"ple_layer_ids"}))
        for (const auto& v : pl->as_array()) a.ple_layers.push_back(static_cast<int>(v.as_number()) - 1);

    int64_t params = 0;
    for (const auto& [n, e] : t.by_name) params += e.numel();
    rd.q8 = params > 8'000'000'000LL;
    rd.q4_trunk = opts.q4_trunk && rd.q8;

    const int H = a.H, S = a.S, SH = S * H, R = a.lowrank, HD = a.hd;
    y->embed = &sv_of(rd.e(rd.base + "embed_tokens.weight"));
    if (y->embed->numel() != static_cast<int64_t>(a.vocab) * H) fail("hybrid: embed_tokens is not (vocab, hidden)");
    // Keep lm_head at Q8_0 (passes >=93% Top-1 / <0.07 KL gate vs Q8_0 baseline).
    y->lm_head = rd.mm(rd.e("lm_head.weight"), a.vocab, H);

    auto load_hc = [&](const std::string& p, HyLayer::Hc& hc, bool inject) {
        hc.gamma = rd.gain(rd.e(p + "hc_norm.weight"), SH, 1.0f);
        hc.down = rd.mm(rd.e(p + "input_mix_weight_down.weight"), R, SH, nullptr, 1.0f / S);
        hc.up = rd.mm(rd.e(p + "input_mix_weight_up.weight"), SH, R);
        if (inject) hc.inject = rd.mm(rd.e(p + "block_inject_weight.weight"), S, SH, nullptr, 1.0f / S, false);
    };
    load_hc(rd.base + "hyper_connection_mixer.", y->mixer, false);

    const std::vector<int32_t> hd_perm = rot_rows(1, HD, a.rot, HD, 0);
    std::vector<int32_t> q_rows, g_rows;
    for (int h = 0; h < a.n_q; ++h) {
        for (int32_t r : rot_rows(1, HD, a.rot, HD, h * 2 * HD)) q_rows.push_back(r);
        for (int j = 0; j < HD; ++j) g_rows.push_back(h * 2 * HD + HD + j);
    }
    const std::vector<int32_t> k_rows = rot_rows(a.n_kv, HD, a.rot, HD, 0);
    std::vector<int32_t> ix_perm, ixq_rows, ixk_rows;
    if (a.ix_heads > 0) {
        if (cfg.integer({"indexer_kv_heads"}, 1) != 1) fail("hybrid: the QSA indexer must have one key head");
        if (a.ix_hd > HD || a.rot > a.ix_hd || a.ix_ratio < 1 || a.ix_budget % a.ix_ratio != 0 ||
            a.ix_budget + a.ix_ratio - 1 > 4096)
            fail("hybrid: unsupported QSA indexer sizes");
        ix_perm = rot_rows(1, a.ix_hd, a.rot, a.ix_hd, 0);
        ixq_rows = rot_rows(a.ix_heads, a.ix_hd, a.rot, a.ix_hd, 0);
        ixk_rows = rot_rows(1, a.ix_hd, a.rot, a.ix_hd, a.ix_heads * a.ix_hd);
        std::vector<float> m(static_cast<std::size_t>(a.ix_hd) * a.ix_ratio * a.ix_hd, 0.0f);
        for (int r = 0; r < a.ix_hd; ++r)
            for (int o = 0; o < a.ix_ratio; ++o)
                m[static_cast<std::size_t>(r) * a.ix_ratio * a.ix_hd + o * a.ix_hd + r] = 1.0f / a.ix_ratio;
        y->ix_mean = rd.matmul(m, a.ix_hd, a.ix_ratio * a.ix_hd, false);
    }

    y->layers.resize(static_cast<std::size_t>(a.layers));
    for (int i = 0; i < a.layers; ++i) {
        HyLayer& lw = y->layers[static_cast<std::size_t>(i)];
        const std::string p = rd.base + "layers." + std::to_string(i) + ".";
        lw.full = a.full[static_cast<std::size_t>(i)];
        load_hc(p + "attn_hyper_connection.", lw.ahc, true);
        load_hc(p + "mlp_hyper_connection.", lw.mhc, true);
        if (lw.full) {
            const int QD = a.n_q * HD, KVD = a.n_kv * HD, IX = a.ix_heads > 0 ? a.ix_hd : 0;
            std::vector<float> stk;
            stk.reserve(static_cast<std::size_t>(2 * QD + 2 * KVD + IX) * static_cast<std::size_t>(H));
            const std::vector<float> qh = rd.f32(rd.L(i, "self_attn.q_proj.weight"), static_cast<int64_t>(2 * QD) * H);
            rd.append_rows(stk, qh, H, &q_rows);
            rd.append_rows(stk, qh, H, &g_rows);
            rd.append_rows(stk, rd.f32(rd.L(i, "self_attn.k_proj.weight"), static_cast<int64_t>(KVD) * H), H, &k_rows);
            rd.append_rows(stk, rd.f32(rd.L(i, "self_attn.v_proj.weight"), static_cast<int64_t>(KVD) * H), H);
            if (a.ix_heads > 0) {
                const int total = (a.ix_heads + 1) * IX;
                const std::vector<float> ih =
                    rd.f32(rd.L(i, "self_attn.indexer.index_qk_proj.weight"), static_cast<int64_t>(total) * H);
                rd.append_rows(stk, ih, H, &ixk_rows);
                std::vector<float> iq;
                rd.append_rows(iq, ih, H, &ixq_rows);
                lw.ix_q = rd.matmul(iq, a.ix_heads * IX, H);
                lw.ix_qn = rd.gain(rd.L(i, "self_attn.indexer.q_layernorm.weight"), IX, 1.0f, &ix_perm);
                lw.ix_kn = rd.gain(rd.L(i, "self_attn.indexer.k_layernorm.weight"), IX, 1.0f, &ix_perm);
            }
            lw.qgkvi = rd.matmul(stk, 2 * QD + 2 * KVD + IX, H, true, true);
            lw.o = rd.mm(rd.L(i, "self_attn.o_proj.weight"), H, QD, nullptr, 1.0f, true, true);
            lw.q_norm = rd.gain(rd.L(i, "self_attn.q_norm.weight"), HD, 1.0f, &hd_perm);
            lw.k_norm = rd.gain(rd.L(i, "self_attn.k_norm.weight"), HD, 1.0f, &hd_perm);
        } else {
            const int KD = a.lk_heads * a.lk_dim, VD = a.lv_heads * a.lv_dim, C = 2 * KD + VD;
            std::vector<float> qkvz = rd.f32(rd.L(i, "linear_attn.in_proj_qkv.weight"), static_cast<int64_t>(C) * H);
            rd.append_rows(qkvz, rd.f32(rd.L(i, "linear_attn.in_proj_z.weight"), static_cast<int64_t>(VD) * H), H);
            lw.qkvz = rd.matmul(qkvz, C + VD, H, true, true);
            std::vector<float> ab =
                rd.f32(rd.L(i, "linear_attn.in_proj_a.weight"), static_cast<int64_t>(a.lv_heads) * H);
            rd.append_rows(ab, rd.f32(rd.L(i, "linear_attn.in_proj_b.weight"), static_cast<int64_t>(a.lv_heads) * H),
                           H);
            lw.ab = rd.matmul(ab, 2 * a.lv_heads, H, false);
            std::vector<float> abb = rd.f32(rd.L(i, "linear_attn.dt_bias"), a.lv_heads);
            abb.resize(static_cast<std::size_t>(2 * a.lv_heads), 0.0f);
            bt::Tensor db = bt::Tensor::from_host_on(rd.dev, abb.data(), 2 * a.lv_heads, 1);
            bt::cast(db, lw.ab_bias, y->dt);
            lw.out = rd.mm(rd.L(i, "linear_attn.out_proj.weight"), H, VD, nullptr, 1.0f, true, true);
            lw.conv = rd.plain(rd.L(i, "linear_attn.conv1d.weight"), C, a.conv_k);
            lw.A_log = rd.plain(rd.L(i, "linear_attn.A_log"), a.lv_heads, 1);
            lw.norm = rd.gain(rd.L(i, "linear_attn.norm.weight"), a.lv_dim, 0.0f);
        }
        {
            std::vector<float> r = rd.f32(rd.L(i, "mlp.gate.weight"), static_cast<int64_t>(a.E) * H);
            const std::vector<float> sg = rd.f32(rd.L(i, "mlp.shared_expert_gate.weight"), H);
            r.insert(r.end(), sg.begin(), sg.end());
            lw.router = rd.matmul(r, a.E + 1, H, false);
            lw.gate_up = rd.experts(rd.L(i, "mlp.experts.gate_up_proj"), a.E, 2 * a.inter, H,
                                    {&rd.L(i, "mlp.shared_expert.gate_proj.weight"),
                                     &rd.L(i, "mlp.shared_expert.up_proj.weight")});
            lw.down = rd.experts(rd.L(i, "mlp.experts.down_proj"), a.E, H, a.inter,
                                 {&rd.L(i, "mlp.shared_expert.down_proj.weight")});
        }
        if (std::find(a.ple_layers.begin(), a.ple_layers.end(), i) != a.ple_layers.end()) {
            HyPle pl;
            const std::string pp = "ple.";
            const int P = a.ple_dim;
            pl.key = rd.mm(rd.L(i, pp + "key_proj.weight"), SH, P, nullptr, 1.0f, true, true);
            pl.value = rd.mm(rd.L(i, pp + "value_proj.weight"), H, P, nullptr, 1.0f, true, true);
            pl.norm_key = rd.gain(rd.L(i, pp + "norm_key.weight"), SH, 1.0f);
            pl.norm_query = rd.gain(rd.L(i, pp + "norm_query.weight"), SH, 1.0f);
            pl.norm_conv = rd.gain(rd.L(i, pp + "norm_conv.weight"), SH, 1.0f);
            pl.conv = rd.plain(rd.L(i, pp + "conv1d.weight"), SH, a.ple_conv_k);
            HyNgram& ng = pl.ng;
            ng.mult = i64s(rd.L(i, pp + "ple_embedding.layer_multipliers"));
            ng.vsize = i64s(rd.L(i, pp + "ple_embedding.ngram_heads_vocab_sizes"));
            ng.offset = i64s(rd.L(i, pp + "ple_embedding.ngram_heads_offsets"));
            const int heads = (a.ngram - 1) * a.heads_per_ngram;
            if (static_cast<int>(ng.mult.size()) != a.ngram || static_cast<int>(ng.vsize.size()) != heads ||
                static_cast<int>(ng.offset.size()) != heads || heads <= 0 || P % heads != 0)
                fail("hybrid: the PLE n-gram tables disagree with config.json");
            ng.head_dim = P / heads;
            for (int sh = 0;; ++sh) {
                const Entry* se = t.find(p + pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(sh) + ".weight");
                if (!se) {
                    if (sh == 0) {
                        se = t.find(p + pp + "ple_embedding.ngram_embedding.weight");
                        if (!se) fail("hybrid: no PLE n-gram embedding in layer " + std::to_string(i));
                    } else {
                        break;
                    }
                }
                const st::TensorView& v = sv_of(*se);
                if ((v.dtype != st::Dtype::BF16 && v.dtype != st::Dtype::F32) || v.shape.size() != 2 ||
                    v.shape[1] != ng.head_dim || (!ng.shard.empty() && ng.f32 != (v.dtype == st::Dtype::F32)))
                    fail("hybrid: the PLE n-gram embedding must be BF16 or F32 rows of the head width");
                ng.f32 = v.dtype == st::Dtype::F32;
                ng.shard.push_back(v.data);
                ng.shard_rows.push_back(v.shape[0]);
                if (!t.find(p + pp + "ple_embedding.ngram_embedding.shard_0.weight")) break;
            }
            lw.ple = static_cast<int>(y->ple.size());
            y->ple.push_back(std::move(pl));
        }
    }

    y->inv_freq.assign(static_cast<std::size_t>(HD / 2), 0.0f);
    for (int i = 0; i < a.rot / 2; ++i)
        y->inv_freq[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(a.theta), -2.0 * i / a.rot));
    // M-RoPE, interleaved: t h w t h w ... while h and w have frequencies
    // left of their mrope_section counts, then t.
    y->rope_axis.assign(y->inv_freq.size(), 0);
    if (const json::Value* sec = rp ? rp->find("mrope_section") : nullptr; sec && sec->is_array()) {
        const auto& n = sec->as_array();
        const json::Value* il = rp->find("mrope_interleaved");
        if (n.size() != 3 || !il || !il->is_bool() || !il->as_bool())
            fail("hybrid: mrope_section must be three interleaved counts");
        for (int ax = 1; ax < 3; ++ax)
            for (int k = 0; k < static_cast<int>(n[static_cast<std::size_t>(ax)].as_number()); ++k) {
                if (3 * k + ax >= a.rot / 2) fail("hybrid: mrope_section has more frequencies than are turned");
                y->rope_axis[static_cast<std::size_t>(3 * k + ax)] = ax;
            }
    }

    arch.model_type = cfg.str({"model_type"});
    if (const json::Value* ar = cfg.root.find("architectures"); ar && ar->is_array() && !ar->as_array().empty())
        arch.architecture = ar->as_array()[0].as_string();
    arch.causal = true;
    arch.vocab_size = a.vocab;
    arch.hidden = H;
    arch.intermediate = a.inter;
    arch.layers = a.layers;
    arch.n_q = a.n_q;
    arch.n_kv = a.n_kv;
    arch.head_dim = HD;
    arch.eps = a.eps;
    arch.norm_plus_one = true;
    arch.final_norm = false;
    arch.pos = PosKind::Rope;
    arch.rope_theta = a.theta;
    arch.qk_norm = true;
    arch.has_lm_head = true;
    arch.layer_prefix = rd.base + "layers.";
    arch.layer_window.assign(static_cast<std::size_t>(a.layers), 0);
    arch.max_positions = cfg.integer({"max_position_embeddings"}, 0);
    out_cfg.vocab_size = a.vocab;
    bt::sync_all();
    return y;
}

}  // namespace brolm::hf
