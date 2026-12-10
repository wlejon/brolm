// Tests for brolm::hf speculative verification rollback (Hybrid::truncate),
// forward_last(..., &hidden), lookup_token_embeds, and slice_lm_head.

#include "brolm/hf.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;

namespace {

int g_fails = 0;

void check(bool ok, const char* what, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, what);
        ++g_fails;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

struct Rng {
    uint64_t s = 0x123456789abcdef0ULL;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float f(float scale = 0.08f) {
        return (static_cast<float>(next() & 0xffffff) / static_cast<float>(0x1000000) * 2.0f - 1.0f) * scale;
    }
};

struct BufStore {
    std::vector<std::vector<float>> f32s;
    std::vector<std::vector<int64_t>> i64s;
    std::vector<st::WriteEntry> entries;

    void add_f32(const std::string& name, std::vector<int64_t> shape, Rng& rng, float scale = 0.08f) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        f32s.emplace_back(static_cast<std::size_t>(n));
        for (float& v : f32s.back()) v = rng.f(scale);
        entries.push_back({name, st::Dtype::F32, std::move(shape), f32s.back().data(), f32s.back().size() * 4});
    }
    void add_f32_const(const std::string& name, std::vector<int64_t> shape, float val) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        f32s.emplace_back(static_cast<std::size_t>(n), val);
        entries.push_back({name, st::Dtype::F32, std::move(shape), f32s.back().data(), f32s.back().size() * 4});
    }
    void add_i64(const std::string& name, std::vector<int64_t> vals) {
        i64s.push_back(std::move(vals));
        entries.push_back({name, st::Dtype::I64, {static_cast<int64_t>(i64s.back().size())}, i64s.back().data(),
                           i64s.back().size() * 8});
    }
};

// Build a minimal 2-layer Qwen4-style hybrid checkpoint (linear + full QSA + PLE)
// on disk in `dir`. Dimensions are multiples of 32 so Q8_0 / Q4_K / coopmat work cleanly.
void write_tiny_hybrid(const fs::path& dir) {
    fs::create_directories(dir);
    constexpr int H = 64, S = 2, SH = S * H, R = 16, V = 128;
    constexpr int n_q = 4, n_kv = 2, HD = 32;
    constexpr int ix_heads = 2, ix_hd = 32;
    constexpr int lk_h = 2, lv_h = 4, lk_d = 32, lv_d = 32, conv_k = 4;
    constexpr int KD = lk_h * lk_d, VD = lv_h * lv_d, C = 2 * KD + VD;
    constexpr int E = 4, inter = 64;
    constexpr int ngram = 3, hpn = 2, ple_hd = 8, ple_dim = (ngram - 1) * hpn * ple_hd, ple_conv_k = 4;

    {
        std::ofstream cfg(dir / "config.json");
        cfg << R"({
  "model_type": "qwen4_moe_text",
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "hidden_size": 64,
  "num_hidden_layers": 2,
  "vocab_size": 128,
  "rms_norm_eps": 1e-6,
  "hc_count": 2,
  "hc_lowrank": 16,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "rope_theta": 10000.0,
  "partial_rotary_factor": 0.5,
  "indexer_n_heads": 2,
  "indexer_kv_heads": 1,
  "indexer_head_dim": 32,
  "indexer_budget": 8,
  "indexer_compress_ratio": 4,
  "linear_num_key_heads": 2,
  "linear_num_value_heads": 4,
  "linear_key_head_dim": 32,
  "linear_value_head_dim": 32,
  "linear_conv_kernel_dim": 4,
  "output_gate_type": "sigmoid",
  "num_experts": 4,
  "num_experts_per_tok": 2,
  "moe_intermediate_size": 64,
  "shared_expert_intermediate_size": 64,
  "norm_topk_prob": true,
  "layer_types": ["linear_attention", "full_attention"],
  "ple_layer_ids": [1],
  "ngram_size": 3,
  "heads_per_ngram": 2,
  "ple_embed_dim": 32,
  "ple_conv_kernel_size": 4,
  "eos_token_id": 1,
  "max_position_embeddings": 1024
})";
    }

    Rng rng;
    BufStore bs;
    bs.f32s.reserve(256);
    bs.i64s.reserve(16);

    auto add_hc = [&](const std::string& p, bool inject) {
        bs.add_f32_const(p + "hc_norm.weight", {SH}, 0.0f);
        bs.add_f32(p + "input_mix_weight_down.weight", {R, SH}, rng);
        bs.add_f32(p + "input_mix_weight_up.weight", {SH, R}, rng);
        if (inject) bs.add_f32(p + "block_inject_weight.weight", {S, SH}, rng);
    };

    bs.add_f32("model.embed_tokens.weight", {V, H}, rng, 0.2f);
    bs.add_f32("lm_head.weight", {V, H}, rng, 0.1f);
    add_hc("model.hyper_connection_mixer.", false);

    for (int i = 0; i < 2; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        add_hc(p + "attn_hyper_connection.", true);
        add_hc(p + "mlp_hyper_connection.", true);
        if (i == 0) {
            bs.add_f32(p + "linear_attn.in_proj_qkv.weight", {C, H}, rng);
            bs.add_f32(p + "linear_attn.in_proj_z.weight", {VD, H}, rng);
            bs.add_f32(p + "linear_attn.in_proj_a.weight", {lv_h, H}, rng);
            bs.add_f32(p + "linear_attn.in_proj_b.weight", {lv_h, H}, rng);
            bs.add_f32(p + "linear_attn.out_proj.weight", {H, VD}, rng);
            bs.add_f32(p + "linear_attn.conv1d.weight", {C, conv_k}, rng);
            bs.add_f32_const(p + "linear_attn.A_log", {lv_h}, -0.5f);
            bs.add_f32_const(p + "linear_attn.dt_bias", {lv_h}, 0.1f);
            bs.add_f32_const(p + "linear_attn.norm.weight", {lv_d}, 1.0f);

            // PLE on layer 0 (1-based ple_layer_ids: [1])
            const std::string pp = p + "ple.";
            bs.add_f32(pp + "key_proj.weight", {SH, ple_dim}, rng);
            bs.add_f32(pp + "value_proj.weight", {H, ple_dim}, rng);
            bs.add_f32_const(pp + "norm_key.weight", {SH}, 0.0f);
            bs.add_f32_const(pp + "norm_query.weight", {SH}, 0.0f);
            bs.add_f32_const(pp + "norm_conv.weight", {SH}, 0.0f);
            bs.add_f32(pp + "conv1d.weight", {SH, ple_conv_k}, rng);
            bs.add_i64(pp + "ple_embedding.layer_multipliers", {1000003LL, 1000033LL, 1000037LL});
            bs.add_i64(pp + "ple_embedding.ngram_heads_vocab_sizes", {32, 32, 32, 32});
            bs.add_i64(pp + "ple_embedding.ngram_heads_offsets", {0, 32, 64, 96});
            bs.add_f32(pp + "ple_embedding.ngram_embedding.weight", {128, ple_hd}, rng, 0.1f);
        } else {
            bs.add_f32(p + "self_attn.q_proj.weight", {2 * n_q * HD, H}, rng);
            bs.add_f32(p + "self_attn.k_proj.weight", {n_kv * HD, H}, rng);
            bs.add_f32(p + "self_attn.v_proj.weight", {n_kv * HD, H}, rng);
            bs.add_f32(p + "self_attn.o_proj.weight", {H, n_q * HD}, rng);
            bs.add_f32_const(p + "self_attn.q_norm.weight", {HD}, 0.0f);
            bs.add_f32_const(p + "self_attn.k_norm.weight", {HD}, 0.0f);
            bs.add_f32(p + "self_attn.indexer.index_qk_proj.weight", {(ix_heads + 1) * ix_hd, H}, rng);
            bs.add_f32_const(p + "self_attn.indexer.q_layernorm.weight", {ix_hd}, 0.0f);
            bs.add_f32_const(p + "self_attn.indexer.k_layernorm.weight", {ix_hd}, 0.0f);
        }
        bs.add_f32(p + "mlp.gate.weight", {E, H}, rng);
        bs.add_f32(p + "mlp.shared_expert_gate.weight", {1, H}, rng);
        bs.add_f32(p + "mlp.experts.gate_up_proj", {E, 2 * inter, H}, rng);
        bs.add_f32(p + "mlp.experts.down_proj", {E, H, inter}, rng);
        bs.add_f32(p + "mlp.shared_expert.gate_proj.weight", {inter, H}, rng);
        bs.add_f32(p + "mlp.shared_expert.up_proj.weight", {inter, H}, rng);
        bs.add_f32(p + "mlp.shared_expert.down_proj.weight", {H, inter}, rng);
    }
    st::write_file((dir / "model.safetensors").string(), bs.entries);
}

std::vector<float> to_f32(const bt::Tensor& t) {
    bt::Tensor f;
    if (t.dtype == bt::Dtype::FP32) f = t.to(bt::Device::CPU);
    else {
        bt::Tensor tmp;
        bt::cast(t, tmp, bt::Dtype::FP32);
        f = tmp.to(bt::Device::CPU);
    }
    const float* p = f.host_f32();
    return std::vector<float>(p, p + f.size());
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

void test_hybrid_truncate_and_helpers() {
    const fs::path dir = fs::temp_directory_path() / "brolm_test_tiny_hybrid";
    fs::remove_all(dir);
    write_tiny_hybrid(dir);

    auto m = brolm::hf::Model::load(dir.string());
    CHECK(m->arch().hidden == 64);
    CHECK(m->arch().vocab_size == 128);

    // 1. Test forward_last(..., &hidden) matches forward(..., &hidden) on last logits and all hidden rows.
    const std::vector<int32_t> prompt = {5, 12, 37, 2, 99, 17, 44, 63, 8, 71, 22, 3, 19};
    bt::Tensor log_last, hid_last, log_all, hid_all;
    {
        auto s1 = m->make_state(128);
        m->forward_last(s1, prompt.data(), static_cast<int>(prompt.size()), log_last, &hid_last);
        auto s2 = m->make_state(128);
        m->forward(s2, prompt.data(), static_cast<int>(prompt.size()), log_all, &hid_all);
        CHECK(log_last.rows == 1 && log_last.cols == 128);
        CHECK(hid_last.rows == static_cast<int>(prompt.size()) && hid_last.cols == 64);
        const auto hl = to_f32(hid_last), ha = to_f32(hid_all);
        CHECK(max_abs_diff(hl, ha) < 1e-3f);
        const auto ll = to_f32(log_last), la = to_f32(log_all);
        std::vector<float> la_last(la.end() - 128, la.end());
        CHECK(max_abs_diff(ll, la_last) < 1e-3f);
    }

    // 2. Test Hybrid::truncate across every keep = 0..4 (covering QSA group boundaries + sparse > budget=8!)
    const std::vector<int32_t> spec_batch = {11, 25, 39, 53, 67};
    const std::vector<int32_t> cont = {88, 91, 4};
    for (int keep = 0; keep <= 4; ++keep) {
        auto s_ref = m->make_state(128);
        auto s_spec = m->make_state(128);

        bt::Tensor lr, hr, ls, hs;
        m->forward_last(s_ref, prompt.data(), static_cast<int>(prompt.size()), lr);
        if (keep > 0) m->forward(s_ref, spec_batch.data(), keep, lr);
        m->forward(s_ref, cont.data(), static_cast<int>(cont.size()), lr, &hr);

        m->forward_last(s_spec, prompt.data(), static_cast<int>(prompt.size()), ls);
        m->forward(s_spec, spec_batch.data(), static_cast<int>(spec_batch.size()), ls);
        m->truncate(s_spec, static_cast<int>(prompt.size()) + keep);
        CHECK(s_spec.len() == static_cast<int>(prompt.size()) + keep);
        m->forward(s_spec, cont.data(), static_cast<int>(cont.size()), ls, &hs);

        const float dlog = max_abs_diff(to_f32(lr), to_f32(ls));
        const float dhid = max_abs_diff(to_f32(hr), to_f32(hs));
        std::printf("  [hybrid truncate keep=%d] max|dlog|=%.6f max|dhid|=%.6f\n", keep, dlog, dhid);
        CHECK(dlog < 2e-3f);
        CHECK(dhid < 2e-3f);
    }

    // 3. Test lookup_token_embeds and slice_lm_head
    const std::vector<int32_t> sl_ids = {0, 5, 17, 63, 127, 42, 99, 10};
    bt::Tensor embs;
    m->lookup_token_embeds(sl_ids.data(), static_cast<int>(sl_ids.size()), bt::Dtype::FP32, embs);
    CHECK(embs.rows == static_cast<int>(sl_ids.size()) && embs.cols == 64 && embs.dtype == bt::Dtype::FP32);

    bt::Tensor head_sl;
    m->slice_lm_head(sl_ids.data(), static_cast<int>(sl_ids.size()), bt::Dtype::FP32, head_sl);
    CHECK(head_sl.rows == static_cast<int>(sl_ids.size()) && head_sl.cols == 64 && head_sl.dtype == bt::Dtype::FP32);

    // Verify sliced lm_head * hid_last[last] matches log_last at shortlist indices
    const auto h_vec = to_f32(hid_last);
    const auto l_vec = to_f32(log_last);
    const auto w_vec = to_f32(head_sl);
    const float* h0 = h_vec.data() + (prompt.size() - 1) * 64;
    for (std::size_t r = 0; r < sl_ids.size(); ++r) {
        float dot = 0.0f;
        for (int d = 0; d < 64; ++d) dot += w_vec[r * 64 + d] * h0[d];
        CHECK(std::fabs(dot - l_vec[static_cast<std::size_t>(sl_ids[r])]) < 2e-3f);
    }

    fs::remove_all(dir);
    std::printf("PASS test_hybrid_truncate_and_helpers\n");
}

}  // namespace

int main() {
    bt::init();
    test_hybrid_truncate_and_helpers();
    if (g_fails > 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL HF DRAFT TESTS PASSED\n");
    return 0;
}
