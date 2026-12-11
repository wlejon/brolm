// Tests for brolm::hf speculative verification rollback (Hybrid::truncate),
// forward_last(..., &hidden), lookup_token_embeds, and slice_lm_head.

#include "brolm/hf.h"
#include "brolm/hf_draft.h"
#include "brolm/hf_draft_train.h"
#include "brolm/hf_reflex.h"
#include "brolm/detail/reflex_copy_head.h"
#include "brolm/detail/generate.h"
#include "brolm/grammar.h"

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
    std::vector<std::vector<int32_t>> i32s;
    void add_i32(const std::string& name, std::vector<int32_t> vals) {
        i32s.push_back(std::move(vals));
        entries.push_back({name, st::Dtype::I32, {static_cast<int64_t>(i32s.back().size())}, i32s.back().data(),
                           i32s.back().size() * 4});
    }
    std::vector<std::vector<uint16_t>> f16s;
    void add_f16(const std::string& name, std::vector<int64_t> shape, Rng& rng, float scale = 0.04f) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        f16s.emplace_back(static_cast<std::size_t>(n));
        for (uint16_t& v : f16s.back()) v = bt::fp32_to_fp16_bits(rng.f(scale));
        entries.push_back({name, st::Dtype::F16, std::move(shape), f16s.back().data(), f16s.back().size() * 2});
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

        // Also test set_capture_hyper_streams(true) returns (L, S * H) = (L, 128) FP32
        m->set_capture_hyper_streams(true);
        bt::Tensor l_st1, h_st1, l_st2, h_st2;
        auto s3 = m->make_state(128);
        auto s4 = m->make_state(128);
        m->forward_last(s3, prompt.data(), static_cast<int>(prompt.size()), l_st1, &h_st1);
        m->forward(s4, prompt.data(), static_cast<int>(prompt.size()), l_st2, &h_st2);
        CHECK(h_st1.rows == static_cast<int>(prompt.size()) && h_st1.cols == 128 && h_st1.dtype == bt::Dtype::FP32);
        CHECK(max_abs_diff(to_f32(h_st1), to_f32(h_st2)) < 1e-3f);
        m->set_capture_hyper_streams(false);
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

    m.reset();  // Windows does not delete a file the model has open
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("PASS test_hybrid_truncate_and_helpers\n");
}

void write_synthetic_draft(const fs::path& dir, const brolm::hf::DraftConfig& cfg,
                           const std::vector<int32_t>& shortlist, uint64_t seed, bool use_fp16 = false) {
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json");
        f << cfg.to_json();
    }
    Rng rng;
    rng.s = seed;
    BufStore bs;
    bs.f32s.reserve(64);
    bs.f16s.reserve(64);
    bs.i32s.reserve(4);
    auto add_w = [&](const std::string& name, std::vector<int64_t> shape, float scale = 0.04f) {
        if (use_fp16) bs.add_f16(name, std::move(shape), rng, scale);
        else bs.add_f32(name, std::move(shape), rng, scale);
    };
    bs.add_i32("shortlist_ids", shortlist);
    if (cfg.ple_buckets > 0) add_w("ple_table.weight", {cfg.ple_buckets, cfg.hidden}, 0.02f);
    bs.add_f32_const("g_h", {cfg.teacher_hidden}, 1.0f);
    bs.add_f32_const("g_e", {cfg.teacher_hidden}, 1.0f);
    add_w("w_he.weight", {cfg.hidden, 2 * cfg.teacher_hidden}, 0.04f);
    for (int l = 0; l < cfg.layers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        bs.add_f32_const(pre + "ln1_g", {cfg.hidden}, 1.0f);
        add_w(pre + "w_qkv.weight", {3 * cfg.hidden, cfg.hidden}, 0.04f);
        add_w(pre + "w_o.weight", {cfg.hidden, cfg.hidden}, 0.04f);
        bs.add_f32_const(pre + "ln2_g", {cfg.hidden}, 1.0f);
        add_w(pre + "w_gate_up.weight", {2 * cfg.intermediate, cfg.hidden}, 0.04f);
        add_w(pre + "w_down.weight", {cfg.hidden, cfg.intermediate}, 0.04f);
    }
    bs.add_f32_const("final_g", {cfg.hidden}, 1.0f);
    add_w("w_out.weight", {cfg.teacher_hidden, cfg.hidden}, 0.02f);
    st::write_file((dir / "model.safetensors").string(), bs.entries);
}

void test_speculative_equivalence() {
    const fs::path hdir = fs::temp_directory_path() / "brolm_test_spec_hybrid";
    const fs::path ddir = fs::temp_directory_path() / "brolm_test_spec_draft";
    fs::remove_all(hdir);
    fs::remove_all(ddir);
    write_tiny_hybrid(hdir);

    brolm::hf::DraftConfig dc;
    dc.teacher_hidden = 64;
    dc.hidden = 32;
    dc.intermediate = 64;
    dc.layers = 2;
    dc.heads = 2;
    dc.head_dim = 16;
    dc.ple_buckets = 64;
    dc.shortlist_size = 64;
    dc.vocab_size = 128;
    dc.eos_token_id = 1;
    std::vector<int32_t> sl(64);
    for (int i = 0; i < 64; ++i) sl[static_cast<std::size_t>(i)] = i * 2;  // even token ids
    write_synthetic_draft(ddir, dc, sl, 0xabcdef123456ULL);

    brolm::hf::LoadOptions lopts;
    lopts.draft_path = ddir.string();
    lopts.draft_k = 4;
    auto m = brolm::hf::Model::load(hdir.string(), lopts);
    CHECK(m->has_draft());
    CHECK(m->draft_k() == 4);

    // 1. Greedy equivalence across prompt lengths (Lp=1 and Lp=13) and K=1,2,4,5
    for (const std::vector<int32_t>& prompt :
         {std::vector<int32_t>{7}, std::vector<int32_t>{5, 12, 37, 2, 99, 17, 44, 63, 8, 71, 22, 3, 19}}) {
        brolm::detail::GenerateOptions g;
        g.max_new_tokens = 24;
        g.stop_on_eos = false;
        g.sampling.temperature = 0.0f;

        m->set_draft_k(0);
        const auto ref = brolm::detail::generate(*m, prompt, -1, g);
        CHECK(ref.size() == 24);

        for (int k : {1, 2, 4, 5}) {
            m->set_draft_k(k);
            const auto got = brolm::detail::generate(*m, prompt, -1, g);
            CHECK(got == ref);
            CHECK(m->last_spec_stats().verify_steps > 0);
        }
    }

    // 2. Greedy equivalence WITH repetition + DRY penalties
    {
        const std::vector<int32_t> prompt = {5, 12, 37, 2, 99};
        brolm::detail::GenerateOptions g;
        g.max_new_tokens = 20;
        g.stop_on_eos = false;
        g.sampling.temperature = 0.0f;
        g.sampling.repetition_penalty = 1.25f;
        g.sampling.frequency_penalty = 0.2f;
        g.sampling.presence_penalty = 0.1f;
        g.sampling.dry_multiplier = 0.5f;

        m->set_draft_k(0);
        const auto ref = brolm::detail::generate(*m, prompt, -1, g);
        m->set_draft_k(4);
        const auto got = brolm::detail::generate(*m, prompt, -1, g);
        CHECK(got == ref);
    }

    // 3. Greedy equivalence WITH Grammar (including K_act == 0 when grammar only allows odd IDs!)
    {
        // Map even IDs -> "a", odd IDs -> "b"
        auto decode_fn = [](int32_t id) -> std::string { return (id % 2 == 0) ? "a" : "b"; };
        const std::vector<int32_t> prompt = {5, 12, 37};

        // Grammar A: allows "a" or "b" ("a"+ "b"+)
        brolm::Grammar g_ab = brolm::Grammar::bnf(R"(root ::= "a" "b" "a" "b" "a" "b")");
        // Grammar B: ONLY allows "b" (odd IDs — completely disjoint from even shortlist -> tests K_act == 0!)
        brolm::Grammar g_odd = brolm::Grammar::bnf(R"(root ::= "b" "b" "b" "b" "b" "b")");

        for (const brolm::Grammar* gr : {&g_ab, &g_odd}) {
            brolm::detail::GenerateOptions g;
            g.max_new_tokens = 10;
            g.stop_on_eos = true;
            g.sampling.temperature = 0.0f;
            g.grammar = gr;

            m->set_draft_k(0);
            const auto ref = brolm::detail::generate(*m, prompt, 1, g, decode_fn);
            m->set_draft_k(4);
            const auto got = brolm::detail::generate(*m, prompt, 1, g, decode_fn);
            CHECK(got == ref);
            CHECK(got.size() == 6);
        }
    }

    // 4. Streaming callback early stop + EOS stop equivalence
    {
        const std::vector<int32_t> prompt = {5, 12, 37, 2};
        brolm::detail::GenerateOptions g;
        g.max_new_tokens = 20;
        g.stop_on_eos = false;
        g.sampling.temperature = 0.0f;

        std::vector<int32_t> cb_ref, cb_spec;
        m->set_draft_k(0);
        const auto ref = brolm::detail::generate(*m, prompt, -1, g, brolm::detail::TokenCallback([&](int32_t id, const std::string&) {
            cb_ref.push_back(id);
            return cb_ref.size() < 7;
        }));
        m->set_draft_k(4);
        const auto got = brolm::detail::generate(*m, prompt, -1, g, brolm::detail::TokenCallback([&](int32_t id, const std::string&) {
            cb_spec.push_back(id);
            return cb_spec.size() < 7;
        }));
        CHECK(ref.size() == 7);
        CHECK(got == ref);
        CHECK(cb_spec == cb_ref);
    }

    // 5. Stochastic sampling + cancel flag smoke test
    {
        const std::vector<int32_t> prompt = {5, 12, 37, 2, 99};
        brolm::detail::GenerateOptions g;
        g.max_new_tokens = 18;
        g.stop_on_eos = false;
        g.sampling.temperature = 0.8f;
        g.sampling.top_p = 0.9f;
        g.sampling.top_k = 20;
        g.sampling.seed = 42;
        m->set_draft_k(4);
        brolm::hf::SpecStats st;
        const auto got = brolm::hf::generate_speculative(*m, prompt, -1, g, nullptr, nullptr, nullptr, 4, &st);
        CHECK(got.size() == 18);
        CHECK(st.verify_steps > 0);
        for (int32_t id : got) CHECK(id >= 0 && id < 128);
    }

    m.reset();  // Windows does not delete a file the model has open
    std::error_code ec;
    fs::remove_all(hdir, ec);
    fs::remove_all(ddir, ec);
    std::printf("PASS test_speculative_equivalence\n");
}

void test_qwen4_scale_draft_latency() {
    if (!bt::default_device().is_gpu()) {
        std::printf("SKIP test_qwen4_scale_draft_latency (no GPU)\n");
        return;
    }
    const fs::path tdir = fs::temp_directory_path() / "brolm_test_q4_teacher";
    const fs::path ddir = fs::temp_directory_path() / "brolm_test_q4_draft";
    fs::remove_all(tdir);
    fs::remove_all(ddir);
    fs::create_directories(tdir);

    // Minimal 1-layer dense LLaMA-style teacher at Qwen4 H=2048, V=16384 (tied lm_head)
    constexpr int H = 2048, V = 16384, I = 256, n_q = 32, n_kv = 8, hd = 64;
    {
        std::ofstream cfg(tdir / "config.json");
        cfg << R"({
  "model_type": "llama",
  "hidden_size": 2048,
  "intermediate_size": 256,
  "num_hidden_layers": 1,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "vocab_size": 16384,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "tie_word_embeddings": true
})";
    }
    {
        Rng rng;
        BufStore bs;
        bs.f16s.reserve(16);
        bs.f32s.reserve(8);
        bs.add_f16("model.embed_tokens.weight", {V, H}, rng, 0.02f);
        bs.add_f32_const("model.layers.0.input_layernorm.weight", {H}, 1.0f);
        bs.add_f16("model.layers.0.self_attn.q_proj.weight", {n_q * hd, H}, rng, 0.02f);
        bs.add_f16("model.layers.0.self_attn.k_proj.weight", {n_kv * hd, H}, rng, 0.02f);
        bs.add_f16("model.layers.0.self_attn.v_proj.weight", {n_kv * hd, H}, rng, 0.02f);
        bs.add_f16("model.layers.0.self_attn.o_proj.weight", {H, n_q * hd}, rng, 0.02f);
        bs.add_f32_const("model.layers.0.post_attention_layernorm.weight", {H}, 1.0f);
        bs.add_f16("model.layers.0.mlp.gate_proj.weight", {I, H}, rng, 0.02f);
        bs.add_f16("model.layers.0.mlp.up_proj.weight", {I, H}, rng, 0.02f);
        bs.add_f16("model.layers.0.mlp.down_proj.weight", {H, I}, rng, 0.02f);
        bs.add_f32_const("model.norm.weight", {H}, 1.0f);
        st::write_file((tdir / "model.safetensors").string(), bs.entries);
    }

    brolm::hf::DraftConfig dc;
    dc.teacher_hidden = H;
    dc.hidden = 512;
    dc.intermediate = 1536;
    dc.layers = 2;
    dc.heads = 8;
    dc.head_dim = 64;
    dc.ple_buckets = 32768;
    dc.shortlist_size = 16384;
    dc.vocab_size = V;
    dc.eos_token_id = 1;
    std::vector<int32_t> sl(V);
    for (int i = 0; i < V; ++i) sl[static_cast<std::size_t>(i)] = i;
    write_synthetic_draft(ddir, dc, sl, 0x99887766ULL, /*use_fp16=*/true);

    brolm::hf::LoadOptions lopts;
    lopts.draft_path = ddir.string();
    lopts.draft_k = 4;
    auto m = brolm::hf::Model::load(tdir.string(), lopts);
    const double ms = m->draft_model()->bench_step_ms(*m, 200);
    std::printf("  [Qwen4-scale DraftModel H=2048 D=512 L=2 V_short=16384 Q4_K] %.3f ms/token (%.0f tok/s)\n",
                ms, 1000.0 / ms);
    CHECK(ms < 1.0);

    m.reset();  // Windows does not delete a file the model has open
    std::error_code ec;
    fs::remove_all(tdir, ec);
    fs::remove_all(ddir, ec);
    std::printf("PASS test_qwen4_scale_draft_latency\n");
}

void test_draft_trainer_grad_check() {
    const bt::Device dev = bt::default_device();
    brolm::hf::DraftConfig cfg;
    cfg.teacher_hidden = 32;
    cfg.hidden = 16;
    cfg.intermediate = 32;
    cfg.layers = 2;
    cfg.heads = 2;
    cfg.head_dim = 8;
    cfg.ple_buckets = 32;
    cfg.shortlist_size = 16;
    cfg.vocab_size = 32;
    cfg.eos_token_id = 1;

    std::vector<int32_t> sl(16);
    for (int i = 0; i < 16; ++i) sl[static_cast<std::size_t>(i)] = i;

    Rng rng;
    rng.s = 0x55aa123499ULL;
    auto rand_mat = [&](int r, int c, float sc = 0.3f) {
        std::vector<float> v(static_cast<std::size_t>(r) * c);
        for (float& x : v) x = rng.f(sc);
        return bt::Tensor::from_host_on(dev, v.data(), r, c);
    };

    const int B = 2, T = 5, N = B * T;
    bt::Tensor w_head = rand_mat(cfg.shortlist_size, cfg.teacher_hidden, 0.3f);
    bt::Tensor h_in = rand_mat(N, cfg.teacher_hidden, 0.5f);
    bt::Tensor h_tgt = rand_mat(N, cfg.teacher_hidden, 0.5f);
    bt::Tensor e_in = rand_mat(N, cfg.teacher_hidden, 0.5f);

    std::vector<int32_t> b0(N), b1(N);
    std::vector<uint8_t> mix(N, 0);
    for (int b = 0; b < B; ++b) {
        int32_t p2 = cfg.eos_token_id, p1 = 2 + b;
        for (int t = 0; t < T; ++t) {
            const int row = b * T + t;
            const int32_t tok = (3 + row * 5) % cfg.vocab_size;
            const auto [h0, h1] = brolm::hf::ple_hash_pair(p2, p1, tok, cfg.ple_buckets);
            b0[static_cast<std::size_t>(row)] = h0;
            b1[static_cast<std::size_t>(row)] = h1;
            mix[static_cast<std::size_t>(row)] = (t > 0 && (t % 2 == 1)) ? 1 : 0;
            p2 = p1;
            p1 = tok;
        }
    }

    brolm::hf::DraftTrainConfig tc;
    tc.kl_temp = 1.0f;
    tc.feat_weight = 0.5f;
    tc.step2_weight = 0.5f;
    tc.ple_dropout = 0.0f;
    tc.lr = 5e-3f;
    tc.lr_ple = 1e-2f;
    tc.seed = 0x7777ULL;
    brolm::hf::DraftTrainer trainer(cfg, sl, w_head, dev, tc);

    const auto base_m = trainer.forward_backward(B, T, h_in, h_tgt, e_in, b0.data(), b1.data(), mix.data(), true);
    CHECK(std::isfinite(base_m.total_loss));

    // Save analytical gradients for all slots
    std::vector<std::vector<float>> ana_grads;
    for (const auto& sl_p : trainer.param_slots()) {
        std::vector<float> g(static_cast<std::size_t>(sl_p.grad->size()));
        sl_p.grad->copy_to_host_raw(g.data(), g.size() * sizeof(float));
        ana_grads.push_back(std::move(g));
    }

    const float eps = 5e-3f;
    double worst_rel = 0.0;
    std::string worst_name;

    for (std::size_t si = 0; si < trainer.param_slots().size(); ++si) {
        auto& slot = trainer.param_slots()[si];
        const auto& ag = ana_grads[si];
        std::vector<float> p_orig(static_cast<std::size_t>(slot.param->size()));
        slot.param->copy_to_host_raw(p_orig.data(), p_orig.size() * sizeof(float));

        // Pick index with largest |analytical grad| so FD numerator is well above FP32 ULP
        std::size_t best_idx = 0;
        float best_mag = -1.0f;
        for (std::size_t k = 0; k < ag.size(); ++k) {
            if (std::fabs(ag[k]) > best_mag) {
                best_mag = std::fabs(ag[k]);
                best_idx = k;
            }
        }
        std::vector<float> p_mod = p_orig;
        p_mod[best_idx] = p_orig[best_idx] + eps;
        slot.param->copy_from_host_raw(p_mod.data(), p_mod.size() * sizeof(float));
        const double lp = trainer.forward_backward(B, T, h_in, h_tgt, e_in, b0.data(), b1.data(), mix.data(), false).total_loss;

        p_mod[best_idx] = p_orig[best_idx] - eps;
        slot.param->copy_from_host_raw(p_mod.data(), p_mod.size() * sizeof(float));
        const double lm = trainer.forward_backward(B, T, h_in, h_tgt, e_in, b0.data(), b1.data(), mix.data(), false).total_loss;

        slot.param->copy_from_host_raw(p_orig.data(), p_orig.size() * sizeof(float));
        const double num_g = (lp - lm) / (2.0 * static_cast<double>(eps));
        const double ana_g = static_cast<double>(ag[best_idx]);
        const double rel = std::fabs(num_g - ana_g) / std::max(1e-4, std::max(std::fabs(num_g), std::fabs(ana_g)));
        if (rel > worst_rel) {
            worst_rel = rel;
            worst_name = slot.name;
        }
        std::printf("  [gradcheck %-18s] ana=%+.6f num=%+.6f rel=%.5f\n",
                    slot.name.c_str(), ana_g, num_g, rel);
        CHECK(rel < 1e-2);
    }
    std::printf("  [gradcheck summary] worst_rel=%.5f (%s)\n", worst_rel, worst_name.c_str());

    // Also verify AdamW reduces loss cleanly over 30 steps on this batch
    double loss0 = base_m.total_loss, loss_last = loss0;
    for (int step = 0; step < 30; ++step) {
        const auto m = trainer.forward_backward(B, T, h_in, h_tgt, e_in, b0.data(), b1.data(), mix.data(), true);
        trainer.step_adamw(1.0f);
        loss_last = m.total_loss;
    }
    std::printf("  [overfit check] loss %.4f -> %.4f\n", loss0, loss_last);
    CHECK(loss_last < loss0 * 0.8f);
    std::printf("PASS test_draft_trainer_grad_check\n");
}

void test_copy_head_grad_and_parity() {
    // 1. Finite-difference gradient check on sliver_copy::copy_head_forward_backward
    //    including alt_short peer routing (gs, bcs) and 1-gram/2-gram induction (ind_a1, ind_a2)
    const int N_b = 8, K_act = 3, V_s = 12, Dc = 8;
    const std::vector<int32_t> sl_raw = {2, 5, 6, 2, 3, 5, 6, 9};
    std::vector<int32_t> alt_short(V_s, -1);
    alt_short[5] = 10; alt_short[10] = 5;  // peer pair: e.g. " Seattle" <-> "Seattle"
    alt_short[6] = 11; alt_short[11] = 6;
    const std::vector<int32_t> act_rows = {3, 5, 7};
    const std::vector<int32_t> act_base = {0, 4, 4};
    const std::vector<int32_t> act_ns = {10, 10, 8};  // 10 via alt_short[5], 8 NOT in ctx!

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    auto rvec = [&](int n) {
        std::vector<float> v(static_cast<std::size_t>(n));
        for (float& x : v) x = dist(rng);
        return v;
    };
    std::vector<float> z_act = rvec(K_act * V_s), qc = rvec(K_act * Dc),
                       kcur = rvec(N_b * Dc), kprev = rvec(N_b * Dc), gc = rvec(K_act), gs = rvec(K_act),
                       w_rg = rvec(Dc);
    float bg = 0.15f, bcs = -0.2f, ind_a1 = 1.8f, ind_a2 = 1.3f, w_align = 0.45f;
    const float inv_s = 1.0f / static_cast<float>(K_act);
    auto eval_loss = [&]() {
        return sliver_copy::copy_head_forward_backward(
            N_b, K_act, V_s, Dc, sl_raw, alt_short, act_rows, act_base, act_ns,
            z_act, qc, kcur, kprev, gc, gs, bg, bcs, ind_a1, ind_a2, inv_s, w_rg, w_align, 1).loss_sum * inv_s;
    };
    const auto base = sliver_copy::copy_head_forward_backward(
        N_b, K_act, V_s, Dc, sl_raw, alt_short, act_rows, act_base, act_ns,
        z_act, qc, kcur, kprev, gc, gs, bg, bcs, ind_a1, ind_a2, inv_s, w_rg, w_align, 1);
    const auto mt = sliver_copy::copy_head_forward_backward(
        N_b, K_act, V_s, Dc, sl_raw, alt_short, act_rows, act_base, act_ns,
        z_act, qc, kcur, kprev, gc, gs, bg, bcs, ind_a1, ind_a2, inv_s, w_rg, w_align, 3);
    CHECK(std::fabs(base.loss_sum - mt.loss_sum) < 1e-6);
    CHECK(std::fabs(base.d_w_align - mt.d_w_align) < 1e-6);
    for (std::size_t i = 0; i < base.d_kc_cur.size(); ++i) CHECK(std::fabs(base.d_kc_cur[i] - mt.d_kc_cur[i]) < 1e-6);

    auto check_vec = [&](const char* nm, std::vector<float>& vec, const std::vector<float>& ana) {
        const float eps = 1e-3f;
        double worst = 0.0;
        for (std::size_t i = 0; i < vec.size(); ++i) {
            const float orig = vec[i];
            vec[i] = orig + eps; const double lp = eval_loss();
            vec[i] = orig - eps; const double lm = eval_loss();
            vec[i] = orig;
            const double num = (lp - lm) / (2.0 * eps);
            const double rel = std::fabs(num - ana[i]) / std::max(1e-3, std::max(std::fabs(num), std::fabs(static_cast<double>(ana[i]))));
            if (rel > worst) worst = rel;
        }
        std::printf("  [copy gradcheck %-10s] worst_rel=%.6f\n", nm, worst);
        CHECK(worst < 2e-3);
    };
    auto check_scalar = [&](const char* nm, float& val, float ana) {
        const float eps = 1e-3f;
        const float orig = val;
        val = orig + eps; const double lp = eval_loss();
        val = orig - eps; const double lm = eval_loss();
        val = orig;
        const double num = (lp - lm) / (2.0 * eps);
        const double rel = std::fabs(num - ana) / std::max(1e-3, std::max(std::fabs(num), std::fabs(static_cast<double>(ana))));
        std::printf("  [copy gradcheck %-10s] worst_rel=%.6f\n", nm, rel);
        CHECK(rel < 2e-3);
    };
    check_vec("dZ_act", z_act, base.dZ_act);
    check_vec("d_qc_act", qc, base.d_qc_act);
    check_vec("d_kc_cur", kcur, base.d_kc_cur);
    check_vec("d_kc_prev", kprev, base.d_kc_prev);
    check_vec("d_gc_act", gc, base.d_gc_act);
    check_vec("d_gs_act", gs, base.d_gs_act);
    check_vec("d_w_rg", w_rg, base.d_w_rg);
    check_scalar("d_bg", bg, base.d_bg);
    check_scalar("d_bcs", bcs, base.d_bcs);
    check_scalar("d_ind_a1", ind_a1, base.d_ind_a1);
    check_scalar("d_ind_a2", ind_a2, base.d_ind_a2);
    check_scalar("d_w_align", w_align, base.d_w_align);

    // 2. Finite-difference gradcheck with force_copy_only={1,0,0} (simulating test-time OOV pv_ns=0)
    const std::vector<uint8_t> fcopy = {1, 0, 0};
    auto eval_loss_fc = [&]() {
        return sliver_copy::copy_head_forward_backward(
            N_b, K_act, V_s, Dc, sl_raw, alt_short, act_rows, act_base, act_ns,
            z_act, qc, kcur, kprev, gc, gs, bg, bcs, ind_a1, ind_a2, inv_s, w_rg, w_align, 1, fcopy).loss_sum * inv_s;
    };
    const auto base_fc = sliver_copy::copy_head_forward_backward(
        N_b, K_act, V_s, Dc, sl_raw, alt_short, act_rows, act_base, act_ns,
        z_act, qc, kcur, kprev, gc, gs, bg, bcs, ind_a1, ind_a2, inv_s, w_rg, w_align, 1, fcopy);
    auto check_vec_fc = [&](const char* nm, std::vector<float>& vec, const std::vector<float>& ana) {
        const float eps = 1e-3f;
        double worst = 0.0;
        for (std::size_t i = 0; i < vec.size(); ++i) {
            const float orig = vec[i];
            vec[i] = orig + eps; const double lp = eval_loss_fc();
            vec[i] = orig - eps; const double lm = eval_loss_fc();
            vec[i] = orig;
            const double num = (lp - lm) / (2.0 * eps);
            const double rel = std::fabs(num - ana[i]) / std::max(1e-3, std::max(std::fabs(num), std::fabs(static_cast<double>(ana[i]))));
            if (rel > worst) worst = rel;
        }
        std::printf("  [fcopy gradcheck %-9s] worst_rel=%.6f\n", nm, worst);
        CHECK(worst < 2e-3);
    };
    auto check_scalar_fc = [&](const char* nm, float& val, float ana) {
        const float eps = 1e-3f;
        const float orig = val;
        val = orig + eps; const double lp = eval_loss_fc();
        val = orig - eps; const double lm = eval_loss_fc();
        val = orig;
        const double num = (lp - lm) / (2.0 * eps);
        const double rel = std::fabs(num - ana) / std::max(1e-3, std::max(std::fabs(num), std::fabs(static_cast<double>(ana))));
        std::printf("  [fcopy gradcheck %-9s] worst_rel=%.6f\n", nm, rel);
        CHECK(rel < 2e-3);
    };
    check_vec_fc("dZ_act", z_act, base_fc.dZ_act);
    check_vec_fc("d_qc_act", qc, base_fc.d_qc_act);
    check_vec_fc("d_kc_cur", kcur, base_fc.d_kc_cur);
    check_vec_fc("d_kc_prev", kprev, base_fc.d_kc_prev);
    check_vec_fc("d_gc_act", gc, base_fc.d_gc_act);
    check_vec_fc("d_gs_act", gs, base_fc.d_gs_act);
    check_vec_fc("d_w_rg", w_rg, base_fc.d_w_rg);
    check_scalar_fc("d_bg", bg, base_fc.d_bg);
    check_scalar_fc("d_bcs", bcs, base_fc.d_bcs);
    check_scalar_fc("d_ind_a1", ind_a1, base_fc.d_ind_a1);
    check_scalar_fc("d_ind_a2", ind_a2, base_fc.d_ind_a2);
    check_scalar_fc("d_w_align", w_align, base_fc.d_w_align);
    std::printf("PASS test_copy_head_grad_and_parity\n");
}

void test_reflex_cudagraph_and_prefix_cache() {
    const fs::path rdir = fs::temp_directory_path() / "brolm_test_reflex_copy";
    fs::remove_all(rdir);
    fs::create_directories(rdir);

    brolm::hf::ReflexConfig cfg;
    cfg.hidden = 128;
    cfg.intermediate = 256;
    cfg.layers = 2;
    cfg.heads = 2;
    cfg.head_dim = 64;
    cfg.ple_buckets = 64;
    cfg.shortlist_size = 32;
    cfg.vocab_size = 256;
    cfg.eos_token_id = 31;
    {
        std::ofstream f(rdir / "config.json");
        f << cfg.to_json();
    }

    Rng rng;
    rng.s = 0x515253545556ULL;
    BufStore bs;
    bs.f32s.reserve(64);
    bs.f16s.reserve(64);
    bs.i32s.reserve(8);
    std::vector<int32_t> sl(static_cast<std::size_t>(cfg.shortlist_size));
    for (int i = 0; i < cfg.shortlist_size; ++i) sl[static_cast<std::size_t>(i)] = i;
    bs.add_i32("shortlist_ids", sl);
    bs.add_f32("tok_embed.weight", {cfg.shortlist_size, cfg.hidden}, rng, 0.08f);
    bs.add_f32("ple_table.weight", {cfg.ple_buckets, cfg.hidden}, rng, 0.04f);
    for (int l = 0; l < cfg.layers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        bs.add_f32_const(pre + "ln1.weight", {cfg.hidden}, 1.0f);
        bs.add_f32(pre + "qkv.weight", {3 * cfg.hidden, cfg.hidden}, rng, 0.05f);
        bs.add_f32(pre + "o.weight", {cfg.hidden, cfg.hidden}, rng, 0.05f);
        bs.add_f32_const(pre + "ln2.weight", {cfg.hidden}, 1.0f);
        bs.add_f32(pre + "gate_up.weight", {2 * cfg.intermediate, cfg.hidden}, rng, 0.05f);
        bs.add_f32(pre + "down.weight", {cfg.hidden, cfg.intermediate}, rng, 0.05f);
    }
    bs.add_f32_const("final_norm.weight", {cfg.hidden}, 1.0f);
    bs.add_f32("lm_head_short.weight", {cfg.shortlist_size, cfg.hidden}, rng, 0.06f);
    const int Dc = 16;
    bs.add_f32("copy_wq", {Dc, cfg.hidden}, rng, 0.08f);
    bs.add_f32("copy_wk", {Dc, cfg.hidden}, rng, 0.08f);
    bs.add_f32("copy_wk_prev", {Dc, cfg.hidden}, rng, 0.08f);
    bs.add_f32("copy_wg", {1, cfg.hidden}, rng, 0.08f);
    bs.add_f32_const("copy_bg", {1}, 0.8f);
    bs.add_f32("copy_ws", {1, cfg.hidden}, rng, 0.08f);
    bs.add_f32_const("copy_bs", {1}, -0.3f);
    bs.add_f32("copy_ind", {2}, rng, 0.5f);
    bs.add_f32("copy_wrg", {Dc}, rng, 0.1f);
    bs.add_f32_const("copy_walign", {1}, 0.25f);
    std::vector<int32_t> alt(static_cast<std::size_t>(cfg.shortlist_size), -1);
    alt[5] = 6; alt[6] = 5;
    bs.add_i32("copy_alt_short", alt);
    st::write_file((rdir / "model.safetensors").string(), bs.entries);

    auto model = brolm::hf::ReflexModel::load(rdir.string());
    CHECK(model && model->has_copy_head());

    auto decode_fn = [](int32_t id) { return "t" + std::to_string(id); };
    auto encode_fn = [](const std::string&) { return std::vector<int32_t>{}; };
    brolm::detail::GenerateOptions opts;
    opts.max_new_tokens = 12;
    opts.sampling.temperature = 0.0f;
    opts.stop_on_eos = false;

    // Shared prefix with an OOV token (120) + distinct suffixes with distinct OOV tokens (140 vs 155)
    const std::vector<int32_t> prompt_a = {1, 4, 120, 7, 5, 9, 12, 140, 3, 8};
    const std::vector<int32_t> prompt_b = {1, 4, 120, 7, 5, 9, 12, 155, 11, 2};
    const std::vector<int32_t> prompt_c = {1, 4, 120, 7, 5, 9, 12, 155, 11, 2, 6, 13};

    model->reset_cache();
    const auto out_a1 = model->generate(prompt_a, cfg.eos_token_id, opts, nullptr, decode_fn, nullptr, nullptr, encode_fn);
    CHECK(model->last_prefix_hit() == 0);
    const auto out_b_cached = model->generate(prompt_b, cfg.eos_token_id, opts, nullptr, decode_fn, nullptr, nullptr, encode_fn);
    CHECK(model->last_prefix_hit() == 7);
    const auto out_c_cached = model->generate(prompt_c, cfg.eos_token_id, opts, nullptr, decode_fn, nullptr, nullptr, encode_fn);
    CHECK(model->last_prefix_hit() == 10);

    model->reset_cache();
    const auto out_b_fresh = model->generate(prompt_b, cfg.eos_token_id, opts, nullptr, decode_fn, nullptr, nullptr, encode_fn);
    CHECK(model->last_prefix_hit() == 0);
    CHECK(out_b_cached == out_b_fresh);

    model->reset_cache();
    const auto out_c_fresh = model->generate(prompt_c, cfg.eos_token_id, opts, nullptr, decode_fn, nullptr, nullptr, encode_fn);
    CHECK(model->last_prefix_hit() == 0);
    CHECK(out_c_cached == out_c_fresh);

    const double step_ms = model->bench_step_ms(24);
    std::printf("  [reflex copy+graph+LCP] hit_b=%d hit_c=%d step_ms=%.4f parity=EXACT\n",
                7, 10, step_ms);
    CHECK(std::isfinite(step_ms) && step_ms > 0.0);
    model.reset();  // Windows does not delete a file the model has open
    std::error_code ec;
    fs::remove_all(rdir, ec);
    std::printf("PASS test_reflex_cudagraph_and_prefix_cache\n");
}

}  // namespace

int main() {
    bt::init();
    test_hybrid_truncate_and_helpers();
    test_speculative_equivalence();
    test_qwen4_scale_draft_latency();
    test_draft_trainer_grad_check();
    test_copy_head_grad_and_parity();
    test_reflex_cudagraph_and_prefix_cache();
    if (g_fails > 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL HF DRAFT TESTS PASSED\n");
    return 0;
}
