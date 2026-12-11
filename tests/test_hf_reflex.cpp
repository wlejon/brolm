// Unit tests for ReflexModel improvements (Milestones 3-5):
//   1. Precomputed 248K BPE space_peer_ids() parity on Qwen::Tokenizer
//   2. 6-slot LRU prefix cache interleaved 5-window reuse & bit-exact parity
//   3. Optional backward-compatible copy_wk_next finite-difference gradcheck & load/prefix parity

#include "brolm/hf_reflex.h"
#include "brolm/hf_reflex_train.h"
#include "brolm/qwen_tokenizer.h"
#include "brolm/verified_validator.h"
#include "brolm/detail/reflex_copy_head.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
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
    uint64_t s = 0x2468ace13579bdf0ULL;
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

struct TensorPack {
    std::deque<std::vector<float>> f32s;
    std::deque<std::vector<uint16_t>> f16s;
    std::deque<std::vector<int32_t>> i32s;
    std::vector<st::WriteEntry> entries;

    void add_f32(const std::string& name, std::vector<int64_t> shape, std::vector<float> vals) {
        f32s.push_back(std::move(vals));
        entries.push_back({name, st::Dtype::F32, std::move(shape), f32s.back().data(), f32s.back().size() * 4});
    }
    void add_f16_rand(const std::string& name, std::vector<int64_t> shape, Rng& rng, float scale = 0.08f) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        std::vector<uint16_t> v(static_cast<std::size_t>(n));
        for (uint16_t& x : v) x = bt::fp32_to_fp16_bits(rng.f(scale));
        f16s.push_back(std::move(v));
        entries.push_back({name, st::Dtype::F16, std::move(shape), f16s.back().data(), f16s.back().size() * 2});
    }
    void add_f32_const(const std::string& name, std::vector<int64_t> shape, float val) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        f32s.emplace_back(static_cast<std::size_t>(n), val);
        entries.push_back({name, st::Dtype::F32, std::move(shape), f32s.back().data(), f32s.back().size() * 4});
    }
    void add_i32(const std::string& name, std::vector<int32_t> vals) {
        i32s.push_back(std::move(vals));
        entries.push_back({name, st::Dtype::I32, {static_cast<int64_t>(i32s.back().size())},
                           i32s.back().data(), i32s.back().size() * 4});
    }
};

void write_tiny_reflex(const fs::path& dir, bool with_copy, bool with_copy_next) {
    fs::create_directories(dir);
    brolm::hf::ReflexConfig cfg;
    cfg.hidden = 64;
    cfg.intermediate = 128;
    cfg.layers = 2;
    cfg.heads = 4;
    cfg.head_dim = 16;
    cfg.ple_buckets = 64;
    cfg.shortlist_size = 64;
    cfg.vocab_size = 256;
    cfg.eos_token_id = 0;

    {
        std::ofstream f(dir / "config.json");
        f << cfg.to_json();
    }

    Rng rng;
    TensorPack pk;
    std::vector<int32_t> sl(static_cast<std::size_t>(cfg.shortlist_size));
    for (int i = 0; i < cfg.shortlist_size; ++i) sl[static_cast<std::size_t>(i)] = i;
    pk.add_i32("shortlist_ids", sl);
    pk.add_f16_rand("tok_embed.weight", {cfg.shortlist_size, cfg.hidden}, rng, 0.15f);
    pk.add_f16_rand("ple_table.weight", {cfg.ple_buckets, cfg.hidden}, rng, 0.05f);

    for (int l = 0; l < cfg.layers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        pk.add_f32_const(pre + "ln1.weight", {cfg.hidden}, 1.0f);
        pk.add_f16_rand(pre + "qkv.weight", {3 * cfg.hidden, cfg.hidden}, rng, 0.09f);
        pk.add_f16_rand(pre + "o.weight", {cfg.hidden, cfg.hidden}, rng, 0.09f);
        pk.add_f32_const(pre + "ln2.weight", {cfg.hidden}, 1.0f);
        pk.add_f16_rand(pre + "gate_up.weight", {2 * cfg.intermediate, cfg.hidden}, rng, 0.09f);
        pk.add_f16_rand(pre + "down.weight", {cfg.hidden, cfg.intermediate}, rng, 0.09f);
    }
    pk.add_f32_const("final_norm.weight", {cfg.hidden}, 1.0f);
    pk.add_f16_rand("lm_head_short.weight", {cfg.shortlist_size, cfg.hidden}, rng, 0.12f);

    if (with_copy) {
        constexpr int Dc = 16;
        pk.add_f16_rand("copy_wq", {Dc, cfg.hidden}, rng, 0.15f);
        pk.add_f16_rand("copy_wk", {Dc, cfg.hidden}, rng, 0.15f);
        pk.add_f16_rand("copy_wk_prev", {Dc, cfg.hidden}, rng, 0.15f);
        if (with_copy_next) {
            pk.add_f16_rand("copy_wk_next", {Dc, cfg.hidden}, rng, 0.25f);
        }
        pk.add_f16_rand("copy_wg", {1, cfg.hidden}, rng, 0.15f);
        pk.add_f16_rand("copy_ws", {1, cfg.hidden}, rng, 0.15f);
        pk.add_f32("copy_bg", {1}, {0.25f});
        pk.add_f32("copy_bs", {1}, {-0.1f});
        pk.add_f32("copy_ind", {2}, {0.8f, 0.4f});
        pk.add_f32("copy_walign", {1}, {0.3f});
        std::vector<float> wrg(Dc);
        for (float& x : wrg) x = rng.f(0.2f);
        pk.add_f32("copy_wrg", {Dc}, std::move(wrg));
        std::vector<int32_t> alt(static_cast<std::size_t>(cfg.shortlist_size), -1);
        alt[10] = 11;
        alt[11] = 10;
        pk.add_i32("copy_alt_short", std::move(alt));
    }

    st::write_file((dir / "model.safetensors").string(), pk.entries);
}

void test_space_peer_ids(const fs::path& tmp) {
    const fs::path tok_path = tmp / "tokenizer.json";
    {
        std::ofstream f(tok_path);
        // "Ġ" in UTF-8 is \xC4\xA0
        f << "{\n"
          << "  \"model\": {\n"
          << "    \"type\": \"BPE\",\n"
          << "    \"vocab\": {\n"
          << "      \"hello\": 1,\n"
          << "      \"\xC4\xA0hello\": 2,\n"
          << "      \"world\": 3,\n"
          << "      \"\xC4\xA0world\": 4,\n"
          << "      \"\xC4\xA0\": 5,\n"
          << "      \"\xC4\xA0\xC4\xA0\": 6,\n"
          << "      \"solo\": 7,\n"
          << "      \"<|im_end|>\": 8\n"
          << "    },\n"
          << "    \"merges\": []\n"
          << "  },\n"
          << "  \"added_tokens\": [\n"
          << "    {\"id\": 8, \"content\": \"<|im_end|>\", \"special\": true}\n"
          << "  ]\n"
          << "}\n";
    }
    auto tok = brolm::qwen::Tokenizer::from_tokenizer_json(tok_path.string());
    const auto& peers = tok.space_peer_ids();
    CHECK(peers.size() >= 9);
    CHECK(peers[1] == 2);
    CHECK(peers[2] == 1);
    CHECK(peers[3] == 4);
    CHECK(peers[4] == 3);
    CHECK(peers[5] == -1);
    CHECK(peers[6] == -1);
    CHECK(peers[7] == -1);
    CHECK(peers[8] == -1);

    // Copyable & cached pointer stable
    brolm::qwen::Tokenizer tok_copy = tok;
    CHECK(&tok_copy.space_peer_ids() == &tok.space_peer_ids());
}

void test_lru_prefix_cache_and_copy_next(const fs::path& tmp) {
    const fs::path dir_no_next = tmp / "reflex_no_next";
    const fs::path dir_with_next = tmp / "reflex_with_next";
    write_tiny_reflex(dir_no_next, true, false);
    write_tiny_reflex(dir_with_next, true, true);

    auto m_old = brolm::hf::ReflexModel::load(dir_no_next.string());
    CHECK(m_old->has_copy_head());
    CHECK(!m_old->has_copy_next());
    CHECK(m_old->cache_slots() == 6);

    auto m = brolm::hf::ReflexModel::load(dir_with_next.string());
    CHECK(m->has_copy_head());
    CHECK(m->has_copy_next());

    // Build 5 distinct "window" prompts with distinct 20-token prefixes + 4-token suffixes,
    // including OOV prompt tokens (>= 64) to exercise dynamic OOV + space_peers too.
    std::vector<int32_t> peers(256, -1);
    peers[70] = 71;
    peers[71] = 70;
    std::vector<std::vector<int32_t>> prompts(5);
    for (int w = 0; w < 5; ++w) {
        auto& p = prompts[static_cast<std::size_t>(w)];
        for (int i = 0; i < 20; ++i) {
            p.push_back(1 + ((w * 11 + i) % 60));
        }
        p.push_back(70);  // OOV token
        p.push_back(1 + ((w * 3 + 5) % 60));
        p.push_back(1 + ((w * 5 + 7) % 60));
        p.push_back(1 + ((w * 7 + 9) % 60));
    }

    brolm::detail::GenerateOptions opts;
    opts.max_new_tokens = 8;
    opts.stop_on_eos = false;
    opts.sampling.temperature = 0.0f;

    // Ground truth: uncached fresh generation for each window prompt (with new suffixes too).
    std::vector<std::vector<int32_t>> prompts_round2 = prompts;
    for (int w = 0; w < 5; ++w) {
        prompts_round2[static_cast<std::size_t>(w)][21] = 1 + ((w * 13 + 2) % 60);
        prompts_round2[static_cast<std::size_t>(w)][22] = 1 + ((w * 17 + 4) % 60);
        prompts_round2[static_cast<std::size_t>(w)][23] = 1 + ((w * 19 + 6) % 60);
    }
    std::vector<std::vector<int32_t>> ref_r2(5);
    for (int w = 0; w < 5; ++w) {
        m->reset_cache();
        ref_r2[static_cast<std::size_t>(w)] =
            m->generate(prompts_round2[static_cast<std::size_t>(w)], 0, opts, nullptr, nullptr, nullptr, nullptr, nullptr, &peers);
        CHECK(m->last_prefix_hit() == 0);
        CHECK(m->last_mean_margin() > 0.0);
        CHECK(m->last_min_margin() > 0.0);
    }

    // Interleaved 5-window run with 6-slot LRU cache: round 1 populates 5 slots, round 2 hits ALL 5!
    m->reset_cache();
    m->set_cache_slots(6);
    for (int w = 0; w < 5; ++w) {
        m->generate(prompts[static_cast<std::size_t>(w)], 0, opts, nullptr, nullptr, nullptr, nullptr, nullptr, &peers);
    }
    for (int w = 0; w < 5; ++w) {
        auto got = m->generate(prompts_round2[static_cast<std::size_t>(w)], 0, opts, nullptr, nullptr, nullptr, nullptr, nullptr, &peers);
        CHECK(m->last_prefix_hit() >= 20);
        CHECK(got == ref_r2[static_cast<std::size_t>(w)]);
    }

    // Verify LRU eviction when slots == 2: cycling through 5 distinct windows causes cache misses.
    m->set_cache_slots(2);
    CHECK(m->cache_slots() == 2);
    m->reset_cache();
    for (int w = 0; w < 5; ++w) {
        m->generate(prompts[static_cast<std::size_t>(w)], 0, opts, nullptr, nullptr, nullptr, nullptr, nullptr, &peers);
    }
    // Window 0 was evicted long ago when slots == 2
    m->generate(prompts_round2[0], 0, opts, nullptr, nullptr, nullptr, nullptr, nullptr, &peers);
    CHECK(m->last_prefix_hit() == 0);
}

void test_copy_wk_next_gradcheck() {
    // 2 packed sequences:
    //   seq 0: rows [0..6), prompt_end = 4, active targets at rows 3, 4 (prompt last + 1st gen)
    //   seq 1: rows [6..12), prompt_end = 9, active targets at rows 8, 9
    constexpr int N_b = 12, K_act = 4, V_s = 8, Dc = 4;
    const std::vector<int32_t> sl_raw = {1, 2, 3, 4, 2, 5,  3, 1, 6, 4, 1, 7};
    const std::vector<int32_t> alt_short = {-1, 2, 1, -1, -1, -1, -1, -1};
    const std::vector<int32_t> act_rows = {3, 4, 8, 9};
    const std::vector<int32_t> act_seq_base = {0, 0, 6, 6};
    const std::vector<int32_t> act_ns = {2, 5, 1, 7};
    const std::vector<int32_t> prompt_end_rows = {4, 4, 9, 9};

    Rng rng;
    auto rand_vec = [&](int n, float s = 0.4f) {
        std::vector<float> v(static_cast<std::size_t>(n));
        for (float& x : v) x = rng.f(s);
        return v;
    };
    auto z_act = rand_vec(K_act * V_s, 0.5f);
    auto qc_act = rand_vec(K_act * Dc, 0.5f);
    auto kc_cur = rand_vec(N_b * Dc, 0.5f);
    auto kc_prev = rand_vec(N_b * Dc, 0.5f);
    auto kc_next = rand_vec(N_b * Dc, 0.5f);
    auto gc_act = rand_vec(K_act, 0.4f);
    auto gs_act = rand_vec(K_act, 0.4f);
    auto w_rg = rand_vec(Dc, 0.3f);
    const float b_cg = 0.1f, b_cs = -0.2f, a1 = 0.7f, a2 = 0.3f, w_align = 0.25f;

    auto run = [&](const std::vector<float>& kcn, const std::vector<float>& kcc) {
        return sliver_copy::copy_head_forward_backward(
            N_b, K_act, V_s, Dc, sl_raw, alt_short, act_rows, act_seq_base, act_ns,
            z_act, qc_act, kcc, kc_prev, gc_act, gs_act, b_cg, b_cs, a1, a2,
            1.0f, w_rg, w_align, 1, {}, kcn, prompt_end_rows);
    };

    const auto base = run(kc_next, kc_cur);
    CHECK(base.d_kc_next.size() == kc_next.size());

    // Causal check: rows 0, 4, 5, 6, 9, 10, 11 must have strictly zero d_kc_next!
    // Only rows j+1 where j+1 < prompt_end (i.e. rows 1, 2, 3 in seq 0 and 7, 8 in seq 1) can receive grad!
    for (int r : {0, 4, 5, 6, 9, 10, 11}) {
        for (int d = 0; d < Dc; ++d) {
            CHECK(base.d_kc_next[static_cast<std::size_t>(r * Dc + d)] == 0.0f);
        }
    }

    // Central finite differences on all kc_next and kc_cur entries
    const float eps = 1e-3f;
    double worst_rel = 0.0;
    for (std::size_t idx = 0; idx < kc_next.size(); ++idx) {
        auto p = kc_next; p[idx] += eps;
        auto m = kc_next; m[idx] -= eps;
        const double num = (run(p, kc_cur).loss_sum - run(m, kc_cur).loss_sum) / (2.0 * eps);
        const double ana = static_cast<double>(base.d_kc_next[idx]);
        const double denom = std::max(1e-4, std::max(std::abs(num), std::abs(ana)));
        worst_rel = std::max(worst_rel, std::abs(num - ana) / denom);
    }
    for (std::size_t idx = 0; idx < kc_cur.size(); ++idx) {
        auto p = kc_cur; p[idx] += eps;
        auto m = kc_cur; m[idx] -= eps;
        const double num = (run(kc_next, p).loss_sum - run(kc_next, m).loss_sum) / (2.0 * eps);
        const double ana = static_cast<double>(base.d_kc_cur[idx]);
        const double denom = std::max(1e-4, std::max(std::abs(num), std::abs(ana)));
        worst_rel = std::max(worst_rel, std::abs(num - ana) / denom);
    }
    std::printf("copy_wk_next gradcheck worst_rel = %.6g\n", worst_rel);
    CHECK(worst_rel < 5e-4);
}

void test_score_candidates_parity(const fs::path& tmp) {
    const fs::path dir = tmp / "reflex_batch_scorer";
    write_tiny_reflex(dir, false, false);
    auto m = brolm::hf::ReflexModel::load(dir.string());
    CHECK(!m->has_copy_head());

    std::vector<int32_t> prefix;
    for (int i = 0; i < 24; ++i) prefix.push_back(1 + (i * 3) % 60);

    std::vector<std::vector<int32_t>> suffixes(8);
    for (int c = 0; c < 8; ++c) {
        const int slen = 3 + c * 2;
        for (int t = 0; t < slen; ++t) {
            suffixes[static_cast<std::size_t>(c)].push_back(1 + ((c * 7 + t * 5) % 60));
        }
    }

    const int32_t pos_tok = 5, neg_tok = 6;
    const auto batched = m->score_candidates(prefix, suffixes, pos_tok, neg_tok);
    CHECK(batched.margins.size() == 8);
    CHECK(batched.scores.size() == 8);

    // Compare against 8 independent serial prefill() calls
    brolm::hf::ReflexState st;
    m->reset(st, 128);
    double max_diff = 0.0;
    int ref_best = -1;
    float ref_best_m = -1e30f;
    for (int c = 0; c < 8; ++c) {
        m->rewind(st, 0);
        std::vector<int32_t> seq = prefix;
        seq.insert(seq.end(), suffixes[static_cast<std::size_t>(c)].begin(),
                   suffixes[static_cast<std::size_t>(c)].end());
        int32_t idx = 0;
        std::vector<float> logits;
        m->prefill(st, seq.data(), static_cast<int>(seq.size()), false, idx, &logits);
        const float ref_m = logits[static_cast<std::size_t>(pos_tok)] - logits[static_cast<std::size_t>(neg_tok)];
        const double diff = std::abs(static_cast<double>(batched.margins[static_cast<std::size_t>(c)] - ref_m));
        max_diff = std::max(max_diff, diff);
        if (ref_m > ref_best_m) { ref_best_m = ref_m; ref_best = c; }
    }
    std::printf("score_candidates max_abs_diff = %.6g (best=%d ref=%d)\n", max_diff, batched.best_index, ref_best);
    CHECK(max_diff < 1e-3);
    CHECK(batched.best_index == ref_best);

    // Also verify copy-head + copy_wk_next score_candidates with OOV tokens & space_peers
    const fs::path cdir = tmp / "reflex_batch_copy_scorer";
    write_tiny_reflex(cdir, true, true);
    auto cm = brolm::hf::ReflexModel::load(cdir.string());
    CHECK(cm->has_copy_head());
    CHECK(cm->has_copy_next());

    std::vector<int32_t> peers(256, -1);
    peers[70] = 71;
    peers[71] = 70;
    std::vector<int32_t> cpref = prefix;
    cpref[10] = 70;
    std::vector<std::vector<int32_t>> csufs = suffixes;
    csufs[0].push_back(71);
    csufs[2].push_back(70);
    const auto cbatched = cm->score_candidates(cpref, csufs, pos_tok, neg_tok, &peers);
    CHECK(cbatched.margins.size() == csufs.size());
    double c_max_diff = 0.0;
    int cref_best = -1;
    float cref_best_m = -1e30f;
    for (std::size_t c = 0; c < csufs.size(); ++c) {
        std::vector<int32_t> full = cpref;
        full.insert(full.end(), csufs[c].begin(), csufs[c].end());
        const auto single = cm->score_candidates({}, {full}, pos_tok, neg_tok, &peers);
        const float ref_m = single.margins[0];
        c_max_diff = std::max(c_max_diff, std::abs(static_cast<double>(cbatched.margins[c] - ref_m)));
        if (ref_m > cref_best_m) { cref_best_m = ref_m; cref_best = static_cast<int>(c); }
    }
    std::printf("score_candidates(copy+oov) max_abs_diff = %.6g (best=%d ref=%d)\n", c_max_diff, cbatched.best_index, cref_best);
    CHECK(c_max_diff < 2e-3);
    CHECK(cbatched.best_index == cref_best);
}

void test_live_validator_masking(const fs::path& tmp) {
    // Build a ReflexModel where token 1 = `{"min":10,"max":`, token 2 = `12` (illegal),
    // token 3 = `15` (legal), token 4 = `20` (legal), token 5 = `}`, token 0 = EOS.
    // We force lm_head_short logits strongly toward `{"min":10,"max":` -> `12` -> `}`
    // when unconstrained, then verify `opts.validator` masks `12` mid-generation so
    // the model picks `15` and passes `validator.validate_json(...)` on the first pass!
    const fs::path dir = tmp / "reflex_smt_mask";
    write_tiny_reflex(dir, false, false);
    auto m = brolm::hf::ReflexModel::load(dir.string());

    std::vector<std::string> sl_pieces(64, "x");
    sl_pieces[0] = "";
    sl_pieces[1] = "{\"min\":10,\"max\":";
    sl_pieces[2] = "12";
    sl_pieces[3] = "15";
    sl_pieces[4] = "20";
    sl_pieces[5] = "}";

    brolm::VerifiedValidator val;
    val.add_field(brolm::FieldConstraint::integer("min", 0, 20));
    val.add_field(brolm::FieldConstraint::integer("max", 0, 20));
    val.add_constraint("min < max && max % 5 == 0");

    // Step 1: test ValidatorStreamMasker directly on synthetic logits where token 2 ("12") dominates
    {
        brolm::hf::ValidatorStreamMasker masker(&val, "");
        CHECK(!masker.active());
        masker.accept("{\"min\":10,\"max\":");
        CHECK(masker.active());
        std::vector<float> logits(64, -10.0f);
        logits[2] = 9.0f;  // "12" (illegal)
        logits[3] = 5.0f;  // "15" (legal)
        logits[4] = 3.0f;  // "20" (legal)
        logits[5] = 4.0f;  // "}" (illegal right now)
        masker.mask_logits(logits.data(), 64, sl_pieces, {});
        CHECK(!std::isfinite(logits[2]));
        CHECK(!std::isfinite(logits[5]));
        CHECK(logits[3] == 5.0f);
        CHECK(logits[4] == 3.0f);
        masker.accept("15}");
        CHECK(!masker.active());
    }

    // Step 1b: verify partial context_json without trailing delimiter is respected
    {
        brolm::hf::ValidatorStreamMasker masker(&val, "{\"min\":10");
        masker.accept("{\"max\":");
        CHECK(masker.active());
        std::vector<float> logits(64, -10.0f);
        logits[2] = 9.0f;  // "12" (illegal)
        logits[3] = 5.0f;  // "15" (legal)
        masker.mask_logits(logits.data(), 64, sl_pieces, {});
        CHECK(!std::isfinite(logits[2]));
        CHECK(logits[3] == 5.0f);
    }

    // Step 2: end-to-end ReflexModel::generate with opts.grammar + opts.validator!
    // Grammar allows `{"min":10,"max":(12|15|20)}` (so syntactically 12 is allowed by grammar,
    // while only 15 and 20 satisfy the SMT constraint `min < max && max % 5 == 0`!).
    brolm::Grammar g = brolm::Grammar::choice({
        "{\"min\":10,\"max\":12}",
        "{\"min\":10,\"max\":15}",
        "{\"min\":10,\"max\":20}",
    });

    auto dec_fn = [&](int32_t id) -> std::string {
        return (id >= 0 && id < static_cast<int32_t>(sl_pieces.size())) ? sl_pieces[static_cast<std::size_t>(id)] : "";
    };
    brolm::detail::GenerateOptions go;
    go.max_new_tokens = 6;
    go.stop_on_eos = true;
    go.sampling.temperature = 0.0f;
    go.grammar = &g;
    go.validator = &val;

    // Try several prompts so even if a random prompt would prefer 12, the validator always yields valid JSON!
    int valid_cnt = 0;
    for (int trial = 0; trial < 4; ++trial) {
        std::vector<int32_t> prompt = {10 + trial, 11 + trial, 12 + trial, 13 + trial, 14 + trial};
        const auto gen = m->generate(prompt, 0, go, &sl_pieces, dec_fn);
        std::string text;
        for (int32_t id : gen) text += dec_fn(id);
        const auto vr = val.validate_json(text);
        if (vr.valid) ++valid_cnt;
        CHECK(vr.valid);
    }
    std::printf("live validator masking: %d/4 first-pass SMT valid\n", valid_cnt);
}

void test_reflex_trainer_online_dagger(const fs::path& tmp) {
    // Verify online DAgger micro-updates on BOTH a standard shortlist ReflexModel
    // and a copy-head + copy_wk_next ReflexModel.
    for (int mode = 0; mode < 2; ++mode) {
        const bool with_copy = (mode == 1);
        const fs::path src = tmp / (with_copy ? "tr_copy_src" : "tr_std_src");
        const fs::path dst = tmp / (with_copy ? "tr_copy_dst" : "tr_std_dst");
        write_tiny_reflex(src, with_copy, with_copy);

        brolm::hf::ReflexTrainConfig tc;
        tc.lr = 3e-3f;
        tc.weight_decay = 0.0f;
        tc.label_smoothing = 0.01f;
        auto tr = brolm::hf::ReflexTrainer::from_checkpoint(src.string(), tc);
        CHECK(tr->has_copy_head() == with_copy);
        CHECK(tr->has_copy_next() == with_copy);

        std::vector<std::vector<int32_t>> seqs = with_copy
            ? std::vector<std::vector<int32_t>>{
                {1, 2, 75, 4, 5, 6, 7, 75, 9, 10, 11, 12},
                {2, 4, 88, 8, 10, 12, 14, 88, 18, 20, 22, 24},
              }
            : std::vector<std::vector<int32_t>>{
                {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24},
              };
        std::vector<int> plens = {7, 7};

        double first_loss = 0.0, last_loss = 0.0;
        for (int s = 0; s < 12; ++s) {
            const auto m = tr->train_step(seqs, plens);
            CHECK(m.active_tokens == 10);
            CHECK(m.step == s + 1);
            if (s == 0) first_loss = m.loss;
            last_loss = m.loss;
        }
        std::printf("ReflexTrainer(%s) online DAgger loss: %.4f -> %.4f\n",
                    with_copy ? "copy+next" : "shortlist", first_loss, last_loss);
        CHECK(last_loss < first_loss * 0.6);

        tr->save(dst.string());
        auto reloaded = brolm::hf::ReflexModel::load(dst.string());
        CHECK(reloaded->has_copy_head() == with_copy);
        CHECK(reloaded->has_copy_next() == with_copy);

        auto live = tr->load_model();
        // Verify load_model() is purely in-memory and creates no /tmp/brolm_reflex_live_* dirs.
        {
            std::error_code tec;
            int leaked = 0;
            for (const auto& entry : fs::directory_iterator(fs::temp_directory_path(), tec)) {
                if (entry.path().filename().string().rfind("brolm_reflex_live_", 0) == 0) ++leaked;
            }
            CHECK(leaked == 0);
        }
        brolm::detail::GenerateOptions go;
        go.max_new_tokens = 4;
        go.stop_on_eos = false;
        go.sampling.temperature = 0.0f;
        const std::vector<int32_t> p(seqs[0].begin(), seqs[0].begin() + 7);
        CHECK(live->generate(p, 0, go) == reloaded->generate(p, 0, go));
        CHECK(live->last_mean_margin() > 0.0);
        CHECK(live->last_min_margin() > 0.0);
    }
}

}  // namespace

int main() {
    bt::init();
    const fs::path tmp = fs::temp_directory_path() / "brolm_test_hf_reflex";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    test_space_peer_ids(tmp);
    test_lru_prefix_cache_and_copy_next(tmp);
    test_copy_wk_next_gradcheck();
    test_score_candidates_parity(tmp);
    test_live_validator_masking(tmp);
    test_reflex_trainer_online_dagger(tmp);

    fs::remove_all(tmp, ec);
    if (g_fails == 0) {
        std::printf("PASS: test_hf_reflex (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_hf_reflex (%d failures)\n", g_fails);
    return 1;
}
