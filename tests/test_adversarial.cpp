// Adversarial & fuzz regression tests for brolm:
// - Malformed / truncated / out-of-range GGUF and tokenizer JSON files
// - Invalid UTF-8 sequences & OOB token IDs across Qwen, Gemma, Mistral tokenizers
// - Sampler NaN / +Inf / -Inf logits, NaN temperature, OOB context IDs
// - Concurrent sampler & tokenizer execution (TSan coverage)

#include "brolm/gemma_tokenizer.h"
#include "brolm/mistral_tokenizer.h"
#include "brolm/qwen.h"
#include "brolm/qwen_tokenizer.h"
#include "brolm/sampler.h"
#include "brotensor/gguf.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("  FAIL  %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

template <typename F>
bool throws_any(F&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

std::filesystem::path write_tmp(const char* name, const std::string& content) {
    auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream os(p, std::ios::binary | std::ios::trunc);
    os.write(content.data(), static_cast<std::streamsize>(content.size()));
    return p;
}

void remove_quiet(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

void test_corrupt_gguf_and_tokenizers() {
    std::printf("test_corrupt_gguf_and_tokenizers\n");

    // Truncated & corrupt GGUF headers.
    const std::vector<std::string> bad_ggufs = {
        "",
        "GGUF",
        std::string("GGUF\x03\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff\x01\x00\x00\x00\x00\x00\x00\x00", 24),
        std::string("GGUF\x63\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", 24),
        std::string("BAD!\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", 24),
    };
    for (std::size_t i = 0; i < bad_ggufs.size(); ++i) {
        auto p = write_tmp("brolm_adv_bad.gguf", bad_ggufs[i]);
        CHECK(throws_any([&] {
            auto f = brotensor::gguf::File::open(p.string());
            (void)brolm::qwen::Tokenizer::from_gguf(f);
        }));
        remove_quiet(p);
    }

    // Gemma tokenizer: float-cast-overflow ID (1e30), negative ID, non-numeric ID, malformed merges.
    const std::vector<std::string> bad_gemma = {
        R"({"model":{"type":"BPE","vocab":{"a":1e30},"merges":[]}})",
        R"({"model":{"type":"BPE","vocab":{"a":-5},"merges":[]}})",
        R"({"model":{"type":"BPE","vocab":{"a":"not_a_num"},"merges":[]}})",
        R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[]},"added_tokens":[{"content":"<x>","id":1e30}]})",
        R"({"model":{"type":"BPE","vocab":{},"merges":[]}})",
        R"({not valid json)",
    };
    for (const auto& js : bad_gemma) {
        auto p = write_tmp("brolm_adv_gemma.json", js);
        CHECK(throws_any([&] { (void)brolm::gemma::Tokenizer::load(p.string()); }));
        remove_quiet(p);
    }

    // Qwen tokenizer: float-cast-overflow ID (1e30), negative ID, bad merges.
    const std::vector<std::string> bad_qwen = {
        R"({"model":{"type":"BPE","vocab":{"a":1e30},"merges":[]}})",
        R"({"model":{"type":"BPE","vocab":{"a":-1},"merges":[]}})",
        R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[["only_one"]]}})",
        R"({"model":{"type":"BPE","vocab":{"a":0},"merges":["nospace"]}})",
        R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[]},"added_tokens":[{"content":"<x>","id":1e30}]})",
        R"({truncated)",
    };
    for (const auto& js : bad_qwen) {
        auto p = write_tmp("brolm_adv_qwen.json", js);
        CHECK(throws_any([&] { (void)brolm::qwen::Tokenizer::from_tokenizer_json(p.string()); }));
        remove_quiet(p);
    }

    // Deeply nested JSON into Mistral tokenizer (must reject cleanly without stack overflow).
    std::string deep(400, '[');
    deep += std::string(400, ']');
    {
        auto p = write_tmp("brolm_adv_mistral_deep.json", deep);
        CHECK(throws_any([&] { (void)brolm::mistral::Tokenizer::load(p.string()); }));
        remove_quiet(p);
    }
}

void test_invalid_utf8_and_oob_decode() {
    std::printf("test_invalid_utf8_and_oob_decode\n");
    const std::string minimal_gemma =
        R"({"model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"<unk>":3,"a":4,"<0x80>":5,"<0xFF>":6},"merges":[["a",123]]}})";
    auto gp = write_tmp("brolm_adv_gemma_ok.json", minimal_gemma);
    auto gtok = brolm::gemma::Tokenizer::load(gp.string());
    remove_quiet(gp);

    const std::string minimal_qwen =
        R"({"model":{"type":"BPE","vocab":{"a":0,"b":1,"<|endoftext|>":2},"merges":[]}})";
    auto qp = write_tmp("brolm_adv_qwen_ok.json", minimal_qwen);
    auto qtok = brolm::qwen::Tokenizer::from_tokenizer_json(qp.string());
    remove_quiet(qp);

    // Invalid UTF-8 sequences: lone continuation, overlong NUL, UTF-16 surrogate,
    // truncated 4-byte sequence, 0xFF bytes, embedded NUL.
    const std::vector<std::string> bad_utf8 = {
        std::string("\x80\x81\xBF", 3),
        std::string("\xC0\xAF", 2),
        std::string("\xED\xA0\x80", 3),
        std::string("\xF0\x90\x80", 3),
        std::string("\xFF\xFE\x00a\x00", 5),
        std::string(""),
    };
    for (const auto& s : bad_utf8) {
        auto gids = gtok.encode(s, true, true);
        CHECK(gids.size() >= 2);
        (void)gtok.decode(gids, false);

        auto qids = qtok.encode(s);
        (void)qtok.decode(qids);
    }

    // OOB / negative token IDs on decode must not crash or read OOB.
    const std::vector<int32_t> bad_ids = {-999999, -1, 0, 9999999, INT32_MAX, INT32_MIN};
    (void)gtok.decode(bad_ids, false);
    (void)gtok.decode(bad_ids, true);
    (void)qtok.decode(bad_ids);
}

void test_sampler_nan_inf_and_concurrency() {
    std::printf("test_sampler_nan_inf_and_concurrency\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    std::vector<float> logits(64, 0.0f);
    for (int i = 0; i < 64; ++i) {
        if (i % 5 == 0) logits[static_cast<std::size_t>(i)] = qnan;
        else if (i == 7) logits[static_cast<std::size_t>(i)] = pinf;
        else if (i % 9 == 0) logits[static_cast<std::size_t>(i)] = ninf;
        else logits[static_cast<std::size_t>(i)] = static_cast<float>(i) * 0.05f;
    }

    brolm::SamplingParams p;
    p.temperature = 0.8f;
    p.top_k = 16;
    p.top_p = 0.9f;
    p.min_p = 0.05f;
    p.repetition_penalty = 1.2f;
    p.frequency_penalty = 0.1f;
    p.presence_penalty = 0.1f;
    p.dry_multiplier = 0.5f;

    // Context with OOB / negative token IDs.
    const std::vector<int32_t> bad_ctx = {-10, 0, 7, 9999, INT32_MAX, 3, 4};

    auto probs = brolm::compute_sampling_probs(
        logits.data(), static_cast<int>(logits.size()), p,
        bad_ctx.data(), static_cast<int>(bad_ctx.size()));
    CHECK(probs.size() == logits.size());
    for (float pr : probs) CHECK(std::isfinite(pr) && pr >= 0.0f);

    std::mt19937_64 rng(42);
    const int tok = brolm::sample_token(
        logits.data(), static_cast<int>(logits.size()), p, rng,
        bad_ctx.data(), static_cast<int>(bad_ctx.size()));
    CHECK(tok >= 0 && tok < static_cast<int>(logits.size()));

    // NaN temperature & all-NaN logits must fall back cleanly.
    brolm::SamplingParams p_nan = p;
    p_nan.temperature = qnan;
    const int tok_nan_t = brolm::sample_token(
        logits.data(), static_cast<int>(logits.size()), p_nan, rng);
    CHECK(tok_nan_t >= 0 && tok_nan_t < static_cast<int>(logits.size()));

    std::vector<float> all_nan(32, qnan);
    const int tok_all_nan = brolm::sample_token(
        all_nan.data(), static_cast<int>(all_nan.size()), p, rng);
    CHECK(tok_all_nan >= 0 && tok_all_nan < 32);

    // Multi-threaded sampling & probability computation (TSan check).
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937_64 trng(100u + static_cast<uint64_t>(t));
            for (int iter = 0; iter < 100; ++iter) {
                int id = brolm::sample_token(
                    logits.data(), static_cast<int>(logits.size()), p, trng,
                    bad_ctx.data(), static_cast<int>(bad_ctx.size()));
                if (id < 0 || id >= static_cast<int>(logits.size())) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(bad.load() == 0);
}

}  // namespace

int main() {
    test_corrupt_gguf_and_tokenizers();
    test_invalid_utf8_and_oob_decode();
    test_sampler_nan_inf_and_concurrency();

    if (g_failures == 0) {
        std::printf("\nall brolm adversarial tests passed\n");
        return 0;
    }
    std::printf("\n%d failure(s)\n", g_failures);
    return 1;
}
