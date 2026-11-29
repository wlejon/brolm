// brolm_bench_hf_vs_native — the same checkpoint through brolm::hf (no
// model-specific code) and through brolm's own implementation of it, on the
// same token ids: timing, and whether the outputs agree.
//
//   brolm_bench_hf_vs_native <dir> gemma2|qwen3|llm2vec [--prompt N] [--new N] [--reps R]
//
// Causal models: prefill of N synthetic ids, decode ms/token (one token fed
// back per step), and the 16-token greedy continuation of a fixed prompt from
// each. llm2vec: bidirectional encode of N ids and the hidden states' largest
// difference. The two models load one after the other (an 8B checkpoint
// twice does not fit a 24 GB card).

#include "brolm/gemma2.h"
#include "brolm/gemma2_config.h"
#include "brolm/hf.h"
#include "brolm/llm2vec.h"
#include "brolm/qwen.h"
#include "brolm/detail/generate.h"

#include "brotensor/json.h"
#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

std::vector<float> host_f32(const bt::Tensor& t) {
    bt::Tensor f;
    bt::cast(t, f, bt::Dtype::FP32);
    bt::Tensor h = f.to(bt::Device::CPU);
    return std::vector<float>(h.host_f32(), h.host_f32() + h.size());
}

struct Result {
    double load_ms = 0, prefill_ms = 0, decode_ms = 0, encode_ms = 0;
    std::vector<int32_t> greedy;
    std::vector<float> hidden;
};

struct Shards {
    std::vector<st::File> files;
    std::vector<const st::File*> ptrs;
    explicit Shards(const fs::path& dir) {
        std::vector<fs::path> paths;
        for (const auto& e : fs::directory_iterator(dir))
            if (e.path().extension() == ".safetensors") paths.push_back(e.path());
        std::sort(paths.begin(), paths.end());
        for (const auto& p : paths) files.push_back(st::File::open(p.string()));
        for (const auto& f : files) ptrs.push_back(&f);
    }
};

std::vector<int32_t> synth_ids(int n) {
    std::vector<int32_t> ids(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ids[static_cast<std::size_t>(i)] = 1000 + (i * 7919) % 20000;
    return ids;
}

// Times a causal model through its forward_last / allocate_cache surface.
template <class M>
void run_causal(M& m, int prompt, int new_tokens, int reps, Result& r) {
    const std::vector<int32_t> ids = synth_ids(prompt);
    bt::Tensor logits;
    r.prefill_ms = r.decode_ms = 1e30;
    for (int rep = 0; rep < reps + 1; ++rep) {
        m.allocate_cache(prompt + new_tokens + 1);
        auto t0 = clk::now();
        m.forward_last(ids.data(), prompt, logits);
        bt::sync_all();
        const double pre = ms_since(t0);
        int32_t tok = 1234;
        t0 = clk::now();
        for (int s = 0; s < new_tokens; ++s) m.forward_last(&tok, 1, logits);
        bt::sync_all();
        const double dec = ms_since(t0) / new_tokens;
        if (rep > 0) {
            r.prefill_ms = std::min(r.prefill_ms, pre);
            r.decode_ms = std::min(r.decode_ms, dec);
        }
    }
    brolm::detail::GenerateOptions g;
    g.max_new_tokens = 16;
    g.stop_on_eos = false;
    g.sampling.temperature = 0.0f;
    const std::vector<int32_t> fixed = {2, 651, 6037, 576, 6081, 603, 1000, 2000};
    r.greedy = brolm::detail::generate(m, fixed, -1, g);
}

template <class EncodeFn>
void run_encode(EncodeFn&& enc, int prompt, int reps, Result& r) {
    const std::vector<int32_t> ids = synth_ids(prompt);
    bt::Tensor hidden;
    r.encode_ms = 1e30;
    for (int rep = 0; rep < reps + 1; ++rep) {
        auto t0 = clk::now();
        enc(ids.data(), prompt, hidden);
        bt::sync_all();
        if (rep > 0) r.encode_ms = std::min(r.encode_ms, ms_since(t0));
    }
    r.hidden = host_f32(hidden);
}

brolm::qwen::Qwen3Config qwen3_config(const fs::path& dir) {
    std::ifstream f(dir / "config.json", std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const bt::json::Value j = bt::json::parse(ss.str());
    auto num = [&](const char* k) { return j.find(k)->as_number(); };
    brolm::qwen::Qwen3Config c;
    c.vocab_size = static_cast<int>(num("vocab_size"));
    c.hidden_size = static_cast<int>(num("hidden_size"));
    c.intermediate_size = static_cast<int>(num("intermediate_size"));
    c.num_hidden_layers = static_cast<int>(num("num_hidden_layers"));
    c.num_attention_heads = static_cast<int>(num("num_attention_heads"));
    c.num_key_value_heads = static_cast<int>(num("num_key_value_heads"));
    c.head_dim = static_cast<int>(num("head_dim"));
    c.rms_norm_eps = static_cast<float>(num("rms_norm_eps"));
    c.rope_theta = static_cast<float>(num("rope_theta"));
    c.tie_word_embeddings = j.find("tie_word_embeddings")->as_bool();
    return c;
}

void print(const char* who, const Result& r, bool causal) {
    if (causal) {
        std::printf("  %-8s load %7.0f ms   prefill %8.2f ms   decode %7.3f ms/token\n", who, r.load_ms, r.prefill_ms,
                    r.decode_ms);
    } else {
        std::printf("  %-8s load %7.0f ms   encode %8.2f ms\n", who, r.load_ms, r.encode_ms);
    }
}

int run(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: brolm_bench_hf_vs_native <dir> gemma2|qwen3|llm2vec [--prompt N] [--new N] [--reps R]\n");
        return 2;
    }
    const fs::path dir = argv[1];
    const std::string native = argv[2];
    int prompt = 128, new_tokens = 64, reps = 3;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--prompt") prompt = std::stoi(argv[i + 1]);
        else if (a == "--new") new_tokens = std::stoi(argv[i + 1]);
        else if (a == "--reps") reps = std::stoi(argv[i + 1]);
    }
    bt::init();
    const bool causal = native != "llm2vec";

    Result gen;
    {
        brolm::hf::LoadOptions o;
        o.bidirectional = !causal;
        auto t0 = clk::now();
        auto m = brolm::hf::Model::load(dir.string(), o);
        gen.load_ms = ms_since(t0);
        std::printf("%s", m->arch().describe().c_str());
        if (causal) run_causal(*m, prompt, new_tokens, reps, gen);
        else run_encode([&](const int32_t* ids, int L, bt::Tensor& h) { m->encode(ids, L, h); }, prompt, reps, gen);
    }
    bt::sync_all();

    Result nat;
    {
        auto t0 = clk::now();
        Shards sh(dir);
        if (native == "gemma2") {
            brolm::gemma::Gemma2Model m(brolm::gemma::Gemma2Config::from_safetensors_dir(dir.string()));
            m.load_weights(sh.ptrs);
            nat.load_ms = ms_since(t0);
            run_causal(m, prompt, new_tokens, reps, nat);
        } else if (native == "qwen3") {
            brolm::qwen::Qwen3Model m(qwen3_config(dir));
            m.load_weights(sh.ptrs);
            nat.load_ms = ms_since(t0);
            run_causal(m, prompt, new_tokens, reps, nat);
        } else if (native == "llm2vec") {
            brolm::llm2vec::Encoder m(brolm::llm2vec::Config::load((dir / "config.json").string()));
            m.load_weights(sh.ptrs);
            nat.load_ms = ms_since(t0);
            run_encode([&](const int32_t* ids, int L, bt::Tensor& h) { m.encode(ids, L, h); }, prompt, reps, nat);
        } else {
            throw std::runtime_error("unknown native model " + native);
        }
    }

    std::printf("\n%s, %d-token prompt%s:\n", native.c_str(), prompt,
                causal ? (", " + std::to_string(new_tokens) + " decoded").c_str() : "");
    print("generic", gen, causal);
    print("native", nat, causal);
    if (causal) {
        std::printf("  generic / native: prefill %.2fx, decode %.2fx\n", gen.prefill_ms / nat.prefill_ms,
                    gen.decode_ms / nat.decode_ms);
        int same = 0;
        for (std::size_t i = 0; i < std::min(gen.greedy.size(), nat.greedy.size()); ++i) {
            if (gen.greedy[i] != nat.greedy[i]) break;
            ++same;
        }
        std::printf("  greedy continuation: first %d of %zu tokens agree\n", same, gen.greedy.size());
    } else {
        double md = 0, mx = 0;
        for (std::size_t i = 0; i < std::min(gen.hidden.size(), nat.hidden.size()); ++i) {
            md = std::max(md, static_cast<double>(std::fabs(gen.hidden[i] - nat.hidden[i])));
            mx = std::max(mx, static_cast<double>(std::fabs(nat.hidden[i])));
        }
        std::printf("  generic / native: encode %.2fx\n", gen.encode_ms / nat.encode_ms);
        std::printf("  hidden states: max |diff| %.3e (max |h| %.3e)\n", md, mx);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brolm_bench_hf_vs_native: %s\n", e.what());
        return 1;
    }
}
