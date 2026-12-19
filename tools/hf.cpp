// brolm_hf — run a Hugging Face checkpoint through brolm::hf, with no
// model-specific code.
//
//   brolm_hf describe <dir>
//       What the reader made of the checkpoint.
//   brolm_hf generate <dir> --ids 1,2,3 [--new N]
//       Greedy continuation of the token ids; prints the new ids.
//   brolm_hf bench <dir> [--prompt N] [--new N] [--reps R] [--profile]
//       Prefill and decode timing over synthetic ids; --profile then
//       prints brotensor's profile of one prefill and of the decode steps.
//   brolm_hf encode <dir> --ids 1,2,3 | --ids-file ids.i32 [--out file.f32] [--bidirectional]
//       Final hidden states (L x hidden, FP32).
//   brolm_hf see <dir> --image file.ppm [--max-pixels N] [--out file.f32]
//       The rows the checkpoint's vision tower makes of a picture (binary PPM).
//   brolm_hf logits <dir> --ids 1,2,3 [--image a.ppm [--next b.ppm]] [--out file.f32]
//       The logits after a prompt, the picture (or two frames of a video)
//       standing at its one placeholder id.
//   brolm_hf logits <dir> --ids 1,2,3 --by N [--head M] --out file.f32
//       Every position's logits, the first M ids read at once and the rest
//       N at a time (0: all at once): how much the way of reading matters.

#include "brolm/hf.h"
#include "brolm/hf_draft.h"
#include "brolm/detail/generate.h"

#include "brotensor/ops.h"
#include "brotensor/profile.h"
#include "brotensor/runtime.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace bt = brotensor;
using clk = std::chrono::steady_clock;

namespace {

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back(static_cast<int32_t>(std::stol(tok)));
    }
    return ids;
}

// A binary PPM (P6, 8 bits) as 3 x h x w floats in [0, 1].
std::vector<float> read_ppm(const std::string& path, int& w, int& h) {
    std::ifstream f(path, std::ios::binary);
    std::string magic;
    int top = 0;
    if (!(f >> magic >> w >> h >> top) || magic != "P6" || top != 255 || w <= 0 || h <= 0)
        throw std::runtime_error(path + ": not an 8-bit binary PPM");
    f.get();
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<unsigned char> rgb(3 * n);
    if (!f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size())))
        throw std::runtime_error(path + ": cut short");
    std::vector<float> chw(3 * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < 3; ++c) chw[c * n + i] = static_cast<float>(rgb[3 * i + c]) / 255.0f;
    return chw;
}

std::vector<float> to_host_f32(const bt::Tensor& t) {
    bt::Tensor f;
    bt::cast(t, f, bt::Dtype::FP32);
    bt::Tensor h = f.to(bt::Device::CPU);
    const float* p = h.host_f32();
    return std::vector<float>(p, p + h.size());
}

int run(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: brolm_hf describe|generate|bench|encode|see|logits <dir> [--ids a,b,c] [--new N] "
                     "[--prompt N] [--reps R] [--out file] [--bidirectional] [--bf16] [--q4-trunk] "
                     "[--draft <dir>] [--draft-k K]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string dir = argv[2];
    std::string ids_s, out, image, next_image;
    int head = 0, by = -1;
    int new_tokens = 32, prompt = 128, reps = 3, max_pixels = 1 << 20;
    float draft_margin = 0.0f, draft_stop_margin = 0.0f;
    bool profile = false;
    brolm::hf::LoadOptions opts;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--ids") ids_s = next();
        else if (a == "--ids-file") {
            std::ifstream f(next(), std::ios::binary);
            int32_t v;
            while (f.read(reinterpret_cast<char*>(&v), sizeof v)) ids_s += std::to_string(v) + ",";
        }
        else if (a == "--new") new_tokens = std::stoi(next());
        else if (a == "--prompt") prompt = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--profile") profile = true;
        else if (a == "--out") out = next();
        else if (a == "--image") image = next();
        else if (a == "--next") next_image = next();
        else if (a == "--head") head = std::stoi(next());
        else if (a == "--by") by = std::stoi(next());
        else if (a == "--max-pixels") max_pixels = std::stoi(next());
        else if (a == "--bidirectional") opts.bidirectional = true;
        else if (a == "--bf16") opts.bf16 = true;
        else if (a == "--q4-trunk") opts.q4_trunk = true;
        else if (a == "--draft") opts.draft_path = next();
        else if (a == "--draft-k") opts.draft_k = std::stoi(next());
        else if (a == "--draft-margin") draft_margin = std::stof(next());
        else if (a == "--draft-stop-margin") draft_stop_margin = std::stof(next());
        else throw std::runtime_error("unknown option " + a);
    }

    auto t0 = clk::now();
    auto model = brolm::hf::Model::load(dir, opts);
    const double load_ms = ms_since(t0);
    const brolm::hf::Arch& a = model->arch();
    std::printf("%s", a.describe().c_str());
    std::printf("load %.0f ms\n", load_ms);
    if (cmd == "describe") return 0;

    if (cmd == "encode") {
        const std::vector<int32_t> ids = parse_ids(ids_s);
        if (ids.empty()) throw std::runtime_error("encode needs --ids");
        bt::Tensor hidden;
        model->encode(ids.data(), static_cast<int>(ids.size()), hidden);
        const std::vector<float> h = to_host_f32(hidden);
        std::printf("hidden (%d x %d): [0..4] %.5f %.5f %.5f %.5f\n", hidden.rows, hidden.cols, h[0], h[1], h[2],
                    h[3]);
        if (!out.empty()) {
            std::ofstream f(out, std::ios::binary);
            f.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size() * sizeof(float)));
        }
        return 0;
    }

    if (cmd == "see") {
        if (image.empty()) throw std::runtime_error("see needs --image");
        int w = 0, h = 0;
        const std::vector<float> chw = read_ppm(image, w, h);
        t0 = clk::now();
        const auto pic = model->see(chw.data(), h, w, max_pixels);
        std::printf("picture %d x %d: %d x %d rows, %.1f ms\n", w, h, pic->h, pic->w, ms_since(t0));
        if (!out.empty()) {
            std::ofstream f(out, std::ios::binary);
            f.write(reinterpret_cast<const char*>(pic->rows.data()),
                    static_cast<std::streamsize>(pic->rows.size() * sizeof(float)));
        }
        return 0;
    }

    if (cmd == "logits") {
        const std::vector<int32_t> ids = parse_ids(ids_s);
        if (ids.empty()) throw std::runtime_error("logits needs --ids");
        std::vector<std::shared_ptr<const brolm::hf::Picture>> pics;
        if (!image.empty()) {
            int w = 0, h = 0, nw = 0, nh = 0;
            const std::vector<float> chw = read_ppm(image, w, h);
            std::vector<float> second;
            if (!next_image.empty()) {
                second = read_ppm(next_image, nw, nh);
                if (nw != w || nh != h) throw std::runtime_error("--next is another size than --image");
            }
            pics.push_back(model->see(chw.data(), h, w, max_pixels, second.empty() ? nullptr : second.data()));
        }
        if (by >= 0) {
            // Every position's row: the first `head` ids at once, then `by` at a time (0: the rest at once).
            if (!pics.empty()) throw std::runtime_error("logits --by reads text only");
            const int L = static_cast<int>(ids.size());
            std::ofstream f(out, std::ios::binary);
            model->allocate_cache(L + 1);
            for (int at = 0; at < L;) {
                const int n = at < head ? head - at : std::min(by > 0 ? by : L, L - at);
                bt::Tensor rows;
                model->forward(ids.data() + at, n, rows);
                const std::vector<float> h = to_host_f32(rows);
                f.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size() * sizeof(float)));
                at += n;
            }
            return 0;
        }
        const brolm::hf::Prompt p = model->make_prompt(ids, std::move(pics));
        bt::Tensor logits;
        model->read_prompt(p, static_cast<int>(p.ids.size()) + 1, logits);
        const std::vector<float> row = to_host_f32(logits);
        const auto top = std::max_element(row.begin(), row.end());
        std::printf("%zu tokens read; highest logit %.5f at %d\n", p.ids.size(), *top,
                    static_cast<int>(top - row.begin()));
        if (!out.empty()) {
            std::ofstream f(out, std::ios::binary);
            f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
        }
        return 0;
    }

    if (cmd == "generate") {
        const std::vector<int32_t> ids = parse_ids(ids_s);
        if (ids.empty()) throw std::runtime_error("generate needs --ids");
        brolm::detail::GenerateOptions g;
        g.max_new_tokens = new_tokens;
        g.stop_on_eos = false;
        g.sampling.temperature = 0.0f;
        g.spec_accept_margin = draft_margin;
        g.draft_stop_margin = draft_stop_margin;
        t0 = clk::now();
        const std::vector<int32_t> got = brolm::detail::generate(*model, ids, -1, g);
        const double ms = ms_since(t0);
        std::printf("generated:");
        for (int32_t id : got) std::printf(" %d", id);
        std::printf("\n%.1f ms (%.2f ms/token, %.2f tok/s)\n", ms,
                    got.empty() ? 0.0 : ms / static_cast<double>(got.size()),
                    ms > 0.0 ? static_cast<double>(got.size()) * 1000.0 / ms : 0.0);
        if (model->has_draft() && model->draft_k() > 0) {
            const auto st = model->last_spec_stats();
            std::printf("spec: K=%d steps=%lld drafted=%lld accepted=%lld (accept=%.1f%%, avg_tok/step=%.2f) "
                        "draft=%.1f ms verify=%.1f ms\n",
                        model->draft_k(), static_cast<long long>(st.verify_steps),
                        static_cast<long long>(st.drafted), static_cast<long long>(st.accepted),
                        st.acceptance_rate() * 100.0, st.mean_tokens_per_step(), st.draft_ms, st.verify_ms);
        }
        return 0;
    }

    if (cmd == "bench") {
        std::vector<int32_t> ids(static_cast<std::size_t>(prompt));
        for (int i = 0; i < prompt; ++i)
            ids[static_cast<std::size_t>(i)] = (1000 + (i * 7919) % 20000) % std::max(1, a.vocab_size);
        if (!a.causal) {
            bt::Tensor hidden;
            double best = 1e30;
            for (int r = 0; r < reps + 1; ++r) {
                t0 = clk::now();
                model->encode(ids.data(), prompt, hidden);
                bt::sync_all();
                if (r > 0) best = std::min(best, ms_since(t0));
            }
            std::printf("encode %d tokens: %.2f ms\n", prompt, best);
            return 0;
        }
        if (model->has_draft() && model->draft_k() > 0) {
            const double d_ms = model->draft_model()->bench_step_ms(*model, 100);
            std::printf("draft isolated step: %.3f ms/token (%.1f tok/s)\n", d_ms, 1000.0 / std::max(d_ms, 1e-6));
            brolm::detail::GenerateOptions g;
            g.max_new_tokens = new_tokens;
            g.stop_on_eos = false;
            g.sampling.temperature = 0.0f;
            double best_spec = 1e30;
            brolm::hf::SpecStats best_st;
            for (int r = 0; r < reps + 1; ++r) {
                t0 = clk::now();
                const auto got = brolm::detail::generate(*model, ids, -1, g);
                const double ms = ms_since(t0);
                if (r > 0 && !got.empty() && ms / static_cast<double>(got.size()) < best_spec) {
                    best_spec = ms / static_cast<double>(got.size());
                    best_st = model->last_spec_stats();
                }
            }
            std::printf("speculative (K=%d) %d tokens: %.3f ms/token (%.2f tok/s), accept=%.1f%%, avg=%.2f tok/step\n",
                        model->draft_k(), new_tokens, best_spec, 1000.0 / std::max(best_spec, 1e-6),
                        best_st.acceptance_rate() * 100.0, best_st.mean_tokens_per_step());
            return 0;
        }
        double best_pre = 1e30, best_dec = 1e30;
        bt::Tensor logits;
        for (int r = 0; r < reps + 1; ++r) {
            model->allocate_cache(prompt + new_tokens + 1);
            t0 = clk::now();
            model->forward_last(ids.data(), prompt, logits);
            bt::sync_all();
            const double pre = ms_since(t0);
            int32_t tok = 1234;
            t0 = clk::now();
            for (int s = 0; s < new_tokens; ++s) model->forward_last(&tok, 1, logits);
            bt::sync_all();
            const double dec = ms_since(t0) / new_tokens;
            if (r > 0) {
                best_pre = std::min(best_pre, pre);
                best_dec = std::min(best_dec, dec);
            }
        }
        std::printf("prefill %d tokens: %.2f ms; decode: %.3f ms/token\n", prompt, best_pre, best_dec);
        if (profile) {
            model->allocate_cache(prompt + new_tokens + 1);
            bt::profile_begin();
            model->forward_last(ids.data(), prompt, logits);
            std::printf("--- prefill %d tokens\n%s", prompt, bt::profile_end(1).c_str());
            int32_t tok = 1234;
            model->forward_last(&tok, 1, logits);  // the warm step captures the graph
            bt::profile_begin();
            for (int s = 1; s < new_tokens; ++s) model->forward_last(&tok, 1, logits);
            std::printf("--- decode, per token\n%s", bt::profile_end(new_tokens - 1).c_str());
        }
        return 0;
    }
    throw std::runtime_error("unknown command " + cmd);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brolm_hf: %s\n", e.what());
        return 1;
    }
}
