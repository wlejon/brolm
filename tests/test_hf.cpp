// brolm::hf against Hugging Face transformers (fp32), for every checkpoint
// under weights/hf/<name>/ that tests/ref/hf_models.json has a record of.
// Checkpoints that are absent skip.
//
// Causal models: the last prompt position's top-20 logits within FP16
// rounding of the reference, the same top token, and the greedy
// continuation (reported; FP16 may part ways with fp32 at a near-tie, so
// only its first 4 tokens must agree). Encoders: hidden rows 0 and L-1 and
// the row mean within FP16 rounding.

#include "brolm/hf.h"
#include "brolm/detail/generate.h"

#include "brotensor/json.h"
#include "brotensor/ops.h"
#include "brotensor/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace bt = brotensor;
namespace fs = std::filesystem;

namespace {

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failed;
    }
}

std::vector<float> host_f32(const bt::Tensor& t) {
    bt::Tensor f;
    bt::cast(t, f, bt::Dtype::FP32);
    bt::Tensor h = f.to(bt::Device::CPU);
    return std::vector<float>(h.host_f32(), h.host_f32() + h.size());
}

std::vector<float> floats(const bt::json::Value& v) {
    std::vector<float> out;
    for (const auto& x : v.as_array()) out.push_back(static_cast<float>(x.as_number()));
    return out;
}

void test_model(const std::string& name, const fs::path& dir, const bt::json::Value& rec, int prompt_len) {
    std::vector<int32_t> ids(static_cast<std::size_t>(prompt_len));
    for (int i = 0; i < prompt_len; ++i) ids[static_cast<std::size_t>(i)] = 100 + (i * 7919) % 5000;

    auto m = brolm::hf::Model::load(dir.string());
    const bool causal = rec.find("causal")->as_bool();
    check(m->arch().causal == causal, name + ": causal/encoder read as the reference has it");

    if (causal) {
        bt::Tensor logits;
        m->allocate_cache(prompt_len + 32);
        m->forward_last(ids.data(), prompt_len, logits);
        const std::vector<float> got = host_f32(logits);
        const std::vector<float> top_val = floats(*rec.find("top_val"));
        const auto& top_idx = rec.find("top_idx")->as_array();
        double md = 0;
        for (std::size_t i = 0; i < top_val.size(); ++i) {
            const int idx = static_cast<int>(top_idx[i].as_number());
            md = std::max(md, static_cast<double>(std::fabs(got[static_cast<std::size_t>(idx)] - top_val[i])));
        }
        const int argmax = static_cast<int>(std::max_element(got.begin(), got.end()) - got.begin());
        const double scale = std::max(1.0, static_cast<double>(std::fabs(top_val[0])));

        brolm::detail::GenerateOptions g;
        g.max_new_tokens = 16;
        g.stop_on_eos = false;
        g.sampling.temperature = 0.0f;
        const std::vector<int32_t> greedy = brolm::detail::generate(*m, ids, -1, g);
        const auto& ref = rec.find("greedy")->as_array();
        int same = 0;
        while (same < static_cast<int>(greedy.size()) && greedy[static_cast<std::size_t>(same)] ==
                                                             static_cast<int32_t>(ref[static_cast<std::size_t>(same)].as_number()))
            ++same;
        std::printf("    [%s] top-20 logits max|diff| %.3e (top %.2f), argmax %d (ref %d), greedy %d/16 agree\n",
                    name.c_str(), md, top_val[0], argmax, static_cast<int>(top_idx[0].as_number()), same);
        check(md < 0.02 * scale + 0.05, name + ": top-20 logits within FP16 rounding");
        check(argmax == static_cast<int>(top_idx[0].as_number()), name + ": same top token");
        check(same >= 4, name + ": greedy continuation starts the same");
    } else {
        bt::Tensor hidden;
        m->encode(ids.data(), prompt_len, hidden);
        const std::vector<float> h = host_f32(hidden);
        const int H = hidden.cols, L = hidden.rows;
        const std::vector<float> r0 = floats(*rec.find("row0")), rl = floats(*rec.find("row_last")),
                                 mean = floats(*rec.find("mean"));
        double d0 = 0, dl = 0, dm = 0, mx = 0;
        for (int c = 0; c < H; ++c) {
            double s = 0;
            for (int r = 0; r < L; ++r) s += h[static_cast<std::size_t>(r) * H + c];
            const std::size_t cc = static_cast<std::size_t>(c);
            d0 = std::max(d0, static_cast<double>(std::fabs(h[cc] - r0[cc])));
            dl = std::max(dl, static_cast<double>(std::fabs(h[static_cast<std::size_t>(L - 1) * H + c] - rl[cc])));
            dm = std::max(dm, std::fabs(s / L - mean[cc]));
            mx = std::max(mx, static_cast<double>(std::fabs(r0[cc])));
        }
        std::printf("    [%s] hidden max|diff| row 0 %.3e, row L-1 %.3e, mean %.3e (max|h| %.2f)\n", name.c_str(), d0,
                    dl, dm, mx);
        const double tol = 0.02 * std::max(1.0, mx);
        check(d0 < tol && dl < tol && dm < tol, name + ": hidden states within FP16 rounding");
    }
}

}  // namespace

int main() {
    try {
        bt::init();
        const fs::path ref = fs::path(BROLM_SOURCE_DIR) / "tests/ref/hf_models.json";
        const fs::path weights = fs::path(BROLM_SOURCE_DIR) / "weights/hf";
        std::ifstream f(ref, std::ios::binary);
        if (!f) {
            std::printf("[skip] %s absent\n", ref.string().c_str());
            return 0;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        const bt::json::Value j = bt::json::parse(ss.str());
        const int prompt_len = static_cast<int>(j.find("prompt_len")->as_number());
        int ran = 0;
        for (const auto& [name, rec] : j.find("models")->as_object()) {
            const fs::path dir = weights / name;
            if (!fs::exists(dir / "config.json")) {
                std::printf("    [skip] %s: no checkpoint at %s\n", name.c_str(), dir.string().c_str());
                continue;
            }
            const bt::json::Value* own = rec.find("prompt_len");  // a record's own prompt, else the file's
            test_model(name, dir, rec, own ? static_cast<int>(own->as_number()) : prompt_len);
            ++ran;
        }
        if (g_failed) {
            std::printf("test_hf: %d check(s) failed\n", g_failed);
            return 1;
        }
        std::printf("test_hf: %d model(s), all checks passed\n", ran);
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
