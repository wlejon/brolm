// Tests for brolm::hf's prompts: going back to a kept start of one, and
// pictures in a hybrid's rows (hf_prompt.cpp, hf_hybrid_state.cpp).
//
// The placement of a picture's rows is checked against the stack itself: the
// same rows read in other pieces, through the prefill and through the
// captured step, dense and past the QSA budget, must give the same logits.

#include "../src/hf_hybrid.h"
#include "tiny_hybrid.h"

#include "brotensor/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace brolm::hf;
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

std::vector<float> f32(const bt::Tensor& t) {
    if (t.dtype == bt::Dtype::FP32) return t.to_host_vector();
    bt::Tensor f;
    bt::cast(t, f, bt::Dtype::FP32);
    return f.to_host_vector();
}

float apart(const bt::Tensor& x, const bt::Tensor& y) {
    const auto a = f32(x), b = f32(y);
    if (a.size() != b.size()) return 1e9f;
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

std::vector<int32_t> tokens(int n, uint64_t seed) {
    tiny::Rng rng;
    rng.s = seed;
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) v.push_back(2 + static_cast<int32_t>(rng.next() % 120));
    return v;
}

constexpr float kSame = 2e-3f;

// Prompts that share a kept start are read on from it, and say the same.
void test_kept_starts(Model& m) {
    const std::vector<int32_t> shared = tokens(21, 7);
    const auto with = [&](const std::vector<int32_t>& rest) {
        std::vector<int32_t> v = shared;
        v.insert(v.end(), rest.begin(), rest.end());
        return v;
    };
    const auto fresh = [&](const std::vector<int32_t>& ids) {
        State s = m.make_state(128);
        bt::Tensor l;
        m.forward_last(s, ids.data(), static_cast<int>(ids.size()), l);
        return l;
    };
    m.reset_cache();
    bt::Tensor l;
    const auto a = with(tokens(9, 1)), b = with(tokens(14, 2));
    CHECK(m.read_prompt(m.make_prompt(a, {}, 21), 100, l) == 0);
    CHECK(apart(l, fresh(a)) < kSame);
    // Decoding moves the recurrent states on past the prompt.
    const std::vector<int32_t> said = tokens(6, 3);
    for (int32_t t : said) m.forward_last(&t, 1, l);

    CHECK(m.read_prompt(m.make_prompt(b, {}, 21), 100, l) == 21);
    CHECK(m.cache_len() == static_cast<int>(b.size()));
    CHECK(apart(l, fresh(b)) < kSame);
    // A conversation goes on from the end of its last prompt.
    auto longer = b;
    for (int32_t t : tokens(8, 4)) longer.push_back(t);
    CHECK(m.read_prompt(m.make_prompt(longer, {}, 21), 100, l) == static_cast<int>(b.size()));
    CHECK(apart(l, fresh(longer)) < kSame);
    // The same prompt again: its last token is read again for its logits.
    CHECK(m.read_prompt(m.make_prompt(longer, {}, 21), 100, l) == 21);
    CHECK(apart(l, fresh(longer)) < kSame);
    // One that begins otherwise shares nothing.
    auto other = b;
    other[3] = other[3] == 5 ? 6 : 5;
    CHECK(m.read_prompt(m.make_prompt(other, {}, 21), 100, l) == 0);
    CHECK(apart(l, fresh(other)) < kSame);
    // One that needs more room than the last had still goes on from its start.
    CHECK(m.read_prompt(m.make_prompt(other, {}, 21), 200, l) == 21);
    CHECK(apart(l, fresh(other)) < kSame);
    // With nothing to keep the cache is as large as was asked.
    m.allocate_cache(40);
    CHECK(m.read_prompt(m.make_prompt(a), 100, l) == 0);
    CHECK(m.read_prompt(m.make_prompt(a), 101, l) == 0);
    CHECK(apart(l, fresh(a)) < kSame);
    std::printf("ok: kept starts\n");
}

// Text around a 4 x 6 picture at rows [p, p + 24), its rows of random numbers.
struct Scene {
    std::vector<int32_t> ids;
    HyPictures pics;
    std::vector<float> rows;

    Scene(int p, int after, int H) {
        const int h = 4, w = 6, n = p + h * w + after;
        ids = tokens(n, 11);
        tiny::Rng rng;
        rows.resize(static_cast<std::size_t>(h) * w * H);
        for (float& v : rows) v = rng.f(0.2f);
        for (int i = 0; i < n; ++i) {
            const int k = i - p;
            const bool in = k >= 0 && k < h * w;
            const int past = i < p ? i : i - h * w + std::max(h, w);
            pics.t.push_back(in ? p : past);
            pics.h.push_back(in ? p + k / w : past);
            pics.w.push_back(in ? p + k % w : past);
            if (!in) continue;
            ids[static_cast<std::size_t>(i)] = 3;
            pics.at.push_back(i);
            pics.rows.push_back(rows.data() + static_cast<std::size_t>(k) * H);
        }
    }
    HyPictures part(int from, int to) const {
        HyPictures q;
        q.t.assign(pics.t.begin() + from, pics.t.begin() + to);
        q.h.assign(pics.h.begin() + from, pics.h.begin() + to);
        q.w.assign(pics.w.begin() + from, pics.w.begin() + to);
        for (std::size_t i = 0; i < pics.at.size(); ++i)
            if (pics.at[i] >= from && pics.at[i] < to) {
                q.at.push_back(pics.at[i] - from);
                q.rows.push_back(pics.rows[i]);
            }
        return q;
    }
};

void test_pictures(Hybrid& hy) {
    bt::Tensor whole, l;
    // Places and rows that are the text's own change nothing.
    {
        const auto ids = tokens(30, 5);
        const int n = static_cast<int>(ids.size());
        HyState a, b;
        hy.make_state(a, 64);
        hy.make_state(b, 64);
        hy.forward(a, ids.data(), n, true, whole, nullptr);
        HyPictures plain;
        for (int i = 0; i < n; ++i)
            for (auto* ax : {&plain.t, &plain.h, &plain.w}) ax->push_back(i);
        std::vector<float> own(static_cast<std::size_t>(n) * hy.a.H);
        hy.copy_embeds_f32(ids.data(), n, own.data());
        for (int i = 4; i < 20; ++i) {
            plain.at.push_back(i);
            plain.rows.push_back(own.data() + static_cast<std::size_t>(i) * hy.a.H);
        }
        hy.forward(b, ids.data(), n, true, l, nullptr, false, &plain);
        CHECK(apart(whole, l) < kSame);
        CHECK(b.delta == 0 && b.placed);
    }
    for (int p : {3, 17}) {
        const int after = 13;
        const Scene sc(p, after, hy.a.H);
        const int n = static_cast<int>(sc.ids.size()), end = n - after;
        HyState a;
        hy.make_state(a, 96);
        bt::Tensor rows, theirs;  // every row's, as the last may attend none that moved
        hy.forward(a, sc.ids.data(), n, true, whole, &rows, false, &sc.pics);
        CHECK(a.delta == 6 - 24);

        // The text before without places, the picture, then the text after by
        // the state's own count: at once, in two windows, and a step at a time.
        for (int way = 0; way < 3; ++way) {
            HyState s;
            hy.make_state(s, 96);
            hy.forward(s, sc.ids.data(), p, true, l, nullptr);
            const HyPictures pic = sc.part(p, end);
            hy.forward(s, sc.ids.data() + p, end - p, true, l, nullptr, false, &pic);
            if (way == 0) {
                bt::Tensor tail;
                hy.forward(s, sc.ids.data() + end, after, true, l, &tail);
                CHECK(apart(bt::Tensor::view(rows.device, static_cast<char*>(rows.data) +
                                                 static_cast<std::size_t>(end) * rows.cols * bt::dtype_size_bytes(rows.dtype),
                                             after, rows.cols, rows.dtype), tail) < kSame);
            } else if (way == 1) {
                // A speculative window past the picture, part of it taken back.
                std::vector<int32_t> window(sc.ids.begin() + end, sc.ids.begin() + end + 5);
                window[3] = 9;
                window[4] = 10;
                hy.forward(s, window.data(), 5, false, l, nullptr);
                hy.truncate(s, end + 3);
                hy.forward(s, sc.ids.data() + end + 3, after - 3, true, l, nullptr);
            } else {
                for (int i = end; i < n; ++i) hy.forward(s, sc.ids.data() + i, 1, true, l, nullptr);
            }
            const float d = apart(whole, l);
            std::printf("  picture at %d, way %d: %.6f\n", p, way, d);
            CHECK(d < kSame);
        }

        // Back to a mark from before the picture, and to one after it.
        HyState s;
        hy.make_state(s, 96);
        hy.forward(s, sc.ids.data(), p, true, l, nullptr);
        hy.mark(s);
        const HyPictures rest = sc.part(p, n), pic = sc.part(p, end);
        hy.forward(s, sc.ids.data() + p, end - p, true, l, nullptr, false, &pic);
        hy.mark(s);
        const auto others = tokens(7, 21);
        hy.forward(s, others.data(), 7, true, l, nullptr);
        hy.truncate(s, end);
        hy.forward(s, sc.ids.data() + end, after, true, l, nullptr);
        CHECK(apart(whole, l) < kSame);
        hy.truncate(s, p);
        CHECK(!s.placed && s.delta == 0 && s.marks.size() == 1);
        hy.forward(s, sc.ids.data() + p, n - p, true, l, nullptr, false, &rest);
        CHECK(apart(whole, l) < kSame);

        // Where the rows stand matters: the same rows in a line differ.
        HyPictures line = sc.pics;
        for (int i = 0; i < n; ++i)
            for (auto* ax : {&line.t, &line.h, &line.w}) (*ax)[static_cast<std::size_t>(i)] = i;
        HyState f;
        hy.make_state(f, 96);
        hy.forward(f, sc.ids.data(), n, true, l, &theirs, false, &line);
        std::printf("  picture at %d, in a line: %.6f\n", p, apart(rows, theirs));
        CHECK(apart(rows, theirs) > 10 * kSame);
        // So does where the text after it goes on from.
        HyPictures late = sc.pics;
        for (int i = end; i < n; ++i)
            for (auto* ax : {&late.t, &late.h, &late.w}) (*ax)[static_cast<std::size_t>(i)] = i;
        hy.make_state(f, 96);
        hy.forward(f, sc.ids.data(), n, true, l, &theirs, false, &late);
        std::printf("  picture at %d, text after by its index: %.6f\n", p, apart(rows, theirs));
        CHECK(apart(rows, theirs) > 10 * kSame);
    }
    std::printf("ok: pictures\n");
}

}  // namespace

int main() {
    bt::init();
    const fs::path dir = fs::temp_directory_path() / "brolm_test_hf_prompt";
    fs::remove_all(dir);
    tiny::write_tiny_hybrid(dir, 0.8f);
    {
        auto m = Model::load(dir.string());
        CHECK(!m->has_vision());
        test_kept_starts(*m);
        test_pictures(*hybrid_of(*m));
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (g_fails) {
        std::fprintf(stderr, "%d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("brolm_test_hf_prompt: all passed\n");
    return 0;
}
