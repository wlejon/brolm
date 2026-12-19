// brolm::hf — reading a prompt: the pictures in it, and the part of it the
// model's own cache already holds.
//
// A picture goes through the checkpoint's vision tower (Qwen3.5's, whose
// shape Qwen4's shares) and its rows stand where its placeholder token stood.
// Consecutive prompts often begin alike, with the same instructions or the
// same conversation, so a read goes back to the longest kept start the two
// share and reads on from there. A dense decoder's cache can be cut at any
// length; a hybrid's recurrent states are only whole where they were kept:
// at Prompt::keep and at the end of the last prompt.

#include "hf_hybrid.h"
#include "hf_internal.h"

#include "brolm/detail/compute.h"
#include "brolm/hf_draft.h"
#include "brolm/qwen35_preprocessor.h"
#include "brolm/qwen35_vision.h"

#include <algorithm>
#include <cstring>

namespace brolm::hf {

using namespace impl;

namespace {

// Starts of the last prompt kept at Prompt::keep, beside the one at its end.
constexpr std::size_t kKeeps = 3;
// Pictures whose rows are remembered, a conversation showing them again each turn.
constexpr std::size_t kSeen = 8;

uint64_t hash(const void* p, std::size_t n, uint64_t h = 1469598103934665603ULL) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}

std::vector<float> to_f32(const bt::Tensor& t) {
    bt::Tensor f;
    if (t.dtype != bt::Dtype::FP32) bt::cast(t, f, bt::Dtype::FP32);
    return (t.dtype == bt::Dtype::FP32 ? t : f).to_host_vector();
}

}  // namespace

struct Sight {
    std::unique_ptr<qwen35::VisionTower> tower;
    int pad = -1, video_pad = -1;
    std::vector<std::shared_ptr<const Picture>> seen;  // the latest last
};

struct Reading {
    std::vector<uint64_t> keys;  // what the cache's first rows were read from
    struct Keep {
        int len = 0;
        bool asked = false;      // at a Prompt::keep, not at a prompt's end
        bt::Tensor last_hidden;  // of its last token, when the drafter read along
    };
    std::vector<Keep> keeps;
    DraftState draft;
    int draft_rows = 0;  // rows of `draft` that go with `keys`
};

void load_sight(Model::Impl& I, const HfConfig& cfg, const std::vector<const st::File*>& shards) {
    const json::Value* v = cfg.root.find("vision_config");
    if (!I.hy || !v || !v->is_object()) return;
    const bool has = std::any_of(shards.begin(), shards.end(),
                                 [](const st::File* f) { return f->find("model.visual.patch_embed.proj.weight"); });
    if (!has) return;
    const auto of = [&](const json::Value& o, const char* k, int def) {
        const json::Value* x = o.find(k);
        return x && x->is_number() ? static_cast<int>(x->as_number()) : def;
    };
    if (const json::Value* d = v->find("deepstack_visual_indexes"); d && d->is_array() && !d->as_array().empty())
        fail("the vision tower's deepstack layers are not supported on a hybrid model");
    qwen35::Qwen35Config::Vision c;
    c.depth = of(*v, "depth", c.depth);
    c.hidden_size = of(*v, "hidden_size", c.hidden_size);
    c.num_heads = of(*v, "num_heads", c.num_heads);
    c.intermediate_size = of(*v, "intermediate_size", c.intermediate_size);
    c.in_channels = of(*v, "in_channels", c.in_channels);
    c.patch_size = of(*v, "patch_size", c.patch_size);
    c.temporal_patch_size = of(*v, "temporal_patch_size", c.temporal_patch_size);
    c.spatial_merge_size = of(*v, "spatial_merge_size", c.spatial_merge_size);
    c.out_hidden_size = of(*v, "out_hidden_size", c.out_hidden_size);
    c.num_position_embeddings = of(*v, "num_position_embeddings", c.num_position_embeddings);
    auto s = std::make_shared<Sight>();
    s->tower = std::make_unique<qwen35::VisionTower>(c, I.hy->a.H);
    s->tower->load_weights(shards);
    s->pad = of(cfg.root, "image_token_id", -1);
    s->video_pad = of(cfg.root, "video_token_id", -1);
    I.sight = std::move(s);
}

Hybrid* hybrid_of(Model& m) { return m.impl_->hy.get(); }

bool Model::has_vision() const { return impl_->sight != nullptr; }

std::shared_ptr<const Picture> Model::see(const float* chw, int H, int W, int max_pixels, const float* next) {
    if (!impl_->sight) fail("this checkpoint has no vision tower");
    Sight& S = *impl_->sight;
    const std::size_t n = static_cast<std::size_t>(3) * H * W * sizeof(float);
    const int dims[3] = {H, W, max_pixels};
    uint64_t key = hash(chw, n, hash(dims, sizeof(dims)));
    if (next) key = hash(next, n, key);
    for (std::size_t i = 0; i < S.seen.size(); ++i)
        if (S.seen[i]->key == key) {
            std::rotate(S.seen.begin() + static_cast<std::ptrdiff_t>(i), S.seen.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                        S.seen.end());
            return S.seen.back();
        }
    const auto& c = S.tower->config();
    qwen35::PreprocessConfig pp;
    pp.patch_size = c.patch_size;
    pp.temporal_patch_size = c.temporal_patch_size;
    pp.merge_size = c.spatial_merge_size;
    pp.max_pixels = std::max(max_pixels, pp.min_pixels);
    const qwen35::PreprocessedImage im = qwen35::preprocess_image(chw, H, W, pp, next);
    const bt::Tensor host = bt::Tensor::from_host(im.patches.host_f32(), im.patches.rows, im.patches.cols);
    bt::Tensor patches, out;
    const bt::Dtype dt = brolm::compute_dtype();
    if (dt != bt::Dtype::FP32) bt::cast(host, patches, dt);
    S.tower->forward(dt == bt::Dtype::FP32 ? host : patches, im.grid_t, im.grid_h, im.grid_w, out);
    auto p = std::make_shared<Picture>();
    p->h = im.grid_h / im.merge_size;
    p->w = im.grid_w / im.merge_size;
    p->key = key;
    p->rows = to_f32(out);
    S.seen.push_back(p);
    if (S.seen.size() > kSeen) S.seen.erase(S.seen.begin());
    return p;
}

Prompt Model::make_prompt(const std::vector<int32_t>& ids, std::vector<std::shared_ptr<const Picture>> pictures,
                          int keep) const {
    Prompt p;
    const Sight* S = impl_->sight.get();
    std::size_t n = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (static_cast<int>(i) == keep) p.keep = static_cast<int>(p.ids.size());
        if (!S || (ids[i] != S->pad && ids[i] != S->video_pad)) {
            p.ids.push_back(ids[i]);
            continue;
        }
        if (n == pictures.size()) fail("the prompt has more picture placeholders than pictures");
        const Picture& pic = *pictures[n++];
        p.at.push_back(static_cast<int>(p.ids.size()));
        p.ids.insert(p.ids.end(), static_cast<std::size_t>(pic.h) * pic.w, ids[i]);
    }
    if (n != pictures.size()) fail("the prompt has fewer picture placeholders than pictures");
    if (keep >= static_cast<int>(ids.size())) p.keep = static_cast<int>(p.ids.size());
    p.pictures = std::move(pictures);
    return p;
}

DraftState& Model::draft_state() {
    if (!impl_->reading) impl_->reading = std::make_shared<Reading>();
    return impl_->reading->draft;
}

void Model::forget_prompt(int len) {
    Reading* R = impl_->reading.get();
    if (!R) return;
    if (static_cast<int>(R->keys.size()) > len) R->keys.resize(static_cast<std::size_t>(len));
    R->draft_rows = std::min(R->draft_rows, std::max(0, len - 1));
    std::erase_if(R->keeps, [&](const Reading::Keep& k) { return k.len > len; });
}

// Tokens the cache holds at least, once prompts share a start.
static constexpr int kSharedRoom = 8192;

int Model::read_prompt(const Prompt& p, int capacity, bt::Tensor& logits, bt::Tensor* last_hidden) {
    Impl& I = *impl_;
    const int L = static_cast<int>(p.ids.size());
    const bool drafting = last_hidden != nullptr;
    if (L == 0) fail("read_prompt: the prompt is empty");
    if (!I.a.causal) fail("read_prompt: an encoder reads no prompt");
    if (drafting && !I.draft) fail("read_prompt: no drafter is loaded");
    if (!p.pictures.empty() && !I.hy) fail("read_prompt: this model takes no pictures");
    capacity = std::max(capacity, L);
    if (!I.reading) I.reading = std::make_shared<Reading>();
    Reading& R = *I.reading;

    // Every row's key, and with pictures its place.
    std::vector<uint64_t> keys(p.ids.begin(), p.ids.end());
    HyPictures all;
    if (!p.pictures.empty()) {
        std::size_t n = 0;
        int32_t pos = 0;
        for (int i = 0; i < L;) {
            if (n < p.at.size() && p.at[n] == i) {
                const Picture& pic = *p.pictures[n++];
                for (int h = 0; h < pic.h; ++h)
                    for (int w = 0; w < pic.w; ++w, ++i) {
                        keys[static_cast<std::size_t>(i)] = hash(&i, sizeof(i), pic.key) | (1ULL << 63);
                        all.t.push_back(pos);
                        all.h.push_back(pos + h);
                        all.w.push_back(pos + w);
                        all.at.push_back(i);
                        all.rows.push_back(pic.rows.data() + (static_cast<std::size_t>(h) * pic.w + w) * I.hy->a.H);
                    }
                pos += std::max(pic.h, pic.w);
            } else {
                for (auto* ax : {&all.t, &all.h, &all.w}) ax->push_back(pos);
                ++pos;
                ++i;
            }
        }
    }

    // Where to go on from. At least one token is read, for its logits.
    int base = 0;
    if (!own_ || own_->capacity() < capacity) {
        // Prompts that share a start come one after another, each a little
        // longer: room for those too, as a new cache has to read it all again.
        int room = std::max(capacity, own_ ? own_->capacity() : 0);
        if (p.keep > 0) room = std::max(capacity, std::max(kSharedRoom, own_ ? 2 * own_->capacity() : 0));
        if (I.has_table()) room = std::max(capacity, std::min(room, I.a.max_positions));
        own_ = std::make_unique<State>(make_state(room));
        R.keys.clear();
        R.keeps.clear();
        R.draft_rows = 0;
    } else {
        int common = 0;
        const int most = std::min({L - 1, static_cast<int>(R.keys.size()), own_->len()});
        while (common < most && keys[static_cast<std::size_t>(common)] == R.keys[static_cast<std::size_t>(common)])
            ++common;
        for (const Reading::Keep& k : R.keeps)
            if (k.len <= common && (!drafting || (k.last_hidden.size() > 0 && R.draft_rows >= k.len - 1)))
                base = std::max(base, k.len);
        if (!I.hy && !drafting) base = common;
        truncate(*own_, base);
        forget_prompt(base);
    }
    R.keys = std::move(keys);

    bt::Tensor prev;
    if (drafting) {
        I.draft->reset(R.draft, own_->capacity());
        const auto id = [&](int i) { return i >= 0 ? p.ids[static_cast<std::size_t>(i)] : I.draft->config().eos_token_id; };
        I.draft->truncate(R.draft, std::max(0, base - 1), id(std::max(0, base - 1) - 1), id(std::max(0, base - 1)));
        for (const Reading::Keep& k : R.keeps)
            if (k.len == base) prev = k.last_hidden.clone();
    }

    for (int from = base; from < L;) {
        const int to = p.keep > from && p.keep < L ? p.keep : L, n = to - from;
        const int32_t* ids = p.ids.data() + from;
        bt::Tensor hidden;
        bt::Tensor* hid = drafting ? &hidden : nullptr;
        if (p.at.empty() || to <= p.at.front()) {
            forward_last(*own_, ids, n, logits, hid);
        } else {
            HyPictures part;
            const auto cut = [&](const std::vector<int32_t>& v) {
                return std::vector<int32_t>(v.begin() + from, v.begin() + to);
            };
            part.t = cut(all.t);
            part.h = cut(all.h);
            part.w = cut(all.w);
            for (std::size_t i = 0; i < all.at.size(); ++i)
                if (all.at[i] >= from && all.at[i] < to) {
                    part.at.push_back(all.at[i] - from);
                    part.rows.push_back(all.rows[i]);
                }
            HyState& hs = *own_->impl_->hy;
            I.hy->forward(hs, ids, n, true, logits, hid, I.capture_hyper_streams, &part);
            own_->impl_->cache_len = hs.len;
        }
        if (drafting) {
            // Its row for token i is read from the model's hidden row before it.
            if (from > 0) I.draft->advance(R.draft, *this, prev, ids, 1);
            if (n > 1) I.draft->advance(R.draft, *this, row_view(hidden, 0, n - 1), ids + 1, n - 1);
            prev = row_view(hidden, n - 1, 1).clone();
        }
        // The end of the prompt before this one is no longer a start worth keeping.
        std::vector<int> gone;
        std::size_t asked = 0;
        for (const Reading::Keep& k : R.keeps) asked += k.asked;
        for (const Reading::Keep& k : R.keeps)
            if (!k.asked || (to == p.keep && asked >= kKeeps && gone.empty())) gone.push_back(k.len);
        for (int len : gone) {
            std::erase_if(R.keeps, [&](const Reading::Keep& k) { return k.len == len; });
            if (I.hy) std::erase_if(own_->impl_->hy->marks, [&](const HyState::Mark& m) { return m.len == len; });
        }
        if (I.hy) I.hy->mark(*own_->impl_->hy);
        Reading::Keep k;
        k.len = to;
        k.asked = to == p.keep;
        if (drafting) k.last_hidden = prev.clone();
        R.keeps.push_back(std::move(k));
        from = to;
    }
    if (drafting) {
        R.draft_rows = L - 1;
        *last_hidden = std::move(prev);
    }
    return base;
}

}  // namespace brolm::hf
