// Bronze JS bindings for standalone sub-millisecond Qwen4-distilled ReflexModel:
//   bro.lm.loadReflex(dir, opts?) -> { model: LMReflexModel, tokenizer: QwenTokenizer }

#include "host_lm_internal.h"
#include "object_builder.h"

#include "brolm/hf_reflex.h"
#include "brolm/qwen_tokenizer.h"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace brolm::api {

struct HostReflexModel {
    std::unique_ptr<brolm::hf::ReflexModel> model;
    std::shared_ptr<brolm::qwen::Tokenizer> tok;
    int defaultEos = -1;
    brotensor::Device device = brotensor::Device::CPU;
    std::once_flag slPiecesOnce;
    std::vector<std::string> slPieces;

    const std::vector<std::string>& shortlistPieces() {
        std::call_once(slPiecesOnce, [this] {
            if (!model || !tok) return;
            const auto& sl = model->shortlist_ids();
            slPieces.resize(sl.size());
            for (size_t i = 0; i < sl.size(); ++i) {
                slPieces[i] = tok->decode(std::vector<int32_t>{sl[i]});
            }
        });
        return slPieces;
    }
};

HostClass g_reflexModelClass;

static HostReflexModel* hostReflexOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostReflexModel*>(g_reflexModelClass.unwrap(v));
}

static void decorateReflexModel(ObjectBuilder& b) {
    b.accessor("vocabSize", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->config().vocab_size : 0);
    });
    b.accessor("shortlistSize", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->config().shortlist_size : 0);
    });
    b.accessor("hiddenSize", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->config().hidden : 0);
    });
    b.accessor("numLayers", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->config().layers : 0);
    });
    b.accessor("eosId", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w ? w->defaultEos : -1);
    });
    b.accessor("lastMargin", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->last_mean_margin() : 0.0);
    });
    b.accessor("lastMinMargin", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->last_min_margin() : 0.0);
    });
    b.accessor("lastPrefixHit", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->last_prefix_hit() : 0);
    });
    b.accessor("cacheSlots", [](Value self, std::span<const Value>) {
        auto* w = hostReflexOf(self);
        return ev::fromDouble(w && w->model ? w->model->cache_slots() : 0);
    });

    b.def("generate", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostReflexOf(self);
        if (!w || !w->model) return ev::throwTypeError("LMReflexModel.generate: not an LMReflexModel");
        if (a.empty()) return ev::throwTypeError("LMReflexModel.generate(promptIds, opts?): promptIds required");
        std::vector<int32_t> prompt = readInt32Array(a[0]);
        if (prompt.empty()) return ev::throwTypeError("LMReflexModel.generate: promptIds must be non-empty");

        brolm::detail::GenerateOptions opts;
        int eos_id = w->defaultEos;
        if (a.size() >= 2 && ev::isObject(a[1])) {
            opts = parseGenerateOptions(a[1]);
            double d = 0;
            if (propNumber(a[1], "eosId", d)) eos_id = static_cast<int>(d);
        }
        try {
            brotensor::DeviceScope scope(w->device);
            const std::vector<std::string>* pieces = (opts.grammar || opts.validator) ? &w->shortlistPieces() : nullptr;
            auto dec_fn = [tok = w->tok](int32_t id) { return tok->decode(std::vector<int32_t>{id}); };
            auto enc_fn = [tok = w->tok](const std::string& s) { return tok->encode(s); };
            const std::vector<int32_t>* peers = w->tok ? &w->tok->space_peer_ids() : nullptr;
            auto ids = w->model->generate(prompt, eos_id, opts, pieces, dec_fn, nullptr, nullptr, enc_fn, peers);
            return makeInt32Array(ids.data(), ids.size());
        } catch (const std::exception& e) {
            return ev::throwError(std::string("LMReflexModel.generate: ") + e.what());
        }
    });

    b.def("resetCache", 0, [](Value self, std::span<const Value>) -> Value {
        auto* w = hostReflexOf(self);
        if (!w || !w->model) return ev::throwTypeError("LMReflexModel.resetCache: not an LMReflexModel");
        w->model->reset_cache();
        return ev::undefined();
    });

    b.def("setCacheSlots", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostReflexOf(self);
        if (!w || !w->model) return ev::throwTypeError("LMReflexModel.setCacheSlots: not an LMReflexModel");
        if (a.empty() || !ev::isNumber(a[0])) return ev::throwTypeError("LMReflexModel.setCacheSlots(n): number required");
        w->model->set_cache_slots(static_cast<int>(ev::toDouble(a[0])));
        return ev::fromDouble(w->model->cache_slots());
    });

    b.def("scoreCandidates", 2, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostReflexOf(self);
        if (!w || !w->model) return ev::throwTypeError("LMReflexModel.scoreCandidates: not an LMReflexModel");
        if (a.size() < 2 || !ev::isObject(a[1]))
            return ev::throwTypeError("LMReflexModel.scoreCandidates(sharedPrefixIds, suffixIdsList, opts?)");
        std::vector<int32_t> prefix = readInt32Array(a[0]);
        ev::Persistent sufArr(a[1]);
        double n_d = 0;
        if (!propNumber(sufArr.get(), "length", n_d) || n_d <= 0)
            return ev::throwTypeError("LMReflexModel.scoreCandidates: non-empty suffixIdsList required");
        const uint32_t N = static_cast<uint32_t>(n_d);
        std::vector<std::vector<int32_t>> suffixes;
        suffixes.reserve(N);
        for (uint32_t i = 0; i < N; ++i) {
            suffixes.push_back(readInt32Array(ev::getElement(sufArr.get(), i)));
        }

        auto resolveTok = [&](Value v, const char* fallback_str) -> int32_t {
            if (ev::isNumber(v)) return static_cast<int32_t>(ev::toDouble(v));
            std::string s = ev::isString(v) ? ev::toUtf8(v) : std::string(fallback_str);
            if (!w->tok) return -1;
            auto ids = w->tok->encode(s);
            return ids.empty() ? -1 : ids[0];
        };
        int32_t posTok = resolveTok(ev::undefined(), " yes");
        int32_t negTok = resolveTok(ev::undefined(), " no");
        if (a.size() >= 3 && ev::isObject(a[2])) {
            ev::Persistent opts(a[2]);
            Value pv = ev::getProperty(opts.get(), "posToken");
            if (!ev::isUndefined(pv) && !ev::isNull(pv)) posTok = resolveTok(pv, " yes");
            Value nv = ev::getProperty(opts.get(), "negToken");
            if (!ev::isUndefined(nv) && !ev::isNull(nv)) negTok = resolveTok(nv, " no");
        }
        try {
            brotensor::DeviceScope scope(w->device);
            auto r = w->model->score_candidates(prefix, suffixes, posTok, negTok);
            ObjectBuilder out;
            out.set("bestIndex", ev::fromDouble(r.best_index));
            out.set("scores", makeFloat32Array(r.scores.data(), r.scores.size()));
            out.set("margins", makeFloat32Array(r.margins.data(), r.margins.size()));
            return out.build();
        } catch (const std::exception& e) {
            return ev::throwError(std::string("LMReflexModel.scoreCandidates: ") + e.what());
        }
    });

    b.def("benchStepMs", 0, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostReflexOf(self);
        if (!w || !w->model) return ev::throwTypeError("LMReflexModel.benchStepMs: not an LMReflexModel");
        int steps = 128;
        if (!a.empty() && ev::isNumber(a[0])) steps = std::max(1, static_cast<int>(ev::toDouble(a[0])));
        try {
            brotensor::DeviceScope scope(w->device);
            return ev::fromDouble(w->model->bench_step_ms(steps));
        } catch (const std::exception& e) {
            return ev::throwError(std::string("LMReflexModel.benchStepMs: ") + e.what());
        }
    });
}

void registerLMReflexClass() {
    g_reflexModelClass.install("LMReflexModel", 0, nullptr, decorateReflexModel);
}

Value js_loadReflex(Value, std::span<const Value> a) {
    namespace fs = std::filesystem;
    if (a.empty() || !ev::isString(a[0]))
        return ev::throwTypeError("loadReflex(dir, opts?): dir string required");
    const std::string dir = resolvePath(ev::toUtf8(a[0]));
    std::string tokPath;
    brotensor::init();
    brotensor::Device dev = autoDevice();
    if (a.size() >= 2 && ev::isObject(a[1])) {
        propString(a[1], "tokenizerPath", tokPath);
        std::string err;
        if (!parseDeviceOpt(a[1], dev, err)) return ev::throwTypeError(err);
    }
    if (PathRefusal r = checkReadAccess({dir})) return throwRefusal(r);
    if (tokPath.empty()) {
        for (const fs::path& p : {fs::path(dir) / "tokenizer.json", fs::path(dir) / "tokenizer-compat" / "tokenizer.json"}) {
            if (fs::exists(p)) { tokPath = p.string(); break; }
        }
        if (tokPath.empty())
            return ev::throwTypeError("loadReflex: no tokenizer.json in " + dir + " (pass opts.tokenizerPath)");
    } else {
        tokPath = resolvePath(tokPath);
        if (PathRefusal r = checkReadAccess({tokPath})) return throwRefusal(r);
    }

    try {
        auto hw = std::make_unique<HostReflexModel>();
        hw->device = dev;
        {
            brotensor::DeviceScope scope(dev);
            hw->model = brolm::hf::ReflexModel::load(dir);
        }
        hw->tok = std::make_shared<brolm::qwen::Tokenizer>(brolm::qwen::Tokenizer::from_tokenizer_json(tokPath));
        hw->defaultEos = hw->model->config().eos_token_id;
        auto tok = hw->tok;
        ObjectBuilder res;
        res.set("model", g_reflexModelClass.createInstance(std::move(hw)));
        res.set("tokenizer", makeQwenTokenizerValue(tok));
        return res.build();
    } catch (const std::exception& e) {
        return ev::throwError(std::string("loadReflex: ") + e.what());
    }
}

}  // namespace brolm::api
