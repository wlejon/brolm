// Bronze JS bindings for standalone sub-millisecond Qwen4-distilled ReflexModel:
//   bro.lm.loadReflex(dir, opts?) -> { model: LMReflexModel, tokenizer: QwenTokenizer }

#include "host_lm_internal.h"
#include "object_builder.h"

#include "brolm/hf_reflex.h"
#include "brolm/hf_reflex_train.h"
#include "brolm/qwen_tokenizer.h"

#include <brotensor/api.h>
#include <brotensor/kernel_interop.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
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
HostClass g_reflexTrainerClass;

struct HostReflexTrainer {
    std::unique_ptr<brolm::hf::ReflexTrainer> trainer;
    std::shared_ptr<brolm::qwen::Tokenizer> tok;
    brotensor::Device device = brotensor::Device::CPU;
};

static HostReflexModel* hostReflexOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostReflexModel*>(g_reflexModelClass.unwrap(v));
}

static HostReflexTrainer* hostReflexTrainerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostReflexTrainer*>(g_reflexTrainerClass.unwrap(v));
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
            return ev::throwTypeError("LMReflexModel.scoreCandidates(sharedPrefix, candidates, opts?)");
        std::vector<int32_t> prefix;
        if (ev::isString(a[0])) {
            if (!w->tok) return ev::throwError("LMReflexModel.scoreCandidates: string prompt requires tokenizer");
            prefix = w->tok->encode(ev::toUtf8(a[0]));
        } else {
            prefix = readInt32Array(a[0]);
        }
        ev::Persistent sufArr(a[1]);
        double n_d = 0;
        if (!propNumber(sufArr.get(), "length", n_d) || n_d <= 0)
            return ev::throwTypeError("LMReflexModel.scoreCandidates: non-empty candidates array required");
        const uint32_t N = static_cast<uint32_t>(n_d);
        std::vector<std::vector<int32_t>> suffixes;
        suffixes.reserve(N);
        for (uint32_t i = 0; i < N; ++i) {
            Value elem = ev::getElement(sufArr.get(), i);
            if (ev::isString(elem)) {
                if (!w->tok) return ev::throwError("LMReflexModel.scoreCandidates: string candidate requires tokenizer");
                suffixes.push_back(w->tok->encode(ev::toUtf8(elem)));
            } else {
                suffixes.push_back(readInt32Array(elem));
            }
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
        std::vector<uint8_t> validMask;
        std::vector<float> rolloutScores;
        float rolloutWeight = 1.0f;
        bool hasMask = false;
        bool hasRollout = false;

        if (a.size() >= 3 && ev::isObject(a[2])) {
            ev::Persistent opts(a[2]);
            ev::Persistent pv(ev::getProperty(opts.get(), "posToken"));
            if (!ev::isUndefined(pv.get()) && !ev::isNull(pv.get())) posTok = resolveTok(pv.get(), " yes");
            ev::Persistent nv(ev::getProperty(opts.get(), "negToken"));
            if (!ev::isUndefined(nv.get()) && !ev::isNull(nv.get())) negTok = resolveTok(nv.get(), " no");

            double rw = 1.0;
            if (propNumber(opts.get(), "rolloutWeight", rw)) rolloutWeight = static_cast<float>(rw);

            ev::Persistent mv(ev::getProperty(opts.get(), "validMask"));
            if (ev::isObject(mv.get())) {
                hasMask = true;
                validMask.assign(N, 0);
                auto ti = ev::typedArrayInfo(mv.get());
                if (ti.data && ti.elementKind == ev::elements::Uint8) {
                    const uint32_t cnt = std::min<uint32_t>(N, ti.elementCount);
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(ti.data);
                    for (uint32_t i = 0; i < cnt; ++i) validMask[i] = p[i] ? 1u : 0u;
                } else if (ti.data && ti.elementKind == ev::elements::Int32) {
                    const uint32_t cnt = std::min<uint32_t>(N, ti.elementCount);
                    const int32_t* p = reinterpret_cast<const int32_t*>(ti.data);
                    for (uint32_t i = 0; i < cnt; ++i) validMask[i] = p[i] ? 1u : 0u;
                } else {
                    for (uint32_t i = 0; i < N; ++i) {
                        validMask[i] = ev::toBool(ev::getElement(mv.get(), i)) ? 1u : 0u;
                    }
                }
            }

            ev::Persistent rv(ev::getProperty(opts.get(), "rolloutScores"));
            if (ev::isObject(rv.get())) {
                if (auto* rt = brotensor::api::getTensorFromHandle(rv.get())) {
                    if (rt->dtype != brotensor::Dtype::FP32 || static_cast<uint32_t>(rt->size()) < N) {
                        return ev::throwRangeError("LMReflexModel.scoreCandidates: rolloutScores GpuTensor must be FP32 with >= N elements");
                    }
                    hasRollout = true;
                    rolloutScores.resize(N);
                    std::string cerr;
                    if (!brotensor::interop::copy_bytes_from_tensor(*rt, rolloutScores.data(), N * sizeof(float), &cerr)) {
                        return ev::throwError("LMReflexModel.scoreCandidates: rolloutScores read failed: " + cerr);
                    }
                } else {
                    hasRollout = true;
                    rolloutScores.assign(N, 0.0f);
                    auto ti = ev::typedArrayInfo(rv.get());
                    if (ti.data && ti.elementKind == ev::elements::Float32) {
                        const uint32_t cnt = std::min<uint32_t>(N, ti.elementCount);
                        std::memcpy(rolloutScores.data(), ti.data, cnt * sizeof(float));
                    } else {
                        for (uint32_t i = 0; i < N; ++i) {
                            rolloutScores[i] = static_cast<float>(ev::toDouble(ev::getElement(rv.get(), i)));
                        }
                    }
                }
            }
        }
        try {
            brotensor::DeviceScope scope(w->device);
            const std::vector<int32_t>* peers = w->tok ? &w->tok->space_peer_ids() : nullptr;
            auto r = w->model->score_candidates(prefix, suffixes, posTok, negTok, peers);
            ObjectBuilder out;
            if (!hasMask && !hasRollout) {
                out.set("bestIndex", ev::fromDouble(r.best_index));
                out.set("validCount", ev::fromDouble(static_cast<double>(N)));
                out.set("scores", makeFloat32Array(r.scores.data(), r.scores.size()));
                out.set("policyScores", makeFloat32Array(r.scores.data(), r.scores.size()));
                out.set("margins", makeFloat32Array(r.margins.data(), r.margins.size()));
                return out.build();
            }

            std::vector<float> fusedMargins(N, -std::numeric_limits<float>::infinity());
            std::vector<float> fusedScores(N, -std::numeric_limits<float>::infinity());
            int bestIdx = -1;
            int validCount = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (hasMask && !validMask[i]) continue;
                ++validCount;
                const float m = r.margins[i] + (hasRollout ? rolloutWeight * rolloutScores[i] : 0.0f);
                fusedMargins[i] = m;
                fusedScores[i] = hasRollout ? m : r.scores[i];
                if (bestIdx < 0 || m > fusedMargins[static_cast<size_t>(bestIdx)]) bestIdx = static_cast<int>(i);
            }
            out.set("bestIndex", ev::fromDouble(bestIdx));
            out.set("validCount", ev::fromDouble(validCount));
            out.set("scores", makeFloat32Array(fusedScores.data(), fusedScores.size()));
            out.set("policyScores", makeFloat32Array(r.scores.data(), r.scores.size()));
            out.set("policyMargins", makeFloat32Array(r.margins.data(), r.margins.size()));
            out.set("margins", makeFloat32Array(fusedMargins.data(), fusedMargins.size()));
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

static void decorateReflexTrainer(ObjectBuilder& b) {
    b.accessor("step", [](Value self, std::span<const Value>) {
        auto* w = hostReflexTrainerOf(self);
        return ev::fromDouble(w && w->trainer ? w->trainer->step() : 0);
    });
    b.accessor("hasCopyHead", [](Value self, std::span<const Value>) {
        auto* w = hostReflexTrainerOf(self);
        return ev::fromBool(w && w->trainer ? w->trainer->has_copy_head() : false);
    });
    b.accessor(
        "lr",
        [](Value self, std::span<const Value>) {
            auto* w = hostReflexTrainerOf(self);
            return ev::fromDouble(w && w->trainer ? w->trainer->lr() : 0.0);
        },
        [](Value self, std::span<const Value> a) {
            auto* w = hostReflexTrainerOf(self);
            if (w && w->trainer && !a.empty() && ev::isNumber(a[0])) {
                w->trainer->set_lr(static_cast<float>(ev::toDouble(a[0])));
            }
            return ev::undefined();
        });

    b.def("trainStep", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostReflexTrainerOf(self);
        if (!w || !w->trainer) return ev::throwTypeError("LMReflexTrainer.trainStep: not an LMReflexTrainer");
        if (a.empty() || !ev::isObject(a[0]))
            return ev::throwTypeError("LMReflexTrainer.trainStep(examples, opts?): examples array required");
        ev::Persistent arr(a[0]);
        double n_d = 0;
        if (!propNumber(arr.get(), "length", n_d) || n_d <= 0)
            return ev::throwTypeError("LMReflexTrainer.trainStep: non-empty examples array required");

        float lr_override = -1.0f;
        if (a.size() >= 2 && ev::isObject(a[1])) {
            double d = 0;
            if (propNumber(a[1], "lr", d)) lr_override = static_cast<float>(d);
        }

        const uint32_t N = static_cast<uint32_t>(n_d);
        std::vector<std::vector<int32_t>> seqs;
        std::vector<int> prompt_lens;
        seqs.reserve(N);
        prompt_lens.reserve(N);
        const int32_t eos_id = w->trainer->config().eos_token_id;
        for (uint32_t i = 0; i < N; ++i) {
            ev::Persistent ex(ev::getElement(arr.get(), i));
            if (!ev::isObject(ex.get())) continue;
            std::vector<int32_t> pids, tids;
            std::string pstr, tstr;
            ev::Persistent pv(ev::getProperty(ex.get(), "promptIds"));
            ev::Persistent tv(ev::getProperty(ex.get(), "targetIds"));
            if (ev::isObject(pv.get()) && ev::isObject(tv.get())) {
                pids = readInt32Array(pv.get());
                tids = readInt32Array(tv.get());
            } else if (propString(ex.get(), "prompt", pstr) && propString(ex.get(), "target", tstr) && w->tok) {
                pids = w->tok->encode(pstr);
                tids = w->tok->encode(tstr);
                if (eos_id >= 0) tids.push_back(eos_id);
            }
            if (pids.empty() || tids.empty()) continue;
            prompt_lens.push_back(static_cast<int>(pids.size()));
            pids.insert(pids.end(), tids.begin(), tids.end());
            seqs.push_back(std::move(pids));
        }
        if (seqs.empty())
            return ev::throwTypeError("LMReflexTrainer.trainStep: no valid {prompt,target} or {promptIds,targetIds} examples");

        try {
            brotensor::DeviceScope scope(w->device);
            const std::vector<int32_t>* peers = w->tok ? &w->tok->space_peer_ids() : nullptr;
            const auto m = w->trainer->train_step(seqs, prompt_lens, lr_override, peers);
            ObjectBuilder out;
            out.set("loss", ev::fromDouble(m.loss));
            out.set("activeTokens", ev::fromDouble(m.active_tokens));
            out.set("step", ev::fromDouble(m.step));
            return out.build();
        } catch (const std::exception& e) {
            return ev::throwError(std::string("LMReflexTrainer.trainStep: ") + e.what());
        }
    });

    b.def("save", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostReflexTrainerOf(self);
        if (!w || !w->trainer) return ev::throwTypeError("LMReflexTrainer.save: not an LMReflexTrainer");
        if (a.empty() || !ev::isString(a[0])) return ev::throwTypeError("LMReflexTrainer.save(outDir): outDir string required");
        const std::string outDir = resolvePath(ev::toUtf8(a[0]));
        if (PathRefusal r = checkWriteAccess({outDir})) return throwRefusal(r);
        try {
            brotensor::DeviceScope scope(w->device);
            w->trainer->save(outDir);
            return ev::undefined();
        } catch (const std::exception& e) {
            return ev::throwError(std::string("LMReflexTrainer.save: ") + e.what());
        }
    });

    b.def("loadModel", 0, [](Value self, std::span<const Value>) -> Value {
        auto* w = hostReflexTrainerOf(self);
        if (!w || !w->trainer) return ev::throwTypeError("LMReflexTrainer.loadModel: not an LMReflexTrainer");
        try {
            auto hw = std::make_unique<HostReflexModel>();
            hw->device = w->device;
            {
                brotensor::DeviceScope scope(w->device);
                hw->model = w->trainer->load_model();
            }
            hw->tok = w->tok;
            hw->defaultEos = hw->model->config().eos_token_id;
            return g_reflexModelClass.createInstance(std::move(hw));
        } catch (const std::exception& e) {
            return ev::throwError(std::string("LMReflexTrainer.loadModel: ") + e.what());
        }
    });

    b.def("syncToModel", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostReflexTrainerOf(self);
        if (!w || !w->trainer) return ev::throwTypeError("LMReflexTrainer.syncToModel: not an LMReflexTrainer");
        if (a.empty()) return ev::throwTypeError("LMReflexTrainer.syncToModel(model): LMReflexModel required");
        auto* dst = hostReflexOf(a[0]);
        if (!dst || !dst->model) return ev::throwTypeError("LMReflexTrainer.syncToModel: arg 0 must be an LMReflexModel");
        std::string err;
        if (!w->trainer->sync_to_model(*dst->model, &err)) {
            return ev::throwError("LMReflexTrainer.syncToModel: " + err);
        }
        return ev::fromBool(true);
    });
}

void registerLMReflexClass() {
    g_reflexModelClass.install("LMReflexModel", 0, nullptr, decorateReflexModel);
    g_reflexTrainerClass.install("LMReflexTrainer", 0, nullptr, decorateReflexTrainer);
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

Value js_loadReflexTrainer(Value, std::span<const Value> a) {
    namespace fs = std::filesystem;
    if (a.empty() || !ev::isString(a[0]))
        return ev::throwTypeError("loadReflexTrainer(dir, opts?): dir string required");
    const std::string dir = resolvePath(ev::toUtf8(a[0]));
    std::string tokPath;
    brotensor::init();
    brotensor::Device dev = autoDevice();
    brolm::hf::ReflexTrainConfig tcfg;
    if (a.size() >= 2 && ev::isObject(a[1])) {
        propString(a[1], "tokenizerPath", tokPath);
        std::string err;
        if (!parseDeviceOpt(a[1], dev, err)) return ev::throwTypeError(err);
        double d = 0;
        if (propNumber(a[1], "lr", d)) tcfg.lr = static_cast<float>(d);
        if (propNumber(a[1], "weightDecay", d)) tcfg.weight_decay = static_cast<float>(d);
        if (propNumber(a[1], "labelSmoothing", d)) tcfg.label_smoothing = static_cast<float>(d);
    }
    if (PathRefusal r = checkReadAccess({dir})) return throwRefusal(r);
    if (tokPath.empty()) {
        for (const fs::path& p : {fs::path(dir) / "tokenizer.json", fs::path(dir) / "tokenizer-compat" / "tokenizer.json"}) {
            if (fs::exists(p)) { tokPath = p.string(); break; }
        }
        if (tokPath.empty())
            return ev::throwTypeError("loadReflexTrainer: no tokenizer.json in " + dir + " (pass opts.tokenizerPath)");
    } else {
        tokPath = resolvePath(tokPath);
        if (PathRefusal r = checkReadAccess({tokPath})) return throwRefusal(r);
    }

    try {
        auto hw = std::make_unique<HostReflexTrainer>();
        hw->device = dev;
        {
            brotensor::DeviceScope scope(dev);
            hw->trainer = brolm::hf::ReflexTrainer::from_checkpoint(dir, tcfg);
        }
        hw->tok = std::make_shared<brolm::qwen::Tokenizer>(brolm::qwen::Tokenizer::from_tokenizer_json(tokPath));
        auto tok = hw->tok;
        ObjectBuilder res;
        res.set("trainer", g_reflexTrainerClass.createInstance(std::move(hw)));
        res.set("tokenizer", makeQwenTokenizerValue(tok));
        return res.build();
    } catch (const std::exception& e) {
        return ev::throwError(std::string("loadReflexTrainer: ") + e.what());
    }
}

Value js_initReflexCheckpoint(Value, std::span<const Value> a) {
    if (a.empty() || !ev::isString(a[0])) {
        return ev::throwTypeError("initReflexCheckpoint(dir, opts?): dir string required");
    }
    const std::string dir = resolvePath(ev::toUtf8(a[0]));
    if (PathRefusal r = checkWriteAccess({dir})) return throwRefusal(r);

    brolm::hf::ReflexInitOptions opts;
    opts.config.hidden = 64;
    opts.config.intermediate = 128;
    opts.config.layers = 2;
    opts.config.heads = 4;
    opts.config.head_dim = 16;
    opts.config.ple_buckets = 128;
    opts.config.shortlist_size = 269;
    opts.config.vocab_size = 269;

    if (a.size() >= 2 && ev::isObject(a[1])) {
        double d = 0;
        bool b = false;
        if (propNumber(a[1], "hidden", d) && d >= 16) opts.config.hidden = static_cast<int>(d);
        if (propNumber(a[1], "intermediate", d) && d >= 16) opts.config.intermediate = static_cast<int>(d);
        if (propNumber(a[1], "layers", d) && d >= 1) opts.config.layers = static_cast<int>(d);
        if (propNumber(a[1], "heads", d) && d >= 1) opts.config.heads = static_cast<int>(d);
        if (propNumber(a[1], "pleBuckets", d) && d >= 2) opts.config.ple_buckets = static_cast<int>(d);
        if (propNumber(a[1], "seed", d)) opts.seed = static_cast<uint64_t>(std::llround(d));
        if (propBool(a[1], "withCopyHead", b)) opts.with_copy_head = b;
        if (propBool(a[1], "withCopyNext", b)) opts.with_copy_next = b;
        if (propNumber(a[1], "copyDim", d) && d >= 8) opts.copy_dim = static_cast<int>(d);
    }

    std::string err;
    if (!brolm::hf::init_reflex_checkpoint(dir, opts, &err)) {
        return ev::throwError("initReflexCheckpoint: " + err);
    }
    return ev::fromUtf8(dir);
}

}  // namespace brolm::api
