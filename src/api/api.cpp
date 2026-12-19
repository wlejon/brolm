#include "api.h"
#include "host_lm_internal.h"
#include "object_builder.h"
#include "embed/embed_access.h"

#include <filesystem>
#include <string_view>
#include <system_error>

namespace brolm::api {

static std::function<std::string(const std::string&)>& pathResolverSlot() {
    static std::function<std::string(const std::string&)> slot;
    return slot;
}

void setPathResolver(std::function<std::string(const std::string&)> resolver) {
    pathResolverSlot() = std::move(resolver);
}

static std::function<void()>& wakeSlot() {
    static thread_local std::function<void()> slot;
    return slot;
}

void setWake(std::function<void()> wake) { wakeSlot() = std::move(wake); }

const std::function<void()>& threadWake() { return wakeSlot(); }

std::string resolvePath(const std::string& path) {
    auto& r = pathResolverSlot();
    return r ? r(path) : path;
}

namespace {

std::string gatePath(std::string_view resolved) {
    std::filesystem::path p(std::u8string(resolved.begin(), resolved.end()));
    std::error_code ec;
    std::filesystem::path abs = std::filesystem::absolute(p, ec);
    if (ec) abs = p;
    const std::u8string u = abs.lexically_normal().u8string();
    return std::string(u.begin(), u.end());
}

PathRefusal checkOne(std::string_view resolved, ev::AccessKind kind = ev::AccessKind::Read) {
    PathRefusal r;
    if (resolved.empty()) return r;
    r.path = gatePath(resolved);
    r.message = ev::checkAccess(kind, r.path);
    return r;
}

} // namespace

PathRefusal checkReadAccess(std::initializer_list<std::string_view> paths) {
    if (!ev::accessGateActive()) return {};
    for (std::string_view p : paths) {
        if (PathRefusal r = checkOne(p, ev::AccessKind::Read)) return r;
    }
    return {};
}

PathRefusal checkReadAccess(const std::vector<std::string>& paths) {
    if (!ev::accessGateActive()) return {};
    for (const std::string& p : paths) {
        if (PathRefusal r = checkOne(p, ev::AccessKind::Read)) return r;
    }
    return {};
}

PathRefusal checkWriteAccess(std::initializer_list<std::string_view> paths) {
    if (!ev::accessGateActive()) return {};
    for (std::string_view p : paths) {
        if (PathRefusal r = checkOne(p, ev::AccessKind::Write)) return r;
    }
    return {};
}

Value throwRefusal(const PathRefusal& refusal) {
    return ev::throwAccessError(refusal.message, "EACCES", refusal.path);
}

Value rejectWithRefusal(Value promise, const PathRefusal& refusal) {
    ev::Persistent p(promise);
    ev::Persistent err(ev::newAccessError(refusal.message, "EACCES", refusal.path));
    ev::rejectPromise(p.get(), err.get());
    return p.get();
}

void installLM() {
    registerLMTokenizerClasses();
    registerLMModelClasses();
    registerLMReflexClass();
    registerLMVLClasses();
    registerLMClipClasses();
    registerLMLayaClasses();
    registerLMGrammarClass();
    registerLMModernBertClass();
    registerLMVerifiedValidatorClass();

    // Every Value below that outlives an allocating call rides in a
    // Persistent (embed.h GC contract): getProperty, createObject and
    // setProperty may each move everything.
    ev::Persistent globalThisP;
    {
        auto gt = ev::globalValue("globalThis");
        if (gt.found && ev::isObject(gt.value)) globalThisP.set(gt.value);
    }

    ev::Persistent broP;
    {
        auto bg = ev::globalValue("bro");
        if (bg.found && ev::isObject(bg.value)) broP.set(bg.value);
    }
    if (!ev::isObject(broP.get()) && ev::isObject(globalThisP.get())) {
        Value candidate = ev::getProperty(globalThisP.get(), "bro");
        if (ev::isObject(candidate)) broP.set(candidate);
    }
    if (!ev::isObject(broP.get())) {
        broP.set(ev::createObject());
        ev::registerGlobal("bro", broP.get());
        if (ev::isObject(globalThisP.get())) {
            globalThisP.set(ev::setProperty(globalThisP.get(), "bro", broP.get()));
        }
    }

    Value lmVal = ev::getProperty(broP.get(), "lm");
    ObjectBuilder lmObj(ev::isObject(lmVal) ? lmVal : ev::createObject());

    lmObj.def("init", 0, js_init);
    lmObj.def("loadQwen", 1, js_loadQwen);
    lmObj.def("loadMistral", 1, js_loadMistral);
    lmObj.def("loadGemma2", 1, js_loadGemma2);
    lmObj.def("loadHf", 1, js_loadHf);
    lmObj.def("loadReflex", 1, js_loadReflex);
    lmObj.def("loadReflexTrainer", 1, js_loadReflexTrainer);
    lmObj.def("initReflexCheckpoint", 1, js_initReflexCheckpoint);
    lmObj.def("loadModel", 1, js_loadQwen);
    lmObj.def("loadQwen35", 1, js_loadQwen35);
    lmObj.def("loadQwen3VL", 1, js_loadQwen3VL);
    lmObj.def("loadNllb", 1, js_loadNllb);
    lmObj.def("loadTokenizer", 1, js_loadTokenizer);
    lmObj.def("loadLlama3Tokenizer", 1, js_loadLlama3Tokenizer);
    lmObj.def("loadClipTokenizer", 1, js_loadClipTokenizer);
    lmObj.def("loadT5Tokenizer", 1, js_loadT5Tokenizer);
    lmObj.def("loadGemmaTokenizer", 1, js_loadGemmaTokenizer);
    lmObj.def("loadHfTokenizer", 1, js_loadHfTokenizer);
    lmObj.def("loadClip", 1, js_loadClip);
    lmObj.def("loadClipModel", 1, js_loadClip);
    lmObj.def("loadT5", 1, js_loadT5);
    lmObj.def("loadModernBert", 1, js_loadModernBert);
    lmObj.def("loadLaya", 1, js_loadLaya);
    lmObj.def("loadLayaAsync", 1, js_loadLayaAsync);
    lmObj.def("generate", 2, js_lm_generate);
    lmObj.def("tick", 0, js_lm_tick);
    lmObj.def("createVerifiedValidator", 2, js_createVerifiedValidator);
    lmObj.def("synthesizeVerifiedFunction", 2, js_synthesizeVerifiedFunction);
    lmObj.def("solveWithProver", 2, js_solveWithProver);

    lmObj.set("QwenTokenizer", g_qwenTokenizerClass.constructor());
    lmObj.set("MistralTokenizer", g_mistralTokenizerClass.constructor());
    lmObj.set("GemmaTokenizer", g_gemmaTokenizerClass.constructor());
    lmObj.set("Llama3Tokenizer", g_llama3TokenizerClass.constructor());
    lmObj.set("ClipTokenizer", g_clipTokenizerClass.constructor());
    lmObj.set("T5Tokenizer", g_t5TokenizerClass.constructor());
    lmObj.set("HfTokenizer", g_hfTokenizerClass.constructor());
    lmObj.set("LMModel", g_lmModelClass.constructor());
    lmObj.set("LMReflexModel", g_reflexModelClass.constructor());
    lmObj.set("Qwen35Model", g_qwen35ModelClass.constructor());
    lmObj.set("Qwen3VLModel", g_qwen3VLModelClass.constructor());
    lmObj.set("ClipModel", g_clipModelClass.constructor());
    lmObj.set("NllbModel", g_nllbModelClass.constructor());
    lmObj.set("T5Model", g_t5ModelClass.constructor());
    lmObj.set("ModernBertModel", g_modernBertModelClass.constructor());
    lmObj.set("LayaModel", g_layaModelClass.constructor());
    lmObj.set("AsyncHandle", g_asyncHandleClass.constructor());
    lmObj.set("Grammar", g_grammarClass.constructor());
    lmObj.set("VerifiedValidator", g_verifiedValidatorClass.constructor());

    // HostClass::install already put each constructor on globalThis
    // (setGlobalValue), so the namespace entries above are the only mounts.
    broP.set(ev::setProperty(broP.get(), "lm", lmObj.build()));
}

} // namespace brolm::api
