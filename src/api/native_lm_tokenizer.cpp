#include "host_lm_internal.h"

namespace brolm::api {

HostClass g_qwenTokenizerClass;
HostClass g_mistralTokenizerClass;
HostClass g_gemmaTokenizerClass;
HostClass g_llama3TokenizerClass;
HostClass g_clipTokenizerClass;
HostClass g_t5TokenizerClass;
HostClass g_hfTokenizerClass;

// ═══════════════════════════════════════════════════════════════════════════
// Creators and Unwrappers
// ═══════════════════════════════════════════════════════════════════════════

HostQwenTokenizer* hostQwenTokenizerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostQwenTokenizer*>(g_qwenTokenizerClass.unwrap(v));
}

Value makeQwenTokenizerValue(std::shared_ptr<brolm::qwen::Tokenizer> tok) {
    auto w = std::make_unique<HostQwenTokenizer>();
    w->tok = std::move(tok);
    return g_qwenTokenizerClass.createInstance(std::move(w));
}

HostMistralTokenizer* hostMistralTokenizerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostMistralTokenizer*>(g_mistralTokenizerClass.unwrap(v));
}

Value makeMistralTokenizerValue(std::shared_ptr<brolm::mistral::Tokenizer> tok) {
    auto w = std::make_unique<HostMistralTokenizer>();
    w->tok = std::move(tok);
    return g_mistralTokenizerClass.createInstance(std::move(w));
}

HostGemmaTokenizer* hostGemmaTokenizerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostGemmaTokenizer*>(g_gemmaTokenizerClass.unwrap(v));
}

Value makeGemmaTokenizerValue(std::shared_ptr<brolm::gemma::Tokenizer> tok) {
    auto w = std::make_unique<HostGemmaTokenizer>();
    w->tok = std::move(tok);
    return g_gemmaTokenizerClass.createInstance(std::move(w));
}

HostLlama3Tokenizer* hostLlama3TokenizerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostLlama3Tokenizer*>(g_llama3TokenizerClass.unwrap(v));
}

Value makeLlama3TokenizerValue(std::shared_ptr<brolm::llama3::Tokenizer> tok) {
    auto w = std::make_unique<HostLlama3Tokenizer>();
    w->tok = std::move(tok);
    return g_llama3TokenizerClass.createInstance(std::move(w));
}

// ═══════════════════════════════════════════════════════════════════════════
// QwenTokenizer Decorator
// ═══════════════════════════════════════════════════════════════════════════

static void decorateQwenTokenizer(ObjectBuilder& b) {
    b.accessor("imEndId", [](Value self, std::span<const Value>) {
        auto* w = hostQwenTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->im_end_id() : 151645);
    });
    b.accessor("imStartId", [](Value self, std::span<const Value>) {
        auto* w = hostQwenTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->im_start_id() : 151644);
    });
    b.accessor("eosId", [](Value self, std::span<const Value>) {
        auto* w = hostQwenTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->eos_id() : 151645);
    });
    b.accessor("endoftextId", [](Value self, std::span<const Value>) {
        auto* w = hostQwenTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->endoftext_id() : 151643);
    });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) {
        auto* w = hostQwenTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_count()) : 0.0);
    });
    b.accessor("mergeCount", [](Value self, std::span<const Value>) {
        auto* w = hostQwenTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->merge_count()) : 0.0);
    });

    b.def("encode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostQwenTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a QwenTokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("encode(text, addSpecial?): text required");
        std::string text = ev::toUtf8(a[0]);
        bool addSpecial = (a.size() >= 2) && ev::toBool(a[1]);
        return callLmOp("encode: ", [&]() -> Value {
            auto ids = w->tok->encode(text, addSpecial);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("encodeOrdinary", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostQwenTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encodeOrdinary: not a QwenTokenizer");
        if (a.empty() || !ev::isString(a[0])) return ev::throwTypeError("encodeOrdinary(text): text required");
        std::string text = ev::toUtf8(a[0]);
        return callLmOp("encodeOrdinary: ", [&]() -> Value {
            auto ids = w->tok->encode_ordinary(text);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("decode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostQwenTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("decode: not a QwenTokenizer");
        if (a.empty()) return ev::throwTypeError("decode(ids): ids required");
        std::vector<int32_t> ids = readInt32Array(a[0]);
        return callLmOp("decode: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->decode(ids));
        });
    });

    b.def("applyChatTemplate", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostQwenTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("applyChatTemplate: not a QwenTokenizer");
        if (a.empty() || !ev::isObject(a[0]))
            return ev::throwTypeError("applyChatTemplate(messages, addGenerationPrompt?): messages array required");
        auto msgs = readChatMessages(a[0]);
        bool addGen = (a.size() < 2) ? true : ev::toBool(a[1]);
        return callLmOp("applyChatTemplate: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->apply_chat_template(msgs, addGen));
        });
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// MistralTokenizer Decorator
// ═══════════════════════════════════════════════════════════════════════════

static void decorateMistralTokenizer(ObjectBuilder& b) {
    b.accessor("eosId", [](Value self, std::span<const Value>) {
        auto* w = hostMistralTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->eos_id() : 2);
    });
    b.accessor("bosId", [](Value self, std::span<const Value>) {
        auto* w = hostMistralTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->bos_id() : 1);
    });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) {
        auto* w = hostMistralTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_count()) : 32768.0);
    });

    b.def("encode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostMistralTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a MistralTokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("encode(text, addSpecial?): text required");
        std::string text = ev::toUtf8(a[0]);
        bool addSpecial = (a.size() >= 2) && ev::toBool(a[1]);
        return callLmOp("encode: ", [&]() -> Value {
            auto ids = w->tok->encode(text, addSpecial);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("decode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostMistralTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("decode: not a MistralTokenizer");
        if (a.empty()) return ev::throwTypeError("decode(ids): ids required");
        std::vector<int32_t> ids = readInt32Array(a[0]);
        return callLmOp("decode: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->decode(ids));
        });
    });

    b.def("applyChatTemplate", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostMistralTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("applyChatTemplate: not a MistralTokenizer");
        if (a.empty() || !ev::isObject(a[0]))
            return ev::throwTypeError("applyChatTemplate(messages, addGenerationPrompt?): messages array required");
        auto msgs = readChatMessages(a[0]);
        bool addGen = (a.size() < 2) ? true : ev::toBool(a[1]);
        return callLmOp("applyChatTemplate: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->apply_chat_template(msgs, addGen));
        });
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// GemmaTokenizer Decorator
// ═══════════════════════════════════════════════════════════════════════════

static void decorateGemmaTokenizer(ObjectBuilder& b) {
    b.accessor("eosId", [](Value self, std::span<const Value>) {
        auto* w = hostGemmaTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->eos_id() : 1);
    });
    b.accessor("bosId", [](Value self, std::span<const Value>) {
        auto* w = hostGemmaTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->bos_id() : 2);
    });
    b.accessor("padId", [](Value self, std::span<const Value>) {
        auto* w = hostGemmaTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->pad_id() : 0);
    });
    b.accessor("unkId", [](Value self, std::span<const Value>) {
        auto* w = hostGemmaTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->unk_id() : 3);
    });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) {
        auto* w = hostGemmaTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_count()) : 256000.0);
    });

    b.def("encode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostGemmaTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a GemmaTokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("encode(text, addBos?, addEos?): text required");
        std::string text = ev::toUtf8(a[0]);
        bool addBos = (a.size() < 2) ? true : ev::toBool(a[1]);
        bool addEos = (a.size() >= 3) && ev::toBool(a[2]);
        return callLmOp("encode: ", [&]() -> Value {
            auto ids = w->tok->encode(text, addBos, addEos);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("tokenize", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostGemmaTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("tokenize: not a GemmaTokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("tokenize(text): text required");
        std::string text = ev::toUtf8(a[0]);
        return callLmOp("tokenize: ", [&]() -> Value {
            auto ids = w->tok->tokenize(text);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    // decode(ids, skipSpecial = false): skipSpecial drops the control tokens
    // (<bos>, <eos>, <end_of_turn>, ...), as HF's skip_special_tokens does;
    // without it they render as their literal piece.
    b.def("decode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostGemmaTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("decode: not a GemmaTokenizer");
        if (a.empty()) return ev::throwTypeError("decode(ids, skipSpecial?): ids required");
        const bool skipSpecial = a.size() >= 2 && ev::toBool(a[1]);
        std::vector<int32_t> ids = readInt32Array(a[0]);
        return callLmOp("decode: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->decode(ids, skipSpecial));
        });
    });

    // isSpecial(id): true for a control token (an added token the
    // tokenizer.json marks "special": true); false for ordinary text pieces,
    // added tokens marked "special": false, and ids outside the vocabulary.
    b.def("isSpecial", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostGemmaTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("isSpecial: not a GemmaTokenizer");
        if (a.empty() || !ev::isNumber(a[0])) return ev::throwTypeError("isSpecial(id): id must be a number");
        const double d = ev::toDouble(a[0]);
        if (!(d >= INT32_MIN && d <= INT32_MAX) || d != static_cast<double>(static_cast<int32_t>(d)))
            return ev::fromBool(false);
        return ev::fromBool(w->tok->is_special(static_cast<int32_t>(d)));
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// Llama3Tokenizer Decorator
// ═══════════════════════════════════════════════════════════════════════════

static void decorateLlama3Tokenizer(ObjectBuilder& b) {
    b.accessor("bosId", [](Value self, std::span<const Value>) {
        auto* w = hostLlama3TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->bos_id() : -1);
    });
    b.accessor("eosId", [](Value self, std::span<const Value>) {
        auto* w = hostLlama3TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->eos_id() : -1);
    });
    b.accessor("endOfTextId", [](Value self, std::span<const Value>) {
        auto* w = hostLlama3TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->end_of_text_id() : -1);
    });
    b.accessor("eotId", [](Value self, std::span<const Value>) {
        auto* w = hostLlama3TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->eot_id() : -1);
    });
    b.accessor("startHeaderId", [](Value self, std::span<const Value>) {
        auto* w = hostLlama3TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->start_header_id() : -1);
    });
    b.accessor("endHeaderId", [](Value self, std::span<const Value>) {
        auto* w = hostLlama3TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->end_header_id() : -1);
    });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) {
        auto* w = hostLlama3TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_count()) : 128000.0);
    });

    b.def("encode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostLlama3TokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a Llama3Tokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("encode(text, addBos?): text required");
        std::string text = ev::toUtf8(a[0]);
        bool addBos = (a.size() < 2) ? true : ev::toBool(a[1]);
        return callLmOp("encode: ", [&]() -> Value {
            auto ids = w->tok->encode(text, addBos);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("decode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostLlama3TokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("decode: not a Llama3Tokenizer");
        if (a.empty()) return ev::throwTypeError("decode(ids): ids required");
        std::vector<int32_t> ids = readInt32Array(a[0]);
        return callLmOp("decode: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->decode(ids));
        });
    });

    b.def("applyChatTemplate", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostLlama3TokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("applyChatTemplate: not a Llama3Tokenizer");
        if (a.empty() || !ev::isObject(a[0]))
            return ev::throwTypeError("applyChatTemplate(messages, addGenerationPrompt?): messages array required");
        auto msgs = readChatMessages(a[0]);
        bool addGen = (a.size() < 2) ? true : ev::toBool(a[1]);
        return callLmOp("applyChatTemplate: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->apply_chat_template(msgs, addGen));
        });
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// ClipTokenizer, T5Tokenizer, HfTokenizer Decorators
// ═══════════════════════════════════════════════════════════════════════════

static HostClipTokenizer* hostClipTokenizerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostClipTokenizer*>(g_clipTokenizerClass.unwrap(v));
}

static HostT5Tokenizer* hostT5TokenizerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostT5Tokenizer*>(g_t5TokenizerClass.unwrap(v));
}

static HostHfTokenizer* hostHfTokenizerOf(Value v) {
    if (!ev::isObject(v)) return nullptr;
    return static_cast<HostHfTokenizer*>(g_hfTokenizerClass.unwrap(v));
}

static void decorateClipTokenizer(ObjectBuilder& b) {
    b.accessor("bosId", [](Value, std::span<const Value>) { return ev::fromDouble(brolm::clip::bos_id); });
    b.accessor("eosId", [](Value, std::span<const Value>) { return ev::fromDouble(brolm::clip::eos_id); });
    b.accessor("padId", [](Value, std::span<const Value>) { return ev::fromDouble(brolm::clip::pad_id); });
    b.accessor("maxLength", [](Value, std::span<const Value>) { return ev::fromDouble(brolm::clip::max_length); });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) {
        auto* w = hostClipTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_count()) : 0.0);
    });
    b.accessor("mergeCount", [](Value self, std::span<const Value>) {
        auto* w = hostClipTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->merge_count()) : 0.0);
    });

    b.def("encode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostClipTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a ClipTokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("encode(text): text string required");
        std::string text = ev::toUtf8(a[0]);
        return callLmOp("ClipTokenizer.encode: ", [&]() -> Value {
            auto ids = w->tok->encode(text);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("tokenize", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostClipTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("tokenize: not a ClipTokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("tokenize(text): text string required");
        std::string text = ev::toUtf8(a[0]);
        return callLmOp("ClipTokenizer.tokenize: ", [&]() -> Value {
            auto ids = w->tok->tokenize(text);
            return makeInt32Array(ids.data(), ids.size());
        });
    });
}

static void decorateT5Tokenizer(ObjectBuilder& b) {
    b.accessor("padId", [](Value self, std::span<const Value>) {
        auto* w = hostT5TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->pad_id() : 0);
    });
    b.accessor("eosId", [](Value self, std::span<const Value>) {
        auto* w = hostT5TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->eos_id() : 1);
    });
    b.accessor("unkId", [](Value self, std::span<const Value>) {
        auto* w = hostT5TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->unk_id() : 2);
    });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) {
        auto* w = hostT5TokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_count()) : 0.0);
    });

    b.def("encode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostT5TokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a T5Tokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("encode(text, maxLength?): text string required");
        std::string text = ev::toUtf8(a[0]);
        int maxLen = (a.size() >= 2 && ev::isNumber(a[1])) ? static_cast<int>(ev::toDouble(a[1])) : 512;
        if (maxLen <= 0) return ev::throwRangeError("encode: maxLength must be > 0");
        return callLmOp("T5Tokenizer.encode: ", [&]() -> Value {
            auto ids = w->tok->encode(text, maxLen);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("tokenize", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostT5TokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("tokenize: not a T5Tokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("tokenize(text): text string required");
        std::string text = ev::toUtf8(a[0]);
        return callLmOp("T5Tokenizer.tokenize: ", [&]() -> Value {
            auto ids = w->tok->tokenize(text);
            return makeInt32Array(ids.data(), ids.size());
        });
    });

    b.def("decode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostT5TokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("decode: not a T5Tokenizer");
        if (a.empty()) return ev::throwTypeError("decode(ids): ids required");
        std::vector<int32_t> ids = readInt32Array(a[0]);
        return callLmOp("T5Tokenizer.decode: ", [&]() -> Value {
            return ev::fromUtf8(w->tok->decode(ids));
        });
    });
}

static void decorateHfTokenizer(ObjectBuilder& b) {
    b.accessor("kind", [](Value self, std::span<const Value>) {
        auto* w = hostHfTokenizerOf(self);
        return ev::fromUtf8(w && w->tok ? w->tok->kind_name() : "");
    });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) {
        auto* w = hostHfTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_size()) : 0.0);
    });
    b.accessor("clsId", [](Value self, std::span<const Value>) {
        auto* w = hostHfTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->cls_token_id() : 0);
    });
    b.accessor("sepId", [](Value self, std::span<const Value>) {
        auto* w = hostHfTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->sep_token_id() : 0);
    });
    b.accessor("padId", [](Value self, std::span<const Value>) {
        auto* w = hostHfTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->pad_token_id() : 0);
    });
    b.accessor("maskId", [](Value self, std::span<const Value>) {
        auto* w = hostHfTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->mask_token_id() : 0);
    });
    b.accessor("unkId", [](Value self, std::span<const Value>) {
        auto* w = hostHfTokenizerOf(self);
        return ev::fromDouble(w && w->tok ? w->tok->unk_token_id() : 0);
    });

    b.def("encode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = hostHfTokenizerOf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a HfTokenizer");
        if (a.empty() || !ev::isString(a[0]))
            return ev::throwTypeError("encode(text): text string required");
        std::string text = ev::toUtf8(a[0]);
        return callLmOp("HfTokenizer.encode: ", [&]() -> Value {
            auto ids = w->tok->encode(text);
            return makeInt32Array(ids.data(), ids.size());
        });
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// Registration and Loader Functions
// ═══════════════════════════════════════════════════════════════════════════

void registerLMTokenizerClasses() {
    g_qwenTokenizerClass.install("QwenTokenizer", 0, nullptr, decorateQwenTokenizer);
    g_mistralTokenizerClass.install("MistralTokenizer", 0, nullptr, decorateMistralTokenizer);
    g_gemmaTokenizerClass.install("GemmaTokenizer", 0, nullptr, decorateGemmaTokenizer);
    g_llama3TokenizerClass.install("Llama3Tokenizer", 0, nullptr, decorateLlama3Tokenizer);
    g_clipTokenizerClass.install("ClipTokenizer", 0, nullptr, decorateClipTokenizer);
    g_t5TokenizerClass.install("T5Tokenizer", 0, nullptr, decorateT5Tokenizer);
    g_hfTokenizerClass.install("HfTokenizer", 0, nullptr, decorateHfTokenizer);
}

Value js_loadTokenizer(Value, std::span<const Value> a) {
    if (a.empty() || (!ev::isObject(a[0]) && !ev::isString(a[0])))
        return ev::throwTypeError("loadTokenizer(opts): opts object or path required");

    return callLmOp("loadTokenizer: ", [&]() -> Value {
        if (ev::isString(a[0])) {
            std::string p = resolvePath(ev::toUtf8(a[0]));
            if (PathRefusal r = checkReadAccess({p})) return throwRefusal(r);
            auto tok = std::make_unique<brolm::qwen::Tokenizer>(
                brolm::qwen::Tokenizer::from_tokenizer_json(p));
            return makeQwenTokenizerValue(std::move(tok));
        }

        ev::Persistent optsP(a[0]);
        std::string vocab, merges, tokJson;
        if (propString(optsP.get(), "vocabPath", vocab) && propString(optsP.get(), "mergesPath", merges)) {
            vocab = resolvePath(vocab);
            merges = resolvePath(merges);
            if (PathRefusal r = checkReadAccess({vocab, merges})) return throwRefusal(r);
            auto tok = std::make_unique<brolm::qwen::Tokenizer>(
                brolm::qwen::Tokenizer::load(vocab, merges));
            return makeQwenTokenizerValue(std::move(tok));
        }

        if (propString(optsP.get(), "tokenizerPath", tokJson)) {
            tokJson = resolvePath(tokJson);
            if (PathRefusal r = checkReadAccess({tokJson})) return throwRefusal(r);
            auto tok = std::make_unique<brolm::qwen::Tokenizer>(
                brolm::qwen::Tokenizer::from_tokenizer_json(tokJson));
            return makeQwenTokenizerValue(std::move(tok));
        }

        return ev::throwTypeError("loadTokenizer: opts.vocabPath + opts.mergesPath or opts.tokenizerPath required");
    });
}

Value js_loadLlama3Tokenizer(Value, std::span<const Value> a) {
    if (a.empty())
        return ev::throwTypeError("loadLlama3Tokenizer(path_or_opts): path required");

    std::string path;
    if (ev::isString(a[0])) {
        path = ev::toUtf8(a[0]);
    } else if (ev::isObject(a[0])) {
        propString(a[0], "tokenizerPath", path);
    }
    if (path.empty())
        return ev::throwTypeError("loadLlama3Tokenizer: tokenizerPath required");
    path = resolvePath(path);
    if (PathRefusal r = checkReadAccess({path})) return throwRefusal(r);

    return callLmOp("loadLlama3Tokenizer: ", [&]() -> Value {
        auto tok = std::make_unique<brolm::llama3::Tokenizer>(
            brolm::llama3::Tokenizer::load(path));
        return makeLlama3TokenizerValue(std::move(tok));
    });
}

static std::string resolveTokenizerJsonArg(Value v, const char* fnName) {
    namespace fs = std::filesystem;
    std::string path;
    if (ev::isString(v)) {
        path = ev::toUtf8(v);
    } else if (ev::isObject(v)) {
        propString(v, "tokenizerPath", path);
    }
    if (path.empty()) return {};
    path = resolvePath(path);
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        fs::path direct = fs::path(path) / "tokenizer.json";
        if (fs::exists(direct, ec)) return direct.generic_string();
        fs::path sub = fs::path(path) / "tokenizer" / "tokenizer.json";
        if (fs::exists(sub, ec)) return sub.generic_string();
    }
    (void)fnName;
    return path;
}

Value js_loadClipTokenizer(Value, std::span<const Value> a) {
    namespace fs = std::filesystem;
    if (a.empty()) return ev::throwTypeError("loadClipTokenizer(dir_or_opts): path or {vocabPath, mergesPath} required");
    std::string vocab, merges;
    if (ev::isString(a[0])) {
        std::string dir = resolvePath(ev::toUtf8(a[0]));
        std::error_code ec;
        if (fs::is_directory(dir, ec)) {
            fs::path v1 = fs::path(dir) / "vocab.json";
            fs::path m1 = fs::path(dir) / "merges.txt";
            if (!fs::exists(v1, ec)) {
                v1 = fs::path(dir) / "tokenizer" / "vocab.json";
                m1 = fs::path(dir) / "tokenizer" / "merges.txt";
            }
            vocab = v1.generic_string();
            merges = m1.generic_string();
        } else {
            return ev::throwTypeError("loadClipTokenizer: string argument must be a directory containing vocab.json and merges.txt");
        }
    } else if (ev::isObject(a[0])) {
        ev::Persistent optsP(a[0]);
        if (propString(optsP.get(), "vocabPath", vocab) && propString(optsP.get(), "mergesPath", merges)) {
            vocab = resolvePath(vocab);
            merges = resolvePath(merges);
        } else {
            return ev::throwTypeError("loadClipTokenizer: opts.vocabPath and opts.mergesPath required");
        }
    } else {
        return ev::throwTypeError("loadClipTokenizer: directory string or {vocabPath, mergesPath} required");
    }
    if (PathRefusal r = checkReadAccess({vocab, merges})) return throwRefusal(r);
    return callLmOp("loadClipTokenizer: ", [&]() -> Value {
        auto w = std::make_unique<HostClipTokenizer>();
        w->tok = std::make_shared<brolm::clip::Tokenizer>(brolm::clip::Tokenizer::load(vocab, merges));
        return g_clipTokenizerClass.createInstance(std::move(w));
    });
}

Value js_loadT5Tokenizer(Value, std::span<const Value> a) {
    if (a.empty()) return ev::throwTypeError("loadT5Tokenizer(path_or_opts): path required");
    std::string path = resolveTokenizerJsonArg(a[0], "loadT5Tokenizer");
    if (path.empty()) return ev::throwTypeError("loadT5Tokenizer: tokenizerPath required");
    if (PathRefusal r = checkReadAccess({path})) return throwRefusal(r);
    return callLmOp("loadT5Tokenizer: ", [&]() -> Value {
        auto w = std::make_unique<HostT5Tokenizer>();
        w->tok = std::make_shared<brolm::t5::Tokenizer>(brolm::t5::Tokenizer::load(path));
        return g_t5TokenizerClass.createInstance(std::move(w));
    });
}

Value js_loadGemmaTokenizer(Value, std::span<const Value> a) {
    if (a.empty()) return ev::throwTypeError("loadGemmaTokenizer(path_or_opts): path required");
    std::string path = resolveTokenizerJsonArg(a[0], "loadGemmaTokenizer");
    if (path.empty()) return ev::throwTypeError("loadGemmaTokenizer: tokenizerPath required");
    if (PathRefusal r = checkReadAccess({path})) return throwRefusal(r);
    return callLmOp("loadGemmaTokenizer: ", [&]() -> Value {
        auto tok = std::make_shared<brolm::gemma::Tokenizer>(brolm::gemma::Tokenizer::load(path));
        return makeGemmaTokenizerValue(std::move(tok));
    });
}

Value js_loadHfTokenizer(Value, std::span<const Value> a) {
    if (a.empty()) return ev::throwTypeError("loadHfTokenizer(path_or_opts): path required");
    std::string path = resolveTokenizerJsonArg(a[0], "loadHfTokenizer");
    if (path.empty()) return ev::throwTypeError("loadHfTokenizer: tokenizerPath required");
    if (PathRefusal r = checkReadAccess({path})) return throwRefusal(r);
    return callLmOp("loadHfTokenizer: ", [&]() -> Value {
        auto w = std::make_unique<HostHfTokenizer>();
        w->tok = std::make_shared<brolm::laya::LayaTokenizer>(brolm::laya::LayaTokenizer::load(path));
        return g_hfTokenizerClass.createInstance(std::move(w));
    });
}

} // namespace brolm::api
