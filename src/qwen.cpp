#include "brolm/qwen.h"

#include "brotensor/gguf.h"
#include "brotensor/safetensors.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brolm::qwen {

namespace st = ::brotensor::safetensors;
namespace gg = ::brotensor::gguf;

namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("qwen::Qwen3Model: " + msg);
}

const gg::Value& need_meta(const gg::File& f, const char* key) {
    const gg::Value* v = f.find_meta(key);
    if (!v) throw std::runtime_error(
        std::string("qwen::Qwen3Config::from_gguf: missing metadata '") + key + "'");
    return *v;
}

int meta_as_int(const gg::Value& v, const char* key) {
    switch (v.type) {
        case gg::ValueType::U8:  return static_cast<int>(v.scalar.u8);
        case gg::ValueType::I8:  return static_cast<int>(v.scalar.i8);
        case gg::ValueType::U16: return static_cast<int>(v.scalar.u16);
        case gg::ValueType::I16: return static_cast<int>(v.scalar.i16);
        case gg::ValueType::U32: return static_cast<int>(v.scalar.u32);
        case gg::ValueType::I32: return static_cast<int>(v.scalar.i32);
        case gg::ValueType::U64: return static_cast<int>(v.scalar.u64);
        case gg::ValueType::I64: return static_cast<int>(v.scalar.i64);
        default:
            throw std::runtime_error(
                std::string("qwen::Qwen3Config::from_gguf: metadata '") + key +
                "' is not an integer scalar");
    }
}

float meta_as_f32(const gg::Value& v, const char* key) {
    if (v.type == gg::ValueType::F32) return v.scalar.f32;
    if (v.type == gg::ValueType::F64) return static_cast<float>(v.scalar.f64);
    throw std::runtime_error(
        std::string("qwen::Qwen3Config::from_gguf: metadata '") + key +
        "' is not a float scalar");
}

// The config.json the typed config stands for.
std::string config_json(const Qwen3Config& c) {
    std::ostringstream o;
    o.precision(9);
    o << "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"]"
      << ",\"vocab_size\":" << c.vocab_size << ",\"hidden_size\":" << c.hidden_size
      << ",\"intermediate_size\":" << c.intermediate_size << ",\"num_hidden_layers\":" << c.num_hidden_layers
      << ",\"num_attention_heads\":" << c.num_attention_heads
      << ",\"num_key_value_heads\":" << c.num_key_value_heads << ",\"head_dim\":" << c.head_dim
      << ",\"rms_norm_eps\":" << c.rms_norm_eps << ",\"rope_theta\":" << c.rope_theta
      << ",\"max_position_embeddings\":" << c.max_position_embeddings
      << ",\"tie_word_embeddings\":" << (c.tie_word_embeddings ? "true" : "false") << "}";
    return o.str();
}

}  // namespace

Qwen3Config Qwen3Config::from_gguf(const gg::File& f) {
    if (const auto* arch = f.find_meta("general.architecture")) {
        if (arch->type == gg::ValueType::String && arch->str != "qwen3") {
            throw std::runtime_error(
                "qwen::Qwen3Config::from_gguf: general.architecture is '" +
                arch->str + "', expected 'qwen3'");
        }
    }

    Qwen3Config cfg;
    cfg.hidden_size = meta_as_int(
        need_meta(f, "qwen3.embedding_length"), "qwen3.embedding_length");
    cfg.intermediate_size = meta_as_int(
        need_meta(f, "qwen3.feed_forward_length"), "qwen3.feed_forward_length");
    cfg.num_hidden_layers = meta_as_int(
        need_meta(f, "qwen3.block_count"), "qwen3.block_count");
    cfg.num_attention_heads = meta_as_int(
        need_meta(f, "qwen3.attention.head_count"), "qwen3.attention.head_count");

    if (const auto* v = f.find_meta("qwen3.attention.head_count_kv")) {
        cfg.num_key_value_heads = meta_as_int(*v, "qwen3.attention.head_count_kv");
    } else {
        cfg.num_key_value_heads = cfg.num_attention_heads;
    }

    if (const auto* v = f.find_meta("qwen3.attention.key_length")) {
        cfg.head_dim = meta_as_int(*v, "qwen3.attention.key_length");
    } else {
        cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }

    if (const auto* v = f.find_meta("qwen3.attention.layer_norm_rms_epsilon")) {
        cfg.rms_norm_eps = meta_as_f32(*v, "qwen3.attention.layer_norm_rms_epsilon");
    }
    if (const auto* v = f.find_meta("qwen3.rope.freq_base")) {
        cfg.rope_theta = meta_as_f32(*v, "qwen3.rope.freq_base");
    }
    if (const auto* v = f.find_meta("qwen3.context_length")) {
        cfg.max_position_embeddings = meta_as_int(*v, "qwen3.context_length");
    }

    if (const auto* toks = f.find_meta("tokenizer.ggml.tokens");
        toks && toks->type == gg::ValueType::Array) {
        cfg.vocab_size = static_cast<int>(toks->array.size());
    } else if (const auto* vs = f.find_meta("qwen3.vocab_size")) {
        cfg.vocab_size = meta_as_int(*vs, "qwen3.vocab_size");
    }

    if (const auto* v = f.find_meta("qwen3.tie_word_embeddings");
        v && v->type == gg::ValueType::Bool) {
        cfg.tie_word_embeddings = v->scalar.b;
    } else {
        cfg.tie_word_embeddings = (f.find_tensor("output.weight") == nullptr);
    }

    return cfg;
}

Qwen3Model::Qwen3Model(const Qwen3Config& cfg) : cfg_(cfg) {}

Qwen3Model::~Qwen3Model() = default;

brolm::hf::Model& Qwen3Model::core() const {
    if (!core_) fail("weights not loaded");
    return *core_;
}

void Qwen3Model::load_weights(const st::File& f, const std::string& prefix) {
    load_weights(std::vector<const st::File*>{&f}, prefix);
}

void Qwen3Model::load_weights(const std::vector<const st::File*>& shards,
                              const std::string& prefix) {
    core_ = brolm::hf::Model::load(shards, config_json(cfg_), prefix);
}

void Qwen3Model::load_weights(const gg::File& f) {
    load_weights(std::vector<const gg::File*>{&f});
}

void Qwen3Model::load_weights(const std::vector<const gg::File*>& shards) {
    core_ = brolm::hf::Model::load(shards);
}

}  // namespace brolm::qwen
