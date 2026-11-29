#include "brolm/mistral3_text.h"

#include "brotensor/gguf.h"
#include "brotensor/safetensors.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brolm::mistral3 {

namespace st = ::brotensor::safetensors;
namespace gg = ::brotensor::gguf;

namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("mistral3::TextModel: " + msg);
}

// The config.json the typed config stands for.
std::string config_json(const Mistral3Config::Text& c) {
    std::ostringstream o;
    o.precision(9);
    o << "{\"model_type\":\"mistral\",\"architectures\":[\"MistralForCausalLM\"]"
      << ",\"vocab_size\":" << c.vocab_size << ",\"hidden_size\":" << c.hidden_size
      << ",\"intermediate_size\":" << c.intermediate_size << ",\"num_hidden_layers\":" << c.num_hidden_layers
      << ",\"num_attention_heads\":" << c.num_attention_heads
      << ",\"num_key_value_heads\":" << c.num_key_value_heads << ",\"head_dim\":" << c.head_dim
      << ",\"rms_norm_eps\":" << c.rms_norm_eps << ",\"rope_theta\":" << c.rope_theta
      << ",\"max_position_embeddings\":" << c.max_position_embeddings
      << ",\"tie_word_embeddings\":" << (c.tie_word_embeddings ? "true" : "false");
    if (c.has_sliding_window && c.sliding_window > 0) {
        o << ",\"sliding_window\":" << c.sliding_window << ",\"use_sliding_window\":true";
    }
    o << "}";
    return o.str();
}

}  // namespace

TextModel::TextModel(const Mistral3Config::Text& cfg) : cfg_(cfg) {}

TextModel::~TextModel() = default;

brolm::hf::Model& TextModel::core() const {
    if (!core_) fail("weights not loaded");
    return *core_;
}

void TextModel::load_weights(const st::File& f, const std::string& prefix) {
    load_weights(std::vector<const st::File*>{&f}, prefix);
}

void TextModel::load_weights(const std::vector<const st::File*>& shards,
                             const std::string& prefix) {
    core_ = brolm::hf::Model::load(shards, config_json(cfg_), prefix);
}

void TextModel::load_weights(const gg::File& f) {
    load_weights(std::vector<const gg::File*>{&f});
}

void TextModel::load_weights(const std::vector<const gg::File*>& shards) {
    core_ = brolm::hf::Model::load(shards);
}

}  // namespace brolm::mistral3
