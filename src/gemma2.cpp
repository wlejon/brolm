#include "brolm/gemma2.h"

#include "brotensor/gguf.h"
#include "brotensor/safetensors.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brolm::gemma {

namespace st = ::brotensor::safetensors;
namespace gg = ::brotensor::gguf;

namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("gemma::Gemma2Model: " + msg);
}

// The config.json the typed config stands for.
std::string config_json(const Gemma2Config& c) {
    std::ostringstream o;
    o.precision(9);
    o << "{\"model_type\":\"gemma2\",\"architectures\":[\"Gemma2ForCausalLM\"]"
      << ",\"vocab_size\":" << c.vocab_size << ",\"hidden_size\":" << c.hidden_size
      << ",\"intermediate_size\":" << c.intermediate_size << ",\"num_hidden_layers\":" << c.num_hidden_layers
      << ",\"num_attention_heads\":" << c.num_attention_heads
      << ",\"num_key_value_heads\":" << c.num_key_value_heads << ",\"head_dim\":" << c.head_dim
      << ",\"rms_norm_eps\":" << c.rms_norm_eps << ",\"rope_theta\":" << c.rope_theta
      << ",\"query_pre_attn_scalar\":" << c.query_pre_attn_scalar << ",\"sliding_window\":" << c.sliding_window
      << ",\"attn_logit_softcapping\":" << c.attn_logit_softcapping
      << ",\"final_logit_softcapping\":" << c.final_logit_softcapping
      << ",\"max_position_embeddings\":" << c.max_position_embeddings
      << ",\"tie_word_embeddings\":" << (c.tie_word_embeddings ? "true" : "false") << "}";
    return o.str();
}

}  // namespace

Gemma2Model::Gemma2Model(const Gemma2Config& cfg) : cfg_(cfg) { cfg_.validate(); }
Gemma2Model::~Gemma2Model() = default;
Gemma2Model::Gemma2Model(Gemma2Model&&) noexcept = default;
Gemma2Model& Gemma2Model::operator=(Gemma2Model&&) noexcept = default;

brolm::hf::Model& Gemma2Model::core() const {
    if (!core_) fail("weights not loaded");
    return *core_;
}

void Gemma2Model::load_weights(const st::File& f, const std::string& prefix) {
    load_weights(std::vector<const st::File*>{&f}, prefix);
}

void Gemma2Model::load_weights(const std::vector<const st::File*>& shards, const std::string& prefix) {
    core_ = brolm::hf::Model::load(shards, config_json(cfg_), prefix);
}

void Gemma2Model::load_weights(const gg::File& f) {
    load_weights(std::vector<const gg::File*>{&f});
}

void Gemma2Model::load_weights(const std::vector<const gg::File*>& shards) {
    core_ = brolm::hf::Model::load(shards);
}

}  // namespace brolm::gemma
