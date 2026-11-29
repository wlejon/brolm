#include "brolm/nllb.h"

#include "brotensor/safetensors.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brolm::nllb {

namespace st = ::brotensor::safetensors;

Translator Translator::load(const std::string& model_dir) {
    namespace fs = std::filesystem;
    const fs::path dir(model_dir);
    const fs::path cfg_path = dir / "config.json";
    const fs::path tok_path = dir / "tokenizer.json";
    const fs::path st_path  = dir / "model.safetensors";

    if (!fs::exists(cfg_path))
        throw std::runtime_error("nllb::Translator: missing " + cfg_path.string());
    if (!fs::exists(tok_path))
        throw std::runtime_error("nllb::Translator: missing " + tok_path.string());
    if (!fs::exists(st_path))
        throw std::runtime_error("nllb::Translator: missing " + st_path.string());

    NllbConfig cfg = NllbConfig::load(cfg_path.string());
    Tokenizer  tok = Tokenizer::load(tok_path.string());

    std::ifstream in(cfg_path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string config_json = ss.str();

    Translator t(std::move(cfg), std::move(tok));
    const st::File f = st::File::open(st_path.string());
    hf::LoadOptions eo;
    eo.stack = "encoder";
    t.enc_ = hf::Model::load({&f}, config_json, "", eo);
    hf::LoadOptions dopt;
    dopt.stack = "decoder";
    t.dec_ = hf::Model::load({&f}, config_json, "", dopt);
    return t;
}

std::vector<std::int32_t> Translator::translate_ids(
    const std::vector<std::int32_t>& src_ids, const std::string& tgt_lang,
    const BeamOptions& opts) {
    if (src_ids.empty())
        throw std::runtime_error("nllb::Translator: empty source ids");

    if (!enc_state_) enc_state_ = std::make_unique<hf::State>(enc_->make_state(0));
    brotensor::Tensor enc_out;
    enc_->encode(*enc_state_, src_ids.data(), static_cast<int>(src_ids.size()), enc_out);

    // Decoder is seeded with [</s>, tgt_lang]; beam search decodes to </s>.
    const std::vector<std::int32_t> start = tok_.decoder_start(tgt_lang);
    const int beams = std::max(1, opts.num_beams);
    const int need = std::min(static_cast<int>(start.size()) + std::max(1, opts.max_new_tokens),
                              dec_->arch().max_positions);
    if (!dec_state_ || dec_state_->beams() != beams || dec_state_->capacity() < need) {
        dec_state_ = std::make_unique<hf::State>(dec_->make_state(need, beams));
    } else {
        dec_->truncate(*dec_state_, 0);
    }
    dec_->set_memory(*dec_state_, enc_out);
    return beam_search(*dec_, *dec_state_, start, tok_.eos_id(), opts);
}

std::string Translator::translate(const std::string& text,
                                  const std::string& src_lang,
                                  const std::string& tgt_lang,
                                  const BeamOptions& opts) {
    const std::vector<std::int32_t> src_ids =
        tok_.encode_source(text, src_lang);
    const std::vector<std::int32_t> hyp =
        translate_ids(src_ids, tgt_lang, opts);
    // skip_special drops the </s> prefix, the target-language token, and the
    // trailing </s>, leaving the translated text.
    return tok_.decode(hyp, /*skip_special=*/true);
}

}  // namespace brolm::nllb
