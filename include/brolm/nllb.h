#pragma once

// NLLB-200 (M2M-100) translation: tokenizer + beam search over the encoder
// and decoder stacks of an M2M100 checkpoint, each a brolm::hf::Model (see
// docs/hf.md): pre-norm LayerNorm layers with biased projections, ReLU MLPs,
// sinusoidal positions from pad + 1, embeddings scaled by sqrt(d_model) and
// shared with the tied lm_head; the decoder's cross-attention reads the
// encoder's final rows. On CUDA every beam step (all live hypotheses at once)
// is a captured graph.

#include "brolm/hf.h"
#include "brolm/nllb_config.h"
#include "brolm/tokenizer_nllb.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brolm::nllb {

// Beam-search decoding options. Defaults follow common NLLB practice
// (num_beams 5, max_length 200, no length penalty).
struct BeamOptions {
    int   num_beams      = 5;
    int   max_new_tokens = 200;   // cap on generated target tokens
    float length_penalty = 1.0f;  // score / length^penalty at final selection
};

// Beam search over a cross-attending decoder whose State already holds the
// source (Model::set_memory) and room for `start_ids` + max_new_tokens in
// num_beams hypotheses. `start_ids` is the forced decoder prefix
// [decoder_start_token (</s>), tgt_lang]. Returns the best hypothesis as the
// full decoder token sequence [</s>, tgt_lang, t1, ..., eos]; pass it to
// nllb::Tokenizer::decode (skip_special) to recover the translation text.
// Deterministic — no sampling.
std::vector<std::int32_t> beam_search(const hf::Model& dec, hf::State& state,
                                      const std::vector<std::int32_t>& start_ids, int eos_id,
                                      const BeamOptions& opts = {});

// End-to-end translator: tokenizer + config + encoder + decoder + beam search.
// The high-level entry point — load a converted NLLB checkpoint directory and
// translate text between FLORES-200 language codes.
class Translator {
public:
    // Load from a directory holding config.json, tokenizer.json, and
    // model.safetensors (the output of scripts/convert-nllb.py). Throws
    // std::runtime_error on any missing/unparseable file.
    static Translator load(const std::string& model_dir);

    // Translate `text` from `src_lang` into `tgt_lang` (FLORES-200 codes such
    // as "eng_Latn", "fra_Latn"). Throws if a code is unknown.
    std::string translate(const std::string& text,
                          const std::string& src_lang,
                          const std::string& tgt_lang,
                          const BeamOptions& opts = {});

    // Lower-level: translate an already-tokenized source (the output of
    // Tokenizer::encode_source) into the raw target hypothesis token ids
    // [</s>, tgt_lang, t1, ..., eos]. Useful for streaming drivers that manage
    // their own segmentation.
    std::vector<std::int32_t> translate_ids(
        const std::vector<std::int32_t>& src_ids, const std::string& tgt_lang,
        const BeamOptions& opts = {});

    const Tokenizer& tokenizer() const { return tok_; }
    const NllbConfig& config() const { return cfg_; }

private:
    Translator(NllbConfig cfg, Tokenizer tok) : cfg_(cfg), tok_(std::move(tok)) {}

    NllbConfig cfg_;
    Tokenizer  tok_;
    std::unique_ptr<hf::Model> enc_, dec_;
    std::unique_ptr<hf::State> enc_state_, dec_state_;  // reused while large enough
};

}  // namespace brolm::nllb
