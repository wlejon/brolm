# brolm Models, Loaders & Build Reference

Detailed component catalog, GGUF support, multimodal pipelines, dependency
resolution, CI coverage, and versioning for `brolm`.

## Scope

- **Tokenizers** — BPE (CLIP, Qwen3, Qwen3.5-VL, Whisper), Unigram /
  SentencePiece (T5, Gemma-2, NLLB), Tekken (Mistral 3.1), and Llama-3 behind
  consistent interfaces.
- **Transformer LM core** — encoder-style (CLIP text, T5, ModernBERT, Laya) and
  decoder-style (LLMs), composed from `brotensor` ops.
- **Alignment adapters** — trainable projection/pooling that retargets an
  encoder or LLM's hidden states into a diffusion denoiser's conditioning.
- **Generation** — sampling (greedy / temperature / top-k / top-p / min-p / DRY
  / repetition penalties), grammar-constrained decoding with JIT-compiled DFA
  logit masks, KV-cache, autoregressive generate loop, and chat-template
  rendering (`<|im_start|>role…<|im_end|>`) on the Qwen3 tokenizer.

## Components

| Header | Purpose |
|---|---|
| `brolm/tokenizer.h` | CLIP BPE tokenizer (`vocab.json` + `merges.txt`) |
| `brolm/tokenizer_t5.h` | T5 SentencePiece Unigram tokenizer (`tokenizer.json`) |
| `brolm/clip.h` | CLIP text encoder (ViT-L/14 by default; QuickGELU or GELU per `hidden_act`) |
| `brolm/clip_image.h` | CLIP ViT vision encoder (ViT-L/14 by default; BioCLIP's ViT-B/16 and BioCLIP 2 via `scripts/convert-openclip.js`) |
| `brolm/clip_score.h` | CLIP image/text similarity scoring |
| `brolm/t5.h` | T5-XXL encoder (encoder-only) |
| `brolm/qwen_tokenizer.h` | Qwen3 byte-level BPE tokenizer + `apply_chat_template` |
| `brolm/whisper_tokenizer.h` | Whisper byte-level BPE tokenizer (GPT-2 family) + language/task/timestamp specials |
| `brolm/qwen.h` | Qwen3 decoder LLM — GQA, QK-norm, RoPE, SwiGLU, KV-cache |
| `brolm/qwen_generate.h` | Sampling (greedy / temperature / top-k / top-p) + autoregressive generation |
| `brolm/qwen35_config.h` | Qwen3.5-VL typed config (text + vision + multimodal token IDs) |
| `brolm/qwen35_tokenizer.h` | Qwen3.5-VL tokenizer — Qwen3 BPE + the 33 vision/video/think/tool specials |
| `brolm/qwen35_preprocessor.h` | Image smart-resize → patch tensor + `grid_thw` + M-RoPE position IDs |
| `brolm/qwen35_vision.h` | Qwen3.5-VL ViT vision tower (12 blocks + patch merger) |
| `brolm/qwen35_text.h` | Qwen3.5-VL hybrid text backbone — full-attention layers with attn-output-gate + M-RoPE interleaved with Gated DeltaNet linear-attention layers |
| `brolm/qwen35_vl.h` | Top-level VLM driver: tokenize → vision tower → embed splice → text prefill → sample |
| `brolm/qwen3vl_*.h` | Qwen3-VL (2B–32B dense): config, tokenizer, image preprocessor, vision tower, text decoder, prompt assembly, and top-level `qwen3vl_vl.h` driver |
| `brolm/mistral3_*.h`, `brolm/mistral_tokenizer.h` | Mistral 3.1 (Small 3.1, Pixtral): Tekken tokenizer, Pixtral preprocessor and vision tower, multimodal projector, text decoder, generation, and `mistral3_vl.h` driver |
| `brolm/gemma2.h`, `gemma2_config.h`, `gemma_tokenizer.h` | Gemma-2 decoder LLM and its SentencePiece-BPE tokenizer |
| `brolm/llama3_tokenizer.h`, `brolm/llm2vec.h` | Llama-3 tokenizer; LLM2Vec, a LLaMA-family decoder used as a bidirectional text encoder |
| `brolm/nllb.h`, `nllb_config.h`, `tokenizer_nllb.h` | NLLB-200 translation: beam search over an M2M100 checkpoint's two `hf::Model` stacks |
| `brolm/modernbert.h`, `modernbert_config.h` | ModernBERT encoder |
| `brolm/laya*.h` | Laya decision model on ModernBERT: choice / score / yes-no questions, a request scheduler packing concurrent callers into one forward per device, and soft-token gradients |
| `brolm/hf.h` | Any Hugging Face transformer checkpoint (`config.json` + safetensors, or a GGUF file) with no model-specific code; the decoder under Qwen3 / Mistral 3 text / Gemma-2 / LLM2Vec — see [hf.md](hf.md) |
| `brolm/sampler.h`, `brolm/grammar.h`, `brolm/grammar_jit.h` | Samplers and penalties (min-p, DRY, repetition); regex/grammar-constrained decoding with DFA logit masks, JIT-compiled through `brass` |
| `brolm/verified_validator.h` | SMT-guided semantic constraint validation & repair over structured outputs via `brass::verify` |
| `brolm/alignment_adapter.h` | Trainable adapter: LLM hidden states → diffusion-conditioning tensors |
| `brolm/api.h` | The `bronze` JavaScript binding (`bro.lm`) |

The CLIP, Qwen3, Qwen3.5-VL, and Whisper tokenizers share a single byte-level
BPE core in `brolm::detail::bpe` (`include/brolm/detail/byte_level_bpe.h`) —
each family-specific tokenizer adds only its own pre-tokenization regex and
special-token table on top.

## GGUF Loading

In addition to Hugging Face safetensors, `brolm` loads `.gguf` checkpoints
(`llama.cpp`'s format) directly. Tokenizer vocab, merges, and special-token IDs
are read from the file's metadata; model weights are read by their ggml tensor
names. The same model class is used either way — only the loader entry point
differs:

```cpp
brotensor::gguf::File f("weights/Qwen3-0.6B-GGUF/Qwen3-0.6B-BF16.gguf");

auto tok = brolm::qwen::Tokenizer::from_gguf(f);
auto cfg = brolm::qwen::Qwen3Config::from_gguf(f);
brolm::qwen::Qwen3Model model(cfg);
model.load_weights(f);
```

GGUF covers the dense decoders `brolm::hf` reads (Qwen2/3, LLaMA, Mistral,
Gemma 1/2, Phi-3: model + config, named class or not, plus the Qwen3 tokenizer),
T5 (model + tokenizer + config), and Whisper (tokenizer).

- **BF16 weights** load on every backend.
- **On-disk quants** (`Q4_K`, `Q6_K`, `Q8_0`) stay in their original dtype and
  dispatch through `brotensor`'s quant-carrier kernels on GPU backends (CUDA,
  Metal, Vulkan). The CPU backend is FP32-only and cannot run a quantised GGUF.
- **Dense-only ops** (embedding lookup, RMSNorm gamma) are dequantised to the
  compute dtype on load.

See [hf.md](hf.md#gguf) for the tensor-mapping and architecture details.

A helper script pulls the smallest text-only Qwen3 in both BF16 and Q8_0:

```bash
scripts/download_qwen3_gguf.sh                              # unsloth/Qwen3-0.6B-GGUF
REPO=Qwen/Qwen3-1.7B-GGUF scripts/download_qwen3_gguf.sh    # different size
```

## Multimodal (VLMs)

`brolm` supports three vision-language families (host-side image decoding and
resampling go through [broimage](https://github.com/wlejon/broimage)):

- **[Qwen3.5-VL](qwen35-vl.md)** — loads official `Qwen/Qwen3.5-*` Hugging Face
  safetensors directly, with a 12-block ViT vision tower and a hybrid text
  backbone interleaving full-attention layers with Gated DeltaNet
  linear-attention layers.
- **Qwen3-VL** (`brolm/qwen3vl_*.h`) — 2B–32B dense models (config, tokenizer,
  image preprocessor, vision tower, text decoder, prompt assembly, and
  `qwen3vl_vl.h` driver).
- **Mistral 3.1 / Pixtral** (`brolm/mistral3_*.h`, `brolm/mistral_tokenizer.h`)
  — Tekken tokenizer, Pixtral preprocessor and vision tower, multimodal
  projector, text decoder, generation, and `mistral3_vl.h` driver.

```cpp
#include "brolm/qwen35_vl.h"

brolm::qwen35::VLM vlm(cfg);
vlm.load_from_directory("weights/Qwen3.5-0.8B");
std::string out = vlm.generate(prompt, { img });
```

## Build, Dependencies, and Platforms

Every ecosystem dependency — `bromath`, `brotensor`, `broimage`, and `bronze`
with `brass` — is declared with `bro_dependency()` in `CMakeLists.txt`
(`cmake/bro_deps.cmake`) and resolves in ecosystem order:

1. An existing target wins (`bro` adds them first).
2. A working tree beside this one (`../bromath`, `../brotensor`, `../broimage`,
   `../bronze`, ...). Override any dependency with
   `-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`.
3. The head of its `main` branch, fetched at configure.

See bro's
[multi-repo workflow](https://github.com/wlejon/bro/blob/main/docs/multi-repo-workflow.md)
for the layout. `bronze` and `brass` compile inside this build tree because the
JavaScript binding (`src/api/`, `brolm_api`) must compile against the same
`bronze` as the program that loads it.

### CMake Options

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` (Vulkan is the AMD path) |
| `BROLM_ENABLE_API` | `ON` | Build the `brolm_api` Bronze JavaScript binding (`bro.lm`) |
| `BROLM_TESTS` | `ON` standalone | Build the unit/integration suite under `tests/` |
| `BROLM_TOOLS` | `ON` standalone | Build the ad-hoc tool drivers under `tools/` (not run by ctest) |
| `BROLM_COVERAGE` | `OFF` | Instrument `brolm` for gcov coverage (`--coverage -O0 -g`, GCC/Clang top-level only) |
| `BROLM_INSTALL` | `OFF` | Install the static library and public headers (`brolm` is consumed via `add_subdirectory`, not `find_package`; no CMake package config is generated) |

### Runtime Backends & Platforms

The device is picked at runtime — a GPU when one is registered, CPU otherwise —
and the compute dtype follows it: FP16/BF16 on CUDA, Metal, or Vulkan; FP32 on
CPU. The library builds and its self-contained tests pass on Windows (MSVC),
Linux (GCC and Clang), and macOS (arm64).

## CI & Versioning

CI builds and tests a plain clone on Linux (GCC + Clang), Windows (MSVC), and
macOS/arm64, building the whole stack from source against each sibling's `main`
branch.

`weights/` is 86 GB and gitignored, so CI runners never have it. Model tests
gate on the checkpoint being present and skip without it; the rest build
synthetic fixtures and run for real. A green CI run therefore proves `brolm`
compiles everywhere and its self-contained tests pass — real-weight model
accuracy stays verified on hardware that holds the weights.

Coverage of `src/` + `include/brolm/` lands in each run's job summary
(`-DBROLM_COVERAGE=ON` locally; GCC/Clang only), and understates loading and
generation paths for the same reason.
[CodeQL](../.github/workflows/codeql.yml) runs weekly and on every push because
`brolm` parses untrusted safetensors, GGUF checkpoints, tokenizer vocab/merges,
and config JSON whose shapes and offsets index buffers. Dependencies are built
ahead of the traced build so their findings stay in their own repos.

**Versioning:** Pre-1.0. Consumers build this repo from source (a working tree
beside them or the head of `main`; release tags carry `cmake/bro_lock.cmake`),
so a tag is a release checkpoint rather than an ABI compatibility promise.
