# brolm

[![CI](https://github.com/wlejon/brolm/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brolm/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/brolm/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brolm/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure C++20 language- and multimodal-model inference for the
[bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md) —
the text counterpart to [brodiffusion](https://github.com/wlejon/brodiffusion).

Built on [brotensor](https://github.com/wlejon/brotensor), `bromath`, and
`broimage`. Inside [bro](https://github.com/wlejon/bro) it backs `bro.lm`
(`brolm_api`), and `brodiffusion` and `brosoundml` build on it.

Device selection happens at runtime (GPU when registered, else CPU): FP32 on
CPU, FP16/BF16 on CUDA, Metal, or Vulkan.

## Models & Capabilities

| Area | Supported models / features | Docs |
|---|---|---|
| **Generic loader (`brolm::hf`)** | Safetensors or GGUF (`Q4_K`/`Q6_K`/`Q8_0` on GPU) for Qwen2/3, LLaMA, Mistral, Gemma 1/2, Phi-3, GPT-2, BERT, M2M100 | [docs/hf.md](docs/hf.md) |
| **Encoders** | CLIP text & vision (ViT-L/14, BioCLIP), T5-XXL, ModernBERT, Laya decision model, LLM2Vec | [docs/models.md](docs/models.md#components) |
| **Decoder LLMs** | Qwen3, Gemma-2, Mistral 3 text, NLLB-200 translation (beam search) | [docs/models.md](docs/models.md#components) |
| **Multimodal VLMs** | Qwen3.5-VL (hybrid ViT + Gated DeltaNet), Qwen3-VL (2B–32B), Mistral 3.1 / Pixtral | [docs/qwen35-vl.md](docs/qwen35-vl.md) |
| **Tokenizers & Decoding** | CLIP / Qwen / Whisper BPE, T5 / Gemma / NLLB SentencePiece, Tekken, Llama-3; samplers (min-p, DRY); JIT grammar DFA; alignment adapters | [docs/models.md](docs/models.md#scope) |

## Quick Start

Fetch Qwen3 GGUF weights and load tokenizer, config, and model (safetensors
uses the same model class with a different loader entry point):

```bash
scripts/download_qwen3_gguf.sh   # pulls unsloth/Qwen3-0.6B-GGUF (BF16 + Q8_0)
```

```cpp
brotensor::gguf::File f("weights/Qwen3-0.6B-GGUF/Qwen3-0.6B-BF16.gguf");

auto tok = brolm::qwen::Tokenizer::from_gguf(f);
auto cfg = brolm::qwen::Qwen3Config::from_gguf(f);
brolm::qwen::Qwen3Model model(cfg);
model.load_weights(f);
```

Or run any Hugging Face safetensors / GGUF checkpoint directly with the
`brolm_hf` CLI ([docs/hf.md](docs/hf.md)):

```bash
brolm_hf describe weights/Qwen3-0.6B-GGUF/Qwen3-0.6B-BF16.gguf
brolm_hf bench    weights/Qwen3-0.6B-GGUF/Qwen3-0.6B-BF16.gguf --prompt 128 --new 64
```

For vision-language inference (`brolm::qwen35::VLM`), see
[docs/qwen35-vl.md](docs/qwen35-vl.md).

## Building

A plain clone resolves sibling dependencies (`bromath`, `brotensor`, `broimage`,
`bronze`, `brass`) from `../<name>` or fetches them at configure:

```bash
# CPU-only (FP32 default)
cmake -B build && cmake --build build --config Release
ctest --test-dir build -C Release

# GPU backends (forward to brotensor: CUDA, Metal, or Vulkan/AMD)
cmake -B build -DBROTENSOR_WITH_CUDA=ON
cmake -B build -DBROTENSOR_WITH_METAL=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON
```

Key CMake options (full dependency rules and CI notes in
[docs/models.md](docs/models.md#build-dependencies-and-platforms)):

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Enable GPU backend in `brotensor` (required for quantised GGUF) |
| `BROLM_ENABLE_API` | `ON` | Build the `brolm_api` Bronze JavaScript binding (`bro.lm`) |
| `BROLM_TESTS` | `ON` standalone | Build unit and integration tests under `tests/` |
| `BROLM_TOOLS` | `ON` standalone | Build ad-hoc CLI drivers under `tools/` (not run by ctest) |
| `BROLM_COVERAGE` | `OFF` | Instrument `brolm` for gcov coverage (`--coverage -O0 -g`, GCC/Clang top-level only) |
| `BROLM_INSTALL` | `OFF` | Install static lib + headers (prefer `add_subdirectory`) |

CI tests the CPU build on Linux (GCC, Clang), Windows (MSVC), and macOS
(arm64); real-weight and GPU runs stay on hardware holding `weights/`.

## Documentation

- [docs/models.md](docs/models.md) — full header/component catalog, GGUF
  support, VLM overview, build/dependency rules, CI, and versioning.
- [docs/hf.md](docs/hf.md) — model-free Hugging Face & GGUF checkpoint loader,
  captured decode graphs, parity, and benchmarks.
- [docs/qwen35-vl.md](docs/qwen35-vl.md) — Qwen3.5-VL architecture, image
  preprocessor, weight download, and CLI driver.

## License

[MIT](LICENSE)
