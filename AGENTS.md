# AGENTS.md — brolm

## Role & Boundaries

`brolm` is the pure C++20 language, encoder, and multimodal VLM inference library for the **bro** ecosystem (text counterpart to `brodiffusion`, backing `bro.lm` in `bro` and consumed by `brodiffusion` and `brosoundml`).

- **No GPU kernels in `brolm`.** All compute dispatches through `brotensor` ops (FP32 CPU default; FP16/BF16 on CUDA, Metal, or Vulkan). If a kernel is missing, add it to `../brotensor`.
- **Sibling dependencies** (via `bro_dependency()` in `cmake/bro_deps.cmake`, tracking `main`): `bromath`, `bronze` (brings `brass` for grammar JIT / `BROLM_HAS_BRASS_JIT`), `brotensor` (also provides `<brotensor/json.h>` — there is no `detail/json.h`), and `broimage` (host-side image decode/resample for VLM drivers).
- **Loaders & formats.** Hugging Face checkpoints (`config.json` + sharded safetensors) and `.gguf` files load directly through `brolm::detail::weights::Source` (`brolm::hf` + named model classes). On-disk GGUF block quants (`Q4_K`, `Q6_K`, `Q8_0`) stay quantized and run on all GPU backends (CUDA, Metal, Vulkan); CPU is FP32-only.
- **Byte-level BPE** tokenizers share `brolm::detail::bpe`; SentencePiece Unigram tokenizers share `brolm::detail::spm_unigram`.
- **Constrained decoding & verification.** `brolm/grammar.h` + `brolm/grammar_jit.h` compile DFA logit masks via Brass (disk cache configurable via `BRO_LM_CACHE_DIR`); `brolm/verified_validator.h` enforces semantic/SMT invariants over structured outputs via `brass::verify`.

## Build & Test

```bash
# Linux / macOS (Ninja, single-config)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# GPU backends (forward to brotensor)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_CUDA=ON
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_METAL=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON

# Windows (MSVC multi-config)
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Tests are plain `int main()` executables under `tests/` (no gtest). Synthetic tests run everywhere; checkpoint-gated tests look under `weights/` (or env overrides) and skip cleanly when absent.

## CMake Options & Targets

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` |
| `BROLM_ENABLE_API` | `ON` | Build `brolm_api` Bronze JS binding (`bro.lm`) |
| `BROLM_TESTS` | `ON` standalone | Build ctest suite under `tests/` |
| `BROLM_TOOLS` | `ON` standalone | Build 11 CLI drivers under `tools/` (not run by ctest) |
| `BROLM_COVERAGE` | `OFF` | Instrument `brolm` for gcov (`--coverage -O0 -g`, GCC/Clang top-level only) |
| `BROLM_INSTALL` | `OFF` | Install static lib + headers (prefer `add_subdirectory`, no package config) |

**Library targets:** `brolm` (`brolm::brolm`), `brolm_api` (`src/api/`, mounts `bro.lm`).
**CLI tools (`tools/`):** `brolm_hf`, `brolm_run_qwen35_image`, `brolm_run_qwen35_text`, `brolm_run_mistral_image`, `brolm_run_mistral_text`, `brolm_run_nllb_translate`, `brolm_bench_decode`, `brolm_bench_t5`, `brolm_bench_laya`, `brolm_llm2vec_encode`, `brolm_convert_llm2vec`.

## Weights & Data Paths

- `weights/` at repo root is gitignored; download scripts live in `scripts/download_*.sh` (and `scripts/download_mistral.ps1`).
- Offline conversion/table helpers are Bronze JS (`scripts/*.js`) or C++ tools (`brolm_convert_llm2vec`), never invoked at build/runtime.
- Grammar JIT kernel cache directory overrides via `BRO_LM_CACHE_DIR`.

## Directory Map

```
include/brolm/          Public headers (hf, clip, t5, qwen, qwen35_*, qwen3vl_*,
                        mistral3_*, gemma2, nllb, modernbert, laya*, llm2vec,
                        alignment_adapter, sampler, grammar*, verified_validator, api)
include/brolm/detail/   Internal BPE/SPM/Unicode, weights::Source, compute/device glue
src/                    Implementations + src/grammar/ + src/detail/
src/api/                brolm_api Bronze JavaScript binding (bro.lm)
tests/                  Unit & checkpoint-gated tests (ctest)
tools/                  11 standalone CLI/benchmark/conversion binaries
scripts/                Weight download shell scripts and Bronze JS offline helpers
docs/                   hf.md, models.md, qwen35-vl.md
weights/                Local HF / GGUF checkpoints (gitignored)
```

## Load-Bearing Invariants

- **File size:** Keep all source files strictly `< 1,000` lines; decompose before crossing.
- **Sibling edits:** Always edit sibling repos in `../<name>`, never in a build tree's `_deps/<name>-src`.
- **Dependencies track `main`:** `cmake/bro_deps.cmake` resolves existing target → `../<name>` → GitHub `main` (no commit pins on `main`).
- **Zero Python:** Pure C++20 runtime/build/tests; offline scripts use POSIX shell / PowerShell / Bronze JS only.
- **New model checklist:** Add header in `include/brolm/`, source in `src/`, test in `tests/`, and wire into `CMakeLists.txt` + `tests/CMakeLists.txt`.
