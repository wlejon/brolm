# brolm::hf — Hugging Face checkpoints without model code

`brolm::hf::Model::load(dir)` runs a transformer checkpoint from a directory
holding `config.json` and `*.safetensors`, with no code written for that
model. `brolm_hf` is the command line over it:

```
brolm_hf describe <dir>                      # what the reader made of it
brolm_hf generate <dir> --ids 1,2,3 --new 16 # greedy continuation
brolm_hf bench <dir> --prompt 128 --new 64   # prefill / decode timing
brolm_hf encode <dir> --ids-file ids.i32 --out h.f32 [--bidirectional]
```

## How a checkpoint is read

- **The layer stack** is the `<prefix><N>.` run most tensor names share
  (`model.layers.`, `transformer.h.`, `bert.encoder.layer.`); its length is
  the largest `N` + 1.
- **Each layer tensor's role** comes from its suffix inside the layer, from a
  table of the names the families use: `self_attn.q_proj` / `attention.self.query`
  / `attn.q`, fused `qkv_proj` / `c_attn` / `Wqkv`, `mlp.gate_up_proj`,
  `fc1` / `intermediate.dense` / `c_fc`, and so on. A layer tensor no role
  claims refuses the load, naming it. Buffers with no weights (`inv_freq`,
  GPT-2's `attn.bias` mask) are skipped; TF-era `gamma` / `beta` names read as
  `weight` / `bias`.
- **Norms**: a norm with a bias is LayerNorm, else RMSNorm. Where the norms
  sit says the placement: `attention.output.LayerNorm` is BERT's post-norm,
  `pre_feedforward_layernorm` / `post_feedforward_layernorm` the sandwich of
  Gemma 2, otherwise pre-norm, with
  `post_attention_layernorm` as the MLP's input norm.
- **The numbers** come from `config.json` under any of their usual spellings
  (`hidden_size` / `n_embd` / `d_model`, `num_key_value_heads`,
  `layer_norm_epsilon`, ...), or its `text_config`.
- **What no tensor shows** comes from `model_type`: Gemma's `1 + w` norm gain,
  `sqrt(hidden)` embedding scale and `query_pre_attn_scalar`; RoBERTa's
  position offset (`pad_token_id + 1`); GPT-2's Conv1D `(in, out)` weights.
  Gemma-2's soft-capping and sliding windows (alternate layers, or
  `layer_types` / `sliding_window_pattern` when the config has them) come from
  the config. RoPE scaling `linear` and `llama3` are applied to the
  frequencies.
- **Causal or encoder**: `architectures` naming a `CausalLM` / `LMHeadModel`
  head is a decoder; the BERT family and `ForMaskedLM` heads are encoders.
  `LoadOptions::bidirectional` runs a decoder as an encoder (LLM2Vec).

Refused at load, with the reason: GPT-NeoX / Falcon / BLOOM / GPT-J / Phi-1/2
(QKV fused per head, parallel residuals, partial rotary), partial rotary
elsewhere, a second RoPE theta for local layers (Gemma 3), other RoPE
scalings, unknown activations.

## How it runs

Weights load at the compute dtype (FP16 on a GPU, `LoadOptions::bf16` for
BF16). Fused projections are split into their parts at load, the HF
`rotate_half` RoPE layout is permuted into brotensor's interleaved pairs (q/k
rows and the qk-norm gains), and the query scale folds into `q_proj` (or the
q norm). The forward is brotensor's fused ops: the 16-bit GEMV / tensor-core
linears, `flash_attention_decode` with GQA, soft-capping and sliding windows
over the KV cache, `flash_attention_gqa_forward` for encoding,
`fused_residual_rmsnorm` where a residual add meets the next RMS norm, RoPE
from tables built once for every position. On CUDA the single-token decode
step is captured as a CUDA graph and replayed: positions, the KV write row
and the attention length are device-side values staged between replays
(`flash_attention_decode_len`, or the masked kernel when soft-capping or a
window needs it).

`brolm::detail::generate` drives a loaded causal model (sampling, penalties,
grammars).

## Checked against transformers

`tests/ref/gen_hf_models.py` runs every checkpoint under `weights/hf/<name>/`
through transformers in fp32 and writes `tests/ref/hf_models.json`;
`brolm_test_hf` compares (last-position top-20 logits within FP16 rounding,
the same top token, the greedy continuation; encoder hidden rows). On a 4090,
all agree on the full 16-token greedy continuation:

| checkpoint | family | top-20 logits max diff |
|---|---|---|
| gpt2 | GPT-2 (Conv1D, learned positions, LayerNorm) | 0.10 at logits ~70 |
| qwen2.5-0.5b | Qwen2 (q/k/v biases) | 0.008 |
| qwen3-0.6b | Qwen3 (qk-norm) | 0.011 |
| smollm2-360m | LLaMA | 0.015 |
| bert-base-uncased | BERT encoder (post-norm, token types) | hidden 0.011 at \|h\| 6 |

## Against brolm's own implementations

`brolm_bench_hf_vs_native <dir> gemma2|qwen3|llm2vec` runs one checkpoint
through both, on the same ids (RTX 4090, 128-token prompt, 64 decoded):

| model | generic | native | |
|---|---|---|---|
| gemma-2-2b | prefill 12.89 ms, decode 6.68 ms/token | 12.87 ms, 7.65 ms/token | greedy 16/16 agree; the native Gemma-2 has no captured decode step |
| Qwen3-0.6B | prefill 5.58 ms, decode 2.07 ms/token | 5.42 ms, 2.13 ms/token | greedy 16/16 agree |
| llm2vec-llama3-8b (encode) | 31.5 ms | 31.4 ms | hidden within 0.06 at \|h\| 32 |

The generic path builds the same op sequence a hand-written decoder of these
families does, so it runs at the same speed; what a direct implementation
buys is whatever its model has that the reader does not place.
