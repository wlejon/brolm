# brolm::hf — Hugging Face checkpoints without model code

`brolm::hf::Model::load(path)` runs a transformer checkpoint with no code
written for that model: a directory holding `config.json` and
`*.safetensors`, or a `.gguf` file (or a directory holding one GGUF model,
shards included). `brolm_hf` is the command line over it:

```
brolm_hf describe <path>                      # what the reader made of it
brolm_hf generate <path> --ids 1,2,3 --new 16 # greedy continuation
brolm_hf bench <path> --prompt 128 --new 64   # prefill / decode timing
brolm_hf encode <path> --ids-file ids.i32 --out h.f32 [--bidirectional]
brolm_hf see <path> --image pic.ppm --out rows.f32 # a vision tower's rows
```

It is also the model under brolm's named classes: `qwen::Qwen3Model`,
`mistral3::TextModel`, `gemma::Gemma2Model` and `llm2vec::Encoder` keep their
typed configs and turn them into the `config.json` the reader takes
(`Model::load(shards, config_json, prefix)`), so every one of them gets the
captured decode step, GGUF and quantized weights; `nllb::Translator` is the
two stacks of an M2M100 checkpoint plus its tokenizer and beam search; and
brosoundml's Qwen3-ASR decoder is the Qwen3 inside its checkpoint.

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
- **Encoder-decoders** (M2M100 / NLLB) have an `encoder.layers.` and a
  `decoder.layers.` stack; `LoadOptions::stack` picks which one a `Model` is
  (the decoder by default), with that stack's heads / FFN width from the
  config and its final `layer_norm`. A decoder layer's `encoder_attn.*` and
  `encoder_attn_layer_norm` make it cross-attending. M2M100's sinusoidal
  positions (from `pad_token_id + 1`), `scale_embedding`, LayerNorm eps 1e-5
  and the head tied to `model.shared` come from `model_type`. Other
  encoder-decoder families (BART, Marian, T5) are refused.

### GGUF

A GGUF file's metadata stands in for `config.json` (`<arch>.embedding_length`,
`.attention.head_count_kv`, `.rope.freq_base`, `.attn_logit_softcapping`, ...,
the vocabulary from `tokenizer.ggml.tokens`), and llama.cpp's tensor names
map back to the Hugging Face ones (`blk.N.attn_q` → `self_attn.q_proj`,
`ffn_norm` → the MLP's input norm, or Gemma's `pre_feedforward_layernorm`,
`post_ffw_norm` → `post_feedforward_layernorm`, Phi-3's fused `ffn_up`); from
there the reader is the same. What llama.cpp's converter changed is undone or
kept: Gemma's gains already carry the `+ 1`; "llama"-architecture files
(LLaMA, Mistral) store q/k rows already in interleaved RoPE order, so only the
others are permuted; Llama 3's frequency scaling comes from `rope_freqs`.
Quantized matmul weights (Q4_K / Q6_K / Q8_0) keep their dtype (row
permutations and fused-projection slices move whole quant blocks on the host)
and run through the fused-dequant matmuls; the embedding table and norm gains
are dequantized at load. A tensor the map does not know refuses the load.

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
from tables built once for every position. On CUDA and Vulkan the
single-token decode step is captured as a graph (a CUDA graph, a recorded
Vulkan command buffer) and replayed; Metal runs it eagerly. Positions, the KV write row
and the attention length are device-side values staged between replays
(`flash_attention_decode_len`, or the masked kernel when soft-capping or a
window needs it).

A `Model` holds only weights. A sequence's KV cache, scratch and captured
step live in a `State` (`make_state(max_len)`, then `forward(state, ...)`), so
any number of streams run on one loaded model; the stateless-looking calls
(`allocate_cache`, `forward`, ...) use the model's own state. Each captured
step owns its scratch, so a later, longer prefill never moves memory a graph
points at.

A State can hold several hypotheses (`make_state(max_len, beams)`): every
layer's K and V share one buffer, hypothesis b's rows from `b * max_len`.
`forward` prefills hypothesis 0; `step_beams(state, tokens, n)` appends one
token to each of hypotheses 0..n-1 (one captured graph per n: the linears
batched over the n rows, each row's attention over its own block);
`reorder(state, parent)` moves every cached row of the hypotheses that change
parent in one gather and one scatter. A cross-attending decoder reads the
encoder rows given by `set_memory(state, memory)`, projected once to each
layer's cross K / V.
`brolm::detail::generate` drives a loaded causal model (sampling, penalties,
grammars).

### Prompts and pictures

`Model::read_prompt` reads a `Prompt` (`make_prompt`: ids, pictures, and how
many leading ids later prompts share) into the model's own state. It keeps
the recurrent states at the shared start and at the prompt's end, so a later
prompt that begins the same reads on from the longest kept start; the
attached drafter goes back along with the model.

A hybrid checkpoint with a vision tower (`model.visual.*`) loads it unless
`LoadOptions::vision` is false. `Model::see` turns an image, or two frames of
a video, into a `Picture`; its rows stand in place of the placeholder's
embedding, at (time, height, width) positions, and the text after goes on
from the largest of them. The hashed n-gram embeddings still read the
placeholder ids, and a QSA group is rotated by its first row's position.
`brolm_test_hf_prompt` checks this on a random two-layer stack: the same rows
read whole, in pieces, a step at a time and after going back give the same
logits.

## Checked against transformers

`tests/ref/hf_models.json` holds pre-recorded fp32 reference outputs for
checkpoints under `weights/hf/<name>/`;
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

Qwen3-0.6B gives the same 16 greedy tokens from its safetensors, BF16 GGUF and
Q8_0 GGUF.

## Speed

`brolm_hf bench`, RTX 4090, 128-token prompt:

| checkpoint | prefill | decode |
|---|---|---|
| gemma-2-2b (safetensors) | 12.9 ms | 6.68 ms/token |
| Qwen3-0.6B (safetensors) | 5.6 ms | 2.07 ms/token |
| Qwen3-0.6B Q8_0 (GGUF) | 8.4 ms | 1.49 ms/token |
| Mistral-Small-3.1-24B Q4_K_M (GGUF) | 76.8 ms | 16.7 ms/token (~14 GB of weights a token: 85% of DRAM bandwidth) |

NLLB-200-distilled-600M, 5 beams, a 25-token English sentence to French:
84 ms (29 beam steps, each one graph; the tied 256k-row head is 16 ms of
it, read once per step at 93% of DRAM bandwidth). Its hypotheses match
transformers' token for token.

The reader builds the op sequence a hand-written decoder of these families
would, so a direct implementation buys no speed; it buys whatever its model
has that the reader does not place (Qwen3-VL and Qwen3.5 have their own
decoders).
