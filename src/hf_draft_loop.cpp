// Speculative decoding loop (greedy, Leviathan-Chen stochastic, penalties,
// Brass-JIT / TokenTrie Grammar) using DraftModel + target Model rollback.

#include "brolm/hf_draft.h"

#include "brolm/detail/device.h"
#include "brolm/sampler.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace brolm::hf {

namespace bt = brotensor;
using clk = std::chrono::steady_clock;

namespace {

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

bt::Tensor flat_view(const bt::Tensor& t, std::size_t elem_off, int rows, int cols) {
    return bt::Tensor::view(t.device,
                            static_cast<char*>(t.data) + elem_off * static_cast<std::size_t>(bt::dtype_size_bytes(t.dtype)),
                            rows, cols, t.dtype);
}

bt::Tensor row_view(const bt::Tensor& t, int r0, int rows) {
    return flat_view(t, static_cast<std::size_t>(r0) * static_cast<std::size_t>(t.cols), rows, t.cols);
}

void unpack_row_to_f32(const uint8_t* raw, bt::Dtype dt, int row, int cols, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(cols));
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
    if (dt == bt::Dtype::FP32) {
        std::memcpy(out.data(), raw + off * 4, static_cast<std::size_t>(cols) * 4);
    } else if (dt == bt::Dtype::FP16 || dt == bt::Dtype::BF16) {
        const uint8_t* s = raw + off * sizeof(uint16_t);
        const bool is_fp16 = (dt == bt::Dtype::FP16);
        for (int i = 0; i < cols; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, s + static_cast<std::size_t>(i) * sizeof(uint16_t), sizeof(uint16_t));
            out[static_cast<std::size_t>(i)] = is_fp16 ? bt::fp16_bits_to_fp32(bits) : bt::bf16_bits_to_fp32(bits);
        }
    }
}

void download_raw_rows(const bt::Tensor& t, std::vector<uint8_t>& raw) {
    raw.resize(t.bytes());
    t.copy_to_host_raw(raw.data(), raw.size());
}

}  // namespace

std::vector<int32_t> generate_speculative(
    Model& model,
    const std::vector<int32_t>& prompt_ids,
    int eos_id,
    const brolm::detail::GenerateOptions& opts,
    const std::function<std::string(int32_t)>& decode_fn,
    brolm::detail::TokenCallback callback,
    const std::atomic<bool>* cancel,
    int draft_k_override,
    SpecStats* stats_out,
    const std::vector<std::string>* vocab_tokens) {
    brolm::detail::ModelGateGuard<Model> gateGuard(model, 0);
    std::vector<int32_t> generated;
    SpecStats stats;
    auto finish = [&]() {
        model.set_last_spec_stats(stats);
        if (stats_out) *stats_out = stats;
        return generated;
    };

    if (prompt_ids.empty() || opts.max_new_tokens <= 0) return finish();

    const DraftModel* dm = model.draft_model();
    const int eff_k = draft_k_override >= 0 ? draft_k_override : model.draft_k();
    const int vocab = model.config().vocab_size;
    const bool stop = opts.stop_on_eos && eos_id >= 0;
    const int grammar_eos = stop ? eos_id : -1;
    const bool has_grammar = opts.grammar != nullptr;
    const auto& sp = opts.sampling;
    const bool greedy = (sp.temperature <= 0.0f || sp.top_k == 1);
    const bool has_penalties = (sp.repetition_penalty != 1.0f || sp.frequency_penalty != 0.0f ||
                                sp.presence_penalty != 0.0f || sp.dry_multiplier > 0.0f);

    std::mt19937_64 rng(sp.seed);
    std::vector<int32_t> context = prompt_ids;
    Grammar grammar_state;
    if (has_grammar) grammar_state = opts.grammar->clone();

    auto get_token_str = [&](int32_t id) -> std::string {
        return decode_fn ? decode_fn(id) : std::string();
    };
    std::vector<std::string> owned_vocab;
    const std::vector<std::string>* vocab_ptr = vocab_tokens;
    if (has_grammar && !vocab_ptr) {
        owned_vocab.resize(static_cast<std::size_t>(vocab));
        for (int i = 0; i < vocab; ++i) {
            owned_vocab[static_cast<std::size_t>(i)] = get_token_str(static_cast<int32_t>(i));
        }
        vocab_ptr = &owned_vocab;
    }
    auto mask_row = [&](Grammar& g, std::vector<float>& row) -> bool {
        g.mask_logits(row.data(), vocab, *vocab_ptr, grammar_eos);
        return brolm::detail::any_allowed(row.data(), vocab);
    };

    auto effective_cb = callback ? callback : opts.on_token;
    const int max_k = (dm && eff_k > 0) ? std::min(eff_k, 8) : 0;
    const int max_seq = static_cast<int>(prompt_ids.size()) + opts.max_new_tokens + max_k + 2;
    model.allocate_cache(max_seq);

    // 1. Prompt prefill (with hidden states when drafting is active)
    bt::Tensor logits, hidden_prompt;
    model.forward_last(prompt_ids.data(), static_cast<int>(prompt_ids.size()), logits,
                       max_k > 0 ? &hidden_prompt : nullptr);
    if (cancel && cancel->load(std::memory_order_acquire)) return finish();

    std::vector<float> row = brolm::detail::last_row_fp32(logits);
    if (has_grammar && !mask_row(grammar_state, row)) return finish();
    int next = sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size()));
    if (stop && next == eos_id) return finish();

    std::string next_text = get_token_str(static_cast<int32_t>(next));
    if (has_grammar) grammar_state.accept(next_text);
    generated.push_back(static_cast<int32_t>(next));
    context.push_back(static_cast<int32_t>(next));
    if (effective_cb && !effective_cb(static_cast<int32_t>(next), next_text)) return finish();
    if (static_cast<int>(generated.size()) >= opts.max_new_tokens) return finish();

    // Non-speculative fallback when draft is disabled
    if (max_k <= 0) {
        while (static_cast<int>(generated.size()) < opts.max_new_tokens) {
            if (cancel && cancel->load(std::memory_order_acquire)) break;
            int32_t cur = generated.back();
            model.forward_last(&cur, 1, logits);
            row = brolm::detail::last_row_fp32(logits);
            if (has_grammar && !mask_row(grammar_state, row)) break;
            next = sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size()));
            if (stop && next == eos_id) break;
            next_text = get_token_str(static_cast<int32_t>(next));
            if (has_grammar) grammar_state.accept(next_text);
            generated.push_back(static_cast<int32_t>(next));
            context.push_back(static_cast<int32_t>(next));
            if (effective_cb && !effective_cb(static_cast<int32_t>(next), next_text)) break;
        }
        return finish();
    }

    // 2. Initialize & prefill DraftState on prompt transitions
    DraftState ds;
    dm->reset(ds, max_seq);
    const int Lp = static_cast<int>(prompt_ids.size());
    ds.ctx_prev2 = dm->config().eos_token_id;
    ds.ctx_prev1 = prompt_ids[0];
    if (Lp >= 2) {
        dm->advance(ds, model, row_view(hidden_prompt, 0, Lp - 1), prompt_ids.data() + 1, Lp - 1);
    }

    bt::Tensor h_frontier = row_view(hidden_prompt, Lp - 1, 1).clone();
    int32_t tok_frontier = static_cast<int32_t>(next);

    const auto& sl_ids = dm->shortlist_ids();
    const int V_short = dm->config().shortlist_size;
    const float logit_scale = dm->config().logit_scale > 0.0f ? dm->config().logit_scale : 1.0f;
    std::vector<float> draft_logits_short;
    std::vector<float> full_draft_logits;
    if (has_grammar || has_penalties) full_draft_logits.resize(static_cast<std::size_t>(vocab));

    // Pre-allocated vectors for speculative cycle
    std::vector<int32_t> draft_toks;
    std::vector<std::vector<float>> draft_q_short;  // only used when !greedy
    std::vector<int32_t> verify_batch;
    std::vector<uint8_t> raw_logits;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    Grammar draft_grammar;
    if (has_grammar) draft_grammar = grammar_state.clone();

    // 3. Speculative decode loop
    while (static_cast<int>(generated.size()) < opts.max_new_tokens) {
        if (cancel && cancel->load(std::memory_order_acquire)) break;
        const int rem = opts.max_new_tokens - static_cast<int>(generated.size());
        const int K = std::min(max_k, rem - 1);

        if (K <= 0) {
            model.forward_last(&tok_frontier, 1, logits);
            row = brolm::detail::last_row_fp32(logits);
            if (has_grammar && !mask_row(grammar_state, row)) break;
            next = sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size()));
            if (stop && next == eos_id) break;
            next_text = get_token_str(static_cast<int32_t>(next));
            if (has_grammar) grammar_state.accept(next_text);
            generated.push_back(static_cast<int32_t>(next));
            context.push_back(static_cast<int32_t>(next));
            if (effective_cb) effective_cb(static_cast<int32_t>(next), next_text);
            break;
        }

        // Step A: Draft K tokens with DraftModel
        const auto td0 = clk::now();
        const int base_len = model.cache_len();
        draft_toks.clear();
        draft_q_short.clear();

        if (has_grammar) draft_grammar.sync_state_from(grammar_state);
        std::vector<int32_t> draft_ctx;
        if (has_penalties) draft_ctx = context;

        int32_t cur_tok = tok_frontier;
        int32_t post_step1_prev2 = ds.ctx_prev1;
        int32_t post_step1_prev1 = tok_frontier;

        const bool adaptive_stop = (opts.draft_stop_margin > 0.0f);
        for (int j = 0; j < K; ++j) {
            int32_t short_idx = 0;
            const bool need_logits = !greedy || has_grammar || has_penalties || (adaptive_stop && j >= 1);
            const bool fast_greedy = !need_logits;
            dm->step_draft(ds, model, j == 0 ? &h_frontier : nullptr, cur_tok, fast_greedy, short_idx,
                           fast_greedy ? nullptr : &draft_logits_short);
            if (j == 0) {
                post_step1_prev2 = ds.ctx_prev2;
                post_step1_prev1 = ds.ctx_prev1;
            }
            if (adaptive_stop && j >= 1 && !draft_logits_short.empty()) {
                float best1 = -std::numeric_limits<float>::infinity();
                float best2 = -std::numeric_limits<float>::infinity();
                int best_i = 0;
                for (int i = 0; i < V_short; ++i) {
                    const float v = draft_logits_short[static_cast<std::size_t>(i)];
                    if (v > best1) { best2 = best1; best1 = v; best_i = i; }
                    else if (v > best2) { best2 = v; }
                }
                short_idx = best_i;
                if ((best1 - best2) < opts.draft_stop_margin) {
                    break;  // uncertain tail token: verify the confident prefix we already drafted
                }
            }
            int32_t d_tok = sl_ids[static_cast<std::size_t>(short_idx)];
            if (!greedy || has_grammar || has_penalties) {
                if (!greedy && logit_scale != 1.0f) {
                    for (float& v : draft_logits_short) v *= logit_scale;
                }
                if (!greedy && !has_grammar && !has_penalties) {
                    std::vector<float> q_sl = compute_sampling_probs(draft_logits_short.data(), V_short, sp);
                    double r = u01(rng), acc = 0.0;
                    d_tok = sl_ids[0];
                    for (int i = 0; i < V_short; ++i) {
                        acc += q_sl[static_cast<std::size_t>(i)];
                        if (r < acc) { d_tok = sl_ids[static_cast<std::size_t>(i)]; break; }
                    }
                    draft_q_short.push_back(std::move(q_sl));
                } else {
                    std::fill(full_draft_logits.begin(), full_draft_logits.end(),
                              -std::numeric_limits<float>::infinity());
                    for (int i = 0; i < V_short; ++i) {
                        full_draft_logits[static_cast<std::size_t>(sl_ids[static_cast<std::size_t>(i)])] =
                            draft_logits_short[static_cast<std::size_t>(i)];
                    }
                    if (has_grammar && !mask_row(draft_grammar, full_draft_logits)) {
                        break;
                    }
                    if (greedy) {
                        d_tok = sample_token(full_draft_logits.data(), vocab, sp, rng,
                                             has_penalties ? draft_ctx.data() : nullptr,
                                             has_penalties ? static_cast<int>(draft_ctx.size()) : 0);
                    } else {
                        std::vector<float> q_full = compute_sampling_probs(
                            full_draft_logits.data(), vocab, sp,
                            has_penalties ? draft_ctx.data() : nullptr,
                            has_penalties ? static_cast<int>(draft_ctx.size()) : 0);
                        double r = u01(rng), acc = 0.0;
                        d_tok = sl_ids[0];
                        for (int i = 0; i < V_short; ++i) {
                            const int32_t vid = sl_ids[static_cast<std::size_t>(i)];
                            acc += q_full[static_cast<std::size_t>(vid)];
                            if (r < acc) { d_tok = vid; break; }
                        }
                        std::vector<float> q_sl(static_cast<std::size_t>(V_short));
                        for (int i = 0; i < V_short; ++i) {
                            q_sl[static_cast<std::size_t>(i)] = q_full[static_cast<std::size_t>(sl_ids[static_cast<std::size_t>(i)])];
                        }
                        draft_q_short.push_back(std::move(q_sl));
                    }
                    if (has_grammar) {
                        if (stop && d_tok == eos_id) {
                            draft_toks.push_back(d_tok);
                            break;
                        }
                        draft_grammar.accept(get_token_str(d_tok));
                    }
                    if (has_penalties) draft_ctx.push_back(d_tok);
                }
            }
            draft_toks.push_back(d_tok);
            cur_tok = d_tok;
            if (stop && d_tok == eos_id) break;
        }
        const int K_act = static_cast<int>(draft_toks.size());
        stats.drafted += K_act;
        stats.draft_ms += ms_since(td0);

        // Step B: Single target verification forward on [tok_frontier, d_1, ..., d_{K_act}]
        const auto tv0 = clk::now();
        verify_batch.clear();
        verify_batch.push_back(tok_frontier);
        verify_batch.insert(verify_batch.end(), draft_toks.begin(), draft_toks.end());
        const int M = static_cast<int>(verify_batch.size());

        bt::Tensor logits_M, hidden_M;
        model.forward(verify_batch.data(), M, logits_M, &hidden_M);
        download_raw_rows(logits_M, raw_logits);
        stats.verify_steps += 1;
        stats.verify_ms += ms_since(tv0);

        // Step C: Exact verification of positions 0 .. K_act - 1 (+ bonus position K_act)
        int accepted = 0;
        bool stopped = false;
        int32_t next_frontier_tok = -1;

        for (int j = 0; j < K_act; ++j) {
            unpack_row_to_f32(raw_logits.data(), logits_M.dtype, j, vocab, row);
            if (has_grammar && !mask_row(grammar_state, row)) {
                stopped = true;
                break;
            }
            const int32_t d_tok = draft_toks[static_cast<std::size_t>(j)];
            int32_t chosen = -1;
            bool match = false;

            if (greedy) {
                if (opts.spec_accept_margin > 0.0f) {
                    if (has_penalties) {
                        apply_repetition_penalties(row.data(), vocab, context.data(), static_cast<int>(context.size()), sp);
                        apply_dry_penalty(row.data(), vocab, context.data(), static_cast<int>(context.size()), sp, vocab_ptr);
                    }
                    int best_id = 0;
                    float best_v = -std::numeric_limits<float>::infinity();
                    for (int i = 0; i < vocab; ++i) {
                        if (row[static_cast<std::size_t>(i)] > best_v) {
                            best_v = row[static_cast<std::size_t>(i)];
                            best_id = i;
                        }
                    }
                    const float dv = (d_tok >= 0 && d_tok < vocab) ? row[static_cast<std::size_t>(d_tok)]
                                                                   : -std::numeric_limits<float>::infinity();
                    if (d_tok == best_id || (std::isfinite(dv) && (best_v - dv) <= opts.spec_accept_margin)) {
                        chosen = d_tok;
                        match = true;
                    } else {
                        chosen = static_cast<int32_t>(best_id);
                        match = false;
                    }
                } else {
                    chosen = static_cast<int32_t>(
                        sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size())));
                    match = (chosen == d_tok);
                }
            } else {
                const std::vector<float> p = compute_sampling_probs(
                    row.data(), vocab, sp, context.data(), static_cast<int>(context.size()));
                const auto& q_sl = draft_q_short[static_cast<std::size_t>(j)];
                const int32_t s_idx = dm->vocab_to_short()[static_cast<std::size_t>(d_tok)];
                const float qd = s_idx >= 0 ? q_sl[static_cast<std::size_t>(s_idx)] : 0.0f;
                const float pd = p[static_cast<std::size_t>(d_tok)];
                if (qd > 0.0f && u01(rng) < std::min(1.0, static_cast<double>(pd) / static_cast<double>(qd))) {
                    chosen = d_tok;
                    match = true;
                } else {
                    std::vector<float> resid = p;
                    for (int i = 0; i < V_short; ++i) {
                        const std::size_t vid = static_cast<std::size_t>(sl_ids[static_cast<std::size_t>(i)]);
                        resid[vid] = std::max(0.0f, resid[vid] - q_sl[static_cast<std::size_t>(i)]);
                    }
                    double rsum = 0.0;
                    for (float v : resid) rsum += v;
                    if (rsum > 1e-12) {
                        double r = u01(rng) * rsum, acc = 0.0;
                        chosen = 0;
                        for (int i = 0; i < vocab; ++i) {
                            acc += resid[static_cast<std::size_t>(i)];
                            if (r < acc) { chosen = i; break; }
                        }
                    } else {
                        chosen = static_cast<int32_t>(
                            sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size())));
                    }
                    match = false;
                }
            }

            if (stop && chosen == eos_id) {
                stopped = true;
                break;
            }
            const std::string ctext = get_token_str(chosen);
            if (has_grammar) grammar_state.accept(ctext);
            generated.push_back(chosen);
            context.push_back(chosen);
            if (effective_cb && !effective_cb(chosen, ctext)) {
                stopped = true;
                break;
            }
            if (static_cast<int>(generated.size()) >= opts.max_new_tokens) {
                stopped = true;
                break;
            }
            if (match) {
                ++accepted;
                stats.accepted += 1;
            } else {
                next_frontier_tok = chosen;
                break;
            }
        }

        if (stopped) break;

        if (accepted == K_act) {
            unpack_row_to_f32(raw_logits.data(), logits_M.dtype, K_act, vocab, row);
            if (has_grammar && !mask_row(grammar_state, row)) break;
            const int32_t bonus = static_cast<int32_t>(
                sample_token(row.data(), vocab, sp, rng, context.data(), static_cast<int>(context.size())));
            if (stop && bonus == eos_id) break;
            const std::string btext = get_token_str(bonus);
            if (has_grammar) grammar_state.accept(btext);
            generated.push_back(bonus);
            context.push_back(bonus);
            if (effective_cb && !effective_cb(bonus, btext)) break;
            if (static_cast<int>(generated.size()) >= opts.max_new_tokens) break;
            next_frontier_tok = bonus;
        }

        // Step D: Roll target back to base_len + accepted + 1 and sync DraftState on TRUE teacher hidden states!
        model.truncate_cache(base_len + accepted + 1);
        dm->truncate(ds, base_len, post_step1_prev2, post_step1_prev1);
        if (accepted > 0) {
            dm->advance(ds, model, row_view(hidden_M, 0, accepted), draft_toks.data(), accepted);
        }
        h_frontier = row_view(hidden_M, accepted, 1).clone();
        tok_frontier = next_frontier_tok;
    }

    return finish();
}

std::vector<int32_t> generate_speculative_dispatch(
    Model& model,
    const std::vector<int32_t>& prompt_ids,
    int eos_id,
    const brolm::detail::GenerateOptions& opts,
    const std::function<std::string(int32_t)>& decode_fn,
    brolm::detail::TokenCallback callback) {
    return generate_speculative(model, prompt_ids, eos_id, opts, decode_fn, std::move(callback));
}

}  // namespace brolm::hf
