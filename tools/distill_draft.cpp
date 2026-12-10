// brolm_distill_draft — CLI driver for Qwen4-MTP micro-drafter distillation.

#include "distill_draft_mtp.h"
#include "distill_draft_spike2.h"

using namespace distill_mtp;

namespace {

int run(int argc, char** argv) {
    std::string teacher_dir = "/home/j/projects/brolm/weights/Qwen4-35B-A3B";
    std::string out_dir = "/home/j/projects/brolm/weights/Qwen4-35B-A3B-draft";
    std::string pile_path =
        "/home/j/.cache/huggingface/datasets/NeelNanda___pile-10k/default/0.0.0/"
        "127bfedcd5047750df5ccf3a12979a47bfa0bafa/pile-10k-train.arrow";
    std::vector<std::string> code_dirs = {
        "/home/j/projects/bro/docs",
        "/home/j/projects/brolm/include",
        "/home/j/projects/brolm/src",
        "/home/j/projects/brotensor/include",
    };
    int train_chunks_target = 600;
    int val_chunks_target = 32;
    int seq_T = 256;
    int shortlist_size = 16384;
    int distilled_inter = 2048;
    int step2_rank = 384;
    int mlp_epochs = 16;
    int s2_epochs = 14;
    bool check_mtp_only = false;
    bool run_probe_2b = true;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--teacher") teacher_dir = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--pile") pile_path = next();
        else if (a == "--train-chunks") train_chunks_target = std::stoi(next());
        else if (a == "--val-chunks") val_chunks_target = std::stoi(next());
        else if (a == "--seq") seq_T = std::stoi(next());
        else if (a == "--shortlist") shortlist_size = std::stoi(next());
        else if (a == "--distilled-inter") distilled_inter = std::stoi(next());
        else if (a == "--step2-rank") step2_rank = std::stoi(next());
        else if (a == "--mlp-epochs") mlp_epochs = std::stoi(next());
        else if (a == "--s2-epochs") s2_epochs = std::stoi(next());
        else if (a == "--check-mtp") check_mtp_only = true;
        else throw std::runtime_error("unknown option " + a);
    }

    bt::init();
    const auto t_start = clk::now();
    std::string tok_path = (fs::path(teacher_dir) / "tokenizer.json").string();
    if (!fs::exists(tok_path)) tok_path = (fs::path(teacher_dir) / "tokenizer-compat" / "tokenizer.json").string();
    auto tok = brolm::qwen::Tokenizer::from_tokenizer_json(tok_path);

    std::printf("[distill-mtp] loading teacher model: %s\n", teacher_dir.c_str());
    std::fflush(stdout);
    auto teacher = brolm::hf::Model::load(teacher_dir);
    const bt::Device dev = teacher->device();
    const bt::Dtype dt = teacher->compute_dtype();
    const int H = teacher->arch().hidden, V = teacher->arch().vocab_size;
    int eos_id = 248046;
    {
        const auto im_end = tok.encode("<|im_end|>");
        if (im_end.size() == 1) eos_id = im_end[0];
    }

    std::printf("[distill-mtp] loading native 256-expert MTP block from teacher shards...\n");
    std::fflush(stdout);
    NativeMtp mtp;
    mtp.load(teacher_dir, dev, dt, /*load_routed_experts=*/true);
    std::printf("[distill-mtp] teacher + native MTP ready in %.1fs (H=%d, S=%d, V=%d, eos=%d)\n",
                sec_since(t_start), H, mtp.S, V, eos_id);
    std::fflush(stdout);

    // ── Immediate 20-second parity sanity check on real Qwen4 ChatML ──
    {
        const std::string ptxt = render_chat(
            "You are a helpful, concise AI assistant.",
            "Explain speculative decoding and why rejection sampling preserves the exact target distribution.", false);
        const auto p_ids = tok.encode(ptxt);
        brolm::detail::GenerateOptions go;
        go.max_new_tokens = 80;
        go.stop_on_eos = true;
        go.sampling.temperature = 0.0f;
        const auto gen = brolm::detail::generate(*teacher, p_ids, eos_id, go);
        std::vector<int32_t> seq = p_ids;
        seq.insert(seq.end(), gen.begin(), gen.end());
        const int L = static_cast<int>(seq.size());

        teacher->allocate_cache(L + 8);
        bt::Tensor log_d, h_streams, x_teach;
        teacher->set_capture_hyper_streams(true);
        teacher->reset_cache();
        teacher->forward_last(seq.data(), L, log_d, &h_streams);
        teacher->set_capture_hyper_streams(false);
        teacher->reset_cache();
        teacher->forward_last(seq.data(), L, log_d, &x_teach);

        // Slice top-4096 shortlist for quick check (or full vocab subset)
        std::vector<int32_t> sl_chk;
        std::unordered_set<int32_t> sl_set;
        for (int32_t id : seq) if (sl_set.insert(id).second) sl_chk.push_back(id);
        for (int32_t id = 0; static_cast<int>(sl_chk.size()) < 4096 && id < V; ++id)
            if (sl_set.insert(id).second) sl_chk.push_back(id);
        bt::Tensor w_chk;
        teacher->slice_lm_head(sl_chk.data(), static_cast<int>(sl_chk.size()), bt::Dtype::Q4_K, w_chk);

        bt::Tensor e_cur;
        teacher->lookup_token_embeds(seq.data() + 1, L - 1, dt, e_cur);
        bt::Tensor h_in = flat_view(h_streams, 0, L - 1, mtp.SH);
        bt::Tensor x_tgt = flat_view(x_teach, H, L - 1, H);
        bt::Tensor h_out_256, x_256, h_out_sh, x_sh;
        mtp.forward_seq(h_in, e_cur, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, h_out_256, x_256);
        mtp.forward_seq(h_in, e_cur, false, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, h_out_sh, x_sh);

        const float top1_256 = eval_top1_vs_teacher(x_256, x_tgt, w_chk);
        const float top1_sh = eval_top1_vs_teacher(x_sh, x_tgt, w_chk);
        // Also check step-2 self-fed raw accuracy (feeding h_out_256[0..L-3] with seq[2..L-1])!
        bt::Tensor e2;
        teacher->lookup_token_embeds(seq.data() + 2, L - 2, dt, e2);
        bt::Tensor h_in2 = flat_view(h_out_256, 0, L - 2, mtp.SH);
        bt::Tensor x_tgt2 = flat_view(x_teach, 2 * H, L - 2, H);
        bt::Tensor h_out2, x2_256;
        mtp.forward_seq(h_in2, e2, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, h_out2, x2_256);
        const float top1_256_s2 = eval_top1_vs_teacher(x2_256, x_tgt2, w_chk);

        std::printf("[check-mtp] L=%d | native 256-expert MTP j=0 Top-1=%.1f%%, self-fed j=1 Top-1=%.1f%% | shared-only j=0 Top-1=%.1f%%\n",
                    L, top1_256 * 100.0f, top1_256_s2 * 100.0f, top1_sh * 100.0f);
        std::fflush(stdout);
        if (check_mtp_only) return 0;
        if (top1_256 < 0.50f) {
            throw std::runtime_error("native 256-expert MTP sanity check < 50% — check MTP tensor wiring!");
        }
    }

    // ── Stage 1: Build balanced corpus + global frequency shortlist ──
    const int L = seq_T + 1;
    const auto prompts = on_policy_prompts();
    const int n_val_p = 8, n_train_p = static_cast<int>(prompts.size()) - n_val_p;
    std::vector<std::vector<int32_t>> train_chunks, val_chunks;
    std::vector<int64_t> gfreq(static_cast<std::size_t>(V), 0);
    auto add_freq = [&](const std::vector<int32_t>& ids) {
        for (int32_t id : ids) if (id >= 0 && id < V) gfreq[static_cast<std::size_t>(id)]++;
    };

    std::printf("[distill-mtp] generating %d on-policy Qwen4 completions...\n", static_cast<int>(prompts.size()));
    std::fflush(stdout);
    teacher->set_capture_hyper_streams(false);
    for (int pi = 0; pi < static_cast<int>(prompts.size()); ++pi) {
        const auto& pr = prompts[static_cast<std::size_t>(pi)];
        const auto p_ids = tok.encode(render_chat(pr.sys, pr.user, pr.think));
        brolm::detail::GenerateOptions go;
        go.max_new_tokens = pr.think ? 300 : 240;
        go.stop_on_eos = true;
        go.sampling.temperature = 0.0f;
        const auto gen = brolm::detail::generate(*teacher, p_ids, eos_id, go);
        std::vector<int32_t> full = p_ids;
        full.insert(full.end(), gen.begin(), gen.end());
        full.push_back(eos_id);
        const bool is_val = pi >= n_train_p;
        if (!is_val) add_freq(full);
        if (static_cast<int>(full.size()) >= L) {
            slice_chunks(full, L, is_val ? L : 64, is_val ? val_chunks : train_chunks, is_val ? 1 : 3);
        }
    }
    const int op_tr = static_cast<int>(train_chunks.size()), op_va = static_cast<int>(val_chunks.size());
    std::printf("[distill-mtp] on-policy: %d train chunks, %d val chunks\n", op_tr, op_va);

    auto code_docs = load_local_code_docs(code_dirs, 10 << 20);
    const std::size_t c_split = code_docs.size() * 9 / 10;
    const int c_tr_tgt = (train_chunks_target - op_tr) * 33 / 100;
    const int c_va_tgt = std::max(6, (val_chunks_target - op_va) / 3);
    for (std::size_t i = c_split; i < code_docs.size() && static_cast<int>(val_chunks.size()) < op_va + c_va_tgt; ++i)
        slice_chunks(tok.encode(code_docs[i]), L, L, val_chunks, 2);
    int c_added = 0;
    for (std::size_t i = 0; i < c_split; ++i) {
        const auto ids = tok.encode(code_docs[i]);
        add_freq(ids);
        if (c_added < c_tr_tgt) {
            const auto before = train_chunks.size();
            slice_chunks(ids, L, L, train_chunks, std::min(4, c_tr_tgt - c_added));
            c_added += static_cast<int>(train_chunks.size() - before);
        }
    }

    auto pile_docs = extract_arrow_utf8_spans(pile_path, 64 << 20);
    const std::size_t p_split = pile_docs.size() * 9 / 10;
    for (std::size_t i = p_split; i < pile_docs.size() && static_cast<int>(val_chunks.size()) < val_chunks_target; ++i)
        slice_chunks(tok.encode(pile_docs[i]), L, L, val_chunks, 1);
    for (std::size_t i = 0; i < p_split; ++i) {
        const auto ids = tok.encode(pile_docs[i]);
        add_freq(ids);
        if (static_cast<int>(train_chunks.size()) < train_chunks_target) {
            slice_chunks(ids, L, L, train_chunks, std::min(4, train_chunks_target - static_cast<int>(train_chunks.size())));
        }
    }
    std::printf("[distill-mtp] corpus ready: train=%zu chunks, val=%zu chunks\n", train_chunks.size(), val_chunks.size());

    // Build global frequency shortlist_ids
    std::vector<uint8_t> in_sl(static_cast<std::size_t>(V), 0);
    std::vector<int32_t> shortlist_ids;
    shortlist_ids.reserve(static_cast<std::size_t>(shortlist_size));
    auto seed_tok = [&](int32_t id) {
        if (id >= 0 && id < V && !in_sl[static_cast<std::size_t>(id)] && static_cast<int>(shortlist_ids.size()) < shortlist_size) {
            in_sl[static_cast<std::size_t>(id)] = 1;
            shortlist_ids.push_back(id);
        }
    };
    seed_tok(eos_id);
    for (const char* sp : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
                           "\n", "\n\n", " ", "  ", "    ", "{", "}", "[", "]", ":", ",", "\"", "true", "false", "null"})
        for (int32_t id : tok.encode(sp)) seed_tok(id);
    for (int ch = 32; ch < 127; ++ch)
        for (int32_t id : tok.encode(std::string(1, static_cast<char>(ch)))) seed_tok(id);
    std::vector<int32_t> order(static_cast<std::size_t>(V));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return gfreq[a] > gfreq[b]; });
    for (int32_t id : order) {
        if (static_cast<int>(shortlist_ids.size()) >= shortlist_size) break;
        seed_tok(id);
    }
    int64_t cov_v = 0, tot_v = 0;
    for (const auto& c : val_chunks) for (int32_t id : c) { ++tot_v; if (in_sl[id]) ++cov_v; }
    std::printf("[distill-mtp] global shortlist (%d tokens): val coverage=%.2f%%\n",
                shortlist_size, 100.0 * static_cast<double>(cov_v) / std::max<int64_t>(1, tot_v));

    bt::Tensor w_head_short;
    teacher->slice_lm_head(shortlist_ids.data(), shortlist_size, bt::Dtype::Q4_K, w_head_short);

    // ── Stage 2: Extract (x_mhc, y_routed) + sequences into RAM (compact FP16/BF16!) ──
    const int n_tr = static_cast<int>(train_chunks.size());
    const int n_va = static_cast<int>(val_chunks.size());
    const std::size_t tr_rows = static_cast<std::size_t>(n_tr) * seq_T;
    const std::size_t va_rows = static_cast<std::size_t>(n_va) * seq_T;

    // 153,600 x 2048 x 2 = 629 MB each (fits effortlessly in 128 GiB RAM!)
    std::vector<uint16_t> tr_xmhc(tr_rows * H), tr_yrout(tr_rows * H);
    std::vector<uint16_t> va_xmhc(va_rows * H), va_yrout(va_rows * H);

    // Keep compact sequence cache for Stage-B Step-2+ adapter + exact end-to-end val Top-1!
    const int n_s2_tr = std::min(n_tr, 200);
    std::vector<SeqCacheRec> s2_tr_seqs(static_cast<std::size_t>(n_s2_tr));
    std::vector<SeqCacheRec> va_seqs(static_cast<std::size_t>(n_va));

    // Also collect j=1 self-fed teacher MTP (x_mhc, y_routed) pairs on n_s2_tr chunks for joint Stage-A training!
    const int T2_ext = seq_T - 1;
    std::vector<uint16_t> s2_tr_xmhc(static_cast<std::size_t>(n_s2_tr) * T2_ext * H);
    std::vector<uint16_t> s2_tr_yrout(static_cast<std::size_t>(n_s2_tr) * T2_ext * H);

    teacher->allocate_cache(L + 8);
    auto extract_all = [&](const std::string& name, const std::vector<std::vector<int32_t>>& chunks,
                           std::vector<uint16_t>& dst_x, std::vector<uint16_t>& dst_y,
                           std::vector<SeqCacheRec>& dst_seqs, int max_seqs) {
        const auto t0 = clk::now();
        double top1_256_sum = 0.0, top1_sh_sum = 0.0;
        bt::Tensor logits, h_st, e_cur, xm, yr, h_out, x_256, x_teach, h_bf16, h_sh_out, x_sh;
        bt::Tensor xm2, yr2, h_out2, x_256_2;
        for (int ci = 0; ci < static_cast<int>(chunks.size()); ++ci) {
            teacher->set_capture_hyper_streams(true);
            teacher->reset_cache();
            teacher->forward_last(chunks[static_cast<std::size_t>(ci)].data(), L, logits, &h_st);
            teacher->lookup_token_embeds(chunks[static_cast<std::size_t>(ci)].data() + 1, seq_T, dt, e_cur);

            const bt::Tensor h_in = flat_view(h_st, 0, seq_T, mtp.SH);
            mtp.forward_seq(h_in, e_cur, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, &xm, &yr, h_out, x_256);

            const std::size_t off = static_cast<std::size_t>(ci) * seq_T * H;
            xm.copy_to_host_raw(dst_x.data() + off, static_cast<std::size_t>(seq_T) * H * 2);
            yr.copy_to_host_raw(dst_y.data() + off, static_cast<std::size_t>(seq_T) * H * 2);

            if (ci < max_seqs) {
                SeqCacheRec& sr = dst_seqs[static_cast<std::size_t>(ci)];
                bt::cast(h_st, h_bf16, bt::Dtype::BF16);
                sr.h_bf16.resize(static_cast<std::size_t>(L) * mtp.SH);
                h_bf16.copy_to_host_raw(sr.h_bf16.data(), sr.h_bf16.size() * 2);
                sr.e_f16.resize(static_cast<std::size_t>(seq_T) * H);
                e_cur.copy_to_host_raw(sr.e_f16.data(), sr.e_f16.size() * 2);

                if (name == "train") {
                    const bt::Tensor h_in2 = flat_view(h_out, 0, T2_ext, mtp.SH);
                    const bt::Tensor e2 = flat_view(e_cur, H, T2_ext, H);
                    mtp.forward_seq(h_in2, e2, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, &xm2, &yr2, h_out2, x_256_2);
                    const std::size_t off2 = static_cast<std::size_t>(ci) * T2_ext * H;
                    xm2.copy_to_host_raw(s2_tr_xmhc.data() + off2, static_cast<std::size_t>(T2_ext) * H * 2);
                    yr2.copy_to_host_raw(s2_tr_yrout.data() + off2, static_cast<std::size_t>(T2_ext) * H * 2);
                }

                if (name == "val") {
                    teacher->set_capture_hyper_streams(false);
                    teacher->reset_cache();
                    teacher->forward_last(chunks[static_cast<std::size_t>(ci)].data(), L, logits, &x_teach);
                    const bt::Tensor xt1 = flat_view(x_teach, H, seq_T, H);
                    sr.xt_f16.resize(static_cast<std::size_t>(seq_T) * H);
                    xt1.copy_to_host_raw(sr.xt_f16.data(), sr.xt_f16.size() * 2);
                    top1_256_sum += eval_top1_vs_teacher(x_256, xt1, w_head_short);
                    mtp.forward_seq(h_in, e_cur, false, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, h_sh_out, x_sh);
                    top1_sh_sum += eval_top1_vs_teacher(x_sh, xt1, w_head_short);
                }
            }
            if ((ci + 1) % 64 == 0 || ci + 1 == static_cast<int>(chunks.size())) {
                std::printf("  [extract %s] %d/%zu chunks (%.0f tok/s, %.1fs)\n",
                            name.c_str(), ci + 1, chunks.size(),
                            static_cast<double>((ci + 1) * L) / std::max(0.01, sec_since(t0)), sec_since(t0));
                std::fflush(stdout);
            }
        }
        if (name == "val") {
            std::printf("[distill-mtp] VAL BASELINES (32 chunks, 8192 tok): native 256-expert MTP Top-1=%.2f%% | shared-only Top-1=%.2f%%\n",
                        100.0 * top1_256_sum / n_va, 100.0 * top1_sh_sum / n_va);
            std::fflush(stdout);
        }
    };

    extract_all("val", val_chunks, va_xmhc, va_yrout, va_seqs, n_va);
    extract_all("train", train_chunks, tr_xmhc, tr_yrout, s2_tr_seqs, n_s2_tr);

    // Unload 35B teacher + 256-expert MoE to free 26 GB RAM!
    teacher.reset();
    mtp.free_routed_experts();
    std::printf("[distill-mtp] extraction done in %.1fs; 35B teacher + 256-expert MoE unloaded.\n", sec_since(t_start));
    std::fflush(stdout);

    // ── Stage-A: Distill 256-expert MoE -> compact dense SwiGLU (I_d = distilled_inter) ──
    uint64_t rng = 0x998877665544ULL;
    bt::Tensor w_gu = make_xavier(dev, 2 * distilled_inter, H, rng, 0.5f);
    bt::Tensor w_dn = make_xavier(dev, H, distilled_inter, rng, 0.5f);
    bt::Tensor dw_gu = bt::Tensor::zeros_on(dev, 2 * distilled_inter, H, bt::Dtype::FP32);
    bt::Tensor dw_dn = bt::Tensor::zeros_on(dev, H, distilled_inter, bt::Dtype::FP32);
    bt::Tensor m_gu = bt::Tensor::zeros_on(dev, 2 * distilled_inter, H, bt::Dtype::FP32);
    bt::Tensor v_gu = bt::Tensor::zeros_on(dev, 2 * distilled_inter, H, bt::Dtype::FP32);
    bt::Tensor m_dn = bt::Tensor::zeros_on(dev, H, distilled_inter, bt::Dtype::FP32);
    bt::Tensor v_dn = bt::Tensor::zeros_on(dev, H, distilled_inter, bt::Dtype::FP32);
    bt::Tensor db_2I = bt::Tensor::zeros_on(dev, 2 * distilled_inter, 1, bt::Dtype::FP32);
    bt::Tensor db_H = bt::Tensor::zeros_on(dev, H, 1, bt::Dtype::FP32);

    // Append j=1 self-fed teacher MTP pairs into Stage-A training buffer for joint j=0 + j=1 MoE distillation!
    tr_xmhc.insert(tr_xmhc.end(), s2_tr_xmhc.begin(), s2_tr_xmhc.end());
    tr_yrout.insert(tr_yrout.end(), s2_tr_yrout.begin(), s2_tr_yrout.end());
    s2_tr_xmhc.clear(); s2_tr_xmhc.shrink_to_fit();
    s2_tr_yrout.clear(); s2_tr_yrout.shrink_to_fit();
    const std::size_t tr_rows_all = tr_xmhc.size() / static_cast<std::size_t>(H);

    const int B_mlp = 2048;
    const int n_mlp_batches = static_cast<int>(tr_rows_all / B_mlp);
    const int total_mlp_steps = n_mlp_batches * mlp_epochs;
    std::vector<int> row_perm(tr_rows_all);
    std::iota(row_perm.begin(), row_perm.end(), 0);
    std::vector<float> bx_h(static_cast<std::size_t>(B_mlp) * H), by_h(static_cast<std::size_t>(B_mlp) * H);
    bt::Tensor bx_d = bt::Tensor::empty_on(dev, B_mlp, H, bt::Dtype::FP32);
    bt::Tensor by_d = bt::Tensor::empty_on(dev, B_mlp, H, bt::Dtype::FP32);

    auto eval_stage_a_val = [&]() -> std::pair<float, float> {
        bt::Tensor gu16, dn16;
        bt::cast(w_gu, gu16, dt);
        bt::cast(w_dn, dn16, dt);
        double top1_sum = 0.0, top1_s2_sum = 0.0;
        for (int ci = 0; ci < n_va; ++ci) {
            const SeqCacheRec& sr = va_seqs[static_cast<std::size_t>(ci)];
            bt::Tensor h_bf = bt::Tensor::from_raw_bytes_on(dev, sr.h_bf16.data(), L, mtp.SH, bt::Dtype::BF16, sr.h_bf16.size() * 2);
            bt::Tensor h32;
            bt::cast(h_bf, h32, bt::Dtype::FP32);
            bt::Tensor e1 = bt::Tensor::from_raw_bytes_on(dev, sr.e_f16.data(), seq_T, H, bt::Dtype::FP16, sr.e_f16.size() * 2);
            bt::Tensor xt = bt::Tensor::from_raw_bytes_on(dev, sr.xt_f16.data(), seq_T, H, bt::Dtype::FP16, sr.xt_f16.size() * 2);
            bt::Tensor h_in = flat_view(h32, 0, seq_T, mtp.SH);
            bt::Tensor h_out, x_pred;
            mtp.forward_seq(h_in, e1, false, &gu16, &dn16, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, h_out, x_pred);
            top1_sum += eval_top1_vs_teacher(x_pred, xt, w_head_short);

            // Also evaluate raw self-fed j=1 (before Step-2 adapter)
            bt::Tensor h_in2 = flat_view(h_out, 0, seq_T - 1, mtp.SH);
            bt::Tensor e2 = flat_view(e1, H, seq_T - 1, H);
            bt::Tensor xt2 = flat_view(xt, H, seq_T - 1, H);
            bt::Tensor h_out2, x_pred2;
            mtp.forward_seq(h_in2, e2, false, &gu16, &dn16, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, h_out2, x_pred2);
            top1_s2_sum += eval_top1_vs_teacher(x_pred2, xt2, w_head_short);
        }
        return {static_cast<float>(top1_sum / n_va), static_cast<float>(top1_s2_sum / n_va)};
    };

    std::printf("[distill-mtp] Stage-A: distilling 256-expert MoE -> SwiGLU (I=%d, %d epochs x %d steps)...\n",
                distilled_inter, mlp_epochs, n_mlp_batches);
    std::fflush(stdout);
    int mlp_step = 0;
    float best_va_top1 = -1.0f;
    std::vector<float> best_w_gu, best_w_dn;

    for (int ep = 1; ep <= mlp_epochs; ++ep) {
        const auto tep = clk::now();
        for (std::size_t i = row_perm.size(); i > 1; --i) {
            const std::size_t j = static_cast<std::size_t>(splitmix64(rng) % i);
            std::swap(row_perm[i - 1], row_perm[j]);
        }
        double tr_mse = 0.0;
        for (int bi = 0; bi < n_mlp_batches; ++bi) {
            ++mlp_step;
            const float prog = static_cast<float>(mlp_step) / static_cast<float>(std::max(1, total_mlp_steps));
            const float lr_cur = 1.5e-3f * (mlp_step <= 40 ? static_cast<float>(mlp_step) / 40.0f
                                                            : (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * prog))));
            for (int r = 0; r < B_mlp; ++r) {
                const std::size_t idx = static_cast<std::size_t>(row_perm[static_cast<std::size_t>(bi) * B_mlp + r]);
                const uint16_t* sx = tr_xmhc.data() + idx * H;
                const uint16_t* sy = tr_yrout.data() + idx * H;
                float* dx = bx_h.data() + static_cast<std::size_t>(r) * H;
                float* dy = by_h.data() + static_cast<std::size_t>(r) * H;
                for (int d = 0; d < H; ++d) {
                    dx[d] = bt::fp16_bits_to_fp32(sx[d]);
                    dy[d] = bt::fp16_bits_to_fp32(sy[d]);
                }
            }
            bx_d.copy_from_host_raw(bx_h.data(), bx_h.size() * 4);
            by_d.copy_from_host_raw(by_h.data(), by_h.size() * 4);

            bt::Tensor gu, mid, pred, dpred, dmid, dgu, dx_unused;
            lin_f32(w_gu, bx_d, gu);
            bt::swiglu_forward(gu, mid);
            lin_f32(w_dn, mid, pred);
            tr_mse += bt::mse_vec_forward(pred, by_d);
            bt::mse_vec_backward(pred, by_d, dpred);
            dw_gu.zero();
            dw_dn.zero();
            bt::linear_backward_batched(w_dn, mid, dpred, dmid, dw_dn, db_H);
            bt::swiglu_backward(gu, dmid, dgu);
            bt::linear_backward_batched(w_gu, bx_d, dgu, dx_unused, dw_gu, db_2I);

            bt::scale_inplace(w_gu, 1.0f - lr_cur * 0.01f);
            bt::scale_inplace(w_dn, 1.0f - lr_cur * 0.01f);
            bt::adam_step(w_gu, dw_gu, m_gu, v_gu, lr_cur, 0.9f, 0.95f, 1e-8f, mlp_step);
            bt::adam_step(w_dn, dw_dn, m_dn, v_dn, lr_cur, 0.9f, 0.95f, 1e-8f, mlp_step);
        }
        tr_mse /= std::max(1, n_mlp_batches);

        if (ep == 1 || ep % 4 == 0 || ep == mlp_epochs) {
            const auto [va_t1, va_t2] = eval_stage_a_val();
            const bool saved = va_t1 > best_va_top1;
            if (saved) {
                best_va_top1 = va_t1;
                best_w_gu = download_f32(w_gu);
                best_w_dn = download_f32(w_dn);
            }
            std::printf("  [Stage-A ep %2d/%d | %4.1fs] train_mse=%.5f | val j=0 Top-1=%.2f%%, raw j=1 Top-1=%.2f%%%s\n",
                        ep, mlp_epochs, sec_since(tep), tr_mse, va_t1 * 100.0f, va_t2 * 100.0f,
                        saved ? " [BEST]" : "");
            std::fflush(stdout);
        }
    }
    w_gu = bt::Tensor::from_host_on(dev, best_w_gu.data(), 2 * distilled_inter, H);
    w_dn = bt::Tensor::from_host_on(dev, best_w_dn.data(), H, distilled_inter);
    bt::Tensor d_gu16, d_dn16;
    bt::cast(w_gu, d_gu16, dt);
    bt::cast(w_dn, d_dn16, dt);

    // ── Stage-B: Distill Step-2+ self-feeding 4-stream adapter (rank = step2_rank) ──
    std::vector<float> best_s2_g(static_cast<std::size_t>(mtp.SH), 1.0f);
    std::vector<float> best_s2_wa(static_cast<std::size_t>(step2_rank) * mtp.SH, 0.0f);
    std::vector<float> best_s2_wb(static_cast<std::size_t>(mtp.SH) * step2_rank, 0.0f);
    float best_va_s2 = -1.0f;

    if (step2_rank > 0 && n_s2_tr > 0) {
        std::printf("[distill-mtp] Stage-B: building multi-step (j=1 & j=2) self-feeding 4-stream targets on %d sequences...\n", n_s2_tr);
        std::fflush(stdout);
        const int T2 = seq_T - 1;
        const int T3 = seq_T - 2;
        const std::size_t s2_rows = static_cast<std::size_t>(n_s2_tr) * (T2 + T3);
        std::vector<uint16_t> s2_hin_bf16(s2_rows * mtp.SH);
        std::vector<uint16_t> s2_dhp_f16(s2_rows * mtp.SH);

        std::size_t write_row = 0;
        for (int ci = 0; ci < n_s2_tr; ++ci) {
            const SeqCacheRec& sr = s2_tr_seqs[static_cast<std::size_t>(ci)];
            bt::Tensor h_bf = bt::Tensor::from_raw_bytes_on(dev, sr.h_bf16.data(), L, mtp.SH, bt::Dtype::BF16, sr.h_bf16.size() * 2);
            bt::Tensor h32;
            bt::cast(h_bf, h32, bt::Dtype::FP32);
            bt::Tensor e1 = bt::Tensor::from_raw_bytes_on(dev, sr.e_f16.data(), seq_T, H, bt::Dtype::FP16, sr.e_f16.size() * 2);
            bt::Tensor h_in = flat_view(h32, 0, seq_T, mtp.SH);
            bt::Tensor h_out1, x_unused;
            mtp.forward_seq(h_in, e1, false, &d_gu16, &d_dn16, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, h_out1, x_unused);

            auto compute_hp = [&](const bt::Tensor& hs) {
                bt::Tensor hn, hp;
                bt::hyper_norm(hs, mtp.pre_nh, H, mtp.eps, dt, hn);
                const bt::Tensor hns = bt::Tensor::view(dev, hn.data, hs.rows * mtp.S, H, dt);
                lin(mtp.fc_h, hns, hp);
                hp.rows = hs.rows;
                hp.cols = mtp.SH;
                return hp;
            };
            auto store_pair = [&](const bt::Tensor& h_self, const bt::Tensor& h_teach, int rows) {
                bt::Tensor hp_self = compute_hp(h_self);
                bt::Tensor hp_teach = compute_hp(h_teach);
                bt::axpby_inplace(hp_teach, hp_self, 1.0f, -1.0f);
                bt::Tensor h_self_bf;
                bt::cast(h_self, h_self_bf, bt::Dtype::BF16);
                const std::size_t off = write_row * mtp.SH;
                h_self_bf.copy_to_host_raw(s2_hin_bf16.data() + off, static_cast<std::size_t>(rows) * mtp.SH * 2);
                hp_teach.copy_to_host_raw(s2_dhp_f16.data() + off, static_cast<std::size_t>(rows) * mtp.SH * 2);
                write_row += static_cast<std::size_t>(rows);
            };

            // j=1 target: h_out1[0..T2-1] -> h32[1..T2]
            bt::Tensor h_self1 = flat_view(h_out1, 0, T2, mtp.SH);
            store_pair(h_self1, flat_view(h32, mtp.SH, T2, mtp.SH), T2);

            // j=2 target: run second self-fed step h_out2 from h_out1 -> h32[2..T3+1]
            bt::Tensor h_out2, x2_unused;
            mtp.forward_seq(h_self1, flat_view(e1, H, T2, H), false, &d_gu16, &d_dn16, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, h_out2, x2_unused);
            store_pair(flat_view(h_out2, 0, T3, mtp.SH), flat_view(h32, 2 * mtp.SH, T3, mtp.SH), T3);
        }

        bt::Tensor s2_g = bt::Tensor::from_host_on(dev, best_s2_g.data(), mtp.SH, 1);
        bt::Tensor s2_wa = make_xavier(dev, step2_rank, mtp.SH, rng, 0.5f);
        bt::Tensor s2_wb = bt::Tensor::zeros_on(dev, mtp.SH, step2_rank, bt::Dtype::FP32);
        bt::Tensor dg = bt::Tensor::zeros_on(dev, mtp.SH, 1, bt::Dtype::FP32);
        bt::Tensor dwa = bt::Tensor::zeros_on(dev, step2_rank, mtp.SH, bt::Dtype::FP32);
        bt::Tensor dwb = bt::Tensor::zeros_on(dev, mtp.SH, step2_rank, bt::Dtype::FP32);
        bt::Tensor mg = bt::Tensor::zeros_on(dev, mtp.SH, 1, bt::Dtype::FP32), vg = bt::Tensor::zeros_on(dev, mtp.SH, 1, bt::Dtype::FP32);
        bt::Tensor mwa = bt::Tensor::zeros_on(dev, step2_rank, mtp.SH, bt::Dtype::FP32), vwa = bt::Tensor::zeros_on(dev, step2_rank, mtp.SH, bt::Dtype::FP32);
        bt::Tensor mwb = bt::Tensor::zeros_on(dev, mtp.SH, step2_rank, bt::Dtype::FP32), vwb = bt::Tensor::zeros_on(dev, mtp.SH, step2_rank, bt::Dtype::FP32);
        bt::Tensor db_r = bt::Tensor::zeros_on(dev, step2_rank, 1, bt::Dtype::FP32);
        bt::Tensor db_sh = bt::Tensor::zeros_on(dev, mtp.SH, 1, bt::Dtype::FP32);

        const int B_s2 = 512;
        const int n_s2_b = static_cast<int>(s2_rows / B_s2);
        const int tot_s2 = n_s2_b * s2_epochs;
        std::vector<int> s2_perm(s2_rows);
        std::iota(s2_perm.begin(), s2_perm.end(), 0);
        std::vector<float> hx_h(static_cast<std::size_t>(B_s2) * mtp.SH), hy_h(static_cast<std::size_t>(B_s2) * mtp.SH);
        bt::Tensor hx_d = bt::Tensor::empty_on(dev, B_s2, mtp.SH, bt::Dtype::FP32);
        bt::Tensor hy_d = bt::Tensor::empty_on(dev, B_s2, mtp.SH, bt::Dtype::FP32);

        auto eval_s2_val = [&]() -> float {
            bt::Tensor wa16, wb16;
            bt::cast(s2_wa, wa16, dt);
            bt::cast(s2_wb, wb16, dt);
            double s2_sum = 0.0;
            for (int ci = 0; ci < n_va; ++ci) {
                const SeqCacheRec& sr = va_seqs[static_cast<std::size_t>(ci)];
                bt::Tensor h_bf = bt::Tensor::from_raw_bytes_on(dev, sr.h_bf16.data(), L, mtp.SH, bt::Dtype::BF16, sr.h_bf16.size() * 2);
                bt::Tensor h32;
                bt::cast(h_bf, h32, bt::Dtype::FP32);
                bt::Tensor e1 = bt::Tensor::from_raw_bytes_on(dev, sr.e_f16.data(), seq_T, H, bt::Dtype::FP16, sr.e_f16.size() * 2);
                bt::Tensor xt = bt::Tensor::from_raw_bytes_on(dev, sr.xt_f16.data(), seq_T, H, bt::Dtype::FP16, sr.xt_f16.size() * 2);
                bt::Tensor h_in = flat_view(h32, 0, seq_T, mtp.SH);
                bt::Tensor h_out1, x1;
                mtp.forward_seq(h_in, e1, false, &d_gu16, &d_dn16, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, h_out1, x1);
                bt::Tensor h_in2 = flat_view(h_out1, 0, seq_T - 1, mtp.SH);
                bt::Tensor e2 = flat_view(e1, H, seq_T - 1, H);
                bt::Tensor xt2 = flat_view(xt, H, seq_T - 1, H);
                bt::Tensor h_out2, x2;
                mtp.forward_seq(h_in2, e2, false, &d_gu16, &d_dn16, &s2_g, &wa16, &wb16,
                                nullptr, nullptr, nullptr, h_out2, x2);
                s2_sum += eval_top1_vs_teacher(x2, xt2, w_head_short);
            }
            return static_cast<float>(s2_sum / n_va);
        };

        best_va_s2 = eval_s2_val();
        std::printf("  [Stage-B init] val self-fed j=1 Top-1=%.2f%%\n", best_va_s2 * 100.0f);
        int s2_step = 0;
        for (int ep = 1; ep <= s2_epochs; ++ep) {
            const auto tep = clk::now();
            for (std::size_t i = s2_perm.size(); i > 1; --i) {
                const std::size_t j = static_cast<std::size_t>(splitmix64(rng) % i);
                std::swap(s2_perm[i - 1], s2_perm[j]);
            }
            double mse_sum = 0.0;
            for (int bi = 0; bi < n_s2_b; ++bi) {
                ++s2_step;
                const float prog = static_cast<float>(s2_step) / static_cast<float>(std::max(1, tot_s2));
                const float lr_cur = 8e-4f * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
                for (int r = 0; r < B_s2; ++r) {
                    const std::size_t idx = static_cast<std::size_t>(s2_perm[static_cast<std::size_t>(bi) * B_s2 + r]);
                    const uint16_t* sx = s2_hin_bf16.data() + idx * mtp.SH;
                    const uint16_t* sy = s2_dhp_f16.data() + idx * mtp.SH;
                    float* dx = hx_h.data() + static_cast<std::size_t>(r) * mtp.SH;
                    float* dy = hy_h.data() + static_cast<std::size_t>(r) * mtp.SH;
                    for (int d = 0; d < mtp.SH; ++d) {
                        dx[d] = bt::bf16_bits_to_fp32(sx[d]);
                        dy[d] = bt::fp16_bits_to_fp32(sy[d]);
                    }
                }
                hx_d.copy_from_host_raw(hx_h.data(), hx_h.size() * 4);
                hy_d.copy_from_host_raw(hy_h.data(), hy_h.size() * 4);

                bt::Tensor xn, a_pre, a_act, pred, dpred, da_act, da_pre, dxn, dx_un;
                bt::rms_norm_forward(hx_d, s2_g, mtp.eps, xn);
                lin_f32(s2_wa, xn, a_pre);
                bt::silu_forward(a_pre, a_act);
                lin_f32(s2_wb, a_act, pred);
                mse_sum += bt::mse_vec_forward(pred, hy_d);
                bt::mse_vec_backward(pred, hy_d, dpred);
                dg.zero(); dwa.zero(); dwb.zero();
                bt::linear_backward_batched(s2_wb, a_act, dpred, da_act, dwb, db_sh);
                bt::silu_backward(a_pre, da_act, da_pre);
                bt::linear_backward_batched(s2_wa, xn, da_pre, dxn, dwa, db_r);
                bt::rms_norm_backward(hx_d, s2_g, dxn, mtp.eps, dx_un, dg);

                bt::scale_inplace(s2_wa, 1.0f - lr_cur * 0.01f);
                bt::scale_inplace(s2_wb, 1.0f - lr_cur * 0.01f);
                bt::adam_step(s2_g, dg, mg, vg, lr_cur, 0.9f, 0.95f, 1e-8f, s2_step);
                bt::adam_step(s2_wa, dwa, mwa, vwa, lr_cur, 0.9f, 0.95f, 1e-8f, s2_step);
                bt::adam_step(s2_wb, dwb, mwb, vwb, lr_cur, 0.9f, 0.95f, 1e-8f, s2_step);
            }
            if (ep == 1 || ep % 3 == 0 || ep == s2_epochs) {
                const float va_s2 = eval_s2_val();
                const bool saved = va_s2 > best_va_s2;
                if (saved) {
                    best_va_s2 = va_s2;
                    best_s2_g = download_f32(s2_g);
                    best_s2_wa = download_f32(s2_wa);
                    best_s2_wb = download_f32(s2_wb);
                }
                std::printf("  [Stage-B ep %2d/%d | %4.1fs] train_mse=%.5f | val self-fed j=1 Top-1=%.2f%%%s\n",
                            ep, s2_epochs, sec_since(tep), mse_sum / std::max(1, n_s2_b), va_s2 * 100.0f,
                            saved ? " [BEST]" : "");
                std::fflush(stdout);
            }
        }
    }

    // ── Spike 2A: Calibrate shortlist logit_scale for T=0.7 Leviathan-Chen acceptance ──
    const float best_logit_scale = calibrate_logit_scale(
        mtp, va_seqs, seq_T, H, shortlist_size, d_gu16, d_dn16, w_head_short, dev);

    // ── Spike 2B: Head-to-head probe (Self-Fed MTP vs Unconditioned Parallel Block Heads) ──
    if (run_probe_2b && step2_rank > 0) {
        bt::Tensor bg = bt::Tensor::from_host_on(dev, best_s2_g.data(), mtp.SH, 1);
        bt::Tensor bwa32 = bt::Tensor::from_host_on(dev, best_s2_wa.data(), step2_rank, mtp.SH);
        bt::Tensor bwb32 = bt::Tensor::from_host_on(dev, best_s2_wb.data(), mtp.SH, step2_rank);
        bt::Tensor bwa16, bwb16;
        bt::cast(bwa32, bwa16, dt);
        bt::cast(bwb32, bwb16, dt);
        run_parallel_lookahead_probe(mtp, s2_tr_seqs, va_seqs, seq_T, H, d_gu16, d_dn16,
                                     bg, bwa16, bwb16, w_head_short, dev, dt, rng);
    }

    // ── Export standalone `brolm_qwen4_mtp_draft` checkpoint ──
    const fs::path out_p(out_dir);
    fs::create_directories(out_p);
    brolm::hf::DraftConfig dc;
    dc.model_type = "brolm_qwen4_mtp_draft";
    dc.teacher_hidden = H;
    dc.hidden = H;
    dc.intermediate = distilled_inter;
    dc.layers = 1;
    dc.heads = mtp.n_q;
    dc.head_dim = mtp.hd;
    dc.ple_buckets = 0;
    dc.shortlist_size = shortlist_size;
    dc.vocab_size = V;
    dc.eos_token_id = eos_id;
    dc.rope_theta = mtp.theta;
    dc.rms_norm_eps = mtp.eps;
    dc.num_streams = mtp.S;
    dc.hc_lowrank = mtp.R;
    dc.n_q = mtp.n_q;
    dc.n_kv = mtp.n_kv;
    dc.rotary_dim = mtp.rot;
    dc.shared_inter = mtp.inter;
    dc.distilled_inter = distilled_inter;
    dc.step2_rank = step2_rank;
    dc.logit_scale = best_logit_scale;
    {
        std::ofstream f(out_p / "config.json");
        f << dc.to_json();
    }

    std::vector<std::vector<uint16_t>> f16_store;
    std::vector<st::WriteEntry> entries;
    f16_store.reserve(32);
    auto add_f32 = [&](const std::string& name, const std::vector<float>& v) {
        entries.push_back({name, st::Dtype::F32, {static_cast<int64_t>(v.size())}, v.data(), v.size() * 4});
    };
    auto add_f16 = [&](const std::string& name, const std::vector<float>& v, int r, int c) {
        f16_store.push_back(to_f16_vec(v));
        entries.push_back({name, st::Dtype::F16, {r, c}, f16_store.back().data(), f16_store.back().size() * 2});
    };
    auto add_hc = [&](const std::string& pre, const HcHost& hc, bool has_inj) {
        add_f32(pre + "gamma", hc.gamma);
        add_f16(pre + "down.weight", hc.down, mtp.R, mtp.SH);
        add_f16(pre + "up.weight", hc.up, mtp.SH, mtp.R);
        if (has_inj) add_f16(pre + "inject.weight", hc.inject, mtp.S, mtp.SH);
    };

    entries.push_back({"shortlist_ids", st::Dtype::I32, {static_cast<int64_t>(shortlist_ids.size())},
                       shortlist_ids.data(), shortlist_ids.size() * 4});
    add_f32("pre_fc_norm_hidden", mtp.h_pre_nh);
    add_f32("pre_fc_norm_embedding", mtp.h_pre_ne);
    add_f16("fc_hidden.weight", mtp.h_fc_h, H, H);
    add_f16("fc_embedding.weight", mtp.h_fc_e, H, H);
    add_hc("ahc.", mtp.ahc, true);
    add_hc("mhc.", mtp.mhc, true);
    add_hc("mixer.", mtp.mixer, false);
    add_f16("qgkv.weight", mtp.h_qgkv, 2 * mtp.n_q * mtp.hd + 2 * mtp.n_kv * mtp.hd, H);
    add_f16("o.weight", mtp.h_o, H, mtp.n_q * mtp.hd);
    add_f32("q_norm", mtp.h_qn);
    add_f32("k_norm", mtp.h_kn);
    add_f16("shared_gate.weight", mtp.h_sg, 1, H);
    add_f16("shared_gate_up.weight", mtp.h_sgu, 2 * mtp.inter, H);
    add_f16("shared_down.weight", mtp.h_sdown, H, mtp.inter);
    add_f16("distilled_gate_up.weight", best_w_gu, 2 * distilled_inter, H);
    add_f16("distilled_down.weight", best_w_dn, H, distilled_inter);
    if (step2_rank > 0) {
        add_f32("step2_norm_g", best_s2_g);
        add_f16("step2_wa.weight", best_s2_wa, step2_rank, mtp.SH);
        add_f16("step2_wb.weight", best_s2_wb, mtp.SH, step2_rank);
    }

    st::write_file((out_p / "model.safetensors").string(), entries);
    std::printf("[distill-mtp] DONE in %.1fs. Best held-out val j=0 Top-1=%.2f%%, j=1 Top-1=%.2f%% -> %s\n",
                sec_since(t_start), best_va_top1 * 100.0f, best_va_s2 * 100.0f, out_dir.c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brolm_distill_draft: %s\n", e.what());
        return 1;
    }
}
