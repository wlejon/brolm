// brolm_adapt_draft — Spike 5: Fast (< 20s) In-Process GPU Domain Adaptation
// of the 66 MB Qwen4-MTP micro-drafter onto `bro` runtime / `.bk` / manifest traces.
//
// Adapts the 12.6M-param dense SwiGLU expert (`distilled_gate_up.weight`,
// `distilled_down.weight`) with decoupled L2-anchored AdamW toward base weights W0,
// plus lossless domain-token tail insertion into `shortlist_ids`, then verifies
// before/after lossless K=4 speculative decoding on strictly held-out `bro` prompts
// and general prompts (catastrophic-forgetting check).

#include "distill_draft_mtp.h"

#include <unordered_map>

using namespace distill_mtp;

namespace {

struct EvalSummary {
    int64_t tokens = 0;
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t steps = 0;
    double wall_s = 0.0;
    std::vector<std::vector<int32_t>> outputs;

    double accept_pct() const { return drafted > 0 ? 100.0 * static_cast<double>(accepted) / drafted : 0.0; }
    double avg_tok() const { return steps > 0 ? static_cast<double>(accepted + steps) / steps : 0.0; }
    double tok_s() const { return wall_s > 0.0 ? static_cast<double>(tokens) / wall_s : 0.0; }
};

std::vector<PromptItem> bro_adapt_prompts() {
    const std::string sb = "You are a concise expert on the bro C++20/Vulkan/JS runtime.";
    const std::string sj = "Respond ONLY with valid compact JSON.";
    return {
        {sb, "Show JavaScript code loading Qwen4 via bro.lm.loadHf with q4Trunk, draftPath, draftStep, and draftStopMargin.", false},
        {sb, "Show JavaScript code using bro.lm.loadReflex with Grammar.jsonSchema for sub-millisecond action routing.", false},
        {sb, "Write a short .bk brokernel GPU compute kernel that computes elementwise SiLU activation on an FP32 buffer.", false},
        {sj, "Return a bro.json app manifest with id, name, entry, window width/height, permissions array, and packs array.", false},
        {sb, "Write a C++20 HostClass and ObjectBuilder binding snippet in src/bronze_host/ exposing a native counter object.", false},
        {sb, "Explain how bro's VulkanQueue timeline tickets and VulkanFrames defer() replace vkDeviceWaitIdle.", false},
        {sb, "Write a bro-headless test script using screenshot(), advanceTime(ms), flush(), and assert() to test a DOM button.", false},
        {sb, "Show JavaScript using bro.lm.generate async handle with onToken, onDone, cancel(), and wait().", false},
        {sb, "Explain how bro.kernel compiles .bk shaders through brass MIR to SPIR-V on the shared VulkanContext.", false},
        {sb, "Summarize bro's DOM/layout pipeline from gumbo parsing and htmlayout::css::Cascade to DrawTraversal and DeviceScale.", false},
        {sb, "Explain how brolm::hf::Model speculative decoding uses spec_accept_margin and draft_stop_margin.", false},
        {sb, "Explain bro's three-layer settings hierarchy (engine < app < user) in bro_settings.json and BRO_PACKS lazy loading.", false},
    };
}

std::vector<PromptItem> bro_eval_prompts() {
    const std::string sb = "You are a concise expert on the bro C++20/Vulkan/JS runtime.";
    return {
        {sb, "Write a bro JavaScript router that runs bro.lm.loadReflex first and escalates hard queries to bro.lm.loadHf with q4Trunk: true and draftStopMargin: 2.0.", false},
        {sb, "Write a bro.json manifest and matching bro-headless verification script for a shader-profiler app requiring files permission and the lm pack.", false},
        {sb, "Explain how bro shares a single VulkanContext across Skia Ganesh-Vulkan, WebGL2, 3D scene, and VulkanPresenter without blocking the queue.", false},
        {sb, "Write a C++20 bronze::embed binding in src/bronze_host/ using HostClass, ObjectBuilder, and engine.addShutdownHook for a GPU buffer handle.", false},
        {sb, "Write a .bk brokernel compute shader and bro.kernel JS dispatch snippet for a fused residual-add + RMSNorm pass.", false},
        {sb, "Explain bro's modular capability pack design: BRO_PACKS, BRO_SHARED_PACKS, libbro_ext_<pack>.so, and host_extensions.cpp.", false},
        {sb, "Write a bro.lm streaming JSON tool-caller using Grammar.jsonSchema, model.generateStream, and draftMargin: 0.5.", false},
        {sb, "Explain how Engine::flushLayoutForRead, SkiaRenderer::setDeviceScale, and RasterRenderer (--no-gpu) work together in bro.", false},
    };
}

std::vector<PromptItem> general_eval_prompts() {
    const std::string sd = "You are a helpful, concise AI assistant.";
    const std::string sc = "You are an expert C++20 systems engineer.";
    const std::string sj = "Respond ONLY with valid compact JSON.";
    const std::string sm = "Solve step by step concisely and state the final numeric answer clearly.";
    return {
        {sc, "Write a concise C++20 binary search tree insert and inorder traversal function using std::unique_ptr.", false},
        {sm, "Solve 2x^2 - 7x + 3 = 0 and compute the sum and product of its roots.", false},
        {sd, "Compare copy-on-write B-trees and write-ahead logging for crash recovery in storage engines.", false},
        {sj, "Return a compact JSON weather forecast object with city, tempC, humidity, and a 3-element hourly array.", false},
    };
}

EvalSummary eval_suite(brolm::hf::Model& model, const brolm::qwen::Tokenizer& tok, int eos_id,
                       const std::vector<PromptItem>& items, int max_new, int draft_k) {
    EvalSummary sum;
    brolm::detail::GenerateOptions go;
    go.max_new_tokens = max_new;
    go.stop_on_eos = true;
    go.sampling.temperature = 0.0f;
    model.set_draft_k(draft_k);
    go.draft_stop_margin = 0.0f;
    go.spec_accept_margin = 0.0f;

    const auto t0 = clk::now();
    for (const auto& item : items) {
        const auto p_ids = tok.encode(render_chat(item.sys, item.user, item.think));
        const auto gen = brolm::detail::generate(model, p_ids, eos_id, go);
        const auto st = model.last_spec_stats();
        sum.tokens += static_cast<int64_t>(gen.size());
        sum.drafted += st.drafted;
        sum.accepted += st.accepted;
        sum.steps += st.verify_steps;
        sum.outputs.push_back(gen);
    }
    bt::sync_all();
    sum.wall_s = sec_since(t0);
    return sum;
}

std::vector<float> view_to_f32(const st::TensorView& v) {
    const int64_t n = v.numel();
    std::vector<float> out(static_cast<std::size_t>(n));
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(out.data(), v.data, static_cast<std::size_t>(n) * 4);
    } else if (v.dtype == st::Dtype::F16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = bt::fp16_bits_to_fp32(s[i]);
    } else if (v.dtype == st::Dtype::BF16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = bt::bf16_bits_to_fp32(s[i]);
    } else {
        throw std::runtime_error("unsupported weight dtype for " + v.name);
    }
    return out;
}

int run(int argc, char** argv) {
    std::string teacher_dir = "/home/j/projects/brolm/weights/Qwen4-35B-A3B";
    std::string base_draft_dir = "/home/j/projects/brolm/weights/Qwen4-35B-A3B-draft";
    std::string out_dir = "/home/j/projects/brolm/weights/Qwen4-35B-A3B-draft-bro";
    int steps = 180;
    int batch_size = 512;
    int adapt_gen_tokens = 96;
    int eval_tokens = 128;
    float lr = 3e-4f;
    float lambda_anchor = 0.05f;
    int max_shortlist_swap = 512;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--teacher") teacher_dir = next();
        else if (a == "--base-draft") base_draft_dir = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--batch") batch_size = std::stoi(next());
        else if (a == "--adapt-tokens") adapt_gen_tokens = std::stoi(next());
        else if (a == "--eval-tokens") eval_tokens = std::stoi(next());
        else if (a == "--lr") lr = std::stof(next());
        else if (a == "--lambda") lambda_anchor = std::stof(next());
        else if (a == "--max-swap") max_shortlist_swap = std::stoi(next());
        else throw std::runtime_error("unknown option " + a);
    }

    bt::init();
    const auto t0_all = clk::now();
    std::string tok_path = (fs::path(teacher_dir) / "tokenizer.json").string();
    if (!fs::exists(tok_path)) tok_path = (fs::path(teacher_dir) / "tokenizer-compat" / "tokenizer.json").string();
    auto tok = brolm::qwen::Tokenizer::from_tokenizer_json(tok_path);

    int eos_id = 248046;
    if (auto im_end = tok.encode("<|im_end|>"); im_end.size() == 1) eos_id = im_end[0];

    brolm::hf::LoadOptions lopts;
    lopts.q4_trunk = true;
    lopts.draft_path = base_draft_dir;
    lopts.draft_k = 4;
    auto teacher = brolm::hf::Model::load(teacher_dir, lopts);
    const bt::Device dev = teacher->device();
    const bt::Dtype dt = teacher->compute_dtype();
    const int H = teacher->arch().hidden;

    NativeMtp mtp;
    mtp.load(teacher_dir, dev, dt, /*load_routed_experts=*/true);
    std::printf("[adapt-draft] loaded Qwen4-35B-A3B (q4_trunk) + base drafter + NativeMtp in %.1fs\n", sec_since(t0_all));
    std::fflush(stdout);

    const auto adapt_items = bro_adapt_prompts();
    const auto bro_val = bro_eval_prompts();
    const auto gen_val = general_eval_prompts();

    // ── Warmup 1 short decode so Phase 1 & Phase 3 are both warm (no cold pipeline bias) ──
    {
        brolm::detail::GenerateOptions wg;
        wg.max_new_tokens = 16;
        wg.stop_on_eos = false;
        wg.sampling.temperature = 0.0f;
        teacher->set_draft_k(4);
        const auto wp = tok.encode(render_chat(bro_val[0].sys, bro_val[0].user, false));
        (void)brolm::detail::generate(*teacher, wp, eos_id, wg);
        bt::sync_all();
    }

    // ── Phase 1: Before-Adaptation Baseline (Lossless K=4) ──
    std::printf("[adapt-draft] Phase 1: evaluating base drafter (lossless K=4, T=0)...\n");
    std::fflush(stdout);
    const EvalSummary before_bro = eval_suite(*teacher, tok, eos_id, bro_val, eval_tokens, 4);
    const EvalSummary before_gen = eval_suite(*teacher, tok, eos_id, gen_val, eval_tokens, 4);
    std::printf("  [BEFORE bro held-out (8)]  accept=%.2f%% (%lld/%lld) | avg_tok=%.2f | %.2f tok/s (%lld tok in %.2fs)\n",
                before_bro.accept_pct(), static_cast<long long>(before_bro.accepted),
                static_cast<long long>(before_bro.drafted), before_bro.avg_tok(), before_bro.tok_s(),
                static_cast<long long>(before_bro.tokens), before_bro.wall_s);
    std::printf("  [BEFORE general     (4)]  accept=%.2f%% (%lld/%lld) | avg_tok=%.2f | %.2f tok/s (%lld tok in %.2fs)\n",
                before_gen.accept_pct(), static_cast<long long>(before_gen.accepted),
                static_cast<long long>(before_gen.drafted), before_gen.avg_tok(), before_gen.tok_s(),
                static_cast<long long>(before_gen.tokens), before_gen.wall_s);
    std::fflush(stdout);

    // ── Phase 2: Fast In-Process Domain Adaptation ──
    const auto t_adapt0 = clk::now();
    std::vector<std::vector<int32_t>> domain_seqs;
    domain_seqs.reserve(adapt_items.size() + 6);
    {
        brolm::detail::GenerateOptions go;
        go.max_new_tokens = adapt_gen_tokens;
        go.stop_on_eos = true;
        go.sampling.temperature = 0.0f;
        teacher->set_draft_k(4);
        for (const auto& item : adapt_items) {
            auto seq = tok.encode(render_chat(item.sys, item.user, item.think));
            const auto gen = brolm::detail::generate(*teacher, seq, eos_id, go);
            seq.insert(seq.end(), gen.begin(), gen.end());
            if (seq.size() > 384) seq.resize(384);
            if (seq.size() >= 16) domain_seqs.push_back(std::move(seq));
        }
    }
    const double trace_gen_s = sec_since(t_adapt0);

    // Also mix in 6 authentic bro doc/header slices (<= 256 tokens each) for authentic bro token coverage
    const std::vector<std::string> doc_files = {
        "/home/j/projects/bro/AGENTS.md",
        "/home/j/projects/bro/docs/lm-api.js",
        "/home/j/projects/bro/docs/apps.md",
        "/home/j/projects/brolm/include/brolm/hf.h",
        "/home/j/projects/brolm/include/brolm/hf_reflex.h",
        "/home/j/projects/brolm/src/api/native_lm_reflex.cpp",
    };
    for (const auto& p : doc_files) {
        std::ifstream f(p);
        if (!f) continue;
        std::ostringstream ss;
        ss << f.rdbuf();
        auto ids = tok.encode(ss.str());
        if (ids.size() > 256) ids.resize(256);
        if (ids.size() >= 32) domain_seqs.push_back(std::move(ids));
    }

    // Load base drafter safetensors weights (`distilled_gate_up`, `distilled_down`, `shortlist_ids`)
    const auto t_ext0 = clk::now();
    st::File base_sf = st::File::open((fs::path(base_draft_dir) / "model.safetensors").string());
    const auto w_gu0_h = view_to_f32(base_sf.get("distilled_gate_up.weight"));
    const auto w_dn0_h = view_to_f32(base_sf.get("distilled_down.weight"));
    const int distilled_inter = static_cast<int>(base_sf.get("distilled_down.weight").shape[1]);

    bt::Tensor w_gu = bt::Tensor::from_host_on(dev, w_gu0_h.data(), 2 * distilled_inter, H);
    bt::Tensor w_dn = bt::Tensor::from_host_on(dev, w_dn0_h.data(), H, distilled_inter);
    const bt::Tensor w_gu0 = w_gu.clone();
    const bt::Tensor w_dn0 = w_dn.clone();
    bt::Tensor gu_init16, dn_init16;
    bt::cast(w_gu, gu_init16, dt);
    bt::cast(w_dn, dn_init16, dt);

    // Extract joint j=0 and self-fed j=1 (x_mhc, y_routed) pairs on GPU
    std::vector<float> all_x, all_y;
    std::unordered_map<int32_t, int> domain_tok_freq;
    teacher->allocate_cache(400);
    for (const auto& seq : domain_seqs) {
        for (int32_t id : seq) domain_tok_freq[id]++;
        const int L = static_cast<int>(seq.size());
        const int T = L - 1;
        bt::Tensor log_d, h_streams, e_cur;
        teacher->set_capture_hyper_streams(true);
        teacher->reset_cache();
        teacher->forward_last(seq.data(), L, log_d, &h_streams);
        teacher->set_capture_hyper_streams(false);
        teacher->lookup_token_embeds(seq.data() + 1, T, dt, e_cur);

        bt::Tensor h_in = flat_view(h_streams, 0, T, mtp.SH);
        bt::Tensor xm0, yr0, h_out0, xf0;
        mtp.forward_seq(h_in, e_cur, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, &xm0, &yr0, h_out0, xf0);

        auto append_pair = [&](const bt::Tensor& xm, const bt::Tensor& yr) {
            bt::Tensor xm32, yr32;
            bt::cast(xm, xm32, bt::Dtype::FP32);
            bt::cast(yr, yr32, bt::Dtype::FP32);
            const auto hx = download_f32(xm32);
            const auto hy = download_f32(yr32);
            all_x.insert(all_x.end(), hx.begin(), hx.end());
            all_y.insert(all_y.end(), hy.begin(), hy.end());
        };
        append_pair(xm0, yr0);

        // Self-fed j=1 roll using base distilled SwiGLU -> native 256-expert target on j=1
        if (T >= 4) {
            bt::Tensor h_s1, xf_s1;
            mtp.forward_seq(h_in, e_cur, false, &gu_init16, &dn_init16, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, h_s1, xf_s1);
            bt::Tensor h_in1 = flat_view(h_s1, 0, T - 1, mtp.SH);
            bt::Tensor e1 = flat_view(e_cur, H, T - 1, H);
            bt::Tensor xm1, yr1, h_out1, xf1;
            mtp.forward_seq(h_in1, e1, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, &xm1, &yr1, h_out1, xf1);
            append_pair(xm1, yr1);
        }
    }
    const int N_rows = static_cast<int>(all_x.size() / static_cast<std::size_t>(H));
    const double extract_s = sec_since(t_ext0);

    // Optional lossless shortlist tail refresh: insert missing high-freq bro tokens into tail slots
    const st::TensorView& slv = base_sf.get("shortlist_ids");
    std::vector<int32_t> shortlist(static_cast<std::size_t>(slv.numel()));
    std::memcpy(shortlist.data(), slv.data, shortlist.size() * sizeof(int32_t));
    std::unordered_set<int32_t> sl_set(shortlist.begin(), shortlist.end());
    std::vector<std::pair<int, int32_t>> missing;
    for (const auto& [tid, cnt] : domain_tok_freq) {
        if (cnt >= 2 && !sl_set.count(tid)) missing.push_back({cnt, tid});
    }
    std::sort(missing.begin(), missing.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    int swapped = 0;
    int tail = static_cast<int>(shortlist.size()) - 1;
    for (const auto& [cnt, tid] : missing) {
        if (swapped >= max_shortlist_swap) break;
        while (tail > 4096 && domain_tok_freq.count(shortlist[static_cast<std::size_t>(tail)])) --tail;
        if (tail <= 4096) break;
        shortlist[static_cast<std::size_t>(tail--)] = tid;
        ++swapped;
    }

    // ── GPU L2-Anchored AdamW Adaptation on (all_x, all_y) ──
    const auto t_opt0 = clk::now();
    bt::Tensor dw_gu = bt::Tensor::zeros_on(dev, 2 * distilled_inter, H, bt::Dtype::FP32);
    bt::Tensor dw_dn = bt::Tensor::zeros_on(dev, H, distilled_inter, bt::Dtype::FP32);
    bt::Tensor m_gu = bt::Tensor::zeros_on(dev, 2 * distilled_inter, H, bt::Dtype::FP32);
    bt::Tensor v_gu = bt::Tensor::zeros_on(dev, 2 * distilled_inter, H, bt::Dtype::FP32);
    bt::Tensor m_dn = bt::Tensor::zeros_on(dev, H, distilled_inter, bt::Dtype::FP32);
    bt::Tensor v_dn = bt::Tensor::zeros_on(dev, H, distilled_inter, bt::Dtype::FP32);
    bt::Tensor db_2I = bt::Tensor::zeros_on(dev, 2 * distilled_inter, 1, bt::Dtype::FP32);
    bt::Tensor db_H = bt::Tensor::zeros_on(dev, H, 1, bt::Dtype::FP32);

    const int B = std::min(batch_size, N_rows);
    std::vector<float> bx_h(static_cast<std::size_t>(B) * H), by_h(static_cast<std::size_t>(B) * H);
    bt::Tensor bx_d = bt::Tensor::empty_on(dev, B, H, bt::Dtype::FP32);
    bt::Tensor by_d = bt::Tensor::empty_on(dev, B, H, bt::Dtype::FP32);

    uint64_t rng = 0x51a7e5beefULL;
    float mse_first = 0.0f, mse_last = 0.0f;
    for (int st_i = 1; st_i <= steps; ++st_i) {
        const float prog = static_cast<float>(st_i - 1) / static_cast<float>(std::max(1, steps - 1));
        const float lr_cur = lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
        for (int r = 0; r < B; ++r) {
            const std::size_t idx = static_cast<std::size_t>(splitmix64(rng) % static_cast<uint64_t>(N_rows));
            std::memcpy(bx_h.data() + static_cast<std::size_t>(r) * H, all_x.data() + idx * H, static_cast<std::size_t>(H) * 4);
            std::memcpy(by_h.data() + static_cast<std::size_t>(r) * H, all_y.data() + idx * H, static_cast<std::size_t>(H) * 4);
        }
        bx_d.copy_from_host_raw(bx_h.data(), bx_h.size() * 4);
        by_d.copy_from_host_raw(by_h.data(), by_h.size() * 4);

        bt::Tensor gu, mid, pred, dpred, dmid, dgu, dx_unused;
        lin_f32(w_gu, bx_d, gu);
        bt::swiglu_forward(gu, mid);
        lin_f32(w_dn, mid, pred);
        const float loss = bt::mse_vec_forward(pred, by_d);
        if (st_i == 1) mse_first = loss;
        mse_last = loss;
        if (!std::isfinite(loss)) throw std::runtime_error("NaN/Inf MSE during GPU adaptation");

        bt::mse_vec_backward(pred, by_d, dpred);
        dw_gu.zero();
        dw_dn.zero();
        bt::linear_backward_batched(w_dn, mid, dpred, dmid, dw_dn, db_H);
        bt::swiglu_backward(gu, dmid, dgu);
        bt::linear_backward_batched(w_gu, bx_d, dgu, dx_unused, dw_gu, db_2I);

        // Decoupled L2 anchor toward base weights W0: W <- (1 - lr*lambda)*W + (lr*lambda)*W0
        const float a_pull = lr_cur * lambda_anchor;
        bt::axpby_inplace(w_gu, w_gu0, 1.0f - a_pull, a_pull);
        bt::axpby_inplace(w_dn, w_dn0, 1.0f - a_pull, a_pull);
        bt::adam_step(w_gu, dw_gu, m_gu, v_gu, lr_cur, 0.9f, 0.95f, 1e-8f, st_i);
        bt::adam_step(w_dn, dw_dn, m_dn, v_dn, lr_cur, 0.9f, 0.95f, 1e-8f, st_i);
    }
    bt::sync_all();
    const double gpu_opt_s = sec_since(t_opt0);

    // Export adapted checkpoint (clone all unchanged tensors from base drafter)
    const auto t_exp0 = clk::now();
    const fs::path out_p(out_dir);
    fs::create_directories(out_p);
    fs::copy_file(fs::path(base_draft_dir) / "config.json", out_p / "config.json", fs::copy_options::overwrite_existing);

    const auto new_gu_f16 = to_f16_vec(download_f32(w_gu));
    const auto new_dn_f16 = to_f16_vec(download_f32(w_dn));
    std::vector<st::WriteEntry> entries;
    entries.reserve(base_sf.size());
    for (const auto& tv : base_sf.tensors()) {
        if (tv.name == "distilled_gate_up.weight") {
            entries.push_back({tv.name, st::Dtype::F16, tv.shape, new_gu_f16.data(), new_gu_f16.size() * 2});
        } else if (tv.name == "distilled_down.weight") {
            entries.push_back({tv.name, st::Dtype::F16, tv.shape, new_dn_f16.data(), new_dn_f16.size() * 2});
        } else if (tv.name == "shortlist_ids") {
            entries.push_back({tv.name, st::Dtype::I32, tv.shape, shortlist.data(), shortlist.size() * 4});
        } else {
            entries.push_back({tv.name, tv.dtype, tv.shape, tv.data, tv.nbytes});
        }
    }
    st::write_file((out_p / "model.safetensors").string(), entries);
    const double export_s = sec_since(t_exp0);
    const double total_adapt_s = extract_s + gpu_opt_s + export_s;

    std::printf("[adapt-draft] Phase 2 DONE: rows=%d (12 traces + 6 bro docs, j=0+j=1) | shortlist_swapped=%d | MSE %.5f -> %.5f\n",
                N_rows, swapped, mse_first, mse_last);
    std::printf("[adapt-draft] TIMING: trace_gen=%.2fs | extract=%.2fs | gpu_adamw(%d steps)=%.2fs | export=%.2fs | adapt_compute=%.2fs (total w/ traces=%.2fs)\n",
                trace_gen_s, extract_s, steps, gpu_opt_s, export_s, total_adapt_s, trace_gen_s + total_adapt_s);
    std::fflush(stdout);

    // ── Phase 3: After-Adaptation Evaluation (Same 8 Held-Out bro + 4 General, Lossless K=4) ──
    teacher->load_draft(out_dir, 4);
    std::printf("[adapt-draft] Phase 3: evaluating adapted drafter (lossless K=4, T=0)...\n");
    std::fflush(stdout);
    const EvalSummary after_bro = eval_suite(*teacher, tok, eos_id, bro_val, eval_tokens, 4);
    const EvalSummary after_gen = eval_suite(*teacher, tok, eos_id, gen_val, eval_tokens, 4);

    // Verify 100% lossless greedy token-for-token parity!
    int parity_ok = 0, parity_tot = 0;
    for (std::size_t i = 0; i < before_bro.outputs.size(); ++i) {
        ++parity_tot;
        if (before_bro.outputs[i] == after_bro.outputs[i]) ++parity_ok;
    }
    for (std::size_t i = 0; i < before_gen.outputs.size(); ++i) {
        ++parity_tot;
        if (before_gen.outputs[i] == after_gen.outputs[i]) ++parity_ok;
    }

    std::printf("  [AFTER  bro held-out (8)]  accept=%.2f%% (%lld/%lld, %+.2fpp) | avg_tok=%.2f (%+.2f) | %.2f tok/s (%+.1f%%)\n",
                after_bro.accept_pct(), static_cast<long long>(after_bro.accepted),
                static_cast<long long>(after_bro.drafted), after_bro.accept_pct() - before_bro.accept_pct(),
                after_bro.avg_tok(), after_bro.avg_tok() - before_bro.avg_tok(),
                after_bro.tok_s(), 100.0 * (after_bro.tok_s() / before_bro.tok_s() - 1.0));
    std::printf("  [AFTER  general     (4)]  accept=%.2f%% (%lld/%lld, %+.2fpp) | avg_tok=%.2f (%+.2f) | %.2f tok/s (%+.1f%%)\n",
                after_gen.accept_pct(), static_cast<long long>(after_gen.accepted),
                static_cast<long long>(after_gen.drafted), after_gen.accept_pct() - before_gen.accept_pct(),
                after_gen.avg_tok(), after_gen.avg_tok() - before_gen.avg_tok(),
                after_gen.tok_s(), 100.0 * (after_gen.tok_s() / before_gen.tok_s() - 1.0));
    std::printf("  [LOSSLESS PARITY] %d/%d sequences bit-exact identical to before adaptation (FP16 batch-size ties allowed)\n",
                parity_ok, parity_tot);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brolm_adapt_draft: %s\n", e.what());
        return 1;
    }
}
