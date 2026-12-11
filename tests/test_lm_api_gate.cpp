// bro.lm under the host's access gate (embed/embed_access.h; api.h, "Access"):
// every loader asks the gate about each path it was given before anything is
// opened, a refusal is an Error carrying the gate's sentence, code EACCES and
// the path, and with the gate allowing it the same call gets past the gate to
// its ordinary not-found error. No weights: every path under the refused
// directory is refused whether it exists or not. Run from test_lm_api.cpp's
// main against its realm.

#include "embed/embed.h"
#include "embed/embed_access.h"
#include "eval/eval.h"

#include "brotensor/safetensors.h"

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ev = bronze::embed;

#define GCHECK(cond, msg)                                                      \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "CHECK failed: " #cond " (" << __FILE__ << ":"        \
                      << __LINE__ << "): " << (msg) << std::endl;              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

std::string utf8(const fs::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

// The path as the gate is handed it.
std::string gatePath(const fs::path& p) {
    return utf8(fs::absolute(p).lexically_normal());
}

std::string js(const fs::path& p) {
    std::string out = "'";
    for (char c : utf8(p)) {
        if (c == '\\' || c == '\'') out += '\\';
        out += c;
    }
    return out + "'";
}

std::string evalString(const std::string& src) {
    auto r = bronze::eval::evalScript(src);
    if (r.thrown) return "<thrown>";
    return ev::isString(r.value) ? ev::toUtf8(r.value) : "<not a string>";
}

// Runs `stmt`; "ok", the refusal as "denied|message|code|path", or
// "error|<code>|<message>" for any other throw.
std::string syncJs(const std::string& stmt) {
    return evalString(
        "(function() { try { " + stmt + "; return 'ok'; } catch (e) {\n"
        "  if (e && e.code === 'EACCES') return 'denied|' + e.message + '|' + e.code + '|' + e.path;\n"
        "  return 'error|' + (e && e.code) + '|' + (e && e.message); } })()");
}

// Runs `expr` (a promise) to settlement, in the same shape.
std::string awaitJs(const std::string& expr) {
    bronze::eval::evalScript(
        "globalThis._gateOut = undefined;\n"
        "Promise.resolve().then(() => " + expr + ").then(v => 'ok', e =>\n"
        "  (e && e.code === 'EACCES') ? 'denied|' + e.message + '|' + e.code + '|' + e.path\n"
        "                             : 'error|' + (e && e.code) + '|' + (e && e.message))\n"
        ".then(s => { globalThis._gateOut = s; });");
    for (int i = 0; i < 100; ++i) {
        ev::drainMicrotasks();
        std::string s = evalString("typeof globalThis._gateOut === 'string' ? globalThis._gateOut : ''");
        if (!s.empty()) return s;
    }
    return "<unsettled>";
}

std::string refusal(const fs::path& p) {
    const std::string path = gatePath(p);
    return "denied|no files access: " + path + "|EACCES|" + path;
}

bool isOrdinaryError(const std::string& r) {
    return r.rfind("error|", 0) == 0 && r.find("EACCES") == std::string::npos;
}

struct TestGate {
    std::mutex mu;
    std::vector<std::string> refused;
    std::atomic<int> calls{0};
    std::string ask(const std::string& path) {
        ++calls;
        std::lock_guard lock(mu);
        for (const auto& p : refused) {
            if (path.compare(0, p.size(), p) == 0) return "no files access: " + path;
        }
        return "";
    }
};

} // namespace

void runAccessGateTests() {
    std::cout << "[gate] bro.lm loaders under the access gate..." << std::endl;

    const fs::path root = fs::temp_directory_path() / "brolm_api_gate";
    const fs::path ok = root / "ok";
    const fs::path hidden = root / "hidden";
    fs::create_directories(ok);
    fs::create_directories(hidden);
    {
        // A file that exists under the refused directory: refused all the same.
        std::ofstream(hidden / "tokenizer.json") << "not a tokenizer";
    }

    auto gate = std::make_shared<TestGate>();
    gate->refused.push_back(gatePath(hidden));
    ev::setAccessGate([gate](const ev::AccessRequest& r) -> std::string {
        if (r.kind != ev::AccessKind::Read && r.kind != ev::AccessKind::Write) return "";
        return gate->ask(std::string(r.subject));
    });

    const std::string L = "bro.lm.";
    struct Case { std::string call; fs::path refusedPath; };
    const std::vector<Case> cases = {
        {L + "loadQwen(" + js(hidden / "m.gguf") + ")", hidden / "m.gguf"},
        {L + "loadModel(" + js(hidden / "m.gguf") + ", { onReady() {} })", hidden / "m.gguf"},
        {L + "loadMistral(" + js(hidden / "m.gguf") + ", { tokenizerPath: " + js(ok / "tekken.json") + " })",
         hidden / "m.gguf"},
        {L + "loadMistral(" + js(ok / "m.gguf") + ", { tokenizerPath: " + js(hidden / "tekken.json") + " })",
         hidden / "tekken.json"},
        {L + "loadGemma2(" + js(hidden / "gemma") + ")", hidden / "gemma"},
        {L + "loadHf(" + js(hidden / "hf") + ")", hidden / "hf"},
        {L + "loadHf(" + js(ok / "hf") + ", { tokenizerPath: " + js(ok / "tok.json") +
             ", draftPath: " + js(hidden / "draft") + " })",
         hidden / "draft"},
        {L + "loadHf(" + js(ok / "hf") + ", { tokenizerPath: " + js(hidden / "tok.json") + " })",
         hidden / "tok.json"},
        {L + "loadQwen35(" + js(hidden / "q35") + ")", hidden / "q35"},
        {L + "loadQwen3VL(" + js(hidden / "qvl") + ")", hidden / "qvl"},
        {L + "loadNllb(" + js(hidden / "nllb") + ")", hidden / "nllb"},
        {L + "loadModernBert(" + js(hidden / "mb") + ")", hidden / "mb"},
        {L + "loadModernBert(" + js(ok / "mb") + ", { weightsPath: " + js(hidden / "w.safetensors") + " })",
         hidden / "w.safetensors"},
        {L + "loadTokenizer(" + js(hidden / "tokenizer.json") + ")", hidden / "tokenizer.json"},
        {L + "loadTokenizer({ vocabPath: " + js(ok / "vocab.json") + ", mergesPath: " + js(hidden / "merges.txt") + " })",
         hidden / "merges.txt"},
        {L + "loadTokenizer({ tokenizerPath: " + js(hidden / "tokenizer.json") + " })", hidden / "tokenizer.json"},
        {L + "loadLlama3Tokenizer(" + js(hidden / "tokenizer.json") + ")", hidden / "tokenizer.json"},
        {L + "loadClip({ vocabPath: " + js(ok / "vocab.json") + ", mergesPath: " + js(ok / "merges.txt") +
             ", weightsPath: " + js(hidden / "clip.safetensors") + " })",
         hidden / "clip.safetensors"},
        {L + "loadClipModel({ vocabPath: " + js(ok / "vocab.json") + ", mergesPath: " + js(ok / "merges.txt") +
             ", weightsPath: " + js(ok / "clip.safetensors") + ", configPath: " + js(hidden / "config.json") + " })",
         hidden / "config.json"},
        {L + "loadT5({ tokenizerPath: " + js(ok / "t.json") + ", shards: [" + js(ok / "a.safetensors") + ", " +
             js(hidden / "b.safetensors") + "] })",
         hidden / "b.safetensors"},
        {L + "loadLaya(" + js(hidden / "laya") + ")", hidden / "laya"},
        {L + "loadLaya({ path: " + js(hidden / "laya") + " })", hidden / "laya"},
        {L + "loadReflex(" + js(hidden / "reflex") + ")", hidden / "reflex"},
        {L + "loadReflex(" + js(ok / "reflex") + ", { tokenizerPath: " + js(hidden / "tok.json") + " })",
         hidden / "tok.json"},
        {L + "loadReflexTrainer(" + js(hidden / "reflex") + ")", hidden / "reflex"},
        {L + "loadReflexTrainer(" + js(ok / "reflex") + ", { tokenizerPath: " + js(hidden / "tok.json") + " })",
         hidden / "tok.json"},
    };

    // Refused: the gate's sentence, EACCES and the absolute path, before the
    // loader looks at the disk (a missing path would otherwise be its error).
    for (const auto& c : cases) {
        const std::string r = syncJs(c.call);
        GCHECK(r == refusal(c.refusedPath), c.call + " -> " + r);
    }
    std::string r = awaitJs(L + "loadLayaAsync(" + js(hidden / "laya") + ")");
    GCHECK(r == refusal(hidden / "laya"), "loadLayaAsync -> " + r);
    GCHECK(fs::exists(hidden / "tokenizer.json"), "the refused file went away");

    // The same calls with the gate allowing them get past it, to their own
    // not-found / bad-file errors.
    {
        std::lock_guard lock(gate->mu);
        gate->refused.clear();
    }
    const int callsBefore = gate->calls.load();
    for (const auto& c : cases) {
        r = syncJs(c.call);
        // With opts.onReady the load is queued and fails later, off the call.
        const bool queued = c.call.find("onReady") != std::string::npos;
        GCHECK(queued ? r == "ok" : isOrdinaryError(r), "allowed " + c.call + " -> " + r);
    }
    GCHECK(gate->calls.load() > callsBefore, "the allowing gate was not asked");
    r = awaitJs(L + "loadLayaAsync(" + js(hidden / "laya") + ")");
    GCHECK(isOrdinaryError(r), "allowed loadLayaAsync -> " + r);

    ev::setAccessGate(nullptr);
    std::error_code ec;
    fs::remove_all(root, ec);
    std::cout << "  access gate [PASS]" << std::endl;

    // Functional JS API test: loadHf(..., { draftPath, draftStep }) + model.hasDraft + bit-exact parity
    std::cout << "[hf_draft] bro.lm.loadHf with draftPath & draftStep..." << std::endl;
    namespace st = brotensor::safetensors;
    const fs::path froot = fs::temp_directory_path() / "brolm_api_hf_draft";
    const fs::path mdir = froot / "model";
    const fs::path ddir = froot / "draft";
    fs::remove_all(froot, ec);
    fs::create_directories(mdir);
    fs::create_directories(ddir);
    {
        // Minimal 1-layer dense LLaMA HF checkpoint (V=32, H=32, I=64, n_q=2, n_kv=2, hd=16)
        std::ofstream(mdir / "config.json") << R"({
  "model_type": "llama",
  "hidden_size": 32,
  "intermediate_size": 64,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "vocab_size": 32,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "tie_word_embeddings": true
})";
        std::ofstream(mdir / "tokenizer.json") << R"({
  "version": "1.0",
  "added_tokens": [{"id": 31, "content": "<|im_end|>", "special": true}],
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
  "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
  "model": {
    "type": "BPE",
    "vocab": {
      "a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7,"i":8,"j":9,"k":10,"l":11,"m":12,"n":13,"o":14,"p":15,
      "q":16,"r":17,"s":18,"t":19,"u":20,"v":21,"w":22,"x":23,"y":24,"z":25,"0":26,"1":27,"2":28,"3":29,"4":30,"<|im_end|>":31
    },
    "merges": []
  }
})";
        uint64_t s = 0x123456789ULL;
        auto next_f = [&]() {
            uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return (static_cast<float>((z ^ (z >> 31)) & 0xffffff) / static_cast<float>(0x1000000) * 2.0f - 1.0f) * 0.1f;
        };
        std::vector<std::vector<float>> bufs;
        bufs.reserve(32);
        std::vector<st::WriteEntry> ents;
        auto add_f = [&](const std::string& n, std::vector<int64_t> sh, bool ones = false) {
            int64_t sz = 1; for (auto d : sh) sz *= d;
            bufs.emplace_back(static_cast<size_t>(sz), ones ? 1.0f : 0.0f);
            if (!ones) for (float& v : bufs.back()) v = next_f();
            ents.push_back({n, st::Dtype::F32, std::move(sh), bufs.back().data(), bufs.back().size() * 4});
        };
        add_f("model.embed_tokens.weight", {32, 32});
        add_f("model.layers.0.input_layernorm.weight", {32}, true);
        add_f("model.layers.0.self_attn.q_proj.weight", {32, 32});
        add_f("model.layers.0.self_attn.k_proj.weight", {32, 32});
        add_f("model.layers.0.self_attn.v_proj.weight", {32, 32});
        add_f("model.layers.0.self_attn.o_proj.weight", {32, 32});
        add_f("model.layers.0.post_attention_layernorm.weight", {32}, true);
        add_f("model.layers.0.mlp.gate_proj.weight", {64, 32});
        add_f("model.layers.0.mlp.up_proj.weight", {64, 32});
        add_f("model.layers.0.mlp.down_proj.weight", {32, 64});
        add_f("model.norm.weight", {32}, true);
        st::write_file((mdir / "model.safetensors").string(), ents);

        // Minimal matching brolm_eagle_ple_draft checkpoint
        std::ofstream(ddir / "config.json") << R"({
  "model_type": "brolm_eagle_ple_draft",
  "teacher_hidden": 32,
  "hidden": 16,
  "intermediate": 32,
  "layers": 1,
  "heads": 2,
  "head_dim": 8,
  "ple_buckets": 16,
  "shortlist_size": 16,
  "vocab_size": 32,
  "eos_token_id": 31,
  "rope_theta": 10000.0,
  "rms_norm_eps": 1e-6
})";
        std::vector<int32_t> sl(16);
        for (int i = 0; i < 16; ++i) sl[static_cast<size_t>(i)] = i * 2;
        bufs.clear();
        ents.clear();
        ents.push_back({"shortlist_ids", st::Dtype::I32, {16}, sl.data(), sl.size() * 4});
        add_f("ple_table.weight", {16, 16});
        add_f("g_h", {32}, true);
        add_f("g_e", {32}, true);
        add_f("w_he.weight", {16, 64});
        add_f("layers.0.ln1_g", {16}, true);
        add_f("layers.0.w_qkv.weight", {48, 16});
        add_f("layers.0.w_o.weight", {16, 16});
        add_f("layers.0.ln2_g", {16}, true);
        add_f("layers.0.w_gate_up.weight", {64, 16});
        add_f("layers.0.w_down.weight", {16, 32});
        add_f("final_g", {16}, true);
        add_f("w_out.weight", {32, 16});
        st::write_file((ddir / "model.safetensors").string(), ents);
    }

    // Also verify standalone bro.lm.loadReflex (zero teacher model loaded)
    const fs::path rdir = froot / "reflex";
    fs::create_directories(rdir);
    fs::copy_file(mdir / "tokenizer.json", rdir / "tokenizer.json");
    {
        std::ofstream cf(rdir / "config.json");
        cf << R"({
  "model_type": "brolm_qwen4_reflex_micro",
  "hidden": 16,
  "intermediate": 32,
  "layers": 1,
  "heads": 2,
  "head_dim": 8,
  "ple_buckets": 16,
  "shortlist_size": 16,
  "vocab_size": 32,
  "eos_token_id": 31,
  "rope_theta": 10000.0,
  "rms_norm_eps": 1e-6
})";
        std::vector<int32_t> sl(16);
        for (int i = 0; i < 16; ++i) sl[static_cast<size_t>(i)] = i * 2;
        std::vector<std::vector<float>> rbufs;
        std::vector<st::WriteEntry> rents;
        rbufs.reserve(16);
        uint64_t rs_seed = 0xabcdef123456ULL;
        auto next_rf = [&]() {
            uint64_t z = (rs_seed += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return (static_cast<float>((z ^ (z >> 31)) & 0xffffff) / static_cast<float>(0x1000000) * 2.0f - 1.0f) * 0.1f;
        };
        auto add_rf = [&](const std::string& n, std::vector<int64_t> sh, bool ones = false) {
            int64_t tot = 1;
            for (auto d : sh) tot *= d;
            rbufs.emplace_back(static_cast<size_t>(tot), ones ? 1.0f : 0.0f);
            if (!ones) for (float& v : rbufs.back()) v = next_rf();
            rents.push_back({n, st::Dtype::F32, sh, rbufs.back().data(), rbufs.back().size() * 4});
        };
        rents.push_back({"shortlist_ids", st::Dtype::I32, {16}, sl.data(), sl.size() * 4});
        add_rf("tok_embed.weight", {16, 16});
        add_rf("ple_table.weight", {16, 16});
        add_rf("layers.0.ln1.weight", {16}, true);
        add_rf("layers.0.qkv.weight", {48, 16});
        add_rf("layers.0.o.weight", {16, 16});
        add_rf("layers.0.ln2.weight", {16}, true);
        add_rf("layers.0.gate_up.weight", {64, 16});
        add_rf("layers.0.down.weight", {16, 32});
        add_rf("final_norm.weight", {16}, true);
        add_rf("lm_head_short.weight", {16, 16});
        st::write_file((rdir / "model.safetensors").string(), rents);
    }

    const std::string res = evalString(
        "(function() {\n"
        "  const plain = bro.lm.loadHf(" + js(mdir) + ", { device: 'cpu' });\n"
        "  if (plain.model.hasDraft !== false) return 'plain.hasDraft=' + plain.model.hasDraft;\n"
        "  const pair = bro.lm.loadHf(" + js(mdir) + ", { device: 'cpu', draftPath: " + js(ddir) + ", draftStep: 4 });\n"
        "  if (pair.model.hasDraft !== true) return 'pair.hasDraft=' + pair.model.hasDraft;\n"
        "  const p = [0, 1, 2, 3];\n"
        "  const r0 = Array.from(pair.model.generate(p, { maxNewTokens: 16, stopOnEos: false, draftStep: 0, sampling: { temperature: 0 } }));\n"
        "  const r4 = Array.from(pair.model.generate(p, { maxNewTokens: 16, stopOnEos: false, draftStep: 4, sampling: { temperature: 0 } }));\n"
        "  if (r0.length !== 16 || r0.join(',') !== r4.join(',')) return 'sync mismatch: ' + r0 + ' vs ' + r4;\n"
        "  const st = [];\n"
        "  const rs = Array.from(pair.model.generateStream(p, { maxNewTokens: 16, stopOnEos: false, draftStep: 4, sampling: { temperature: 0 } }, id => { st.push(id); return true; }));\n"
        "  if (rs.join(',') !== r0.join(',') || st.join(',') !== r0.join(',')) return 'stream mismatch';\n"
        "  let asyncIds = null;\n"
        "  const h = bro.lm.generate(pair.model, p, { maxNewTokens: 16, stopOnEos: false, draftStep: 4, sampling: { temperature: 0 }, onDone(ids) { asyncIds = Array.from(ids); } });\n"
        "  h.wait();\n"
        "  if (!asyncIds || asyncIds.join(',') !== r0.join(',')) return 'async mismatch: ' + asyncIds;\n"
        "  const rx = bro.lm.loadReflex(" + js(rdir) + ", { device: 'cpu' });\n"
        "  if (rx.model.shortlistSize !== 16 || rx.model.numLayers !== 1) return 'reflex meta mismatch';\n"
        "  const rgen = Array.from(rx.model.generate(p, { maxNewTokens: 8, stopOnEos: false, sampling: { temperature: 0 } }));\n"
        "  if (rgen.length !== 8) return 'reflex gen len=' + rgen.length;\n"
        "  if (!(rx.model.lastMargin > 0) || !(rx.model.lastMinMargin > 0)) return 'reflex greedy margin failed: ' + rx.model.lastMargin + '/' + rx.model.lastMinMargin;\n"
        "  const rg = bro.lm.Grammar.regex('[a-z]{2,4}');\n"
        "  const rgen2 = Array.from(rx.model.generate(p, { maxNewTokens: 4, stopOnEos: false, grammar: rg, sampling: { temperature: 0 } }));\n"
        "  if (rgen2.length < 1 || typeof rx.model.lastMargin !== 'number' || !(rx.model.lastMargin >= 0) || !(rx.model.lastMinMargin >= 0)) return 'reflex margin failed';\n"
        "  if (!(rx.model.benchStepMs(4) >= 0)) return 'reflex benchStepMs failed';\n"
        "  if (rx.model.cacheSlots !== 6 || rx.model.setCacheSlots(4) !== 4) return 'reflex cacheSlots failed';\n"
        "  const sc = rx.model.scoreCandidates(p, [[0, 2], [4, 6]], { posToken: 2, negToken: 4 });\n"
        "  if (!sc || sc.scores.length !== 2 || sc.margins.length !== 2 || sc.bestIndex < 0) return 'reflex scoreCandidates failed';\n"
        "  const trp = bro.lm.loadReflexTrainer(" + js(rdir) + ", { device: 'cpu', lr: 1e-3 });\n"
        "  const tm = trp.trainer.trainStep([{ promptIds: [0, 2, 4], targetIds: [6, 8] }]);\n"
        "  if (!(tm.loss > 0) || tm.step !== 1 || tm.activeTokens !== 2) return 'reflex trainStep failed';\n"
        "  const lm2 = trp.trainer.loadModel();\n"
        "  if (!lm2 || lm2.shortlistSize !== 16) return 'reflex trainer loadModel failed';\n"
        "  globalThis._testReflexTrainer = trp.trainer;\n"
        "  return 'ok';\n"
        "})()");
    GCHECK(res == "ok", "loadHf draft & loadReflex API test failed: " + res);

    // Verify LMReflexTrainer.save honors the write access gate.
    const fs::path deniedSave = froot / "denied_save";
    ev::setAccessGate([denied = gatePath(deniedSave)](const ev::AccessRequest& req) -> std::string {
        if (req.kind == ev::AccessKind::Write && std::string(req.subject).compare(0, denied.size(), denied) == 0) {
            return "no files access: " + std::string(req.subject);
        }
        return "";
    });
    const std::string saveRes = syncJs("globalThis._testReflexTrainer.save(" + js(deniedSave) + ")");
    GCHECK(saveRes == refusal(deniedSave), "trainer.save write gate -> " + saveRes);
    ev::setAccessGate(nullptr);
    bronze::eval::evalScript("delete globalThis._testReflexTrainer;");
    fs::remove_all(froot, ec);
    std::cout << "  loadHf draftPath/draftStep/hasDraft & loadReflex [PASS]" << std::endl;
}
