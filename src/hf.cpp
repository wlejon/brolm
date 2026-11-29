#include "brolm/hf.h"

#include "brolm/detail/compute.h"
#include "brolm/detail/device.h"

#include "brotensor/cuda_graph.h"
#include "brotensor/gguf.h"
#include "brotensor/json.h"
#include "brotensor/ops.h"
#include "brotensor/ops/fused.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace gg = brotensor::gguf;
namespace json = brotensor::json;
namespace fs = std::filesystem;

namespace brolm::hf {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("brolm::hf: " + msg); }

bool ends_with(std::string_view s, std::string_view t) {
    return s.size() >= t.size() && s.substr(s.size() - t.size()) == t;
}
bool starts_with(std::string_view s, std::string_view t) {
    return s.size() >= t.size() && s.substr(0, t.size()) == t;
}

// ─── config.json ───────────────────────────────────────────────────────────

// config.json, with the text tower's config standing in when the numbers live
// under text_config (Gemma 3, the VL wrappers).
struct HfConfig {
    json::Value root;
    const json::Value* text = nullptr;

    const json::Value* get(std::initializer_list<const char*> keys) const {
        for (const char* k : keys) {
            if (text) {
                if (const json::Value* v = text->find(k); v && !v->is_null()) return v;
            }
            if (const json::Value* v = root.find(k); v && !v->is_null()) return v;
        }
        return nullptr;
    }
    double num(std::initializer_list<const char*> keys, double def) const {
        const json::Value* v = get(keys);
        return v && v->is_number() ? v->as_number() : def;
    }
    int integer(std::initializer_list<const char*> keys, int def) const {
        return static_cast<int>(num(keys, def));
    }
    std::string str(std::initializer_list<const char*> keys, const std::string& def = "") const {
        const json::Value* v = get(keys);
        return v && v->is_string() ? v->as_string() : def;
    }
    bool flag(std::initializer_list<const char*> keys, bool def) const {
        const json::Value* v = get(keys);
        return v && v->is_bool() ? v->as_bool() : def;
    }
};

HfConfig parse_config(const std::string& text) {
    HfConfig c;
    c.root = json::parse(text);
    if (const json::Value* t = c.root.find("text_config"); t && t->is_object() && !c.root.contains("hidden_size")) {
        c.text = t;
    }
    return c;
}

std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) fail("cannot read " + p.string());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// ─── the checkpoint's tensors ──────────────────────────────────────────────

// One tensor, from a safetensors file or a GGUF file, under its Hugging Face
// name. `shape` is outermost-first either way.
struct Entry {
    const st::TensorView* sv = nullptr;
    const gg::TensorInfo* gv = nullptr;
    std::vector<int64_t> shape;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    bool quant() const { return gv && bt::dtype_is_quant(gv->dtype); }
    const std::string& name() const { return sv ? sv->name : gv->name; }
};

struct Tensors {
    std::vector<st::File> st_owned;
    std::vector<gg::File> gg_owned;
    std::unordered_map<std::string, Entry> by_name;
    std::string gguf_arch;                       // set: a GGUF checkpoint
    const gg::TensorInfo* rope_freqs = nullptr;  // GGUF: per-frequency divisors (llama 3)

    const Entry* find(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : &it->second;
    }
};

void add_safetensors(Tensors& t, const st::File& f, const std::string& prefix,
                     const std::vector<std::string>& skip) {
    for (const auto& v : f.tensors()) {
        if (!starts_with(v.name, prefix)) continue;
        std::string n = v.name.substr(prefix.size());
        bool skipped = false;
        for (const auto& s : skip) skipped |= starts_with(n, s);
        if (skipped) continue;
        Entry e;
        e.sv = &v;
        e.shape = v.shape;
        t.by_name.emplace(std::move(n), std::move(e));
    }
}

// TF-era checkpoints (the original BERTs) name a LayerNorm's gain and shift
// gamma / beta.
void alias_gamma_beta(Tensors& t) {
    std::vector<std::pair<std::string, Entry>> alias;
    for (const auto& [n, v] : t.by_name) {
        if (ends_with(n, ".gamma")) alias.emplace_back(n.substr(0, n.size() - 6) + ".weight", v);
        else if (ends_with(n, ".beta")) alias.emplace_back(n.substr(0, n.size() - 5) + ".bias", v);
    }
    for (auto& [n, v] : alias) t.by_name.emplace(n, std::move(v));
}

// llama.cpp's name for a tensor -> the Hugging Face one ("" = no mapping).
std::string ggml_to_hf(const std::string& n, const std::string& arch) {
    std::string kind = ".weight";
    std::string base = n;
    if (ends_with(n, ".weight")) base = n.substr(0, n.size() - 7);
    else if (ends_with(n, ".bias")) { base = n.substr(0, n.size() - 5); kind = ".bias"; }
    else return "";
    if (base == "token_embd") return "model.embed_tokens" + kind;
    if (base == "output_norm") return "model.norm" + kind;
    if (base == "output") return "lm_head" + kind;
    if (!starts_with(base, "blk.")) return "";
    const std::size_t dot = base.find('.', 4);
    if (dot == std::string::npos) return "";
    const std::string idx = base.substr(4, dot - 4);
    const std::string r = base.substr(dot + 1);
    const bool gemma = starts_with(arch, "gemma");
    static const std::map<std::string, std::string> roles = {
        {"attn_norm", "input_layernorm"},
        {"attn_q", "self_attn.q_proj"},
        {"attn_k", "self_attn.k_proj"},
        {"attn_v", "self_attn.v_proj"},
        {"attn_qkv", "self_attn.qkv_proj"},
        {"attn_output", "self_attn.o_proj"},
        {"attn_q_norm", "self_attn.q_norm"},
        {"attn_k_norm", "self_attn.k_norm"},
        {"post_attention_norm", "post_attention_layernorm"},
        {"post_ffw_norm", "post_feedforward_layernorm"},
        {"ffn_gate", "mlp.gate_proj"},
        {"ffn_down", "mlp.down_proj"},
    };
    std::string hf;
    if (r == "ffn_norm") hf = gemma ? "pre_feedforward_layernorm" : "post_attention_layernorm";
    else if (r == "ffn_up") hf = arch == "phi3" ? "mlp.gate_up_proj" : "mlp.up_proj";
    else if (auto it = roles.find(r); it != roles.end()) hf = it->second;
    else return "";
    return "model.layers." + idx + "." + hf + kind;
}

void add_gguf(Tensors& t, const gg::File& f) {
    std::string unplaced;
    for (const auto& v : f.tensors()) {
        if (v.name == "rope_freqs.weight") { t.rope_freqs = &v; continue; }
        const std::string hf = ggml_to_hf(v.name, t.gguf_arch);
        if (hf.empty()) {
            unplaced += (unplaced.empty() ? "" : ", ") + v.name;
            continue;
        }
        if (!v.dtype_supported) fail("GGUF tensor '" + v.name + "' has an unsupported ggml type");
        Entry e;
        e.gv = &v;
        e.shape.assign(v.shape.rbegin(), v.shape.rend());
        t.by_name.emplace(hf, std::move(e));
    }
    if (!unplaced.empty()) fail("GGUF tensors with no known role: " + unplaced);
}

// ─── GGUF metadata as config.json ──────────────────────────────────────────

double meta_num(const gg::Value& v) {
    switch (v.type) {
        case gg::ValueType::U8: return v.scalar.u8;
        case gg::ValueType::I8: return v.scalar.i8;
        case gg::ValueType::U16: return v.scalar.u16;
        case gg::ValueType::I16: return v.scalar.i16;
        case gg::ValueType::U32: return v.scalar.u32;
        case gg::ValueType::I32: return v.scalar.i32;
        case gg::ValueType::U64: return static_cast<double>(v.scalar.u64);
        case gg::ValueType::I64: return static_cast<double>(v.scalar.i64);
        case gg::ValueType::F32: return v.scalar.f32;
        case gg::ValueType::F64: return v.scalar.f64;
        case gg::ValueType::Bool: return v.scalar.b ? 1.0 : 0.0;
        default: return std::nan("");
    }
}

std::string gguf_arch_of(const gg::File& f) {
    const gg::Value* a = f.find_meta("general.architecture");
    if (!a || a->type != gg::ValueType::String) fail("GGUF file has no general.architecture");
    return a->str;
}

// The config.json the metadata stands for, under the usual HF key names.
std::string gguf_config(const gg::File& f, const std::string& arch) {
    std::ostringstream o;
    o.precision(17);
    o << "{\"model_type\":\"" << (arch == "mistral3" ? "mistral" : arch) << "\",\"architectures\":[\"" << arch
      << "ForCausalLM\"]";
    auto put = [&](const char* hf_key, const std::string& key) {
        if (const gg::Value* v = f.find_meta(arch + "." + key)) {
            const double x = meta_num(*v);
            if (!std::isnan(x)) o << ",\"" << hf_key << "\":" << x;
        }
    };
    put("hidden_size", "embedding_length");
    put("intermediate_size", "feed_forward_length");
    put("num_hidden_layers", "block_count");
    put("num_attention_heads", "attention.head_count");
    put("num_key_value_heads", "attention.head_count_kv");
    put("head_dim", "attention.key_length");
    put("rms_norm_eps", "attention.layer_norm_rms_epsilon");
    put("layer_norm_eps", "attention.layer_norm_epsilon");
    put("rope_theta", "rope.freq_base");
    put("max_position_embeddings", "context_length");
    put("sliding_window", "attention.sliding_window");
    put("attn_logit_softcapping", "attn_logit_softcapping");
    put("final_logit_softcapping", "final_logit_softcapping");
    put("vocab_size", "vocab_size");
    if (const gg::Value* toks = f.find_meta("tokenizer.ggml.tokens"); toks && toks->type == gg::ValueType::Array) {
        o << ",\"vocab_size\":" << toks->array.size();
    }
    if (const gg::Value* st = f.find_meta(arch + ".rope.scaling.type"); st && st->type == gg::ValueType::String &&
                                                                         st->str != "none") {
        double factor = 1.0;
        if (const gg::Value* fv = f.find_meta(arch + ".rope.scaling.factor")) factor = meta_num(*fv);
        o << ",\"rope_scaling\":{\"type\":\"" << st->str << "\",\"factor\":" << factor << "}";
    }
    if (arch == "gemma2") {
        // llama.cpp scales Gemma-2 27B's queries by its hidden / heads, the
        // smaller ones by head_dim: config.json's query_pre_attn_scalar.
        const gg::Value* h = f.find_meta("gemma2.embedding_length");
        const gg::Value* nh = f.find_meta("gemma2.attention.head_count");
        const gg::Value* nl = f.find_meta("gemma2.block_count");
        if (h && nh && nl && meta_num(*nl) == 46) o << ",\"query_pre_attn_scalar\":" << meta_num(*h) / meta_num(*nh);
    }
    o << "}";
    return o.str();
}

// ─── reading the layer layout ──────────────────────────────────────────────

// Every role a tensor inside a layer can play, with the suffixes (after the
// layer's "<prefix><N>.", before ".weight"/".bias") the families name it by.
enum Role {
    R_ATTN_NORM, R_Q, R_K, R_V, R_QKV, R_O, R_Q_NORM, R_K_NORM,
    R_POST_ATTN, R_PRE_FF, R_POST_FF, R_MLP_NORM,
    R_ATTN_RES_NORM, R_MLP_RES_NORM,
    R_GATE, R_UP, R_GATE_UP, R_DOWN, R_FC1, R_FC2,
    R_X_NORM, R_XQ, R_XK, R_XV, R_XO,
    R_COUNT
};

struct RoleNames {
    Role role;
    std::vector<std::string> names;
};

const std::vector<RoleNames>& role_table() {
    static const std::vector<RoleNames> t = {
        {R_ATTN_NORM, {"input_layernorm", "ln_1", "attention_norm", "ln1", "norm1", "layer_norm1",
                       "self_attn_layer_norm", "attn_norm"}},
        {R_Q, {"self_attn.q_proj", "attn.q_proj", "attention.q_proj", "attention.self.query",
               "attention.wq", "self_attention.query", "attn.q"}},
        {R_K, {"self_attn.k_proj", "attn.k_proj", "attention.k_proj", "attention.self.key",
               "attention.wk", "self_attention.key", "attn.k"}},
        {R_V, {"self_attn.v_proj", "attn.v_proj", "attention.v_proj", "attention.self.value",
               "attention.wv", "self_attention.value", "attn.v"}},
        {R_QKV, {"self_attn.qkv_proj", "attn.c_attn", "attn.qkv_proj", "attn.Wqkv", "self_attn.W_pack",
                 "attention.query_key_value", "self_attention.query_key_value"}},
        {R_O, {"self_attn.o_proj", "attn.o_proj", "attn.out_proj", "self_attn.out_proj",
               "attention.output.dense", "attn.c_proj", "attention.wo", "self_attn.dense",
               "attention.o_proj", "attention.dense"}},
        {R_Q_NORM, {"self_attn.q_norm", "attn.q_norm", "self_attn.q_layernorm"}},
        {R_K_NORM, {"self_attn.k_norm", "attn.k_norm", "self_attn.k_layernorm"}},
        {R_POST_ATTN, {"post_attention_layernorm"}},
        {R_PRE_FF, {"pre_feedforward_layernorm"}},
        {R_POST_FF, {"post_feedforward_layernorm"}},
        {R_MLP_NORM, {"ln_2", "ffn_norm", "norm2", "layer_norm2", "post_attention_norm", "final_layer_norm"}},
        {R_X_NORM, {"encoder_attn_layer_norm"}},
        {R_XQ, {"encoder_attn.q_proj"}},
        {R_XK, {"encoder_attn.k_proj"}},
        {R_XV, {"encoder_attn.v_proj"}},
        {R_XO, {"encoder_attn.out_proj"}},
        {R_ATTN_RES_NORM, {"attention.output.LayerNorm"}},
        {R_MLP_RES_NORM, {"output.LayerNorm"}},
        {R_GATE, {"mlp.gate_proj", "feed_forward.w1", "mlp.w1"}},
        {R_UP, {"mlp.up_proj", "feed_forward.w3", "mlp.w3"}},
        {R_GATE_UP, {"mlp.gate_up_proj"}},
        {R_DOWN, {"mlp.down_proj", "feed_forward.w2", "mlp.w2"}},
        {R_FC1, {"mlp.fc1", "intermediate.dense", "mlp.c_fc", "mlp.dense_h_to_4h", "mlp.fc_in", "fc1"}},
        {R_FC2, {"mlp.fc2", "output.dense", "mlp.c_proj", "mlp.dense_4h_to_h", "mlp.fc_out", "fc2"}},
    };
    return t;
}

// Buffers some checkpoints save that carry no weights.
bool ignorable(const std::string& suffix) {
    return ends_with(suffix, "inv_freq") || ends_with(suffix, "masked_bias") || suffix == "attn.bias" ||
           ends_with(suffix, ".position_ids");
}

struct Layout {
    std::string layer_prefix;  // "model.layers."
    std::string base;          // what precedes the layer container ("model.", "bert.encoder." ...)
    int layers = 0;
    std::string suffix[R_COUNT];  // the name each role has in this checkpoint ("" = absent)
    bool has_bias[R_COUNT] = {};
};

// The run "<prefix><N>.<rest>" most tensors share is the layer stack; of a
// checkpoint with an encoder and a decoder stack, the one `stack` names.
Layout read_layout(const Tensors& t, const std::string& stack) {
    static const char* containers[] = {"layers.", "layer.", "h.", "blocks.", "block."};
    std::map<std::string, int> prefix_count;
    std::map<std::string, int> prefix_layers;
    for (const auto& kv : t.by_name) {
        const std::string& n = kv.first;
        for (const char* c : containers) {
            std::size_t pos = 0;
            while ((pos = n.find(c, pos)) != std::string::npos) {
                if (pos > 0 && n[pos - 1] != '.') { ++pos; continue; }
                const std::size_t d0 = pos + std::strlen(c);
                std::size_t d1 = d0;
                while (d1 < n.size() && n[d1] >= '0' && n[d1] <= '9') ++d1;
                if (d1 > d0 && d1 < n.size() && n[d1] == '.') {
                    const std::string prefix = n.substr(0, d0);
                    prefix_count[prefix]++;
                    prefix_layers[prefix] = std::max(prefix_layers[prefix], std::stoi(n.substr(d0, d1 - d0)) + 1);
                }
                pos = d0;
            }
        }
    }
    if (prefix_count.empty()) fail("no layer stack found among the tensor names");
    Layout L;
    bool enc = false, dec = false;
    for (const auto& kv : prefix_count) {
        enc |= kv.first.find("encoder.layers.") != std::string::npos;
        dec |= kv.first.find("decoder.layers.") != std::string::npos;
    }
    if (enc && dec) {
        const std::string want = (stack.empty() ? std::string("decoder") : stack) + ".layers.";
        for (const auto& kv : prefix_count) {
            if (kv.first.find(want) != std::string::npos) L.layer_prefix = kv.first;
        }
        if (L.layer_prefix.empty()) fail("no '" + stack + "' stack (an encoder-decoder's are encoder / decoder)");
    } else {
        if (!stack.empty()) fail("LoadOptions::stack is for an encoder-decoder checkpoint");
        int best = 0;
        for (const auto& [p, n] : prefix_count) {
            if (n > best) { best = n; L.layer_prefix = p; }
        }
    }
    L.layers = prefix_layers[L.layer_prefix];
    for (const char* c : containers) {
        if (ends_with(L.layer_prefix, c)) {
            L.base = L.layer_prefix.substr(0, L.layer_prefix.size() - std::strlen(c));
            break;
        }
    }
    // A BERT encoder nests the stack one level down: "bert.encoder.layer.".
    if (ends_with(L.layer_prefix, "encoder.layer.")) L.base = L.base.substr(0, L.base.size() - std::strlen("encoder."));

    // The roles of layer 0's tensors.
    const std::string p0 = L.layer_prefix + "0.";
    std::set<std::string> unplaced;
    for (const auto& kv : t.by_name) {
        const std::string& n = kv.first;
        if (!starts_with(n, p0)) continue;
        std::string rest = n.substr(p0.size());
        if (ends_with(rest, ".gamma") || ends_with(rest, ".beta")) continue;  // aliased as .weight / .bias
        if (ignorable(rest)) continue;
        bool is_bias = false;
        if (ends_with(rest, ".weight")) rest.resize(rest.size() - 7);
        else if (ends_with(rest, ".bias")) { rest.resize(rest.size() - 5); is_bias = true; }
        if (ignorable(rest)) continue;
        bool placed = false;
        for (const auto& rn : role_table()) {
            for (const auto& name : rn.names) {
                if (rest == name) {
                    L.suffix[rn.role] = name;
                    if (is_bias) L.has_bias[rn.role] = true;
                    placed = true;
                }
            }
        }
        if (!placed) unplaced.insert(rest);
    }
    if (!unplaced.empty()) {
        std::string s;
        for (const auto& u : unplaced) s += (s.empty() ? "" : ", ") + u;
        fail("layer tensors with no known role: " + s);
    }
    return L;
}

// ─── rope ──────────────────────────────────────────────────────────────────

// The source row of each destination row for HF's rotate_half -> brotensor's
// interleaved pairs, over num_heads * head_dim rows.
std::vector<int32_t> rope_rows(int num_heads, int head_dim) {
    std::vector<int32_t> order(static_cast<std::size_t>(num_heads) * head_dim);
    const int half = head_dim / 2;
    for (int h = 0; h < num_heads; ++h) {
        const int base = h * head_dim;
        for (int i = 0; i < half; ++i) {
            order[static_cast<std::size_t>(base + 2 * i)] = base + i;
            order[static_cast<std::size_t>(base + 2 * i + 1)] = base + i + half;
        }
    }
    return order;
}

// Rows r0 + order[i] (or r0 + i without an order) for i in [0, n).
std::vector<int32_t> rows_of(int r0, int n, const std::vector<int32_t>* order = nullptr) {
    std::vector<int32_t> s(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) s[static_cast<std::size_t>(i)] = r0 + (order ? (*order)[static_cast<std::size_t>(i)] : i);
    return s;
}

std::vector<float> inv_freqs(const Arch& a, const HfConfig& cfg) {
    const int half = a.head_dim / 2;
    std::vector<float> f(static_cast<std::size_t>(half));
    for (int i = 0; i < half; ++i) {
        f[static_cast<std::size_t>(i)] =
            static_cast<float>(1.0 / std::pow(static_cast<double>(a.rope_theta), 2.0 * i / a.head_dim));
    }
    const json::Value* rs = cfg.get({"rope_scaling"});
    if (a.rope_scaling == "linear") {
        const double factor = rs->find("factor")->as_number();
        for (float& x : f) x = static_cast<float>(x / factor);
    } else if (a.rope_scaling == "llama3") {
        const double factor = rs->find("factor")->as_number();
        const double lo = rs->find("low_freq_factor")->as_number();
        const double hi = rs->find("high_freq_factor")->as_number();
        const double orig = rs->find("original_max_position_embeddings")->as_number();
        const double lo_wl = orig / lo, hi_wl = orig / hi;
        constexpr double kPi = 3.14159265358979323846;
        for (float& x : f) {
            const double wl = 2.0 * kPi / x;
            if (wl < hi_wl) continue;
            if (wl > lo_wl) { x = static_cast<float>(x / factor); continue; }
            const double s = (orig / wl - lo) / (hi - lo);
            x = static_cast<float>((1.0 - s) * x / factor + s * x);
        }
    }
    return f;
}

// ─── the architecture ──────────────────────────────────────────────────────

Act parse_act(const std::string& s) {
    if (s == "silu" || s == "swish") return Act::SiLU;
    if (s == "gelu_pytorch_tanh" || s == "gelu_new" || s == "gelu_fast" || s == "gelu_tanh" ||
        s == "gelu_python_tanh")
        return Act::GeluTanh;
    if (s == "gelu" || s == "gelu_python") return Act::GeluExact;
    if (s == "relu") return Act::ReLU;
    fail("activation '" + s + "' is not supported");
}

const char* act_name(Act a) {
    switch (a) {
        case Act::SiLU: return "silu";
        case Act::GeluTanh: return "gelu (tanh)";
        case Act::GeluExact: return "gelu (erf)";
        case Act::ReLU: return "relu";
    }
    return "?";
}

// The model-level (non-layer) tensors: the first of `names` present under
// the checkpoint's base, the root, or the usual wrappers.
std::string find_root(const Tensors& t, const Layout& L, std::initializer_list<const char*> names) {
    const std::string bases[] = {L.base, "", "model.", "transformer.", "bert.", "roberta.", "gpt_neox."};
    for (const char* n : names) {
        for (const auto& b : bases) {
            const std::string full = b + n;
            if (t.find(full + ".weight") || t.find(full)) return full;
        }
    }
    return "";
}

Arch read_arch(const HfConfig& cfg, const Tensors& t, const Layout& L, std::string roots[4],
               const LoadOptions& opts) {
    Arch a;
    a.model_type = cfg.str({"model_type"});
    if (cfg.text) a.model_type = cfg.text->find("model_type") ? cfg.text->find("model_type")->as_string() : a.model_type;
    if (const json::Value* ar = cfg.root.find("architectures"); ar && ar->is_array() && !ar->as_array().empty()) {
        a.architecture = ar->as_array()[0].as_string();
    }
    const std::string& mt = a.model_type;
    const bool gemma = starts_with(mt, "gemma");
    const bool bert_like = mt == "bert" || mt == "roberta" || mt == "xlm-roberta" || mt == "electra" ||
                           mt == "camembert";
    if (mt == "gpt_neox" || mt == "gptneox" || mt == "falcon" || mt == "bloom" || mt == "gptj" || mt == "phi" ||
        mt == "phi2") {
        fail("model_type '" + mt + "' (interleaved fused QKV / parallel residual / partial rotary) is not supported");
    }
    // An encoder-decoder: one of its two stacks.
    const bool encdec = cfg.flag({"is_encoder_decoder"}, mt == "m2m_100");
    const bool dec_stack = encdec && L.layer_prefix.find("decoder.") != std::string::npos;
    if (encdec && mt != "m2m_100") {
        fail("encoder-decoder model_type '" + mt + "' is not supported (M2M100 / NLLB are)");
    }

    a.layers = L.layers;
    a.hidden = cfg.integer({"hidden_size", "n_embd", "d_model", "dim"}, 0);
    a.n_q = encdec ? cfg.integer({dec_stack ? "decoder_attention_heads" : "encoder_attention_heads"}, 0)
                   : cfg.integer({"num_attention_heads", "n_head", "num_heads", "n_heads"}, 0);
    a.n_kv = cfg.integer({"num_key_value_heads", "num_kv_heads", "n_kv_heads"}, a.n_q);
    a.head_dim = cfg.integer({"head_dim"}, a.n_q > 0 ? a.hidden / a.n_q : 0);
    a.intermediate = encdec ? cfg.integer({dec_stack ? "decoder_ffn_dim" : "encoder_ffn_dim"}, 4 * a.hidden)
                            : cfg.integer({"intermediate_size", "n_inner", "ffn_dim"}, 4 * a.hidden);
    a.vocab_size = cfg.integer({"vocab_size", "n_vocab"}, 0);
    a.eps = static_cast<float>(cfg.num({"rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_eps", "norm_epsilon"},
                                       encdec ? 1e-5 : 1e-6));
    a.max_positions = cfg.integer({"max_position_embeddings", "n_positions", "n_ctx"}, 0);
    if (a.hidden <= 0 || a.n_q <= 0 || a.head_dim <= 0) {
        fail("config lacks hidden_size / num_attention_heads");
    }
    if (a.n_q % a.n_kv != 0) fail("num_key_value_heads must divide num_attention_heads");

    // Model-level tensors.
    roots[0] = find_root(t, L, {"embed_tokens", "wte", "embed_in", "embeddings.word_embeddings", "tok_embeddings",
                                "word_embeddings", "shared"});
    roots[1] = find_root(t, L, {"wpe", "embeddings.position_embeddings", "embed_positions"});
    roots[2] = find_root(t, L, {"norm", "ln_f", "final_layer_norm", "final_layernorm", "embedding_norm"});
    if (encdec && roots[2].empty() && t.find(L.base + "layer_norm.weight")) roots[2] = L.base + "layer_norm";
    roots[3] = find_root(t, L, {"embeddings.LayerNorm", "embeddings.layer_norm", "embed_layer_norm"});
    if (roots[0].empty()) fail("no token embedding tensor found");
    a.final_norm = !roots[2].empty();
    a.embed_norm = !roots[3].empty();
    a.token_types = !find_root(t, L, {"embeddings.token_type_embeddings"}).empty();

    a.has_lm_head = t.find("lm_head.weight") != nullptr || t.find("embed_out.weight") != nullptr;
    a.tied_lm_head = !a.has_lm_head;
    const bool head_wanted = a.architecture.find("ForCausalLM") != std::string::npos;
    if (head_wanted && a.tied_lm_head && !cfg.flag({"tie_word_embeddings"}, true)) {
        fail("tie_word_embeddings is false but the checkpoint has no lm_head.weight");
    }

    // Causal vs encoder: the declared head first, then the family.
    const std::string& arch = a.architecture;
    if (arch.find("ForCausalLM") != std::string::npos || arch.find("LMHeadModel") != std::string::npos) {
        a.causal = true;
    } else if (bert_like || arch.find("ForMaskedLM") != std::string::npos ||
               arch.find("ForSequenceClassification") != std::string::npos) {
        a.causal = false;
    }
    if (encdec) a.causal = dec_stack;
    if (opts.bidirectional) a.causal = false;
    a.cross_attn = !L.suffix[R_XQ].empty();
    if (a.cross_attn && (L.suffix[R_XK].empty() || L.suffix[R_XV].empty() || L.suffix[R_XO].empty())) {
        fail("cross-attention without k/v/out projections");
    }

    // Norms: a bias makes LayerNorm.
    auto any_bias = [&](Role r) { return L.has_bias[r]; };
    const bool layer_norm = any_bias(R_ATTN_NORM) || any_bias(R_MLP_NORM) || any_bias(R_ATTN_RES_NORM) ||
                            any_bias(R_POST_ATTN) || (a.final_norm && t.find(roots[2] + ".bias"));
    a.norm = layer_norm ? NormKind::Layer : NormKind::RMS;
    // llama.cpp's converter folds Gemma's + 1 into a GGUF's gains.
    a.norm_plus_one = gemma && t.gguf_arch.empty();

    // Placement.
    if (!L.suffix[R_ATTN_RES_NORM].empty()) {
        a.placement = Placement::Post;
    } else if (!L.suffix[R_PRE_FF].empty() || !L.suffix[R_POST_FF].empty()) {
        a.placement = Placement::Sandwich;
    } else {
        a.placement = Placement::Pre;
    }

    // MLP.
    a.gated = !L.suffix[R_GATE].empty() || !L.suffix[R_GATE_UP].empty();
    if (a.gated && (L.suffix[R_DOWN].empty() || (L.suffix[R_UP].empty() && L.suffix[R_GATE_UP].empty()))) {
        fail("gated MLP without up/down projections");
    }
    if (!a.gated && (L.suffix[R_FC1].empty() || L.suffix[R_FC2].empty())) fail("no MLP projections found");
    a.act = parse_act(cfg.str({"hidden_act", "hidden_activation", "activation_function", "hidden_activation_fn"},
                              a.gated ? "silu" : "gelu"));
    if (gemma) a.act = Act::GeluTanh;  // Gemma's checkpoints say "gelu" and mean the tanh form
    a.mlp_bias = L.has_bias[R_FC1] || L.has_bias[R_UP] || L.has_bias[R_GATE] || L.has_bias[R_DOWN];

    // Attention.
    if (L.suffix[R_QKV].empty() && (L.suffix[R_Q].empty() || L.suffix[R_K].empty() || L.suffix[R_V].empty())) {
        fail("no q/k/v projections found");
    }
    if (L.suffix[R_O].empty()) fail("no attention output projection found");
    a.qk_norm = !L.suffix[R_Q_NORM].empty();
    a.attn_bias = L.has_bias[R_Q] || L.has_bias[R_QKV];
    a.out_bias = L.has_bias[R_O];

    // Positions.
    if (mt == "m2m_100") {
        // Sinusoidal, from pad + 1; the embeddings scaled by sqrt(d_model).
        a.pos = PosKind::Sinusoidal;
        a.position_offset = cfg.integer({"pad_token_id"}, 1) + 1;
        if (a.max_positions <= 0) a.max_positions = 1024;
        if (cfg.flag({"scale_embedding"}, false)) a.embed_scale = std::sqrt(static_cast<float>(a.hidden));
    } else if (!roots[1].empty()) {
        a.pos = PosKind::Learned;
        if (mt == "roberta" || mt == "xlm-roberta" || mt == "camembert") {
            a.position_offset = cfg.integer({"pad_token_id"}, 1) + 1;
        }
    } else {
        a.pos = PosKind::Rope;
        a.rope_theta = static_cast<float>(cfg.num({"rope_theta", "rotary_emb_base"}, 10000.0));
        if (cfg.num({"partial_rotary_factor", "rotary_pct"}, 1.0) < 1.0) fail("partial rotary is not supported");
        if (cfg.get({"rope_local_base_freq"})) fail("a second rope theta for local layers is not supported");
        if (const json::Value* rs = cfg.get({"rope_scaling"}); rs && rs->is_object()) {
            std::string type;
            if (const json::Value* v = rs->find("rope_type")) type = v->as_string();
            else if (const json::Value* v2 = rs->find("type")) type = v2->as_string();
            if (type == "default") type.clear();
            if (!type.empty() && type != "linear" && type != "llama3") fail("rope_scaling '" + type + "' is not supported");
            a.rope_scaling = type;
        }
        if (a.head_dim % 2) fail("odd head_dim with RoPE");
    }

    // Gemma family facts.
    if (gemma) {
        a.embed_scale = std::sqrt(static_cast<float>(a.hidden));
        const double qpas = cfg.num({"query_pre_attn_scalar"}, a.head_dim);
        a.query_scale = static_cast<float>(std::sqrt(static_cast<double>(a.head_dim) / qpas));
    }
    a.attn_softcap = static_cast<float>(cfg.num({"attn_logit_softcapping"}, 0.0));
    a.final_softcap = static_cast<float>(cfg.num({"final_logit_softcapping"}, 0.0));
    a.sliding_window = cfg.integer({"sliding_window"}, 0);
    a.layer_window.assign(static_cast<std::size_t>(a.layers), 0);
    if (a.sliding_window > 0) {
        const json::Value* lt = cfg.get({"layer_types"});
        const int pattern = cfg.integer({"sliding_window_pattern"}, 0);
        for (int i = 0; i < a.layers; ++i) {
            bool sliding;
            if (lt && lt->is_array()) {
                sliding = lt->as_array()[static_cast<std::size_t>(i)].as_string() == "sliding_attention";
            } else if (mt == "gemma2") {
                sliding = i % 2 == 0;
            } else if (pattern > 0) {
                sliding = (i + 1) % pattern != 0;
            } else {
                sliding = cfg.flag({"use_sliding_window"}, mt == "mistral");
            }
            a.layer_window[static_cast<std::size_t>(i)] = sliding ? a.sliding_window : 0;
        }
    }
    a.layer_prefix = L.layer_prefix;
    return a;
}

// ─── weights ───────────────────────────────────────────────────────────────

struct Norm {
    bt::Tensor gamma, beta;  // beta empty for RMS
    bool present() const { return gamma.size() > 0; }
};

struct Lin {
    bt::Tensor W, b;
    const bt::Tensor* bias() const { return b.size() > 0 ? &b : nullptr; }
};

struct LayerW {
    Norm attn_in, attn_out, attn_res, mlp_in, mlp_out, mlp_res;
    Lin q, k, v, o;
    Norm q_norm, k_norm;
    Lin gate, up, down, fc1, fc2;
    Norm x_in;           // cross-attention: its input norm and projections
    Lin xq, xk, xv, xo;
    int window = 0;
};

st::Dtype st_dtype(bt::Dtype d) {
    switch (d) {
        case bt::Dtype::FP32: return st::Dtype::F32;
        case bt::Dtype::FP16: return st::Dtype::F16;
        case bt::Dtype::BF16: return st::Dtype::BF16;
        default: return st::Dtype::Unknown;
    }
}

bt::Tensor gather(const bt::Tensor& m, const std::vector<int32_t>& order) {
    const bt::Tensor idx = bt::Tensor::from_raw_bytes_on(m.device, order.data(), static_cast<int>(order.size()), 1,
                                                         bt::Dtype::INT32, order.size() * sizeof(int32_t));
    bt::Tensor out;
    bt::gather_rows(m, idx, out);
    return out;
}

class Loader {
public:
    Loader(const Tensors& t, bt::Dtype dt, bool transposed) : t_(t), dt_(dt), transposed_(transposed) {}

    const Entry& view(const std::string& n) const {
        const Entry* e = t_.find(n);
        if (!e) fail("missing tensor '" + n + "'");
        return *e;
    }

    // A (rows, cols) matrix. Dense tensors land at the compute dtype; a
    // quantized one keeps its dtype when `keep_quant` (a matmul weight) and is
    // dequantized otherwise. Conv1D checkpoints (GPT-2) store linears as
    // (in, out): `transpose` flips them on the host.
    bt::Tensor mat(const std::string& n, int rows, int cols, bool transpose = false, bool keep_quant = false) const {
        const Entry& e = view(n);
        check(e, n, rows, cols);
        bt::Tensor out;
        if (e.quant()) {
            gg::upload_raw(*e.gv, rows, cols, out);
            if (!keep_quant) out = dequant(out, n);
            return out;
        }
        if (transpose && transposed_) {
            const std::vector<float> src = host_f32(e);
            std::vector<float> tr(src.size());
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    tr[static_cast<std::size_t>(r) * cols + c] = src[static_cast<std::size_t>(c) * rows + r];
            bt::Tensor f = bt::Tensor::from_host_on(bt::default_device(), tr.data(), rows, cols);
            bt::cast(f, out, dt_);
            return out;
        }
        st::upload_as(st_view(e), rows, cols, dt_, out);
        return out;
    }

    // Rows `sel` of the (rows, cols) matrix `n`, in that order: a slice of a
    // fused projection, RoPE's row permutation, or both.
    bt::Tensor mat_rows(const std::string& n, int rows, int cols, const std::vector<int32_t>& sel,
                        bool transpose = false, bool keep_quant = false) const {
        const Entry& e = view(n);
        check(e, n, rows, cols);
        if (e.quant() && keep_quant) {
            // A quantized row is a contiguous run of whole blocks.
            const std::size_t bpr = bt::dtype_storage_bytes(e.gv->dtype, cols);
            std::vector<uint8_t> bytes(bpr * sel.size());
            for (std::size_t i = 0; i < sel.size(); ++i)
                std::memcpy(bytes.data() + i * bpr, e.gv->data + static_cast<std::size_t>(sel[i]) * bpr, bpr);
            return bt::Tensor::from_raw_bytes_on(bt::default_device(), bytes.data(), static_cast<int>(sel.size()),
                                                 cols, e.gv->dtype, bytes.size());
        }
        bool identity = static_cast<int>(sel.size()) == rows;
        for (std::size_t i = 0; identity && i < sel.size(); ++i) identity = sel[i] == static_cast<int32_t>(i);
        bt::Tensor full = mat(n, rows, cols, transpose, false);
        return identity ? full : gather(full, sel);
    }

    // A vector (gain / bias) as (n, 1), optionally + 1 (Gemma's norms).
    bt::Tensor vec(const std::string& n, int len, float add = 0.0f) const {
        if (add == 0.0f) return mat(n, len, 1);
        std::vector<float> h = host_f32(view(n));
        for (float& x : h) x += add;
        bt::Tensor f = bt::Tensor::from_host_on(bt::default_device(), h.data(), len, 1), out;
        bt::cast(f, out, dt_);
        return out;
    }

    static std::vector<float> host_f32(const Entry& e) {
        if (e.quant()) fail("tensor '" + e.name() + "' is quantized where a dense one is needed");
        const st::TensorView v = st_view(e);
        const std::size_t n = static_cast<std::size_t>(v.numel());
        std::vector<float> h(n);
        if (v.dtype == st::Dtype::F32) {
            std::memcpy(h.data(), v.data, n * sizeof(float));
        } else if (v.dtype == st::Dtype::F16 || v.dtype == st::Dtype::BF16) {
            const auto* s = reinterpret_cast<const uint16_t*>(v.data);
            const bool f16 = v.dtype == st::Dtype::F16;
            for (std::size_t i = 0; i < n; ++i) h[i] = f16 ? bt::fp16_bits_to_fp32(s[i]) : bt::bf16_bits_to_fp32(s[i]);
        } else {
            fail("tensor '" + v.name + "' has an unsupported dtype");
        }
        return h;
    }

private:
    static void check(const Entry& e, const std::string& n, int rows, int cols) {
        if (e.numel() != static_cast<int64_t>(rows) * cols) {
            fail("tensor '" + n + "' has " + std::to_string(e.numel()) + " elements, expected " +
                 std::to_string(rows) + "x" + std::to_string(cols));
        }
    }

    // A dense entry as a safetensors view (a GGUF tensor's bytes are the same).
    static st::TensorView st_view(const Entry& e) {
        if (e.sv) return *e.sv;
        st::TensorView v;
        v.name = e.gv->name;
        v.dtype = st_dtype(e.gv->dtype);
        if (v.dtype == st::Dtype::Unknown) fail("GGUF tensor '" + e.gv->name + "' has an unsupported dtype");
        v.shape = e.shape;
        v.data = e.gv->data;
        v.nbytes = e.gv->nbytes;
        return v;
    }

    bt::Tensor dequant(const bt::Tensor& raw, const std::string& n) const {
        bt::Tensor f16;
        switch (raw.dtype) {
            case bt::Dtype::Q8_0: bt::dequant_q8_0_to_fp16(raw, f16); break;
            case bt::Dtype::Q4_K: bt::dequant_q4k_to_fp16(raw, f16); break;
            case bt::Dtype::Q6_K: bt::dequant_q6k_to_fp16(raw, f16); break;
            default: fail("tensor '" + n + "': no dequantization for its type (Q4_K / Q6_K / Q8_0 are)");
        }
        if (dt_ == bt::Dtype::FP16) return f16;
        bt::Tensor out;
        bt::cast(f16, out, dt_);
        return out;
    }

    const Tensors& t_;
    bt::Dtype dt_;
    bool transposed_;
};

// Rows [r0, r0 + n) of a row-major matrix as their own tensor.
bt::Tensor row_slice(const bt::Tensor& m, int r0, int n) {
    bt::Tensor out = bt::Tensor::empty_on(m.device, n, m.cols, m.dtype);
    bt::copy_d2d(m, r0 * m.cols, out, 0, n * m.cols);
    return out;
}

bt::Tensor idx_tensor(const int32_t* ids, int n, bt::Device dev) {
    return bt::Tensor::from_raw_bytes_on(dev, ids, n, 1, bt::Dtype::INT32, static_cast<std::size_t>(n) * sizeof(int32_t));
}

bt::Tensor row_view(const bt::Tensor& t, int r0, int n) {
    return bt::Tensor::view(t.device,
                            static_cast<char*>(t.data) + static_cast<std::size_t>(r0) * t.cols *
                                                             static_cast<std::size_t>(bt::dtype_size_bytes(t.dtype)),
                            n, t.cols, t.dtype);
}

}  // namespace

// ─── Arch::describe ────────────────────────────────────────────────────────

std::string Arch::describe() const {
    std::ostringstream o;
    o << (model_type.empty() ? "?" : model_type) << (architecture.empty() ? "" : " (" + architecture + ")") << ": "
      << (causal ? "causal decoder" : "bidirectional encoder") << ", " << layers << " layers, hidden " << hidden
      << ", " << n_q << " q / " << n_kv << " kv heads of " << head_dim << ", vocab " << vocab_size << "\n";
    o << "  norm " << (norm == NormKind::RMS ? "RMSNorm" : "LayerNorm") << (norm_plus_one ? " (1 + w)" : "")
      << ", eps " << eps << ", "
      << (placement == Placement::Pre ? "pre-norm" : placement == Placement::Sandwich ? "sandwich norms" : "post-norm")
      << (embed_norm ? ", embedding norm" : "") << (final_norm ? ", final norm" : "") << "\n";
    o << "  mlp " << (gated ? "gated " : "") << act_name(act) << ", " << intermediate << " wide"
      << (mlp_bias ? ", biased" : "") << "\n";
    o << "  attention " << (attn_bias ? "q/k/v biases, " : "") << (out_bias ? "output bias, " : "")
      << (qk_norm ? "qk-norm, " : "");
    if (pos == PosKind::Rope) o << "rope theta " << rope_theta << (rope_scaling.empty() ? "" : " (" + rope_scaling + ")");
    else if (pos == PosKind::Learned || pos == PosKind::Sinusoidal)
        o << (pos == PosKind::Learned ? "learned" : "sinusoidal") << " positions"
          << (position_offset ? " from " + std::to_string(position_offset) : "");
    if (cross_attn) o << ", cross-attention";
    if (query_scale != 1.0f) o << ", q scale " << query_scale;
    if (attn_softcap > 0) o << ", softcap " << attn_softcap;
    if (sliding_window > 0) {
        int n = 0;
        for (int w : layer_window) n += w > 0;
        o << ", sliding window " << sliding_window << " on " << n << " layers";
    }
    o << "\n  embeddings" << (embed_scale != 1.0f ? " scaled" : "") << (token_types ? ", token types" : "")
      << ", lm head " << (has_lm_head ? "separate" : "tied") << (final_softcap > 0 ? ", final softcap" : "") << "\n";
    return o.str();
}

// ─── the model ─────────────────────────────────────────────────────────────

// The buffers a forward computes in. A captured step owns its own (its graph
// holds their addresses), apart from the prefill's, which grow with L.
struct Scratch {
    bt::Tensor ids_dev, pos_idx, h, x, q, k, v, qn, kn, attn, head, proj, gate, up, tmp, logits;
    bt::Tensor cos_step, sin_step;
};

struct GraphStep {
    int cap = 0, rows = 1;
    bool captured = false;
    bt::CudaGraph graph;
    bt::Tensor stage;           // idx_tok .. d_len view it
    bt::Tensor idx_tok, idx_row, idx_pos, d_len, mask, ones;
    bool use_len = true;
    int mask_len = -1;
    Scratch w;
};

// A sequence's (or `beams` hypotheses') KV cache, scratch and captured steps.
struct State::Impl {
    // One buffer of every layer's K and V; K[i] / V[i] view its rows as
    // (beams * max_seq, n_kv * head_dim), hypothesis b's rows from b * max_seq.
    bt::Tensor kv, moved;
    std::vector<bt::Tensor> K, V;
    int max_seq = 0, cache_len = 0, beams = 1;
    std::vector<bt::Tensor> XK, XV;  // cross-attention memory, per layer (M, n_kv * head_dim)
    int mem_len = 0;
    const void* mem_ptr = nullptr;
    std::vector<std::unique_ptr<GraphStep>> graphs;  // the captured step of n rows, at [n - 1]
    GraphStep* graph = nullptr;                       // the one a step runs
    Scratch main;                                     // the prefill / encode buffers
};

State::State() : impl_(std::make_unique<Impl>()) {}
State::~State() = default;
State::State(State&&) noexcept = default;
State& State::operator=(State&&) noexcept = default;
int State::len() const { return impl_->cache_len; }
int State::capacity() const { return impl_->max_seq; }
int State::beams() const { return impl_->beams; }

struct Model::Impl {
    using S = State::Impl;

    Arch a;
    bt::Dtype dt = bt::Dtype::FP32;
    bt::Device dev;

    bt::Tensor embed, pos_embed, type_row, lm_head, logits_bias;
    Norm embed_norm, final_norm;
    std::vector<LayerW> layers;
    float q_scale = 1.0f;  // a query scale left to run time (its weights are quantized)

    // rope tables over positions [0, rope_cap): (cap, head_dim / 2) FP32.
    // They grow under the lock; replaced tables stay alive, as another
    // State's forward may be reading them.
    std::vector<float> inv_freq;
    bt::Tensor cos_all, sin_all;
    std::vector<bt::Tensor> old_tables;
    int rope_cap = 0;
    std::mutex rope_mu;

    void ensure_rope(int n) {
        if (a.pos != PosKind::Rope) return;
        std::lock_guard<std::mutex> lk(rope_mu);
        if (n <= rope_cap) return;
        n = std::max(n, 2 * rope_cap);
        const int half = a.head_dim / 2;
        std::vector<float> c(static_cast<std::size_t>(n) * half), s(c.size());
        for (int p = 0; p < n; ++p)
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(p) * inv_freq[static_cast<std::size_t>(i)];
                c[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
                s[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
            }
        if (cos_all.size()) {
            old_tables.push_back(std::move(cos_all));
            old_tables.push_back(std::move(sin_all));
        }
        cos_all = bt::Tensor::from_host_on(dev, c.data(), n, half);
        sin_all = bt::Tensor::from_host_on(dev, s.data(), n, half);
        rope_cap = n;
    }

    void norm(const bt::Tensor& X, const Norm& n, bt::Tensor& Y) const {
        if (a.norm == NormKind::RMS) bt::rms_norm_forward(X, n.gamma, a.eps, Y);
        else brolm::detail::layernorm_batched(X, n.gamma, n.beta, Y, a.eps);
    }

    void headnorm(const bt::Tensor& X, int heads, const Norm& n, bt::Tensor& Y) const {
        const bt::Tensor xv = bt::Tensor::view(X.device, X.data, X.rows * heads, a.head_dim, X.dtype);
        const int rows = X.rows;
        norm(xv, n, Y);
        Y.rows = rows;
        Y.cols = heads * a.head_dim;
    }

    void act(bt::Tensor& t) const {
        switch (a.act) {
            case Act::SiLU: bt::silu_forward(t, t); break;
            case Act::GeluTanh: bt::gelu_forward(t, t); break;
            case Act::GeluExact: bt::gelu_exact_forward(t, t); break;
            case Act::ReLU: bt::relu_forward(t, t); break;
        }
    }

    static void lin(const Lin& l, const bt::Tensor& X, bt::Tensor& Y) {
        brolm::detail::linear_batched(l.W, l.bias(), X, Y);
    }

    // How each forward finds positions and writes / reads the KV cache.
    enum class Mode { Prefill, Step, Encode };

    // w.h holds the L embedded rows. Runs the stack; afterwards w.x holds
    // the final hidden states (normed when the model has a final norm). In
    // Step mode the L rows are hypotheses 0..L-1, one token each.
    void stack(S& s, Scratch& w, int L, Mode mode) {
        const int HD = a.head_dim;
        bt::Tensor cos_t, sin_t;
        if (a.pos == PosKind::Rope) {
            if (mode == Mode::Step) {
                cos_t = w.cos_step; sin_t = w.sin_step;
            } else {
                const int off = mode == Mode::Prefill ? s.cache_len : 0;
                ensure_rope(off + L);
                std::lock_guard<std::mutex> lk(rope_mu);
                cos_t = row_view(cos_all, off, L);
                sin_t = row_view(sin_all, off, L);
            }
        }

        bt::Tensor &h = w.h, &x = w.x, &tmp = w.tmp, &q = w.q, &k = w.k, &v = w.v, &attn = w.attn,
                   &proj = w.proj, &gate = w.gate;
        bool x_ready = false;  // x already holds the next sublayer's normed input
        auto input = [&](const Norm& in) -> const bt::Tensor& {
            if (!in.present()) return h;
            if (!x_ready) norm(h, in, x);
            x_ready = false;
            return x;
        };
        // Adds sublayer output `o` into the residual, norming as the layout
        // asks; fuses the add with the next RMS norm when nothing sits between.
        auto finish = [&](bt::Tensor& o, const Norm& out, const Norm& res, const Norm* next) {
            if (out.present()) {
                norm(o, out, tmp);
                std::swap(o, tmp);
            }
            if (res.present()) {
                bt::add_inplace(h, o);
                norm(h, res, tmp);
                std::swap(h, tmp);
                return;
            }
            if (next && next->present() && a.norm == NormKind::RMS) {
                bt::fused_residual_rmsnorm(h, o, next->gamma, a.eps, x);
                x_ready = true;
            } else {
                bt::add_inplace(h, o);
            }
        };

        for (std::size_t li = 0; li < layers.size(); ++li) {
            const LayerW& lw = layers[li];
            const bt::Tensor& xin = input(lw.attn_in);
            lin(lw.q, xin, q);
            lin(lw.k, xin, k);
            lin(lw.v, xin, v);
            if (q_scale != 1.0f) bt::scale_inplace(q, q_scale);
            bt::Tensor* qa = &q;
            bt::Tensor* ka = &k;
            if (a.qk_norm) {
                headnorm(q, a.n_q, lw.q_norm, w.qn);
                headnorm(k, a.n_kv, lw.k_norm, w.kn);
                qa = &w.qn;
                ka = &w.kn;
            }
            if (a.pos == PosKind::Rope) {
                bt::rope_apply(*qa, cos_t, sin_t, HD, a.n_q, *qa);
                bt::rope_apply(*ka, cos_t, sin_t, HD, a.n_kv, *ka);
            }
            switch (mode) {
                case Mode::Encode:
                    bt::flash_attention_gqa_forward(*qa, *ka, v, nullptr, a.n_q, a.n_kv, false, attn);
                    break;
                case Mode::Prefill:
                    bt::kv_cache_append(*ka, v, s.cache_len, s.K[li], s.V[li]);
                    bt::flash_attention_decode(*qa, s.K[li], s.V[li], s.cache_len + L, a.n_q, a.n_kv, attn,
                                               a.attn_softcap, lw.window);
                    break;
                case Mode::Step: {
                    // Hypothesis b: its token's k / v into its cache block,
                    // then its query over that block.
                    const GraphStep& g = *s.graph;
                    if (L > 1) brolm::detail::resize_like(attn, L, a.n_q * HD, dt, dev);
                    for (int b = 0; b < L; ++b) {
                        bt::Tensor kc = row_view(s.K[li], b * s.max_seq, s.max_seq);
                        bt::Tensor vc = row_view(s.V[li], b * s.max_seq, s.max_seq);
                        bt::scatter_rows(row_view(*ka, b, 1), g.idx_row, kc);
                        bt::scatter_rows(row_view(v, b, 1), g.idx_row, vc);
                        const bt::Tensor qb = row_view(*qa, b, 1);
                        bt::Tensor& o = L == 1 ? attn : w.head;
                        if (g.use_len) {
                            bt::flash_attention_decode_len(qb, kc, vc, static_cast<const int32_t*>(g.d_len.data),
                                                           a.n_q, a.n_kv, o);
                        } else {
                            bt::flash_attention_decode_masked(qb, kc, vc, static_cast<const float*>(g.mask.data),
                                                              a.n_q, a.n_kv, o, a.attn_softcap, lw.window);
                        }
                        if (L > 1) bt::copy_d2d(w.head, 0, attn, b * a.n_q * HD, a.n_q * HD);
                    }
                    break;
                }
            }
            lin(lw.o, attn, proj);
            finish(proj, lw.attn_out, lw.attn_res, a.cross_attn ? &lw.x_in : &lw.mlp_in);

            if (a.cross_attn) {
                const bt::Tensor& xc = input(lw.x_in);
                lin(lw.xq, xc, q);
                bt::flash_attention_gqa_forward(q, s.XK[li], s.XV[li], nullptr, a.n_q, a.n_kv, false, attn);
                lin(lw.xo, attn, proj);
                finish(proj, Norm{}, Norm{}, &lw.mlp_in);
            }

            const bt::Tensor& xm = input(lw.mlp_in);
            if (a.gated) {
                lin(lw.gate, xm, gate);
                lin(lw.up, xm, w.up);
                act(gate);
                bt::mul_inplace(gate, w.up);
                lin(lw.down, gate, proj);
            } else {
                lin(lw.fc1, xm, gate);
                act(gate);
                lin(lw.fc2, gate, proj);
            }
            const Norm* next = li + 1 < layers.size() ? &layers[li + 1].attn_in : &final_norm;
            finish(proj, lw.mlp_out, lw.mlp_res, next);
        }
        if (!x_ready) {
            if (final_norm.present()) norm(h, final_norm, x);
            else x = h.clone();
        }
    }

    // w.h holds L raw embedding rows: scale them and add positions / token
    // types / the embedding norm, positions from `pos0` (Step mode reads the
    // one position its rows share from the graph's idx_pos).
    void embed_finish(S& s, Scratch& w, int L, Mode mode, int pos0) const {
        if (a.embed_scale != 1.0f) bt::scale_inplace(w.h, a.embed_scale);
        if (a.pos == PosKind::Learned || a.pos == PosKind::Sinusoidal) {
            if (mode == Mode::Step) {
                bt::gather_rows(pos_embed, s.graph->idx_pos, w.tmp);
                bt::add_row_bias_inplace(w.h, w.tmp);
            } else {
                std::vector<int32_t> p(static_cast<std::size_t>(L));
                for (int i = 0; i < L; ++i) p[static_cast<std::size_t>(i)] = pos0 + i + a.position_offset;
                w.pos_idx = idx_tensor(p.data(), L, dev);
                bt::gather_rows(pos_embed, w.pos_idx, w.tmp);
                bt::add_inplace(w.h, w.tmp);
            }
        }
        if (a.token_types) bt::add_row_bias_inplace(w.h, type_row);
        if (a.embed_norm) {
            norm(w.h, embed_norm, w.tmp);
            std::swap(w.h, w.tmp);
        }
    }

    void embed_rows(S& s, const int32_t* ids, int L, Mode mode, int pos0) const {
        Scratch& w = s.main;
        w.ids_dev = idx_tensor(ids, L, dev);
        bt::embedding_lookup_forward(embed, static_cast<const int32_t*>(w.ids_dev.data), L, w.h);
        embed_finish(s, w, L, mode, pos0);
    }

    void head(Scratch& w, bool last_only, bt::Tensor& out) const {
        const int L = w.x.rows;
        const bt::Tensor src = last_only && L > 1 ? row_view(w.x, L - 1, 1) : w.x;
        brolm::detail::linear_batched(lm_head, nullptr, src, out);
        if (logits_bias.size()) bt::add_row_bias_inplace(out, logits_bias);
        if (a.final_softcap > 0.0f) {
            bt::scale_inplace(out, 1.0f / a.final_softcap);
            bt::tanh_forward(out, out);
            bt::scale_inplace(out, a.final_softcap);
        }
    }

    void check_memory(const S& s) const {
        if (a.cross_attn && s.mem_len == 0) fail("forward: a cross-attending decoder needs set_memory first");
    }

    bool has_table() const { return a.pos == PosKind::Learned || a.pos == PosKind::Sinusoidal; }

    void check_room(const S& s, int L) const {
        if (!a.causal) fail("forward: an encoder has no cache (use encode)");
        if (L <= 0) fail("forward: L must be positive");
        if (s.cache_len + L > s.max_seq) fail("forward: the cache is full (allocate_cache / make_state larger)");
        if (has_table() && s.cache_len + L > a.max_positions) fail("forward: past the model's positions");
    }

    // A prefill over the L rows in s.main.h (already embedded): the stack,
    // then the logits and the hidden states the caller asked for.
    void prefill(S& s, int L, bool last_only, bt::Tensor& logits_out, bt::Tensor* hidden) {
        check_memory(s);
        stack(s, s.main, L, Mode::Prefill);
        head(s.main, last_only, logits_out);
        if (hidden) *hidden = s.main.x.clone();
        s.cache_len += L;
    }

    // ── the step: one token for each of n hypotheses, captured on CUDA ──
    void step(S& s, const int32_t* tokens, int n, bt::Tensor& out) {
        check_memory(s);
        const int pos = s.cache_len;
        const int half = a.head_dim / 2;
        const bool capture = dev.type == bt::DeviceType::CUDA && bt::graph_capture_available(dev);
        const std::size_t at = static_cast<std::size_t>(n - 1);
        if (s.graphs.size() <= at) s.graphs.resize(at + 1);
        std::unique_ptr<GraphStep>& slot = s.graphs[at];
        if (!slot || slot->cap != s.max_seq) {
            auto g = std::make_unique<GraphStep>();
            g->cap = s.max_seq;
            g->rows = n;
            // The step's inputs, staged by one upload: n tokens, the cache
            // row, the position (+ offset), the attention length.
            g->stage = bt::Tensor::empty_on(dev, n + 3, 1, bt::Dtype::INT32);
            g->idx_tok = row_view(g->stage, 0, n);
            g->idx_row = row_view(g->stage, n, 1);
            g->idx_pos = row_view(g->stage, n + 1, 1);
            g->d_len = row_view(g->stage, n + 2, 1);
            bool any_window = false;
            for (const auto& l : layers) any_window |= l.window > 0;
            g->use_len = a.attn_softcap == 0.0f && !any_window && a.head_dim % 32 == 0 && a.head_dim <= 256;
            if (!g->use_len) {
                g->mask = bt::Tensor::zeros_on(dev, s.max_seq, 1, bt::Dtype::FP32);
                const float one = 1.0f;
                g->ones = bt::Tensor::from_host_on(dev, &one, 1, 1);
            }
            if (a.pos == PosKind::Rope) {
                ensure_rope(s.max_seq);
                brolm::detail::resize_like(g->w.cos_step, n, half, bt::Dtype::FP32, dev);
                brolm::detail::resize_like(g->w.sin_step, n, half, bt::Dtype::FP32, dev);
            }
            slot = std::move(g);
        }
        GraphStep& g = *slot;
        s.graph = &g;
        if (!g.use_len && g.mask_len != pos) {
            std::vector<float> m(static_cast<std::size_t>(g.cap), 0.0f);
            std::fill(m.begin(), m.begin() + pos, 1.0f);
            bt::Tensor hm = bt::Tensor::from_host_on(dev, m.data(), g.cap, 1);
            bt::copy_d2d(hm, 0, g.mask, 0, g.cap);
        }
        {
            std::vector<int32_t> in(tokens, tokens + n);
            in.push_back(pos);
            in.push_back(pos + a.position_offset);
            in.push_back(pos + 1);
            g.stage.copy_from_host_raw(in.data(), in.size() * sizeof(int32_t));
        }
        if (!g.use_len) bt::copy_d2d(g.ones, 0, g.mask, pos, 1);
        if (a.pos == PosKind::Rope) {
            std::lock_guard<std::mutex> lk(rope_mu);
            for (int b = 0; b < n; ++b) {
                bt::copy_d2d(cos_all, pos * half, g.w.cos_step, b * half, half);
                bt::copy_d2d(sin_all, pos * half, g.w.sin_step, b * half, half);
            }
        }
        auto body = [&] {
            bt::embedding_lookup_forward(embed, static_cast<const int32_t*>(g.idx_tok.data), n, g.w.h);
            embed_finish(s, g.w, n, Mode::Step, pos);
            stack(s, g.w, n, Mode::Step);
            head(g.w, false, g.w.logits);
        };
        if (!capture) {
            body();
        } else if (!g.captured) {
            body();  // sizes every buffer, and is this token's step
            bt::sync_all();
            bt::CudaGraphCapture cap;
            body();
            g.graph = cap.finish();
            g.captured = true;
        } else {
            g.graph.launch();
        }
        brolm::detail::resize_like(out, n, a.vocab_size, g.w.logits.dtype, dev);
        bt::copy_d2d(g.w.logits, 0, out, 0, n * a.vocab_size);
        s.cache_len += 1;
        g.mask_len = pos + 1;
    }

    // ── loading ──
    void build(const HfConfig& cfg, const Tensors& t, const LoadOptions& opts, Config& out_cfg);
};

void Model::Impl::build(const HfConfig& cfg, const Tensors& t, const LoadOptions& opts, Config& out_cfg) {
    const Layout L = read_layout(t, opts.stack);
    std::string roots[4];
    a = read_arch(cfg, t, L, roots, opts);
    dev = bt::default_device();
    dt = brolm::compute_dtype();
    if (opts.bf16 && dev.is_gpu()) dt = bt::Dtype::BF16;
    if (a.pos == PosKind::Rope) {
        inv_freq = inv_freqs(a, cfg);
        if (t.rope_freqs) {
            // llama.cpp stores Llama 3's frequency scaling as divisors.
            if (t.rope_freqs->dtype != bt::Dtype::FP32 || t.rope_freqs->numel != static_cast<int64_t>(inv_freq.size())) {
                fail("GGUF rope_freqs must be head_dim / 2 FP32 values");
            }
            const float* d = reinterpret_cast<const float*>(t.rope_freqs->data);
            for (std::size_t i = 0; i < inv_freq.size(); ++i) inv_freq[i] /= d[i];
        }
    }

    const bool conv1d = a.model_type == "gpt2";
    const Loader ld(t, dt, conv1d);
    const int H = a.hidden, HD = a.head_dim, QD = a.n_q * HD, KD = a.n_kv * HD, F = a.intermediate;
    const float plus = a.norm_plus_one ? 1.0f : 0.0f;

    auto load_norm = [&](const std::string& base, int len, Norm& n) {
        n.gamma = ld.vec(base + ".weight", len, plus);
        if (a.norm == NormKind::Layer) {
            if (t.find(base + ".bias")) n.beta = ld.vec(base + ".bias", len);
            else n.beta = bt::Tensor::zeros_on(dev, len, 1, dt);
        }
    };
    // Rows `sel` of the (total, in) projection `base` (and of its bias).
    auto load_lin = [&](const std::string& base, int total, int in, const std::vector<int32_t>& sel, Lin& l) {
        l.W = ld.mat_rows(base + ".weight", total, in, sel, /*transpose=*/true, /*keep_quant=*/true);
        if (t.find(base + ".bias")) l.b = ld.mat_rows(base + ".bias", total, 1, sel);
    };

    a.vocab_size = static_cast<int>(ld.view(roots[0] + ".weight").shape[0]);
    out_cfg.vocab_size = a.vocab_size;
    const std::string embed_name = roots[0] + ".weight";
    embed = ld.mat(embed_name, a.vocab_size, H);
    if (a.pos == PosKind::Learned) {
        const Entry& pv = ld.view(roots[1] + ".weight");
        pos_embed = ld.mat(roots[1] + ".weight", static_cast<int>(pv.shape[0]), H);
        a.max_positions = static_cast<int>(pv.shape[0]) - a.position_offset;
    } else if (a.pos == PosKind::Sinusoidal) {
        // M2M100's table: row p is [sin(p f_j) | cos(p f_j)], f_j = 10000^(-j / (half - 1)).
        const int rows = a.max_positions + a.position_offset, half = H / 2;
        const double step = std::log(10000.0) / std::max(1, half - 1);
        std::vector<float> tab(static_cast<std::size_t>(rows) * H, 0.0f);
        for (int p = 0; p < rows; ++p)
            for (int j = 0; j < half; ++j) {
                const double ang = p * std::exp(-j * step);
                tab[static_cast<std::size_t>(p) * H + j] = static_cast<float>(std::sin(ang));
                tab[static_cast<std::size_t>(p) * H + half + j] = static_cast<float>(std::cos(ang));
            }
        const bt::Tensor f = bt::Tensor::from_host_on(dev, tab.data(), rows, H);
        bt::cast(f, pos_embed, dt);
    }
    if (a.causal && t.find("final_logits_bias")) logits_bias = ld.mat("final_logits_bias", 1, a.vocab_size);
    if (a.token_types) {
        const std::string tt = find_root(t, L, {"embeddings.token_type_embeddings"}) + ".weight";
        type_row = row_slice(ld.mat(tt, static_cast<int>(ld.view(tt).shape[0]), H), 0, 1);
    }
    if (a.embed_norm) load_norm(roots[3], H, embed_norm);
    if (a.final_norm) load_norm(roots[2], H, final_norm);
    if (a.causal || a.has_lm_head) {
        const char* head_name = t.find("lm_head.weight") ? "lm_head.weight"
                                : t.find("embed_out.weight") ? "embed_out.weight" : nullptr;
        if (head_name) lm_head = ld.mat(head_name, a.vocab_size, H, false, /*keep_quant=*/true);
        else if (ld.view(embed_name).quant()) lm_head = ld.mat(embed_name, a.vocab_size, H, false, true);
        else lm_head = embed;
    }

    // RoPE's rotate_half order -> brotensor's interleaved pairs, except where
    // llama.cpp's converter already stored the pairs interleaved (its "llama"
    // rope: LLaMA / Mistral GGUFs).
    const bool rope = a.pos == PosKind::Rope;
    const bool interleaved = t.gguf_arch == "llama" || t.gguf_arch == "mistral3";
    const bool permute = rope && !interleaved;
    const std::vector<int32_t> q_perm = rope_rows(a.n_q, HD);
    const std::vector<int32_t> k_perm = rope_rows(a.n_kv, HD);
    const std::vector<int32_t> hd_perm = rope_rows(1, HD);

    layers.resize(static_cast<std::size_t>(a.layers));
    for (int i = 0; i < a.layers; ++i) {
        LayerW& lw = layers[static_cast<std::size_t>(i)];
        lw.window = a.layer_window[static_cast<std::size_t>(i)];
        const std::string p = L.layer_prefix + std::to_string(i) + ".";
        auto has = [&](Role r) { return !L.suffix[r].empty(); };
        auto nm = [&](Role r) { return p + L.suffix[r]; };

        // Norms by placement.
        if (has(R_ATTN_NORM)) load_norm(nm(R_ATTN_NORM), H, lw.attn_in);
        if (has(R_ATTN_RES_NORM)) load_norm(nm(R_ATTN_RES_NORM), H, lw.attn_res);
        if (has(R_MLP_RES_NORM)) load_norm(nm(R_MLP_RES_NORM), H, lw.mlp_res);
        if (a.placement == Placement::Sandwich) {
            if (has(R_POST_ATTN)) load_norm(nm(R_POST_ATTN), H, lw.attn_out);
            if (has(R_PRE_FF)) load_norm(nm(R_PRE_FF), H, lw.mlp_in);
            if (has(R_POST_FF)) load_norm(nm(R_POST_FF), H, lw.mlp_out);
        } else {
            if (has(R_POST_ATTN)) load_norm(nm(R_POST_ATTN), H, lw.mlp_in);
            if (has(R_MLP_NORM)) load_norm(nm(R_MLP_NORM), H, lw.mlp_in);
        }

        // Attention projections: separate, or one fused [q; k; v].
        const std::vector<int32_t>* qp = permute ? &q_perm : nullptr;
        const std::vector<int32_t>* kp = permute ? &k_perm : nullptr;
        if (has(R_QKV)) {
            const int T = QD + 2 * KD;
            load_lin(nm(R_QKV), T, H, rows_of(0, QD, qp), lw.q);
            load_lin(nm(R_QKV), T, H, rows_of(QD, KD, kp), lw.k);
            load_lin(nm(R_QKV), T, H, rows_of(QD + KD, KD), lw.v);
        } else {
            load_lin(nm(R_Q), QD, H, rows_of(0, QD, qp), lw.q);
            load_lin(nm(R_K), KD, H, rows_of(0, KD, kp), lw.k);
            load_lin(nm(R_V), KD, H, rows_of(0, KD), lw.v);
        }
        load_lin(nm(R_O), H, QD, rows_of(0, H), lw.o);
        if (a.cross_attn) {
            if (has(R_X_NORM)) load_norm(nm(R_X_NORM), H, lw.x_in);
            load_lin(nm(R_XQ), QD, H, rows_of(0, QD), lw.xq);
            load_lin(nm(R_XK), KD, H, rows_of(0, KD), lw.xk);
            load_lin(nm(R_XV), KD, H, rows_of(0, KD), lw.xv);
            load_lin(nm(R_XO), H, QD, rows_of(0, H), lw.xo);
        }
        if (a.qk_norm) {
            load_norm(nm(R_Q_NORM), HD, lw.q_norm);
            load_norm(nm(R_K_NORM), HD, lw.k_norm);
            if (permute) {
                for (Norm* n : {&lw.q_norm, &lw.k_norm}) {
                    n->gamma = gather(n->gamma, hd_perm);
                    if (n->beta.size()) n->beta = gather(n->beta, hd_perm);
                }
            }
        }
        if (a.query_scale != 1.0f) {
            // Fold the extra query scale into what q is last linear in; a
            // quantized q projection scales q at run time instead.
            if (a.qk_norm) {
                bt::scale_inplace(lw.q_norm.gamma, a.query_scale);
                if (lw.q_norm.beta.size()) bt::scale_inplace(lw.q_norm.beta, a.query_scale);
            } else if (bt::dtype_is_quant(lw.q.W.dtype)) {
                q_scale = a.query_scale;
            } else {
                bt::scale_inplace(lw.q.W, a.query_scale);
                if (lw.q.b.size()) bt::scale_inplace(lw.q.b, a.query_scale);
            }
        }

        // MLP.
        if (has(R_GATE_UP)) {
            load_lin(nm(R_GATE_UP), 2 * F, H, rows_of(0, F), lw.gate);
            load_lin(nm(R_GATE_UP), 2 * F, H, rows_of(F, F), lw.up);
            load_lin(nm(R_DOWN), H, F, rows_of(0, H), lw.down);
        } else if (a.gated) {
            load_lin(nm(R_GATE), F, H, rows_of(0, F), lw.gate);
            load_lin(nm(R_UP), F, H, rows_of(0, F), lw.up);
            load_lin(nm(R_DOWN), H, F, rows_of(0, H), lw.down);
        } else {
            load_lin(nm(R_FC1), F, H, rows_of(0, F), lw.fc1);
            load_lin(nm(R_FC2), H, F, rows_of(0, H), lw.fc2);
        }
    }
    bt::sync_all();
}

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;

const Arch& Model::arch() const { return impl_->a; }

namespace {

// The .gguf files of one model: `p` and, when its name says it is shard i of
// n ("-00001-of-00003.gguf"), its sibling shards.
std::vector<fs::path> gguf_shards(const fs::path& p) {
    const std::string name = p.filename().string();
    const std::size_t of = name.rfind("-of-");
    const std::size_t dash = of == std::string::npos ? std::string::npos : name.rfind('-', of - 1);
    if (dash == std::string::npos) return {p};
    const std::string stem = name.substr(0, dash + 1);
    const std::string tail = name.substr(of);
    std::vector<fs::path> out;
    for (const auto& e : fs::directory_iterator(p.parent_path())) {
        const std::string n = e.path().filename().string();
        if (starts_with(n, stem) && ends_with(n, tail)) out.push_back(e.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

std::unique_ptr<Model> Model::load(const std::string& path_s, const LoadOptions& opts) {
    bt::init();
    const fs::path path(path_s);
    Tensors t;

    fs::path gguf;
    if (fs::is_regular_file(path)) {
        if (path.extension() != ".gguf") fail(path.string() + " is neither a directory nor a .gguf file");
        gguf = path;
    } else if (!fs::exists(path / "config.json")) {
        std::vector<fs::path> found;
        for (const auto& e : fs::directory_iterator(path)) {
            const std::string n = e.path().filename().string();
            if (e.path().extension() == ".gguf" && !starts_with(n, "mmproj")) found.push_back(e.path());
        }
        if (found.empty()) fail("no config.json or .gguf in " + path.string());
        std::sort(found.begin(), found.end());
        gguf = found[0];
        if (gguf_shards(gguf).size() != found.size()) {
            fail(path.string() + " holds several .gguf models; name the file");
        }
    }

    if (!gguf.empty()) {
        for (const auto& s : gguf_shards(gguf)) t.gg_owned.push_back(gg::File::open(s.string()));
        std::vector<const gg::File*> ptrs;
        for (const auto& f : t.gg_owned) ptrs.push_back(&f);
        return load(ptrs, opts);
    }

    const HfConfig cfg = parse_config(read_file(path / "config.json"));
    std::vector<fs::path> paths;
    for (const auto& e : fs::directory_iterator(path)) {
        if (e.path().extension() == ".safetensors") paths.push_back(e.path());
    }
    if (paths.empty()) fail("no *.safetensors in " + path.string());
    std::sort(paths.begin(), paths.end());
    t.st_owned.reserve(paths.size());
    for (const auto& p : paths) t.st_owned.push_back(st::File::open(p.string()));
    for (const auto& f : t.st_owned) add_safetensors(t, f, "", opts.skip_prefixes);
    alias_gamma_beta(t);
    std::unique_ptr<Model> m(new Model());
    m->impl_->build(cfg, t, opts, m->config_);
    return m;
}

std::unique_ptr<Model> Model::load(const std::vector<const st::File*>& shards, const std::string& config_json,
                                   const std::string& prefix, const LoadOptions& opts) {
    bt::init();
    if (shards.empty()) fail("no safetensors shards");
    Tensors t;
    for (const st::File* f : shards) add_safetensors(t, *f, prefix, opts.skip_prefixes);
    alias_gamma_beta(t);
    std::unique_ptr<Model> m(new Model());
    m->impl_->build(parse_config(config_json), t, opts, m->config_);
    return m;
}

std::unique_ptr<Model> Model::load(const std::vector<const gg::File*>& shards, const LoadOptions& opts) {
    bt::init();
    if (shards.empty()) fail("no GGUF shards");
    Tensors t;
    t.gguf_arch = gguf_arch_of(*shards[0]);
    for (const gg::File* f : shards) add_gguf(t, *f);
    std::unique_ptr<Model> m(new Model());
    m->impl_->build(parse_config(gguf_config(*shards[0], t.gguf_arch)), t, opts, m->config_);
    return m;
}

// ── explicit states ──

State Model::make_state(int max_seq_len, int beams) const {
    const Impl& I = *impl_;
    if (max_seq_len < 0) fail("make_state: max_seq_len must be non-negative");
    if (beams < 1) fail("make_state: beams must be positive");
    if (max_seq_len > 0 && !I.a.causal) fail("make_state: an encoder has no cache");
    State s;
    State::Impl& S = *s.impl_;
    S.max_seq = max_seq_len;
    S.beams = beams;
    if (max_seq_len > 0) {
        const int kd = I.a.n_kv * I.a.head_dim;
        const int per = beams * max_seq_len;
        const int n = static_cast<int>(I.layers.size());
        S.kv = bt::Tensor::empty_on(I.dev, 2 * n * per, kd, I.dt);
        S.K.resize(I.layers.size());
        S.V.resize(I.layers.size());
        for (int i = 0; i < n; ++i) {
            S.K[static_cast<std::size_t>(i)] = row_view(S.kv, 2 * i * per, per);
            S.V[static_cast<std::size_t>(i)] = row_view(S.kv, (2 * i + 1) * per, per);
        }
    }
    return s;
}

void Model::truncate(State& s, int len) const {
    if (len < 0 || len > s.impl_->cache_len) fail("truncate: len out of range");
    s.impl_->cache_len = len;
}

void Model::reorder(State& s, const std::vector<int>& parent) const {
    const Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (static_cast<int>(parent.size()) > S.beams) fail("reorder: more hypotheses than beams");
    bool identity = true;
    for (std::size_t b = 0; b < parent.size(); ++b) {
        if (parent[b] < 0 || parent[b] >= S.beams) fail("reorder: parent out of range");
        identity = identity && parent[b] == static_cast<int>(b);
    }
    if (identity || S.cache_len == 0) return;
    // The cached rows [0, len) of each hypothesis that changes parent, in
    // every layer's K and V: gathered out first, then scattered into place,
    // so any permutation is safe. Two kernels, whatever the layer count.
    const int per = S.beams * S.max_seq;
    std::vector<int32_t> src, dst;
    for (int blk = 0; blk < 2 * static_cast<int>(I.layers.size()); ++blk) {
        for (std::size_t b = 0; b < parent.size(); ++b) {
            if (parent[b] == static_cast<int>(b)) continue;
            for (int r = 0; r < S.cache_len; ++r) {
                src.push_back(blk * per + parent[b] * S.max_seq + r);
                dst.push_back(blk * per + static_cast<int>(b) * S.max_seq + r);
            }
        }
    }
    const int n = static_cast<int>(src.size());
    bt::gather_rows(S.kv, idx_tensor(src.data(), n, I.dev), S.moved);
    bt::scatter_rows(S.moved, idx_tensor(dst.data(), n, I.dev), S.kv);
}

void Model::step_beams(State& s, const int32_t* tokens, int n, bt::Tensor& logits) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (n < 1 || n > S.beams) fail("step_beams: n must be in [1, beams]");
    I.check_room(S, 1);
    I.step(S, tokens, n, logits);
}

void Model::set_memory(State& s, const bt::Tensor& memory) const {
    const Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (!I.a.cross_attn) fail("set_memory: the model has no cross-attention");
    if (memory.cols != I.a.hidden || memory.rows <= 0) fail("set_memory: memory must be (M, hidden)");
    bt::Tensor m;
    if (memory.dtype == I.dt) m = memory;
    else bt::cast(memory, m, I.dt);
    S.XK.resize(I.layers.size());
    S.XV.resize(I.layers.size());
    for (std::size_t i = 0; i < I.layers.size(); ++i) {
        Impl::lin(I.layers[i].xk, m, S.XK[i]);
        Impl::lin(I.layers[i].xv, m, S.XV[i]);
    }
    // A captured step bakes the memory's length and address in.
    if (memory.rows != S.mem_len || S.XK[0].data != S.mem_ptr) {
        S.graphs.clear();
        S.graph = nullptr;
    }
    S.mem_len = memory.rows;
    S.mem_ptr = S.XK[0].data;
}

void Model::forward_last(State& s, const int32_t* ids, int L, bt::Tensor& logits) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    I.check_room(S, L);
    if (L == 1 && S.beams == 1 && I.dev.type == bt::DeviceType::CUDA && bt::graph_capture_available(I.dev)) {
        I.step(S, ids, 1, logits);
        return;
    }
    I.embed_rows(S, ids, L, Impl::Mode::Prefill, S.cache_len);
    I.prefill(S, L, true, logits, nullptr);
}

void Model::forward(State& s, const int32_t* ids, int L, bt::Tensor& logits, bt::Tensor* hidden) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    I.check_room(S, L);
    I.embed_rows(S, ids, L, Impl::Mode::Prefill, S.cache_len);
    I.prefill(S, L, false, logits, hidden);
}

void Model::forward_embeds(State& s, const bt::Tensor& embeds, int L, bt::Tensor& logits, bt::Tensor* hidden,
                           bool last_only) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    I.check_room(S, L);
    if (embeds.rows != L || embeds.cols != I.a.hidden) fail("forward_embeds: embeds must be (L, hidden)");
    if (embeds.dtype == I.dt) S.main.h = embeds.clone();
    else bt::cast(embeds, S.main.h, I.dt);
    I.embed_finish(S, S.main, L, Impl::Mode::Prefill, S.cache_len);
    I.prefill(S, L, last_only, logits, hidden);
}

void Model::encode(State& s, const int32_t* ids, int L, bt::Tensor& hidden) const {
    Impl& I = *impl_;
    State::Impl& S = *s.impl_;
    if (L <= 0) fail("encode: L must be positive");
    if (I.has_table() && L > I.a.max_positions) fail("encode: longer than the model's positions");
    I.embed_rows(S, ids, L, Impl::Mode::Encode, 0);
    I.stack(S, S.main, L, Impl::Mode::Encode);
    hidden = S.main.x.clone();
}

void Model::embed_tokens(const int32_t* ids, int L, bt::Tensor& out) const {
    const Impl& I = *impl_;
    if (L <= 0) fail("embed_tokens: L must be positive");
    const bt::Tensor d = idx_tensor(ids, L, I.dev);
    bt::embedding_lookup_forward(I.embed, static_cast<const int32_t*>(d.data), L, out);
}

// ── the model's own state ──

State& Model::own() {
    if (!own_) own_ = std::make_unique<State>(make_state(0));
    return *own_;
}

int Model::cache_len() const { return own_ ? own_->len() : 0; }

void Model::allocate_cache(int max_seq_len) {
    if (!impl_->a.causal) fail("allocate_cache: an encoder has no cache");
    if (max_seq_len <= 0) fail("allocate_cache: max_seq_len must be positive");
    if (own_ && own_->capacity() == max_seq_len) {
        own_->impl_->cache_len = 0;
        return;
    }
    own_ = std::make_unique<State>(make_state(max_seq_len));
}

void Model::reset_cache() { if (own_) own_->impl_->cache_len = 0; }
void Model::truncate_cache(int len) { truncate(own(), len); }
void Model::forward_last(const int32_t* ids, int L, bt::Tensor& logits) { forward_last(own(), ids, L, logits); }
void Model::forward(const int32_t* ids, int L, bt::Tensor& logits, bt::Tensor* hidden) {
    forward(own(), ids, L, logits, hidden);
}
void Model::forward_embeds(const bt::Tensor& embeds, int L, bt::Tensor& logits, bt::Tensor* hidden) {
    forward_embeds(own(), embeds, L, logits, hidden);
}
void Model::encode(const int32_t* ids, int L, bt::Tensor& hidden) { encode(own(), ids, L, hidden); }

}  // namespace brolm::hf
