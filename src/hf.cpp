#include "brolm/hf.h"

#include "brolm/detail/compute.h"
#include "brolm/detail/device.h"

#include "brotensor/cuda_graph.h"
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
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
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

HfConfig read_config(const fs::path& dir) {
    std::ifstream f(dir / "config.json", std::ios::binary);
    if (!f) fail("no config.json in " + dir.string());
    std::stringstream ss;
    ss << f.rdbuf();
    HfConfig c;
    c.root = json::parse(ss.str());
    if (const json::Value* t = c.root.find("text_config"); t && t->is_object() && !c.root.contains("hidden_size")) {
        c.text = t;
    }
    return c;
}

// ─── the checkpoint's tensors ──────────────────────────────────────────────

struct Tensors {
    std::vector<st::File> files;
    std::unordered_map<std::string, const st::TensorView*> by_name;

    const st::TensorView* find(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second;
    }
};

Tensors open_tensors(const fs::path& dir) {
    Tensors t;
    std::vector<fs::path> paths;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() == ".safetensors") paths.push_back(e.path());
    }
    if (paths.empty()) fail("no *.safetensors in " + dir.string());
    std::sort(paths.begin(), paths.end());
    t.files.reserve(paths.size());
    for (const auto& p : paths) t.files.push_back(st::File::open(p.string()));
    for (const auto& f : t.files) {
        for (const auto& v : f.tensors()) t.by_name.emplace(v.name, &v);
    }
    // TF-era checkpoints (the original BERTs) name a LayerNorm's gain and
    // shift gamma / beta.
    std::vector<std::pair<std::string, const st::TensorView*>> alias;
    for (const auto& [n, v] : t.by_name) {
        if (ends_with(n, ".gamma")) alias.emplace_back(n.substr(0, n.size() - 6) + ".weight", v);
        else if (ends_with(n, ".beta")) alias.emplace_back(n.substr(0, n.size() - 5) + ".bias", v);
    }
    for (const auto& [n, v] : alias) t.by_name.emplace(n, v);
    return t;
}

// ─── reading the layer layout ──────────────────────────────────────────────

// Every role a tensor inside a layer can play, with the suffixes (after the
// layer's "<prefix><N>.", before ".weight"/".bias") the families name it by.
enum Role {
    R_ATTN_NORM, R_Q, R_K, R_V, R_QKV, R_O, R_Q_NORM, R_K_NORM,
    R_POST_ATTN, R_PRE_FF, R_POST_FF, R_MLP_NORM,
    R_ATTN_RES_NORM, R_MLP_RES_NORM,
    R_GATE, R_UP, R_GATE_UP, R_DOWN, R_FC1, R_FC2,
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
        {R_MLP_NORM, {"ln_2", "ffn_norm", "norm2", "layer_norm2", "post_attention_norm"}},
        {R_ATTN_RES_NORM, {"attention.output.LayerNorm"}},
        {R_MLP_RES_NORM, {"output.LayerNorm"}},
        {R_GATE, {"mlp.gate_proj", "feed_forward.w1", "mlp.w1"}},
        {R_UP, {"mlp.up_proj", "feed_forward.w3", "mlp.w3"}},
        {R_GATE_UP, {"mlp.gate_up_proj"}},
        {R_DOWN, {"mlp.down_proj", "feed_forward.w2", "mlp.w2"}},
        {R_FC1, {"mlp.fc1", "intermediate.dense", "mlp.c_fc", "mlp.dense_h_to_4h", "mlp.fc_in"}},
        {R_FC2, {"mlp.fc2", "output.dense", "mlp.c_proj", "mlp.dense_4h_to_h", "mlp.fc_out"}},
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

// The run "<prefix><N>.<rest>" most tensors share is the layer stack.
Layout read_layout(const Tensors& t) {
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
    int best = 0;
    for (const auto& [p, n] : prefix_count) {
        if (n > best) { best = n; L.layer_prefix = p; }
    }
    L.layers = prefix_layers[L.layer_prefix];
    for (const char* c : containers) {
        if (ends_with(L.layer_prefix, c)) {
            L.base = L.layer_prefix.substr(0, L.layer_prefix.size() - std::strlen(c));
            break;
        }
    }
    // A BERT encoder nests the stack one level down: "bert.encoder.layer.".
    if (ends_with(L.base, "encoder.")) L.base = L.base.substr(0, L.base.size() - std::strlen("encoder."));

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
// interleaved pairs, over the first num_heads*head_dim rows.
std::vector<int32_t> rope_rows(int rows, int num_heads, int head_dim) {
    std::vector<int32_t> order(static_cast<std::size_t>(rows));
    for (int r = 0; r < rows; ++r) order[static_cast<std::size_t>(r)] = r;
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
    if (mt == "gpt_neox" || mt == "falcon" || mt == "bloom" || mt == "gptj" || mt == "phi") {
        fail("model_type '" + mt + "' (interleaved fused QKV / parallel residual / partial rotary) is not supported");
    }

    a.layers = L.layers;
    a.hidden = cfg.integer({"hidden_size", "n_embd", "d_model", "dim"}, 0);
    a.n_q = cfg.integer({"num_attention_heads", "n_head", "num_heads", "n_heads"}, 0);
    a.n_kv = cfg.integer({"num_key_value_heads", "num_kv_heads", "n_kv_heads"}, a.n_q);
    a.head_dim = cfg.integer({"head_dim"}, a.n_q > 0 ? a.hidden / a.n_q : 0);
    a.intermediate = cfg.integer({"intermediate_size", "n_inner", "ffn_dim"}, 4 * a.hidden);
    a.vocab_size = cfg.integer({"vocab_size", "n_vocab"}, 0);
    a.eps = static_cast<float>(cfg.num({"rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_eps", "norm_epsilon"}, 1e-6));
    a.max_positions = cfg.integer({"max_position_embeddings", "n_positions", "n_ctx"}, 0);
    if (a.hidden <= 0 || a.n_q <= 0 || a.head_dim <= 0 || a.vocab_size <= 0) {
        fail("config.json lacks hidden_size / num_attention_heads / vocab_size");
    }
    if (a.n_q % a.n_kv != 0) fail("num_key_value_heads must divide num_attention_heads");

    // Model-level tensors.
    roots[0] = find_root(t, L, {"embed_tokens", "wte", "embed_in", "embeddings.word_embeddings", "tok_embeddings",
                                "word_embeddings"});
    roots[1] = find_root(t, L, {"wpe", "embeddings.position_embeddings", "embed_positions"});
    roots[2] = find_root(t, L, {"norm", "ln_f", "final_layer_norm", "final_layernorm", "embedding_norm"});
    roots[3] = find_root(t, L, {"embeddings.LayerNorm", "embeddings.layer_norm", "embed_layer_norm"});
    if (roots[0].empty()) fail("no token embedding tensor found");
    a.final_norm = !roots[2].empty();
    a.embed_norm = !roots[3].empty();
    a.token_types = !find_root(t, L, {"embeddings.token_type_embeddings"}).empty();

    a.has_lm_head = t.find("lm_head.weight") != nullptr || t.find("embed_out.weight") != nullptr;
    a.tied_lm_head = !a.has_lm_head;

    // Causal vs encoder: the declared head first, then the family.
    const std::string& arch = a.architecture;
    if (arch.find("ForCausalLM") != std::string::npos || arch.find("LMHeadModel") != std::string::npos) {
        a.causal = true;
    } else if (bert_like || arch.find("ForMaskedLM") != std::string::npos ||
               arch.find("ForSequenceClassification") != std::string::npos) {
        a.causal = false;
    }
    if (opts.bidirectional) a.causal = false;

    // Norms: a bias makes LayerNorm.
    auto any_bias = [&](Role r) { return L.has_bias[r]; };
    const bool layer_norm = any_bias(R_ATTN_NORM) || any_bias(R_MLP_NORM) || any_bias(R_ATTN_RES_NORM) ||
                            any_bias(R_POST_ATTN) || (a.final_norm && t.find(roots[2] + ".bias"));
    a.norm = layer_norm ? NormKind::Layer : NormKind::RMS;
    a.norm_plus_one = gemma;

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
    if (!roots[1].empty()) {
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
    bt::Tensor K, V;  // cache
    int window = 0;
};

class Loader {
public:
    Loader(const Tensors& t, bt::Dtype dt, bool transposed) : t_(t), dt_(dt), transposed_(transposed) {}

    const st::TensorView& view(const std::string& n) const {
        const st::TensorView* v = t_.find(n);
        if (!v) fail("missing tensor '" + n + "'");
        return *v;
    }

    // A (rows, cols) matrix at the compute dtype. Conv1D checkpoints (GPT-2)
    // store linears as (in, out): `transpose` flips them on the host.
    bt::Tensor mat(const std::string& n, int rows, int cols, bool transpose = false) const {
        const st::TensorView& v = view(n);
        if (v.numel() != static_cast<int64_t>(rows) * cols) {
            fail("tensor '" + n + "' has " + std::to_string(v.numel()) + " elements, expected " +
                 std::to_string(rows) + "x" + std::to_string(cols));
        }
        bt::Tensor out;
        if (transpose && transposed_) {
            const std::vector<float> src = host_f32(v);
            std::vector<float> tr(src.size());
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    tr[static_cast<std::size_t>(r) * cols + c] = src[static_cast<std::size_t>(c) * rows + r];
            bt::Tensor f = bt::Tensor::from_host_on(bt::default_device(), tr.data(), rows, cols);
            bt::cast(f, out, dt_);
            return out;
        }
        st::upload_as(v, rows, cols, dt_, out);
        return out;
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

    static std::vector<float> host_f32(const st::TensorView& v) {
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

bt::Tensor gather(const bt::Tensor& m, const std::vector<int32_t>& order) {
    const bt::Tensor idx = bt::Tensor::from_raw_bytes_on(m.device, order.data(), static_cast<int>(order.size()), 1,
                                                         bt::Dtype::INT32, order.size() * sizeof(int32_t));
    bt::Tensor out;
    bt::gather_rows(m, idx, out);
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
    else if (pos == PosKind::Learned) o << "learned positions" << (position_offset ? " from " + std::to_string(position_offset) : "");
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

struct GraphStep {
    int cap = 0;
    bool captured = false;
    bt::CudaGraph graph;
    bt::Tensor ramp;            // 0 .. max(cap, vocab)
    bt::Tensor idx_tok, idx_row, idx_pos, d_len, mask, ones;
    bool use_len = true;
    int mask_len = -1;
};

struct Model::Impl {
    Arch a;
    bt::Dtype dt = bt::Dtype::FP32;
    bt::Device dev;

    bt::Tensor embed, pos_embed, type_row, lm_head;
    Norm embed_norm, final_norm;
    std::vector<LayerW> layers;

    // rope tables over positions [0, rope_cap): (cap, head_dim / 2) FP32
    std::vector<float> inv_freq;
    bt::Tensor cos_all, sin_all;
    int rope_cap = 0;

    int max_seq = 0, cache_len = 0;
    std::unique_ptr<GraphStep> graph;

    // scratch
    bt::Tensor ids_dev, pos_idx, h, x, q, k, v, qn, kn, attn, proj, gate, up, tmp, logits;

    void ensure_rope(int n) {
        if (a.pos != PosKind::Rope || n <= rope_cap) return;
        const int half = a.head_dim / 2;
        std::vector<float> c(static_cast<std::size_t>(n) * half), s(c.size());
        for (int p = 0; p < n; ++p)
            for (int i = 0; i < half; ++i) {
                const double ang = static_cast<double>(p) * inv_freq[static_cast<std::size_t>(i)];
                c[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
                s[static_cast<std::size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
            }
        cos_all = bt::Tensor::from_host_on(dev, c.data(), n, half);
        sin_all = bt::Tensor::from_host_on(dev, s.data(), n, half);
        rope_cap = n;
        graph.reset();  // its staged rows point into the old tables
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

    // h holds the L embedded rows. Runs the stack; afterwards `x` holds the
    // final hidden states (normed when the model has a final norm).
    void stack(int L, Mode mode) {
        const int HD = a.head_dim;
        bt::Tensor cos_t, sin_t;
        if (a.pos == PosKind::Rope) {
            if (mode == Mode::Step) {
                cos_t = cos_step; sin_t = sin_step;
            } else {
                const int off = mode == Mode::Prefill ? cache_len : 0;
                ensure_rope(off + L);
                cos_t = row_view(cos_all, off, L);
                sin_t = row_view(sin_all, off, L);
            }
        }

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
            LayerW& lw = layers[li];
            const bt::Tensor& xin = input(lw.attn_in);
            lin(lw.q, xin, q);
            lin(lw.k, xin, k);
            lin(lw.v, xin, v);
            bt::Tensor* qa = &q;
            bt::Tensor* ka = &k;
            if (a.qk_norm) {
                headnorm(q, a.n_q, lw.q_norm, qn);
                headnorm(k, a.n_kv, lw.k_norm, kn);
                qa = &qn;
                ka = &kn;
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
                    bt::kv_cache_append(*ka, v, cache_len, lw.K, lw.V);
                    bt::flash_attention_decode(*qa, lw.K, lw.V, cache_len + L, a.n_q, a.n_kv, attn, a.attn_softcap,
                                               lw.window);
                    break;
                case Mode::Step:
                    bt::scatter_rows(*ka, graph->idx_row, lw.K);
                    bt::scatter_rows(v, graph->idx_row, lw.V);
                    if (graph->use_len) {
                        bt::flash_attention_decode_len(*qa, lw.K, lw.V, static_cast<const int32_t*>(graph->d_len.data),
                                                       a.n_q, a.n_kv, attn);
                    } else {
                        bt::flash_attention_decode_masked(*qa, lw.K, lw.V, static_cast<const float*>(graph->mask.data),
                                                          a.n_q, a.n_kv, attn, a.attn_softcap, lw.window);
                    }
                    break;
            }
            lin(lw.o, attn, proj);
            finish(proj, lw.attn_out, lw.attn_res, &lw.mlp_in);

            const bt::Tensor& xm = input(lw.mlp_in);
            if (a.gated) {
                lin(lw.gate, xm, gate);
                lin(lw.up, xm, up);
                act(gate);
                bt::mul_inplace(gate, up);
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

    // h := the embeddings of the L tokens in ids_dev at positions from `pos0`
    // (Step mode reads the position from graph->idx_pos).
    void embed_rows(int L, Mode mode, int pos0) {
        bt::embedding_lookup_forward(embed, static_cast<const int32_t*>(ids_dev.data), L, h);
        if (a.embed_scale != 1.0f) bt::scale_inplace(h, a.embed_scale);
        if (a.pos == PosKind::Learned) {
            if (mode != Mode::Step) {
                std::vector<int32_t> p(static_cast<std::size_t>(L));
                for (int i = 0; i < L; ++i) p[static_cast<std::size_t>(i)] = pos0 + i + a.position_offset;
                pos_idx = idx_tensor(p.data(), L, dev);
            }
            bt::gather_rows(pos_embed, mode == Mode::Step ? graph->idx_pos : pos_idx, tmp);
            bt::add_inplace(h, tmp);
        }
        if (a.token_types) bt::add_row_bias_inplace(h, type_row);
        if (a.embed_norm) {
            norm(h, embed_norm, tmp);
            std::swap(h, tmp);
        }
    }

    void head(bool last_only, bt::Tensor& out) {
        const int L = x.rows;
        const bt::Tensor src = last_only && L > 1 ? row_view(x, L - 1, 1) : x;
        brolm::detail::linear_batched(lm_head, nullptr, src, out);
        if (a.final_softcap > 0.0f) {
            bt::scale_inplace(out, 1.0f / a.final_softcap);
            bt::tanh_forward(out, out);
            bt::scale_inplace(out, a.final_softcap);
        }
    }

    // ── the captured single-token step ──
    bt::Tensor cos_step, sin_step;

    bool step(int32_t token, bt::Tensor& out) {
        if (dev.type != bt::DeviceType::CUDA || !bt::graph_capture_available(dev)) return false;
        const int pos = cache_len;
        const int half = a.head_dim / 2;
        if (!graph || graph->cap != max_seq) {
            auto g = std::make_unique<GraphStep>();
            g->cap = max_seq;
            std::vector<int32_t> ramp(static_cast<std::size_t>(std::max(max_seq + a.position_offset + 1, a.vocab_size)));
            for (std::size_t i = 0; i < ramp.size(); ++i) ramp[i] = static_cast<int32_t>(i);
            g->ramp = idx_tensor(ramp.data(), static_cast<int>(ramp.size()), dev);
            g->idx_tok = bt::Tensor::empty_on(dev, 1, 1, bt::Dtype::INT32);
            g->idx_row = bt::Tensor::empty_on(dev, 1, 1, bt::Dtype::INT32);
            g->idx_pos = bt::Tensor::empty_on(dev, 1, 1, bt::Dtype::INT32);
            g->d_len = bt::Tensor::empty_on(dev, 1, 1, bt::Dtype::INT32);
            bool any_window = false;
            for (const auto& l : layers) any_window |= l.window > 0;
            g->use_len = a.attn_softcap == 0.0f && !any_window && a.head_dim % 32 == 0 && a.head_dim <= 256;
            if (!g->use_len) {
                g->mask = bt::Tensor::zeros_on(dev, max_seq, 1, bt::Dtype::FP32);
                const float one = 1.0f;
                g->ones = bt::Tensor::from_host_on(dev, &one, 1, 1);
            }
            if (a.pos == PosKind::Rope) {
                ensure_rope(max_seq);
                brolm::detail::resize_like(cos_step, 1, half, bt::Dtype::FP32, dev);
                brolm::detail::resize_like(sin_step, 1, half, bt::Dtype::FP32, dev);
            }
            graph = std::move(g);
        }
        GraphStep& g = *graph;
        if (!g.use_len && g.mask_len != pos) {
            std::vector<float> m(static_cast<std::size_t>(g.cap), 0.0f);
            std::fill(m.begin(), m.begin() + pos, 1.0f);
            bt::Tensor hm = bt::Tensor::from_host_on(dev, m.data(), g.cap, 1);
            bt::copy_d2d(hm, 0, g.mask, 0, g.cap);
        }
        bt::copy_d2d(g.ramp, token, g.idx_tok, 0, 1);
        bt::copy_d2d(g.ramp, pos, g.idx_row, 0, 1);
        bt::copy_d2d(g.ramp, pos + a.position_offset, g.idx_pos, 0, 1);
        bt::copy_d2d(g.ramp, pos + 1, g.d_len, 0, 1);
        if (!g.use_len) bt::copy_d2d(g.ones, 0, g.mask, pos, 1);
        if (a.pos == PosKind::Rope) {
            bt::copy_d2d(cos_all, pos * half, cos_step, 0, half);
            bt::copy_d2d(sin_all, pos * half, sin_step, 0, half);
        }
        auto body = [&] {
            bt::embedding_lookup_forward(embed, static_cast<const int32_t*>(g.idx_tok.data), 1, h);
            if (a.embed_scale != 1.0f) bt::scale_inplace(h, a.embed_scale);
            if (a.pos == PosKind::Learned) {
                bt::gather_rows(pos_embed, g.idx_pos, tmp);
                bt::add_inplace(h, tmp);
            }
            if (a.token_types) bt::add_row_bias_inplace(h, type_row);
            stack(1, Mode::Step);
            head(false, logits);
        };
        if (!g.captured) {
            body();  // sizes every buffer, and is this token's step
            bt::sync_all();
            bt::CudaGraphCapture cap;
            body();
            g.graph = cap.finish();
            g.captured = true;
        } else {
            g.graph.launch();
        }
        brolm::detail::resize_like(out, 1, a.vocab_size, logits.dtype, dev);
        bt::copy_d2d(logits, 0, out, 0, a.vocab_size);
        cache_len += 1;
        g.mask_len = pos + 1;
        return true;
    }
};

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;

const Arch& Model::arch() const { return impl_->a; }
int Model::cache_len() const { return impl_->cache_len; }

std::unique_ptr<Model> Model::load(const std::string& dir_s, const LoadOptions& opts) {
    bt::init();
    const fs::path dir(dir_s);
    const HfConfig cfg = read_config(dir);
    const Tensors t = open_tensors(dir);
    const Layout L = read_layout(t);
    std::string roots[4];

    std::unique_ptr<Model> m(new Model());
    Impl& I = *m->impl_;
    I.a = read_arch(cfg, t, L, roots, opts);
    Arch& a = I.a;
    I.dev = bt::default_device();
    I.dt = brolm::compute_dtype();
    if (opts.bf16 && I.dev.is_gpu()) I.dt = bt::Dtype::BF16;
    if (a.pos == PosKind::Rope) I.inv_freq = inv_freqs(a, cfg);

    const bool conv1d = a.model_type == "gpt2";
    const Loader ld(t, I.dt, conv1d);
    const int H = a.hidden, HD = a.head_dim, QD = a.n_q * HD, KD = a.n_kv * HD, F = a.intermediate;
    const float plus = a.norm_plus_one ? 1.0f : 0.0f;

    auto load_norm = [&](const std::string& base, int len, Norm& n) {
        n.gamma = ld.vec(base + ".weight", len, plus);
        if (a.norm == NormKind::Layer) {
            if (t.find(base + ".bias")) n.beta = ld.vec(base + ".bias", len);
            else n.beta = bt::Tensor::zeros_on(I.dev, len, 1, I.dt);
        }
    };
    auto load_lin = [&](const std::string& base, int out, int in, bool want_bias, Lin& l) {
        l.W = ld.mat(base + ".weight", out, in, /*transpose=*/true);
        if (want_bias && t.find(base + ".bias")) l.b = ld.mat(base + ".bias", out, 1);
    };

    a.vocab_size = static_cast<int>(ld.view(roots[0] + ".weight").shape[0]);
    m->config_.vocab_size = a.vocab_size;
    I.embed = ld.mat(roots[0] + ".weight", a.vocab_size, H);
    if (a.pos == PosKind::Learned) {
        const st::TensorView& pv = ld.view(roots[1] + ".weight");
        I.pos_embed = ld.mat(roots[1] + ".weight", static_cast<int>(pv.shape[0]), H);
        a.max_positions = static_cast<int>(pv.shape[0]) - a.position_offset;
    }
    if (a.token_types) {
        const std::string tt = find_root(t, L, {"embeddings.token_type_embeddings"}) + ".weight";
        I.type_row = row_slice(ld.mat(tt, static_cast<int>(ld.view(tt).shape[0]), H), 0, 1);
    }
    if (a.embed_norm) load_norm(roots[3], H, I.embed_norm);
    if (a.final_norm) load_norm(roots[2], H, I.final_norm);
    if (a.causal || a.has_lm_head) {
        if (t.find("lm_head.weight")) I.lm_head = ld.mat("lm_head.weight", a.vocab_size, H);
        else if (t.find("embed_out.weight")) I.lm_head = ld.mat("embed_out.weight", a.vocab_size, H);
        else I.lm_head = I.embed;
    }

    const bool rope = a.pos == PosKind::Rope;
    const std::vector<int32_t> q_perm = rope ? rope_rows(QD, a.n_q, HD) : std::vector<int32_t>{};
    const std::vector<int32_t> k_perm = rope ? rope_rows(KD, a.n_kv, HD) : std::vector<int32_t>{};
    const std::vector<int32_t> hd_perm = rope ? rope_rows(HD, 1, HD) : std::vector<int32_t>{};

    I.layers.resize(static_cast<std::size_t>(a.layers));
    for (int i = 0; i < a.layers; ++i) {
        LayerW& lw = I.layers[static_cast<std::size_t>(i)];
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
        if (has(R_QKV)) {
            Lin f;
            load_lin(nm(R_QKV), QD + 2 * KD, H, true, f);
            lw.q.W = row_slice(f.W, 0, QD);
            lw.k.W = row_slice(f.W, QD, KD);
            lw.v.W = row_slice(f.W, QD + KD, KD);
            if (f.b.size()) {
                lw.q.b = row_slice(f.b, 0, QD);
                lw.k.b = row_slice(f.b, QD, KD);
                lw.v.b = row_slice(f.b, QD + KD, KD);
            }
        } else {
            load_lin(nm(R_Q), QD, H, true, lw.q);
            load_lin(nm(R_K), KD, H, true, lw.k);
            load_lin(nm(R_V), KD, H, true, lw.v);
        }
        load_lin(nm(R_O), H, QD, true, lw.o);
        if (a.qk_norm) {
            load_norm(nm(R_Q_NORM), HD, lw.q_norm);
            load_norm(nm(R_K_NORM), HD, lw.k_norm);
        }
        if (rope) {
            lw.q.W = gather(lw.q.W, q_perm);
            lw.k.W = gather(lw.k.W, k_perm);
            if (lw.q.b.size()) lw.q.b = gather(lw.q.b, q_perm);
            if (lw.k.b.size()) lw.k.b = gather(lw.k.b, k_perm);
            if (a.qk_norm) {
                lw.q_norm.gamma = gather(lw.q_norm.gamma, hd_perm);
                lw.k_norm.gamma = gather(lw.k_norm.gamma, hd_perm);
                if (lw.q_norm.beta.size()) lw.q_norm.beta = gather(lw.q_norm.beta, hd_perm);
                if (lw.k_norm.beta.size()) lw.k_norm.beta = gather(lw.k_norm.beta, hd_perm);
            }
        }
        if (a.query_scale != 1.0f) {
            // Fold the extra query scale where q is last linear in it.
            if (a.qk_norm) {
                bt::scale_inplace(lw.q_norm.gamma, a.query_scale);
                if (lw.q_norm.beta.size()) bt::scale_inplace(lw.q_norm.beta, a.query_scale);
            } else {
                bt::scale_inplace(lw.q.W, a.query_scale);
                if (lw.q.b.size()) bt::scale_inplace(lw.q.b, a.query_scale);
            }
        }

        // MLP.
        if (has(R_GATE_UP)) {
            Lin f;
            load_lin(nm(R_GATE_UP), 2 * F, H, true, f);
            lw.gate.W = row_slice(f.W, 0, F);
            lw.up.W = row_slice(f.W, F, F);
            if (f.b.size()) {
                lw.gate.b = row_slice(f.b, 0, F);
                lw.up.b = row_slice(f.b, F, F);
            }
            load_lin(nm(R_DOWN), H, F, true, lw.down);
        } else if (a.gated) {
            load_lin(nm(R_GATE), F, H, true, lw.gate);
            load_lin(nm(R_UP), F, H, true, lw.up);
            load_lin(nm(R_DOWN), H, F, true, lw.down);
        } else {
            load_lin(nm(R_FC1), F, H, true, lw.fc1);
            load_lin(nm(R_FC2), H, F, true, lw.fc2);
        }
    }
    bt::sync_all();
    return m;
}

void Model::allocate_cache(int max_seq_len) {
    Impl& I = *impl_;
    if (!I.a.causal) fail("allocate_cache: an encoder has no cache");
    if (max_seq_len <= 0) fail("allocate_cache: max_seq_len must be positive");
    if (max_seq_len != I.max_seq) {
        I.graph.reset();
        const int kd = I.a.n_kv * I.a.head_dim;
        for (auto& l : I.layers) {
            brolm::detail::resize_like(l.K, max_seq_len, kd, I.dt, I.dev);
            brolm::detail::resize_like(l.V, max_seq_len, kd, I.dt, I.dev);
        }
        I.max_seq = max_seq_len;
    }
    I.cache_len = 0;
}

void Model::reset_cache() { impl_->cache_len = 0; }

void Model::forward_last(const int32_t* ids, int L, bt::Tensor& logits) {
    Impl& I = *impl_;
    if (L <= 0) fail("forward_last: L must be positive");
    if (I.cache_len + L > I.max_seq) fail("forward_last: the cache is full");
    if (L == 1 && I.step(ids[0], logits)) return;
    I.ids_dev = idx_tensor(ids, L, I.dev);
    I.embed_rows(L, Impl::Mode::Prefill, I.cache_len);
    I.stack(L, Impl::Mode::Prefill);
    I.head(true, logits);
    I.cache_len += L;
}

void Model::forward(const int32_t* ids, int L, bt::Tensor& logits) {
    Impl& I = *impl_;
    if (L <= 0) fail("forward: L must be positive");
    if (I.cache_len + L > I.max_seq) fail("forward: the cache is full");
    I.ids_dev = idx_tensor(ids, L, I.dev);
    I.embed_rows(L, Impl::Mode::Prefill, I.cache_len);
    I.stack(L, Impl::Mode::Prefill);
    I.head(false, logits);
    I.cache_len += L;
}

void Model::encode(const int32_t* ids, int L, bt::Tensor& hidden) {
    Impl& I = *impl_;
    if (L <= 0) fail("encode: L must be positive");
    I.ids_dev = idx_tensor(ids, L, I.dev);
    I.embed_rows(L, Impl::Mode::Encode, 0);
    I.stack(L, Impl::Mode::Encode);
    hidden = I.x.clone();
}

}  // namespace brolm::hf
