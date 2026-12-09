// brolm::hf — what a checkpoint is: the layer stack and each layer tensor's
// role from the names, the architecture from config.json and the tensors.

#include "hf_internal.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>

namespace brolm::hf {

namespace impl {

namespace {

struct RoleNames {
    Role role;
    std::vector<std::string> names;
};

// The suffixes (after the layer's "<prefix><N>.", before ".weight"/".bias")
// the families name each role by.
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

Act parse_act(const std::string& s) {
    if (s == "silu" || s == "swish") return Act::SiLU;
    if (s == "gelu_pytorch_tanh" || s == "gelu_new" || s == "gelu_fast" || s == "gelu_tanh" ||
        s == "gelu_python_tanh")
        return Act::GeluTanh;
    if (s == "gelu" || s == "gelu_python") return Act::GeluExact;
    if (s == "relu") return Act::ReLU;
    fail("activation '" + s + "' is not supported");
}

}  // namespace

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

std::vector<int32_t> rows_of(int r0, int n, const std::vector<int32_t>* order) {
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

}  // namespace impl

namespace {

const char* act_name(Act a) {
    switch (a) {
        case Act::SiLU: return "silu";
        case Act::GeluTanh: return "gelu (tanh)";
        case Act::GeluExact: return "gelu (erf)";
        case Act::ReLU: return "relu";
    }
    return "?";
}

}  // namespace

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

}  // namespace brolm::hf
