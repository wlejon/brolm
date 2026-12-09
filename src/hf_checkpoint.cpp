// brolm::hf — a checkpoint's config and tensors: config.json, safetensors
// shards, and GGUF files (their metadata standing in for config.json, their
// tensor names mapped back to the Hugging Face ones).

#include "hf_internal.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>

namespace brolm::hf::impl {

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

void alias_gamma_beta(Tensors& t) {
    std::vector<std::pair<std::string, Entry>> alias;
    for (const auto& [n, v] : t.by_name) {
        if (ends_with(n, ".gamma")) alias.emplace_back(n.substr(0, n.size() - 6) + ".weight", v);
        else if (ends_with(n, ".beta")) alias.emplace_back(n.substr(0, n.size() - 5) + ".bias", v);
    }
    for (auto& [n, v] : alias) t.by_name.emplace(n, std::move(v));
}

namespace {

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

}  // namespace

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

std::string gguf_arch_of(const gg::File& f) {
    const gg::Value* a = f.find_meta("general.architecture");
    if (!a || a->type != gg::ValueType::String) fail("GGUF file has no general.architecture");
    return a->str;
}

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

}  // namespace brolm::hf::impl
