// Merge LLM2Vec LoRA adapters (MNTP + supervised) into a base Llama checkpoint
// and stream a brolm-loadable HF safetensors directory to disk.
//
// Usage:
//   brolm_convert_llm2vec --local-dir DIR [--out DIR] [--dtype bf16|fp16|fp32]
//                         [--dump-keys] [--help]

#include "brotensor/json.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bt = brotensor;
namespace st = brotensor::safetensors;
namespace js = brotensor::json;
namespace fs = std::filesystem;

namespace {

void usage(const char* argv0) {
    std::printf(
        "Usage: %s --local-dir DIR [--out DIR] [--dtype bf16|fp16|fp32] [--dump-keys]\n"
        "Merge base/ + mntp/ + supervised/ into model.safetensors + config.json + tokenizer.\n"
        "  --local-dir DIR   Dir with base/, mntp/, supervised/ (from download-llm2vec.sh)\n"
        "  --out DIR         Output dir (default: weights/llm2vec-llama3-8b)\n"
        "  --dtype TYPE      bf16, fp16, or fp32 (default: bf16)\n"
        "  --dump-keys       Print remapped (name, shape, dtype) list and exit\n"
        "  -h, --help        Show this help and exit\n",
        argv0);
}

std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open '" + p.string() + "'");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::optional<std::string> remap_key(std::string k) {
    if (k.find("rotary_emb.inv_freq") != std::string::npos || k.ends_with(".attention_scaling"))
        return std::nullopt;
    if (k.starts_with("base_model.model.")) k.erase(0, 17);
    else if (k.starts_with("base_model."))  k.erase(0, 11);
    if (k.starts_with("model.") || k == "lm_head.weight") return k;
    return "model." + k;
}

std::vector<float> view_to_f32(const st::TensorView& v) {
    const std::size_t n = static_cast<std::size_t>(v.numel());
    std::vector<float> out(n);
    if (v.dtype == st::Dtype::F32) {
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else if (v.dtype == st::Dtype::BF16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (std::size_t i = 0; i < n; ++i) out[i] = bt::bf16_bits_to_fp32(s[i]);
    } else if (v.dtype == st::Dtype::F16) {
        const auto* s = reinterpret_cast<const uint16_t*>(v.data);
        for (std::size_t i = 0; i < n; ++i) out[i] = bt::fp16_bits_to_fp32(s[i]);
    } else {
        throw std::runtime_error("unsupported dtype for '" + v.name + "'");
    }
    return out;
}

struct LoraPair { const st::TensorView* a = nullptr; const st::TensorView* b = nullptr; };

struct Adapter {
    st::File file;
    float scale = 1.0f;
    std::map<std::string, LoraPair> pairs;
};

Adapter load_adapter(const fs::path& dir, const char* label) {
    Adapter ad;
    const js::Value cfg = js::parse(slurp(dir / "adapter_config.json"));
    const float alpha = cfg.get_float("lora_alpha", 16.0f);
    const float r     = cfg.get_float("r", 16.0f);
    if (r <= 0.0f) throw std::runtime_error(std::string(label) + ": invalid LoRA rank r");
    ad.scale = cfg.get_bool("use_rslora", false) ? (alpha / std::sqrt(r)) : (alpha / r);

    ad.file = st::File::open((dir / "adapter_model.safetensors").string());
    for (const auto& tv : ad.file.tensors()) {
        std::string_view sv = tv.name;
        bool is_a = false, matched = false;
        for (std::string_view sfx : {".lora_A.weight", ".lora_A.default.weight"}) {
            if (sv.ends_with(sfx)) { sv.remove_suffix(sfx.size()); is_a = matched = true; break; }
        }
        if (!matched) {
            for (std::string_view sfx : {".lora_B.weight", ".lora_B.default.weight"}) {
                if (sv.ends_with(sfx)) { sv.remove_suffix(sfx.size()); matched = true; break; }
            }
        }
        if (!matched) continue;
        if (auto key = remap_key(std::string(sv) + ".weight")) {
            if (is_a) ad.pairs[*key].a = &tv;
            else      ad.pairs[*key].b = &tv;
        }
    }
    return ad;
}

void apply_lora(std::vector<float>& w, const std::vector<int64_t>& w_shape,
                const LoraPair& p, float scale, const std::string& key) {
    if (!p.a || !p.b) throw std::runtime_error("incomplete LoRA pair for '" + key + "'");
    if (w_shape.size() != 2 || p.a->shape.size() != 2 || p.b->shape.size() != 2)
        throw std::runtime_error("LoRA expects 2D weights for '" + key + "'");
    const int64_t out_dim = w_shape[0], in_dim = w_shape[1], r = p.a->shape[0];
    if (p.a->shape[1] != in_dim || p.b->shape[0] != out_dim || p.b->shape[1] != r)
        throw std::runtime_error("LoRA shape mismatch for '" + key + "'");
    const std::vector<float> a = view_to_f32(*p.a);
    const std::vector<float> b = view_to_f32(*p.b);
    for (int64_t i = 0; i < out_dim; ++i) {
        float* w_row = w.data() + i * in_dim;
        for (int64_t k = 0; k < r; ++k) {
            const float bik = scale * b[static_cast<std::size_t>(i * r + k)];
            const float* a_row = a.data() + k * in_dim;
            for (int64_t j = 0; j < in_dim; ++j) w_row[j] += bik * a_row[j];
        }
    }
}

std::string json_escape(std::string_view s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

void write_config(const fs::path& base_dir, const fs::path& out_dir) {
    const js::Value cfg = js::parse(slurp(base_dir / "config.json"));
    const int hidden = cfg.get_int("hidden_size", 4096);
    const int heads  = cfg.get_int("num_attention_heads", 32);
    std::ostringstream o;
    o.precision(9);
    o << "{\n  \"model_type\": \"llama\",\n"
      << "  \"vocab_size\": " << cfg.get_int("vocab_size", 128256) << ",\n"
      << "  \"hidden_size\": " << hidden << ",\n"
      << "  \"intermediate_size\": " << cfg.get_int("intermediate_size", 14336) << ",\n"
      << "  \"num_hidden_layers\": " << cfg.get_int("num_hidden_layers", 32) << ",\n"
      << "  \"num_attention_heads\": " << heads << ",\n"
      << "  \"num_key_value_heads\": " << cfg.get_int("num_key_value_heads", heads) << ",\n"
      << "  \"head_dim\": " << cfg.get_int("head_dim", hidden / heads) << ",\n"
      << "  \"rms_norm_eps\": " << cfg.get_float("rms_norm_eps", 1e-5f) << ",\n"
      << "  \"rope_theta\": " << cfg.get_float("rope_theta", 500000.0f) << ",\n"
      << "  \"max_position_embeddings\": " << cfg.get_int("max_position_embeddings", 8192) << "\n}\n";
    std::ofstream f(out_dir / "config.json", std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write config.json");
    const std::string text = o.str();
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string local_dir, out_dir = "weights/llm2vec-llama3-8b", dtype_str = "bf16";
    bool dump_keys = false;

    for (int i = 1; i < argc; ++i) {
        auto next = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "error: %s needs a value\n", f); std::exit(2); }
            return argv[++i];
        };
        const char* a = argv[i];
        if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) { usage(argv[0]); return 0; }
        else if (!std::strcmp(a, "--local-dir")) local_dir = next(a);
        else if (!std::strcmp(a, "--out"))       out_dir   = next(a);
        else if (!std::strcmp(a, "--dtype"))     dtype_str = next(a);
        else if (!std::strcmp(a, "--dump-keys")) dump_keys = true;
        else { std::fprintf(stderr, "error: unknown option '%s'\n", a); usage(argv[0]); return 2; }
    }
    if (local_dir.empty()) { std::fprintf(stderr, "error: --local-dir is required\n"); usage(argv[0]); return 2; }

    st::Dtype target_dtype = st::Dtype::BF16;
    if (dtype_str == "bf16")      target_dtype = st::Dtype::BF16;
    else if (dtype_str == "fp16") target_dtype = st::Dtype::F16;
    else if (dtype_str == "fp32") target_dtype = st::Dtype::F32;
    else { std::fprintf(stderr, "error: invalid --dtype '%s'\n", dtype_str.c_str()); return 2; }

    try {
        const fs::path root(local_dir), base_dir = root / "base",
                       mntp_dir = root / "mntp", sup_dir = root / "supervised";
        for (const auto& d : {base_dir, mntp_dir, sup_dir})
            if (!fs::is_directory(d)) throw std::runtime_error("missing subdir: " + d.string());

        std::vector<fs::path> shard_paths;
        for (const auto& e : fs::directory_iterator(base_dir))
            if (e.is_regular_file() && e.path().extension() == ".safetensors")
                shard_paths.push_back(e.path());
        std::sort(shard_paths.begin(), shard_paths.end());
        if (shard_paths.empty()) throw std::runtime_error("no *.safetensors under " + base_dir.string());

        std::vector<st::File> base_shards;
        base_shards.reserve(shard_paths.size());
        std::map<std::string, const st::TensorView*> tensors;
        for (const auto& p : shard_paths) {
            std::printf("[load] %s\n", p.string().c_str());
            base_shards.push_back(st::File::open(p.string()));
            for (const auto& tv : base_shards.back().tensors())
                if (auto nk = remap_key(tv.name)) tensors[*nk] = &tv;
        }

        Adapter mntp = load_adapter(mntp_dir, "mntp");
        Adapter sup  = load_adapter(sup_dir,  "supervised");
        std::printf("[info] base=%zu tensors, mntp=%zu pairs (scale=%.4f), sup=%zu pairs (scale=%.4f)\n",
                    tensors.size(), mntp.pairs.size(), mntp.scale, sup.pairs.size(), sup.scale);

        if (dump_keys) {
            for (const auto& [k, tv] : tensors) {
                std::printf("%-60s (", k.c_str());
                for (std::size_t i = 0; i < tv->shape.size(); ++i)
                    std::printf("%s%lld", i ? ", " : "", static_cast<long long>(tv->shape[i]));
                std::printf(") %s\n", st::dtype_name(target_dtype));
            }
            std::printf("\n%zu tensors\n", tensors.size());
            return 0;
        }

        fs::create_directories(out_dir);
        const std::size_t elem_bytes = static_cast<std::size_t>(st::dtype_size_bytes(target_dtype));
        std::ostringstream hdr;
        hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
        std::uint64_t offset = 0;
        for (const auto& [k, tv] : tensors) {
            const std::uint64_t nbytes = static_cast<std::uint64_t>(tv->numel()) * elem_bytes;
            hdr << "," << json_escape(k) << ":{\"dtype\":" << json_escape(st::dtype_name(target_dtype))
                << ",\"shape\":[";
            for (std::size_t i = 0; i < tv->shape.size(); ++i) hdr << (i ? "," : "") << tv->shape[i];
            hdr << "],\"data_offsets\":[" << offset << "," << (offset + nbytes) << "]}";
            offset += nbytes;
        }
        hdr << "}";
        const std::string hdr_str = hdr.str();
        const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());

        const fs::path st_out = fs::path(out_dir) / "model.safetensors";
        std::ofstream out(st_out, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot open '" + st_out.string() + "'");
        out.write(reinterpret_cast<const char*>(&hdr_len), 8);
        out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));

        std::size_t merged_mntp = 0, merged_sup = 0;
        for (const auto& [k, tv] : tensors) {
            auto im = mntp.pairs.find(k), is = sup.pairs.find(k);
            if (im == mntp.pairs.end() && is == sup.pairs.end() && tv->dtype == target_dtype) {
                out.write(reinterpret_cast<const char*>(tv->data), static_cast<std::streamsize>(tv->nbytes));
                continue;
            }
            std::vector<float> w = view_to_f32(*tv);
            if (im != mntp.pairs.end()) { apply_lora(w, tv->shape, im->second, mntp.scale, k); ++merged_mntp; }
            if (is != sup.pairs.end())  { apply_lora(w, tv->shape, is->second, sup.scale,  k); ++merged_sup;  }
            if (target_dtype == st::Dtype::F32) {
                out.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * 4));
            } else {
                std::vector<uint16_t> buf(w.size());
                if (target_dtype == st::Dtype::BF16)
                    for (std::size_t i = 0; i < w.size(); ++i) buf[i] = bt::fp32_to_bf16_bits(w[i]);
                else
                    for (std::size_t i = 0; i < w.size(); ++i) buf[i] = bt::fp32_to_fp16_bits(w[i]);
                out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 2));
            }
            if (!out) throw std::runtime_error("write failed while streaming '" + k + "'");
        }
        out.close();
        std::printf("[wrote] %s (%zu tensors, %s; merged mntp=%zu/%zu, sup=%zu/%zu)\n",
                    st_out.string().c_str(), tensors.size(), dtype_str.c_str(),
                    merged_mntp, mntp.pairs.size(), merged_sup, sup.pairs.size());

        write_config(base_dir, out_dir);
        for (const char* tok : {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"}) {
            fs::path src = fs::exists(base_dir / tok) ? (base_dir / tok) : (mntp_dir / tok);
            if (fs::is_regular_file(src))
                fs::copy_file(src, fs::path(out_dir) / tok, fs::copy_options::overwrite_existing);
        }
        std::printf("[done] wrote %s\n", out_dir.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
