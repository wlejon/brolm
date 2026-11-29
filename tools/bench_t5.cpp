// brolm_bench_t5 — T5 encoder throughput: loads a T5-XXL encoder checkpoint
// and times forward() over an L-token sequence (synthetic ids: the encoder's
// cost does not depend on which tokens they are).
//
// usage: brolm_bench_t5 <weights.safetensors | shard dir> [--len L] [--iters N] [--warmup N] [--profile N]
//   --profile N  after the timed iterations, profile N more on the GPU
//                (brotensor/profile.h: per-kernel time against the device's peaks)

#include "brolm/t5.h"

#include <brotensor/profile.h>
#include <brotensor/runtime.h>
#include <brotensor/safetensors.h>
#include <brotensor/tensor.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <weights.safetensors | shard dir> [--len L] [--iters N] [--warmup N] [--profile N]\n",
                     argv[0]);
        return 1;
    }
    const std::string path = argv[1];
    int len = 512, iters = 5, warmup = 2, profile_iters = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::atoi(argv[++i]) : 0; };
        if (a == "--len") len = next();
        else if (a == "--iters") iters = next();
        else if (a == "--warmup") warmup = next();
        else if (a == "--profile") profile_iters = next();
        else {
            std::fprintf(stderr, "unknown flag '%s'\n", a.c_str());
            return 1;
        }
    }

    try {
        brotensor::init();
        using clk = std::chrono::steady_clock;
        const auto t_load = clk::now();
        brolm::t5::TextEncoder enc{brolm::t5::T5Config{}};
        // A file, or a directory of shards (text_encoder_2/ of a Flux checkpoint).
        std::vector<brotensor::safetensors::File> files;
        if (std::filesystem::is_directory(path)) {
            std::vector<std::filesystem::path> shards;
            for (const auto& e : std::filesystem::directory_iterator(path))
                if (e.path().extension() == ".safetensors") shards.push_back(e.path());
            std::sort(shards.begin(), shards.end());
            for (const auto& s : shards) files.push_back(brotensor::safetensors::File::open(s.string()));
        } else {
            files.push_back(brotensor::safetensors::File::open(path));
        }
        std::vector<const brotensor::safetensors::File*> ptrs;
        for (const auto& f : files) ptrs.push_back(&f);
        enc.load_weights(ptrs);
        std::fprintf(stderr, "loaded in %.0f ms\n",
                     std::chrono::duration<double, std::milli>(clk::now() - t_load).count());

        std::vector<int32_t> ids(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) ids[static_cast<std::size_t>(i)] = 100 + (i * 37) % 30000;
        brotensor::Tensor out;
        auto run = [&] {
            enc.forward(ids.data(), len, out);
            brotensor::sync_all();
        };
        for (int w = 0; w < warmup; ++w) run();
        double sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = clk::now();
            run();
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            sum += ms;
            std::fprintf(stderr, "iter %d: %.2f ms\n", it, ms);
        }
        if (iters > 0) std::fprintf(stderr, "mean: %.2f ms for L = %d\n", sum / iters, len);
        if (profile_iters > 0) {
            brotensor::profile_begin();
            for (int it = 0; it < profile_iters; ++it) run();
            std::fprintf(stderr, "\n%s", brotensor::profile_end(profile_iters).c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
