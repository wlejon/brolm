#include "brolm/nllb.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace brolm::nllb {

namespace bt = ::brotensor;

namespace {

struct Hypothesis {
    std::vector<std::int32_t> seq;
    double score = 0.0;              // cumulative log-prob
};

// One expansion candidate: parent beam index + the token to append.
struct Candidate {
    int parent = 0;
    std::int32_t token = 0;
    double score = 0.0;
};

// The `k` most probable next tokens of each of the `n` rows of `logits`, as
// (log-probability, token) on the host: softmax and top-k run on the device,
// so only n * k pairs come back.
void top_k_log_probs(const bt::Tensor& logits, int n, int k, std::vector<float>& logp,
                     std::vector<std::int32_t>& tok) {
    bt::Tensor p, vals, idx;
    bt::cast(logits, p, bt::Dtype::FP32);
    bt::softmax_rows_forward(p, p, n, p.cols);
    bt::top_k_rows(p, k, vals, idx);
    const bt::Tensor hv = vals.to(bt::Device::CPU);
    const bt::Tensor hi = idx.to(bt::Device::CPU);
    const std::size_t m = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    logp.resize(m);
    tok.resize(m);
    const float* v = hv.host_f32();
    const auto* t = static_cast<const std::int32_t*>(hi.data);
    for (std::size_t i = 0; i < m; ++i) {
        logp[i] = std::log(v[i]);
        tok[i] = t[i];
    }
}

}  // namespace

std::vector<std::int32_t> beam_search(const hf::Model& dec, hf::State& st,
                                      const std::vector<std::int32_t>& start_ids,
                                      int eos_id, const BeamOptions& opts) {
    if (start_ids.empty())
        throw std::runtime_error("nllb::beam_search: empty start_ids");
    const int beams = st.beams();
    const int max_new = std::min(std::max(1, opts.max_new_tokens),
                                 st.capacity() - static_cast<int>(start_ids.size()));
    if (max_new < 1) throw std::runtime_error("nllb::beam_search: the state has no room to generate");

    bt::Tensor logits;

    // Prefill the forced prefix ([</s>, tgt_lang]) into hypothesis 0; its
    // last row's logits predict the first generated token.
    dec.forward_last(st, start_ids.data(), static_cast<int>(start_ids.size()), logits);

    std::vector<Hypothesis> active(1);
    active[0].seq = start_ids;
    std::vector<Hypothesis> finished;
    std::vector<float> logp;
    std::vector<std::int32_t> tok;

    for (int step = 0; step < max_new && !active.empty(); ++step) {
        // Expand every active beam (row i of logits) by its top-`beams` next tokens.
        const int n = static_cast<int>(active.size());
        const int k = std::min(beams, logits.cols);
        top_k_log_probs(logits, n, k, logp, tok);
        std::vector<Candidate> cand;
        cand.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                const std::size_t o = static_cast<std::size_t>(i) * k + j;
                cand.push_back({i, tok[o], active[static_cast<std::size_t>(i)].score + logp[o]});
            }
        }
        std::stable_sort(cand.begin(), cand.end(),
                         [](const Candidate& a, const Candidate& b) {
                             return a.score > b.score;
                         });

        // Keep the best `beams` non-eos candidates as the next active set;
        // route eos-terminated candidates to the finished pool.
        std::vector<Hypothesis> next_active;
        std::vector<int> parent;
        std::vector<std::int32_t> next_tok;
        for (const Candidate& c : cand) {
            std::vector<std::int32_t> seq =
                active[static_cast<std::size_t>(c.parent)].seq;
            seq.push_back(c.token);

            if (c.token == eos_id) {
                Hypothesis fh;
                fh.seq = std::move(seq);
                fh.score = c.score;
                finished.push_back(std::move(fh));
            } else {
                Hypothesis nh;
                nh.score = c.score;
                nh.seq = std::move(seq);
                next_active.push_back(std::move(nh));
                parent.push_back(c.parent);
                next_tok.push_back(c.token);
            }
            if (static_cast<int>(next_active.size()) >= beams) break;
        }
        // Each kept candidate continues its parent's cache with its token,
        // all of them in one step.
        if (!next_active.empty() && step + 1 < max_new) {
            dec.reorder(st, parent);
            dec.step_beams(st, next_tok.data(), static_cast<int>(next_tok.size()), logits);
        }
        active = std::move(next_active);

        // Early stop once enough hypotheses have completed.
        if (static_cast<int>(finished.size()) >= beams) break;
    }

    // Length-penalized final selection. HF's BeamHypotheses normalizes by the
    // FULL sequence length (hyp.shape[-1], including the forced </s> + tgt_lang
    // prefix) ^ length_penalty — matching it keeps the length bias between
    // competing hypotheses identical to transformers.
    const std::vector<Hypothesis>& pool = finished.empty() ? active : finished;
    const Hypothesis* best = nullptr;
    double best_norm = -std::numeric_limits<double>::infinity();
    for (const Hypothesis& h : pool) {
        const double seq_len =
            std::max<double>(1.0, static_cast<double>(h.seq.size()));
        const double norm =
            h.score / std::pow(seq_len, static_cast<double>(opts.length_penalty));
        if (norm > best_norm) { best_norm = norm; best = &h; }
    }
    if (!best) return start_ids;
    return best->seq;
}

}  // namespace brolm::nllb
