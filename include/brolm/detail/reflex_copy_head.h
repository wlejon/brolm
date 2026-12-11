#pragma once

// Exact multi-threaded host forward + analytical backward for the Induction-Shifted
// Pointer-Generator Copy Head with:
//   1. BPE leading-space peer routing (alt_short + g_strip),
//   2. Exact 1-gram / 2-gram token-equality induction continuation (ind_a1, ind_a2),
//   3. Readout-conditioned copy gate (w_rg . r_copy + w_align * c_align) so the copy
//      gate directly observes the attended prompt continuation token and slams shut at
//      variable-length span boundaries.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

namespace sliver_copy {

inline bool tok_eq(int32_t s1, int32_t s2, const std::vector<int32_t>& alt) {
    if (s1 < 0 || s2 < 0) return false;
    if (s1 == s2) return true;
    const int32_t a1 = (s1 < static_cast<int32_t>(alt.size())) ? alt[static_cast<std::size_t>(s1)] : -1;
    if (a1 >= 0 && a1 == s2) return true;
    const int32_t a2 = (s2 < static_cast<int32_t>(alt.size())) ? alt[static_cast<std::size_t>(s2)] : -1;
    return (a2 >= 0 && a2 == s1);
}

struct CopyStepResult {
    double loss_sum = 0.0;
    std::vector<float> dZ_act;       // [K_act * V_short]
    std::vector<float> d_qc_act;     // [K_act * Dc]
    std::vector<float> d_kc_cur;     // [N_b * Dc]
    std::vector<float> d_kc_prev;    // [N_b * Dc]
    std::vector<float> d_kc_next;    // [N_b * Dc] (empty unless kc_next provided)
    std::vector<float> d_gc_act;     // [K_act]
    std::vector<float> d_gs_act;     // [K_act]
    std::vector<float> d_w_rg;       // [Dc]
    float d_bg = 0.0f;
    float d_bcs = 0.0f;
    float d_ind_a1 = 0.0f;
    float d_ind_a2 = 0.0f;
    float d_w_align = 0.0f;
};

inline CopyStepResult copy_head_forward_backward(
    int N_b, int K_act, int V_short, int Dc,
    const std::vector<int32_t>& sl_raw,       // [N_b], -1 if OOV
    const std::vector<int32_t>& alt_short,    // [V_short], -1 if no peer
    const std::vector<int32_t>& act_rows,     // [K_act], global row r
    const std::vector<int32_t>& act_seq_base, // [K_act], base_r for row r's sequence
    const std::vector<int32_t>& act_ns,       // [K_act], target shortlist index
    const std::vector<float>& z_act,          // [K_act * V_short]
    const std::vector<float>& qc_act,         // [K_act * Dc]
    const std::vector<float>& kc_cur,         // [N_b * Dc]
    const std::vector<float>& kc_prev,        // [N_b * Dc]
    const std::vector<float>& gc_act,         // [K_act]
    const std::vector<float>& gs_act,         // [K_act]
    float b_cg,
    float b_cs,
    float ind_a1,
    float ind_a2,
    float inv_scale_batch = 1.0f,
    const std::vector<float>& w_rg = {},
    float w_align = 0.0f,
    int num_threads = 0,
    const std::vector<uint8_t>& force_copy_only = {},
    std::span<const float> kc_next = {},
    std::span<const int32_t> prompt_end_rows = {}) {

    CopyStepResult out;
    out.dZ_act.assign(static_cast<std::size_t>(K_act) * V_short, 0.0f);
    out.d_qc_act.assign(static_cast<std::size_t>(K_act) * Dc, 0.0f);
    out.d_kc_cur.assign(static_cast<std::size_t>(N_b) * Dc, 0.0f);
    out.d_kc_prev.assign(static_cast<std::size_t>(N_b) * Dc, 0.0f);
    const bool has_kc_next =
        (kc_next.size() == static_cast<std::size_t>(N_b) * static_cast<std::size_t>(Dc)) &&
        !prompt_end_rows.empty();
    if (has_kc_next) {
        out.d_kc_next.assign(static_cast<std::size_t>(N_b) * Dc, 0.0f);
    }
    out.d_gc_act.assign(static_cast<std::size_t>(K_act), 0.0f);
    out.d_gs_act.assign(static_cast<std::size_t>(K_act), 0.0f);
    out.d_w_rg.assign(static_cast<std::size_t>(Dc), 0.0f);

    std::vector<float> w_rg_eff(static_cast<std::size_t>(Dc), 0.0f);
    if (static_cast<int>(w_rg.size()) == Dc) w_rg_eff = w_rg;

    std::vector<uint8_t> is_start(static_cast<std::size_t>(N_b), 0);
    for (int k = 0; k < K_act; ++k) {
        const int br = act_seq_base[static_cast<std::size_t>(k)];
        if (br >= 0 && br < N_b) is_start[static_cast<std::size_t>(br)] = 1;
    }
    std::vector<uint8_t> use_next(static_cast<std::size_t>(N_b), 0);
    if (has_kc_next) {
        std::vector<int32_t> row_pe(static_cast<std::size_t>(N_b), 0);
        if (prompt_end_rows.size() == static_cast<std::size_t>(N_b)) {
            for (int j = 0; j < N_b; ++j) row_pe[static_cast<std::size_t>(j)] = prompt_end_rows[static_cast<std::size_t>(j)];
        } else if (prompt_end_rows.size() == static_cast<std::size_t>(K_act)) {
            for (int k = 0; k < K_act; ++k) {
                const int br = act_seq_base[static_cast<std::size_t>(k)];
                const int pe = std::min(N_b, prompt_end_rows[static_cast<std::size_t>(k)]);
                for (int j = std::max(0, br); j < pe; ++j) {
                    row_pe[static_cast<std::size_t>(j)] = pe;
                }
            }
        }
        for (int j = 0; j + 1 < N_b; ++j) {
            if (!is_start[static_cast<std::size_t>(j + 1)] && (j + 1) < row_pe[static_cast<std::size_t>(j)]) {
                use_next[static_cast<std::size_t>(j)] = 1;
            }
        }
    }
    std::vector<float> k_copy(static_cast<std::size_t>(N_b) * Dc);
    for (int j = 0; j < N_b; ++j) {
        float* dst = k_copy.data() + static_cast<std::size_t>(j) * Dc;
        const float* cur = kc_cur.data() + static_cast<std::size_t>(j) * Dc;
        if (j == 0 || is_start[static_cast<std::size_t>(j)]) {
            for (int d = 0; d < Dc; ++d) dst[d] = cur[d];
        } else {
            const float* prev = kc_prev.data() + static_cast<std::size_t>(j - 1) * Dc;
            for (int d = 0; d < Dc; ++d) dst[d] = cur[d] + prev[d];
        }
        if (use_next[static_cast<std::size_t>(j)]) {
            const float* nxt = kc_next.data() + static_cast<std::size_t>(j + 1) * Dc;
            for (int d = 0; d < Dc; ++d) dst[d] += nxt[d];
        }
    }

    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    int n_thr = (num_threads > 0) ? num_threads : std::clamp(hw > 0 ? hw / 2 : 4, 1, 16);
    if (K_act < 32 && num_threads <= 0) n_thr = 1;
    n_thr = std::clamp(n_thr, 1, std::max(1, K_act));

    struct WorkerAcc {
        double loss_sum = 0.0;
        double d_bg = 0.0, d_bcs = 0.0, d_ind_a1 = 0.0, d_ind_a2 = 0.0, d_w_align = 0.0;
        std::vector<double> d_w_rg;
        std::vector<float> d_k_copy;
    };
    std::vector<WorkerAcc> accs(static_cast<std::size_t>(n_thr));
    for (int t = 0; t < n_thr; ++t) {
        accs[static_cast<std::size_t>(t)].d_w_rg.assign(static_cast<std::size_t>(Dc), 0.0);
        accs[static_cast<std::size_t>(t)].d_k_copy.assign(static_cast<std::size_t>(N_b) * Dc, 0.0f);
    }

    const double inv_sqrt_dc = 1.0 / std::sqrt(static_cast<double>(Dc));
    constexpr float kMainW = 0.98f;
    constexpr float kRegW = 0.02f;
    const float reg_each = kRegW / static_cast<float>(V_short);

    auto run_range = [&](int tid, int k0, int k1) {
        WorkerAcc& acc = accs[static_cast<std::size_t>(tid)];
        std::vector<float> p_vocab(static_cast<std::size_t>(V_short));
        std::vector<double> scores, a_copy, m1_v, m2_v;
        std::vector<double> r_copy(static_cast<std::size_t>(Dc), 0.0);
        std::vector<double> dr_copy(static_cast<std::size_t>(Dc), 0.0);

        for (int k = k0; k < k1; ++k) {
            const int r = act_rows[static_cast<std::size_t>(k)];
            const int base_r = act_seq_base[static_cast<std::size_t>(k)];
            const int ns = act_ns[static_cast<std::size_t>(k)];
            const int ctx_len = r - base_r + 1;
            const float* zk = z_act.data() + static_cast<std::size_t>(k) * V_short;
            const float* qk = qc_act.data() + static_cast<std::size_t>(k) * Dc;

            // 1. Vocab softmax (vectorizable float exp with exact double accumulation)
            float vmax_f = -1e30f;
            for (int v = 0; v < V_short; ++v) if (zk[v] > vmax_f) vmax_f = zk[v];
            const double vmax = static_cast<double>(vmax_f);
            double vsum = 0.0;
            for (int v = 0; v < V_short; ++v) {
                const float e = std::exp(zk[v] - vmax_f);
                p_vocab[static_cast<std::size_t>(v)] = e;
                vsum += static_cast<double>(e);
            }
            const double inv_vsum = 1.0 / std::max(vsum, 1e-30);
            const float inv_vsum_f = static_cast<float>(inv_vsum);
            const double log_vsum = std::log(std::max(vsum, 1e-30));
            double sum_z_shift = 0.0;
            for (int v = 0; v < V_short; ++v) {
                p_vocab[static_cast<std::size_t>(v)] *= inv_vsum_f;
                sum_z_shift += static_cast<double>(zk[v] - vmax_f);
            }
            const double mean_log_pv = (sum_z_shift / static_cast<double>(V_short)) - log_vsum;

            // 2. Copy attention over [base_r .. r] with 1-gram & 2-gram induction continuation
            scores.assign(static_cast<std::size_t>(ctx_len), -1e30);
            a_copy.assign(static_cast<std::size_t>(ctx_len), 0.0);
            m1_v.assign(static_cast<std::size_t>(ctx_len), 0.0);
            m2_v.assign(static_cast<std::size_t>(ctx_len), 0.0);
            double smax = -1e30;
            int valid_cnt = 0;
            const int32_t cur_r_s = sl_raw[static_cast<std::size_t>(r)];
            const int32_t prev_r_s = (r > base_r) ? sl_raw[static_cast<std::size_t>(r - 1)] : -1;

            for (int off = 0; off < ctx_len; ++off) {
                const int j = base_r + off;
                if (sl_raw[static_cast<std::size_t>(j)] < 0) continue;
                const float* kj = k_copy.data() + static_cast<std::size_t>(j) * Dc;
                double dot = 0.0;
                for (int d = 0; d < Dc; ++d) dot += static_cast<double>(qk[d]) * static_cast<double>(kj[d]);
                double m1 = 0.0, m2 = 0.0;
                if (j > base_r && j < r && tok_eq(sl_raw[static_cast<std::size_t>(j - 1)], cur_r_s, alt_short)) {
                    m1 = 1.0;
                    if (j > base_r + 1 && r > base_r && tok_eq(sl_raw[static_cast<std::size_t>(j - 2)], prev_r_s, alt_short)) {
                        m2 = 1.0;
                    }
                }
                m1_v[static_cast<std::size_t>(off)] = m1;
                m2_v[static_cast<std::size_t>(off)] = m2;
                const double sc = dot * inv_sqrt_dc + static_cast<double>(ind_a1) * m1 + static_cast<double>(ind_a2) * m2;
                scores[static_cast<std::size_t>(off)] = sc;
                if (sc > smax) smax = sc;
                ++valid_cnt;
            }

            const double gs = 1.0 / (1.0 + std::exp(-static_cast<double>(gs_act[static_cast<std::size_t>(k)] + b_cs)));
            double p_copy_ns = 0.0;
            double dp_copy_dgs = 0.0;
            double wrg_dot = 0.0;
            double c_align = 0.0;
            std::fill(r_copy.begin(), r_copy.end(), 0.0);

            if (valid_cnt > 0) {
                double csum = 0.0;
                for (int off = 0; off < ctx_len; ++off) {
                    if (sl_raw[static_cast<std::size_t>(base_r + off)] < 0) continue;
                    const double e = std::exp(scores[static_cast<std::size_t>(off)] - smax);
                    a_copy[static_cast<std::size_t>(off)] = e;
                    csum += e;
                }
                const double inv_csum = 1.0 / std::max(csum, 1e-30);
                for (int off = 0; off < ctx_len; ++off) {
                    const int j = base_r + off;
                    const int32_t sid = sl_raw[static_cast<std::size_t>(j)];
                    if (sid < 0) continue;
                    const double a = a_copy[static_cast<std::size_t>(off)] * inv_csum;
                    a_copy[static_cast<std::size_t>(off)] = a;
                    const float* kj = k_copy.data() + static_cast<std::size_t>(j) * Dc;
                    for (int d = 0; d < Dc; ++d) r_copy[static_cast<std::size_t>(d)] += a * static_cast<double>(kj[d]);
                    const int32_t alt = (sid < static_cast<int32_t>(alt_short.size())) ? alt_short[static_cast<std::size_t>(sid)] : -1;
                    if (alt >= 0 && alt != sid) {
                        const double w_ns = (sid == ns ? (1.0 - gs) : 0.0) + (alt == ns ? gs : 0.0);
                        const double dw_dgs = (alt == ns ? 1.0 : 0.0) - (sid == ns ? 1.0 : 0.0);
                        p_copy_ns += a * w_ns;
                        dp_copy_dgs += a * dw_dgs;
                    } else if (sid == ns) {
                        p_copy_ns += a;
                    }
                }
                double q_dot_r = 0.0;
                for (int d = 0; d < Dc; ++d) {
                    wrg_dot += static_cast<double>(w_rg_eff[static_cast<std::size_t>(d)]) * r_copy[static_cast<std::size_t>(d)];
                    q_dot_r += static_cast<double>(qk[d]) * r_copy[static_cast<std::size_t>(d)];
                }
                c_align = q_dot_r * inv_sqrt_dc;
            }

            const double g_tot_logit = static_cast<double>(gc_act[static_cast<std::size_t>(k)] + b_cg) + wrg_dot + static_cast<double>(w_align) * c_align;
            const double g_raw = 1.0 / (1.0 + std::exp(-g_tot_logit));
            const double g = (valid_cnt > 0) ? g_raw : 0.0;
            const bool fcopy = (k < static_cast<int>(force_copy_only.size()) && force_copy_only[static_cast<std::size_t>(k)] != 0);
            const double pv_ns = fcopy ? 0.0 : (std::exp(static_cast<double>(zk[ns]) - vmax) * inv_vsum);
            const double p_tot_ns = (1.0 - g) * pv_ns + g * p_copy_ns;
            const double P = p_tot_ns + 1e-12;

            acc.loss_sum += static_cast<double>(kMainW) * (-std::log(P))
                          + static_cast<double>(kRegW) * (-mean_log_pv);

            // 3. Analytical gradients (exact!)
            const float gamma_v = static_cast<float>(static_cast<double>(kMainW) * (1.0 - g) * pv_ns / P);
            float* dzk = out.dZ_act.data() + static_cast<std::size_t>(k) * V_short;
            const float coeff_pv = gamma_v + kRegW;
            for (int v = 0; v < V_short; ++v) {
                dzk[v] = (coeff_pv * p_vocab[static_cast<std::size_t>(v)] - reg_each) * inv_scale_batch;
            }
            if (!fcopy && ns >= 0 && ns < V_short) {
                dzk[ns] -= gamma_v * inv_scale_batch;
            }

            if (valid_cnt > 0) {
                const double dg_d = static_cast<double>(kMainW) * (-(p_copy_ns - pv_ns) / P) * g * (1.0 - g) * static_cast<double>(inv_scale_batch);
                out.d_gc_act[static_cast<std::size_t>(k)] = static_cast<float>(dg_d);
                acc.d_bg += dg_d;
                acc.d_w_align += dg_d * c_align;

                const double dgs_d = (-static_cast<double>(kMainW) * g / P) * dp_copy_dgs * gs * (1.0 - gs) * static_cast<double>(inv_scale_batch);
                out.d_gs_act[static_cast<std::size_t>(k)] = static_cast<float>(dgs_d);
                acc.d_bcs += dgs_d;

                float* dqk = out.d_qc_act.data() + static_cast<std::size_t>(k) * Dc;
                double dr_dot_r = 0.0;
                const double wa_s = static_cast<double>(w_align) * inv_sqrt_dc;
                for (int d = 0; d < Dc; ++d) {
                    const double rd = r_copy[static_cast<std::size_t>(d)];
                    acc.d_w_rg[static_cast<std::size_t>(d)] += dg_d * rd;
                    dqk[d] += static_cast<float>(dg_d * wa_s * rd);
                    const double drd = dg_d * (static_cast<double>(w_rg_eff[static_cast<std::size_t>(d)]) + wa_s * static_cast<double>(qk[d]));
                    dr_copy[static_cast<std::size_t>(d)] = drd;
                    dr_dot_r += drd * rd;
                }

                const double base_ds = -static_cast<double>(kMainW) * g / P * static_cast<double>(inv_scale_batch);
                for (int off = 0; off < ctx_len; ++off) {
                    const int j = base_r + off;
                    const int32_t sid = sl_raw[static_cast<std::size_t>(j)];
                    if (sid < 0) continue;
                    const double a = a_copy[static_cast<std::size_t>(off)];
                    const float* kj = k_copy.data() + static_cast<std::size_t>(j) * Dc;
                    float* dkj = acc.d_k_copy.data() + static_cast<std::size_t>(j) * Dc;

                    double dr_dot_kj = 0.0;
                    for (int d = 0; d < Dc; ++d) {
                        dr_dot_kj += dr_copy[static_cast<std::size_t>(d)] * static_cast<double>(kj[d]);
                        dkj[d] += static_cast<float>(a * dr_copy[static_cast<std::size_t>(d)]);
                    }

                    const int32_t alt = (sid < static_cast<int32_t>(alt_short.size())) ? alt_short[static_cast<std::size_t>(sid)] : -1;
                    double w_ns = 0.0;
                    if (alt >= 0 && alt != sid) {
                        w_ns = (sid == ns ? (1.0 - gs) : 0.0) + (alt == ns ? gs : 0.0);
                    } else {
                        w_ns = (sid == ns) ? 1.0 : 0.0;
                    }
                    const double ds_j = a * (base_ds * (w_ns - p_copy_ns) + (dr_dot_kj - dr_dot_r));
                    if (ds_j == 0.0) continue;
                    acc.d_ind_a1 += ds_j * m1_v[static_cast<std::size_t>(off)];
                    acc.d_ind_a2 += ds_j * m2_v[static_cast<std::size_t>(off)];
                    const float w_s = static_cast<float>(ds_j * inv_sqrt_dc);
                    for (int d = 0; d < Dc; ++d) {
                        dqk[d] += w_s * kj[d];
                        dkj[d] += w_s * qk[d];
                    }
                }
            }
        }
    };

    if (n_thr == 1) {
        run_range(0, 0, K_act);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(n_thr));
        for (int t = 0; t < n_thr; ++t) {
            const int k0 = (K_act * t) / n_thr;
            const int k1 = (K_act * (t + 1)) / n_thr;
            workers.emplace_back(run_range, t, k0, k1);
        }
        for (auto& th : workers) th.join();
    }

    // Deterministic reduction across threads in index order
    double d_bg_s = 0.0, d_bcs_s = 0.0, d_a1_s = 0.0, d_a2_s = 0.0, d_wa_s = 0.0;
    std::vector<double> d_wrg_s(static_cast<std::size_t>(Dc), 0.0);
    std::vector<float> d_k_copy(static_cast<std::size_t>(N_b) * Dc, 0.0f);
    for (int t = 0; t < n_thr; ++t) {
        const WorkerAcc& acc = accs[static_cast<std::size_t>(t)];
        out.loss_sum += acc.loss_sum;
        d_bg_s += acc.d_bg;
        d_bcs_s += acc.d_bcs;
        d_a1_s += acc.d_ind_a1;
        d_a2_s += acc.d_ind_a2;
        d_wa_s += acc.d_w_align;
        for (int d = 0; d < Dc; ++d) d_wrg_s[static_cast<std::size_t>(d)] += acc.d_w_rg[static_cast<std::size_t>(d)];
        for (std::size_t idx = 0; idx < d_k_copy.size(); ++idx) d_k_copy[idx] += acc.d_k_copy[idx];
    }
    out.d_bg = static_cast<float>(d_bg_s);
    out.d_bcs = static_cast<float>(d_bcs_s);
    out.d_ind_a1 = static_cast<float>(d_a1_s);
    out.d_ind_a2 = static_cast<float>(d_a2_s);
    out.d_w_align = static_cast<float>(d_wa_s);
    for (int d = 0; d < Dc; ++d) out.d_w_rg[static_cast<std::size_t>(d)] = static_cast<float>(d_wrg_s[static_cast<std::size_t>(d)]);

    // Split d_k_copy[j] back into d_kc_cur[j], d_kc_prev[j - 1], and optional d_kc_next[j + 1]
    for (int j = 0; j < N_b; ++j) {
        const float* dkj = d_k_copy.data() + static_cast<std::size_t>(j) * Dc;
        float* dcur = out.d_kc_cur.data() + static_cast<std::size_t>(j) * Dc;
        for (int d = 0; d < Dc; ++d) dcur[d] += dkj[d];
        if (j > 0 && !is_start[static_cast<std::size_t>(j)]) {
            float* dprev = out.d_kc_prev.data() + static_cast<std::size_t>(j - 1) * Dc;
            for (int d = 0; d < Dc; ++d) dprev[d] += dkj[d];
        }
        if (use_next[static_cast<std::size_t>(j)]) {
            float* dnxt = out.d_kc_next.data() + static_cast<std::size_t>(j + 1) * Dc;
            for (int d = 0; d < Dc; ++d) dnxt[d] += dkj[d];
        }
    }
    return out;
}

}  // namespace sliver_copy
