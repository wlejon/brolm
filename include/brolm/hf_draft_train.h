#pragma once

// FP32 GPU distillation trainer for brolm::hf's EAGLE-PLE micro-drafter.
//
// Runs packed multi-sequence batches (B chunks x T transitions = N rows) via
// brotensor's Vulkan/CUDA/CPU backward ops (flash_attention_varlen_backward,
// rope_apply_backward, swiglu_backward, rms_norm_backward,
// embedding_lookup_backward, softmax_xent_fused_batched, mse_vec_backward,
// adam_step), with 2-step EAGLE self-feeding rollout BPTT through gather_rows /
// scatter_rows_add.

#include "brolm/hf_draft.h"

#include "brotensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace brolm::hf {

struct DraftTrainConfig {
    float kl_temp = 1.0f;
    float feat_weight = 0.5f;
    float step2_weight = 0.5f;
    float step2_mix_prob = 0.5f;
    float ple_dropout = 0.20f;
    float lr = 8e-4f;
    float lr_ple = 8e-4f;
    float weight_decay = 0.02f;
    float ple_weight_decay = 0.03f;
    float beta1 = 0.9f;
    float beta2 = 0.95f;
    float eps = 1e-8f;
    float grad_clip = 1.0f;
    uint64_t seed = 0x42421337ULL;
};

struct DraftTrainMetrics {
    double total_loss = 0.0;
    double kl_loss_1 = 0.0;
    double feat_mse_1 = 0.0;
    double kl_loss_2 = 0.0;
    double feat_mse_2 = 0.0;
    float top1_agree_1 = 0.0f;
    float top1_agree_2 = 0.0f;
    float grad_norm = 0.0f;
};

struct DraftLayerTrainW {
    brotensor::Tensor ln1_g, w_q, w_k, w_v, w_o;
    brotensor::Tensor ln2_g, w_gate_up, w_down;
};

struct DraftParamSlot {
    std::string name;
    brotensor::Tensor* param = nullptr;
    brotensor::Tensor* grad = nullptr;
    brotensor::Tensor m, v;
    bool is_ple = false;
    bool decay = true;
};

class DraftTrainer {
public:
    DraftTrainer(const DraftConfig& cfg,
                 const std::vector<int32_t>& shortlist_ids,
                 const brotensor::Tensor& w_head_short_f32,
                 brotensor::Device dev,
                 const DraftTrainConfig& tcfg = {});

    const DraftConfig& config() const { return cfg_; }
    const DraftTrainConfig& train_config() const { return tcfg_; }
    brotensor::Device device() const { return dev_; }

    // Packed batch of B chunks, each of length T transitions (N = B * T):
    //   h_in_f32:     (N, H) FP32 teacher hidden states h[b, 0..T-1]
    //   h_target_f32: (N, H) FP32 teacher hidden states h[b, 1..T]
    //   e_in_f32:     (N, H) FP32 token embeddings of tok[b, 1..T]
    //   b0_idx, b1_idx: length N INT32 host PLE bucket indices
    //   mix_mask:     optional length N uint8 (0/1); if null, sampled at step2_mix_prob (t==0 always 0).
    // Computes forward + loss + analytical gradients (zeroing grads first).
    DraftTrainMetrics forward_backward(int B, int T,
                                       const brotensor::Tensor& h_in_f32,
                                       const brotensor::Tensor& h_target_f32,
                                       const brotensor::Tensor& e_in_f32,
                                       const int32_t* host_b0_idx,
                                       const int32_t* host_b1_idx,
                                       const uint8_t* host_mix_mask = nullptr,
                                       bool compute_grad = true);

    // Global L2 gradient clipping + decoupled AdamW update with LR multiplier `lr_scale`.
    float step_adamw(float lr_scale);

    // Export weights into `<dir>/config.json` and `<dir>/model.safetensors`
    // in the exact fused FP16/FP32 format `DraftModel::load` expects.
    void save_checkpoint(const std::string& dir) const;

    // Access all trainable parameter/gradient slots (for gradient checking & diagnostics).
    const std::vector<DraftParamSlot>& param_slots() const { return slots_; }
    std::vector<DraftParamSlot>& param_slots() { return slots_; }

private:
    struct PassCache {
        brotensor::Tensor hn, en, ple_keep;
        std::vector<brotensor::Tensor> u_in;   // size layers + 1
        std::vector<brotensor::Tensor> u_mid;  // size layers
        std::vector<brotensor::Tensor> x1, q_raw, k_raw, q, k, v, attn;
        std::vector<brotensor::Tensor> x2, gu, mlp;
        brotensor::Tensor x_fin, h_hat;
    };

    void ensure_packed_tables(int B, int T);
    void zero_grads();
    void forward_pass(int B, int T, const brotensor::Tensor& h_in, const brotensor::Tensor& e_in,
                      const brotensor::Tensor& b0_dev, const brotensor::Tensor& b1_dev,
                      bool apply_ple_dropout, PassCache& c);
    void backward_pass(int B, int T, const brotensor::Tensor& h_in, const brotensor::Tensor& e_in,
                       const brotensor::Tensor& b0_dev, const brotensor::Tensor& b1_dev, const PassCache& c,
                       const brotensor::Tensor& d_h_hat, brotensor::Tensor& d_h_in_out);
    void loss_for_pass(int N, const brotensor::Tensor& h_hat, const brotensor::Tensor& h_target,
                       const brotensor::Tensor& p_teach, const std::vector<int32_t>& teach_argmax,
                       float loss_scale, bool need_grad, double& kl_out, double& mse_out, float& top1_out,
                       brotensor::Tensor& d_h_hat_out);

    DraftConfig cfg_;
    DraftTrainConfig tcfg_;
    brotensor::Device dev_;
    std::vector<int32_t> shortlist_ids_;
    brotensor::Tensor w_head_short_;  // (V_short, H) FP32 frozen

    // Trainable FP32 parameters
    brotensor::Tensor g_h_, g_e_, w_h_, w_e_, ple_table_;
    std::vector<DraftLayerTrainW> layers_;
    brotensor::Tensor final_g_, w_out_;

    // Matching FP32 gradients
    brotensor::Tensor dg_h_, dg_e_, dw_h_, dw_e_, dple_table_;
    std::vector<DraftLayerTrainW> dlayers_;
    brotensor::Tensor dfinal_g_, dw_out_;

    // Pre-sized dummy bias grads required by linear_backward_batched
    brotensor::Tensor db_H_, db_D_, db_2I_;

    // Packed RoPE & cu_seqlens tables + softmax head offsets
    int cached_B_ = 0, cached_T_ = 0;
    brotensor::Tensor cos_rep_, sin_rep_, cu_seqlens_, head_offsets_;
    std::vector<float> inv_freq_;

    // AdamW slots & RNG
    std::vector<DraftParamSlot> slots_;
    int adam_step_ = 0;
    uint64_t rng_state_ = 0;
};

}  // namespace brolm::hf
