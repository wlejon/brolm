#pragma once

// In-library online DAgger / micro-fine-tuning trainer for standalone ReflexModel
// checkpoints (brolm_qwen4_reflex_micro). Loads an existing safetensors checkpoint
// into FP32 trainable GPU tensors, runs exact varlen GPU forward/backward + AdamW
// (supporting both shortlist cross-entropy and pointer-generator copy heads with
// optional copy_wk_next), and exports directly back to ReflexModel format.

#include "brolm/hf_reflex.h"

#include "brotensor/tensor.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace brolm::hf {

struct ReflexTrainConfig {
    float lr = 5e-4f;
    float weight_decay = 0.01f;
    float label_smoothing = 0.02f;
};

struct ReflexTrainMetrics {
    double loss = 0.0;
    int active_tokens = 0;
    int step = 0;
};

class ReflexTrainer {
public:
    static std::unique_ptr<ReflexTrainer> from_checkpoint(
        const std::string& dir,
        const ReflexTrainConfig& cfg = {});

    ReflexTrainMetrics train_step(
        const std::vector<std::vector<int32_t>>& sequences,
        const std::vector<int>& prompt_lens,
        float lr_override = -1.0f,
        const std::vector<int32_t>* space_peers = nullptr);

    void save(const std::string& out_dir) const;
    std::unique_ptr<ReflexModel> load_model() const;
    // In-place GPU D2D weight synchronization into an existing live ReflexModel
    // (casts FP32 weights -> dst compute dtype, updates host embed tables, resets KV cache).
    bool sync_to_model(ReflexModel& dst, std::string* err = nullptr) const;

    const ReflexConfig& config() const { return cfg_; }
    brotensor::Device device() const { return dev_; }
    int step() const { return step_; }
    bool has_copy_head() const { return has_copy_head_; }
    bool has_copy_next() const { return has_copy_next_; }
    float lr() const { return tcfg_.lr; }
    void set_lr(float v) { tcfg_.lr = v; }

private:
    ReflexTrainer() = default;

    struct LayerTrain {
        brotensor::Tensor ln1_g, w_q, w_k, w_v, w_o, ln2_g, w_gate_up, w_down;
    };
    struct AdamSlot {
        brotensor::Tensor* w = nullptr;
        brotensor::Tensor* g = nullptr;
        brotensor::Tensor m, v;
        bool decay = true;
    };

    void register_slot(brotensor::Tensor& w, brotensor::Tensor& g, bool decay);
    void build_entries(
        std::deque<std::vector<float>>& f32_keep,
        std::deque<std::vector<uint16_t>>& f16_keep,
        std::vector<brotensor::safetensors::WriteEntry>& entries) const;

    ReflexConfig cfg_;
    ReflexTrainConfig tcfg_;
    brotensor::Device dev_ = brotensor::Device::CPU;
    std::string src_dir_;
    int step_ = 0;

    std::vector<int32_t> shortlist_ids_;
    std::vector<int32_t> vocab_to_short_;

    brotensor::Tensor tok_embed_, d_tok_;
    brotensor::Tensor ple_table_, d_ple_;
    std::vector<LayerTrain> layers_, d_layers_;
    brotensor::Tensor final_g_, d_fg_;
    brotensor::Tensor w_head_, d_hd_;

    bool has_copy_head_ = false;
    bool has_copy_strip_ = false;
    bool has_copy_next_ = false;
    int copy_dim_ = 0;
    brotensor::Tensor w_cq_, d_cq_;
    brotensor::Tensor w_ck_, d_ck_;
    brotensor::Tensor w_ck_prev_, d_ckp_;
    brotensor::Tensor w_ck_next_, d_ckn_;
    brotensor::Tensor w_cg_, d_cg_;
    brotensor::Tensor b_cg_, d_bcg_;
    brotensor::Tensor w_cs_, d_cs_;
    brotensor::Tensor b_cs_, d_bcs_;
    brotensor::Tensor copy_ind_, d_ind_;
    brotensor::Tensor w_rg_, d_wrg_;
    brotensor::Tensor w_align_, d_walign_;
    std::vector<int32_t> alt_short_;

    brotensor::Tensor head_off_d_;
    brotensor::Tensor db_D_, db_2I_, db_V_, db_Dc_, db_1_;
    std::vector<AdamSlot> slots_;
};

}  // namespace brolm::hf
