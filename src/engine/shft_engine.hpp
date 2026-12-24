#pragma once

#include "core/arena.hpp"
#include "core/config.hpp"
#include "core/gpu_types.hpp"
#include "core/pipeline.hpp"
#include "core/vk_context.hpp"
#include "engine/fmr.hpp"
#include "engine/irm.hpp"
#include "engine/scheduler.hpp"
#include "io/gguf.hpp"
#include "io/safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace shft {

struct LoRAAdapterGPU {
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    uint32_t max_rank = 16;

    BufferSlice A;     // [max_rank, in_dim] fp32 master
    BufferSlice B;     // [out_dim, max_rank] fp32 master
    BufferSlice dA;    // [max_rank, in_dim] fp32 accumulated grad
    BufferSlice dB;    // [out_dim, max_rank] fp32 accumulated grad
    BufferSlice mA, vA;
    BufferSlice mB, vB;
    BufferSlice h;     // [T, max_rank] saved intermediate activation for backward
};

struct TransformerLayerGPU {
    uint32_t idx = 0;

    // Frozen base weights (dtype = cfg.flags.base_weight_dtype)
    BufferSlice norm1_w; // [C] fp32
    BufferSlice wq;      // [H*D, C]
    BufferSlice wk;      // [H_kv*D, C]
    BufferSlice wv;      // [H_kv*D, C]
    BufferSlice wo;      // [C, H*D]
    BufferSlice norm2_w; // [C] fp32
    BufferSlice wgate;   // [I, C]
    BufferSlice wup;     // [I, C]
    BufferSlice wdown;   // [C, I]

    // Adaptive-Rank LoRA adapters (Q, V, O, Gate, Up, Down)
    LoRAAdapterGPU lora_q;
    LoRAAdapterGPU lora_v;
    LoRAAdapterGPU lora_o;
    LoRAAdapterGPU lora_gate;
    LoRAAdapterGPU lora_up;
    LoRAAdapterGPU lora_down;

    // Saved activations for backward (only needed for active layers l > L_c in Stage 2)
    BufferSlice x_in;     // [T, C]
    BufferSlice x_norm1;  // [T, C]
    BufferSlice rstd1;    // [T]
    BufferSlice q_rope;   // [T, H*D]
    BufferSlice k_rope;   // [T, H_kv*D]
    BufferSlice v_proj;   // [T, H_kv*D]
    BufferSlice attn_out; // [T, H*D]
    BufferSlice lse;      // [B*H*S]
    BufferSlice x_mid;    // [T, C]
    BufferSlice x_norm2;  // [T, C]
    BufferSlice rstd2;    // [T]
    BufferSlice gate;     // [T_mlp, I]
    BufferSlice up;       // [T_mlp, I]
    BufferSlice swiglu;   // [T_mlp, I]

    // Fixed-Cap Top-k routing buffers (for MLP branch when USE_TOKEN_SPARSE_TOPK=true)
    BufferSlice topk_scores; // [T]
    BufferSlice topk_idx;    // [K_cap]
    BufferSlice topk_mask;   // [T]
    BufferSlice mlp_in_sparse; // [K_cap, C]
};

struct StepMetrics {
    uint32_t epoch = 0;
    uint32_t step = 0;
    float loss = 0.0f;
    float global_grad_norm = 0.0f;
    bool skipped_nan = false;
    double step_ms = 0.0;
    double tokens_per_sec = 0.0;
    uint64_t arena_used_bytes = 0;
    uint64_t vram_usage_bytes = 0;
};

class SHFTEngine {
public:
    SHFTEngine() = default;
    ~SHFTEngine();

    bool init(const SHFTConfig& cfg, bool init_b_nonzero = false);
    void shutdown();

    // Run full multi-epoch training (Stage 1 Warmup -> 2-Stage Freeze + IRM Cache -> Stage 2 Recycled)
    std::vector<StepMetrics> run_training(const std::vector<std::vector<uint32_t>>& dataset_inputs,
                                          const std::vector<std::vector<uint32_t>>& dataset_targets);

    // Run exact single-or-multi-step verification and dump all tensors/stats for PyTorch comparison
    bool run_verification_and_dump(const SHFTConfig& cfg, const std::string& dump_dir, uint32_t num_opt_steps);

    // Run real-model BF16 MLP verification directly using weights from Model/model.safetensors-*
    static bool run_real_model_mlp_verify(const VulkanContext& ctx,
                                          const std::string& shader_dir,
                                          const std::string& safetensors_path,
                                          const std::string& dump_dir,
                                          WeightDType test_dtype,
                                          CoopMatrixMode coop_mode);

    const VulkanContext& ctx() const { return ctx_; }
    const FreezeManagementRouter& fmr() const { return fmr_; }
    const ComputeScheduler& scheduler() const { return sched_; }
    uint64_t total_arena_bytes() const { return weights_arena_.used() + act_arena_.used() + lora_arena_.used(); }

private:
    void create_pipelines();
    bool allocate_and_init_weights(bool init_b_nonzero);
    void allocate_activations_and_workspace();
    uint64_t weight_bytes(uint32_t rows, uint32_t cols) const;

    // Command recording helpers (all BDA + Push Constants, zero descriptors)
    void cmd_gemm(VkCommandBuffer cb, uint64_t a, uint64_t b, uint64_t c, uint64_t bias,
                  uint32_t M, uint32_t N, uint32_t K, WeightDType dtype, uint32_t flags = 0, float alpha = 1.0f);
    void cmd_rmsnorm_rope(VkCommandBuffer cb, uint64_t x, uint64_t w, uint64_t y, uint64_t rstd,
                          uint32_t T, uint32_t S, uint32_t C, uint32_t head_dim, uint32_t mode);
    void cmd_dequant_rmsnorm(VkCommandBuffer cb, const IRMSlotSlices& slot, uint64_t w, uint64_t y,
                             uint64_t raw_out, uint64_t rstd, uint32_t T);
    void cmd_gqa_fwd(VkCommandBuffer cb, uint64_t q, uint64_t k, uint64_t v, uint64_t o, uint64_t lse);
    void cmd_gqa_bwd(VkCommandBuffer cb, uint64_t q, uint64_t k, uint64_t v, uint64_t o, uint64_t lse,
                     uint64_t do_p, uint64_t dq, uint64_t dk, uint64_t dv);
    void cmd_swiglu(VkCommandBuffer cb, uint64_t gate, uint64_t up, uint64_t out, uint64_t dgate, uint64_t dup,
                    uint64_t mask, uint32_t T, uint32_t I, uint32_t mode);
    void cmd_lora_fwd(VkCommandBuffer cb, const LoRAAdapterGPU& lora, uint32_t active_rank,
                      uint64_t x, uint64_t y, uint32_t T, uint64_t idx_ptr = 0);
    void cmd_lora_bwd(VkCommandBuffer cb, const LoRAAdapterGPU& lora, uint32_t active_rank, bool compute_wgrad,
                      uint64_t x, uint64_t dy, uint64_t dx, uint32_t T, uint64_t idx_ptr = 0);
    void cmd_aux(VkCommandBuffer cb, const PushConstAux& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);

    // Layer Forward & Backward recording
    void record_layer_forward(VkCommandBuffer cb, uint32_t l, bool use_fused_irm_input, const IRMSlotSlices* irm_slot);
    void record_layer_backward(VkCommandBuffer cb, uint32_t l);

    // Record 2-stream CBs: CB_MicroStep (chunked by TDR) and CB_OptimizerStep
    void record_micro_step(uint32_t start_layer, bool from_irm, const IRMSlotSlices* irm_slot);
    void record_optimizer_step(uint32_t opt_step_idx);

    // Warmup helpers: observe layer grad norms for FMR, populate IRM cache after Stage 1 lock
    void measure_layer_grad_norms_for_fmr();
    void populate_irm_cache(const std::vector<std::vector<uint32_t>>& dataset_inputs);
    LayerStatsResult dump_buffer_stats(const BufferSlice& buf, uint32_t count);

    SHFTConfig cfg_{};
    VulkanContext ctx_;
    PipelineManager pipes_;
    ComputeScheduler sched_;
    FreezeManagementRouter fmr_;
    IntegratedRecyclingManager irm_;

    StaticArena weights_arena_;
    StaticArena lora_arena_;
    StaticArena act_arena_;

    bool using_coop_matrix_ = false;
    uint32_t total_tokens_ = 0;
    uint32_t topk_cap_ = 64;

    // Model global buffers
    BufferSlice embed_tokens_;   // [V, C]
    BufferSlice final_norm_w_;   // [C] fp32
    BufferSlice lm_head_;        // [V, C]
    std::vector<TransformerLayerGPU> layers_;

    // Shared / Ping-pong activations & workspace
    BufferSlice input_ids_;      // [T] u32
    BufferSlice target_ids_;     // [T] u32
    BufferSlice x_embed_;        // [T, C]
    BufferSlice x_final_norm_;   // [T, C]
    BufferSlice rstd_final_;     // [T]
    BufferSlice logits_;         // [T, V]
    BufferSlice dlogits_;        // [T, V]
    BufferSlice losses_;         // [T]

    // Ping-pong backward scratch buffers (reused across all layers -> minimal Peak VRAM!)
    BufferSlice dx_cur_;         // [T, C]
    BufferSlice dx_tmp_;         // [T, C]
    BufferSlice dq_tmp_;         // [T, H*D]
    BufferSlice dk_tmp_;         // [T, H_kv*D]
    BufferSlice dv_tmp_;         // [T, H_kv*D]
    BufferSlice dattn_tmp_;      // [T, H*D]
    BufferSlice dgate_tmp_;      // [T, I]
    BufferSlice dup_tmp_;        // [T, I]
    BufferSlice dswiglu_tmp_;    // [T, I]
    BufferSlice lora_dh_tmp_;    // [T, r_max]
    BufferSlice mlp_out_sparse_; // [K_cap, C]
    BufferSlice dmlp_in_sparse_; // [K_cap, C]
    BufferSlice dmlp_out_sparse_;// [K_cap, C]

    // Optimizer & Reduction buffers
    BufferSlice reduce_partials_;// [max_partials] fp32
    BufferSlice nan_flag_;       // [1] u32
    BufferSlice global_norm_out_;// [2] fp32 ([0]=norm, [1]=clip_scale)
    BufferSlice stats_out_;      // LayerStatsResult

    // Keep host copies of initial weights only in verify mode
    bool store_host_verify_weights_ = false;
    std::vector<float> host_embed_f32_;
    std::vector<float> host_final_norm_f32_;
    std::vector<float> host_lm_head_f32_;
    struct HostLayerCopy {
        std::vector<float> norm1, wq, wk, wv, wo, norm2, wgate, wup, wdown;
        std::vector<float> aq, bq, av, bv, ao, bo, ag, bg, au, bu, ad, bd;
    };
    std::vector<HostLayerCopy> host_layers_;
};

} // namespace shft
