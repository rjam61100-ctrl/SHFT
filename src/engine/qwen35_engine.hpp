#pragma once

#include "core/arena.hpp"
#include "core/config.hpp"
#include "core/gpu_types.hpp"
#include "core/pipeline.hpp"
#include "core/vk_context.hpp"
#include "engine/fmr.hpp"
#include "engine/irm.hpp"
#include "engine/scheduler.hpp"
#include "io/safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace shft {

struct Qwen35LoRA {
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    uint32_t max_rank = 16;
    BufferSlice A, B, dA, dB, mA, vA, mB, vB;
};

struct Qwen35LayerActGPU {
    // Saved forward activations per layer -> ZERO RECOMPUTE during backward (dead/recomputable bufs removed!)
    BufferSlice x_in;            // [T, C]
    BufferSlice rstd1;           // [T]
    BufferSlice x_mid;           // [T, C]
    BufferSlice x_norm2;         // [T, C]
    BufferSlice rstd2;           // [T]

    // MLP activations (swiglu_buf moved to shared scratch -> saves 1.15 GiB at B=2!)
    BufferSlice gate_buf;        // [T, I]
    BufferSlice up_buf;          // [T, I]
    BufferSlice lora_h_out;      // [T, r_max]
    BufferSlice lora_h_gate;     // [T, r_max]
    BufferSlice lora_h_up;       // [T, r_max]
    BufferSlice lora_h_down;     // [T, r_max]
    BufferSlice topk_idx;        // [K_cap]

    // Linear Attn activations (when !is_full_attn)
    BufferSlice qkv_pre_silu;    // [T, 8192]
    BufferSlice qkv_conv;        // [T, 8192]
    BufferSlice z_proj;          // [T, 4096]
    BufferSlice a_raw;           // [T, 32]
    BufferSlice beta_buf;        // [T, 32]
    BufferSlice g_buf;           // [T, 32]
    BufferSlice delta_out;       // [T, 4096]
    BufferSlice delta_norm_out;  // [T, 4096]
    BufferSlice delta_rstd;      // [T * 32]
    BufferSlice delta_ckpts;     // [num_ckpts, 32, 128, 128]

    // Full Attn activations (when is_full_attn)
    BufferSlice q_raw;           // [T, 4096]
    BufferSlice q_gate;          // [T, 4096]
    BufferSlice q_normed;        // [T, 4096]
    BufferSlice q_rstd;          // [T * 16]
    BufferSlice k_raw;           // [T, 1024]
    BufferSlice k_normed;        // [T, 1024]
    BufferSlice k_rstd;          // [T * 4]
    BufferSlice v_buf;           // [T, 1024]
    BufferSlice attn_raw;        // [T, 4096]
    BufferSlice attn_gated;      // [T, 4096]
    BufferSlice lse_buf;         // [16 * T]
};

struct Qwen35LayerGPU {
    uint32_t idx = 0;
    bool is_full_attn = false; // (idx % 4 == 3)

    // Common Zero-Centered RMSNorm weights (FP32 [2560])
    BufferSlice norm1_w;
    BufferSlice norm2_w;

    // Linear Attention (Gated DeltaNet) weights
    BufferSlice in_proj_qkv; // BF16 [8192, 2560]
    BufferSlice in_proj_z;   // BF16 [4096, 2560]
    BufferSlice in_proj_b;   // BF16 [32, 2560]
    BufferSlice in_proj_a;   // BF16 [32, 2560]
    BufferSlice conv1d_w;    // FP32 [8192, 4]
    BufferSlice a_log;       // FP32 [32]
    BufferSlice dt_bias;     // FP32 [32]
    BufferSlice lin_norm_w;  // FP32 [128]
    BufferSlice out_proj;    // BF16 [2560, 4096]

    // Full Gated GQA Attention weights
    BufferSlice q_proj;      // BF16 [8192, 2560]
    BufferSlice k_proj;      // BF16 [1024, 2560]
    BufferSlice v_proj;      // BF16 [1024, 2560]
    BufferSlice q_norm_w;    // FP32 [256]
    BufferSlice k_norm_w;    // FP32 [256]
    BufferSlice o_proj;      // BF16 [2560, 4096]

    // SwiGLU MLP weights (BF16)
    BufferSlice wgate;       // BF16 [9216, 2560]
    BufferSlice wup;         // BF16 [9216, 2560]
    BufferSlice wdown;       // BF16 [2560, 9216]

    // Adaptive-Rank LoRA adapters
    Qwen35LoRA lora_out;     // [4096 -> 2560]
    Qwen35LoRA lora_gate;    // [2560 -> 9216]
    Qwen35LoRA lora_up;      // [2560 -> 9216]
    Qwen35LoRA lora_down;    // [9216 -> 2560]

    Qwen35LayerActGPU act;
};

struct Qwen35TrainOptions {
    std::string model_dir;
    std::string data_dir;
    std::string out_dir;
    std::string shader_dir;
    uint32_t seq_len = 512;
    uint32_t batch_size = 1;       // Micro-batch size B (1 or 2 -> T_total = B * seq_len!)
    uint32_t num_epochs = 2;
    uint32_t grad_accum_steps = 4;
    uint32_t max_train_samples = 128;
    uint32_t max_val_samples = 32;
    uint32_t lora_r_max = 16;
    uint32_t lora_r_low = 4;
    float lora_alpha = 32.0f;
    float lr = 1.5e-4f;
    float weight_decay = 0.01f;
    float max_grad_norm = 1.0f;
    bool use_fmr_2stage = true;
    uint32_t fmr_prefix_layers = 16;
    bool use_token_sparse_topk = true;
    uint32_t topk_capacity = 384;
    bool use_wmma = true;          // VK_KHR_cooperative_matrix (FP16->FP32 Acc) 64x128 ColumnMajor WMMA!
    bool enable_validation = false;
};

class Qwen35SHFTEngine {
public:
    static constexpr uint32_t NUM_LAYERS = 32;
    static constexpr uint32_t C = 2560;
    static constexpr uint32_t I = 9216;
    static constexpr uint32_t V = 248320;
    static constexpr uint32_t FULL_H = 16;
    static constexpr uint32_t FULL_HKV = 4;
    static constexpr uint32_t FULL_D = 256;
    static constexpr uint32_t FULL_ROTARY = 64;
    static constexpr uint32_t LIN_HK = 16;
    static constexpr uint32_t LIN_HV = 32;
    static constexpr uint32_t LIN_D = 128;
    static constexpr uint32_t CKPT_STRIDE = 8;
    static constexpr uint32_t CE_CHUNK = 1024;  // FP16 in-place = 508 MB -> 1 SINGLE CHUNK for B=2 (2x less embed reads!)
    static constexpr uint32_t LM_SPLIT_K = 4;   // 4-way Split-K for LM Head Bwd (with M=1024 -> 640 WGs!)
    static constexpr float    LM_FP16_SCALE = 64.0f;
    static constexpr float RMS_EPS = 1e-6f;
    static constexpr float ROPE_THETA = 10000000.0f;

    Qwen35SHFTEngine() = default;
    ~Qwen35SHFTEngine();

    bool init(const Qwen35TrainOptions& opt);
    void shutdown();

    bool dump_forward_parity(const std::vector<uint32_t>& tokens, const std::string& dump_dir);
    void profile_breakdown();

    double evaluate_loss(const std::vector<std::vector<uint32_t>>& inputs,
                         const std::vector<std::vector<uint32_t>>& targets);

    bool run_production_training();
    bool export_lora(const std::string& out_dir) const;

private:
    void create_pipelines();
    bool load_qwen35_weights();
    void allocate_workspace();

    void cmd_gemm(VkCommandBuffer cb, uint64_t a, uint64_t b, uint64_t c,
                  uint32_t M, uint32_t N, uint32_t K, WeightDType dt, uint32_t flags = 0, uint32_t split_k = 1, float alpha = 1.0f);
    void cmd_cast_f16(VkCommandBuffer cb, uint64_t src_f32, uint64_t dst_f16, uint32_t elem_count);
    void cmd_cast_f32(VkCommandBuffer cb, uint64_t src_f16, uint64_t dst_f32, uint32_t elem_count);
    void cmd_qwen35(VkCommandBuffer cb, const PushConstQwen35& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void cmd_aux(VkCommandBuffer cb, const PushConstAux& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void cmd_lora_fwd(VkCommandBuffer cb, const Qwen35LoRA& lora, uint32_t rank,
                      uint64_t x, uint64_t h_buf, uint64_t y, uint32_t T, uint64_t idx_ptr = 0);
    void cmd_lora_bwd(VkCommandBuffer cb, const Qwen35LoRA& lora, uint32_t rank, bool compute_wgrad,
                      uint64_t x, uint64_t h_buf, uint64_t dy, uint64_t dx, uint32_t T, uint64_t idx_ptr = 0);

    void record_layer_forward(VkCommandBuffer cb, uint32_t l, bool use_sparse_mlp, bool save_delta_ckpt);
    void record_layer_backward(VkCommandBuffer cb, uint32_t l, bool use_sparse_mlp);

    float run_micro_step(const std::vector<uint32_t>& inp, const std::vector<uint32_t>& tgt,
                         uint32_t start_layer, const std::vector<IRMSlotSlices>& irm_slots,
                         VkSemaphore wait_sem, uint64_t wait_val,
                         bool do_backward, bool use_sparse_mlp);

    void run_optimizer_step(uint32_t opt_step_idx, float lr, float& out_gnorm, bool& out_nan);
    void observe_fmr_grad_norms();
    void populate_irm_cache(const std::vector<std::vector<uint32_t>>& train_in);

    Qwen35TrainOptions opt_{};
    VulkanContext ctx_;
    PipelineManager pipes_;
    ComputeScheduler sched_;
    FreezeManagementRouter fmr_;
    IntegratedRecyclingManager irm_;

    StaticArena weights_arena_;
    StaticArena lora_arena_;
    StaticArena act_arena_;
    StaticArena ws_arena_;

    bool using_wmma_ = false;
    bool use_fp16_act_cache_ = false;
    uint32_t ckpt_stride_ = CKPT_STRIDE;
    uint32_t B_ = 1;
    uint32_t S_ = 512;
    uint32_t T_ = 512; // Total tokens per micro-step = B_ * S_
    uint32_t topk_cap_ = 384;

    BufferSlice embed_tokens_; // BF16 [248320, 2560]
    BufferSlice final_norm_w_; // FP32 [2560]
    std::vector<Qwen35LayerGPU> layers_;

    // Shared scratch buffers (NOT per-layer!)
    BufferSlice input_ids_;      // [T] u32
    BufferSlice target_ids_;     // [T] u32
    BufferSlice x_final_in_;     // [T, C]
    BufferSlice x_final_norm_;   // [T, C]
    BufferSlice rstd_final_;     // [T]
    BufferSlice logits_chunk_;   // [CE_CHUNK, V] (used IN-PLACE for dLogits -> saves 508 MB!)
    BufferSlice losses_all_;     // [T]
    BufferSlice valid_pos_buf_;  // [T] u32 (for Masked Token Packing)
    BufferSlice valid_tgt_buf_;  // [T] u32
    BufferSlice x_packed_lm_;    // [T, C]
    BufferSlice dx_packed_lm_;   // [T, C]
    BufferSlice dx_splitk_lm_;   // [LM_SPLIT_K, CE_CHUNK, C]
    BufferSlice qk_norm_buf_;    // [T, 4096] (pre-normalized Q, K for DeltaNet)
    BufferSlice qk_invn_buf_;    // [T, 32]   (pre-computed Q, K inv norms)

    // Transient forward scratch (only live within a single layer's forward/backward)
    BufferSlice x_norm1_tmp_;    // [T, C] (shared across all 32 layers -> saves 320 MB at B=2!)
    BufferSlice a_f16_tmp_;      // [T, I] fp16 (shared GEMM A-operand cache -> enables fast_f16a everywhere!)
    BufferSlice gqa_di_buf_;     // [B, H, S] fp32 (precomputed D_i cache -> skips O reads in GQA bwd mode 1!)
    BufferSlice swiglu_tmp_;     // [T, I] (shared across all 32 layers -> saves 1.15 GiB at B=2!)
    BufferSlice qkv_raw_;        // [T, 8192]
    BufferSlice b_raw_;          // [T, 32]
    BufferSlice qg_buf_;         // [T, 8192]
    BufferSlice topk_scores_;    // [T]
    BufferSlice topk_mask_;      // [T]

    // Shared backward scratch (Ping-Pong reused across all 32 layers!)
    BufferSlice dx_cur_;         // [T, C]
    BufferSlice dx_tmp_;         // [T, C]
    BufferSlice dswiglu_;        // [T, I]
    BufferSlice dgate_;          // [T, I]
    BufferSlice dup_;            // [T, I]
    BufferSlice dout_proj_in_;   // [T, 4096]
    BufferSlice dattn_raw_;      // [T, 4096]
    BufferSlice dq_gate_;        // [T, 4096]
    BufferSlice dq_tmp_;         // [T, 4096]
    BufferSlice dk_tmp_;         // [T, 1024]
    BufferSlice dv_tmp_;         // [T, 1024]
    BufferSlice dq_norm_bwd_;    // [T, 4096]
    BufferSlice dk_norm_bwd_;    // [T, 1024]
    BufferSlice dqg_tmp_;        // [T, 8192]
    BufferSlice ddelta_o_;       // [T, 4096]
    BufferSlice dz_tmp_;         // [T, 4096]
    BufferSlice dqkv_part_f16_;  // [T, 32, 16, 256] FP16 (zero atomic contention, half VRAM & bandwidth!)
    BufferSlice dbeta_dg_sum_;   // [T, 64]   (hardware atomicAdd -> eliminates 3rd bwd barrier!)
    BufferSlice dconv_out_;      // [T, 8192]
    BufferSlice dqkv_raw_;       // [T, 8192]
    BufferSlice db_raw_;         // [T, 32]
    BufferSlice da_raw_;         // [T, 32]
    BufferSlice lora_dh_;        // [T, r_max]

    // Optimizer & Reduction
    BufferSlice reduce_partials_;
    BufferSlice nan_flag_;
    BufferSlice global_norm_out_;
    BufferSlice stats_out_;
};

} // namespace shft
