#pragma once

#include <cstdint>
#include <string>

namespace shft {

enum class WeightDType : uint32_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    Q4_0 = 3,
    Q4_K = 4,
};

enum class CoopMatrixMode : uint32_t {
    OFF  = 0,
    AUTO = 1,
    ON   = 2,
};

struct FeatureFlags {
    bool debug_dump_layer_stats = true;       // DEBUG_DUMP_LAYER_STATS
    WeightDType base_weight_dtype = WeightDType::BF16; // BASE_WEIGHT_DTYPE
    bool use_bda_push_const = true;           // USE_BDA_PUSH_CONST (always true in v2.0)
    CoopMatrixMode use_coop_matrix = CoopMatrixMode::AUTO; // USE_COOP_MATRIX
    bool use_tiled_gqa = true;                // USE_TILED_GQA
    bool use_grad_accum_cb = true;            // USE_GRAD_ACCUM_CB
    bool use_fmr_2stage = false;              // USE_FMR_2STAGE
    bool use_token_sparse_topk = false;       // USE_TOKEN_SPARSE_TOPK
    bool use_irm_ring_cache = false;          // USE_IRM_RING_CACHE
    bool use_fused_unpack = false;            // USE_FUSED_UNPACK
    bool use_8bit_adamw_state = false;        // 8-bit AdamW state vs FP32 master state
    bool prefer_uma_zero_copy = true;         // AMD Unified Memory zero-copy preference
    bool enable_validation = false;           // Vulkan validation layers
};

struct ModelConfig {
    uint32_t num_layers = 4;
    uint32_t hidden_size = 256;
    uint32_t intermediate_size = 512;
    uint32_t num_heads = 4;
    uint32_t num_kv_heads = 2;
    uint32_t head_dim = 64;
    uint32_t vocab_size = 1024;
    uint32_t seq_len = 64;                    // Multiple of 64/128
    uint32_t batch_size = 1;                  // Micro-batch size (tokens = batch_size * seq_len)
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
};

struct TrainConfig {
    uint32_t lora_r_max = 16;
    uint32_t lora_r_low = 4;
    float lora_alpha = 16.0f;                 // scale = lora_alpha / rank
    uint32_t grad_accum_steps = 4;            // K micro-steps per optimizer step
    uint32_t num_epochs = 3;
    uint32_t steps_per_epoch = 8;
    uint32_t warmup_steps = 4;                // Stage 1 warmup steps before 2-Stage Freeze lock
    float lr = 1e-3f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 0.01f;
    float max_grad_norm = 1.0f;

    // FMR (Freeze Management Router) parameters
    float fmr_tau_low = 0.0f;                 // Auto-calibrated from warmup if <= 0
    float fmr_tau_high = 0.0f;                // Auto-calibrated from warmup if <= 0
    float fmr_max_freeze_ratio = 0.50f;       // Upper guard: max 40~50% prefix freeze
    uint32_t fmr_target_prefix_layers = 0;    // Optional explicit prefix freeze count (clamped by max_freeze_ratio)
    uint32_t topk_capacity = 64;              // Fixed capacity multiple of 64/128

    // IRM (Integrated Recycling Manager) parameters
    uint32_t irm_group_size = 64;             // 64 or 128
    float irm_ema_decay = 0.9f;
    float irm_margin = 1.1f;                  // max_abs * 1.1
    uint32_t irm_ring_slots = 3;              // 2~3 slots for ring prefetch

    // TDR calibration
    double tdr_target_ms = 250.0;             // Target 200~300ms per Queue Submit

    // Paths
    std::string model_path;                   // Safetensors file/dir or GGUF file
    std::string shader_dir;
    std::string dump_dir;
    uint32_t seed = 42;
};

struct SHFTConfig {
    FeatureFlags flags;
    ModelConfig model;
    TrainConfig train;
};

} // namespace shft
