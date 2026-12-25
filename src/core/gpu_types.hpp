#pragma once

#include <cstdint>

namespace shft {

// All structures here are shared between Host C++20 and GLSL (std430 / scalar layout).
// Push Constants are strictly <= 128 bytes (guaranteed by Vulkan 1.3 baseline).

struct PushConstGemm {
    uint64_t a_ptr;      // [M, K] (fp32 or fp16)
    uint64_t b_ptr;      // [N, K] row-major (weight) or [K, N] if b_transposed==0
    uint64_t c_ptr;      // [M, N] (fp32)
    uint64_t bias_ptr;   // optional bias or residual add (0 = none)
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t dtype;      // 0=FP32, 1=FP16, 2=BF16, 3=Q4_0, 4=Q4_K
    uint32_t flags;      // bit0: accumulate into C, bit1: B is [K,N] (not transposed), bit2: A is [K,M] transposed
    float    alpha;      // scale factor (default 1.0)
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(PushConstGemm) <= 128, "PushConstGemm must fit in 128B");

struct PushConstGqaFwd {
    uint64_t q_ptr;      // [B*S, H*D] fp32
    uint64_t k_ptr;      // [B*S, H_kv*D] fp32
    uint64_t v_ptr;      // [B*S, H_kv*D] fp32
    uint64_t o_ptr;      // [B*S, H*D] fp32
    uint64_t lse_ptr;    // [B*H*S] fp32 (log-sum-exp for backward recompute)
    uint32_t B;
    uint32_t S;
    uint32_t H;
    uint32_t H_kv;
    uint32_t D;
    float    scale;      // 1 / sqrt(D)
    uint32_t causal;     // 1 = causal mask
    uint32_t pad0;
};
static_assert(sizeof(PushConstGqaFwd) <= 128, "PushConstGqaFwd must fit in 128B");

struct PushConstGqaBwd {
    uint64_t q_ptr;
    uint64_t k_ptr;
    uint64_t v_ptr;
    uint64_t o_ptr;
    uint64_t lse_ptr;
    uint64_t do_ptr;
    uint64_t dq_ptr;
    uint64_t dk_ptr;
    uint64_t dv_ptr;
    uint32_t B;
    uint32_t S;
    uint32_t H;
    uint32_t H_kv;
    uint32_t D;
    float    scale;
    uint32_t causal;
    uint32_t mode;       // 0 = compute dQ, 1 = compute dK/dV
    uint64_t di_ptr;     // optional [B*H*S] fp32 D_i = dot(dO, O) cache (0 = recompute in mode 1)
};
static_assert(sizeof(PushConstGqaBwd) <= 128, "PushConstGqaBwd must fit in 128B");

struct PushConstRmsRope {
    uint64_t x_ptr;      // [T, C]
    uint64_t w_ptr;      // [C] (fp32) or 0
    uint64_t y_ptr;      // [T, C]
    uint64_t rstd_ptr;   // [T] saved rstd for backward
    uint32_t T;          // tokens (B * S)
    uint32_t S;          // sequence length (for RoPE pos = token % S)
    uint32_t C;          // hidden_size (or H*D for RoPE)
    uint32_t head_dim;   // D (for RoPE)
    float    eps;
    float    rope_theta;
    uint32_t mode;       // 0=RMSNorm only, 1=RoPE Q/K fwd, 2=RMSNorm+RoPE fused, 3=RoPE bwd, 4=RMSNorm bwd
    uint32_t pad0;
};
static_assert(sizeof(PushConstRmsRope) <= 128, "PushConstRmsRope must fit in 128B");

struct PushConstDequantRms {
    uint64_t q_in_ptr;   // int8 quantized [T, C]
    uint64_t scale_ptr;  // fp32 [T, C/group_size]
    uint64_t w_ptr;      // fp32 [C] RMSNorm weight
    uint64_t y_ptr;      // fp32 [T, C] normalized output
    uint64_t raw_out_ptr;// fp32 [T, C] dequantized residual (for residual add, optional)
    uint64_t rstd_ptr;   // fp32 [T]
    uint32_t T;
    uint32_t C;
    uint32_t group_size; // 64 or 128
    float    eps;
};
static_assert(sizeof(PushConstDequantRms) <= 128, "PushConstDequantRms must fit in 128B");

struct PushConstSwiGLU {
    uint64_t gate_ptr;   // [T, I]
    uint64_t up_ptr;     // [T, I]
    uint64_t out_ptr;    // [T, I] (fwd) or d_out [T, I] (bwd)
    uint64_t dgate_ptr;  // [T, I] (bwd)
    uint64_t dup_ptr;    // [T, I] (bwd)
    uint64_t mask_ptr;   // [T] uint32 token mask (0 = dense)
    uint32_t T;
    uint32_t I;
    uint32_t mode;       // 0 = fwd, 1 = bwd
    uint32_t pad0;
};
static_assert(sizeof(PushConstSwiGLU) <= 128, "PushConstSwiGLU must fit in 128B");

struct PushConstLoRAFwd {
    uint64_t x_ptr;      // [T, in_dim]
    uint64_t a_ptr;      // [rank, in_dim]
    uint64_t b_ptr;      // [out_dim, rank]
    uint64_t h_ptr;      // [T, rank] intermediate x @ A^T
    uint64_t y_ptr;      // [T, out_dim] output (accumulated)
    uint64_t idx_ptr;    // [K_cap] active token indices (0 = dense)
    uint32_t T;          // active tokens (K_cap if sparse else B*S)
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t rank;
    float    scale;      // lora_alpha / rank
    uint32_t stage;      // 0 = H = X @ A^T, 1 = Y += scale * H @ B^T
};
static_assert(sizeof(PushConstLoRAFwd) <= 128, "PushConstLoRAFwd must fit in 128B");

struct PushConstLoRABwd {
    uint64_t x_ptr;      // [T, in_dim]
    uint64_t h_ptr;      // [T, rank]
    uint64_t a_ptr;      // [rank, in_dim]
    uint64_t b_ptr;      // [out_dim, rank]
    uint64_t dy_ptr;     // [T, out_dim]
    uint64_t dh_ptr;     // [T, rank] temp grad wrt H
    uint64_t dx_ptr;     // [T, in_dim] accumulated grad wrt X
    uint64_t da_ptr;     // [rank, in_dim] accumulated grad wrt A
    uint64_t db_ptr;     // [out_dim, rank] accumulated grad wrt B
    uint64_t idx_ptr;    // [K_cap] active token indices (0 = dense)
    uint32_t T;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t rank;
    float    scale;
    uint32_t stage;      // 0: dH = scale * dY @ B, 1: dX += dH @ A, 2: dB += scale * dY^T @ H, 3: dA += dH^T @ X
};
static_assert(sizeof(PushConstLoRABwd) <= 128, "PushConstLoRABwd must fit in 128B");

struct PushConstGradReduce1 {
    uint64_t grad_ptr;     // [count] fp32
    uint64_t partial_ptr;  // [num_wg] fp32 partial sum-of-squares
    uint64_t nan_flag_ptr; // [1] uint32 atomic flag (set to 1 on NaN/Inf/overflow)
    uint32_t count;
    uint32_t partial_offset; // offset in partial_ptr for multi-tensor accumulation
    float    overflow_thresh; // e.g. 1e18f
    uint32_t pad0;
};
static_assert(sizeof(PushConstGradReduce1) <= 128, "PushConstGradReduce1 must fit in 128B");

struct PushConstGradReduce2 {
    uint64_t partial_ptr;  // [total_partials] fp32
    uint64_t nan_flag_ptr; // [1] uint32
    uint64_t out_norm_ptr; // [2] fp32: [0]=global_norm, [1]=clip_scale
    uint32_t total_partials;
    float    max_grad_norm;
    float    grad_scale;   // e.g. 1.0f / grad_accum_steps
    uint32_t pad0;
};
static_assert(sizeof(PushConstGradReduce2) <= 128, "PushConstGradReduce2 must fit in 128B");

struct PushConstAdamW {
    uint64_t param_ptr;    // [count] fp32 master weight
    uint64_t grad_ptr;     // [count] fp32 accumulated grad (zeroed after update)
    uint64_t m_ptr;        // [count] fp32 (or int8 + scale if 8-bit mode)
    uint64_t v_ptr;        // [count] fp32 (or uint8 + scale if 8-bit mode)
    uint64_t norm_ptr;     // [2] fp32 ([0]=global_norm, [1]=clip_scale)
    uint64_t nan_flag_ptr; // [1] uint32 (if != 0, skip update & zero grad)
    uint32_t count;
    float    lr;
    float    beta1;
    float    beta2;
    float    eps;
    float    weight_decay;
    float    bc1;          // 1 - beta1^t
    float    bc2;          // 1 - beta2^t
    uint32_t mode;         // 0=FP32 state, 1=8-bit quantized state (group=64)
    uint32_t zero_grad;    // 1=zero grad buffer after update
};
static_assert(sizeof(PushConstAdamW) <= 128, "PushConstAdamW must fit in 128B");

struct LayerStatsResult {
    float    mean;
    float    max_abs;
    float    l2_norm;
    uint32_t nan_count;
};

struct PushConstStatsDump {
    uint64_t data_ptr;     // [count] fp32
    uint64_t out_ptr;      // LayerStatsResult*
    uint32_t count;
    uint32_t pad0;
};
static_assert(sizeof(PushConstStatsDump) <= 128, "PushConstStatsDump must fit in 128B");

struct PushConstAux {
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
    uint64_t p4;
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
    uint32_t u3;
    float    f0;
    float    f1;
    uint32_t op; // 0=add_inplace, 1=zero_buf, 2=rmsnorm_bwd, 3=xent_fwd_bwd, 4=quantize_int8_group, 5=token_norm_score, 6=topk_select, 7=gather_tokens, 8=scatter_add_tokens, 9=embed_lookup, 10=copy_buf, 11=mse_fwd_bwd
    uint32_t pad0;
};
static_assert(sizeof(PushConstAux) <= 128, "PushConstAux must fit in 128B");

struct PushConstQwen35 {
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
    uint64_t p4;
    uint64_t p5;
    uint64_t p6;
    uint64_t p7;
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
    uint32_t u3;
    float    f0;
    float    f1;
    uint32_t op;
    uint32_t pad0;
};
static_assert(sizeof(PushConstQwen35) <= 128, "PushConstQwen35 must fit in 128B");

// GGUF Q4_0 block (32 weights -> 18 bytes: fp16 scale + 16 bytes nibbles)
// Stored in GPU memory as packed bytes (we read via uint8/uint16 BDA)
constexpr uint32_t Q4_0_BLOCK_SIZE = 32;
constexpr uint32_t Q4_0_BYTES_PER_BLOCK = 18;

// GGUF Q4_K super-block (256 weights -> 144 bytes)
constexpr uint32_t Q4_K_BLOCK_SIZE = 256;
constexpr uint32_t Q4_K_BYTES_PER_BLOCK = 144;

} // namespace shft
