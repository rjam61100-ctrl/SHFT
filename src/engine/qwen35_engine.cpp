#include "engine/qwen35_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace shft {

namespace {

inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

fs::path u8p(const std::string& s) {
#ifdef _WIN32
    if (s.empty()) return fs::path();
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    if (wlen <= 0) {
        cp = CP_ACP;
        wlen = MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    }
    if (wlen > 0) {
        std::wstring ws(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), ws.data(), wlen);
        return fs::path(ws);
    }
#endif
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

void write_bin_u8(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(u8p(path), std::ios::binary);
    if (!f) throw std::runtime_error("Failed to write: " + path);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

bool load_token_matrix(const std::string& path, uint32_t seq_len, uint32_t max_samples,
                       std::vector<std::vector<uint32_t>>& out) {
    std::ifstream f(u8p(path), std::ios::binary | std::ios::ate);
    if (!f) return false;
    size_t total_bytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    size_t row_bytes = static_cast<size_t>(seq_len) * sizeof(uint32_t);
    size_t total_rows = total_bytes / row_bytes;
    size_t n = std::min(total_rows, static_cast<size_t>(max_samples));
    out.assign(n, std::vector<uint32_t>(seq_len));
    for (size_t i = 0; i < n; ++i) {
        f.read(reinterpret_cast<char*>(out[i].data()), static_cast<std::streamsize>(row_bytes));
    }
    return true;
}

} // namespace

Qwen35SHFTEngine::~Qwen35SHFTEngine() {
    shutdown();
}

bool Qwen35SHFTEngine::init(const Qwen35TrainOptions& opt) {
    shutdown();
    opt_ = opt;
    B_ = std::max(1u, opt_.batch_size);
    S_ = opt_.seq_len;
    T_ = B_ * S_;
    use_fp16_act_cache_ = (T_ >= 2048u);
    ckpt_stride_ = (T_ >= 2048u) ? 32u : CKPT_STRIDE;
    topk_cap_ = FreezeManagementRouter::align_topk_capacity(opt_.topk_capacity * B_, T_, 64u);

    if (!ctx_.init(opt_.enable_validation)) return false;
    ctx_.print_summary();

    std::string sdir = opt_.shader_dir.empty() ? std::string(SHFT_SHADER_DIR) : opt_.shader_dir;
    pipes_.init(ctx_, sdir);
    create_pipelines();

    if (!sched_.init(ctx_, 16)) return false;

    SHFTConfig fmr_cfg{};
    fmr_cfg.model.num_layers = NUM_LAYERS;
    fmr_cfg.model.hidden_size = C;
    fmr_cfg.model.intermediate_size = I;
    fmr_cfg.model.seq_len = S_;
    fmr_cfg.model.batch_size = B_;
    fmr_cfg.flags.use_fmr_2stage = opt_.use_fmr_2stage;
    fmr_cfg.train.lora_r_max = opt_.lora_r_max;
    fmr_cfg.train.lora_r_low = opt_.lora_r_low;
    fmr_cfg.train.fmr_max_freeze_ratio = std::max(0.50f, static_cast<float>(opt_.fmr_prefix_layers) / static_cast<float>(NUM_LAYERS));
    fmr_cfg.train.fmr_target_prefix_layers = opt_.fmr_prefix_layers;
    fmr_.init(fmr_cfg);

    if (!load_qwen35_weights()) return false;
    allocate_workspace();

    double w_gb = weights_arena_.used() / (1024.0 * 1024.0 * 1024.0);
    double l_mb = lora_arena_.used() / (1024.0 * 1024.0);
    double a_gb = act_arena_.used() / (1024.0 * 1024.0 * 1024.0);
    double ws_mb = ws_arena_.used() / (1024.0 * 1024.0);
    double vram_gb = ctx_.query_vram_usage_bytes() / (1024.0 * 1024.0 * 1024.0);
    std::cout << "[Qwen3.5-4B SHFT v3.0 Turbo] Ready! B=" << B_ << " S=" << S_ << " (T=" << T_ << ")"
              << ", WMMA=" << (using_wmma_ ? "ON (128x128 FP16->FP32 Acc)" : "OFF")
              << ", BaseWeights=" << std::fixed << std::setprecision(2) << w_gb
              << " GiB, ZeroRecomputeAct=" << a_gb << " GiB, LoRA+Opt=" << l_mb
              << " MiB, WS=" << ws_mb << " MiB, DeviceVRAM=" << vram_gb << " GiB\n";
    return true;
}

void Qwen35SHFTEngine::shutdown() {
    if (ctx_.device() != VK_NULL_HANDLE) vkDeviceWaitIdle(ctx_.device());
    irm_.destroy();
    sched_.destroy();
    pipes_.destroy();
    ws_arena_.destroy();
    act_arena_.destroy();
    lora_arena_.destroy();
    weights_arena_.destroy();
    layers_.clear();
    ctx_.shutdown();
}

void Qwen35SHFTEngine::create_pipelines() {
    pipes_.create_pipeline("gemm", "dequant_gemm.comp.spv", sizeof(PushConstGemm), {}, false);
    using_wmma_ = false;
    if (opt_.use_wmma && ctx_.caps().coop_matrix.supported) {
        try {
            const auto& cm = ctx_.caps().coop_matrix;
            if (cm.M == 16u && cm.N == 16u && cm.K == 16u) {
                pipes_.create_pipeline("gemm_coop", "dequant_gemm_coop.comp.spv", sizeof(PushConstGemm),
                                       { {0, cm.M}, {1, cm.N}, {2, cm.K} }, true);
                using_wmma_ = true;
            }
        } catch (const std::exception& e) {
            std::cerr << "[Qwen3.5] WMMA fallback: " << e.what() << "\n";
        }
    }

    // Zero-spill FlashAttention-2 requires subgroup size 32!
    pipes_.create_pipeline("gqa_fwd", "tiled_gqa_fwd.comp.spv", sizeof(PushConstGqaFwd), {}, true);
    pipes_.create_pipeline("gqa_bwd", "tiled_gqa_bwd.comp.spv", sizeof(PushConstGqaBwd), {}, true);
    pipes_.create_pipeline("swiglu", "swiglu.comp.spv", sizeof(PushConstSwiGLU), {}, false);
    pipes_.create_pipeline("lora_fwd", "lora_fwd.comp.spv", sizeof(PushConstLoRAFwd), {}, true);
    pipes_.create_pipeline("lora_bwd_wgrad", "lora_bwd.comp.spv", sizeof(PushConstLoRABwd), { {0, 1u} }, true);
    pipes_.create_pipeline("lora_bwd_dxonly", "lora_bwd.comp.spv", sizeof(PushConstLoRABwd), { {0, 0u} }, true);
    pipes_.create_pipeline("grad_reduce1", "grad_reduce_pass1.comp.spv", sizeof(PushConstGradReduce1), {}, true);
    pipes_.create_pipeline("grad_reduce2", "grad_reduce_pass2.comp.spv", sizeof(PushConstGradReduce2), {}, true);
    pipes_.create_pipeline("fused_adamw", "fused_adamw.comp.spv", sizeof(PushConstAdamW), {}, true);
    pipes_.create_pipeline("layer_stats", "layer_stats_dump.comp.spv", sizeof(PushConstStatsDump), {}, true);
    pipes_.create_pipeline("aux_ops", "aux_ops.comp.spv", sizeof(PushConstAux), {}, true);
    pipes_.create_pipeline("qwen35_ops", "qwen35_ops.comp.spv", sizeof(PushConstQwen35), {}, true);
    pipes_.create_pipeline("deltanet_bwd_w32", "deltanet_bwd_w32.comp.spv", sizeof(PushConstQwen35), {}, true);
    pipes_.create_pipeline("dequant_rmsnorm", "dequant_rmsnorm.comp.spv", sizeof(PushConstDequantRms), {}, true);
}

bool Qwen35SHFTEngine::load_qwen35_weights() {
    SafetensorsLoader st;
    if (!st.open(opt_.model_dir)) {
        std::cerr << "[Qwen3.5] Failed to open model_dir: " << opt_.model_dir << "\n";
        return false;
    }
    std::cout << "[Qwen3.5] Opened " << st.entries().size() << " tensors from " << opt_.model_dir << "\n";

    uint64_t w_cap = 9ULL * 1024ULL * 1024ULL * 1024ULL;
    if (!weights_arena_.init(ctx_, w_cap, ArenaKind::DEVICE_UMA_OR_LOCAL, false)) return false;

    uint64_t R = opt_.lora_r_max;
    uint64_t per_layer_lora_elems =
        (R * 4096ULL + 2560ULL * R) +
        (R * C + I * R) * 2ULL +
        (R * I + C * R);
    uint64_t lora_cap = per_layer_lora_elems * NUM_LAYERS * 4ULL * 4ULL + (16ULL << 20);
    if (!lora_arena_.init(ctx_, lora_cap, ArenaKind::DEVICE_UMA_OR_LOCAL, false)) return false;

    // Build 65536-entry BF16->FP16 lookup table (instant, zero branching!)
    // Always convert in cached CPU RAM then write-only memcpy into WC UMA memory (100x faster than WC read-modify-write!)
    std::vector<uint16_t> bf16_to_fp16_lut(65536);
    for (uint32_t i = 0; i < 65536u; ++i) {
        bf16_to_fp16_lut[i] = SafetensorsLoader::f32_to_fp16(SafetensorsLoader::bf16_to_f32(static_cast<uint16_t>(i)));
    }
    std::vector<uint16_t> scratch_host;

    auto load_bf16_raw = [&](BufferSlice& dst, const std::string& name, uint64_t expected_elems) {
        uint64_t bytes = expected_elems * 2ULL;
        dst = weights_arena_.alloc(bytes);
        const auto* e = st.find(name);
        if (!e || e->data_bytes != bytes) {
            throw std::runtime_error("Missing or mismatched BF16 tensor: " + name);
        }
        scratch_host.resize(static_cast<size_t>(expected_elems));
        if (!st.read_raw(name, scratch_host.data(), bytes)) throw std::runtime_error("Failed reading: " + name);
        const uint16_t* lut = bf16_to_fp16_lut.data();
        uint16_t* p = scratch_host.data();
        for (uint64_t i = 0; i < expected_elems; ++i) {
            p[i] = lut[p[i]];
        }
        weights_arena_.upload(dst, p, bytes);
    };

    auto load_f32_vec = [&](BufferSlice& dst, const std::string& name, uint64_t expected_elems) {
        std::vector<float> v;
        if (!st.read_as_fp32(name, v) || v.size() != expected_elems) {
            throw std::runtime_error("Missing or mismatched FP32/norm tensor: " + name);
        }
        dst = weights_arena_.alloc(expected_elems * sizeof(float));
        weights_arena_.upload(dst, v.data(), expected_elems * sizeof(float));
    };

    std::mt19937 rng(42u);
    auto init_lora = [&](Qwen35LoRA& l, uint32_t in_d, uint32_t out_d) {
        l.in_dim = in_d; l.out_dim = out_d; l.max_rank = opt_.lora_r_max;
        uint64_t an = static_cast<uint64_t>(l.max_rank) * in_d;
        uint64_t bn = static_cast<uint64_t>(out_d) * l.max_rank;
        l.A = lora_arena_.alloc(an * 4ULL); l.B = lora_arena_.alloc(bn * 4ULL);
        l.dA = lora_arena_.alloc(an * 4ULL); l.dB = lora_arena_.alloc(bn * 4ULL);
        l.mA = lora_arena_.alloc(an * 4ULL); l.vA = lora_arena_.alloc(an * 4ULL);
        l.mB = lora_arena_.alloc(bn * 4ULL); l.vB = lora_arena_.alloc(bn * 4ULL);

        std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(in_d)));
        std::vector<float> a_init(static_cast<size_t>(an));
        for (auto& x : a_init) x = dist(rng);
        lora_arena_.upload(l.A, a_init.data(), an * 4ULL);
        lora_arena_.zero_slice(l.B);
        lora_arena_.zero_slice(l.dA); lora_arena_.zero_slice(l.dB);
        lora_arena_.zero_slice(l.mA); lora_arena_.zero_slice(l.vA);
        lora_arena_.zero_slice(l.mB); lora_arena_.zero_slice(l.vB);
    };

    auto t0 = std::chrono::high_resolution_clock::now();
    load_bf16_raw(embed_tokens_, "model.language_model.embed_tokens.weight", static_cast<uint64_t>(V) * C);
    load_f32_vec(final_norm_w_, "model.language_model.norm.weight", C);

    layers_.resize(NUM_LAYERS);
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        auto& ly = layers_[l];
        ly.idx = l;
        ly.is_full_attn = ((l % 4u) == 3u);
        std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";

        load_f32_vec(ly.norm1_w, pfx + "input_layernorm.weight", C);
        load_f32_vec(ly.norm2_w, pfx + "post_attention_layernorm.weight", C);

        if (ly.is_full_attn) {
            load_bf16_raw(ly.q_proj, pfx + "self_attn.q_proj.weight", 8192ULL * C);
            load_bf16_raw(ly.k_proj, pfx + "self_attn.k_proj.weight", 1024ULL * C);
            load_bf16_raw(ly.v_proj, pfx + "self_attn.v_proj.weight", 1024ULL * C);
            load_f32_vec(ly.q_norm_w, pfx + "self_attn.q_norm.weight", FULL_D);
            load_f32_vec(ly.k_norm_w, pfx + "self_attn.k_norm.weight", FULL_D);
            load_bf16_raw(ly.o_proj, pfx + "self_attn.o_proj.weight", static_cast<uint64_t>(C) * 4096ULL);
        } else {
            load_bf16_raw(ly.in_proj_qkv, pfx + "linear_attn.in_proj_qkv.weight", 8192ULL * C);
            load_bf16_raw(ly.in_proj_z,   pfx + "linear_attn.in_proj_z.weight",   4096ULL * C);
            load_bf16_raw(ly.in_proj_b,   pfx + "linear_attn.in_proj_b.weight",   32ULL * C);
            load_bf16_raw(ly.in_proj_a,   pfx + "linear_attn.in_proj_a.weight",   32ULL * C);
            load_f32_vec(ly.conv1d_w,     pfx + "linear_attn.conv1d.weight",      8192ULL * 4ULL);
            load_f32_vec(ly.a_log,        pfx + "linear_attn.A_log",              32ULL);
            load_f32_vec(ly.dt_bias,      pfx + "linear_attn.dt_bias",            32ULL);
            load_f32_vec(ly.lin_norm_w,   pfx + "linear_attn.norm.weight",        128ULL);
            load_bf16_raw(ly.out_proj,    pfx + "linear_attn.out_proj.weight",    static_cast<uint64_t>(C) * 4096ULL);
        }

        load_bf16_raw(ly.wgate, pfx + "mlp.gate_proj.weight", static_cast<uint64_t>(I) * C);
        load_bf16_raw(ly.wup,   pfx + "mlp.up_proj.weight",   static_cast<uint64_t>(I) * C);
        load_bf16_raw(ly.wdown, pfx + "mlp.down_proj.weight", static_cast<uint64_t>(C) * I);

        init_lora(ly.lora_out,  4096u, C);
        init_lora(ly.lora_gate, C, I);
        init_lora(ly.lora_up,   C, I);
        init_lora(ly.lora_down, I, C);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "[Qwen3.5] Loaded all 32 layers directly into AMD UMA GPU memory in "
              << std::fixed << std::setprecision(2) << std::chrono::duration<double>(t1 - t0).count() << " s!\n";
    return true;
}

void Qwen35SHFTEngine::allocate_workspace() {
    uint64_t T = T_;
    uint64_t Kcap = topk_cap_;
    uint64_t R = opt_.lora_r_max;
    uint64_t num_ckpts_per_seq = div_ceil(S_, ckpt_stride_);
    uint64_t big_eb = use_fp16_act_cache_ ? 2ULL : 4ULL;

    // 1. Per-layer Activation Arena (FP16 cache + CKPT_STRIDE=32 automatically enabled at T>=2048 -> saves 8.25 GiB!)
    uint64_t per_lin = T * (C * 3ULL + R * 4ULL + 4096ULL * 3ULL + 32ULL * 4ULL) * 4ULL
                     + T * (I * 2ULL + 8192ULL * 2ULL) * big_eb
                     + Kcap * 4ULL + B_ * num_ckpts_per_seq * 32ULL * 128ULL * 128ULL * 2ULL;
    uint64_t per_full = T * (C * 3ULL + R * 4ULL + 4096ULL * 5ULL + 1024ULL * 3ULL + 40ULL) * 4ULL
                      + T * (I * 2ULL) * big_eb + Kcap * 4ULL;
    uint64_t act_est = (24ULL * per_lin + 8ULL * per_full) + (128ULL << 20);
    if (!act_arena_.init(ctx_, act_est, ArenaKind::DEVICE_UMA_OR_LOCAL, true)) {
        throw std::runtime_error("Failed to allocate Zero-Recompute activation arena");
    }

    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        auto& a = layers_[l].act;
        a.x_in        = act_arena_.alloc(T * C * 4ULL);
        a.rstd1       = act_arena_.alloc(T * 4ULL);
        a.x_mid       = act_arena_.alloc(T * C * 4ULL);
        a.x_norm2     = act_arena_.alloc(T * C * 4ULL);
        a.rstd2       = act_arena_.alloc(T * 4ULL);
        a.gate_buf    = act_arena_.alloc(T * I * big_eb);
        a.up_buf      = act_arena_.alloc(T * I * big_eb);
        a.lora_h_out  = act_arena_.alloc(T * R * 4ULL);
        a.lora_h_gate = act_arena_.alloc(T * R * 4ULL);
        a.lora_h_up   = act_arena_.alloc(T * R * 4ULL);
        a.lora_h_down = act_arena_.alloc(T * R * 4ULL);
        a.topk_idx    = act_arena_.alloc(Kcap * 4ULL);

        if (layers_[l].is_full_attn) {
            a.q_raw      = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.q_gate     = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.q_normed   = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.q_rstd     = act_arena_.alloc(T * FULL_H * 4ULL);
            a.k_raw      = act_arena_.alloc(T * 1024ULL * 4ULL);
            a.k_normed   = act_arena_.alloc(T * 1024ULL * 4ULL);
            a.k_rstd     = act_arena_.alloc(T * FULL_HKV * 4ULL);
            a.v_buf      = act_arena_.alloc(T * 1024ULL * 4ULL);
            a.attn_raw   = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.attn_gated = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.lse_buf    = act_arena_.alloc(T * FULL_H * 4ULL);
        } else {
            a.qkv_pre_silu   = act_arena_.alloc(T * 8192ULL * big_eb);
            a.qkv_conv       = act_arena_.alloc(T * 8192ULL * big_eb);
            a.z_proj         = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.a_raw          = act_arena_.alloc(T * 32ULL * 4ULL);
            a.beta_buf       = act_arena_.alloc(T * 32ULL * 4ULL);
            a.g_buf          = act_arena_.alloc(T * 32ULL * 4ULL);
            a.delta_out      = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.delta_norm_out = act_arena_.alloc(T * 4096ULL * 4ULL);
            a.delta_rstd     = act_arena_.alloc(T * 32ULL * 4ULL);
            a.delta_ckpts    = act_arena_.alloc(B_ * num_ckpts_per_seq * 32ULL * 128ULL * 128ULL * 2ULL);
        }
    }

    // 2. Shared Ping-Pong Scratch Workspace (In-place FP16 CE_CHUNK=1024 + FP16 DeltaNet dPart)
    uint64_t ce_bytes = static_cast<uint64_t>(CE_CHUNK) * V * 2ULL
                      + static_cast<uint64_t>(LM_SPLIT_K) * CE_CHUNK * C * 4ULL;
    uint64_t tok_ws   = T * (32ULL * 16ULL * 256ULL * 2ULL)
                      + T * (8192ULL * 4ULL + 4096ULL * 8ULL + I * 4ULL + C * 7ULL) * 4ULL;
    uint64_t ws_cap   = ce_bytes + tok_ws + (128ULL << 20);
    if (!ws_arena_.init(ctx_, ws_cap, ArenaKind::DEVICE_UMA_OR_LOCAL, true)) {
        throw std::runtime_error("Failed to allocate shared scratch workspace");
    }

    input_ids_     = ws_arena_.alloc(T * 4ULL);
    target_ids_    = ws_arena_.alloc(T * 4ULL);
    x_final_in_    = ws_arena_.alloc(T * C * 4ULL);
    x_final_norm_  = ws_arena_.alloc(T * C * 4ULL);
    rstd_final_    = ws_arena_.alloc(T * 4ULL);
    logits_chunk_  = ws_arena_.alloc(static_cast<uint64_t>(CE_CHUNK) * V * 2ULL); // 508 MB FP16 (also fits 128 FP32 for parity!)
    losses_all_    = ws_arena_.alloc(T * 4ULL);
    valid_pos_buf_ = ws_arena_.alloc(T * 4ULL);
    valid_tgt_buf_ = ws_arena_.alloc(T * 4ULL);
    x_packed_lm_   = ws_arena_.alloc(T * C * 4ULL);
    dx_packed_lm_  = ws_arena_.alloc(T * C * 4ULL);
    dx_splitk_lm_  = ws_arena_.alloc(static_cast<uint64_t>(LM_SPLIT_K) * CE_CHUNK * C * 4ULL);
    qk_norm_buf_   = ws_arena_.alloc(T * 4096ULL * 4ULL);
    qk_invn_buf_   = ws_arena_.alloc(T * 32ULL * 4ULL);

    x_norm1_tmp_ = ws_arena_.alloc(T * C * 4ULL);
    a_f16_tmp_   = ws_arena_.alloc(T * I * 2ULL);
    gqa_di_buf_  = ws_arena_.alloc(T * FULL_H * 4ULL);
    swiglu_tmp_  = ws_arena_.alloc(T * I * 4ULL);
    qkv_raw_     = ws_arena_.alloc(T * 8192ULL * 4ULL);
    b_raw_       = ws_arena_.alloc(T * 32ULL * 4ULL);
    qg_buf_      = ws_arena_.alloc(T * 8192ULL * 4ULL);
    topk_scores_ = ws_arena_.alloc(T * 4ULL);
    topk_mask_   = ws_arena_.alloc(T * 4ULL);

    dx_cur_        = ws_arena_.alloc(T * C * 4ULL);
    dx_tmp_        = ws_arena_.alloc(T * C * 4ULL);
    dswiglu_       = ws_arena_.alloc(T * I * 4ULL);
    dgate_         = ws_arena_.alloc(T * I * 4ULL);
    dup_           = ws_arena_.alloc(T * I * 4ULL);
    dout_proj_in_  = ws_arena_.alloc(T * 4096ULL * 4ULL);
    dattn_raw_     = ws_arena_.alloc(T * 4096ULL * 4ULL);
    dq_gate_       = ws_arena_.alloc(T * 4096ULL * 4ULL);
    dq_tmp_        = ws_arena_.alloc(T * 4096ULL * 4ULL);
    dk_tmp_        = ws_arena_.alloc(T * 1024ULL * 4ULL);
    dv_tmp_        = ws_arena_.alloc(T * 1024ULL * 4ULL);
    dq_norm_bwd_   = ws_arena_.alloc(T * 4096ULL * 4ULL);
    dk_norm_bwd_   = ws_arena_.alloc(T * 1024ULL * 4ULL);
    dqg_tmp_       = ws_arena_.alloc(T * 8192ULL * 4ULL);
    ddelta_o_      = ws_arena_.alloc(T * 4096ULL * 4ULL);
    dz_tmp_        = ws_arena_.alloc(T * 4096ULL * 4ULL);
    dqkv_part_f16_ = ws_arena_.alloc(T * 32ULL * 16ULL * 256ULL * 2ULL);
    dbeta_dg_sum_  = ws_arena_.alloc(T * 32ULL * 16ULL * 2ULL * 4ULL);
    dconv_out_     = ws_arena_.alloc(T * 8192ULL * 4ULL);
    dqkv_raw_      = ws_arena_.alloc(T * 8192ULL * 4ULL);
    db_raw_        = ws_arena_.alloc(T * 32ULL * 4ULL);
    da_raw_        = ws_arena_.alloc(T * 32ULL * 4ULL);
    lora_dh_       = ws_arena_.alloc(T * R * 4ULL);

    reduce_partials_ = ws_arena_.alloc(65536ULL * 4ULL);
    nan_flag_        = ws_arena_.alloc(4ULL);
    global_norm_out_ = ws_arena_.alloc(8ULL);
    stats_out_       = ws_arena_.alloc(sizeof(LayerStatsResult));
}

void Qwen35SHFTEngine::cmd_gemm(VkCommandBuffer cb, uint64_t a, uint64_t b, uint64_t c,
                                uint32_t M, uint32_t N, uint32_t K, WeightDType dt, uint32_t flags, uint32_t split_k, float alpha) {
    PushConstGemm pc{};
    pc.a_ptr = a; pc.b_ptr = b; pc.c_ptr = c; pc.bias_ptr = 0;
    pc.M = M; pc.N = N; pc.K = K;
    pc.dtype = static_cast<uint32_t>(dt);
    pc.flags = flags;
    pc.alpha = alpha;

    bool use_coop = using_wmma_ && (M >= 32u && N >= 64u && K >= 64u);
    if (use_coop) {
        const auto& p = pipes_.get("gemm_coop");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(N, 128u), div_ceil(M, 128u), std::max(1u, split_k));
    } else {
        const auto& p = pipes_.get("gemm");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(N, 64u), div_ceil(M, 64u), 1);
    }
}

void Qwen35SHFTEngine::cmd_cast_f16(VkCommandBuffer cb, uint64_t src_f32, uint64_t dst_f16, uint32_t elem_count) {
    PushConstAux pc{};
    pc.p0 = src_f32;
    pc.p1 = dst_f16;
    pc.u0 = elem_count;
    pc.op = 12u;
    cmd_aux(cb, pc, div_ceil(elem_count >> 2u, 256u));
}

void Qwen35SHFTEngine::cmd_cast_f32(VkCommandBuffer cb, uint64_t src_f16, uint64_t dst_f32, uint32_t elem_count) {
    PushConstAux pc{};
    pc.p0 = src_f16;
    pc.p1 = dst_f32;
    pc.u0 = elem_count;
    pc.op = 13u;
    cmd_aux(cb, pc, div_ceil(elem_count >> 2u, 256u));
}

void Qwen35SHFTEngine::cmd_qwen35(VkCommandBuffer cb, const PushConstQwen35& pc, uint32_t gx, uint32_t gy, uint32_t gz) {
    const auto& p = pipes_.get("qwen35_ops");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, gx, gy, gz);
}

void Qwen35SHFTEngine::cmd_aux(VkCommandBuffer cb, const PushConstAux& pc, uint32_t gx, uint32_t gy, uint32_t gz) {
    const auto& p = pipes_.get("aux_ops");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, gx, gy, gz);
}

void Qwen35SHFTEngine::cmd_lora_fwd(VkCommandBuffer cb, const Qwen35LoRA& lora, uint32_t rank,
                                    uint64_t x, uint64_t h_buf, uint64_t y, uint32_t T, uint64_t idx_ptr) {
    if (rank == 0) return;
    PushConstLoRAFwd pc{};
    pc.x_ptr = x; pc.a_ptr = lora.A.addr; pc.b_ptr = lora.B.addr;
    pc.h_ptr = h_buf; pc.y_ptr = y; pc.idx_ptr = idx_ptr;
    pc.T = T; pc.in_dim = lora.in_dim; pc.out_dim = lora.out_dim;
    pc.rank = rank; pc.scale = opt_.lora_alpha / static_cast<float>(rank);
    const auto& p = pipes_.get("lora_fwd");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    pc.stage = 0u;
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    // Fused all-ranks Vec4 stage 0 when rank <= 32 & in_dim % 4 == 0!
    uint32_t gx0 = (rank <= 32u && (lora.in_dim & 3u) == 0u) ? 1u : rank;
    vkCmdDispatch(cb, gx0, T, 1);
    ComputeScheduler::barrier_compute(cb);
    pc.stage = 1u;
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, div_ceil(lora.out_dim, 256u), T, 1);
}

void Qwen35SHFTEngine::cmd_lora_bwd(VkCommandBuffer cb, const Qwen35LoRA& lora, uint32_t rank, bool compute_wgrad,
                                    uint64_t x, uint64_t h_buf, uint64_t dy, uint64_t dx, uint32_t T, uint64_t idx_ptr) {
    if (rank == 0) return;
    PushConstLoRABwd pc{};
    pc.x_ptr = x; pc.h_ptr = h_buf; pc.a_ptr = lora.A.addr; pc.b_ptr = lora.B.addr;
    pc.dy_ptr = dy; pc.dh_ptr = lora_dh_.addr; pc.dx_ptr = dx;
    pc.da_ptr = lora.dA.addr; pc.db_ptr = lora.dB.addr; pc.idx_ptr = idx_ptr;
    pc.T = T; pc.in_dim = lora.in_dim; pc.out_dim = lora.out_dim;
    pc.rank = rank; pc.scale = opt_.lora_alpha / static_cast<float>(rank);
    const auto& p = pipes_.get(compute_wgrad ? "lora_bwd_wgrad" : "lora_bwd_dxonly");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    pc.stage = 0u;
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    uint32_t gx0 = (rank <= 16u) ? 1u : rank;
    vkCmdDispatch(cb, gx0, T, 1);
    ComputeScheduler::barrier_compute(cb);
    pc.stage = 1u;
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    uint32_t gy1 = (rank <= 16u && T >= 16u) ? div_ceil(T, 8u) : T;
    vkCmdDispatch(cb, div_ceil(lora.in_dim, 256u), gy1, 1);
    if (compute_wgrad) {
        // Split-T + hardware atomicAdd stage 2 & 3 -> saturates all 40 CUs with ZERO VGPR spill!
        uint32_t st = (T >= 256u) ? 8u : 1u;
        pc.stage = 2u;
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(lora.out_dim, 256u), st, 1);
        pc.stage = 3u;
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(lora.in_dim, 256u), st, 1);
    }
}

void Qwen35SHFTEngine::record_layer_forward(VkCommandBuffer cb, uint32_t l, bool use_sparse_mlp, bool save_delta_ckpt) {
    const auto& ly = layers_[l];
    const auto& act = ly.act;
    const uint32_t rank = fmr_.layer(l).active_rank;
    const WeightDType BF16 = WeightDType::FP16;

    // 1. Zero-Centered Input RMSNorm (writes to shared x_norm1_tmp_ -> saves 320 MB at B=2!)
    {
        PushConstQwen35 pc{};
        pc.p0 = act.x_in.addr; pc.p1 = ly.norm1_w.addr; pc.p2 = x_norm1_tmp_.addr; pc.p3 = act.rstd1.addr;
        pc.u0 = T_; pc.u1 = C; pc.f0 = RMS_EPS; pc.op = 0u;
        cmd_qwen35(cb, pc, T_);
    }
    ComputeScheduler::barrier_compute(cb);

    // 2. Hybrid Sequence Mixer
    if (ly.is_full_attn) {
        cmd_cast_f16(cb, x_norm1_tmp_.addr, a_f16_tmp_.addr, T_ * C);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.q_proj.addr, qg_buf_.addr,     T_, 8192u, C, BF16, 8u);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.k_proj.addr, act.k_raw.addr,   T_, 1024u, C, BF16, 8u);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.v_proj.addr, act.v_buf.addr,   T_, 1024u, C, BF16, 8u);
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstQwen35 pc{};
            pc.p0 = qg_buf_.addr; pc.p1 = act.q_raw.addr; pc.p2 = act.q_gate.addr;
            pc.u0 = T_ * FULL_H; pc.u1 = FULL_D; pc.op = 2u;
            cmd_qwen35(cb, pc, div_ceil(T_ * FULL_H * FULL_D, 128u));
        }
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstQwen35 pcq{};
            pcq.p0 = act.q_raw.addr; pcq.p1 = ly.q_norm_w.addr; pcq.p2 = act.q_normed.addr; pcq.p3 = act.q_rstd.addr;
            pcq.u0 = T_ * FULL_H; pcq.u1 = FULL_D; pcq.f0 = RMS_EPS; pcq.op = 0u;
            cmd_qwen35(cb, pcq, T_ * FULL_H);

            PushConstQwen35 pck{};
            pck.p0 = act.k_raw.addr; pck.p1 = ly.k_norm_w.addr; pck.p2 = act.k_normed.addr; pck.p3 = act.k_rstd.addr;
            pck.u0 = T_ * FULL_HKV; pck.u1 = FULL_D; pck.f0 = RMS_EPS; pck.op = 0u;
            cmd_qwen35(cb, pck, T_ * FULL_HKV);
        }
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstQwen35 pcq{};
            pcq.p0 = act.q_normed.addr; pcq.p1 = act.q_normed.addr;
            pcq.u0 = S_; pcq.u1 = FULL_H; pcq.u2 = FULL_D; pcq.u3 = FULL_ROTARY; pcq.f0 = ROPE_THETA; pcq.op = 6u;
            cmd_qwen35(cb, pcq, S_, FULL_H, B_);

            PushConstQwen35 pck{};
            pck.p0 = act.k_normed.addr; pck.p1 = act.k_normed.addr;
            pck.u0 = S_; pck.u1 = FULL_HKV; pck.u2 = FULL_D; pck.u3 = FULL_ROTARY; pck.f0 = ROPE_THETA; pck.op = 6u;
            cmd_qwen35(cb, pck, S_, FULL_HKV, B_);
        }
        ComputeScheduler::barrier_compute(cb);

        // Zero-Spill FlashAttention-2 Fwd (4 queries per WG, supports micro-batch B!)
        {
            PushConstGqaFwd pc{};
            pc.q_ptr = act.q_normed.addr; pc.k_ptr = act.k_normed.addr; pc.v_ptr = act.v_buf.addr;
            pc.o_ptr = act.attn_raw.addr; pc.lse_ptr = act.lse_buf.addr;
            pc.B = B_; pc.S = S_; pc.H = FULL_H; pc.H_kv = FULL_HKV; pc.D = FULL_D;
            pc.scale = 1.0f / std::sqrt(static_cast<float>(FULL_D)); pc.causal = 1u;
            const auto& p = pipes_.get("gqa_fwd");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(S_, 4u), FULL_H, B_);
        }
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstQwen35 pc{};
            pc.p0 = act.attn_raw.addr; pc.p1 = act.q_gate.addr; pc.p2 = act.attn_gated.addr;
            pc.u0 = T_ * 4096u; pc.op = 4u;
            cmd_qwen35(cb, pc, div_ceil(T_ * 4096u, 128u));
        }
        ComputeScheduler::barrier_compute(cb);

        cmd_cast_f16(cb, act.attn_gated.addr, a_f16_tmp_.addr, T_ * 4096u);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.o_proj.addr, act.x_mid.addr, T_, C, 4096u, BF16, 8u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_fwd(cb, ly.lora_out, rank, act.attn_gated.addr, act.lora_h_out.addr, act.x_mid.addr, T_);
            ComputeScheduler::barrier_compute(cb);
        }
    } else {
        cmd_cast_f16(cb, x_norm1_tmp_.addr, a_f16_tmp_.addr, T_ * C);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.in_proj_qkv.addr, qkv_raw_.addr,    T_, 8192u, C, BF16, 8u);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.in_proj_z.addr,   act.z_proj.addr,  T_, 4096u, C, BF16, 8u);
        cmd_gemm(cb, x_norm1_tmp_.addr, ly.in_proj_b.addr,   b_raw_.addr,      T_, 32u,   C, BF16);
        cmd_gemm(cb, x_norm1_tmp_.addr, ly.in_proj_a.addr,   act.a_raw.addr,   T_, 32u,   C, BF16);
        ComputeScheduler::barrier_compute(cb);

        uint64_t qkv_conv_f32 = use_fp16_act_cache_ ? dconv_out_.addr : act.qkv_conv.addr;
        uint64_t qkv_pre_f32  = use_fp16_act_cache_ ? dqkv_raw_.addr  : act.qkv_pre_silu.addr;
        {
            PushConstQwen35 pc{};
            pc.p0 = qkv_raw_.addr; pc.p1 = ly.conv1d_w.addr; pc.p2 = qkv_conv_f32; pc.p3 = qkv_pre_f32;
            pc.u0 = S_; pc.u1 = 8192u; pc.op = 8u;
            cmd_qwen35(cb, pc, div_ceil(8192u, 128u), S_, B_);
        }
        {
            PushConstQwen35 pc{};
            pc.p0 = b_raw_.addr; pc.p1 = act.a_raw.addr; pc.p2 = ly.a_log.addr; pc.p3 = ly.dt_bias.addr;
            pc.p4 = act.beta_buf.addr; pc.p5 = act.g_buf.addr;
            pc.u0 = T_; pc.u1 = LIN_HV; pc.op = 10u;
            cmd_qwen35(cb, pc, div_ceil(T_ * LIN_HV, 128u));
        }
        ComputeScheduler::barrier_compute(cb);

        if (use_fp16_act_cache_) {
            cmd_cast_f16(cb, qkv_conv_f32, act.qkv_conv.addr,     T_ * 8192u);
            cmd_cast_f16(cb, qkv_pre_f32,  act.qkv_pre_silu.addr, T_ * 8192u);
        }

        // Pre-normalize Q & K ONCE into qk_norm_buf_ -> eliminates 2048 barriers in op=11!
        {
            PushConstQwen35 pc{};
            pc.p0 = qkv_conv_f32; pc.p1 = qk_norm_buf_.addr; pc.p2 = 0ul;
            pc.u0 = T_; pc.u1 = LIN_HK; pc.op = 17u;
            cmd_qwen35(cb, pc, LIN_HK, T_);
        }
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstQwen35 pc{};
            pc.p0 = qkv_conv_f32; pc.p1 = act.beta_buf.addr; pc.p2 = act.g_buf.addr;
            pc.p3 = act.delta_out.addr; pc.p4 = save_delta_ckpt ? act.delta_ckpts.addr : 0ul;
            pc.p5 = qk_norm_buf_.addr;
            pc.u0 = S_; pc.u1 = LIN_HV; pc.u2 = LIN_HK; pc.u3 = ckpt_stride_; pc.op = 11u;
            cmd_qwen35(cb, pc, LIN_HV, 1u, B_);
        }
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstQwen35 pc{};
            pc.p0 = act.delta_out.addr; pc.p1 = act.z_proj.addr; pc.p2 = ly.lin_norm_w.addr;
            pc.p3 = act.delta_norm_out.addr; pc.p4 = act.delta_rstd.addr;
            pc.u0 = T_ * LIN_HV; pc.u1 = LIN_D; pc.f0 = RMS_EPS; pc.op = 14u;
            cmd_qwen35(cb, pc, T_ * LIN_HV);
        }
        ComputeScheduler::barrier_compute(cb);

        cmd_cast_f16(cb, act.delta_norm_out.addr, a_f16_tmp_.addr, T_ * 4096u);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.out_proj.addr, act.x_mid.addr, T_, C, 4096u, BF16, 8u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_fwd(cb, ly.lora_out, rank, act.delta_norm_out.addr, act.lora_h_out.addr, act.x_mid.addr, T_);
            ComputeScheduler::barrier_compute(cb);
        }
    }

    // Residual Add
    {
        PushConstAux add1{};
        add1.p0 = act.x_mid.addr; add1.p1 = act.x_in.addr; add1.u0 = T_ * C; add1.f0 = 1.0f; add1.f1 = 1.0f; add1.op = 0u;
        cmd_aux(cb, add1, div_ceil(T_ * C, 256u));
    }
    ComputeScheduler::barrier_compute(cb);

    // 3. Post-Attention RMSNorm
    {
        PushConstQwen35 pc{};
        pc.p0 = act.x_mid.addr; pc.p1 = ly.norm2_w.addr; pc.p2 = act.x_norm2.addr; pc.p3 = act.rstd2.addr;
        pc.u0 = T_; pc.u1 = C; pc.f0 = RMS_EPS; pc.op = 0u;
        cmd_qwen35(cb, pc, T_);
    }
    ComputeScheduler::barrier_compute(cb);

    uint64_t next_x = (l + 1u < NUM_LAYERS) ? layers_[l + 1u].act.x_in.addr : x_final_in_.addr;

    // 4. MLP Branch (Base dense + LoRA Fixed-Cap Top-k)
    bool sparse = use_sparse_mlp && (topk_cap_ < T_) && (static_cast<int32_t>(l) > fmr_.frozen_prefix_end());
    uint32_t lora_T = sparse ? topk_cap_ : T_;
    uint64_t lora_idx = sparse ? act.topk_idx.addr : 0ul;

    if (sparse && rank > 0) {
        PushConstAux sc{}; sc.p0 = act.x_norm2.addr; sc.p1 = topk_scores_.addr; sc.u0 = T_; sc.u1 = C; sc.op = 5u;
        cmd_aux(cb, sc, T_);
        ComputeScheduler::barrier_compute(cb);

        PushConstAux sel{}; sel.p0 = topk_scores_.addr; sel.p1 = act.topk_idx.addr; sel.p2 = topk_mask_.addr;
        sel.u0 = T_; sel.u1 = topk_cap_; sel.op = 6u;
        cmd_aux(cb, sel, 1);
        ComputeScheduler::barrier_compute(cb);
    }

    uint64_t gate_f32 = use_fp16_act_cache_ ? dgate_.addr : act.gate_buf.addr;
    uint64_t up_f32   = use_fp16_act_cache_ ? dup_.addr   : act.up_buf.addr;
    cmd_cast_f16(cb, act.x_norm2.addr, a_f16_tmp_.addr, T_ * C);
    ComputeScheduler::barrier_compute(cb);
    cmd_gemm(cb, a_f16_tmp_.addr, ly.wgate.addr, gate_f32, T_, I, C, BF16, 8u);
    cmd_gemm(cb, a_f16_tmp_.addr, ly.wup.addr,   up_f32,   T_, I, C, BF16, 8u);
    ComputeScheduler::barrier_compute(cb);
    if (rank > 0) {
        cmd_lora_fwd(cb, ly.lora_gate, rank, act.x_norm2.addr, act.lora_h_gate.addr, gate_f32, lora_T, lora_idx);
        cmd_lora_fwd(cb, ly.lora_up,   rank, act.x_norm2.addr, act.lora_h_up.addr,   up_f32,   lora_T, lora_idx);
        ComputeScheduler::barrier_compute(cb);
    }
    if (use_fp16_act_cache_) {
        cmd_cast_f16(cb, gate_f32, act.gate_buf.addr, T_ * I);
        cmd_cast_f16(cb, up_f32,   act.up_buf.addr,   T_ * I);
    }
    {
        PushConstSwiGLU pc{ gate_f32, up_f32, swiglu_tmp_.addr, 0, 0, 0, T_, I, 0u, 0u };
        const auto& p = pipes_.get("swiglu");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(T_ * I, 256u), 1, 1);
    }
    ComputeScheduler::barrier_compute(cb);

    cmd_cast_f16(cb, swiglu_tmp_.addr, a_f16_tmp_.addr, T_ * I);
    ComputeScheduler::barrier_compute(cb);
    cmd_gemm(cb, a_f16_tmp_.addr, ly.wdown.addr, next_x, T_, C, I, BF16, 8u);
    ComputeScheduler::barrier_compute(cb);
    if (rank > 0) {
        cmd_lora_fwd(cb, ly.lora_down, rank, swiglu_tmp_.addr, act.lora_h_down.addr, next_x, lora_T, lora_idx);
        ComputeScheduler::barrier_compute(cb);
    }
    {
        PushConstAux add2{};
        add2.p0 = next_x; add2.p1 = act.x_mid.addr; add2.u0 = T_ * C; add2.f0 = 1.0f; add2.f1 = 1.0f; add2.op = 0u;
        cmd_aux(cb, add2, div_ceil(T_ * C, 256u));
        ComputeScheduler::barrier_compute(cb);
    }
}

void Qwen35SHFTEngine::record_layer_backward(VkCommandBuffer cb, uint32_t l, bool use_sparse_mlp) {
    const auto& ly = layers_[l];
    const auto& act = ly.act;
    const auto& route = fmr_.layer(l);
    const uint32_t rank = route.active_rank;
    const bool wgrad = route.compute_weight_grad;
    const WeightDType BF16 = WeightDType::FP16;

    // 1. MLP Backward (ZERO RECOMPUTE: uses saved act.* directly!)
    bool sparse = use_sparse_mlp && (topk_cap_ < T_) && (static_cast<int32_t>(l) > fmr_.frozen_prefix_end());
    uint32_t lora_T = sparse ? topk_cap_ : T_;
    uint64_t lora_idx = sparse ? act.topk_idx.addr : 0ul;

    uint64_t gate_f32 = use_fp16_act_cache_ ? dgate_.addr : act.gate_buf.addr;
    uint64_t up_f32   = use_fp16_act_cache_ ? dup_.addr   : act.up_buf.addr;
    cmd_cast_f16(cb, dx_cur_.addr, a_f16_tmp_.addr, T_ * C);
    if (use_fp16_act_cache_) {
        cmd_cast_f32(cb, act.gate_buf.addr, dgate_.addr, T_ * I);
        cmd_cast_f32(cb, act.up_buf.addr,   dup_.addr,   T_ * I);
    }
    ComputeScheduler::barrier_compute(cb);
    cmd_gemm(cb, a_f16_tmp_.addr, ly.wdown.addr, dswiglu_.addr, T_, I, C, BF16, 2u | 8u);
    if (rank > 0 && wgrad) {
        // Recompute swiglu_tmp_ in 0.08 ms (overlapped with wdown Bwd GEMM! Saves 1.15 GiB VRAM at B=2!)
        PushConstSwiGLU pc{ gate_f32, up_f32, swiglu_tmp_.addr, 0, 0, 0, T_, I, 0u, 0u };
        const auto& p = pipes_.get("swiglu");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(T_ * I, 256u), 1, 1);
    }
    ComputeScheduler::barrier_compute(cb);
    if (rank > 0) {
        cmd_lora_bwd(cb, ly.lora_down, rank, wgrad, swiglu_tmp_.addr, act.lora_h_down.addr, dx_cur_.addr, dswiglu_.addr, lora_T, lora_idx);
        ComputeScheduler::barrier_compute(cb);
    }
    {
        PushConstSwiGLU pc{ gate_f32, up_f32, dswiglu_.addr, dgate_.addr, dup_.addr, 0, T_, I, 1u, 0u };
        const auto& p = pipes_.get("swiglu");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(T_ * I, 256u), 1, 1);
    }
    ComputeScheduler::barrier_compute(cb);

    cmd_cast_f16(cb, dgate_.addr, a_f16_tmp_.addr, T_ * I);
    ComputeScheduler::barrier_compute(cb);
    cmd_gemm(cb, a_f16_tmp_.addr, ly.wgate.addr, dx_tmp_.addr, T_, C, I, BF16, 2u | 8u);
    ComputeScheduler::barrier_compute(cb);
    cmd_cast_f16(cb, dup_.addr, a_f16_tmp_.addr, T_ * I);
    ComputeScheduler::barrier_compute(cb);
    cmd_gemm(cb, a_f16_tmp_.addr, ly.wup.addr,   dx_tmp_.addr, T_, C, I, BF16, 3u | 8u);
    ComputeScheduler::barrier_compute(cb);
    if (rank > 0) {
        cmd_lora_bwd(cb, ly.lora_gate, rank, wgrad, act.x_norm2.addr, act.lora_h_gate.addr, dgate_.addr, dx_tmp_.addr, lora_T, lora_idx);
        ComputeScheduler::barrier_compute(cb);
        cmd_lora_bwd(cb, ly.lora_up,   rank, wgrad, act.x_norm2.addr, act.lora_h_up.addr,   dup_.addr,   dx_tmp_.addr, lora_T, lora_idx);
        ComputeScheduler::barrier_compute(cb);
    }

    // 2. Post-Attention RMSNorm Bwd -> accumulate into dx_cur
    {
        PushConstQwen35 pc{};
        pc.p0 = act.x_mid.addr; pc.p1 = ly.norm2_w.addr; pc.p2 = dx_tmp_.addr; pc.p3 = act.rstd2.addr;
        pc.p4 = dx_cur_.addr; pc.u0 = T_; pc.u1 = C; pc.u2 = 1u; pc.op = 1u;
        cmd_qwen35(cb, pc, T_);
    }
    ComputeScheduler::barrier_compute(cb);

    // 3. Attention / Gated DeltaNet Backward
    if (ly.is_full_attn) {
        cmd_cast_f16(cb, dx_cur_.addr, a_f16_tmp_.addr, T_ * C);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.o_proj.addr, dout_proj_in_.addr, T_, 4096u, C, BF16, 2u | 8u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_bwd(cb, ly.lora_out, rank, wgrad, act.attn_gated.addr, act.lora_h_out.addr, dx_cur_.addr, dout_proj_in_.addr, T_);
            ComputeScheduler::barrier_compute(cb);
        }

        if (l > fmr_.first_active_layer()) {
            {
                PushConstQwen35 pc{};
                pc.p0 = act.attn_raw.addr; pc.p1 = act.q_gate.addr; pc.p2 = dout_proj_in_.addr;
                pc.p3 = dattn_raw_.addr; pc.p4 = dq_gate_.addr; pc.u0 = T_ * 4096u; pc.op = 5u;
                cmd_qwen35(cb, pc, div_ceil(T_ * 4096u, 128u));
            }
            ComputeScheduler::barrier_compute(cb);

            // Zero-Spill FlashAttention-2 Backward (4 tokens/WG, supports micro-batch B!)
            {
                PushConstGqaBwd pc{};
                pc.q_ptr = act.q_normed.addr; pc.k_ptr = act.k_normed.addr; pc.v_ptr = act.v_buf.addr;
                pc.o_ptr = act.attn_raw.addr; pc.lse_ptr = act.lse_buf.addr; pc.do_ptr = dattn_raw_.addr;
                pc.dq_ptr = dq_tmp_.addr; pc.dk_ptr = dk_tmp_.addr; pc.dv_ptr = dv_tmp_.addr;
                pc.B = B_; pc.S = S_; pc.H = FULL_H; pc.H_kv = FULL_HKV; pc.D = FULL_D;
                pc.scale = 1.0f / std::sqrt(static_cast<float>(FULL_D)); pc.causal = 1u;
                pc.di_ptr = gqa_di_buf_.addr;
                const auto& p = pipes_.get("gqa_bwd");
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                pc.mode = 0u;
                vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cb, div_ceil(S_, 4u), FULL_H, B_);
                ComputeScheduler::barrier_compute(cb);
                pc.mode = 1u;
                vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cb, div_ceil(S_, 4u), FULL_HKV, B_);
            }
            ComputeScheduler::barrier_compute(cb);

            {
                PushConstQwen35 pcq{};
                pcq.p0 = dq_tmp_.addr; pcq.p1 = dq_tmp_.addr;
                pcq.u0 = S_; pcq.u1 = FULL_H; pcq.u2 = FULL_D; pcq.u3 = FULL_ROTARY; pcq.f0 = ROPE_THETA; pcq.op = 7u;
                cmd_qwen35(cb, pcq, S_, FULL_H, B_);

                PushConstQwen35 pck{};
                pck.p0 = dk_tmp_.addr; pck.p1 = dk_tmp_.addr;
                pck.u0 = S_; pck.u1 = FULL_HKV; pck.u2 = FULL_D; pck.u3 = FULL_ROTARY; pck.f0 = ROPE_THETA; pck.op = 7u;
                cmd_qwen35(cb, pck, S_, FULL_HKV, B_);
            }
            ComputeScheduler::barrier_compute(cb);

            {
                PushConstQwen35 pcq{};
                pcq.p0 = act.q_raw.addr; pcq.p1 = ly.q_norm_w.addr; pcq.p2 = dq_tmp_.addr; pcq.p3 = act.q_rstd.addr;
                pcq.p4 = dq_norm_bwd_.addr; pcq.u0 = T_ * FULL_H; pcq.u1 = FULL_D; pcq.u2 = 0u; pcq.op = 1u;
                cmd_qwen35(cb, pcq, T_ * FULL_H);

                PushConstQwen35 pck{};
                pck.p0 = act.k_raw.addr; pck.p1 = ly.k_norm_w.addr; pck.p2 = dk_tmp_.addr; pck.p3 = act.k_rstd.addr;
                pck.p4 = dk_norm_bwd_.addr; pck.u0 = T_ * FULL_HKV; pck.u1 = FULL_D; pck.u2 = 0u; pck.op = 1u;
                cmd_qwen35(cb, pck, T_ * FULL_HKV);
            }
            ComputeScheduler::barrier_compute(cb);

            {
                PushConstQwen35 pc{};
                pc.p0 = dqg_tmp_.addr; pc.p1 = dq_norm_bwd_.addr; pc.p2 = dq_gate_.addr;
                pc.u0 = T_ * FULL_H; pc.u1 = FULL_D; pc.op = 3u;
                cmd_qwen35(cb, pc, div_ceil(T_ * FULL_H * FULL_D, 128u));
            }
            ComputeScheduler::barrier_compute(cb);

            cmd_cast_f16(cb, dqg_tmp_.addr, a_f16_tmp_.addr, T_ * 8192u);
            ComputeScheduler::barrier_compute(cb);
            cmd_gemm(cb, a_f16_tmp_.addr, ly.q_proj.addr, dx_tmp_.addr, T_, C, 8192u, BF16, 2u | 8u);
            ComputeScheduler::barrier_compute(cb);
            cmd_cast_f16(cb, dk_norm_bwd_.addr, a_f16_tmp_.addr, T_ * 1024u);
            ComputeScheduler::barrier_compute(cb);
            cmd_gemm(cb, a_f16_tmp_.addr, ly.k_proj.addr, dx_tmp_.addr, T_, C, 1024u, BF16, 3u | 8u);
            ComputeScheduler::barrier_compute(cb);
            cmd_cast_f16(cb, dv_tmp_.addr, a_f16_tmp_.addr, T_ * 1024u);
            ComputeScheduler::barrier_compute(cb);
            cmd_gemm(cb, a_f16_tmp_.addr, ly.v_proj.addr, dx_tmp_.addr, T_, C, 1024u, BF16, 3u | 8u);
            ComputeScheduler::barrier_compute(cb);

            PushConstQwen35 rb1{};
            rb1.p0 = act.x_in.addr; rb1.p1 = ly.norm1_w.addr; rb1.p2 = dx_tmp_.addr; rb1.p3 = act.rstd1.addr;
            rb1.p4 = dx_cur_.addr; rb1.u0 = T_; rb1.u1 = C; rb1.u2 = 1u; rb1.op = 1u;
            cmd_qwen35(cb, rb1, T_);
            ComputeScheduler::barrier_compute(cb);
        }
    } else {
        cmd_cast_f16(cb, dx_cur_.addr, a_f16_tmp_.addr, T_ * C);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, a_f16_tmp_.addr, ly.out_proj.addr, dout_proj_in_.addr, T_, 4096u, C, BF16, 2u | 8u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_bwd(cb, ly.lora_out, rank, wgrad, act.delta_norm_out.addr, act.lora_h_out.addr, dx_cur_.addr, dout_proj_in_.addr, T_);
            ComputeScheduler::barrier_compute(cb);
        }

        if (l > fmr_.first_active_layer()) {
            {
                PushConstQwen35 pc{};
                pc.p0 = act.delta_out.addr; pc.p1 = act.z_proj.addr; pc.p2 = ly.lin_norm_w.addr;
                pc.p3 = dout_proj_in_.addr; pc.p4 = act.delta_rstd.addr;
                pc.p5 = ddelta_o_.addr; pc.p6 = dz_tmp_.addr;
                pc.u0 = T_ * LIN_HV; pc.u1 = LIN_D; pc.op = 15u;
                cmd_qwen35(cb, pc, T_ * LIN_HV);
            }
            ComputeScheduler::barrier_compute(cb);

            uint64_t qkv_conv_f32 = use_fp16_act_cache_ ? qkv_raw_.addr : act.qkv_conv.addr;
            if (use_fp16_act_cache_) {
                cmd_cast_f32(cb, act.qkv_conv.addr, qkv_conv_f32, T_ * 8192u);
                ComputeScheduler::barrier_compute(cb);
            }

            // Pre-normalize Q & K into dconv_out_[0..4095] & qk_invn_buf_ (ZERO zeroing needed!)
            {
                PushConstQwen35 pc{};
                pc.p0 = qkv_conv_f32; pc.p1 = dconv_out_.addr; pc.p2 = qk_invn_buf_.addr;
                pc.u0 = T_; pc.u1 = LIN_HK; pc.u2 = 8192u; pc.op = 17u;
                cmd_qwen35(cb, pc, LIN_HK, T_);
            }
            ComputeScheduler::barrier_compute(cb);

            // ULTRA-FAST v4.0 ZERO-BARRIER WAVE32 Gated DeltaNet BPTT Backward!
            {
                PushConstQwen35 pc{};
                pc.p0 = qkv_conv_f32; pc.p1 = act.beta_buf.addr; pc.p2 = act.g_buf.addr;
                pc.p3 = ddelta_o_.addr; pc.p4 = act.delta_ckpts.addr;
                pc.p5 = dqkv_part_f16_.addr; pc.p6 = dconv_out_.addr; pc.p7 = dbeta_dg_sum_.addr;
                pc.u0 = S_; pc.u1 = LIN_HV; pc.u2 = LIN_HK; pc.u3 = ckpt_stride_; pc.op = 12u;
                const auto& p = pipes_.get("deltanet_bwd_w32");
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cb, LIN_HV, 16u, B_);
            }
            ComputeScheduler::barrier_compute(cb);

            // Post-step combine 16 FP16 partials + L2-norm backward
            {
                PushConstQwen35 pc0{};
                pc0.p0 = dqkv_part_f16_.addr; pc0.p1 = qkv_conv_f32; pc0.p2 = dconv_out_.addr; pc0.p3 = qk_invn_buf_.addr;
                pc0.u0 = T_; pc0.u1 = LIN_HK; pc0.u3 = 0u; pc0.op = 13u;
                cmd_qwen35(cb, pc0, LIN_HK, T_);

                PushConstQwen35 pc1{};
                pc1.p0 = act.beta_buf.addr; pc1.p1 = dbeta_dg_sum_.addr; pc1.p2 = db_raw_.addr;
                pc1.p3 = act.a_raw.addr; pc1.p4 = ly.dt_bias.addr; pc1.p5 = ly.a_log.addr;
                pc1.p7 = da_raw_.addr;
                pc1.u0 = T_; pc1.u1 = LIN_HV; pc1.u3 = 1u; pc1.op = 13u;
                cmd_qwen35(cb, pc1, div_ceil(T_ * LIN_HV, 128u));
            }
            ComputeScheduler::barrier_compute(cb);

            uint64_t qkv_pre_f32 = use_fp16_act_cache_ ? qkv_raw_.addr : act.qkv_pre_silu.addr;
            if (use_fp16_act_cache_) {
                cmd_cast_f32(cb, act.qkv_pre_silu.addr, qkv_pre_f32, T_ * 8192u);
                ComputeScheduler::barrier_compute(cb);
            }
            {
                PushConstQwen35 pc{};
                pc.p0 = qkv_pre_f32; pc.p1 = ly.conv1d_w.addr; pc.p2 = dconv_out_.addr; pc.p3 = dqkv_raw_.addr;
                pc.u0 = S_; pc.u1 = 8192u; pc.op = 9u;
                cmd_qwen35(cb, pc, div_ceil(8192u, 128u), S_, B_);
            }
            ComputeScheduler::barrier_compute(cb);

            cmd_cast_f16(cb, dqkv_raw_.addr, a_f16_tmp_.addr, T_ * 8192u);
            ComputeScheduler::barrier_compute(cb);
            cmd_gemm(cb, a_f16_tmp_.addr, ly.in_proj_qkv.addr, dx_tmp_.addr, T_, C, 8192u, BF16, 2u | 8u);
            ComputeScheduler::barrier_compute(cb);
            cmd_cast_f16(cb, dz_tmp_.addr, a_f16_tmp_.addr, T_ * 4096u);
            ComputeScheduler::barrier_compute(cb);
            cmd_gemm(cb, a_f16_tmp_.addr, ly.in_proj_z.addr,   dx_tmp_.addr, T_, C, 4096u, BF16, 3u | 8u);
            ComputeScheduler::barrier_compute(cb);
            cmd_gemm(cb, db_raw_.addr,   ly.in_proj_b.addr,   dx_tmp_.addr, T_, C, 32u,   BF16, 3u);
            ComputeScheduler::barrier_compute(cb);
            cmd_gemm(cb, da_raw_.addr,   ly.in_proj_a.addr,   dx_tmp_.addr, T_, C, 32u,   BF16, 3u);
            ComputeScheduler::barrier_compute(cb);

            PushConstQwen35 rb1{};
            rb1.p0 = act.x_in.addr; rb1.p1 = ly.norm1_w.addr; rb1.p2 = dx_tmp_.addr; rb1.p3 = act.rstd1.addr;
            rb1.p4 = dx_cur_.addr; rb1.u0 = T_; rb1.u1 = C; rb1.u2 = 1u; rb1.op = 1u;
            cmd_qwen35(cb, rb1, T_);
            ComputeScheduler::barrier_compute(cb);
        }
    }
}

float Qwen35SHFTEngine::run_micro_step(const std::vector<uint32_t>& inp, const std::vector<uint32_t>& tgt,
                                       uint32_t start_layer, const std::vector<IRMSlotSlices>& irm_slots,
                                       VkSemaphore wait_sem, uint64_t wait_val,
                                       bool do_backward, bool use_sparse_mlp) {
    // Masked Token Packing: identify ONLY supervised tokens (target != 0xFFFFFFFF) for LM Head + CE!
    std::vector<uint32_t> valid_pos;
    std::vector<uint32_t> valid_tgt;
    valid_pos.reserve(T_);
    valid_tgt.reserve(T_);
    for (uint32_t t = 0; t < T_; ++t) {
        if (t < tgt.size() && tgt[t] != 0xFFFFFFFFu && tgt[t] < V) {
            valid_pos.push_back(t);
            valid_tgt.push_back(tgt[t]);
        }
    }
    uint32_t N_valid = static_cast<uint32_t>(valid_pos.size());
    float inv_valid = (N_valid > 0) ? (1.0f / static_cast<float>(N_valid)) : 0.0f;
    // Pad to 128-row boundary so WMMA ALWAYS hits aligned fast_fp16_col / fast_f16a_row (avoids +20ms unaligned tail!)
    uint32_t N_pad = (N_valid > 0) ? std::min(T_, ((N_valid + 127u) & ~127u)) : 0u;
    while (valid_tgt.size() < N_pad) {
        valid_pos.push_back(0u);
        valid_tgt.push_back(0xFFFFFFFFu);
    }

    if (N_pad > 0) {
        ws_arena_.upload(valid_pos_buf_, valid_pos.data(), N_pad * 4ULL);
        ws_arena_.upload(valid_tgt_buf_, valid_tgt.data(), N_pad * 4ULL);
    }
    if (irm_slots.empty()) {
        ws_arena_.upload(input_ids_, inp.data(), T_ * 4ULL);
    }

    uint32_t active_layers = NUM_LAYERS - start_layer;
    uint32_t bwd_splits = do_backward ? (active_layers > 16 ? 2u : 1u) : 0u;
    uint32_t num_chunks = 2u + bwd_splits;

    sched_.record_micro_step_chunks(num_chunks, [&](uint32_t cid, VkCommandBuffer cb) {
        if (cid == 0u) {
            if (irm_slots.empty()) {
                PushConstAux emb{};
                emb.p0 = embed_tokens_.addr; emb.p1 = input_ids_.addr; emb.p2 = layers_[0].act.x_in.addr;
                emb.u0 = T_; emb.u1 = C; emb.u2 = static_cast<uint32_t>(WeightDType::FP16); emb.op = 9u;
                cmd_aux(cb, emb, div_ceil(C, 256u), T_);
                ComputeScheduler::barrier_compute(cb);
            } else {
                const auto& p = pipes_.get("dequant_rmsnorm");
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                for (uint32_t b = 0; b < static_cast<uint32_t>(irm_slots.size()) && b < B_; ++b) {
                    uint64_t dst_off = layers_[start_layer].act.x_in.addr + static_cast<uint64_t>(b) * S_ * C * 4ULL;
                    PushConstDequantRms pc{};
                    pc.q_in_ptr = irm_slots[b].q_data.addr;
                    pc.scale_ptr = irm_slots[b].scales.addr;
                    pc.w_ptr = 0; pc.y_ptr = dx_tmp_.addr;
                    pc.raw_out_ptr = dst_off;
                    pc.rstd_ptr = 0;
                    pc.T = S_; pc.C = C; pc.group_size = irm_.group_size(); pc.eps = RMS_EPS;
                    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cb, S_, 1, 1);
                }
                ComputeScheduler::barrier_compute(cb);
            }

            for (uint32_t l = start_layer; l < NUM_LAYERS; ++l) {
                record_layer_forward(cb, l, use_sparse_mlp, do_backward);
            }

            PushConstQwen35 fn{};
            fn.p0 = x_final_in_.addr; fn.p1 = final_norm_w_.addr; fn.p2 = x_final_norm_.addr; fn.p3 = rstd_final_.addr;
            fn.u0 = T_; fn.u1 = C; fn.f0 = RMS_EPS; fn.op = 0u;
            cmd_qwen35(cb, fn, T_);
            ComputeScheduler::barrier_compute(cb);
        } else if (cid == 1u) {
            if (N_valid > 0) {
                // 1. Gather supervised tokens (+ aligned dummy pad rows with target=0xFFFFFFFF)
                {
                    PushConstQwen35 g{};
                    g.p0 = x_final_norm_.addr; g.p1 = valid_pos_buf_.addr; g.p2 = x_packed_lm_.addr;
                    g.u0 = N_pad; g.u1 = C; g.u3 = 0u; g.op = 18u;
                    cmd_qwen35(cb, g, div_ceil(C >> 2u, 128u), N_pad);
                    ComputeScheduler::barrier_compute(cb);
                }

                // 2. Chunked FP16 In-Place LM Head Fwd + Vec4 FP16 CE + Split-K FP16-A LM Head Bwd!
                //    CE_CHUNK = 1024 fits in 508 MB -> 1 SINGLE CHUNK for B=2 (2x less 1.27GB embed_tokens reads!)
                for (uint32_t t0 = 0; t0 < N_pad; t0 += CE_CHUNK) {
                    uint32_t tlen = std::min(CE_CHUNK, N_pad - t0);
                    uint64_t x_off    = x_packed_lm_.addr   + static_cast<uint64_t>(t0) * C * 4ULL;
                    uint64_t tgt_off  = valid_tgt_buf_.addr + static_cast<uint64_t>(t0) * 4ULL;
                    uint64_t loss_off = losses_all_.addr    + static_cast<uint64_t>(t0) * 4ULL;
                    uint64_t dx_off   = dx_packed_lm_.addr  + static_cast<uint64_t>(t0) * C * 4ULL;

                    // flags = 16u | 8u: FP16 A x FP16 embed -> FP16 logits directly!
                    cmd_cast_f16(cb, x_off, a_f16_tmp_.addr, tlen * C);
                    ComputeScheduler::barrier_compute(cb);
                    cmd_gemm(cb, a_f16_tmp_.addr, embed_tokens_.addr, logits_chunk_.addr, tlen, V, C, WeightDType::FP16, 16u | 8u, 1u, 1.0f);
                    ComputeScheduler::barrier_compute(cb);

                    // u2 = 1u: FP16 in-place CE with loss-scale LM_FP16_SCALE (64.0 -> zero FP16 underflow!)
                    PushConstQwen35 ce{};
                    ce.p0 = logits_chunk_.addr; ce.p1 = tgt_off; ce.p2 = logits_chunk_.addr; ce.p3 = loss_off;
                    ce.u0 = tlen; ce.u1 = V; ce.u2 = 1u; ce.f0 = inv_valid * LM_FP16_SCALE; ce.op = 16u;
                    cmd_qwen35(cb, ce, tlen);
                    ComputeScheduler::barrier_compute(cb);

                    if (do_backward) {
                        // flags = 2u | 8u: B RowMajor + FP16 A (half A bandwidth, -8 VGPRs!), alpha = 1 / LM_FP16_SCALE
                        bool use_splitk = using_wmma_ && (tlen >= 32u);
                        if (use_splitk) {
                            cmd_gemm(cb, logits_chunk_.addr, embed_tokens_.addr, dx_splitk_lm_.addr,
                                     tlen, C, V, WeightDType::FP16, 2u | 8u, LM_SPLIT_K, 1.0f / LM_FP16_SCALE);
                            ComputeScheduler::barrier_compute(cb);
                            PushConstQwen35 rd{};
                            rd.p0 = dx_splitk_lm_.addr; rd.p2 = dx_off;
                            rd.u0 = (tlen * C) >> 2u; rd.u1 = LM_SPLIT_K; rd.u3 = 2u; rd.op = 18u;
                            cmd_qwen35(cb, rd, div_ceil((tlen * C) >> 2u, 128u));
                            ComputeScheduler::barrier_compute(cb);
                        } else {
                            cmd_gemm(cb, logits_chunk_.addr, embed_tokens_.addr, dx_off,
                                     tlen, C, V, WeightDType::FP16, 2u | 8u, 1u, 1.0f / LM_FP16_SCALE);
                            ComputeScheduler::barrier_compute(cb);
                        }
                    }
                }
            }

            if (do_backward) {
                // 3. Zero dx_tmp_[T, C] and scatter dx_packed_lm_ back to valid positions!
                PushConstAux z{}; z.p0 = dx_tmp_.addr; z.u0 = T_ * C; z.op = 1u;
                cmd_aux(cb, z, div_ceil(T_ * C, 256u));
                ComputeScheduler::barrier_compute(cb);

                if (N_valid > 0) {
                    PushConstQwen35 sc{};
                    sc.p0 = dx_packed_lm_.addr; sc.p1 = valid_pos_buf_.addr; sc.p2 = dx_tmp_.addr;
                    sc.u0 = N_valid; sc.u1 = C; sc.u3 = 1u; sc.op = 18u;
                    cmd_qwen35(cb, sc, div_ceil(C >> 2u, 128u), N_valid);
                    ComputeScheduler::barrier_compute(cb);
                }

                PushConstQwen35 pc{};
                pc.p0 = x_final_in_.addr; pc.p1 = final_norm_w_.addr; pc.p2 = dx_tmp_.addr; pc.p3 = rstd_final_.addr;
                pc.p4 = dx_cur_.addr; pc.u0 = T_; pc.u1 = C; pc.u2 = 0u; pc.op = 1u;
                cmd_qwen35(cb, pc, T_);
                ComputeScheduler::barrier_compute(cb);
            }
        } else {
            uint32_t b_idx = cid - 2u;
            uint32_t half = div_ceil(active_layers, bwd_splits);
            int32_t l_high = static_cast<int32_t>(NUM_LAYERS) - 1 - static_cast<int32_t>(b_idx * half);
            int32_t l_low  = std::max(static_cast<int32_t>(start_layer), l_high - static_cast<int32_t>(half) + 1);
            for (int32_t l = l_high; l >= l_low; --l) {
                record_layer_backward(cb, static_cast<uint32_t>(l), use_sparse_mlp);
            }
        }
    });

    sched_.submit_micro_step(wait_sem, wait_val, true);

    if (N_valid == 0) return 0.0f;
    std::vector<float> host_losses(N_valid);
    ws_arena_.download(host_losses.data(), losses_all_, N_valid * sizeof(float));
    double total_loss = 0.0;
    for (float v : host_losses) total_loss += v;
    return static_cast<float>(total_loss / static_cast<double>(N_valid));
}

void Qwen35SHFTEngine::run_optimizer_step(uint32_t opt_step_idx, float lr, float& out_gnorm, bool& out_nan) {
    sched_.run_immediate([&](VkCommandBuffer cb) {
        PushConstAux z{}; z.p0 = nan_flag_.addr; z.u0 = 1u; z.op = 1u;
        cmd_aux(cb, z, 1);
        ComputeScheduler::barrier_compute(cb);

        const auto& p1 = pipes_.get("grad_reduce1");
        uint32_t partial_off = 0;

        auto enq_r1 = [&](const BufferSlice& g, uint32_t cnt) {
            if (cnt == 0) return;
            uint32_t nwg = std::min(div_ceil(cnt, 256u), 64u);
            PushConstGradReduce1 pc{ g.addr, reduce_partials_.addr, nan_flag_.addr, cnt, partial_off, 1e18f, 0u };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pipeline);
            vkCmdPushConstants(cb, p1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, nwg, 1, 1);
            partial_off += nwg;
        };

        auto for_active = [&](auto&& fn) {
            for (uint32_t l = fmr_.first_active_layer(); l < NUM_LAYERS; ++l) {
                const auto& r = fmr_.layer(l);
                if (!r.compute_weight_grad || r.active_rank == 0) continue;
                auto& ly = layers_[l];
                Qwen35LoRA* ls[4] = { &ly.lora_out, &ly.lora_gate, &ly.lora_up, &ly.lora_down };
                for (auto* a : ls) fn(*a, r.active_rank);
            }
        };

        for_active([&](const Qwen35LoRA& a, uint32_t rank) {
            enq_r1(a.dA, rank * a.in_dim);
            enq_r1(a.dB, a.out_dim * rank);
        });
        ComputeScheduler::barrier_compute(cb);

        const auto& p2 = pipes_.get("grad_reduce2");
        PushConstGradReduce2 pc2{};
        pc2.partial_ptr = reduce_partials_.addr;
        pc2.nan_flag_ptr = nan_flag_.addr;
        pc2.out_norm_ptr = global_norm_out_.addr;
        pc2.total_partials = partial_off;
        pc2.max_grad_norm = opt_.max_grad_norm;
        pc2.grad_scale = 1.0f / static_cast<float>(std::max(1u, opt_.grad_accum_steps));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2.pipeline);
        vkCmdPushConstants(cb, p2.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        vkCmdDispatch(cb, 1, 1, 1);
        ComputeScheduler::barrier_compute(cb);

        const auto& pa = pipes_.get("fused_adamw");
        float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(opt_step_idx));
        float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(opt_step_idx));

        auto enq_aw = [&](const BufferSlice& p, const BufferSlice& g, const BufferSlice& m, const BufferSlice& v, uint32_t cnt) {
            PushConstAdamW pca{};
            pca.param_ptr = p.addr; pca.grad_ptr = g.addr; pca.m_ptr = m.addr; pca.v_ptr = v.addr;
            pca.norm_ptr = global_norm_out_.addr; pca.nan_flag_ptr = nan_flag_.addr;
            pca.count = cnt; pca.lr = lr; pca.beta1 = 0.9f; pca.beta2 = 0.999f; pca.eps = 1e-8f;
            pca.weight_decay = opt_.weight_decay; pca.bc1 = bc1; pca.bc2 = bc2; pca.mode = 0u; pca.zero_grad = 1u;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pa.pipeline);
            vkCmdPushConstants(cb, pa.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pca), &pca);
            vkCmdDispatch(cb, div_ceil(cnt, 256u), 1, 1);
        };

        for_active([&](const Qwen35LoRA& a, uint32_t rank) {
            enq_aw(a.A, a.dA, a.mA, a.vA, rank * a.in_dim);
            enq_aw(a.B, a.dB, a.mB, a.vB, a.out_dim * rank);
        });
        ComputeScheduler::barrier_compute(cb);
    });

    float np[2] = {};
    uint32_t nf = 0;
    ws_arena_.download(np, global_norm_out_, sizeof(np));
    ws_arena_.download(&nf, nan_flag_, sizeof(nf));
    out_gnorm = np[0];
    out_nan = (nf != 0u);
}

void Qwen35SHFTEngine::observe_fmr_grad_norms() {
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        uint32_t rank = fmr_.layer(l).active_rank;
        if (rank == 0) continue;
        sched_.run_immediate([&](VkCommandBuffer cb) {
            const auto& p = pipes_.get("layer_stats");
            PushConstStatsDump pc{ layers_[l].lora_down.dB.addr, stats_out_.addr, C * rank, 0u };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, 1, 1, 1);
        });
        LayerStatsResult r{};
        ws_arena_.download(&r, stats_out_, sizeof(r));
        fmr_.observe_layer_grad_norm(l, r.l2_norm);
    }
}

void Qwen35SHFTEngine::populate_irm_cache(const std::vector<std::vector<uint32_t>>& train_in) {
    int32_t lc = fmr_.frozen_prefix_end();
    if (lc < 0) return;

    SHFTConfig icfg{};
    icfg.model.hidden_size = C;
    icfg.model.seq_len = S_;
    icfg.model.batch_size = 1;
    icfg.train.irm_group_size = 64;
    icfg.train.irm_ring_slots = std::max(3u, B_ * 2u);
    icfg.train.irm_ema_decay = 0.9f;
    icfg.train.irm_margin = 1.1f;

    uint32_t n = static_cast<uint32_t>(train_in.size());
    if (!irm_.init(ctx_, icfg, n, /*force_ring_mode=*/true)) {
        throw std::runtime_error("Failed to initialize IRM for Qwen3.5");
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<uint32_t> batch_inp(T_, 0u);
    for (uint32_t s = 0; s < n; s += B_) {
        uint32_t cur_b = std::min(B_, n - s);
        for (uint32_t b = 0; b < B_; ++b) {
            uint32_t src_idx = (b < cur_b) ? (s + b) : s;
            std::memcpy(batch_inp.data() + b * S_, train_in[src_idx].data(), S_ * sizeof(uint32_t));
        }
        ws_arena_.upload(input_ids_, batch_inp.data(), T_ * 4ULL);
        sched_.run_immediate([&](VkCommandBuffer cb) {
            PushConstAux emb{};
            emb.p0 = embed_tokens_.addr; emb.p1 = input_ids_.addr; emb.p2 = layers_[0].act.x_in.addr;
            emb.u0 = T_; emb.u1 = C; emb.u2 = static_cast<uint32_t>(WeightDType::FP16); emb.op = 9u;
            cmd_aux(cb, emb, div_ceil(C, 256u), T_);
            ComputeScheduler::barrier_compute(cb);

            for (uint32_t l = 0; l <= static_cast<uint32_t>(lc); ++l) {
                record_layer_forward(cb, l, false, false);
            }
        });
        for (uint32_t b = 0; b < cur_b; ++b) {
            IRMSlotSlices dst = irm_.get_write_target_for_sample(s + b);
            uint64_t src_off = layers_[lc + 1].act.x_in.addr + static_cast<uint64_t>(b) * S_ * C * 4ULL;
            sched_.run_immediate([&](VkCommandBuffer cb) {
                PushConstAux q{};
                q.p0 = src_off;
                q.p1 = dst.q_data.addr;
                q.p2 = dst.scales.addr;
                q.p3 = irm_.ema_max_buf().addr;
                q.u0 = S_; q.u1 = C; q.u2 = irm_.group_size();
                q.f0 = 0.9f; q.f1 = 1.1f; q.op = 4u;
                cmd_aux(cb, q, irm_.num_groups(), S_);
                ComputeScheduler::barrier_compute(cb);
            });
            irm_.commit_sample_from_staging(s + b);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "[IRM] Cached quantized y_{L_c=" << lc << "} for " << n << " samples in "
              << std::fixed << std::setprecision(2) << std::chrono::duration<double>(t1 - t0).count() << " s\n";
}

void Qwen35SHFTEngine::profile_breakdown() {
    std::cout << "\n=== SHFT v3.0 Turbo GPU Timestamp2 Breakdown (Qwen3.5-4B-Base, B=" << B_ << ", S=" << S_ << ", T=" << T_ << ") ===\n";
    // Warmup & profile on layer 1 (not layer 0!) so l > first_active_layer() exercises FULL DeltaNet Bwd!
    sched_.measure_gpu_ms([&](VkCommandBuffer cb) { record_layer_forward(cb, 1, false, true); });
    double t_lin_fwd  = sched_.measure_gpu_ms([&](VkCommandBuffer cb) { record_layer_forward(cb, 1, false, true); });
    double t_lin_bwd  = sched_.measure_gpu_ms([&](VkCommandBuffer cb) { record_layer_backward(cb, 1, false); });
    double t_full_fwd = sched_.measure_gpu_ms([&](VkCommandBuffer cb) { record_layer_forward(cb, 3, false, true); });
    double t_full_bwd = sched_.measure_gpu_ms([&](VkCommandBuffer cb) { record_layer_backward(cb, 3, false); });

    const auto& ly0 = layers_[1];
    const auto& act0 = ly0.act;
    double t_mlp_fwd_gemm = sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
        cmd_gemm(cb, act0.x_norm2.addr, ly0.wgate.addr, act0.gate_buf.addr, T_, I, C, WeightDType::FP16);
        cmd_gemm(cb, act0.x_norm2.addr, ly0.wup.addr,   act0.up_buf.addr,   T_, I, C, WeightDType::FP16);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, swiglu_tmp_.addr, ly0.wdown.addr, x_final_in_.addr, T_, C, I, WeightDType::FP16);
    });
    double t_delta_fwd = sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
        PushConstQwen35 p0{};
        p0.p0 = act0.qkv_conv.addr; p0.p1 = qk_norm_buf_.addr; p0.p2 = 0ul;
        p0.u0 = T_; p0.u1 = LIN_HK; p0.u2 = 4096u; p0.op = 17u;
        cmd_qwen35(cb, p0, LIN_HK, T_);
        ComputeScheduler::barrier_compute(cb);
        PushConstQwen35 pc{};
        pc.p0 = act0.qkv_conv.addr; pc.p1 = act0.beta_buf.addr; pc.p2 = act0.g_buf.addr;
        pc.p3 = act0.delta_out.addr; pc.p4 = act0.delta_ckpts.addr; pc.p5 = qk_norm_buf_.addr;
        pc.u0 = S_; pc.u1 = LIN_HV; pc.u2 = LIN_HK; pc.u3 = ckpt_stride_; pc.op = 11u;
        cmd_qwen35(cb, pc, LIN_HV, 1u, B_);
    });
    double t_delta_bwd = sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
        PushConstQwen35 p0{};
        p0.p0 = act0.qkv_conv.addr; p0.p1 = dconv_out_.addr; p0.p2 = qk_invn_buf_.addr;
        p0.u0 = T_; p0.u1 = LIN_HK; p0.u2 = 8192u; p0.op = 17u;
        cmd_qwen35(cb, p0, LIN_HK, T_);
        ComputeScheduler::barrier_compute(cb);
        PushConstQwen35 pc{};
        pc.p0 = act0.qkv_conv.addr; pc.p1 = act0.beta_buf.addr; pc.p2 = act0.g_buf.addr;
        pc.p3 = ddelta_o_.addr; pc.p4 = act0.delta_ckpts.addr;
        pc.p5 = dqkv_part_f16_.addr; pc.p6 = dconv_out_.addr; pc.p7 = dbeta_dg_sum_.addr;
        pc.u0 = S_; pc.u1 = LIN_HV; pc.u2 = LIN_HK; pc.u3 = ckpt_stride_; pc.op = 12u;
        const auto& p = pipes_.get("deltanet_bwd_w32");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, LIN_HV, 16u, B_);
    });
    const auto& act3 = layers_[3].act;
    double t_gqa_fwd = sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
        PushConstGqaFwd pc{};
        pc.q_ptr = act3.q_normed.addr; pc.k_ptr = act3.k_normed.addr; pc.v_ptr = act3.v_buf.addr;
        pc.o_ptr = act3.attn_raw.addr; pc.lse_ptr = act3.lse_buf.addr;
        pc.B = B_; pc.S = S_; pc.H = FULL_H; pc.H_kv = FULL_HKV; pc.D = FULL_D;
        pc.scale = 1.0f / 16.0f; pc.causal = 1u;
        const auto& p = pipes_.get("gqa_fwd");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(S_, 4u), FULL_H, B_);
    });
    double t_gqa_bwd = sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
        PushConstGqaBwd pc{};
        pc.q_ptr = act3.q_normed.addr; pc.k_ptr = act3.k_normed.addr; pc.v_ptr = act3.v_buf.addr;
        pc.o_ptr = act3.attn_raw.addr; pc.lse_ptr = act3.lse_buf.addr; pc.do_ptr = dattn_raw_.addr;
        pc.dq_ptr = dq_tmp_.addr; pc.dk_ptr = dk_tmp_.addr; pc.dv_ptr = dv_tmp_.addr;
        pc.B = B_; pc.S = S_; pc.H = FULL_H; pc.H_kv = FULL_HKV; pc.D = FULL_D;
        pc.scale = 1.0f / 16.0f; pc.causal = 1u;
        pc.di_ptr = gqa_di_buf_.addr;
        const auto& p = pipes_.get("gqa_bwd");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        pc.mode = 0u; vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(S_, 4u), FULL_H, B_);
        ComputeScheduler::barrier_compute(cb);
        pc.mode = 1u; vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(S_, 4u), FULL_HKV, B_);
    });
    auto measure_lm = [&](uint32_t n_tok) {
        uint32_t n_pad = std::min(T_, ((n_tok + 127u) & ~127u));
        std::vector<uint32_t> fake_tgt(n_pad, 100u);
        for (uint32_t i = n_tok; i < n_pad; ++i) fake_tgt[i] = 0xFFFFFFFFu;
        ws_arena_.upload(valid_tgt_buf_, fake_tgt.data(), n_pad * 4ULL);
        return sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
            for (uint32_t t0 = 0; t0 < n_pad; t0 += CE_CHUNK) {
                uint32_t tlen = std::min(CE_CHUNK, n_pad - t0);
                uint64_t x_off = x_packed_lm_.addr + static_cast<uint64_t>(t0) * C * 4ULL;
                cmd_cast_f16(cb, x_off, a_f16_tmp_.addr, tlen * C);
                ComputeScheduler::barrier_compute(cb);
                cmd_gemm(cb, a_f16_tmp_.addr, embed_tokens_.addr, logits_chunk_.addr, tlen, V, C, WeightDType::FP16, 16u | 8u, 1u, 1.0f);
                ComputeScheduler::barrier_compute(cb);
                PushConstQwen35 ce{};
                ce.p0 = logits_chunk_.addr; ce.p1 = valid_tgt_buf_.addr; ce.p2 = logits_chunk_.addr; ce.p3 = losses_all_.addr;
                ce.u0 = tlen; ce.u1 = V; ce.u2 = 1u; ce.f0 = LM_FP16_SCALE / float(n_tok); ce.op = 16u;
                cmd_qwen35(cb, ce, tlen);
                ComputeScheduler::barrier_compute(cb);
                cmd_gemm(cb, logits_chunk_.addr, embed_tokens_.addr, dx_splitk_lm_.addr, tlen, C, V, WeightDType::FP16, 2u | 8u, LM_SPLIT_K, 1.0f / LM_FP16_SCALE);
                ComputeScheduler::barrier_compute(cb);
                PushConstQwen35 rd{};
                rd.p0 = dx_splitk_lm_.addr; rd.p2 = dx_packed_lm_.addr;
                rd.u0 = (tlen * C) >> 2u; rd.u1 = LM_SPLIT_K; rd.u3 = 2u; rd.op = 18u;
                cmd_qwen35(cb, rd, div_ceil((tlen * C) >> 2u, 128u));
                ComputeScheduler::barrier_compute(cb);
            }
        });
    };
    double t_lm_all  = measure_lm(T_);
    double t_lm_mask = measure_lm((T_ * 90u) / 100u); // Actual 90.7% supervised tokens in data_qwen35!
    double t_lora_bwd = sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
        cmd_lora_bwd(cb, ly0.lora_down, 16, true, swiglu_tmp_.addr, act0.lora_h_down.addr, dx_cur_.addr, dswiglu_.addr, T_);
        cmd_lora_bwd(cb, ly0.lora_gate, 16, true, act0.x_norm2.addr, act0.lora_h_gate.addr, dgate_.addr, dx_tmp_.addr, T_);
        cmd_lora_bwd(cb, ly0.lora_up,   16, true, act0.x_norm2.addr, act0.lora_h_up.addr,   dup_.addr,   dx_tmp_.addr, T_);
        cmd_lora_bwd(cb, ly0.lora_out,  16, true, act0.delta_norm_out.addr, act0.lora_h_out.addr, dx_cur_.addr, dout_proj_in_.addr, T_);
    });

    double est_s1 = 24.0 * (t_lin_fwd + t_lin_bwd) + 8.0 * (t_full_fwd + t_full_bwd) + t_lm_mask;
    double est_s2 = 12.0 * (t_lin_fwd + t_lin_bwd) + 4.0 * (t_full_fwd + t_full_bwd) + t_lm_mask;
    std::cout << std::fixed << std::setprecision(2)
              << "  LinearAttn Layer (x24, Zero-Recompute): Fwd=" << t_lin_fwd << " ms, Bwd=" << t_lin_bwd
              << " ms => 24x=" << 24.0 * (t_lin_fwd + t_lin_bwd) << " ms\n"
              << "    - MLP 3x GEMM Fwd (WMMA): " << t_mlp_fwd_gemm << " ms (" << (2.0*T_*C*I*3.0 / (t_mlp_fwd_gemm*1e-3) / 1e12) << " TFLOPS!)\n"
              << "    - DeltaNet Recur Fwd:     " << t_delta_fwd << " ms\n"
              << "    - DeltaNet Recur Bwd:     " << t_delta_bwd << " ms  (x24 = " << 24.0 * t_delta_bwd << " ms)\n"
              << "    - 4x LoRA Bwd (vec4):     " << t_lora_bwd << " ms  (x32 = " << 32.0 * t_lora_bwd << " ms)\n"
              << "  FullAttn Layer   (x8,  Zero-Recompute): Fwd=" << t_full_fwd << " ms, Bwd=" << t_full_bwd
              << " ms =>  8x=" << 8.0 * (t_full_fwd + t_full_bwd) << " ms\n"
              << "    - Zero-Spill GQA Fwd:     " << t_gqa_fwd << " ms\n"
              << "    - Zero-Spill GQA Bwd:     " << t_gqa_bwd << " ms\n"
              << "  LM Head+CE (100% / 65% SFT):" << t_lm_all << " ms / " << t_lm_mask << " ms\n"
              << "  ESTIMATED Stage 1 (32L):    " << est_s1 << " ms (" << (T_ / (est_s1 * 1e-3)) << " tok/s!)\n"
              << "  ESTIMATED Stage 2 (16L):    " << est_s2 << " ms (" << (T_ / (est_s2 * 1e-3)) << " tok/s!)\n";
}

bool Qwen35SHFTEngine::dump_forward_parity(const std::vector<uint32_t>& tokens, const std::string& dump_dir) {
    fs::create_directories(u8p(dump_dir));
    std::vector<uint32_t> padded(T_, 248044u);
    uint32_t n_tok = std::min(static_cast<uint32_t>(tokens.size()), T_);
    for (uint32_t i = 0; i < n_tok; ++i) padded[i] = tokens[i];

    ws_arena_.upload(input_ids_, padded.data(), T_ * 4ULL);
    sched_.run_immediate([&](VkCommandBuffer cb) {
        PushConstAux emb{};
        emb.p0 = embed_tokens_.addr; emb.p1 = input_ids_.addr; emb.p2 = layers_[0].act.x_in.addr;
        emb.u0 = T_; emb.u1 = C; emb.u2 = static_cast<uint32_t>(WeightDType::FP16); emb.op = 9u;
        cmd_aux(cb, emb, div_ceil(C, 256u), T_);
        ComputeScheduler::barrier_compute(cb);

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            record_layer_forward(cb, l, false, false);
        }

        PushConstQwen35 pc{};
        pc.p0 = x_final_in_.addr; pc.p1 = final_norm_w_.addr; pc.p2 = x_final_norm_.addr; pc.p3 = rstd_final_.addr;
        pc.u0 = T_; pc.u1 = C; pc.f0 = RMS_EPS; pc.op = 0u;
        cmd_qwen35(cb, pc, T_);
        ComputeScheduler::barrier_compute(cb);

        uint32_t m = std::min(n_tok, CE_CHUNK);
        cmd_gemm(cb, x_final_norm_.addr, embed_tokens_.addr, logits_chunk_.addr, m, V, C, WeightDType::FP16, 0u);
        ComputeScheduler::barrier_compute(cb);
    });

    uint32_t m = std::min(n_tok, CE_CHUNK);
    std::vector<float> logits(static_cast<size_t>(m) * V);
    ws_arena_.download(logits.data(), logits_chunk_, logits.size() * 4ULL);

    std::vector<float> h_l1(static_cast<size_t>(m) * C), h_l4(static_cast<size_t>(m) * C), h_fin(static_cast<size_t>(m) * C);
    act_arena_.download(h_l1.data(), layers_[1].act.x_in, h_l1.size() * 4ULL);
    act_arena_.download(h_l4.data(), layers_[4].act.x_in, h_l4.size() * 4ULL);
    ws_arena_.download(h_fin.data(), x_final_norm_, h_fin.size() * 4ULL);

    write_bin_u8(dump_dir + "/tokens.bin", padded.data(), m * 4ULL);
    write_bin_u8(dump_dir + "/gpu_logits.bin", logits.data(), logits.size() * 4ULL);
    write_bin_u8(dump_dir + "/gpu_h_after_l0.bin", h_l1.data(), h_l1.size() * 4ULL);
    write_bin_u8(dump_dir + "/gpu_h_after_l3.bin", h_l4.data(), h_l4.size() * 4ULL);
    write_bin_u8(dump_dir + "/gpu_h_final.bin", h_fin.data(), h_fin.size() * 4ULL);
    std::cout << "[Qwen3.5 Parity] Dumped 32-layer GPU forward outputs (" << m << " tokens) to " << dump_dir << "\n";
    return true;
}

double Qwen35SHFTEngine::evaluate_loss(const std::vector<std::vector<uint32_t>>& inputs,
                                       const std::vector<std::vector<uint32_t>>& targets) {
    double sum = 0.0;
    uint32_t n_batches = 0;
    std::vector<uint32_t> b_in(T_, 248044u), b_tg(T_, 0xFFFFFFFFu);
    std::vector<IRMSlotSlices> no_irm;
    for (size_t i = 0; i < inputs.size(); i += B_) {
        std::fill(b_in.begin(), b_in.end(), 248044u);
        std::fill(b_tg.begin(), b_tg.end(), 0xFFFFFFFFu);
        for (uint32_t b = 0; b < B_ && (i + b) < inputs.size(); ++b) {
            std::memcpy(b_in.data() + b * S_, inputs[i + b].data(), S_ * sizeof(uint32_t));
            std::memcpy(b_tg.data() + b * S_, targets[i + b].data(), S_ * sizeof(uint32_t));
        }
        sum += run_micro_step(b_in, b_tg, 0, no_irm, VK_NULL_HANDLE, 0, false, false);
        ++n_batches;
    }
    return n_batches == 0 ? 0.0 : (sum / static_cast<double>(n_batches));
}

bool Qwen35SHFTEngine::run_production_training() {
    std::vector<std::vector<uint32_t>> train_in, train_tgt, val_in, val_tgt;
    if (!load_token_matrix(opt_.data_dir + "/train_in.bin", S_, opt_.max_train_samples, train_in) ||
        !load_token_matrix(opt_.data_dir + "/train_tgt.bin", S_, opt_.max_train_samples, train_tgt) ||
        !load_token_matrix(opt_.data_dir + "/val_in.bin", S_, opt_.max_val_samples, val_in) ||
        !load_token_matrix(opt_.data_dir + "/val_tgt.bin", S_, opt_.max_val_samples, val_tgt)) {
        std::cerr << "[Qwen3.5] Failed to load tokenized dataset from " << opt_.data_dir << "\n";
        return false;
    }

    std::cout << "\n=========================================================================\n"
              << "  SHFT v3.0 Turbo Production Distillation Fine-Tuning: Qwen3.5-4B-Base\n"
              << "=========================================================================\n"
              << "  Train samples: " << train_in.size() << " x " << S_ << " tokens (MicroBatch B=" << B_ << ")"
              << " | Val samples: " << val_in.size() << " x " << S_ << " tokens\n"
              << "  Epochs: " << opt_.num_epochs << " | GradAccum: " << opt_.grad_accum_steps
              << " (EffBatch=" << (B_ * opt_.grad_accum_steps) << ")"
              << " | LR: " << std::scientific << std::setprecision(1) << opt_.lr << std::defaultfloat
              << " | LoRA r_max=" << opt_.lora_r_max << " r_low=" << opt_.lora_r_low << "\n"
              << "  SHFT Stage 2: 2-Stage Freeze (" << opt_.fmr_prefix_layers << "/32 prefix)"
              << " + IRM Ring + Top-k (" << topk_cap_ << "/" << T_ << ") + WMMA=" << (using_wmma_ ? "ON" : "OFF") << "\n";

    auto ev0 = std::chrono::high_resolution_clock::now();
    double val_loss_before = evaluate_loss(val_in, val_tgt);
    double val_ppl_before = std::exp(val_loss_before);
    double ev_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ev0).count();
    std::cout << "\n[Eval BEFORE Fine-Tuning] Val Loss = " << std::fixed << std::setprecision(4) << val_loss_before
              << " | Val PPL = " << std::setprecision(2) << val_ppl_before
              << " (" << ev_s << " s)\n\n";

    const uint32_t K = std::max(1u, opt_.grad_accum_steps);
    const uint32_t samples_per_step = K * B_;
    const uint32_t num_train = static_cast<uint32_t>(train_in.size());
    const uint32_t steps_per_epoch = num_train / samples_per_step;
    uint32_t opt_step = 0;

    fs::create_directories(u8p(opt_.out_dir));
    std::ofstream log_f(u8p(opt_.out_dir + "/train_log.csv"));
    log_f << "epoch,step,loss,grad_norm,step_sec,tok_per_sec,vram_mib,stage\n";

    std::vector<uint32_t> b_in(T_, 0u), b_tg(T_, 0xFFFFFFFFu);
    std::vector<IRMSlotSlices> no_irm;

    for (uint32_t epoch = 0; epoch < opt_.num_epochs; ++epoch) {
        if (epoch == 1 && opt_.use_fmr_2stage && !fmr_.is_locked()) {
            fmr_.lock_stage2();
            fmr_.print_status();
            for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                uint32_t r2 = fmr_.layer(l).active_rank;
                if (r2 > 0 && r2 < opt_.lora_r_max) {
                    float b_scale = static_cast<float>(r2) / static_cast<float>(opt_.lora_r_max);
                    auto repack_mat = [&](const BufferSlice& sl, uint32_t out_d, float mul) {
                        std::vector<float> full(static_cast<size_t>(out_d) * opt_.lora_r_max);
                        std::vector<float> packed(static_cast<size_t>(out_d) * r2);
                        lora_arena_.download(full.data(), sl, full.size() * 4ULL);
                        for (uint32_t o = 0; o < out_d; ++o) {
                            for (uint32_t j = 0; j < r2; ++j) {
                                packed[o * r2 + j] = full[o * opt_.lora_r_max + j] * mul;
                            }
                        }
                        lora_arena_.upload(sl, packed.data(), packed.size() * 4ULL);
                    };
                    auto& ly = layers_[l];
                    Qwen35LoRA* ls[4] = { &ly.lora_out, &ly.lora_gate, &ly.lora_up, &ly.lora_down };
                    for (auto* ad : ls) {
                        repack_mat(ad->B, ad->out_dim, b_scale);
                        repack_mat(ad->mB, ad->out_dim, 1.0f);
                        repack_mat(ad->vB, ad->out_dim, 1.0f);
                    }
                }
            }
            if (fmr_.frozen_prefix_end() >= 0) {
                populate_irm_cache(train_in);
            }
        }

        bool use_irm = (fmr_.is_locked() && fmr_.frozen_prefix_end() >= 0 && irm_.mode() != IRMMode::DISABLED);
        bool use_sparse = (epoch >= 1) && opt_.use_token_sparse_topk;
        uint32_t start_layer = use_irm ? fmr_.first_active_layer() : 0u;

        double ep_sec = 0.0;
        double ep_loss = 0.0;

        for (uint32_t s = 0; s < steps_per_epoch; ++s) {
            ++opt_step;
            auto st0 = std::chrono::high_resolution_clock::now();

            double loss_acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t base_idx = s * samples_per_step + k * B_;
                for (uint32_t b = 0; b < B_; ++b) {
                    std::memcpy(b_in.data() + b * S_, train_in[base_idx + b].data(), S_ * sizeof(uint32_t));
                    std::memcpy(b_tg.data() + b * S_, train_tgt[base_idx + b].data(), S_ * sizeof(uint32_t));
                }
                if (use_irm) {
                    std::vector<IRMSlotSlices> slots(B_);
                    uint64_t wait_val = 0;
                    for (uint32_t b = 0; b < B_; ++b) {
                        uint32_t slot_id = 0;
                        if (irm_.mode() == IRMMode::RING_BUFFER_STREAM) {
                            wait_val = irm_.async_prefetch_sample(base_idx + b, slot_id);
                        }
                        slots[b] = irm_.get_read_slot(base_idx + b, slot_id);
                    }
                    loss_acc += run_micro_step(
                        b_in, b_tg, start_layer, slots,
                        irm_.timeline_semaphore(), wait_val, true, use_sparse);
                } else {
                    loss_acc += run_micro_step(
                        b_in, b_tg, 0, no_irm,
                        VK_NULL_HANDLE, 0, true, false);
                }
            }

            if (epoch == 0 && opt_.use_fmr_2stage && !fmr_.is_locked()) {
                observe_fmr_grad_norms();
            }

            float gnorm = 0.0f;
            bool has_nan = false;
            uint32_t total_steps = std::max(1u, opt_.num_epochs * steps_per_epoch);
            float progress = static_cast<float>(opt_step - 1u) / static_cast<float>(std::max(1u, total_steps - 1u));
            float cur_lr = opt_.lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));
            run_optimizer_step(opt_step, cur_lr, gnorm, has_nan);

            double step_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - st0).count();
            double step_loss = loss_acc / static_cast<double>(K);
            double tps = static_cast<double>(T_ * K) / step_sec;
            double vram_mib = ctx_.query_vram_usage_bytes() / (1024.0 * 1024.0);
            ep_sec += step_sec;
            ep_loss += step_loss;

            const char* stage_str = use_irm ? "Stage2_Recycled" : "Stage1_Warmup";
            log_f << (epoch + 1) << "," << opt_step << "," << step_loss << "," << gnorm << ","
                  << step_sec << "," << tps << "," << vram_mib << "," << stage_str << "\n";
            log_f.flush();

            if ((s % 4u == 0u) || (s + 1u == steps_per_epoch)) {
                std::cout << "  [E" << (epoch + 1) << " Step " << std::setw(2) << (s + 1) << "/" << steps_per_epoch
                          << " " << stage_str << "] loss=" << std::fixed << std::setprecision(4) << step_loss
                          << " gnorm=" << std::setprecision(3) << gnorm
                          << (has_nan ? " [NAN-SKIP]" : "")
                          << " time=" << std::setprecision(2) << step_sec << "s"
                          << " (" << std::setprecision(1) << tps << " tok/s)"
                          << " VRAM=" << std::setprecision(0) << vram_mib << " MiB\n";
            }
        }

        double ep_tps = static_cast<double>(steps_per_epoch * K * T_) / ep_sec;
        double val_loss_ep = evaluate_loss(val_in, val_tgt);
        double val_ppl_ep = std::exp(val_loss_ep);
        std::cout << ">>> Epoch " << (epoch + 1) << " Summary: avg_train_loss=" << std::setprecision(4)
                  << (ep_loss / steps_per_epoch)
                  << " | Val Loss=" << val_loss_ep << " | Val PPL=" << std::setprecision(2) << val_ppl_ep
                  << " | Throughput=" << std::setprecision(1) << ep_tps << " tok/s"
                  << " | Total=" << std::setprecision(1) << ep_sec << " s\n\n";
    }

    export_lora(opt_.out_dir);
    return true;
}

bool Qwen35SHFTEngine::export_lora(const std::string& out_dir) const {
    fs::create_directories(u8p(out_dir));
    std::ofstream jf(u8p(out_dir + "/lora_manifest.json"));
    std::string escaped_model_dir = opt_.model_dir;
    std::replace(escaped_model_dir.begin(), escaped_model_dir.end(), '\\', '/');
    jf << "{\n"
       << "  \"model_dir\": \"" << escaped_model_dir << "\",\n"
       << "  \"lora_alpha\": " << opt_.lora_alpha << ",\n"
       << "  \"lora_r_max\": " << opt_.lora_r_max << ",\n"
       << "  \"layers\": [\n";

    std::ofstream bf(u8p(out_dir + "/lora_weights.bin"), std::ios::binary);
    uint64_t byte_off = 0;

    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        const auto& ly = layers_[l];
        uint32_t r_stage2 = fmr_.layer(l).active_rank;
        jf << "    {\"layer\": " << l
           << ", \"is_full_attn\": " << (ly.is_full_attn ? "true" : "false")
           << ", \"final_rank\": " << r_stage2
           << ", \"scale\": " << (r_stage2 > 0 ? (opt_.lora_alpha / static_cast<float>(r_stage2)) : 0.0f)
           << ", \"adapters\": [";

        if (r_stage2 > 0) {
            struct Entry { const char* name; const Qwen35LoRA* lora; };
            Entry entries[4] = {
                { ly.is_full_attn ? "self_attn.o_proj" : "linear_attn.out_proj", &ly.lora_out },
                { "mlp.gate_proj", &ly.lora_gate },
                { "mlp.up_proj",   &ly.lora_up },
                { "mlp.down_proj", &ly.lora_down },
            };

            for (int e = 0; e < 4; ++e) {
                const auto& ad = *entries[e].lora;
                uint64_t a_bytes = static_cast<uint64_t>(r_stage2) * ad.in_dim * sizeof(float);
                uint64_t b_bytes = static_cast<uint64_t>(ad.out_dim) * r_stage2 * sizeof(float);
                std::vector<float> a_buf(static_cast<size_t>(r_stage2) * ad.in_dim);
                std::vector<float> b_buf(static_cast<size_t>(ad.out_dim) * r_stage2);
                lora_arena_.download(a_buf.data(), ad.A, a_bytes);
                lora_arena_.download(b_buf.data(), ad.B, b_bytes);

                uint64_t a_off = byte_off;
                bf.write(reinterpret_cast<const char*>(a_buf.data()), static_cast<std::streamsize>(a_bytes));
                byte_off += a_bytes;

                uint64_t b_off = byte_off;
                bf.write(reinterpret_cast<const char*>(b_buf.data()), static_cast<std::streamsize>(b_bytes));
                byte_off += b_bytes;

                jf << "{\"name\": \"" << entries[e].name << "\", \"in_dim\": " << ad.in_dim
                   << ", \"out_dim\": " << ad.out_dim << ", \"rank\": " << r_stage2
                   << ", \"a_off\": " << a_off << ", \"b_off\": " << b_off << "}"
                   << (e < 3 ? ", " : "");
            }
        }
        jf << "]}" << (l + 1 < NUM_LAYERS ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    std::cout << "[Qwen3.5] Exported trained LoRA adapters (" << (byte_off / (1024.0 * 1024.0))
              << " MiB) to " << out_dir << "\n";
    return true;
}

} // namespace shft
