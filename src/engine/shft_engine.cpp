#include "engine/shft_engine.hpp"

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

namespace fs = std::filesystem;

namespace shft {

namespace {

inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

void write_bin(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to write binary dump: " + path);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

std::vector<uint8_t> convert_f32_weights(const std::vector<float>& src, uint32_t rows, uint32_t cols, WeightDType dtype) {
    std::vector<uint8_t> out;
    if (dtype == WeightDType::FP32) {
        out.resize(src.size() * sizeof(float));
        std::memcpy(out.data(), src.data(), out.size());
    } else if (dtype == WeightDType::FP16) {
        out.resize(src.size() * sizeof(uint16_t));
        auto* p = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) p[i] = SafetensorsLoader::f32_to_fp16(src[i]);
    } else if (dtype == WeightDType::BF16) {
        out.resize(src.size() * sizeof(uint16_t));
        auto* p = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) p[i] = SafetensorsLoader::f32_to_bf16(src[i]);
    } else if (dtype == WeightDType::Q4_0) {
        GGUFLoader::quantize_matrix_q4_0(src.data(), out, rows, cols);
    } else if (dtype == WeightDType::Q4_K) {
        GGUFLoader::quantize_matrix_q4_k(src.data(), out, rows, cols);
    }
    return out;
}

std::vector<float> make_random_matrix(std::mt19937& rng, uint32_t rows, uint32_t cols, float std_dev) {
    std::normal_distribution<float> dist(0.0f, std_dev);
    std::vector<float> v(static_cast<size_t>(rows) * cols);
    for (auto& x : v) x = dist(rng);
    return v;
}

} // namespace

SHFTEngine::~SHFTEngine() {
    shutdown();
}

uint64_t SHFTEngine::weight_bytes(uint32_t rows, uint32_t cols) const {
    uint64_t n = static_cast<uint64_t>(rows) * cols;
    switch (cfg_.flags.base_weight_dtype) {
        case WeightDType::FP32: return n * 4ULL;
        case WeightDType::FP16:
        case WeightDType::BF16: return n * 2ULL;
        case WeightDType::Q4_0: return (n / 32ULL) * 18ULL;
        case WeightDType::Q4_K: return (n / 256ULL) * 144ULL;
    }
    return n * 4ULL;
}

bool SHFTEngine::init(const SHFTConfig& cfg, bool init_b_nonzero) {
    shutdown();
    cfg_ = cfg;
    total_tokens_ = cfg_.model.batch_size * cfg_.model.seq_len;
    topk_cap_ = FreezeManagementRouter::align_topk_capacity(cfg_.train.topk_capacity, total_tokens_, 64u);

    if (!ctx_.init(cfg_.flags.enable_validation)) {
        return false;
    }
    ctx_.print_summary();

    std::string shader_dir = cfg_.train.shader_dir.empty() ? std::string(SHFT_SHADER_DIR) : cfg_.train.shader_dir;
    pipes_.init(ctx_, shader_dir);
    create_pipelines();

    if (!sched_.init(ctx_, std::max(64u, cfg_.model.num_layers * 2u + 8u))) {
        return false;
    }

    fmr_.init(cfg_);

    if (!allocate_and_init_weights(init_b_nonzero)) {
        return false;
    }
    allocate_activations_and_workspace();

    std::cout << "[SHFT] Engine initialized: layers=" << cfg_.model.num_layers
              << ", C=" << cfg_.model.hidden_size << ", I=" << cfg_.model.intermediate_size
              << ", H=" << cfg_.model.num_heads << ", H_kv=" << cfg_.model.num_kv_heads
              << ", D=" << cfg_.model.head_dim << ", T=" << total_tokens_
              << ", CoopMatrix=" << (using_coop_matrix_ ? "ON (FP32 Acc)" : "OFF (Subgroup+ShMem)")
              << ", ArenaUsed=" << (total_arena_bytes() / (1024.0 * 1024.0)) << " MiB\n";
    return true;
}

void SHFTEngine::shutdown() {
    if (ctx_.device() != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx_.device());
    }
    irm_.destroy();
    sched_.destroy();
    pipes_.destroy();
    act_arena_.destroy();
    lora_arena_.destroy();
    weights_arena_.destroy();
    layers_.clear();
    ctx_.shutdown();
}

void SHFTEngine::create_pipelines() {
    pipes_.create_pipeline("gemm", "dequant_gemm.comp.spv", sizeof(PushConstGemm), {}, false);

    // Cooperative Matrix pipeline (FP16 inputs -> ENFORCED FP32 accumulator)
    using_coop_matrix_ = false;
    if (cfg_.flags.use_coop_matrix != CoopMatrixMode::OFF && ctx_.caps().coop_matrix.supported) {
        try {
            const auto& cm = ctx_.caps().coop_matrix;
            pipes_.create_pipeline(
                "gemm_coop", "dequant_gemm_coop.comp.spv", sizeof(PushConstGemm),
                { {0, cm.M}, {1, cm.N}, {2, cm.K} },
                true);
            using_coop_matrix_ = true;
        } catch (const std::exception& e) {
            std::cerr << "[SHFT] CoopMatrix pipeline creation fell back to Subgroup+ShMem: " << e.what() << "\n";
            using_coop_matrix_ = false;
        }
    }

    pipes_.create_pipeline("gqa_fwd", "tiled_gqa_fwd.comp.spv", sizeof(PushConstGqaFwd), {}, true);
    pipes_.create_pipeline("gqa_bwd", "tiled_gqa_bwd.comp.spv", sizeof(PushConstGqaBwd), {}, true);
    pipes_.create_pipeline("rmsnorm_rope", "rmsnorm_rope.comp.spv", sizeof(PushConstRmsRope), {}, true);
    pipes_.create_pipeline("dequant_rmsnorm", "dequant_rmsnorm.comp.spv", sizeof(PushConstDequantRms), {}, true);
    pipes_.create_pipeline("swiglu", "swiglu.comp.spv", sizeof(PushConstSwiGLU), {}, false);
    pipes_.create_pipeline("lora_fwd", "lora_fwd.comp.spv", sizeof(PushConstLoRAFwd), {}, true);

    // Unified Kernel_LoRA_Bwd with Specialization Constant COMPUTE_WEIGHT_GRAD = 1 (active) / 0 (mid-frozen)
    pipes_.create_pipeline("lora_bwd_wgrad", "lora_bwd.comp.spv", sizeof(PushConstLoRABwd), { {0, 1u} }, true);
    pipes_.create_pipeline("lora_bwd_dxonly", "lora_bwd.comp.spv", sizeof(PushConstLoRABwd), { {0, 0u} }, true);

    pipes_.create_pipeline("grad_reduce1", "grad_reduce_pass1.comp.spv", sizeof(PushConstGradReduce1), {}, true);
    pipes_.create_pipeline("grad_reduce2", "grad_reduce_pass2.comp.spv", sizeof(PushConstGradReduce2), {}, true);
    pipes_.create_pipeline("fused_adamw", "fused_adamw.comp.spv", sizeof(PushConstAdamW), {}, true);
    pipes_.create_pipeline("layer_stats", "layer_stats_dump.comp.spv", sizeof(PushConstStatsDump), {}, true);
    pipes_.create_pipeline("aux_ops", "aux_ops.comp.spv", sizeof(PushConstAux), {}, true);
}

bool SHFTEngine::allocate_and_init_weights(bool init_b_nonzero) {
    const auto& m = cfg_.model;
    const uint32_t C = m.hidden_size;
    const uint32_t I = m.intermediate_size;
    const uint32_t Q_dim = m.num_heads * m.head_dim;
    const uint32_t KV_dim = m.num_kv_heads * m.head_dim;
    const uint32_t V = m.vocab_size;
    const uint32_t N = m.num_layers;
    const uint32_t R = cfg_.train.lora_r_max;
    const uint32_t T = total_tokens_;

    // Optional external loader (Safetensors or GGUF)
    SafetensorsLoader st_loader;
    GGUFLoader gguf_loader;
    bool has_st = false;
    bool has_gguf = false;
    std::string st_prefix = "model.layers.";
    std::vector<uint32_t> st_layer_ids;

    if (!cfg_.train.model_path.empty()) {
        fs::path mp(cfg_.train.model_path);
        if (mp.extension() == ".gguf") {
            has_gguf = gguf_loader.open(cfg_.train.model_path);
        } else {
            has_st = st_loader.open(cfg_.train.model_path);
            if (has_st) {
                st_layer_ids = st_loader.discover_layers(st_prefix);
                std::cout << "[SHFT] Opened Safetensors: " << st_loader.entries().size()
                          << " tensors, prefix='" << st_prefix << "', layers_found=" << st_layer_ids.size() << "\n";
            }
        }
    }

    auto align256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };

    // Calculate weights arena size
    uint64_t per_layer_w =
        align256(C * 4ULL) * 2ULL + // norm1, norm2 (fp32)
        align256(weight_bytes(Q_dim, C)) +
        align256(weight_bytes(KV_dim, C)) * 2ULL +
        align256(weight_bytes(C, Q_dim)) +
        align256(weight_bytes(I, C)) * 2ULL +
        align256(weight_bytes(C, I));

    uint64_t total_w =
        align256(weight_bytes(V, C)) * 2ULL + // embed + lm_head
        align256(C * 4ULL) +                  // final_norm
        per_layer_w * N + (1ULL << 20);

    ArenaKind w_kind = cfg_.flags.prefer_uma_zero_copy ? ArenaKind::DEVICE_UMA_OR_LOCAL : ArenaKind::DEVICE_LOCAL_ONLY;
    if (!weights_arena_.init(ctx_, total_w, w_kind, false)) return false;

    // Calculate LoRA arena size (params + grads + AdamW m/v + intermediate h)
    auto lora_bytes = [&](uint32_t in_d, uint32_t out_d) -> uint64_t {
        uint64_t a_n = static_cast<uint64_t>(R) * in_d;
        uint64_t b_n = static_cast<uint64_t>(out_d) * R;
        uint64_t state_mul = cfg_.flags.use_8bit_adamw_state ? 2ULL : 4ULL; // master + grad + (compressed or fp32 m,v)
        uint64_t a_tot = align256(a_n * 4ULL) * 2ULL + align256(a_n * state_mul + 4096ULL) * 2ULL;
        uint64_t b_tot = align256(b_n * 4ULL) * 2ULL + align256(b_n * state_mul + 4096ULL) * 2ULL;
        uint64_t h_tot = align256(static_cast<uint64_t>(T) * R * 4ULL);
        return a_tot + b_tot + h_tot;
    };
    uint64_t per_layer_lora =
        lora_bytes(C, Q_dim) + lora_bytes(C, KV_dim) + lora_bytes(Q_dim, C) +
        lora_bytes(C, I) * 2ULL + lora_bytes(I, C);
    uint64_t total_lora = per_layer_lora * N + (2ULL << 20);
    if (!lora_arena_.init(ctx_, total_lora, ArenaKind::DEVICE_UMA_OR_LOCAL, false)) return false;

    std::mt19937 rng(cfg_.train.seed);
    uint32_t real_tensors_loaded = 0;

    auto upload_weight_mat = [&](BufferSlice& dst, uint32_t rows, uint32_t cols,
                                 const std::string& st_name, const std::string& gguf_name,
                                 std::vector<float>* host_save) {
        uint64_t bytes = weight_bytes(rows, cols);
        dst = weights_arena_.alloc(bytes);

        // Try direct GGUF load first
        if (has_gguf && !gguf_name.empty()) {
            const auto* ti = gguf_loader.find(gguf_name);
            if (ti && ti->bytes == bytes) {
                std::vector<uint8_t> raw(static_cast<size_t>(bytes));
                if (gguf_loader.read_raw(gguf_name, raw.data(), bytes)) {
                    weights_arena_.upload(dst, raw.data(), bytes);
                    ++real_tensors_loaded;
                    return;
                }
            }
        }

        // Try Safetensors load
        if (has_st && !st_name.empty()) {
            const auto* e = st_loader.find(st_name);
            if (e && e->shape.size() == 2 && e->shape[0] >= rows && e->shape[1] == cols) {
                if (e->shape[0] == rows && e->dtype == cfg_.flags.base_weight_dtype) {
                    // Direct zero-conversion raw copy from Safetensors!
                    if (dst.host_ptr) {
                        if (st_loader.read_raw(st_name, dst.host_ptr, bytes)) {
                            ++real_tensors_loaded;
                            if (host_save) st_loader.read_as_fp32(st_name, *host_save);
                            return;
                        }
                    } else {
                        std::vector<uint8_t> raw(static_cast<size_t>(bytes));
                        if (st_loader.read_raw(st_name, raw.data(), bytes)) {
                            weights_arena_.upload(dst, raw.data(), bytes);
                            ++real_tensors_loaded;
                            if (host_save) st_loader.read_as_fp32(st_name, *host_save);
                            return;
                        }
                    }
                } else {
                    // Load as FP32 (sliced to [rows, cols] if embed_tokens truncated to vocab_size) and convert
                    std::vector<float> f32;
                    if (st_loader.read_as_fp32(st_name, f32)) {
                        f32.resize(static_cast<size_t>(rows) * cols);
                        auto packed = convert_f32_weights(f32, rows, cols, cfg_.flags.base_weight_dtype);
                        weights_arena_.upload(dst, packed.data(), packed.size());
                        ++real_tensors_loaded;
                        if (host_save) *host_save = std::move(f32);
                        return;
                    }
                }
            }
        }

        // Deterministic Xavier init fallback (for synthetic verification or missing shard 2 weights)
        float std_dev = 1.0f / std::sqrt(static_cast<float>(cols));
        auto f32 = make_random_matrix(rng, rows, cols, std_dev * 0.5f);
        auto packed = convert_f32_weights(f32, rows, cols, cfg_.flags.base_weight_dtype);
        weights_arena_.upload(dst, packed.data(), packed.size());
        if (host_save) {
            // Re-decode quantized/bf16 back to fp32 so PyTorch reference sees identical base weights!
            host_save->resize(f32.size());
            if (cfg_.flags.base_weight_dtype == WeightDType::BF16) {
                auto* p = reinterpret_cast<const uint16_t*>(packed.data());
                for (size_t i = 0; i < f32.size(); ++i) (*host_save)[i] = SafetensorsLoader::bf16_to_f32(p[i]);
            } else if (cfg_.flags.base_weight_dtype == WeightDType::FP16) {
                auto* p = reinterpret_cast<const uint16_t*>(packed.data());
                for (size_t i = 0; i < f32.size(); ++i) (*host_save)[i] = SafetensorsLoader::fp16_to_f32(p[i]);
            } else {
                *host_save = std::move(f32);
            }
        }
    };

    auto upload_norm = [&](BufferSlice& dst, uint32_t dim, const std::string& st_name, std::vector<float>* host_save) {
        dst = weights_arena_.alloc(dim * sizeof(float));
        std::vector<float> v(dim, 1.0f);
        if (has_st && !st_name.empty()) {
            std::vector<float> loaded;
            if (st_loader.read_as_fp32(st_name, loaded) && loaded.size() == dim) {
                v = std::move(loaded);
                ++real_tensors_loaded;
            }
        }
        weights_arena_.upload(dst, v.data(), dim * sizeof(float));
        if (host_save) *host_save = std::move(v);
    };

    auto alloc_lora = [&](LoRAAdapterGPU& l, uint32_t in_d, uint32_t out_d,
                          std::vector<float>* saveA, std::vector<float>* saveB) {
        l.in_dim = in_d;
        l.out_dim = out_d;
        l.max_rank = R;
        uint64_t a_n = static_cast<uint64_t>(R) * in_d;
        uint64_t b_n = static_cast<uint64_t>(out_d) * R;
        l.A  = lora_arena_.alloc(a_n * sizeof(float));
        l.B  = lora_arena_.alloc(b_n * sizeof(float));
        l.dA = lora_arena_.alloc(a_n * sizeof(float));
        l.dB = lora_arena_.alloc(b_n * sizeof(float));
        if (cfg_.flags.use_8bit_adamw_state) {
            uint64_t ga = (a_n + 63ULL) / 64ULL;
            uint64_t gb = (b_n + 63ULL) / 64ULL;
            // Interleaved 68 bytes per 64-element group (rank-shrink invariant!)
            uint64_t sa = ga * 68ULL;
            uint64_t sb = gb * 68ULL;
            l.mA = lora_arena_.alloc(sa); l.vA = lora_arena_.alloc(sa);
            l.mB = lora_arena_.alloc(sb); l.vB = lora_arena_.alloc(sb);
        } else {
            l.mA = lora_arena_.alloc(a_n * sizeof(float)); l.vA = lora_arena_.alloc(a_n * sizeof(float));
            l.mB = lora_arena_.alloc(b_n * sizeof(float)); l.vB = lora_arena_.alloc(b_n * sizeof(float));
        }
        l.h = lora_arena_.alloc(static_cast<uint64_t>(T) * R * sizeof(float));

        auto a_init = make_random_matrix(rng, R, in_d, 1.0f / std::sqrt(static_cast<float>(in_d)));
        std::vector<float> b_init(static_cast<size_t>(b_n), 0.0f);
        if (init_b_nonzero) {
            b_init = make_random_matrix(rng, out_d, R, 0.05f / std::sqrt(static_cast<float>(R)));
        }
        lora_arena_.upload(l.A, a_init.data(), a_n * sizeof(float));
        lora_arena_.upload(l.B, b_init.data(), b_n * sizeof(float));
        lora_arena_.zero_slice(l.dA); lora_arena_.zero_slice(l.dB);
        lora_arena_.zero_slice(l.mA); lora_arena_.zero_slice(l.vA);
        lora_arena_.zero_slice(l.mB); lora_arena_.zero_slice(l.vB);
        if (saveA) *saveA = std::move(a_init);
        if (saveB) *saveB = std::move(b_init);
    };

    std::string embed_name = st_loader.has("model.language_model.embed_tokens.weight")
        ? "model.language_model.embed_tokens.weight" : "model.embed_tokens.weight";
    upload_weight_mat(embed_tokens_, V, C, embed_name, "token_embd.weight",
                      store_host_verify_weights_ ? &host_embed_f32_ : nullptr);
    upload_norm(final_norm_w_, C, "model.norm.weight",
                store_host_verify_weights_ ? &host_final_norm_f32_ : nullptr);
    upload_weight_mat(lm_head_, V, C, "lm_head.weight", "output.weight",
                      store_host_verify_weights_ ? &host_lm_head_f32_ : nullptr);

    layers_.resize(N);
    if (store_host_verify_weights_) host_layers_.resize(N);

    for (uint32_t l = 0; l < N; ++l) {
        layers_[l].idx = l;
        uint32_t file_l = (l < st_layer_ids.size()) ? st_layer_ids[l] : l;
        std::string pfx = st_prefix + std::to_string(file_l) + ".";
        std::string gpfx = "blk." + std::to_string(l) + ".";
        auto* hl = store_host_verify_weights_ ? &host_layers_[l] : nullptr;

        upload_norm(layers_[l].norm1_w, C, pfx + "input_layernorm.weight", hl ? &hl->norm1 : nullptr);
        upload_weight_mat(layers_[l].wq, Q_dim, C, pfx + "self_attn.q_proj.weight", gpfx + "attn_q.weight", hl ? &hl->wq : nullptr);
        upload_weight_mat(layers_[l].wk, KV_dim, C, pfx + "self_attn.k_proj.weight", gpfx + "attn_k.weight", hl ? &hl->wk : nullptr);
        upload_weight_mat(layers_[l].wv, KV_dim, C, pfx + "self_attn.v_proj.weight", gpfx + "attn_v.weight", hl ? &hl->wv : nullptr);
        upload_weight_mat(layers_[l].wo, C, Q_dim, pfx + "self_attn.o_proj.weight", gpfx + "attn_output.weight", hl ? &hl->wo : nullptr);

        upload_norm(layers_[l].norm2_w, C, pfx + "post_attention_layernorm.weight", hl ? &hl->norm2 : nullptr);
        upload_weight_mat(layers_[l].wgate, I, C, pfx + "mlp.gate_proj.weight", gpfx + "ffn_gate.weight", hl ? &hl->wgate : nullptr);
        upload_weight_mat(layers_[l].wup,   I, C, pfx + "mlp.up_proj.weight",   gpfx + "ffn_up.weight",   hl ? &hl->wup : nullptr);
        upload_weight_mat(layers_[l].wdown, C, I, pfx + "mlp.down_proj.weight", gpfx + "ffn_down.weight", hl ? &hl->wdown : nullptr);

        alloc_lora(layers_[l].lora_q,    C, Q_dim, hl ? &hl->aq : nullptr, hl ? &hl->bq : nullptr);
        alloc_lora(layers_[l].lora_v,    C, KV_dim, hl ? &hl->av : nullptr, hl ? &hl->bv : nullptr);
        alloc_lora(layers_[l].lora_o,    Q_dim, C, hl ? &hl->ao : nullptr, hl ? &hl->bo : nullptr);
        alloc_lora(layers_[l].lora_gate, C, I,     hl ? &hl->ag : nullptr, hl ? &hl->bg : nullptr);
        alloc_lora(layers_[l].lora_up,   C, I,     hl ? &hl->au : nullptr, hl ? &hl->bu : nullptr);
        alloc_lora(layers_[l].lora_down, I, C,     hl ? &hl->ad : nullptr, hl ? &hl->bd : nullptr);
    }

    if (has_st || has_gguf) {
        std::cout << "[SHFT] Loaded " << real_tensors_loaded << " real tensors from " << cfg_.train.model_path << "\n";
    }
    return true;
}

void SHFTEngine::allocate_activations_and_workspace() {
    const auto& m = cfg_.model;
    const uint32_t T = total_tokens_;
    const uint32_t C = m.hidden_size;
    const uint32_t I = m.intermediate_size;
    const uint32_t Q_dim = m.num_heads * m.head_dim;
    const uint32_t KV_dim = m.num_kv_heads * m.head_dim;
    const uint32_t V = m.vocab_size;
    const uint32_t N = m.num_layers;
    const uint32_t R = cfg_.train.lora_r_max;
    const uint32_t Kcap = topk_cap_;

    auto align256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
    uint64_t f = sizeof(float);

    uint64_t per_layer_act =
        align256(T * C * f) * 4ULL +        // x_in, x_norm1, x_mid, x_norm2
        align256(T * f) * 4ULL +            // rstd1, rstd2, topk_scores, topk_mask
        align256(T * Q_dim * f) * 2ULL +    // q_rope, attn_out
        align256(T * KV_dim * f) * 2ULL +   // k_rope, v_proj
        align256(m.batch_size * m.num_heads * m.seq_len * f) + // lse
        align256(T * I * f) * 3ULL +        // gate, up, swiglu
        align256(Kcap * sizeof(uint32_t)) + // topk_idx
        align256(Kcap * C * f);             // mlp_in_sparse

    uint64_t shared_ws =
        align256(T * sizeof(uint32_t)) * 2ULL + // input_ids, target_ids
        align256(T * C * f) * 4ULL +            // x_embed, x_final_norm, dx_cur, dx_tmp
        align256(T * f) * 2ULL +                // rstd_final, losses
        align256(T * V * f) * 2ULL +            // logits, dlogits
        align256(T * Q_dim * f) * 2ULL +        // dq_tmp, dattn_tmp
        align256(T * KV_dim * f) * 2ULL +       // dk_tmp, dv_tmp
        align256(T * I * f) * 3ULL +            // dgate_tmp, dup_tmp, dswiglu_tmp
        align256(T * R * f) +                   // lora_dh_tmp
        align256(Kcap * C * f) * 3ULL +         // mlp_out_sparse, dmlp_in_sparse, dmlp_out_sparse
        align256(65536ULL * f) +                // reduce_partials
        align256(256ULL);                       // nan_flag, norm_out, stats_out

    uint64_t total_act = per_layer_act * N + shared_ws + (2ULL << 20);
    if (!act_arena_.init(ctx_, total_act, ArenaKind::DEVICE_UMA_OR_LOCAL, true)) {
        throw std::runtime_error("Failed to initialize activation StaticArena");
    }

    input_ids_    = act_arena_.alloc(T * sizeof(uint32_t));
    target_ids_   = act_arena_.alloc(T * sizeof(uint32_t));
    x_embed_      = act_arena_.alloc(T * C * f);
    x_final_norm_ = act_arena_.alloc(T * C * f);
    rstd_final_   = act_arena_.alloc(T * f);
    logits_       = act_arena_.alloc(T * V * f);
    dlogits_      = act_arena_.alloc(T * V * f);
    losses_       = act_arena_.alloc(T * f);

    dx_cur_          = act_arena_.alloc(T * C * f);
    dx_tmp_          = act_arena_.alloc(T * C * f);
    dq_tmp_          = act_arena_.alloc(T * Q_dim * f);
    dk_tmp_          = act_arena_.alloc(T * KV_dim * f);
    dv_tmp_          = act_arena_.alloc(T * KV_dim * f);
    dattn_tmp_       = act_arena_.alloc(T * Q_dim * f);
    dgate_tmp_       = act_arena_.alloc(T * I * f);
    dup_tmp_         = act_arena_.alloc(T * I * f);
    dswiglu_tmp_     = act_arena_.alloc(T * I * f);
    lora_dh_tmp_     = act_arena_.alloc(T * R * f);
    mlp_out_sparse_  = act_arena_.alloc(Kcap * C * f);
    dmlp_in_sparse_  = act_arena_.alloc(Kcap * C * f);
    dmlp_out_sparse_ = act_arena_.alloc(Kcap * C * f);

    reduce_partials_ = act_arena_.alloc(65536ULL * f);
    nan_flag_        = act_arena_.alloc(sizeof(uint32_t));
    global_norm_out_ = act_arena_.alloc(2ULL * f);
    stats_out_       = act_arena_.alloc(sizeof(LayerStatsResult));

    for (uint32_t l = 0; l < N; ++l) {
        auto& ly = layers_[l];
        ly.x_in         = act_arena_.alloc(T * C * f);
        ly.x_norm1      = act_arena_.alloc(T * C * f);
        ly.rstd1        = act_arena_.alloc(T * f);
        ly.q_rope       = act_arena_.alloc(T * Q_dim * f);
        ly.k_rope       = act_arena_.alloc(T * KV_dim * f);
        ly.v_proj       = act_arena_.alloc(T * KV_dim * f);
        ly.attn_out     = act_arena_.alloc(T * Q_dim * f);
        ly.lse          = act_arena_.alloc(m.batch_size * m.num_heads * m.seq_len * f);
        ly.x_mid        = act_arena_.alloc(T * C * f);
        ly.x_norm2      = act_arena_.alloc(T * C * f);
        ly.rstd2        = act_arena_.alloc(T * f);
        ly.gate         = act_arena_.alloc(T * I * f);
        ly.up           = act_arena_.alloc(T * I * f);
        ly.swiglu       = act_arena_.alloc(T * I * f);
        ly.topk_scores  = act_arena_.alloc(T * f);
        ly.topk_idx     = act_arena_.alloc(Kcap * sizeof(uint32_t));
        ly.topk_mask    = act_arena_.alloc(T * sizeof(uint32_t));
        ly.mlp_in_sparse = act_arena_.alloc(Kcap * C * f);
    }
}

void SHFTEngine::cmd_gemm(VkCommandBuffer cb, uint64_t a, uint64_t b, uint64_t c, uint64_t bias,
                          uint32_t M, uint32_t N, uint32_t K, WeightDType dtype, uint32_t flags, float alpha) {
    PushConstGemm pc{};
    pc.a_ptr = a;
    pc.b_ptr = b;
    pc.c_ptr = c;
    pc.bias_ptr = bias;
    pc.M = M;
    pc.N = N;
    pc.K = K;
    pc.dtype = static_cast<uint32_t>(dtype);
    pc.flags = flags;
    pc.alpha = alpha;

    const auto& cm = ctx_.caps().coop_matrix;
    bool use_coop = using_coop_matrix_ && (cm.M == 16u && cm.N == 16u && cm.K == 16u) && (M >= 16u && N >= 16u && K >= 16u);
    if (use_coop) {
        const auto& p = pipes_.get("gemm_coop");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(N, 128u), div_ceil(M, 128u), 1);
    } else {
        const auto& p = pipes_.get("gemm");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(N, 64u), div_ceil(M, 64u), 1);
    }
}

void SHFTEngine::cmd_rmsnorm_rope(VkCommandBuffer cb, uint64_t x, uint64_t w, uint64_t y, uint64_t rstd,
                                  uint32_t T, uint32_t S, uint32_t C, uint32_t head_dim, uint32_t mode) {
    PushConstRmsRope pc{};
    pc.x_ptr = x;
    pc.w_ptr = w;
    pc.y_ptr = y;
    pc.rstd_ptr = rstd;
    pc.T = T;
    pc.S = S;
    pc.C = C;
    pc.head_dim = head_dim;
    pc.eps = cfg_.model.rms_norm_eps;
    pc.rope_theta = cfg_.model.rope_theta;
    pc.mode = mode;

    const auto& p = pipes_.get("rmsnorm_rope");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, T, 1, 1);
}

void SHFTEngine::cmd_dequant_rmsnorm(VkCommandBuffer cb, const IRMSlotSlices& slot, uint64_t w, uint64_t y,
                                     uint64_t raw_out, uint64_t rstd, uint32_t T) {
    PushConstDequantRms pc{};
    pc.q_in_ptr = slot.q_data.addr;
    pc.scale_ptr = slot.scales.addr;
    pc.w_ptr = w;
    pc.y_ptr = y;
    pc.raw_out_ptr = raw_out;
    pc.rstd_ptr = rstd;
    pc.T = T;
    pc.C = cfg_.model.hidden_size;
    pc.group_size = irm_.group_size();
    pc.eps = cfg_.model.rms_norm_eps;

    const auto& p = pipes_.get("dequant_rmsnorm");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, T, 1, 1);
}

void SHFTEngine::cmd_gqa_fwd(VkCommandBuffer cb, uint64_t q, uint64_t k, uint64_t v, uint64_t o, uint64_t lse) {
    PushConstGqaFwd pc{};
    pc.q_ptr = q;
    pc.k_ptr = k;
    pc.v_ptr = v;
    pc.o_ptr = o;
    pc.lse_ptr = lse;
    pc.B = cfg_.model.batch_size;
    pc.S = cfg_.model.seq_len;
    pc.H = cfg_.model.num_heads;
    pc.H_kv = cfg_.model.num_kv_heads;
    pc.D = cfg_.model.head_dim;
    pc.scale = 1.0f / std::sqrt(static_cast<float>(pc.D));
    pc.causal = 1u;

    const auto& p = pipes_.get("gqa_fwd");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, div_ceil(pc.S, 4u), pc.H, pc.B);
}

void SHFTEngine::cmd_gqa_bwd(VkCommandBuffer cb, uint64_t q, uint64_t k, uint64_t v, uint64_t o, uint64_t lse,
                             uint64_t do_p, uint64_t dq, uint64_t dk, uint64_t dv) {
    PushConstGqaBwd pc{};
    pc.q_ptr = q; pc.k_ptr = k; pc.v_ptr = v; pc.o_ptr = o; pc.lse_ptr = lse;
    pc.do_ptr = do_p; pc.dq_ptr = dq; pc.dk_ptr = dk; pc.dv_ptr = dv;
    pc.B = cfg_.model.batch_size;
    pc.S = cfg_.model.seq_len;
    pc.H = cfg_.model.num_heads;
    pc.H_kv = cfg_.model.num_kv_heads;
    pc.D = cfg_.model.head_dim;
    pc.scale = 1.0f / std::sqrt(static_cast<float>(pc.D));
    pc.causal = 1u;

    const auto& p = pipes_.get("gqa_bwd");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);

    pc.mode = 0u; // dQ
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, div_ceil(pc.S, 4u), pc.H, pc.B);

    pc.mode = 1u; // dK, dV (deterministic, no atomicAdd(float))
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, div_ceil(pc.S, 4u), pc.H_kv, pc.B);
}

void SHFTEngine::cmd_swiglu(VkCommandBuffer cb, uint64_t gate, uint64_t up, uint64_t out, uint64_t dgate, uint64_t dup,
                            uint64_t mask, uint32_t T, uint32_t I, uint32_t mode) {
    PushConstSwiGLU pc{};
    pc.gate_ptr = gate; pc.up_ptr = up; pc.out_ptr = out;
    pc.dgate_ptr = dgate; pc.dup_ptr = dup; pc.mask_ptr = mask;
    pc.T = T; pc.I = I; pc.mode = mode;

    const auto& p = pipes_.get("swiglu");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, div_ceil(T * I, 256u), 1, 1);
}

void SHFTEngine::cmd_lora_fwd(VkCommandBuffer cb, const LoRAAdapterGPU& lora, uint32_t active_rank,
                              uint64_t x, uint64_t y, uint32_t T, uint64_t idx_ptr) {
    if (active_rank == 0) return;
    PushConstLoRAFwd pc{};
    pc.x_ptr = x;
    pc.a_ptr = lora.A.addr;
    pc.b_ptr = lora.B.addr;
    pc.h_ptr = lora.h.addr;
    pc.y_ptr = y;
    pc.idx_ptr = idx_ptr;
    pc.T = T;
    pc.in_dim = lora.in_dim;
    pc.out_dim = lora.out_dim;
    pc.rank = active_rank;
    pc.scale = cfg_.train.lora_alpha / static_cast<float>(active_rank);

    const auto& p = pipes_.get("lora_fwd");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);

    pc.stage = 0u;
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, active_rank, T, 1);
    ComputeScheduler::barrier_compute(cb);

    pc.stage = 1u;
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, div_ceil(lora.out_dim, 256u), T, 1);
}

void SHFTEngine::cmd_lora_bwd(VkCommandBuffer cb, const LoRAAdapterGPU& lora, uint32_t active_rank, bool compute_wgrad,
                              uint64_t x, uint64_t dy, uint64_t dx, uint32_t T, uint64_t idx_ptr) {
    if (active_rank == 0) return;
    PushConstLoRABwd pc{};
    pc.x_ptr = x;
    pc.h_ptr = lora.h.addr;
    pc.a_ptr = lora.A.addr;
    pc.b_ptr = lora.B.addr;
    pc.dy_ptr = dy;
    pc.dh_ptr = lora_dh_tmp_.addr;
    pc.dx_ptr = dx;
    pc.da_ptr = lora.dA.addr;
    pc.db_ptr = lora.dB.addr;
    pc.idx_ptr = idx_ptr;
    pc.T = T;
    pc.in_dim = lora.in_dim;
    pc.out_dim = lora.out_dim;
    pc.rank = active_rank;
    pc.scale = cfg_.train.lora_alpha / static_cast<float>(active_rank);

    const auto& p = pipes_.get(compute_wgrad ? "lora_bwd_wgrad" : "lora_bwd_dxonly");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);

    pc.stage = 0u; // dH = scale * dY @ B
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, active_rank, T, 1);
    ComputeScheduler::barrier_compute(cb);

    pc.stage = 1u; // dX += dH @ A
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, div_ceil(lora.in_dim, 256u), T, 1);

    if (compute_wgrad) {
        pc.stage = 2u; // dB += scale * dY^T @ H (all ranks fused!)
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(lora.out_dim, 256u), 1, 1);

        pc.stage = 3u; // dA += dH^T @ X (all ranks fused!)
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, div_ceil(lora.in_dim, 256u), 1, 1);
    }
}

void SHFTEngine::cmd_aux(VkCommandBuffer cb, const PushConstAux& pc, uint32_t gx, uint32_t gy, uint32_t gz) {
    const auto& p = pipes_.get("aux_ops");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, gx, gy, gz);
}

void SHFTEngine::record_layer_forward(VkCommandBuffer cb, uint32_t l, bool use_fused_irm_input, const IRMSlotSlices* irm_slot) {
    const auto& m = cfg_.model;
    const auto& ly = layers_[l];
    const auto& route = fmr_.layer(l);
    const uint32_t T = total_tokens_;
    const uint32_t C = m.hidden_size;
    const uint32_t I = m.intermediate_size;
    const uint32_t Q_dim = m.num_heads * m.head_dim;
    const uint32_t KV_dim = m.num_kv_heads * m.head_dim;
    const WeightDType dt = cfg_.flags.base_weight_dtype;
    const uint32_t rank = route.active_rank;

    // 1. Input RMSNorm (or Fused IRM Dequant + RMSNorm at boundary layer L_c + 1)
    if (use_fused_irm_input && irm_slot != nullptr) {
        cmd_dequant_rmsnorm(cb, *irm_slot, ly.norm1_w.addr, ly.x_norm1.addr, ly.x_in.addr, ly.rstd1.addr, T);
    } else {
        cmd_rmsnorm_rope(cb, ly.x_in.addr, ly.norm1_w.addr, ly.x_norm1.addr, ly.rstd1.addr, T, m.seq_len, C, m.head_dim, 0u);
    }
    ComputeScheduler::barrier_compute(cb);

    // 2. Q, K, V projections + Adaptive-Rank LoRA (Q, V)
    cmd_gemm(cb, ly.x_norm1.addr, ly.wq.addr, ly.q_rope.addr, 0, T, Q_dim, C, dt, 0u);
    cmd_gemm(cb, ly.x_norm1.addr, ly.wk.addr, ly.k_rope.addr, 0, T, KV_dim, C, dt, 0u);
    cmd_gemm(cb, ly.x_norm1.addr, ly.wv.addr, ly.v_proj.addr, 0, T, KV_dim, C, dt, 0u);
    ComputeScheduler::barrier_compute(cb);

    if (rank > 0) {
        cmd_lora_fwd(cb, ly.lora_q, rank, ly.x_norm1.addr, ly.q_rope.addr, T);
        cmd_lora_fwd(cb, ly.lora_v, rank, ly.x_norm1.addr, ly.v_proj.addr, T);
        ComputeScheduler::barrier_compute(cb);
    }

    // 3. RoPE on Q and K (in-place)
    cmd_rmsnorm_rope(cb, ly.q_rope.addr, 0, ly.q_rope.addr, 0, T, m.seq_len, Q_dim, m.head_dim, 1u);
    cmd_rmsnorm_rope(cb, ly.k_rope.addr, 0, ly.k_rope.addr, 0, T, m.seq_len, KV_dim, m.head_dim, 1u);
    ComputeScheduler::barrier_compute(cb);

    // 4. Tiled GQA Attention (always full tokens for KV integrity)
    cmd_gqa_fwd(cb, ly.q_rope.addr, ly.k_rope.addr, ly.v_proj.addr, ly.attn_out.addr, ly.lse.addr);
    ComputeScheduler::barrier_compute(cb);

    // 5. O projection + LoRA_o + Residual Add -> x_mid
    cmd_gemm(cb, ly.attn_out.addr, ly.wo.addr, ly.x_mid.addr, 0, T, C, Q_dim, dt, 0u);
    ComputeScheduler::barrier_compute(cb);
    if (rank > 0) {
        cmd_lora_fwd(cb, ly.lora_o, rank, ly.attn_out.addr, ly.x_mid.addr, T);
        ComputeScheduler::barrier_compute(cb);
    }
    PushConstAux add1{};
    add1.p0 = ly.x_mid.addr; add1.p1 = ly.x_in.addr; add1.u0 = T * C; add1.f0 = 1.0f; add1.f1 = 1.0f; add1.op = 0u;
    cmd_aux(cb, add1, div_ceil(T * C, 256u));
    ComputeScheduler::barrier_compute(cb);

    // 6. Post-Attention RMSNorm -> x_norm2
    cmd_rmsnorm_rope(cb, ly.x_mid.addr, ly.norm2_w.addr, ly.x_norm2.addr, ly.rstd2.addr, T, m.seq_len, C, m.head_dim, 0u);
    ComputeScheduler::barrier_compute(cb);

    // Output destination for this layer = next layer's x_in (or x_embed_ recycled as final hidden state)
    uint64_t next_x = (l + 1u < m.num_layers) ? layers_[l + 1u].x_in.addr : x_embed_.addr;

    // 7. MLP Branch: Dense OR Fixed-Capacity Top-k Token Sparsity (l > L_c, multiple of 64/128)
    bool sparse_mlp = cfg_.flags.use_token_sparse_topk && (topk_cap_ < T) &&
                      (static_cast<int32_t>(l) > fmr_.frozen_prefix_end());
    if (!sparse_mlp) {
        cmd_gemm(cb, ly.x_norm2.addr, ly.wgate.addr, ly.gate.addr, 0, T, I, C, dt, 0u);
        cmd_gemm(cb, ly.x_norm2.addr, ly.wup.addr,   ly.up.addr,   0, T, I, C, dt, 0u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_fwd(cb, ly.lora_gate, rank, ly.x_norm2.addr, ly.gate.addr, T);
            cmd_lora_fwd(cb, ly.lora_up,   rank, ly.x_norm2.addr, ly.up.addr,   T);
            ComputeScheduler::barrier_compute(cb);
        }
        cmd_swiglu(cb, ly.gate.addr, ly.up.addr, ly.swiglu.addr, 0, 0, 0, T, I, 0u);
        ComputeScheduler::barrier_compute(cb);

        cmd_gemm(cb, ly.swiglu.addr, ly.wdown.addr, next_x, 0, T, C, I, dt, 0u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_fwd(cb, ly.lora_down, rank, ly.swiglu.addr, next_x, T);
            ComputeScheduler::barrier_compute(cb);
        }
        PushConstAux add2{};
        add2.p0 = next_x; add2.p1 = ly.x_mid.addr; add2.u0 = T * C; add2.f0 = 1.0f; add2.f1 = 1.0f; add2.op = 0u;
        cmd_aux(cb, add2, div_ceil(T * C, 256u));
        ComputeScheduler::barrier_compute(cb);
    } else {
        // Fixed-Cap Top-k (K_cap = 64/128 multiple): NO prefix-sum, NO DispatchIndirect!
        PushConstAux sc{};
        sc.p0 = ly.x_norm2.addr; sc.p1 = ly.topk_scores.addr; sc.u0 = T; sc.u1 = C; sc.op = 5u;
        cmd_aux(cb, sc, T);
        ComputeScheduler::barrier_compute(cb);

        PushConstAux sel{};
        sel.p0 = ly.topk_scores.addr; sel.p1 = ly.topk_idx.addr; sel.p2 = ly.topk_mask.addr;
        sel.u0 = T; sel.u1 = topk_cap_; sel.op = 6u;
        cmd_aux(cb, sel, 1);
        ComputeScheduler::barrier_compute(cb);

        PushConstAux gath{};
        gath.p0 = ly.x_norm2.addr; gath.p1 = ly.topk_idx.addr; gath.p2 = ly.mlp_in_sparse.addr;
        gath.u0 = topk_cap_; gath.u1 = C; gath.op = 7u;
        cmd_aux(cb, gath, div_ceil(C, 256u), topk_cap_);
        ComputeScheduler::barrier_compute(cb);

        // Dense aligned GEMM on fixed K_cap tokens!
        cmd_gemm(cb, ly.mlp_in_sparse.addr, ly.wgate.addr, ly.gate.addr, 0, topk_cap_, I, C, dt, 0u);
        cmd_gemm(cb, ly.mlp_in_sparse.addr, ly.wup.addr,   ly.up.addr,   0, topk_cap_, I, C, dt, 0u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_fwd(cb, ly.lora_gate, rank, ly.mlp_in_sparse.addr, ly.gate.addr, topk_cap_);
            cmd_lora_fwd(cb, ly.lora_up,   rank, ly.mlp_in_sparse.addr, ly.up.addr,   topk_cap_);
            ComputeScheduler::barrier_compute(cb);
        }
        cmd_swiglu(cb, ly.gate.addr, ly.up.addr, ly.swiglu.addr, 0, 0, 0, topk_cap_, I, 0u);
        ComputeScheduler::barrier_compute(cb);

        cmd_gemm(cb, ly.swiglu.addr, ly.wdown.addr, mlp_out_sparse_.addr, 0, topk_cap_, C, I, dt, 0u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_fwd(cb, ly.lora_down, rank, ly.swiglu.addr, mlp_out_sparse_.addr, topk_cap_);
            ComputeScheduler::barrier_compute(cb);
        }

        // Copy residual x_mid -> next_x, then Scatter-Add sparse MLP outputs
        PushConstAux cp{};
        cp.p0 = next_x; cp.p1 = ly.x_mid.addr; cp.u0 = T * C; cp.op = 10u;
        cmd_aux(cb, cp, div_ceil(T * C, 256u));
        ComputeScheduler::barrier_compute(cb);

        PushConstAux scat{};
        scat.p0 = mlp_out_sparse_.addr; scat.p1 = ly.topk_idx.addr; scat.p2 = next_x;
        scat.u0 = topk_cap_; scat.u1 = C; scat.u2 = 0u; scat.op = 8u;
        cmd_aux(cb, scat, div_ceil(C, 256u), topk_cap_);
        ComputeScheduler::barrier_compute(cb);
    }
}

void SHFTEngine::record_layer_backward(VkCommandBuffer cb, uint32_t l) {
    const auto& m = cfg_.model;
    const auto& ly = layers_[l];
    const auto& route = fmr_.layer(l);
    const uint32_t T = total_tokens_;
    const uint32_t C = m.hidden_size;
    const uint32_t I = m.intermediate_size;
    const uint32_t Q_dim = m.num_heads * m.head_dim;
    const uint32_t KV_dim = m.num_kv_heads * m.head_dim;
    const WeightDType dt = cfg_.flags.base_weight_dtype;
    const uint32_t rank = route.active_rank;
    const bool wgrad = route.compute_weight_grad;

    bool sparse_mlp = cfg_.flags.use_token_sparse_topk && (topk_cap_ < T) &&
                      (static_cast<int32_t>(l) > fmr_.frozen_prefix_end());

    // 1. MLP Backward (given dx_cur = dL/dx_next)
    if (!sparse_mlp) {
        // dswiglu = dx_cur @ wdown (B not transposed -> flags=2)
        cmd_gemm(cb, dx_cur_.addr, ly.wdown.addr, dswiglu_tmp_.addr, 0, T, I, C, dt, 2u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_bwd(cb, ly.lora_down, rank, wgrad, ly.swiglu.addr, dx_cur_.addr, dswiglu_tmp_.addr, T);
            ComputeScheduler::barrier_compute(cb);
        }
        cmd_swiglu(cb, ly.gate.addr, ly.up.addr, dswiglu_tmp_.addr, dgate_tmp_.addr, dup_tmp_.addr, 0, T, I, 1u);
        ComputeScheduler::barrier_compute(cb);

        // dx_tmp = dgate @ wgate + dup @ wup + LoRA_gate/up bwd
        cmd_gemm(cb, dgate_tmp_.addr, ly.wgate.addr, dx_tmp_.addr, 0, T, C, I, dt, 2u);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, dup_tmp_.addr,   ly.wup.addr,   dx_tmp_.addr, 0, T, C, I, dt, 3u); // accum + B_not_trans
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_bwd(cb, ly.lora_gate, rank, wgrad, ly.x_norm2.addr, dgate_tmp_.addr, dx_tmp_.addr, T);
            ComputeScheduler::barrier_compute(cb);
            cmd_lora_bwd(cb, ly.lora_up,   rank, wgrad, ly.x_norm2.addr, dup_tmp_.addr,   dx_tmp_.addr, T);
            ComputeScheduler::barrier_compute(cb);
        }
    } else {
        PushConstAux gath{};
        gath.p0 = dx_cur_.addr; gath.p1 = ly.topk_idx.addr; gath.p2 = dmlp_out_sparse_.addr;
        gath.u0 = topk_cap_; gath.u1 = C; gath.op = 7u;
        cmd_aux(cb, gath, div_ceil(C, 256u), topk_cap_);
        ComputeScheduler::barrier_compute(cb);

        cmd_gemm(cb, dmlp_out_sparse_.addr, ly.wdown.addr, dswiglu_tmp_.addr, 0, topk_cap_, I, C, dt, 2u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_bwd(cb, ly.lora_down, rank, wgrad, ly.swiglu.addr, dmlp_out_sparse_.addr, dswiglu_tmp_.addr, topk_cap_);
            ComputeScheduler::barrier_compute(cb);
        }
        cmd_swiglu(cb, ly.gate.addr, ly.up.addr, dswiglu_tmp_.addr, dgate_tmp_.addr, dup_tmp_.addr, 0, topk_cap_, I, 1u);
        ComputeScheduler::barrier_compute(cb);

        cmd_gemm(cb, dgate_tmp_.addr, ly.wgate.addr, dmlp_in_sparse_.addr, 0, topk_cap_, C, I, dt, 2u);
        ComputeScheduler::barrier_compute(cb);
        cmd_gemm(cb, dup_tmp_.addr,   ly.wup.addr,   dmlp_in_sparse_.addr, 0, topk_cap_, C, I, dt, 3u);
        ComputeScheduler::barrier_compute(cb);
        if (rank > 0) {
            cmd_lora_bwd(cb, ly.lora_gate, rank, wgrad, ly.mlp_in_sparse.addr, dgate_tmp_.addr, dmlp_in_sparse_.addr, topk_cap_);
            ComputeScheduler::barrier_compute(cb);
            cmd_lora_bwd(cb, ly.lora_up,   rank, wgrad, ly.mlp_in_sparse.addr, dup_tmp_.addr,   dmlp_in_sparse_.addr, topk_cap_);
            ComputeScheduler::barrier_compute(cb);
        }

        // Zero dx_tmp then scatter sparse dmlp_in
        PushConstAux z{};
        z.p0 = dx_tmp_.addr; z.u0 = T * C; z.op = 1u;
        cmd_aux(cb, z, div_ceil(T * C, 256u));
        ComputeScheduler::barrier_compute(cb);

        PushConstAux scat{};
        scat.p0 = dmlp_in_sparse_.addr; scat.p1 = ly.topk_idx.addr; scat.p2 = dx_tmp_.addr;
        scat.u0 = topk_cap_; scat.u1 = C; scat.u2 = 1u; scat.op = 8u;
        cmd_aux(cb, scat, div_ceil(C, 256u), topk_cap_);
        ComputeScheduler::barrier_compute(cb);
    }

    // 2. Post-Attention RMSNorm Backward -> accumulate into dx_cur (residual gradient!)
    PushConstAux rb2{};
    rb2.p0 = ly.x_mid.addr; rb2.p1 = ly.norm2_w.addr; rb2.p2 = dx_tmp_.addr; rb2.p3 = ly.rstd2.addr;
    rb2.p4 = dx_cur_.addr; rb2.u0 = T; rb2.u1 = C; rb2.u2 = 1u; rb2.op = 2u;
    cmd_aux(cb, rb2, T);
    ComputeScheduler::barrier_compute(cb);

    // 3. Attention O-proj Backward
    cmd_gemm(cb, dx_cur_.addr, ly.wo.addr, dattn_tmp_.addr, 0, T, Q_dim, C, dt, 2u);
    ComputeScheduler::barrier_compute(cb);
    if (rank > 0) {
        cmd_lora_bwd(cb, ly.lora_o, rank, wgrad, ly.attn_out.addr, dx_cur_.addr, dattn_tmp_.addr, T);
        ComputeScheduler::barrier_compute(cb);
    }

    // 4. Tiled GQA Attention Backward (recompute, no O(S^2) matrix)
    cmd_gqa_bwd(cb, ly.q_rope.addr, ly.k_rope.addr, ly.v_proj.addr, ly.attn_out.addr, ly.lse.addr,
                dattn_tmp_.addr, dq_tmp_.addr, dk_tmp_.addr, dv_tmp_.addr);
    ComputeScheduler::barrier_compute(cb);

    // 5. RoPE Backward on dQ and dK
    cmd_rmsnorm_rope(cb, dq_tmp_.addr, 0, dq_tmp_.addr, 0, T, m.seq_len, Q_dim, m.head_dim, 3u);
    cmd_rmsnorm_rope(cb, dk_tmp_.addr, 0, dk_tmp_.addr, 0, T, m.seq_len, KV_dim, m.head_dim, 3u);
    ComputeScheduler::barrier_compute(cb);

    // 6. Q, K, V Projection Backward -> dx_tmp
    cmd_gemm(cb, dq_tmp_.addr, ly.wq.addr, dx_tmp_.addr, 0, T, C, Q_dim, dt, 2u);
    ComputeScheduler::barrier_compute(cb);
    cmd_gemm(cb, dk_tmp_.addr, ly.wk.addr, dx_tmp_.addr, 0, T, C, KV_dim, dt, 3u);
    ComputeScheduler::barrier_compute(cb);
    cmd_gemm(cb, dv_tmp_.addr, ly.wv.addr, dx_tmp_.addr, 0, T, C, KV_dim, dt, 3u);
    ComputeScheduler::barrier_compute(cb);

    if (rank > 0) {
        cmd_lora_bwd(cb, ly.lora_q, rank, wgrad, ly.x_norm1.addr, dq_tmp_.addr, dx_tmp_.addr, T);
        ComputeScheduler::barrier_compute(cb);
        cmd_lora_bwd(cb, ly.lora_v, rank, wgrad, ly.x_norm1.addr, dv_tmp_.addr, dx_tmp_.addr, T);
        ComputeScheduler::barrier_compute(cb);
    }

    // 7. Input RMSNorm Backward (skip for very first active layer since nothing below needs dx!)
    if (l > fmr_.first_active_layer()) {
        PushConstAux rb1{};
        rb1.p0 = ly.x_in.addr; rb1.p1 = ly.norm1_w.addr; rb1.p2 = dx_tmp_.addr; rb1.p3 = ly.rstd1.addr;
        rb1.p4 = dx_cur_.addr; rb1.u0 = T; rb1.u1 = C; rb1.u2 = 1u; rb1.op = 2u;
        cmd_aux(cb, rb1, T);
        ComputeScheduler::barrier_compute(cb);
    }
}

void SHFTEngine::record_micro_step(uint32_t start_layer, bool from_irm, const IRMSlotSlices* irm_slot) {
    const auto& m = cfg_.model;
    const uint32_t N = m.num_layers;
    const uint32_t T = total_tokens_;
    const uint32_t C = m.hidden_size;
    const uint32_t V = m.vocab_size;
    const uint32_t active_layers = N - start_layer;
    const uint32_t lps = std::max(1u, sched_.layers_per_submit());

    // Split forward and backward into TDR-safe chunks
    uint32_t fwd_chunks = div_ceil(active_layers, lps);
    uint32_t bwd_chunks = div_ceil(active_layers, lps);
    uint32_t total_chunks = fwd_chunks + 1u + bwd_chunks; // [fwd chunks] + [head+loss] + [bwd chunks]

    sched_.record_micro_step_chunks(total_chunks, [&](uint32_t chunk_idx, VkCommandBuffer cb) {
        if (chunk_idx < fwd_chunks) {
            uint32_t l_begin = start_layer + chunk_idx * lps;
            uint32_t l_end = std::min(N, l_begin + lps);
            if (chunk_idx == 0 && !from_irm) {
                // Embedding lookup -> layer 0 x_in
                PushConstAux emb{};
                emb.p0 = embed_tokens_.addr; emb.p1 = input_ids_.addr; emb.p2 = layers_[0].x_in.addr;
                emb.u0 = T; emb.u1 = C; emb.u2 = static_cast<uint32_t>(cfg_.flags.base_weight_dtype); emb.op = 9u;
                cmd_aux(cb, emb, div_ceil(C, 256u), T);
                ComputeScheduler::barrier_compute(cb);
            }
            for (uint32_t l = l_begin; l < l_end; ++l) {
                bool fused_irm = from_irm && (l == start_layer) && cfg_.flags.use_fused_unpack;
                if (from_irm && (l == start_layer) && !cfg_.flags.use_fused_unpack && irm_slot) {
                    // Non-fused IRM unpack: dequant into x_in first, then normal RMSNorm inside record_layer_forward
                    cmd_dequant_rmsnorm(cb, *irm_slot, 0, dx_tmp_.addr, layers_[l].x_in.addr, 0, T);
                    ComputeScheduler::barrier_compute(cb);
                }
                record_layer_forward(cb, l, fused_irm, irm_slot);
            }
        } else if (chunk_idx == fwd_chunks) {
            // Final RMSNorm -> LM Head -> CrossEntropy Loss Fwd+Bwd -> LM Head Bwd -> Final RMSNorm Bwd
            cmd_rmsnorm_rope(cb, x_embed_.addr, final_norm_w_.addr, x_final_norm_.addr, rstd_final_.addr,
                             T, m.seq_len, C, m.head_dim, 0u);
            ComputeScheduler::barrier_compute(cb);

            cmd_gemm(cb, x_final_norm_.addr, lm_head_.addr, logits_.addr, 0, T, V, C, cfg_.flags.base_weight_dtype, 0u);
            ComputeScheduler::barrier_compute(cb);

            PushConstAux ce{};
            ce.p0 = logits_.addr; ce.p1 = target_ids_.addr; ce.p2 = dlogits_.addr; ce.p3 = losses_.addr;
            ce.u0 = T; ce.u1 = V; ce.op = 3u;
            cmd_aux(cb, ce, T);
            ComputeScheduler::barrier_compute(cb);

            // Backprop through frozen LM head: dx_tmp = dlogits @ lm_head
            cmd_gemm(cb, dlogits_.addr, lm_head_.addr, dx_tmp_.addr, 0, T, C, V, cfg_.flags.base_weight_dtype, 2u);
            ComputeScheduler::barrier_compute(cb);

            // Final RMSNorm Backward -> dx_cur (overwrite, accum=0)
            PushConstAux rbf{};
            rbf.p0 = x_embed_.addr; rbf.p1 = final_norm_w_.addr; rbf.p2 = dx_tmp_.addr; rbf.p3 = rstd_final_.addr;
            rbf.p4 = dx_cur_.addr; rbf.u0 = T; rbf.u1 = C; rbf.u2 = 0u; rbf.op = 2u;
            cmd_aux(cb, rbf, T);
            ComputeScheduler::barrier_compute(cb);
        } else {
            uint32_t bc = chunk_idx - (fwd_chunks + 1u);
            int32_t l_high = static_cast<int32_t>(N) - 1 - static_cast<int32_t>(bc * lps);
            int32_t l_low  = std::max(static_cast<int32_t>(start_layer), l_high - static_cast<int32_t>(lps) + 1);
            for (int32_t l = l_high; l >= l_low; --l) {
                record_layer_backward(cb, static_cast<uint32_t>(l));
            }
        }
    });
}

void SHFTEngine::record_optimizer_step(uint32_t opt_step_idx) {
    sched_.record_optimizer_step([&](VkCommandBuffer cb) {
        // 1. Reset nan_flag to 0
        PushConstAux z{};
        z.p0 = nan_flag_.addr; z.u0 = 1u; z.op = 1u;
        cmd_aux(cb, z, 1);
        ComputeScheduler::barrier_compute(cb);

        // 2. Pass 1: Deterministic per-WG partial sum-of-squares + NaN/Inf check across all active LoRA grads
        const auto& p1 = pipes_.get("grad_reduce1");
        uint32_t partial_off = 0;

        auto enqueue_reduce = [&](const BufferSlice& grad_buf, uint32_t count) {
            if (count == 0) return;
            uint32_t num_wg = std::min(div_ceil(count, 256u), 64u);
            PushConstGradReduce1 pc{};
            pc.grad_ptr = grad_buf.addr;
            pc.partial_ptr = reduce_partials_.addr;
            pc.nan_flag_ptr = nan_flag_.addr;
            pc.count = count;
            pc.partial_offset = partial_off;
            pc.overflow_thresh = 1e18f;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pipeline);
            vkCmdPushConstants(cb, p1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, num_wg, 1, 1);
            partial_off += num_wg;
        };

        auto for_each_active_lora = [&](auto&& fn) {
            for (uint32_t l = fmr_.first_active_layer(); l < cfg_.model.num_layers; ++l) {
                const auto& r = fmr_.layer(l);
                if (!r.compute_weight_grad || r.active_rank == 0) continue;
                auto& ly = layers_[l];
                LoRAAdapterGPU* adapters[6] = {
                    &ly.lora_q, &ly.lora_v, &ly.lora_o, &ly.lora_gate, &ly.lora_up, &ly.lora_down
                };
                for (auto* a : adapters) {
                    fn(*a, r.active_rank);
                }
            }
        };

        for_each_active_lora([&](const LoRAAdapterGPU& a, uint32_t rank) {
            enqueue_reduce(a.dA, rank * a.in_dim);
            enqueue_reduce(a.dB, a.out_dim * rank);
        });
        ComputeScheduler::barrier_compute(cb);

        // 3. Pass 2: Single-WG deterministic final Global Norm + Clip Scale
        const auto& p2 = pipes_.get("grad_reduce2");
        PushConstGradReduce2 pc2{};
        pc2.partial_ptr = reduce_partials_.addr;
        pc2.nan_flag_ptr = nan_flag_.addr;
        pc2.out_norm_ptr = global_norm_out_.addr;
        pc2.total_partials = partial_off;
        pc2.max_grad_norm = cfg_.train.max_grad_norm;
        pc2.grad_scale = 1.0f / static_cast<float>(std::max(1u, cfg_.train.grad_accum_steps));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2.pipeline);
        vkCmdPushConstants(cb, p2.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        vkCmdDispatch(cb, 1, 1, 1);
        ComputeScheduler::barrier_compute(cb);

        // 4. Fused AdamW (Zero-sync NaN skip + FP32/8-bit state + Grad zeroing)
        const auto& pa = pipes_.get("fused_adamw");
        float bc1 = 1.0f - std::pow(cfg_.train.beta1, static_cast<float>(opt_step_idx));
        float bc2 = 1.0f - std::pow(cfg_.train.beta2, static_cast<float>(opt_step_idx));

        auto enqueue_adamw = [&](const BufferSlice& param, const BufferSlice& grad,
                                 const BufferSlice& m_s, const BufferSlice& v_s, uint32_t count) {
            PushConstAdamW pca{};
            pca.param_ptr = param.addr;
            pca.grad_ptr = grad.addr;
            pca.m_ptr = m_s.addr;
            pca.v_ptr = v_s.addr;
            pca.norm_ptr = global_norm_out_.addr;
            pca.nan_flag_ptr = nan_flag_.addr;
            pca.count = count;
            pca.lr = cfg_.train.lr;
            pca.beta1 = cfg_.train.beta1;
            pca.beta2 = cfg_.train.beta2;
            pca.eps = cfg_.train.eps;
            pca.weight_decay = cfg_.train.weight_decay;
            pca.bc1 = bc1;
            pca.bc2 = bc2;
            pca.mode = cfg_.flags.use_8bit_adamw_state ? 1u : 0u;
            pca.zero_grad = 1u;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pa.pipeline);
            vkCmdPushConstants(cb, pa.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pca), &pca);
            vkCmdDispatch(cb, div_ceil(count, 256u), 1, 1);
        };

        for_each_active_lora([&](const LoRAAdapterGPU& a, uint32_t rank) {
            enqueue_adamw(a.A, a.dA, a.mA, a.vA, rank * a.in_dim);
            enqueue_adamw(a.B, a.dB, a.mB, a.vB, a.out_dim * rank);
        });
        ComputeScheduler::barrier_compute(cb);
    });
}

LayerStatsResult SHFTEngine::dump_buffer_stats(const BufferSlice& buf, uint32_t count) {
    sched_.run_immediate([&](VkCommandBuffer cb) {
        const auto& p = pipes_.get("layer_stats");
        PushConstStatsDump pc{ buf.addr, stats_out_.addr, count, 0u };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, 1, 1, 1);
    });
    LayerStatsResult r{};
    act_arena_.download(&r, stats_out_, sizeof(r));
    return r;
}

void SHFTEngine::measure_layer_grad_norms_for_fmr() {
    for (uint32_t l = 0; l < cfg_.model.num_layers; ++l) {
        const auto& ly = layers_[l];
        uint32_t rank = fmr_.layer(l).active_rank;
        if (rank == 0) continue;
        // Combine L2 norm of dB across attention & MLP LoRAs as layer importance alpha_l
        auto s1 = dump_buffer_stats(ly.lora_o.dB, ly.lora_o.out_dim * rank);
        auto s2 = dump_buffer_stats(ly.lora_down.dB, ly.lora_down.out_dim * rank);
        float alpha = std::sqrt(s1.l2_norm * s1.l2_norm + s2.l2_norm * s2.l2_norm);
        fmr_.observe_layer_grad_norm(l, alpha);
    }
}

void SHFTEngine::populate_irm_cache(const std::vector<std::vector<uint32_t>>& dataset_inputs) {
    int32_t lc = fmr_.frozen_prefix_end();
    if (lc < 0) return;

    uint32_t num_samples = static_cast<uint32_t>(dataset_inputs.size());
    bool force_ring = cfg_.flags.use_irm_ring_cache;
    if (!irm_.init(ctx_, cfg_, num_samples, force_ring)) {
        throw std::runtime_error("Failed to initialize IRM");
    }

    const uint32_t T = total_tokens_;
    const uint32_t C = cfg_.model.hidden_size;
    const uint32_t G = irm_.num_groups();

    for (uint32_t s = 0; s < num_samples; ++s) {
        act_arena_.upload(input_ids_, dataset_inputs[s].data(), T * sizeof(uint32_t));

        IRMSlotSlices dst = irm_.get_write_target_for_sample(s);
        sched_.run_immediate([&](VkCommandBuffer cb) {
            PushConstAux emb{};
            emb.p0 = embed_tokens_.addr; emb.p1 = input_ids_.addr; emb.p2 = layers_[0].x_in.addr;
            emb.u0 = T; emb.u1 = C; emb.u2 = static_cast<uint32_t>(cfg_.flags.base_weight_dtype); emb.op = 9u;
            cmd_aux(cb, emb, div_ceil(C, 256u), T);
            ComputeScheduler::barrier_compute(cb);

            for (uint32_t l = 0; l <= static_cast<uint32_t>(lc); ++l) {
                record_layer_forward(cb, l, false, nullptr);
            }

            // y_{L_c} is now stored in layers_[lc + 1].x_in
            uint64_t y_lc_addr = layers_[lc + 1].x_in.addr;

            // Quantize y_{L_c} to INT8 group-quantized IRM slot (EMA + 1.1x margin)
            PushConstAux q{};
            q.p0 = y_lc_addr;
            q.p1 = dst.q_data.addr;
            q.p2 = dst.scales.addr;
            q.p3 = irm_.ema_max_buf().addr;
            q.u0 = T; q.u1 = C; q.u2 = irm_.group_size();
            q.f0 = cfg_.train.irm_ema_decay;
            q.f1 = cfg_.train.irm_margin;
            q.op = 4u;
            cmd_aux(cb, q, G, T);
            ComputeScheduler::barrier_compute(cb);
        });

        irm_.commit_sample_from_staging(s);
    }
    std::cout << "[IRM] Cached quantized y_{L_c=" << lc << "} for " << num_samples << " samples.\n";
}

std::vector<StepMetrics> SHFTEngine::run_training(const std::vector<std::vector<uint32_t>>& dataset_inputs,
                                                  const std::vector<std::vector<uint32_t>>& dataset_targets) {
    std::vector<StepMetrics> history;
    const uint32_t num_samples = static_cast<uint32_t>(dataset_inputs.size());
    const uint32_t T = total_tokens_;
    const uint32_t K = std::max(1u, cfg_.train.grad_accum_steps);

    // 1. GPU Timestamp2 TDR Auto-Calibration (measure 1 layer Fwd+Bwd on first sample)
    act_arena_.upload(input_ids_, dataset_inputs[0].data(), T * sizeof(uint32_t));
    double one_layer_ms = sched_.measure_gpu_ms([&](VkCommandBuffer cb) {
        record_layer_forward(cb, 0, false, nullptr);
        record_layer_backward(cb, 0);
    });
    sched_.calibrate_tdr_split(one_layer_ms, cfg_.model.num_layers, cfg_.train.tdr_target_ms);

    // Record initial Stage 1 CB_MicroStep (all layers active, 0..N-1)
    record_micro_step(0, false, nullptr);

    uint32_t opt_step = 0;
    uint32_t sample_cursor = 0;

    for (uint32_t epoch = 0; epoch < cfg_.train.num_epochs; ++epoch) {
        // Trigger 2-Stage Freeze lock at end of Epoch 0 (Stage 1 Warmup -> Stage 2 Recycled)
        if (epoch == 1 && cfg_.flags.use_fmr_2stage && !fmr_.is_locked()) {
            fmr_.lock_stage2();
            fmr_.print_status();
            if (fmr_.frozen_prefix_end() >= 0) {
                populate_irm_cache(dataset_inputs);
            } else {
                record_micro_step(0, false, nullptr);
            }
        }

        bool use_irm_this_epoch = (fmr_.is_locked() && fmr_.frozen_prefix_end() >= 0 && irm_.mode() != IRMMode::DISABLED);

        for (uint32_t step = 0; step < cfg_.train.steps_per_epoch; ++step) {
            ++opt_step;
            auto t0 = std::chrono::high_resolution_clock::now();

            float loss_accum = 0.0f;
            std::vector<float> host_losses(T);

            // Prefetch first micro-step sample if using IRM Ring Buffer
            uint32_t cur_slot = 0;
            uint64_t cur_wait_val = 0;
            if (use_irm_this_epoch && irm_.mode() == IRMMode::RING_BUFFER_STREAM) {
                cur_wait_val = irm_.async_prefetch_sample(sample_cursor % num_samples, cur_slot);
            }

            // K consecutive micro-steps (CB_MicroStep) with zero optimizer overhead
            for (uint32_t micro = 0; micro < K; ++micro) {
                uint32_t s_idx = (sample_cursor + micro) % num_samples;
                act_arena_.upload(target_ids_, dataset_targets[s_idx].data(), T * sizeof(uint32_t));

                if (use_irm_this_epoch) {
                    uint32_t next_slot = 0;
                    uint64_t next_wait_val = 0;
                    // Overlap Transfer Queue prefetch of next micro-step with current Compute Queue execution!
                    if (micro + 1u < K && irm_.mode() == IRMMode::RING_BUFFER_STREAM) {
                        next_wait_val = irm_.async_prefetch_sample((sample_cursor + micro + 1u) % num_samples, next_slot);
                    }
                    IRMSlotSlices slot = irm_.get_read_slot(s_idx, cur_slot);
                    record_micro_step(fmr_.first_active_layer(), true, &slot);
                    sched_.submit_micro_step(
                        irm_.mode() == IRMMode::RING_BUFFER_STREAM ? irm_.timeline_semaphore() : VK_NULL_HANDLE,
                        cur_wait_val, true);
                    cur_slot = next_slot;
                    cur_wait_val = next_wait_val;
                } else {
                    act_arena_.upload(input_ids_, dataset_inputs[s_idx].data(), T * sizeof(uint32_t));
                    // Pre-recorded CB_MicroStep executed directly without re-recording!
                    sched_.submit_micro_step(VK_NULL_HANDLE, 0, true);
                }

                act_arena_.download(host_losses.data(), losses_, T * sizeof(float));
                float mean_l = 0.0f;
                for (float v : host_losses) mean_l += v;
                loss_accum += mean_l / static_cast<float>(T);
            }
            sample_cursor += K;

            // Stage 1 Warmup: observe layer gradient norms before optimizer zeroes them
            if (epoch == 0 && cfg_.flags.use_fmr_2stage && !fmr_.is_locked()) {
                measure_layer_grad_norms_for_fmr();
            }

            // Submit CB_OptimizerStep (2-pass deterministic Reduce + Zero-sync NaN skip + Fused AdamW + Grad Zero)
            record_optimizer_step(opt_step);
            sched_.submit_optimizer_step(true);

            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            float norm_pair[2] = { 0.0f, 0.0f };
            uint32_t nan_f = 0;
            act_arena_.download(norm_pair, global_norm_out_, sizeof(norm_pair));
            act_arena_.download(&nan_f, nan_flag_, sizeof(nan_f));

            StepMetrics sm{};
            sm.epoch = epoch + 1;
            sm.step = opt_step;
            sm.loss = loss_accum / static_cast<float>(K);
            sm.global_grad_norm = norm_pair[0];
            sm.skipped_nan = (nan_f != 0u);
            sm.step_ms = ms;
            sm.tokens_per_sec = (static_cast<double>(T * K) / (ms * 1e-3));
            sm.arena_used_bytes = total_arena_bytes();
            sm.vram_usage_bytes = ctx_.query_vram_usage_bytes();
            history.push_back(sm);

            if (cfg_.flags.debug_dump_layer_stats && step == 0) {
                auto st = dump_buffer_stats(x_final_norm_, T * cfg_.model.hidden_size);
                std::cout << "  [DebugStats E" << sm.epoch << "] x_final_norm: mean=" << st.mean
                          << " max=" << st.max_abs << " norm=" << st.l2_norm << " nans=" << st.nan_count << "\n";
            }
        }
    }

    return history;
}

bool SHFTEngine::run_verification_and_dump(const SHFTConfig& cfg, const std::string& dump_dir, uint32_t num_opt_steps) {
    fs::create_directories(dump_dir);
    store_host_verify_weights_ = true;

    // Init with host weight snapshot and non-zero LoRA B so ALL forward & backward LoRA paths are exercised on step 1!
    if (!init(cfg, /*init_b_nonzero=*/true)) return false;

    const auto& m = cfg_.model;
    const uint32_t T = total_tokens_;
    const uint32_t K = std::max(1u, cfg_.train.grad_accum_steps);

    // Deterministic synthetic token dataset
    std::mt19937 rng(cfg_.train.seed + 777u);
    std::uniform_int_distribution<uint32_t> tok_dist(0, m.vocab_size - 1u);
    uint32_t total_micros = num_opt_steps * K;
    std::vector<std::vector<uint32_t>> inputs(total_micros, std::vector<uint32_t>(T));
    std::vector<std::vector<uint32_t>> targets(total_micros, std::vector<uint32_t>(T));
    for (uint32_t i = 0; i < total_micros; ++i) {
        for (uint32_t t = 0; t < T; ++t) {
            inputs[i][t] = tok_dist(rng);
            targets[i][t] = tok_dist(rng);
        }
    }

    // Write meta.json
    {
        std::ofstream jf(dump_dir + "/meta.json");
        jf << "{\n"
           << "  \"num_layers\": " << m.num_layers << ",\n"
           << "  \"hidden_size\": " << m.hidden_size << ",\n"
           << "  \"intermediate_size\": " << m.intermediate_size << ",\n"
           << "  \"num_heads\": " << m.num_heads << ",\n"
           << "  \"num_kv_heads\": " << m.num_kv_heads << ",\n"
           << "  \"head_dim\": " << m.head_dim << ",\n"
           << "  \"vocab_size\": " << m.vocab_size << ",\n"
           << "  \"seq_len\": " << m.seq_len << ",\n"
           << "  \"batch_size\": " << m.batch_size << ",\n"
           << "  \"rms_norm_eps\": " << std::setprecision(9) << m.rms_norm_eps << ",\n"
           << "  \"rope_theta\": " << m.rope_theta << ",\n"
           << "  \"lora_rank\": " << cfg_.train.lora_r_max << ",\n"
           << "  \"lora_alpha\": " << cfg_.train.lora_alpha << ",\n"
           << "  \"grad_accum_steps\": " << K << ",\n"
           << "  \"num_opt_steps\": " << num_opt_steps << ",\n"
           << "  \"lr\": " << cfg_.train.lr << ",\n"
           << "  \"beta1\": " << cfg_.train.beta1 << ",\n"
           << "  \"beta2\": " << cfg_.train.beta2 << ",\n"
           << "  \"eps\": " << cfg_.train.eps << ",\n"
           << "  \"weight_decay\": " << cfg_.train.weight_decay << ",\n"
           << "  \"max_grad_norm\": " << cfg_.train.max_grad_norm << "\n"
           << "}\n";
    }

    // Dump initial weights & tokens
    write_bin(dump_dir + "/embed.bin", host_embed_f32_.data(), host_embed_f32_.size() * 4);
    write_bin(dump_dir + "/final_norm.bin", host_final_norm_f32_.data(), host_final_norm_f32_.size() * 4);
    write_bin(dump_dir + "/lm_head.bin", host_lm_head_f32_.data(), host_lm_head_f32_.size() * 4);

    for (uint32_t l = 0; l < m.num_layers; ++l) {
        std::string p = dump_dir + "/l" + std::to_string(l) + "_";
        const auto& hl = host_layers_[l];
        write_bin(p + "norm1.bin", hl.norm1.data(), hl.norm1.size() * 4);
        write_bin(p + "wq.bin", hl.wq.data(), hl.wq.size() * 4);
        write_bin(p + "wk.bin", hl.wk.data(), hl.wk.size() * 4);
        write_bin(p + "wv.bin", hl.wv.data(), hl.wv.size() * 4);
        write_bin(p + "wo.bin", hl.wo.data(), hl.wo.size() * 4);
        write_bin(p + "norm2.bin", hl.norm2.data(), hl.norm2.size() * 4);
        write_bin(p + "wgate.bin", hl.wgate.data(), hl.wgate.size() * 4);
        write_bin(p + "wup.bin", hl.wup.data(), hl.wup.size() * 4);
        write_bin(p + "wdown.bin", hl.wdown.data(), hl.wdown.size() * 4);
        write_bin(p + "aq.bin", hl.aq.data(), hl.aq.size() * 4);
        write_bin(p + "bq.bin", hl.bq.data(), hl.bq.size() * 4);
        write_bin(p + "av.bin", hl.av.data(), hl.av.size() * 4);
        write_bin(p + "bv.bin", hl.bv.data(), hl.bv.size() * 4);
        write_bin(p + "ao.bin", hl.ao.data(), hl.ao.size() * 4);
        write_bin(p + "bo.bin", hl.bo.data(), hl.bo.size() * 4);
        write_bin(p + "ag.bin", hl.ag.data(), hl.ag.size() * 4);
        write_bin(p + "bg.bin", hl.bg.data(), hl.bg.size() * 4);
        write_bin(p + "au.bin", hl.au.data(), hl.au.size() * 4);
        write_bin(p + "bu.bin", hl.bu.data(), hl.bu.size() * 4);
        write_bin(p + "ad.bin", hl.ad.data(), hl.ad.size() * 4);
        write_bin(p + "bd.bin", hl.bd.data(), hl.bd.size() * 4);
    }

    for (uint32_t i = 0; i < total_micros; ++i) {
        write_bin(dump_dir + "/in_" + std::to_string(i) + ".bin", inputs[i].data(), T * 4);
        write_bin(dump_dir + "/tgt_" + std::to_string(i) + ".bin", targets[i].data(), T * 4);
    }

    // Run GPU steps and record losses, step-1 gradients, and final updated LoRA params
    record_micro_step(0, false, nullptr);
    std::vector<float> step_losses;
    std::vector<float> step_gnorms;

    for (uint32_t s = 0; s < num_opt_steps; ++s) {
        float l_sum = 0.0f;
        std::vector<float> hl(T);
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t idx = s * K + k;
            act_arena_.upload(input_ids_, inputs[idx].data(), T * 4);
            act_arena_.upload(target_ids_, targets[idx].data(), T * 4);
            sched_.submit_micro_step(VK_NULL_HANDLE, 0, true);

            if (s == 0 && k == 0) {
                // Dump step-0 logits for exact forward comparison
                std::vector<float> lg(T * m.vocab_size);
                act_arena_.download(lg.data(), logits_, lg.size() * 4);
                write_bin(dump_dir + "/gpu_logits_0.bin", lg.data(), lg.size() * 4);
            }

            act_arena_.download(hl.data(), losses_, T * 4);
            float ml = 0.0f;
            for (float v : hl) ml += v;
            l_sum += ml / static_cast<float>(T);
        }
        step_losses.push_back(l_sum / static_cast<float>(K));

        if (s == 0) {
            // Dump accumulated step-0 gradients of layer 0 before AdamW zeroes them
            auto dump_slice = [&](const BufferSlice& sl, const std::string& fn) {
                std::vector<float> buf(sl.size / 4);
                lora_arena_.download(buf.data(), sl, sl.size);
                write_bin(dump_dir + "/" + fn, buf.data(), sl.size);
            };
            dump_slice(layers_[0].lora_q.dA, "gpu_l0_dq_A.bin");
            dump_slice(layers_[0].lora_q.dB, "gpu_l0_dq_B.bin");
            dump_slice(layers_[0].lora_down.dA, "gpu_l0_ddown_A.bin");
            dump_slice(layers_[0].lora_down.dB, "gpu_l0_ddown_B.bin");
        }

        record_optimizer_step(s + 1);
        sched_.submit_optimizer_step(true);

        float np[2] = {};
        act_arena_.download(np, global_norm_out_, sizeof(np));
        step_gnorms.push_back(np[0]);
    }

    // Dump final updated LoRA parameters for layer 0 and last layer
    auto dump_final_layer = [&](uint32_t l) {
        auto ds = [&](const BufferSlice& sl, const std::string& fn) {
            std::vector<float> buf(sl.size / 4);
            lora_arena_.download(buf.data(), sl, sl.size);
            write_bin(dump_dir + "/gpu_final_l" + std::to_string(l) + "_" + fn, buf.data(), sl.size);
        };
        ds(layers_[l].lora_q.A, "aq.bin"); ds(layers_[l].lora_q.B, "bq.bin");
        ds(layers_[l].lora_o.A, "ao.bin"); ds(layers_[l].lora_o.B, "bo.bin");
        ds(layers_[l].lora_down.A, "ad.bin"); ds(layers_[l].lora_down.B, "bd.bin");
    };
    dump_final_layer(0);
    if (m.num_layers > 1) dump_final_layer(m.num_layers - 1);

    write_bin(dump_dir + "/gpu_losses.bin", step_losses.data(), step_losses.size() * 4);
    write_bin(dump_dir + "/gpu_gnorms.bin", step_gnorms.data(), step_gnorms.size() * 4);

    std::cout << "[Verify] Dumped GPU state to " << dump_dir << "\n";
    for (size_t i = 0; i < step_losses.size(); ++i) {
        std::cout << "  Step " << (i + 1) << ": loss=" << step_losses[i]
                  << " global_grad_norm=" << step_gnorms[i] << "\n";
    }
    return true;
}

bool SHFTEngine::run_real_model_mlp_verify(const VulkanContext& ctx,
                                           const std::string& shader_dir,
                                           const std::string& safetensors_path,
                                           const std::string& dump_dir,
                                           WeightDType test_dtype,
                                           CoopMatrixMode coop_mode) {
    SafetensorsLoader st;
    if (!st.open(safetensors_path)) return false;

    std::string pfx;
    auto lids = st.discover_layers(pfx);
    if (lids.empty()) return false;
    uint32_t l0 = lids[0];
    std::string gate_name = pfx + std::to_string(l0) + ".mlp.gate_proj.weight";
    std::string up_name   = pfx + std::to_string(l0) + ".mlp.up_proj.weight";
    std::string down_name = pfx + std::to_string(l0) + ".mlp.down_proj.weight";

    const auto* eg = st.find(gate_name);
    const auto* eu = st.find(up_name);
    const auto* ed = st.find(down_name);
    if (!eg || !eu || !ed) return false;

    const uint32_t I = static_cast<uint32_t>(eg->shape[0]); // 9216
    const uint32_t C = static_cast<uint32_t>(eg->shape[1]); // 2560
    const uint32_t T = 64u;
    const uint32_t R = 16u;
    const float lora_alpha = 16.0f;

    std::cout << "=== Real Model Layer " << l0 << " MLP Direct Test (" << gate_name << ") ===\n";
    std::cout << "  Real dimensions: T=" << T << ", C=" << C << ", I=" << I << ", rank=" << R << "\n";

    PipelineManager pipes;
    pipes.init(ctx, shader_dir);
    pipes.create_pipeline("gemm", "dequant_gemm.comp.spv", sizeof(PushConstGemm), {}, false);
    bool use_coop = false;
    if (coop_mode != CoopMatrixMode::OFF && ctx.caps().coop_matrix.supported) {
        const auto& cm = ctx.caps().coop_matrix;
        pipes.create_pipeline("gemm_coop", "dequant_gemm_coop.comp.spv", sizeof(PushConstGemm),
                              { {0, cm.M}, {1, cm.N}, {2, cm.K} }, true);
        use_coop = true;
    }
    pipes.create_pipeline("swiglu", "swiglu.comp.spv", sizeof(PushConstSwiGLU), {}, false);
    pipes.create_pipeline("lora_fwd", "lora_fwd.comp.spv", sizeof(PushConstLoRAFwd), {}, true);
    pipes.create_pipeline("lora_bwd", "lora_bwd.comp.spv", sizeof(PushConstLoRABwd), { {0, 1u} }, true);
    pipes.create_pipeline("aux_ops", "aux_ops.comp.spv", sizeof(PushConstAux), {}, true);

    ComputeScheduler sched;
    sched.init(ctx, 4);

    // Load real BF16 weights from Safetensors
    std::vector<float> wg_f32, wu_f32, wd_f32;
    st.read_as_fp32(gate_name, wg_f32);
    st.read_as_fp32(up_name, wu_f32);
    st.read_as_fp32(down_name, wd_f32);

    auto pack_w = [&](const std::vector<float>& f32, uint32_t rows, uint32_t cols) {
        return convert_f32_weights(f32, rows, cols, test_dtype);
    };
    auto wg_raw = pack_w(wg_f32, I, C);
    auto wu_raw = pack_w(wu_f32, I, C);
    auto wd_raw = pack_w(wd_f32, C, I);

    // If Q4_0 or Q4_K, also test GGUF v3 write + direct read round-trip!
    if (test_dtype == WeightDType::Q4_0 || test_dtype == WeightDType::Q4_K) {
        fs::create_directories(dump_dir);
        std::string gguf_path = dump_dir + "/real_layer0_" + (test_dtype == WeightDType::Q4_0 ? "q4_0.gguf" : "q4_k.gguf");
        GGUFType gt = (test_dtype == WeightDType::Q4_0) ? GGUFType::Q4_0 : GGUFType::Q4_K;
        GGUFLoader::write_gguf_v3(gguf_path, {
            { "blk.0.ffn_gate.weight", {C, I}, gt, wg_raw.data(), wg_raw.size() },
            { "blk.0.ffn_up.weight",   {C, I}, gt, wu_raw.data(), wu_raw.size() },
            { "blk.0.ffn_down.weight", {I, C}, gt, wd_raw.data(), wd_raw.size() },
        });
        GGUFLoader gl;
        if (!gl.open(gguf_path)) return false;
        gl.read_raw("blk.0.ffn_gate.weight", wg_raw.data(), wg_raw.size());
        gl.read_raw("blk.0.ffn_up.weight",   wu_raw.data(), wu_raw.size());
        gl.read_raw("blk.0.ffn_down.weight", wd_raw.data(), wd_raw.size());
        std::cout << "  [GGUF] Verified v3 export + direct read (" << gguf_path
                  << ", total=" << ((wg_raw.size() + wu_raw.size() + wd_raw.size()) / (1024.0 * 1024.0)) << " MiB)\n";
    }

    uint64_t arena_cap = wg_raw.size() + wu_raw.size() + wd_raw.size() + (128ULL << 20);
    StaticArena arena;
    if (!arena.init(ctx, arena_cap, ArenaKind::DEVICE_UMA_OR_LOCAL, false)) return false;

    auto s_wg = arena.alloc(wg_raw.size()); arena.upload(s_wg, wg_raw.data(), wg_raw.size());
    auto s_wu = arena.alloc(wu_raw.size()); arena.upload(s_wu, wu_raw.data(), wu_raw.size());
    auto s_wd = arena.alloc(wd_raw.size()); arena.upload(s_wd, wd_raw.data(), wd_raw.size());

    std::mt19937 rng(12345u);
    auto x_host   = make_random_matrix(rng, T, C, 0.2f);
    auto tgt_host = make_random_matrix(rng, T, C, 0.2f);
    auto ad_host  = make_random_matrix(rng, R, I, 0.02f);
    auto bd_host  = make_random_matrix(rng, C, R, 0.02f);

    auto s_x      = arena.alloc(T * C * 4ULL); arena.upload(s_x, x_host.data(), x_host.size() * 4);
    auto s_tgt    = arena.alloc(T * C * 4ULL); arena.upload(s_tgt, tgt_host.data(), tgt_host.size() * 4);
    auto s_gate   = arena.alloc(T * I * 4ULL);
    auto s_up     = arena.alloc(T * I * 4ULL);
    auto s_swiglu = arena.alloc(T * I * 4ULL);
    auto s_out    = arena.alloc(T * C * 4ULL);
    auto s_dout   = arena.alloc(T * C * 4ULL);
    auto s_dswi   = arena.alloc(T * I * 4ULL);
    auto s_dgate  = arena.alloc(T * I * 4ULL);
    auto s_dup    = arena.alloc(T * I * 4ULL);
    auto s_dx     = arena.alloc(T * C * 4ULL);
    auto s_loss   = arena.alloc(4ULL);

    auto s_ad  = arena.alloc(R * I * 4ULL); arena.upload(s_ad, ad_host.data(), ad_host.size() * 4);
    auto s_bd  = arena.alloc(C * R * 4ULL); arena.upload(s_bd, bd_host.data(), bd_host.size() * 4);
    auto s_dad = arena.alloc(R * I * 4ULL); arena.zero_slice(s_dad);
    auto s_dbd = arena.alloc(C * R * 4ULL); arena.zero_slice(s_dbd);
    auto s_hd  = arena.alloc(T * R * 4ULL);
    auto s_dhd = arena.alloc(T * R * 4ULL);

    auto run_gemm = [&](VkCommandBuffer cb, uint64_t a, uint64_t b, uint64_t c, uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
        PushConstGemm pc{};
        pc.a_ptr = a; pc.b_ptr = b; pc.c_ptr = c;
        pc.M = M; pc.N = N; pc.K = K;
        pc.dtype = static_cast<uint32_t>(test_dtype);
        pc.flags = flags;
        pc.alpha = 1.0f;
        if (use_coop) {
            const auto& p = pipes.get("gemm_coop");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(N, 128u), div_ceil(M, 128u), 1);
        } else {
            const auto& p = pipes.get("gemm");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(N, 64u), div_ceil(M, 64u), 1);
        }
    };

    double gpu_ms = sched.measure_gpu_ms([&](VkCommandBuffer cb) {
        // Forward: gate, up, SwiGLU, down + LoRA_down
        run_gemm(cb, s_x.addr, s_wg.addr, s_gate.addr, T, I, C, 0u);
        run_gemm(cb, s_x.addr, s_wu.addr, s_up.addr,   T, I, C, 0u);
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstSwiGLU pc{ s_gate.addr, s_up.addr, s_swiglu.addr, 0, 0, 0, T, I, 0u, 0u };
            const auto& p = pipes.get("swiglu");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(T * I, 256u), 1, 1);
        }
        ComputeScheduler::barrier_compute(cb);

        run_gemm(cb, s_swiglu.addr, s_wd.addr, s_out.addr, T, C, I, 0u);
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstLoRAFwd pc{ s_swiglu.addr, s_ad.addr, s_bd.addr, s_hd.addr, s_out.addr, 0, T, I, C, R, lora_alpha / R, 0u };
            const auto& p = pipes.get("lora_fwd");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, R, T, 1);
            ComputeScheduler::barrier_compute(cb);
            pc.stage = 1u;
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(C, 256u), T, 1);
        }
        ComputeScheduler::barrier_compute(cb);

        // MSE Loss Fwd + Bwd
        {
            PushConstAux pc{};
            pc.p0 = s_out.addr; pc.p1 = s_tgt.addr; pc.p2 = s_dout.addr; pc.p3 = s_loss.addr;
            pc.u0 = T * C; pc.u1 = 1u; pc.op = 11u;
            const auto& p = pipes.get("aux_ops");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, 1, 1, 1);
        }
        ComputeScheduler::barrier_compute(cb);

        // Backward: down + LoRA_down -> SwiGLU bwd -> gate/up bwd
        run_gemm(cb, s_dout.addr, s_wd.addr, s_dswi.addr, T, I, C, 2u);
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstLoRABwd pc{ s_swiglu.addr, s_hd.addr, s_ad.addr, s_bd.addr, s_dout.addr, s_dhd.addr,
                                 s_dswi.addr, s_dad.addr, s_dbd.addr, 0, T, I, C, R, lora_alpha / R, 0u };
            const auto& p = pipes.get("lora_bwd");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, R, T, 1);
            ComputeScheduler::barrier_compute(cb);
            pc.stage = 1u;
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(I, 256u), T, 1);
            pc.stage = 2u;
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(C, 256u), 1, 1);
            pc.stage = 3u;
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(I, 256u), 1, 1);
        }
        ComputeScheduler::barrier_compute(cb);

        {
            PushConstSwiGLU pc{ s_gate.addr, s_up.addr, s_dswi.addr, s_dgate.addr, s_dup.addr, 0, T, I, 1u, 0u };
            const auto& p = pipes.get("swiglu");
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, div_ceil(T * I, 256u), 1, 1);
        }
        ComputeScheduler::barrier_compute(cb);

        run_gemm(cb, s_dgate.addr, s_wg.addr, s_dx.addr, T, C, I, 2u);
        ComputeScheduler::barrier_compute(cb);
        run_gemm(cb, s_dup.addr,   s_wu.addr, s_dx.addr, T, C, I, 3u);
        ComputeScheduler::barrier_compute(cb);
    });

    float loss_val = 0.0f;
    arena.download(&loss_val, s_loss, 4);
    double flops = 2.0 * T * C * I * 6.0; // 3 GEMMs fwd + 3 GEMMs bwd
    double tflops = (flops / (gpu_ms * 1e-3)) / 1e12;

    std::cout << "  GPU Fwd+Bwd Time: " << gpu_ms << " ms (" << tflops << " TFLOPS), MSE Loss = " << loss_val
              << ", CoopMatrix=" << (use_coop ? "ON" : "OFF") << "\n";

    if (!dump_dir.empty() && test_dtype == WeightDType::BF16) {
        fs::create_directories(dump_dir);
        std::vector<float> out_h(T * C), dx_h(T * C), dad_h(R * I), dbd_h(C * R);
        arena.download(out_h.data(), s_out, out_h.size() * 4);
        arena.download(dx_h.data(), s_dx, dx_h.size() * 4);
        arena.download(dad_h.data(), s_dad, dad_h.size() * 4);
        arena.download(dbd_h.data(), s_dbd, dbd_h.size() * 4);

        write_bin(dump_dir + "/real_x.bin", x_host.data(), x_host.size() * 4);
        write_bin(dump_dir + "/real_tgt.bin", tgt_host.data(), tgt_host.size() * 4);
        write_bin(dump_dir + "/real_ad.bin", ad_host.data(), ad_host.size() * 4);
        write_bin(dump_dir + "/real_bd.bin", bd_host.data(), bd_host.size() * 4);
        write_bin(dump_dir + "/real_gpu_out.bin", out_h.data(), out_h.size() * 4);
        write_bin(dump_dir + "/real_gpu_dx.bin", dx_h.data(), dx_h.size() * 4);
        write_bin(dump_dir + "/real_gpu_dad.bin", dad_h.data(), dad_h.size() * 4);
        write_bin(dump_dir + "/real_gpu_dbd.bin", dbd_h.data(), dbd_h.size() * 4);
        write_bin(dump_dir + "/real_gpu_loss.bin", &loss_val, 4);
    }

    return true;
}

} // namespace shft
