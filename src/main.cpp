#include "engine/shft_engine.hpp"
#include "engine/qwen35_engine.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace shft;

namespace {

void print_usage() {
    std::cout << "SHFT v2.0 (SparseHybrid Fine Tuning - Vulkan 1.3 BDA Engine)\n"
              << "Usage: shft <mode> [options]\n"
              << "Modes:\n"
              << "  probe            Query Vulkan 1.3 / AMD UMA / Cooperative Matrix capabilities\n"
              << "  verify           Run Milestone 1 exact numerical verification & dump for PyTorch\n"
              << "  real-mlp         Run real BF16/Q4_0/Q4_K MLP Fwd+Bwd directly on Model/*.safetensors\n"
              << "  bench            Run full Milestone 1-5 benchmark suite (Dense vs Q4 vs 2-Stage Freeze + IRM + Top-k)\n"
              << "  qwen35-parity    Verify 32-layer Qwen3.5-4B-Base Vulkan forward pass vs HuggingFace Transformers\n"
              << "  qwen35-train     Production SHFT v2.0 distillation fine-tuning on Qwen3.5-4B-Base\n"
              << "Options:\n"
              << "  --model <path>   Path to .safetensors file/dir or .gguf file\n"
              << "  --dump <dir>     Dump directory for PyTorch verification\n"
              << "  --dtype <type>   fp32 | fp16 | bf16 | q4_0 | q4_k\n"
              << "  --coop <mode>    off | auto | on\n"
              << "  --layers <N>     Number of transformer layers\n"
              << "  --hidden <C>     Hidden size\n"
              << "  --inter <I>      Intermediate size\n"
              << "  --seq <S>        Sequence length (multiple of 64)\n"
              << "  --steps <N>      Steps per epoch\n"
              << "  --epochs <E>     Number of epochs\n"
              << "  --validate       Enable Vulkan validation layers\n";
}

WeightDType parse_dtype(const std::string& s) {
    if (s == "fp32") return WeightDType::FP32;
    if (s == "fp16") return WeightDType::FP16;
    if (s == "bf16") return WeightDType::BF16;
    if (s == "q4_0") return WeightDType::Q4_0;
    if (s == "q4_k") return WeightDType::Q4_K;
    return WeightDType::BF16;
}

CoopMatrixMode parse_coop(const std::string& s) {
    if (s == "off") return CoopMatrixMode::OFF;
    if (s == "on")  return CoopMatrixMode::ON;
    return CoopMatrixMode::AUTO;
}

void generate_dataset(uint32_t num_samples, uint32_t T, uint32_t vocab, uint32_t seed,
                      std::vector<std::vector<uint32_t>>& inputs,
                      std::vector<std::vector<uint32_t>>& targets) {
    // Structured repeating token patterns so loss genuinely converges cleanly!
    std::mt19937 rng(seed);
    inputs.assign(num_samples, std::vector<uint32_t>(T));
    targets.assign(num_samples, std::vector<uint32_t>(T));
    for (uint32_t s = 0; s < num_samples; ++s) {
        uint32_t base = (s * 17u) % (vocab / 2u);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t tok = (base + (t % 32u) * 3u) % vocab;
            uint32_t nxt = (base + ((t + 1u) % 32u) * 3u) % vocab;
            inputs[s][t] = tok;
            targets[s][t] = nxt;
        }
    }
}

void print_epoch_summary(const std::string& label, const std::vector<StepMetrics>& hist) {
    std::cout << "\n--- " << label << " ---\n";
    for (uint32_t e = 1; e <= 3; ++e) {
        double ms_sum = 0.0, tps_sum = 0.0;
        float first_l = 0.0f, last_l = 0.0f;
        int cnt = 0;
        uint64_t arena_b = 0, vram_b = 0;
        for (const auto& s : hist) {
            if (s.epoch == e) {
                if (cnt == 0) first_l = s.loss;
                last_l = s.loss;
                ms_sum += s.step_ms;
                tps_sum += s.tokens_per_sec;
                arena_b = s.arena_used_bytes;
                vram_b = s.vram_usage_bytes;
                ++cnt;
            }
        }
        if (cnt > 0) {
            std::cout << std::fixed << std::setprecision(3)
                      << "  Epoch " << e << ": avg_step=" << (ms_sum / cnt) << " ms"
                      << ", throughput=" << std::setprecision(1) << (tps_sum / cnt) << " tok/s"
                      << ", loss=" << std::setprecision(4) << first_l << " -> " << last_l
                      << ", arena=" << std::setprecision(1) << (arena_b / (1024.0 * 1024.0)) << " MiB"
                      << ", vram=" << (vram_b / (1024.0 * 1024.0)) << " MiB\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    // Ensure real-time unbuffered output when piped to FT Studio / log viewers
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;

    if (argc < 2) {
        print_usage();
        return 0;
    }

    std::string mode = argv[1];
    SHFTConfig cfg{};
    std::string dump_dir = "verify_dump";
    bool cli_layers = false, cli_hidden = false, cli_inter = false, cli_seq = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--model")    cfg.train.model_path = next_val();
        else if (a == "--dump") dump_dir = next_val();
        else if (a == "--dtype") cfg.flags.base_weight_dtype = parse_dtype(next_val());
        else if (a == "--coop")  cfg.flags.use_coop_matrix = parse_coop(next_val());
        else if (a == "--layers") { cfg.model.num_layers = std::stoul(next_val()); cli_layers = true; }
        else if (a == "--hidden") { cfg.model.hidden_size = std::stoul(next_val()); cli_hidden = true; }
        else if (a == "--inter")  { cfg.model.intermediate_size = std::stoul(next_val()); cli_inter = true; }
        else if (a == "--seq")    { cfg.model.seq_len = std::stoul(next_val()); cli_seq = true; }
        else if (a == "--steps")  cfg.train.steps_per_epoch = std::stoul(next_val());
        else if (a == "--epochs") cfg.train.num_epochs = std::stoul(next_val());
        else if (a == "--validate") cfg.flags.enable_validation = true;
    }

    try {
        if (mode == "probe") {
            VulkanContext ctx;
            if (!ctx.init(cfg.flags.enable_validation)) return 1;
            ctx.print_summary();
            return 0;
        }

        if (mode == "verify") {
            // Milestone 1 exact numerical verification against PyTorch
            if (!cli_layers) cfg.model.num_layers = 2;
            if (!cli_hidden) cfg.model.hidden_size = 128;
            if (!cli_inter)  cfg.model.intermediate_size = 256;
            cfg.model.num_heads = 4;
            cfg.model.num_kv_heads = 2;
            cfg.model.head_dim = cfg.model.hidden_size / cfg.model.num_heads;
            cfg.model.vocab_size = 128;
            if (!cli_seq) cfg.model.seq_len = 64;
            cfg.model.batch_size = 1;
            cfg.train.lora_r_max = 8;
            cfg.train.lora_alpha = 16.0f;
            cfg.train.grad_accum_steps = 2;
            cfg.train.lr = 2e-3f;
            cfg.train.max_grad_norm = 1.0f;
            cfg.flags.use_coop_matrix = CoopMatrixMode::OFF; // Strict FP32 accumulation baseline for 1e-4 parity
            cfg.flags.use_fmr_2stage = false;
            cfg.flags.use_token_sparse_topk = false;

            SHFTEngine eng;
            if (!eng.run_verification_and_dump(cfg, dump_dir, 3)) return 1;
            return 0;
        }

        if (mode == "real-mlp") {
            VulkanContext ctx;
            if (!ctx.init(cfg.flags.enable_validation)) return 1;
            ctx.print_summary();
            std::string mp = cfg.train.model_path.empty()
                ? "Model/model.safetensors-00001-of-00002.safetensors" : cfg.train.model_path;
            std::string sdir = cfg.train.shader_dir.empty() ? std::string(SHFT_SHADER_DIR) : cfg.train.shader_dir;

            std::cout << "\n[1/4] Real BF16 (Subgroup+ShMem FP32 Acc):\n";
            SHFTEngine::run_real_model_mlp_verify(ctx, sdir, mp, dump_dir, WeightDType::BF16, CoopMatrixMode::OFF);

            std::cout << "\n[2/4] Real BF16 (VK_KHR_cooperative_matrix FP16->FP32 Acc):\n";
            SHFTEngine::run_real_model_mlp_verify(ctx, sdir, mp, "", WeightDType::BF16, CoopMatrixMode::ON);

            std::cout << "\n[3/4] Real GGUF Q4_0 Fused Dequant-GEMM (Direct GGUF v3 Round-trip):\n";
            SHFTEngine::run_real_model_mlp_verify(ctx, sdir, mp, dump_dir, WeightDType::Q4_0, CoopMatrixMode::AUTO);

            std::cout << "\n[4/4] Real GGUF Q4_K Fused Dequant-GEMM (Direct GGUF v3 Round-trip):\n";
            SHFTEngine::run_real_model_mlp_verify(ctx, sdir, mp, dump_dir, WeightDType::Q4_K, CoopMatrixMode::AUTO);
            return 0;
        }

        if (mode == "bench") {
            // Real-scale benchmark using actual Model/model.safetensors-* BF16 weights!
            if (cfg.train.model_path.empty()) {
                cfg.train.model_path = "Model/model.safetensors-00001-of-00002.safetensors";
            }
            if (!cli_layers) cfg.model.num_layers = 8; // 8 real layers from Model/
            if (!cli_hidden) cfg.model.hidden_size = 2560;
            if (!cli_inter)  cfg.model.intermediate_size = 9216;
            cfg.model.num_heads = 20;
            cfg.model.num_kv_heads = 4;
            cfg.model.head_dim = 128; // 20 * 128 = 2560
            cfg.model.vocab_size = 1024; // Slice first 1024 vocab rows for fast LM head benchmarking
            if (!cli_seq) cfg.model.seq_len = 128;
            cfg.model.batch_size = 1;
            cfg.train.lora_r_max = 16;
            cfg.train.lora_r_low = 4;
            cfg.train.lora_alpha = 32.0f;
            cfg.train.grad_accum_steps = 2;
            cfg.train.num_epochs = 3;
            if (cfg.train.steps_per_epoch == 8) cfg.train.steps_per_epoch = 4;
            cfg.train.lr = 1e-3f;
            cfg.train.topk_capacity = 64; // 50% fixed-cap Top-k (64 of 128 tokens)

            std::vector<std::vector<uint32_t>> ds_in, ds_tgt;
            generate_dataset(16, cfg.model.seq_len * cfg.model.batch_size, cfg.model.vocab_size, 42, ds_in, ds_tgt);

            // Config A: Milestone 1 Dense BF16 Baseline (No Freeze, No Sparse, No IRM)
            {
                SHFTConfig c = cfg;
                c.flags.base_weight_dtype = WeightDType::BF16;
                c.flags.use_coop_matrix = CoopMatrixMode::OFF; // Fastest 64x64 register-blocked FP32 Acc path
                c.flags.use_fmr_2stage = false;
                c.flags.use_token_sparse_topk = false;
                c.flags.use_irm_ring_cache = false;
                c.flags.use_fused_unpack = false;
                SHFTEngine eng;
                if (!eng.init(c)) return 1;
                auto h = eng.run_training(ds_in, ds_tgt);
                print_epoch_summary("M1: Dense BF16 LoRA Baseline (Real Model Weights 2560x9216)", h);
            }

            // Config B: Full SHFT v2.0 (BF16 + 2-Stage Freeze 50% Prefix + Adaptive-Rank LoRA + IRM Ring Prefetch + Fused Unpack + Fixed-Cap Top-k)
            {
                SHFTConfig c = cfg;
                c.flags.base_weight_dtype = WeightDType::BF16;
                c.flags.use_coop_matrix = CoopMatrixMode::OFF;
                c.flags.use_fmr_2stage = true;
                c.train.fmr_target_prefix_layers = c.model.num_layers / 2u; // 50% upper-guard prefix freeze (L_c = 3)
                c.flags.use_token_sparse_topk = true;
                c.flags.use_irm_ring_cache = true;
                c.flags.use_fused_unpack = true;
                SHFTEngine eng;
                if (!eng.init(c)) return 1;
                auto h = eng.run_training(ds_in, ds_tgt);
                print_epoch_summary("M4: Full SHFT v2.0 (BF16 + 2-Stage Freeze 50% + IRM Ring + Fused Unpack + Top-k 64/128)", h);
            }

            // Config C: Full SHFT v2.0 + GGUF Q4_0 Fused Dequant-GEMM + 8-bit AdamW State
            {
                SHFTConfig c = cfg;
                c.flags.base_weight_dtype = WeightDType::Q4_0;
                c.flags.use_coop_matrix = CoopMatrixMode::OFF;
                c.flags.use_fmr_2stage = true;
                c.train.fmr_target_prefix_layers = c.model.num_layers / 2u; // 50% upper-guard prefix freeze (L_c = 3)
                c.flags.use_token_sparse_topk = true;
                c.flags.use_irm_ring_cache = true;
                c.flags.use_fused_unpack = true;
                c.flags.use_8bit_adamw_state = true;
                SHFTEngine eng;
                if (!eng.init(c)) return 1;
                auto h = eng.run_training(ds_in, ds_tgt);
                print_epoch_summary("M5: Full SHFT v2.0 + GGUF Q4_0 + 8-bit AdamW State (Interleaved 68B/grp)", h);
            }

            return 0;
        }

        if (mode == "qwen35-parity" || mode == "qwen35-train" || mode == "qwen35-profile") {
            Qwen35TrainOptions qopt{};
            qopt.model_dir = cfg.train.model_path;
            qopt.data_dir = "data_qwen35";
            qopt.out_dir = "outputs_qwen35";
            qopt.seq_len = cli_seq ? cfg.model.seq_len : 512u;
            qopt.enable_validation = cfg.flags.enable_validation;

            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                auto nv = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
                if (a == "--data") qopt.data_dir = nv();
                else if (a == "--out") qopt.out_dir = nv();
                else if (a == "--batch") qopt.batch_size = std::stoul(nv());
                else if (a == "--train-samples") qopt.max_train_samples = std::stoul(nv());
                else if (a == "--val-samples") qopt.max_val_samples = std::stoul(nv());
                else if (a == "--epochs") qopt.num_epochs = std::stoul(nv());
                else if (a == "--accum") qopt.grad_accum_steps = std::stoul(nv());
                else if (a == "--lr") qopt.lr = std::stof(nv());
                else if (a == "--prefix-freeze") qopt.fmr_prefix_layers = std::stoul(nv());
                else if (a == "--topk") qopt.topk_capacity = std::stoul(nv());
                else if (a == "--no-freeze") qopt.use_fmr_2stage = false;
                else if (a == "--no-topk") qopt.use_token_sparse_topk = false;
            }

            if (qopt.model_dir.empty()) {
                const char* up = std::getenv("USERPROFILE");
                std::string home = up ? std::string(up) : std::string("C:/Users/harut");
                qopt.model_dir = home + "/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/1001bb4d826a52d1f399e183466143f4da7b741b";
            }

            Qwen35SHFTEngine qeng;
            if (mode == "qwen35-profile") {
                if (!qeng.init(qopt)) return 1;
                qeng.profile_breakdown();
                return 0;
            } else if (mode == "qwen35-parity") {
                qopt.seq_len = 64;
                if (!qeng.init(qopt)) return 1;
                // Load first 32 tokens from val_in.bin
                std::vector<uint32_t> toks(32, 0);
                std::ifstream tf(qopt.data_dir + "/val_in.bin", std::ios::binary);
                if (tf) tf.read(reinterpret_cast<char*>(toks.data()), 32 * 4);
                else for (uint32_t k = 0; k < 32; ++k) toks[k] = 1000u + k;
                if (!qeng.dump_forward_parity(toks, dump_dir)) return 1;
                return 0;
            } else {
                if (!qeng.init(qopt)) return 1;
                if (!qeng.run_production_training()) return 1;
                return 0;
            }
        }

        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[SHFT FATAL] " << e.what() << "\n";
        return 1;
    }
}
