#include "engine/fmr.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace shft {

void FreezeManagementRouter::init(const SHFTConfig& cfg) {
    cfg_ = cfg;
    locked_ = false;
    lc_ = -1;
    uint32_t N = cfg.model.num_layers;
    layers_.resize(N);
    obs_counts_.assign(N, 0);
    for (uint32_t l = 0; l < N; ++l) {
        layers_[l].layer_idx = l;
        layers_[l].importance_alpha = 0.0f;
        layers_[l].state = LayerFreezeState::ACTIVE;
        layers_[l].active_rank = cfg.train.lora_r_max;
        layers_[l].in_frozen_prefix = false;
        layers_[l].compute_weight_grad = true;
    }
}

void FreezeManagementRouter::observe_layer_grad_norm(uint32_t layer_idx, float grad_norm) {
    if (locked_ || layer_idx >= layers_.size()) return;
    if (std::isnan(grad_norm) || std::isinf(grad_norm)) return;
    // Running average / EMA of layer importance alpha_l
    uint32_t c = ++obs_counts_[layer_idx];
    float w = 1.0f / static_cast<float>(c);
    layers_[layer_idx].importance_alpha = (1.0f - w) * layers_[layer_idx].importance_alpha + w * grad_norm;
}

void FreezeManagementRouter::lock_stage2() {
    if (locked_) return;
    locked_ = true;

    uint32_t N = static_cast<uint32_t>(layers_.size());
    if (!cfg_.flags.use_fmr_2stage || N <= 1) {
        lc_ = -1;
        return;
    }

    // Determine thresholds tau_low and tau_high (auto-calibrate from warmup distribution if <= 0)
    float tau_low  = cfg_.train.fmr_tau_low;
    float tau_high = cfg_.train.fmr_tau_high;

    if (tau_low <= 0.0f || tau_high <= 0.0f) {
        std::vector<float> alphas;
        alphas.reserve(N);
        for (const auto& lr : layers_) alphas.push_back(lr.importance_alpha);
        std::sort(alphas.begin(), alphas.end());

        // Bottom ~35% -> frozen candidate, middle ~30% -> partial frozen (r_low), top -> full active (r_max)
        size_t idx_low  = std::min(alphas.size() - 1, static_cast<size_t>(N * 0.35f));
        size_t idx_high = std::min(alphas.size() - 1, static_cast<size_t>(N * 0.65f));
        if (tau_low <= 0.0f)  tau_low  = alphas[idx_low] * 1.0001f;
        if (tau_high <= 0.0f) tau_high = std::max(tau_low, alphas[idx_high]);
    }

    // Assign 3-tier adaptive ranks: r_max, r_low, 0
    for (uint32_t l = 0; l < N; ++l) {
        float a = layers_[l].importance_alpha;
        if (a < tau_low) {
            layers_[l].state = LayerFreezeState::FROZEN;
            layers_[l].active_rank = 0;
            layers_[l].compute_weight_grad = false;
        } else if (a <= tau_high) {
            layers_[l].state = LayerFreezeState::PARTIAL_FROZEN;
            layers_[l].active_rank = std::min(cfg_.train.lora_r_low, cfg_.train.lora_r_max);
            layers_[l].compute_weight_grad = (layers_[l].active_rank > 0);
        } else {
            layers_[l].state = LayerFreezeState::ACTIVE;
            layers_[l].active_rank = cfg_.train.lora_r_max;
            layers_[l].compute_weight_grad = true;
        }
    }

    // Determine continuous frozen prefix 0..L_c with upper guard (max 40~50% of total layers)
    uint32_t max_prefix_layers = static_cast<uint32_t>(std::floor(N * cfg_.train.fmr_max_freeze_ratio));
    if (max_prefix_layers >= N) max_prefix_layers = N - 1;

    int32_t prefix = -1;
    if (cfg_.train.fmr_target_prefix_layers > 0) {
        uint32_t k = std::min(cfg_.train.fmr_target_prefix_layers, max_prefix_layers);
        if (k > 0) prefix = static_cast<int32_t>(k - 1u);
    } else {
        // Dynamic prefix selection: pick the largest prefix 0..l within max_prefix_layers
        // where mean importance of the prefix stays below tau_high and at least 50% of prefix layers are FROZEN.
        uint32_t frozen_in_pfx = 0;
        float alpha_sum = 0.0f;
        for (uint32_t l = 0; l < max_prefix_layers; ++l) {
            alpha_sum += layers_[l].importance_alpha;
            if (layers_[l].state == LayerFreezeState::FROZEN) ++frozen_in_pfx;
            float mean_a = alpha_sum / static_cast<float>(l + 1u);
            if (frozen_in_pfx * 2u >= (l + 1u) && mean_a <= tau_high) {
                prefix = static_cast<int32_t>(l);
            }
        }
    }

    lc_ = prefix;
    for (uint32_t l = 0; l < N; ++l) {
        layers_[l].in_frozen_prefix = (static_cast<int32_t>(l) <= lc_);
        if (layers_[l].in_frozen_prefix) {
            layers_[l].state = LayerFreezeState::FROZEN;
            layers_[l].active_rank = 0;
            layers_[l].compute_weight_grad = false;
        }
    }

    // Re-calibrate Adaptive-Rank tiers across remaining post-prefix layers (l > L_c)
    // so top layers stay ACTIVE (r_max), mid layers PARTIAL (r_low), and at most a minority mid-frozen
    uint32_t start = first_active_layer();
    if (start > 0 && start < N) {
        std::vector<float> rem;
        for (uint32_t l = start; l < N; ++l) rem.push_back(layers_[l].importance_alpha);
        std::sort(rem.begin(), rem.end());
        float t_mid = rem[rem.size() / 2];
        for (uint32_t l = start; l < N; ++l) {
            if (layers_[l].importance_alpha >= t_mid || l == N - 1) {
                layers_[l].state = LayerFreezeState::ACTIVE;
                layers_[l].active_rank = cfg_.train.lora_r_max;
                layers_[l].compute_weight_grad = true;
            } else {
                layers_[l].state = LayerFreezeState::PARTIAL_FROZEN;
                layers_[l].active_rank = std::min(cfg_.train.lora_r_low, cfg_.train.lora_r_max);
                layers_[l].compute_weight_grad = (layers_[l].active_rank > 0);
            }
        }
    }
}

uint32_t FreezeManagementRouter::align_topk_capacity(uint32_t requested, uint32_t total_tokens, uint32_t bucket) {
    if (total_tokens <= bucket) return total_tokens;
    uint32_t aligned = ((requested + bucket - 1u) / bucket) * bucket;
    if (aligned < bucket) aligned = bucket;
    if (aligned > total_tokens) aligned = (total_tokens / bucket) * bucket;
    return aligned;
}

void FreezeManagementRouter::print_status() const {
    std::cout << "=== FMR 2-Stage Freeze Status ===\n";
    std::cout << "  Locked: " << (locked_ ? "YES" : "NO")
              << ", Frozen Prefix L_c: " << lc_
              << " (skipped layers: " << first_active_layer() << "/" << layers_.size() << ")\n";
    for (const auto& l : layers_) {
        const char* st = (l.state == LayerFreezeState::ACTIVE) ? "ACTIVE"
                       : (l.state == LayerFreezeState::PARTIAL_FROZEN) ? "PARTIAL"
                       : "FROZEN";
        std::cout << "    Layer " << l.layer_idx << ": alpha=" << l.importance_alpha
                  << " state=" << st << " rank=" << l.active_rank
                  << (l.in_frozen_prefix ? " [PREFIX-SKIPPED]" : "") << "\n";
    }
}

} // namespace shft
