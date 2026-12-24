#pragma once

#include "core/config.hpp"
#include <cstdint>
#include <vector>

namespace shft {

enum class LayerFreezeState : uint32_t {
    ACTIVE = 0,         // r_l = r_max
    PARTIAL_FROZEN = 1, // r_l = r_low
    FROZEN = 2,         // r_l = 0
};

struct LayerRoutingInfo {
    uint32_t layer_idx = 0;
    float importance_alpha = 0.0f;
    LayerFreezeState state = LayerFreezeState::ACTIVE;
    uint32_t active_rank = 16;
    bool in_frozen_prefix = false; // 0 <= l <= L_c (completely skipped in Stage 2)
    bool compute_weight_grad = true;
};

// Freeze Management Router (FMR):
// - 2-Stage Freeze (single lock point after warmup, zero re-recording / zero loss spikes)
// - Upper guard (max 40-50% continuous prefix freeze)
// - Unified Adaptive-Rank LoRA (r_max / r_low / 0)
// - Fixed-capacity Top-k alignment (64 / 128 multiple)
class FreezeManagementRouter {
public:
    void init(const SHFTConfig& cfg);

    // Stage 1: accumulate per-layer gradient norm importance alpha_l
    void observe_layer_grad_norm(uint32_t layer_idx, float grad_norm);

    // End of Stage 1: lock L_c and per-layer ranks once for Stage 2
    void lock_stage2();

    bool is_locked() const { return locked_; }
    int32_t frozen_prefix_end() const { return lc_; } // -1 means no prefix frozen; otherwise 0..lc_ frozen
    uint32_t first_active_layer() const { return lc_ < 0 ? 0u : static_cast<uint32_t>(lc_ + 1); }

    const LayerRoutingInfo& layer(uint32_t l) const { return layers_[l]; }
    const std::vector<LayerRoutingInfo>& layers() const { return layers_; }

    // Align Top-k capacity to multiple of 64 (or 128) <= total_tokens
    static uint32_t align_topk_capacity(uint32_t requested, uint32_t total_tokens, uint32_t bucket = 64);

    void print_status() const;

private:
    SHFTConfig cfg_{};
    std::vector<LayerRoutingInfo> layers_;
    std::vector<uint32_t> obs_counts_;
    bool locked_ = false;
    int32_t lc_ = -1;
};

} // namespace shft
