#pragma once

#include "core/arena.hpp"
#include "core/config.hpp"
#include "core/vk_context.hpp"
#include <cstdint>
#include <vector>

namespace shft {

enum class IRMMode {
    DISABLED,
    VRAM_RESIDENT,      // All quantized y_{L_c} entries fit directly in VRAM Static Arena
    RING_BUFFER_STREAM, // Full dataset in Pinned Host RAM + 2~3 slot VRAM ring buffer with Transfer Queue Timeline prefetch
};

struct IRMSlotSlices {
    BufferSlice q_data; // int8 [T_padded, C]
    BufferSlice scales; // fp32 [T_padded, C/group_size]
};

// Integrated Recycling Manager (IRM):
// - Fixed-length ring buffer prefetch (no LRU complexity)
// - 64/128 multiple token bucketing
// - EMA + 1.1x margin INT8 group quantization
// - VK_SHARING_MODE_CONCURRENT (eliminates Queue Family Ownership Transfer bugs)
// - Timeline Semaphore compute/transfer overlap
class IntegratedRecyclingManager {
public:
    IntegratedRecyclingManager() = default;
    ~IntegratedRecyclingManager();

    bool init(const VulkanContext& ctx, const SHFTConfig& cfg, uint32_t num_samples, bool force_ring_mode = false);
    void destroy();

    IRMMode mode() const { return mode_; }
    uint32_t padded_tokens() const { return padded_tokens_; }
    uint32_t group_size() const { return group_size_; }
    uint32_t num_groups() const { return num_groups_; }
    uint32_t num_samples() const { return num_samples_; }
    uint32_t ring_slots() const { return ring_slots_; }

    // EMA buffer for channel max tracking during quantization
    BufferSlice ema_max_buf() const { return ema_max_; }

    // Staging slot on GPU for quantizing a newly computed y_{L_c} before storing to IRM
    IRMSlotSlices staging_quant_slot() const;

    // Store sample `sample_idx` from staging slot (or directly if VRAM_RESIDENT)
    IRMSlotSlices get_write_target_for_sample(uint32_t sample_idx) const;
    void commit_sample_from_staging(uint32_t sample_idx);

    // Async Transfer Queue prefetch of `sample_idx` into ring slot `slot_idx = sample_idx % ring_slots`
    // Returns timeline value that Compute Queue must wait on before reading the slot.
    uint64_t async_prefetch_sample(uint32_t sample_idx, uint32_t& out_slot_idx);

    // Get GPU BDA slices to read sample (after waiting on timeline semaphore if RING_BUFFER_STREAM)
    IRMSlotSlices get_read_slot(uint32_t sample_idx, uint32_t slot_idx) const;

    VkSemaphore timeline_semaphore() const { return timeline_sem_; }
    uint64_t current_timeline_value() const { return timeline_val_; }

    void wait_transfer_idle() const;

private:
    const VulkanContext* ctx_ = nullptr;
    IRMMode mode_ = IRMMode::DISABLED;

    uint32_t num_samples_ = 0;
    uint32_t padded_tokens_ = 0;
    uint32_t hidden_size_ = 0;
    uint32_t group_size_ = 64;
    uint32_t num_groups_ = 0;
    uint32_t ring_slots_ = 3;

    uint64_t q_bytes_per_sample_ = 0;
    uint64_t sc_bytes_per_sample_ = 0;

    StaticArena vram_arena_;        // Concurrent (Compute + Transfer) VRAM buffer
    StaticArena host_pinned_arena_; // Pinned Host RAM backing store (used in RING_BUFFER_STREAM)

    BufferSlice ema_max_;
    std::vector<IRMSlotSlices> vram_slots_;
    std::vector<IRMSlotSlices> host_slots_;

    VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
    uint64_t timeline_val_ = 0;
    std::vector<VkCommandBuffer> transfer_cbs_;
};

} // namespace shft
