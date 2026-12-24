#include "engine/irm.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>

namespace shft {

IntegratedRecyclingManager::~IntegratedRecyclingManager() {
    destroy();
}

bool IntegratedRecyclingManager::init(const VulkanContext& ctx, const SHFTConfig& cfg, uint32_t num_samples, bool force_ring_mode) {
    destroy();
    ctx_ = &ctx;
    num_samples_ = num_samples;
    hidden_size_ = cfg.model.hidden_size;
    group_size_  = (cfg.train.irm_group_size == 128u) ? 128u : 64u;
    ring_slots_  = std::max(2u, cfg.train.irm_ring_slots);

    // 64/128 multiple bucketing for T
    uint32_t raw_T = cfg.model.batch_size * cfg.model.seq_len;
    padded_tokens_ = ((raw_T + 63u) / 64u) * 64u;
    num_groups_ = (hidden_size_ + group_size_ - 1u) / group_size_;

    q_bytes_per_sample_  = static_cast<uint64_t>(padded_tokens_) * hidden_size_; // INT8
    sc_bytes_per_sample_ = static_cast<uint64_t>(padded_tokens_) * num_groups_ * sizeof(float);
    uint64_t bytes_per_sample = ((q_bytes_per_sample_ + 255ULL) & ~255ULL) + ((sc_bytes_per_sample_ + 255ULL) & ~255ULL);
    uint64_t total_dataset_bytes = bytes_per_sample * num_samples_;

    uint64_t vram_budget = ctx.query_vram_budget_bytes();
    bool fits_in_vram = (total_dataset_bytes < vram_budget / 4ULL);

    if (force_ring_mode || !fits_in_vram) {
        mode_ = IRMMode::RING_BUFFER_STREAM;
    } else {
        mode_ = IRMMode::VRAM_RESIDENT;
    }

    uint64_t ema_bytes = ((num_groups_ * sizeof(float)) + 255ULL) & ~255ULL;

    if (mode_ == IRMMode::VRAM_RESIDENT) {
        uint64_t cap = ema_bytes + total_dataset_bytes + 4096ULL;
        if (!vram_arena_.init(ctx, cap, ArenaKind::DEVICE_UMA_OR_LOCAL, true)) return false;
        ema_max_ = vram_arena_.alloc(num_groups_ * sizeof(float));
        vram_arena_.zero_slice(ema_max_);

        vram_slots_.resize(num_samples_);
        for (uint32_t s = 0; s < num_samples_; ++s) {
            vram_slots_[s].q_data = vram_arena_.alloc(q_bytes_per_sample_);
            vram_slots_[s].scales = vram_arena_.alloc(sc_bytes_per_sample_);
        }
    } else {
        // Ring Buffer Prefetch Mode:
        // - Pinned Host RAM holds all num_samples entries
        // - VRAM holds `ring_slots_` slots with VK_SHARING_MODE_CONCURRENT (Compute + Transfer)
        uint64_t host_cap = total_dataset_bytes + 4096ULL;
        uint64_t vram_cap = ema_bytes + bytes_per_sample * (ring_slots_ + 1u) + 4096ULL; // +1 for quantize staging

        if (!host_pinned_arena_.init(ctx, host_cap, ArenaKind::PINNED_HOST_RAM, true)) return false;
        if (!vram_arena_.init(ctx, vram_cap, ArenaKind::DEVICE_UMA_OR_LOCAL, true)) return false;

        ema_max_ = vram_arena_.alloc(num_groups_ * sizeof(float));
        vram_arena_.zero_slice(ema_max_);

        vram_slots_.resize(ring_slots_ + 1u);
        for (uint32_t i = 0; i < ring_slots_ + 1u; ++i) {
            vram_slots_[i].q_data = vram_arena_.alloc(q_bytes_per_sample_);
            vram_slots_[i].scales = vram_arena_.alloc(sc_bytes_per_sample_);
        }

        host_slots_.resize(num_samples_);
        for (uint32_t s = 0; s < num_samples_; ++s) {
            host_slots_[s].q_data = host_pinned_arena_.alloc(q_bytes_per_sample_);
            host_slots_[s].scales = host_pinned_arena_.alloc(sc_bytes_per_sample_);
        }

        // Create Timeline Semaphore for Compute/Transfer overlap
        VkSemaphoreTypeCreateInfo type_ci{};
        type_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        type_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type_ci.initialValue = 0;

        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &type_ci;
        if (vkCreateSemaphore(ctx.device(), &sci, nullptr, &timeline_sem_) != VK_SUCCESS) {
            return false;
        }
        timeline_val_ = 0;

        transfer_cbs_.resize(ring_slots_);
        for (uint32_t i = 0; i < ring_slots_; ++i) {
            transfer_cbs_[i] = ctx.alloc_cmd_buffer(ctx.transfer_cmd_pool());
        }
    }

    std::cout << "[IRM] Initialized mode="
              << (mode_ == IRMMode::VRAM_RESIDENT ? "VRAM_RESIDENT" : "RING_BUFFER_STREAM (PinnedHost + AsyncTransfer)")
              << ", samples=" << num_samples_
              << ", T_pad=" << padded_tokens_
              << ", group=" << group_size_
              << ", bytes/sample=" << bytes_per_sample << "\n";
    return true;
}

void IntegratedRecyclingManager::destroy() {
    if (ctx_ && ctx_->device() != VK_NULL_HANDLE) {
        if (timeline_sem_ != VK_NULL_HANDLE) {
            wait_transfer_idle();
            vkDestroySemaphore(ctx_->device(), timeline_sem_, nullptr);
            timeline_sem_ = VK_NULL_HANDLE;
        }
        for (auto cb : transfer_cbs_) {
            ctx_->free_cmd_buffer(ctx_->transfer_cmd_pool(), cb);
        }
        transfer_cbs_.clear();
    }
    vram_slots_.clear();
    host_slots_.clear();
    vram_arena_.destroy();
    host_pinned_arena_.destroy();
    mode_ = IRMMode::DISABLED;
}

IRMSlotSlices IntegratedRecyclingManager::staging_quant_slot() const {
    return vram_slots_.back();
}

IRMSlotSlices IntegratedRecyclingManager::get_write_target_for_sample(uint32_t sample_idx) const {
    if (mode_ == IRMMode::VRAM_RESIDENT) {
        return vram_slots_[sample_idx % num_samples_];
    }
    return staging_quant_slot();
}

void IntegratedRecyclingManager::commit_sample_from_staging(uint32_t sample_idx) {
    if (mode_ != IRMMode::RING_BUFFER_STREAM) return;
    // Copy quantized y_{L_c} from GPU staging slot to Pinned Host RAM backing store
    const auto& src = staging_quant_slot();
    const auto& dst = host_slots_[sample_idx % num_samples_];
    if (src.q_data.host_ptr && dst.q_data.host_ptr) {
        std::memcpy(dst.q_data.host_ptr, src.q_data.host_ptr, q_bytes_per_sample_);
        std::memcpy(dst.scales.host_ptr, src.scales.host_ptr, sc_bytes_per_sample_);
    } else {
        vram_arena_.download(dst.q_data.host_ptr, src.q_data, q_bytes_per_sample_);
        vram_arena_.download(dst.scales.host_ptr, src.scales, sc_bytes_per_sample_);
    }
}

uint64_t IntegratedRecyclingManager::async_prefetch_sample(uint32_t sample_idx, uint32_t& out_slot_idx) {
    if (mode_ != IRMMode::RING_BUFFER_STREAM) {
        out_slot_idx = sample_idx % num_samples_;
        return 0;
    }

    uint32_t slot = sample_idx % ring_slots_;
    out_slot_idx = slot;

    const auto& src = host_slots_[sample_idx % num_samples_];
    const auto& dst = vram_slots_[slot];
    VkCommandBuffer cb = transfer_cbs_[slot];

    // If this slot was used `ring_slots_` ago, wait for its prior transfer to complete before re-recording
    if (timeline_val_ >= ring_slots_) {
        uint64_t wait_val = timeline_val_ - ring_slots_ + 1;
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline_sem_;
        wi.pValues = &wait_val;
        vkWaitSemaphores(ctx_->device(), &wi, UINT64_MAX);
    }

    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);

    VkBufferCopy c0{ src.q_data.offset, dst.q_data.offset, q_bytes_per_sample_ };
    vkCmdCopyBuffer(cb, src.q_data.buffer, dst.q_data.buffer, 1, &c0);
    VkBufferCopy c1{ src.scales.offset, dst.scales.offset, sc_bytes_per_sample_ };
    vkCmdCopyBuffer(cb, src.scales.buffer, dst.scales.buffer, 1, &c1);

    vkEndCommandBuffer(cb);

    uint64_t signal_val = ++timeline_val_;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cb;

    VkSemaphoreSubmitInfo ssi{};
    ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    ssi.semaphore = timeline_sem_;
    ssi.value = signal_val;
    ssi.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;

    VkSubmitInfo2 si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &ssi;

    if (vkQueueSubmit2(ctx_->transfer_queue(), 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
        throw std::runtime_error("IRM async transfer vkQueueSubmit2 failed");
    }

    return signal_val;
}

IRMSlotSlices IntegratedRecyclingManager::get_read_slot(uint32_t sample_idx, uint32_t slot_idx) const {
    if (mode_ == IRMMode::VRAM_RESIDENT) {
        return vram_slots_[sample_idx % num_samples_];
    }
    return vram_slots_[slot_idx % ring_slots_];
}

void IntegratedRecyclingManager::wait_transfer_idle() const {
    if (timeline_sem_ != VK_NULL_HANDLE && timeline_val_ > 0) {
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline_sem_;
        wi.pValues = &timeline_val_;
        vkWaitSemaphores(ctx_->device(), &wi, UINT64_MAX);
    }
}

} // namespace shft
