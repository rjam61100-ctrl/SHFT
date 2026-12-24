#include "engine/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace shft {

ComputeScheduler::~ComputeScheduler() {
    destroy();
}

bool ComputeScheduler::init(const VulkanContext& ctx, uint32_t max_chunks) {
    destroy();
    ctx_ = &ctx;

    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 4;
    if (vkCreateQueryPool(ctx.device(), &qci, nullptr, &ts_pool_) != VK_SUCCESS) {
        return false;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx.device(), &fci, nullptr, &fence_) != VK_SUCCESS) {
        return false;
    }

    micro_cbs_.resize(max_chunks);
    for (uint32_t i = 0; i < max_chunks; ++i) {
        micro_cbs_[i] = ctx.alloc_cmd_buffer(ctx.compute_cmd_pool());
    }
    opt_cb_ = ctx.alloc_cmd_buffer(ctx.compute_cmd_pool());
    oneshot_cb_ = ctx.alloc_cmd_buffer(ctx.compute_cmd_pool());
    return true;
}

void ComputeScheduler::destroy() {
    if (!ctx_ || ctx_->device() == VK_NULL_HANDLE) return;
    vkDeviceWaitIdle(ctx_->device());
    if (ts_pool_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(ctx_->device(), ts_pool_, nullptr);
        ts_pool_ = VK_NULL_HANDLE;
    }
    if (fence_ != VK_NULL_HANDLE) {
        vkDestroyFence(ctx_->device(), fence_, nullptr);
        fence_ = VK_NULL_HANDLE;
    }
    for (auto cb : micro_cbs_) ctx_->free_cmd_buffer(ctx_->compute_cmd_pool(), cb);
    micro_cbs_.clear();
    if (opt_cb_ != VK_NULL_HANDLE) { ctx_->free_cmd_buffer(ctx_->compute_cmd_pool(), opt_cb_); opt_cb_ = VK_NULL_HANDLE; }
    if (oneshot_cb_ != VK_NULL_HANDLE) { ctx_->free_cmd_buffer(ctx_->compute_cmd_pool(), oneshot_cb_); oneshot_cb_ = VK_NULL_HANDLE; }
}

void ComputeScheduler::barrier_compute(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &dep);
}

double ComputeScheduler::measure_gpu_ms(const std::function<void(VkCommandBuffer)>& record_fn) {
    vkResetCommandBuffer(oneshot_cb_, 0);
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(oneshot_cb_, &bi);

    vkCmdResetQueryPool(oneshot_cb_, ts_pool_, 0, 2);
    vkCmdWriteTimestamp2(oneshot_cb_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ts_pool_, 0);
    record_fn(oneshot_cb_);
    vkCmdWriteTimestamp2(oneshot_cb_, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, ts_pool_, 1);

    vkEndCommandBuffer(oneshot_cb_);

    vkResetFences(ctx_->device(), 1, &fence_);
    VkCommandBufferSubmitInfo cbsi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cbsi.commandBuffer = oneshot_cb_;
    VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    if (vkQueueSubmit2(ctx_->compute_queue(), 1, &si, fence_) != VK_SUCCESS) {
        throw std::runtime_error("measure_gpu_ms submit failed");
    }
    vkWaitForFences(ctx_->device(), 1, &fence_, VK_TRUE, UINT64_MAX);

    uint64_t ts[2] = { 0, 0 };
    vkGetQueryPoolResults(ctx_->device(), ts_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    double ns = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->caps().timestamp_period_ns);
    return ns * 1e-6; // milliseconds
}

uint32_t ComputeScheduler::calibrate_tdr_split(double single_layer_ms, uint32_t total_layers, double tdr_target_ms) {
    last_layer_ms_ = single_layer_ms;
    if (single_layer_ms <= 1e-4) {
        layers_per_submit_ = total_layers;
    } else {
        uint32_t n = static_cast<uint32_t>(std::floor(tdr_target_ms / single_layer_ms));
        layers_per_submit_ = std::clamp(n, 1u, std::max(1u, total_layers));
    }
    std::cout << "[Scheduler] TDR Calibration: 1-layer GPU time = " << single_layer_ms
              << " ms -> layers_per_submit = " << layers_per_submit_
              << " (target <= " << tdr_target_ms << " ms/submit)\n";
    return layers_per_submit_;
}

void ComputeScheduler::record_micro_step_chunks(uint32_t num_chunks, const std::function<void(uint32_t, VkCommandBuffer)>& record_chunk) {
    if (num_chunks > micro_cbs_.size()) {
        throw std::runtime_error("Requested micro-step chunks exceed pool size");
    }
    active_micro_chunks_ = num_chunks;
    for (uint32_t c = 0; c < num_chunks; ++c) {
        vkResetCommandBuffer(micro_cbs_[c], 0);
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        // Pre-recorded CBs are submitted K times without re-recording!
        bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
        vkBeginCommandBuffer(micro_cbs_[c], &bi);
        record_chunk(c, micro_cbs_[c]);
        vkEndCommandBuffer(micro_cbs_[c]);
    }
}

void ComputeScheduler::record_optimizer_step(const std::function<void(VkCommandBuffer)>& record_fn) {
    vkResetCommandBuffer(opt_cb_, 0);
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    vkBeginCommandBuffer(opt_cb_, &bi);
    record_fn(opt_cb_);
    vkEndCommandBuffer(opt_cb_);
}

void ComputeScheduler::submit_micro_step(VkSemaphore wait_timeline, uint64_t wait_value, bool wait_host) {
    for (uint32_t c = 0; c < active_micro_chunks_; ++c) {
        bool is_first = (c == 0);
        bool is_last  = (c + 1 == active_micro_chunks_);

        VkCommandBufferSubmitInfo cbsi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cbsi.commandBuffer = micro_cbs_[c];

        VkSemaphoreSubmitInfo wait_si{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
        wait_si.semaphore = wait_timeline;
        wait_si.value = wait_value;
        wait_si.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbsi;
        if (is_first && wait_timeline != VK_NULL_HANDLE && wait_value > 0) {
            si.waitSemaphoreInfoCount = 1;
            si.pWaitSemaphoreInfos = &wait_si;
        }

        // Split submits prevent OS TDR timeout; wait between chunks if multiple chunks
        bool sync_this = (active_micro_chunks_ > 1) || (is_last && wait_host);
        if (sync_this) vkResetFences(ctx_->device(), 1, &fence_);

        VkResult r = vkQueueSubmit2(ctx_->compute_queue(), 1, &si, sync_this ? fence_ : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            throw std::runtime_error("submit_micro_step vkQueueSubmit2 failed");
        }
        if (sync_this) {
            vkWaitForFences(ctx_->device(), 1, &fence_, VK_TRUE, UINT64_MAX);
        }
    }
}

void ComputeScheduler::submit_optimizer_step(bool wait_host) {
    VkCommandBufferSubmitInfo cbsi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cbsi.commandBuffer = opt_cb_;
    VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;

    if (wait_host) vkResetFences(ctx_->device(), 1, &fence_);
    VkResult r = vkQueueSubmit2(ctx_->compute_queue(), 1, &si, wait_host ? fence_ : VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        throw std::runtime_error("submit_optimizer_step vkQueueSubmit2 failed");
    }
    if (wait_host) {
        vkWaitForFences(ctx_->device(), 1, &fence_, VK_TRUE, UINT64_MAX);
    }
}

void ComputeScheduler::run_immediate(const std::function<void(VkCommandBuffer)>& record_fn) {
    vkResetCommandBuffer(oneshot_cb_, 0);
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(oneshot_cb_, &bi);
    record_fn(oneshot_cb_);
    vkEndCommandBuffer(oneshot_cb_);

    vkResetFences(ctx_->device(), 1, &fence_);
    VkCommandBufferSubmitInfo cbsi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cbsi.commandBuffer = oneshot_cb_;
    VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    if (vkQueueSubmit2(ctx_->compute_queue(), 1, &si, fence_) != VK_SUCCESS) {
        throw std::runtime_error("run_immediate vkQueueSubmit2 failed");
    }
    vkWaitForFences(ctx_->device(), 1, &fence_, VK_TRUE, UINT64_MAX);
}

} // namespace shft
