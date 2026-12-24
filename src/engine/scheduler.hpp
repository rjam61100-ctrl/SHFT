#pragma once

#include "core/vk_context.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace shft {

// Vulkan 1.3 Sync2 Compute Scheduler:
// - 2-stream Pre-recorded Command Buffers:
//     1) CB_MicroStep (chunked automatically by TDR calibration; supports K consecutive submits without CPU overhead)
//     2) CB_OptimizerStep (2-pass deterministic Global Norm Reduction + Fused AdamW + Grad Zero)
// - GPU Timestamp2 automatic TDR split calibration (keeps each Queue Submit within 200~300ms)
// - Timeline Semaphore integration for IRM Compute/Transfer overlap
class ComputeScheduler {
public:
    ComputeScheduler() = default;
    ~ComputeScheduler();

    bool init(const VulkanContext& ctx, uint32_t max_chunks = 64);
    void destroy();

    // Insert a Sync2 compute-to-compute memory barrier
    static void barrier_compute(VkCommandBuffer cb);

    // Measure GPU duration (in ms) of a recorded command block using vkCmdWriteTimestamp2
    double measure_gpu_ms(const std::function<void(VkCommandBuffer)>& record_fn);

    // Calibrate max layers per Queue Submit so each submit stays within tdr_target_ms (200~300ms)
    uint32_t calibrate_tdr_split(double single_layer_ms, uint32_t total_layers, double tdr_target_ms = 250.0);

    // Record multi-chunk CB_MicroStep (for pre-recorded execution across K accumulation steps)
    void record_micro_step_chunks(uint32_t num_chunks, const std::function<void(uint32_t chunk_idx, VkCommandBuffer)>& record_chunk);

    // Record CB_OptimizerStep
    void record_optimizer_step(const std::function<void(VkCommandBuffer)>& record_fn);

    // Submit pre-recorded CB_MicroStep chunks (optionally waiting on IRM Timeline Semaphore before chunk 0)
    void submit_micro_step(VkSemaphore wait_timeline = VK_NULL_HANDLE, uint64_t wait_value = 0, bool wait_host = true);

    // Submit pre-recorded CB_OptimizerStep
    void submit_optimizer_step(bool wait_host = true);

    // One-shot immediate compute execution
    void run_immediate(const std::function<void(VkCommandBuffer)>& record_fn);

    uint32_t layers_per_submit() const { return layers_per_submit_; }
    double last_measured_layer_ms() const { return last_layer_ms_; }

private:
    const VulkanContext* ctx_ = nullptr;
    VkQueryPool ts_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    std::vector<VkCommandBuffer> micro_cbs_;
    uint32_t active_micro_chunks_ = 0;
    VkCommandBuffer opt_cb_ = VK_NULL_HANDLE;
    VkCommandBuffer oneshot_cb_ = VK_NULL_HANDLE;

    uint32_t layers_per_submit_ = 64;
    double last_layer_ms_ = 0.0;
};

} // namespace shft
