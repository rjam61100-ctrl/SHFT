#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <string>
#include <vector>

namespace shft {

struct CoopMatrixInfo {
    bool supported = false;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    VkComponentTypeKHR a_type = VK_COMPONENT_TYPE_FLOAT16_KHR;
    VkComponentTypeKHR b_type = VK_COMPONENT_TYPE_FLOAT16_KHR;
    VkComponentTypeKHR c_type = VK_COMPONENT_TYPE_FLOAT32_KHR;
    VkComponentTypeKHR result_type = VK_COMPONENT_TYPE_FLOAT32_KHR;
};

struct DeviceCapabilities {
    std::string device_name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t api_version = 0;
    bool is_uma = false;
    uint64_t device_local_heap_bytes = 0;
    uint64_t host_visible_device_local_bytes = 0;
    uint64_t host_heap_bytes = 0;

    uint32_t max_push_constants_size = 128;
    float timestamp_period_ns = 1.0f;

    bool has_subgroup_size_control = false;
    uint32_t default_subgroup_size = 32;
    uint32_t min_subgroup_size = 32;
    uint32_t max_subgroup_size = 32;
    uint32_t chosen_subgroup_size = 32;

    bool has_shader_fp16 = false;
    bool has_shader_bf16 = false;
    bool has_8bit_storage = false;
    bool has_16bit_storage = false;
    bool has_memory_budget = false;

    CoopMatrixInfo coop_matrix;
};

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    bool init(bool enable_validation = false);
    void shutdown();

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return phys_device_; }
    VkDevice device() const { return device_; }

    uint32_t compute_queue_family() const { return compute_qf_; }
    uint32_t transfer_queue_family() const { return transfer_qf_; }
    bool has_dedicated_transfer_queue() const { return transfer_qf_ != compute_qf_; }

    VkQueue compute_queue() const { return compute_queue_; }
    VkQueue transfer_queue() const { return transfer_queue_; }

    const DeviceCapabilities& caps() const { return caps_; }
    const VkPhysicalDeviceMemoryProperties& mem_props() const { return mem_props_; }

    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0) const;
    VkDeviceAddress get_buffer_address(VkBuffer buffer) const;

    // Query current VRAM usage via VK_EXT_memory_budget (returns 0 if unavailable)
    uint64_t query_vram_usage_bytes() const;
    uint64_t query_vram_budget_bytes() const;

    // Synchronous helper for one-shot commands
    VkCommandPool compute_cmd_pool() const { return compute_cmd_pool_; }
    VkCommandPool transfer_cmd_pool() const { return transfer_cmd_pool_; }

    void immediate_submit_compute(VkCommandBuffer cb) const;
    VkCommandBuffer alloc_cmd_buffer(VkCommandPool pool) const;
    void free_cmd_buffer(VkCommandPool pool, VkCommandBuffer cb) const;

    void print_summary() const;

private:
    void probe_capabilities();
    void probe_cooperative_matrix();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;

    uint32_t compute_qf_ = UINT32_MAX;
    uint32_t transfer_qf_ = UINT32_MAX;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    VkQueue transfer_queue_ = VK_NULL_HANDLE;

    VkCommandPool compute_cmd_pool_ = VK_NULL_HANDLE;
    VkCommandPool transfer_cmd_pool_ = VK_NULL_HANDLE;

    VkPhysicalDeviceMemoryProperties mem_props_{};
    DeviceCapabilities caps_{};
};

} // namespace shft
