#pragma once

#include "core/vk_context.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace shft {

struct ComputePipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t push_const_size = 0;
};

struct SpecConstEntry {
    uint32_t constant_id;
    uint32_t value;
};

class PipelineManager {
public:
    PipelineManager() = default;
    ~PipelineManager();

    void init(const VulkanContext& ctx, const std::string& shader_dir);
    void destroy();

    // Create a Descriptor-less BDA compute pipeline (Push Constants only + optional Spec Constants + Subgroup Size Control)
    const ComputePipeline& create_pipeline(
        const std::string& key,
        const std::string& spv_filename,
        uint32_t push_const_size,
        const std::vector<SpecConstEntry>& spec_consts = {},
        bool enforce_subgroup_size = true);

    const ComputePipeline& get(const std::string& key) const;
    bool has(const std::string& key) const;

private:
    std::vector<uint32_t> load_spv(const std::string& path) const;

    const VulkanContext* ctx_ = nullptr;
    std::string shader_dir_;
    std::unordered_map<std::string, ComputePipeline> pipelines_;
};

} // namespace shft
