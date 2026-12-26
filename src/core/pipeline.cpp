#include "core/pipeline.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace shft {

namespace {
std::filesystem::path u8_to_path(const std::string& s) {
#ifdef _WIN32
    if (s.empty()) return std::filesystem::path();
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    if (wlen <= 0) {
        cp = CP_ACP;
        wlen = MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    }
    if (wlen > 0) {
        std::wstring ws(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), ws.data(), wlen);
        return std::filesystem::path(ws);
    }
#endif
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}
} // namespace

PipelineManager::~PipelineManager() {
    destroy();
}

void PipelineManager::init(const VulkanContext& ctx, const std::string& shader_dir) {
    ctx_ = &ctx;
    shader_dir_ = shader_dir;
}

void PipelineManager::destroy() {
    if (!ctx_ || ctx_->device() == VK_NULL_HANDLE) return;
    for (auto& [k, p] : pipelines_) {
        if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(ctx_->device(), p.pipeline, nullptr);
        if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx_->device(), p.layout, nullptr);
    }
    pipelines_.clear();
}

std::vector<uint32_t> PipelineManager::load_spv(const std::string& path) const {
    std::ifstream f(u8_to_path(path), std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        throw std::runtime_error("Failed to open SPIR-V shader: " + path);
    }
    std::streamsize size = f.tellg();
    if (size <= 0 || (size % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V file size: " + path);
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> code(static_cast<size_t>(size) / 4);
    f.read(reinterpret_cast<char*>(code.data()), size);
    return code;
}

const ComputePipeline& PipelineManager::create_pipeline(
    const std::string& key,
    const std::string& spv_filename,
    uint32_t push_const_size,
    const std::vector<SpecConstEntry>& spec_consts,
    bool enforce_subgroup_size)
{
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;

    std::filesystem::path resolved = u8_to_path(shader_dir_) / u8_to_path(spv_filename);
    if (!std::filesystem::exists(resolved)) {
        std::vector<std::filesystem::path> fallbacks;
#ifdef _WIN32
        wchar_t exe_buf[MAX_PATH * 4];
        DWORD len = GetModuleFileNameW(nullptr, exe_buf, static_cast<DWORD>(std::size(exe_buf)));
        if (len > 0 && len < std::size(exe_buf)) {
            std::filesystem::path exe_dir = std::filesystem::path(exe_buf, exe_buf + len).parent_path();
            fallbacks.push_back(exe_dir / L"shaders" / u8_to_path(spv_filename));
            fallbacks.push_back(exe_dir.parent_path() / L"shaders" / u8_to_path(spv_filename));
            fallbacks.push_back(exe_dir / u8_to_path(spv_filename));
        }
#endif
        fallbacks.push_back(std::filesystem::current_path() / "shaders" / u8_to_path(spv_filename));
        for (const auto& fb : fallbacks) {
            std::error_code ec;
            if (std::filesystem::exists(fb, ec) && !ec) {
                resolved = fb;
                break;
            }
        }
    }
    std::string full_path = resolved.string();
    auto code = load_spv(full_path);

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = code.size() * sizeof(uint32_t);
    sm_ci.pCode = code.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx_->device(), &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        throw std::runtime_error("vkCreateShaderModule failed for " + spv_filename);
    }

    // Zero Descriptor Sets! Push Constants only (BDA architecture)
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_const_size;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 0;
    pl_ci.pSetLayouts = nullptr;
    pl_ci.pushConstantRangeCount = push_const_size > 0 ? 1 : 0;
    pl_ci.pPushConstantRanges = push_const_size > 0 ? &pcr : nullptr;

    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(ctx_->device(), &pl_ci, nullptr, &layout) != VK_SUCCESS) {
        vkDestroyShaderModule(ctx_->device(), mod, nullptr);
        throw std::runtime_error("vkCreatePipelineLayout failed for " + key);
    }

    // Specialization Constants
    std::vector<VkSpecializationMapEntry> map_entries;
    std::vector<uint32_t> spec_data;
    VkSpecializationInfo spec_info{};
    if (!spec_consts.empty()) {
        map_entries.reserve(spec_consts.size());
        spec_data.reserve(spec_consts.size());
        for (size_t i = 0; i < spec_consts.size(); ++i) {
            VkSpecializationMapEntry e{};
            e.constantID = spec_consts[i].constant_id;
            e.offset = static_cast<uint32_t>(i * sizeof(uint32_t));
            e.size = sizeof(uint32_t);
            map_entries.push_back(e);
            spec_data.push_back(spec_consts[i].value);
        }
        spec_info.mapEntryCount = static_cast<uint32_t>(map_entries.size());
        spec_info.pMapEntries = map_entries.data();
        spec_info.dataSize = spec_data.size() * sizeof(uint32_t);
        spec_info.pData = spec_data.data();
    }

    // Subgroup Size Control (cross-vendor deterministic reduction)
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
    req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req_sg.requiredSubgroupSize = ctx_->caps().chosen_subgroup_size;

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module = mod;
    stage_ci.pName = "main";
    stage_ci.pSpecializationInfo = spec_consts.empty() ? nullptr : &spec_info;
    if (enforce_subgroup_size && ctx_->caps().has_subgroup_size_control) {
        stage_ci.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        stage_ci.pNext = &req_sg;
    }

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage = stage_ci;
    cp_ci.layout = layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult res = vkCreateComputePipelines(ctx_->device(), VK_NULL_HANDLE, 1, &cp_ci, nullptr, &pipeline);
    vkDestroyShaderModule(ctx_->device(), mod, nullptr);

    if (res != VK_SUCCESS) {
        vkDestroyPipelineLayout(ctx_->device(), layout, nullptr);
        throw std::runtime_error("vkCreateComputePipelines failed for " + key + " (" + spv_filename + ")");
    }

    ComputePipeline cp{ pipeline, layout, push_const_size };
    auto [ins, ok] = pipelines_.emplace(key, cp);
    return ins->second;
}

const ComputePipeline& PipelineManager::get(const std::string& key) const {
    auto it = pipelines_.find(key);
    if (it == pipelines_.end()) {
        throw std::runtime_error("Pipeline not found: " + key);
    }
    return it->second;
}

bool PipelineManager::has(const std::string& key) const {
    return pipelines_.find(key) != pipelines_.end();
}

} // namespace shft
