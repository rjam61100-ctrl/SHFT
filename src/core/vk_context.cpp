#include "core/vk_context.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>

namespace shft {

VulkanContext::~VulkanContext() {
    shutdown();
}

bool VulkanContext::init(bool enable_validation) {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "SHFT v2.0";
    app_info.applicationVersion = VK_MAKE_VERSION(2, 0, 0);
    app_info.pEngineName = "SHFT";
    app_info.engineVersion = VK_MAKE_VERSION(2, 0, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> layers;
    if (enable_validation) {
        uint32_t lc = 0;
        vkEnumerateInstanceLayerProperties(&lc, nullptr);
        std::vector<VkLayerProperties> avail(lc);
        vkEnumerateInstanceLayerProperties(&lc, avail.data());
        for (const auto& l : avail) {
            if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                break;
            }
        }
    }

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;
    inst_ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
    inst_ci.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

    if (vkCreateInstance(&inst_ci, nullptr, &instance_) != VK_SUCCESS) {
        std::cerr << "[SHFT] Failed to create Vulkan 1.3 instance\n";
        return false;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr);
    if (dev_count == 0) {
        std::cerr << "[SHFT] No Vulkan physical devices found\n";
        return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(instance_, &dev_count, devs.data());

    // Prefer discrete or integrated GPU supporting Vulkan 1.3+
    phys_device_ = devs[0];
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.apiVersion >= VK_API_VERSION_1_3 &&
            (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
             p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
            phys_device_ = d;
            break;
        }
    }

    vkGetPhysicalDeviceMemoryProperties(phys_device_, &mem_props_);
    probe_capabilities();

    // Queue family selection:
    // Prefer dedicated compute queue (or graphics+compute), and dedicated transfer queue for async IRM prefetch.
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_device_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_device_, &qf_count, qfs.data());

    uint32_t fallback_compute = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        auto flags = qfs[i].queueFlags;
        if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT) && compute_qf_ == UINT32_MAX) {
            compute_qf_ = i;
        }
        if ((flags & VK_QUEUE_COMPUTE_BIT) && fallback_compute == UINT32_MAX) {
            fallback_compute = i;
        }
        if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT) && transfer_qf_ == UINT32_MAX) {
            transfer_qf_ = i;
        }
    }
    if (compute_qf_ == UINT32_MAX) compute_qf_ = fallback_compute;
    if (transfer_qf_ == UINT32_MAX) transfer_qf_ = compute_qf_;

    // Query available device extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys_device_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys_device_, nullptr, &ext_count, avail_exts.data());

    auto has_ext = [&](const char* name) {
        for (const auto& e : avail_exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    std::vector<const char*> enabled_exts;
    bool enable_coop = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (enable_coop) enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    if (has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) {
        enabled_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        caps_.has_subgroup_size_control = true;
    }
    if (has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        enabled_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        caps_.has_memory_budget = true;
    }
    bool enable_atomic_float = has_ext(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (enable_atomic_float) {
        enabled_exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    }

    // Query supported features so we only enable what's supported
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_feat{};
    atomic_float_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
    coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    if (enable_atomic_float) coop_feat.pNext = &atomic_float_feat;

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    if (enable_coop) feat13.pNext = &coop_feat;
    else if (enable_atomic_float) feat13.pNext = &atomic_float_feat;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.pNext = &feat13;

    VkPhysicalDeviceVulkan11Features feat11{};
    feat11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    feat11.pNext = &feat12;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &feat11;
    vkGetPhysicalDeviceFeatures2(phys_device_, &feat2);

    if (!feat12.bufferDeviceAddress) {
        std::cerr << "[SHFT] Device does not support bufferDeviceAddress!\n";
        return false;
    }
    if (!feat13.synchronization2 || !feat12.timelineSemaphore) {
        std::cerr << "[SHFT] Device lacks synchronization2 or timelineSemaphore!\n";
        return false;
    }

    caps_.has_shader_fp16 = (feat12.shaderFloat16 == VK_TRUE);
    caps_.has_8bit_storage = (feat12.storageBuffer8BitAccess == VK_TRUE);
    caps_.has_16bit_storage = (feat11.storageBuffer16BitAccess == VK_TRUE);

    // Build enabled features chain
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT en_atomic_float{};
    en_atomic_float.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    en_atomic_float.shaderBufferFloat32AtomicAdd = (enable_atomic_float && atomic_float_feat.shaderBufferFloat32AtomicAdd) ? VK_TRUE : VK_FALSE;
    en_atomic_float.shaderBufferFloat32Atomics   = (enable_atomic_float && atomic_float_feat.shaderBufferFloat32Atomics) ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_coop{};
    en_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    en_coop.cooperativeMatrix = (enable_coop && coop_feat.cooperativeMatrix) ? VK_TRUE : VK_FALSE;
    if (enable_atomic_float && atomic_float_feat.shaderBufferFloat32AtomicAdd) {
        en_coop.pNext = &en_atomic_float;
    }

    VkPhysicalDeviceVulkan13Features en13{};
    en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en13.synchronization2 = VK_TRUE;
    en13.subgroupSizeControl = feat13.subgroupSizeControl;
    en13.computeFullSubgroups = feat13.computeFullSubgroups;
    en13.maintenance4 = feat13.maintenance4;
    if (enable_coop && coop_feat.cooperativeMatrix) {
        en13.pNext = &en_coop;
    } else if (enable_atomic_float && atomic_float_feat.shaderBufferFloat32AtomicAdd) {
        en13.pNext = &en_atomic_float;
    }

    VkPhysicalDeviceVulkan12Features en12{};
    en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en12.bufferDeviceAddress = VK_TRUE;
    en12.timelineSemaphore = VK_TRUE;
    en12.shaderFloat16 = feat12.shaderFloat16;
    en12.shaderInt8 = feat12.shaderInt8;
    en12.storageBuffer8BitAccess = feat12.storageBuffer8BitAccess;
    en12.uniformAndStorageBuffer8BitAccess = feat12.uniformAndStorageBuffer8BitAccess;
    en12.scalarBlockLayout = feat12.scalarBlockLayout;
    en12.vulkanMemoryModel = feat12.vulkanMemoryModel;
    en12.vulkanMemoryModelDeviceScope = feat12.vulkanMemoryModelDeviceScope;
    en12.pNext = &en13;

    VkPhysicalDeviceVulkan11Features en11{};
    en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en11.storageBuffer16BitAccess = feat11.storageBuffer16BitAccess;
    en11.uniformAndStorageBuffer16BitAccess = feat11.uniformAndStorageBuffer16BitAccess;
    en11.pNext = &en12;

    VkPhysicalDeviceFeatures2 en2{};
    en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en2.features.shaderInt64 = feat2.features.shaderInt64;
    en2.features.shaderInt16 = feat2.features.shaderInt16;
    en2.pNext = &en11;

    float queue_prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> queue_cis;
    std::set<uint32_t> unique_qfs = { compute_qf_, transfer_qf_ };
    for (uint32_t qf : unique_qfs) {
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qf;
        qci.queueCount = 1;
        qci.pQueuePriorities = &queue_prio;
        queue_cis.push_back(qci);
    }

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext = &en2;
    dev_ci.queueCreateInfoCount = static_cast<uint32_t>(queue_cis.size());
    dev_ci.pQueueCreateInfos = queue_cis.data();
    dev_ci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
    dev_ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

    if (vkCreateDevice(phys_device_, &dev_ci, nullptr, &device_) != VK_SUCCESS) {
        std::cerr << "[SHFT] Failed to create Vulkan logical device\n";
        return false;
    }

    vkGetDeviceQueue(device_, compute_qf_, 0, &compute_queue_);
    vkGetDeviceQueue(device_, transfer_qf_, 0, &transfer_queue_);

    // Probe cooperative matrix shapes (FP32 Accumulator forced!)
    if (en_coop.cooperativeMatrix == VK_TRUE) {
        probe_cooperative_matrix();
    }

    // Create command pools
    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = compute_qf_;
    if (vkCreateCommandPool(device_, &pool_ci, nullptr, &compute_cmd_pool_) != VK_SUCCESS) {
        return false;
    }

    pool_ci.queueFamilyIndex = transfer_qf_;
    if (vkCreateCommandPool(device_, &pool_ci, nullptr, &transfer_cmd_pool_) != VK_SUCCESS) {
        return false;
    }

    return true;
}

void VulkanContext::probe_capabilities() {
    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;

    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &sg_ctrl_props;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys_device_, &props2);

    const auto& p = props2.properties;
    caps_.device_name = p.deviceName;
    caps_.vendor_id = p.vendorID;
    caps_.device_id = p.deviceID;
    caps_.device_type = p.deviceType;
    caps_.api_version = p.apiVersion;
    caps_.max_push_constants_size = p.limits.maxPushConstantsSize;
    caps_.timestamp_period_ns = p.limits.timestampPeriod;

    caps_.default_subgroup_size = sg_props.subgroupSize;
    caps_.min_subgroup_size = sg_ctrl_props.minSubgroupSize ? sg_ctrl_props.minSubgroupSize : sg_props.subgroupSize;
    caps_.max_subgroup_size = sg_ctrl_props.maxSubgroupSize ? sg_ctrl_props.maxSubgroupSize : sg_props.subgroupSize;

    // Cross-vendor guardrail: fix subgroup size to 32 if supported, else 16 or 64
    if (32 >= caps_.min_subgroup_size && 32 <= caps_.max_subgroup_size) {
        caps_.chosen_subgroup_size = 32;
    } else if (16 >= caps_.min_subgroup_size && 16 <= caps_.max_subgroup_size) {
        caps_.chosen_subgroup_size = 16;
    } else {
        caps_.chosen_subgroup_size = caps_.default_subgroup_size;
    }

    // Memory heap & AMD UMA detection
    for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
        if (mem_props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            caps_.device_local_heap_bytes = std::max(caps_.device_local_heap_bytes, uint64_t(mem_props_.memoryHeaps[i].size));
        } else {
            caps_.host_heap_bytes = std::max(caps_.host_heap_bytes, uint64_t(mem_props_.memoryHeaps[i].size));
        }
    }
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        auto f = mem_props_.memoryTypes[i].propertyFlags;
        constexpr VkMemoryPropertyFlags uma_flags =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((f & uma_flags) == uma_flags) {
            uint32_t hi = mem_props_.memoryTypes[i].heapIndex;
            caps_.host_visible_device_local_bytes = std::max(caps_.host_visible_device_local_bytes, uint64_t(mem_props_.memoryHeaps[hi].size));
        }
    }
    caps_.is_uma = (caps_.device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ||
                   (caps_.host_visible_device_local_bytes >= (caps_.device_local_heap_bytes / 2) &&
                    caps_.host_visible_device_local_bytes >= (1ULL << 30));
}

void VulkanContext::probe_cooperative_matrix() {
    auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (!fn) return;

    uint32_t count = 0;
    if (fn(phys_device_, &count, nullptr) != VK_SUCCESS || count == 0) return;

    std::vector<VkCooperativeMatrixPropertiesKHR> props(count);
    for (auto& pr : props) pr.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    if (fn(phys_device_, &count, props.data()) != VK_SUCCESS) return;

    // Enforce FP32 Accumulator (C = FLOAT32, Result = FLOAT32) with FP16 inputs (A=F16, B=F16)
    for (const auto& pr : props) {
        if (pr.scope == VK_SCOPE_SUBGROUP_KHR &&
            pr.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            pr.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            pr.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            pr.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
            // Prefer 16x16x16
            if (!caps_.coop_matrix.supported || (pr.MSize == 16 && pr.NSize == 16 && pr.KSize == 16)) {
                caps_.coop_matrix.supported = true;
                caps_.coop_matrix.M = pr.MSize;
                caps_.coop_matrix.N = pr.NSize;
                caps_.coop_matrix.K = pr.KSize;
                caps_.coop_matrix.a_type = pr.AType;
                caps_.coop_matrix.b_type = pr.BType;
                caps_.coop_matrix.c_type = pr.CType;
                caps_.coop_matrix.result_type = pr.ResultType;
                if (pr.MSize == 16 && pr.NSize == 16 && pr.KSize == 16) break;
            }
        }
    }
}

uint32_t VulkanContext::find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
    uint32_t best = UINT32_MAX;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) == 0) continue;
        auto flags = mem_props_.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        // Avoid AMD device-coherent/uncached flags if normal types exist (better cache perf)
        constexpr VkMemoryPropertyFlags avoid = VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
        bool is_clean = (flags & avoid) == 0;
        if (preferred != 0 && (flags & preferred) == preferred && is_clean) {
            return i;
        }
        if (best == UINT32_MAX || (is_clean && (mem_props_.memoryTypes[best].propertyFlags & avoid) != 0)) {
            best = i;
        }
    }
    if (best == UINT32_MAX) {
        throw std::runtime_error("Failed to find suitable Vulkan memory type");
    }
    return best;
}

VkDeviceAddress VulkanContext::get_buffer_address(VkBuffer buffer) const {
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return vkGetBufferDeviceAddress(device_, &info);
}

uint64_t VulkanContext::query_vram_usage_bytes() const {
    if (!caps_.has_memory_budget) return 0;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp2{};
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mp2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys_device_, &mp2);

    uint64_t usage = 0;
    for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
        if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            usage += budget.heapUsage[i];
        }
    }
    return usage;
}

uint64_t VulkanContext::query_vram_budget_bytes() const {
    if (!caps_.has_memory_budget) return caps_.device_local_heap_bytes;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp2{};
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mp2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys_device_, &mp2);

    uint64_t b = 0;
    for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
        if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            b += budget.heapBudget[i];
        }
    }
    return b;
}

VkCommandBuffer VulkanContext::alloc_cmd_buffer(VkCommandPool pool) const {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &ai, &cb) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate command buffer");
    }
    return cb;
}

void VulkanContext::free_cmd_buffer(VkCommandPool pool, VkCommandBuffer cb) const {
    if (cb != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, pool, 1, &cb);
    }
}

void VulkanContext::immediate_submit_compute(VkCommandBuffer cb) const {
    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cb;

    VkSubmitInfo2 si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(device_, &fci, nullptr, &fence);

    VkResult r = vkQueueSubmit2(compute_queue_, 1, &si, fence);
    if (r != VK_SUCCESS) {
        vkDestroyFence(device_, fence, nullptr);
        throw std::runtime_error("vkQueueSubmit2 failed in immediate_submit_compute");
    }
    vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(device_, fence, nullptr);
}

void VulkanContext::print_summary() const {
    std::cout << "=== SHFT v2.0 Vulkan Device Summary ===\n";
    std::cout << "  GPU: " << caps_.device_name << " (vendor=0x" << std::hex << caps_.vendor_id
              << ", dev=0x" << caps_.device_id << std::dec << ")\n";
    std::cout << "  API Version: " << VK_API_VERSION_MAJOR(caps_.api_version) << "."
              << VK_API_VERSION_MINOR(caps_.api_version) << "."
              << VK_API_VERSION_PATCH(caps_.api_version) << "\n";
    std::cout << "  Unified Memory (UMA): " << (caps_.is_uma ? "YES (AMD/iGPU Zero-Copy capable)" : "NO (Discrete)") << "\n";
    std::cout << "  DEVICE_LOCAL Heap: " << (caps_.device_local_heap_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    std::cout << "  DEVICE_LOCAL|HOST_VISIBLE Heap: " << (caps_.host_visible_device_local_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    std::cout << "  Subgroup Size: default=" << caps_.default_subgroup_size
              << " range=[" << caps_.min_subgroup_size << "," << caps_.max_subgroup_size << "]"
              << " chosen=" << caps_.chosen_subgroup_size << "\n";
    std::cout << "  Cooperative Matrix (FP16->FP32 Acc): ";
    if (caps_.coop_matrix.supported) {
        std::cout << "SUPPORTED (" << caps_.coop_matrix.M << "x" << caps_.coop_matrix.N << "x" << caps_.coop_matrix.K << ")\n";
    } else {
        std::cout << "UNSUPPORTED (Fallback to Subgroup+SharedMem)\n";
    }
    std::cout << "  Queues: ComputeQF=" << compute_qf_ << ", TransferQF=" << transfer_qf_
              << (has_dedicated_transfer_queue() ? " (Dedicated Async Transfer)" : " (Shared)") << "\n";
    std::cout << "  TimestampPeriod: " << caps_.timestamp_period_ns << " ns, MaxPushConst: " << caps_.max_push_constants_size << " B\n";
}

void VulkanContext::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (compute_cmd_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, compute_cmd_pool_, nullptr);
            compute_cmd_pool_ = VK_NULL_HANDLE;
        }
        if (transfer_cmd_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, transfer_cmd_pool_, nullptr);
            transfer_cmd_pool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

} // namespace shft
