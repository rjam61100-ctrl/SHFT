#include "core/arena.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace shft {

StaticArena::~StaticArena() {
    destroy();
}

bool StaticArena::add_chunk(uint64_t chunk_bytes) {
    Chunk ch{};
    ch.capacity = (chunk_bytes + 4095ULL) & ~4095ULL;
    ch.offset = 0;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = ch.capacity;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    uint32_t qfs[2] = { ctx_->compute_queue_family(), ctx_->transfer_queue_family() };
    if (concurrent_queues_ && ctx_->has_dedicated_transfer_queue()) {
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices = qfs;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    if (vkCreateBuffer(ctx_->device(), &bci, nullptr, &ch.buffer) != VK_SUCCESS) {
        std::cerr << "[SHFT] StaticArena: vkCreateBuffer failed (" << ch.capacity << " bytes)\n";
        return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx_->device(), ch.buffer, &req);

    uint32_t mem_type = UINT32_MAX;
    bool map_memory = false;

    if (kind_ == ArenaKind::PINNED_HOST_RAM) {
        mem_type = ctx_->find_memory_type(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        map_memory = true;
    } else if (kind_ == ArenaKind::DEVICE_UMA_OR_LOCAL) {
        try {
            mem_type = ctx_->find_memory_type(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            map_memory = true;
        } catch (...) {
            mem_type = ctx_->find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            map_memory = false;
        }
    } else {
        mem_type = ctx_->find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        map_memory = false;
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &flags_info;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;

    if (vkAllocateMemory(ctx_->device(), &mai, nullptr, &ch.memory) != VK_SUCCESS) {
        std::cerr << "[SHFT] StaticArena: vkAllocateMemory failed (" << req.size << " bytes, type=" << mem_type << ")\n";
        vkDestroyBuffer(ctx_->device(), ch.buffer, nullptr);
        return false;
    }

    if (vkBindBufferMemory(ctx_->device(), ch.buffer, ch.memory, 0) != VK_SUCCESS) {
        vkDestroyBuffer(ctx_->device(), ch.buffer, nullptr);
        vkFreeMemory(ctx_->device(), ch.memory, nullptr);
        return false;
    }

    ch.base_addr = ctx_->get_buffer_address(ch.buffer);
    if (map_memory) {
        if (vkMapMemory(ctx_->device(), ch.memory, 0, ch.capacity, 0, &ch.mapped) != VK_SUCCESS) {
            ch.mapped = nullptr;
        }
    }

    total_capacity_ += ch.capacity;
    chunks_.push_back(ch);
    return true;
}

bool StaticArena::init(const VulkanContext& ctx, uint64_t capacity_bytes, ArenaKind kind, bool concurrent_queues) {
    destroy();
    ctx_ = &ctx;
    kind_ = kind;
    concurrent_queues_ = concurrent_queues;

    uint64_t rem = (capacity_bytes + 4095ULL) & ~4095ULL;
    if (rem == 0) rem = 4096ULL;
    while (rem > 0) {
        uint64_t sz = std::min(rem, MAX_CHUNK_BYTES);
        if (!add_chunk(sz)) {
            destroy();
            return false;
        }
        rem -= sz;
    }
    return true;
}

void StaticArena::destroy() {
    if (!ctx_ || ctx_->device() == VK_NULL_HANDLE) {
        chunks_.clear();
        return;
    }
    for (auto& ch : chunks_) {
        if (ch.mapped) vkUnmapMemory(ctx_->device(), ch.memory);
        if (ch.buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx_->device(), ch.buffer, nullptr);
        if (ch.memory != VK_NULL_HANDLE) vkFreeMemory(ctx_->device(), ch.memory, nullptr);
    }
    chunks_.clear();
    total_capacity_ = 0;
    total_used_ = 0;
}

BufferSlice StaticArena::alloc(uint64_t size_bytes, uint64_t alignment) {
    if (alignment < 16) alignment = 16;
    for (auto& ch : chunks_) {
        uint64_t aligned = (ch.offset + alignment - 1ULL) & ~(alignment - 1ULL);
        if (aligned + size_bytes <= ch.capacity) {
            BufferSlice s{};
            s.buffer = ch.buffer;
            s.offset = aligned;
            s.size = size_bytes;
            s.addr = ch.base_addr + aligned;
            s.host_ptr = ch.mapped ? static_cast<uint8_t*>(ch.mapped) + aligned : nullptr;
            ch.offset = aligned + size_bytes;
            total_used_ += size_bytes;
            return s;
        }
    }
    // Grow dynamically with a new chunk if initial estimate fragmented across 1.5 GiB boundaries
    uint64_t new_sz = std::max(size_bytes + alignment, MAX_CHUNK_BYTES);
    if (size_bytes > MAX_CHUNK_BYTES) {
        throw std::runtime_error("Single tensor exceeds Vulkan 1.5 GiB chunk limit: " + std::to_string(size_bytes));
    }
    if (!add_chunk(std::min(new_sz, MAX_CHUNK_BYTES))) {
        throw std::runtime_error("StaticArena OOM expanding chunk for " + std::to_string(size_bytes) + " bytes");
    }
    auto& ch = chunks_.back();
    uint64_t aligned = (ch.offset + alignment - 1ULL) & ~(alignment - 1ULL);
    BufferSlice s{};
    s.buffer = ch.buffer;
    s.offset = aligned;
    s.size = size_bytes;
    s.addr = ch.base_addr + aligned;
    s.host_ptr = ch.mapped ? static_cast<uint8_t*>(ch.mapped) + aligned : nullptr;
    ch.offset = aligned + size_bytes;
    total_used_ += size_bytes;
    return s;
}

void StaticArena::upload(const BufferSlice& dst, const void* src_data, uint64_t bytes) const {
    if (bytes == 0) return;
    if (dst.host_ptr) {
        std::memcpy(dst.host_ptr, src_data, bytes);
        return;
    }
    StaticArena staging;
    if (!staging.init(*ctx_, bytes, ArenaKind::PINNED_HOST_RAM, false)) {
        throw std::runtime_error("Failed to create staging buffer for upload");
    }
    auto st = staging.alloc(bytes);
    std::memcpy(st.host_ptr, src_data, bytes);

    VkCommandBuffer cb = ctx_->alloc_cmd_buffer(ctx_->compute_cmd_pool());
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy region{ st.offset, dst.offset, bytes };
    vkCmdCopyBuffer(cb, st.buffer, dst.buffer, 1, &region);
    vkEndCommandBuffer(cb);
    ctx_->immediate_submit_compute(cb);
    ctx_->free_cmd_buffer(ctx_->compute_cmd_pool(), cb);
}

void StaticArena::download(void* dst_data, const BufferSlice& src, uint64_t bytes) const {
    if (bytes == 0) return;
    if (src.host_ptr) {
        std::memcpy(dst_data, src.host_ptr, bytes);
        return;
    }
    StaticArena staging;
    if (!staging.init(*ctx_, bytes, ArenaKind::PINNED_HOST_RAM, false)) {
        throw std::runtime_error("Failed to create staging buffer for download");
    }
    auto st = staging.alloc(bytes);

    VkCommandBuffer cb = ctx_->alloc_cmd_buffer(ctx_->compute_cmd_pool());
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy region{ src.offset, st.offset, bytes };
    vkCmdCopyBuffer(cb, src.buffer, st.buffer, 1, &region);
    vkEndCommandBuffer(cb);
    ctx_->immediate_submit_compute(cb);
    ctx_->free_cmd_buffer(ctx_->compute_cmd_pool(), cb);

    std::memcpy(dst_data, st.host_ptr, bytes);
}

void StaticArena::zero_slice(const BufferSlice& dst) const {
    if (dst.size == 0) return;
    if (dst.host_ptr) {
        std::memset(dst.host_ptr, 0, dst.size);
        return;
    }
    VkCommandBuffer cb = ctx_->alloc_cmd_buffer(ctx_->compute_cmd_pool());
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    vkCmdFillBuffer(cb, dst.buffer, dst.offset, (dst.size + 3ULL) & ~3ULL, 0);
    vkEndCommandBuffer(cb);
    ctx_->immediate_submit_compute(cb);
    ctx_->free_cmd_buffer(ctx_->compute_cmd_pool(), cb);
}

} // namespace shft
