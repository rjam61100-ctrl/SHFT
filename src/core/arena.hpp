#pragma once

#include "core/vk_context.hpp"
#include <cstdint>
#include <vector>

namespace shft {

struct BufferSlice {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    void* host_ptr = nullptr; // Non-null when host-visible (AMD UMA zero-copy or pinned host RAM)

    bool valid() const { return addr != 0; }
};

enum class ArenaKind {
    DEVICE_UMA_OR_LOCAL, // Prefers DEVICE_LOCAL | HOST_VISIBLE (AMD UMA zero-copy), falls back to DEVICE_LOCAL
    DEVICE_LOCAL_ONLY,   // Strict DEVICE_LOCAL (can still be concurrent with Transfer Queue)
    PINNED_HOST_RAM,     // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (IRM backing store / staging)
};

// Multi-chunk Static Arena (respects Vulkan maxBufferSize / maxMemoryAllocationSize <= 1.5 GiB per chunk
// while exposing unified 64-bit BDA pointers across the full 24 GiB AMD UMA heap!)
class StaticArena {
public:
    static constexpr uint64_t MAX_CHUNK_BYTES = 1536ULL * 1024ULL * 1024ULL; // 1.5 GiB (< 2 GiB Vulkan limit)

    StaticArena() = default;
    ~StaticArena();

    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;

    bool init(const VulkanContext& ctx, uint64_t capacity_bytes, ArenaKind kind, bool concurrent_queues = false);
    void destroy();

    // Linear bump allocation aligned to `alignment` (default 256B for GPU cache-line & BDA safety)
    BufferSlice alloc(uint64_t size_bytes, uint64_t alignment = 256);

    // Upload/Download helpers (zero-copy memcpy on UMA/HostVisible, staging copy if pure DEVICE_LOCAL)
    void upload(const BufferSlice& dst, const void* src_data, uint64_t bytes) const;
    void download(void* dst_data, const BufferSlice& src, uint64_t bytes) const;
    void zero_slice(const BufferSlice& dst) const;

    uint64_t capacity() const { return total_capacity_; }
    uint64_t used() const { return total_used_; }
    bool is_host_visible() const { return !chunks_.empty() && chunks_[0].mapped != nullptr; }

private:
    struct Chunk {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceAddress base_addr = 0;
        void* mapped = nullptr;
        uint64_t capacity = 0;
        uint64_t offset = 0;
    };

    bool add_chunk(uint64_t chunk_bytes);

    const VulkanContext* ctx_ = nullptr;
    ArenaKind kind_ = ArenaKind::DEVICE_UMA_OR_LOCAL;
    bool concurrent_queues_ = false;
    std::vector<Chunk> chunks_;
    uint64_t total_capacity_ = 0;
    uint64_t total_used_ = 0;
};

} // namespace shft
