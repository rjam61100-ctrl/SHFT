#pragma once

#include "core/config.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace shft {

enum class GGUFType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_K = 12,
};

struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // GGUF order (ne[0] = inner/K, ne[1] = outer/N)
    GGUFType type = GGUFType::F32;
    uint64_t offset = 0;        // absolute byte offset in file
    uint64_t bytes = 0;
};

class GGUFLoader {
public:
    bool open(const std::string& path);

    bool has(const std::string& name) const;
    const GGUFTensorInfo* find(const std::string& name) const;
    const std::unordered_map<std::string, GGUFTensorInfo>& tensors() const { return tensors_; }

    bool read_raw(const std::string& name, void* dst, uint64_t dst_bytes) const;

    // Quantization helpers (GGUF-compatible Q4_0 and Q4_K packing & dequantization for verification)
    static void quantize_row_q4_0(const float* src, uint8_t* dst, uint32_t K);
    static void dequantize_row_q4_0(const uint8_t* src, float* dst, uint32_t K);
    static void quantize_matrix_q4_0(const float* src, std::vector<uint8_t>& dst, uint32_t rows, uint32_t K);

    static void quantize_row_q4_k(const float* src, uint8_t* dst, uint32_t K);
    static void dequantize_row_q4_k(const uint8_t* src, float* dst, uint32_t K);
    static void quantize_matrix_q4_k(const float* src, std::vector<uint8_t>& dst, uint32_t rows, uint32_t K);

    // Export tensors to a valid GGUF v3 file (for end-to-end GGUF direct-read testing)
    struct ExportTensor {
        std::string name;
        std::vector<uint64_t> dims; // [K, N] in GGUF ne[0], ne[1] order
        GGUFType type;
        const void* data;
        uint64_t bytes;
    };
    static bool write_gguf_v3(const std::string& path, const std::vector<ExportTensor>& tensors);

    static uint64_t calc_tensor_bytes(GGUFType type, const std::vector<uint64_t>& dims);

private:
    std::string path_;
    std::unordered_map<std::string, GGUFTensorInfo> tensors_;
};

} // namespace shft
