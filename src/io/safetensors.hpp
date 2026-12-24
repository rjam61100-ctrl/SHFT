#pragma once

#include "core/config.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace shft {

struct SafetensorsEntry {
    std::string name;
    std::string file_path;
    std::string dtype_str; // "BF16", "F16", "F32", ...
    WeightDType dtype = WeightDType::BF16;
    std::vector<uint64_t> shape;
    uint64_t data_begin = 0; // absolute byte offset in file
    uint64_t data_bytes = 0;

    uint64_t numel() const {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

class SafetensorsLoader {
public:
    // Load a single .safetensors file or all .safetensors files in a directory
    bool open(const std::string& path);

    bool has(const std::string& name) const;
    const SafetensorsEntry* find(const std::string& name) const;
    const std::unordered_map<std::string, SafetensorsEntry>& entries() const { return entries_; }

    // Read raw tensor bytes directly (zero conversion)
    bool read_raw(const std::string& name, void* dst, uint64_t dst_bytes) const;

    // Read tensor converted to FP32
    bool read_as_fp32(const std::string& name, std::vector<float>& out) const;

    // Inspect available layer indices matching prefix (e.g. "model.language_model.layers.")
    std::vector<uint32_t> discover_layers(std::string& detected_prefix) const;

    // Utility conversions
    static float bf16_to_f32(uint16_t b);
    static uint16_t f32_to_bf16(float f);
    static float fp16_to_f32(uint16_t h);
    static uint16_t f32_to_fp16(float f);

private:
    bool parse_file(const std::string& file_path);

    std::unordered_map<std::string, SafetensorsEntry> entries_;
};

} // namespace shft
