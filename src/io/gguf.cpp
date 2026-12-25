#include "io/gguf.hpp"
#include "io/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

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

template <typename T>
bool read_val(std::ifstream& f, T& v) {
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    return static_cast<bool>(f);
}

std::string read_gguf_str(std::ifstream& f) {
    uint64_t len = 0;
    if (!read_val(f, len)) return {};
    std::string s(static_cast<size_t>(len), '\0');
    if (len > 0) f.read(s.data(), static_cast<std::streamsize>(len));
    return s;
}

void skip_gguf_value(std::ifstream& f, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;  // u8, i8, bool
        case 2: case 3: f.seekg(2, std::ios::cur); break;          // u16, i16
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;  // u32, i32, f32
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); break; // u64, i64, f64
        case 8: { (void)read_gguf_str(f); break; }                 // string
        case 9: {                                                  // array
            uint32_t elem_type = 0;
            uint64_t count = 0;
            read_val(f, elem_type);
            read_val(f, count);
            for (uint64_t i = 0; i < count; ++i) skip_gguf_value(f, elem_type);
            break;
        }
        default: break;
    }
}

template <typename T>
void write_val(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

void write_gguf_str(std::ofstream& f, const std::string& s) {
    uint64_t len = s.size();
    write_val(f, len);
    if (len > 0) f.write(s.data(), static_cast<std::streamsize>(len));
}

} // namespace

uint64_t GGUFLoader::calc_tensor_bytes(GGUFType type, const std::vector<uint64_t>& dims) {
    uint64_t numel = 1;
    for (auto d : dims) numel *= d;
    switch (type) {
        case GGUFType::F32:  return numel * 4ULL;
        case GGUFType::F16:  return numel * 2ULL;
        case GGUFType::Q4_0: return (numel / 32ULL) * 18ULL;
        case GGUFType::Q4_K: return (numel / 256ULL) * 144ULL;
        default: return 0;
    }
}

bool GGUFLoader::open(const std::string& path) {
    path_ = path;
    tensors_.clear();

    std::ifstream f(u8_to_path(path), std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[SHFT] Failed to open GGUF file: " << path << "\n";
        return false;
    }

    char magic[4] = {};
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::cerr << "[SHFT] Invalid GGUF magic\n";
        return false;
    }

    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    read_val(f, version);
    read_val(f, tensor_count);
    read_val(f, kv_count);

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key = read_gguf_str(f);
        uint32_t vtype = 0;
        read_val(f, vtype);
        if (key == "general.alignment" && vtype == 4) {
            uint32_t a = 32;
            read_val(f, a);
            alignment = a;
        } else {
            skip_gguf_value(f, vtype);
        }
    }

    std::vector<GGUFTensorInfo> list;
    list.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GGUFTensorInfo ti{};
        ti.name = read_gguf_str(f);
        uint32_t n_dims = 0;
        read_val(f, n_dims);
        ti.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) read_val(f, ti.dims[d]);
        uint32_t t = 0;
        read_val(f, t);
        ti.type = static_cast<GGUFType>(t);
        read_val(f, ti.offset);
        ti.bytes = calc_tensor_bytes(ti.type, ti.dims);
        list.push_back(std::move(ti));
    }

    uint64_t cur_pos = static_cast<uint64_t>(f.tellg());
    uint64_t data_base = (cur_pos + alignment - 1ULL) & ~(alignment - 1ULL);

    for (auto& ti : list) {
        ti.offset += data_base;
        tensors_.emplace(ti.name, std::move(ti));
    }
    return true;
}

bool GGUFLoader::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const GGUFTensorInfo* GGUFLoader::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool GGUFLoader::read_raw(const std::string& name, void* dst, uint64_t dst_bytes) const {
    const auto* ti = find(name);
    if (!ti || dst_bytes < ti->bytes) return false;
    std::ifstream f(u8_to_path(path_), std::ios::binary);
    if (!f.is_open()) return false;
    f.seekg(static_cast<std::streamoff>(ti->offset), std::ios::beg);
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(ti->bytes));
    return static_cast<bool>(f);
}

void GGUFLoader::quantize_row_q4_0(const float* src, uint8_t* dst, uint32_t K) {
    uint32_t nb = K / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32u;
        uint8_t* out = dst + b * 18u;

        float amax = 0.0f;
        float max_v = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            float av = std::fabs(x[i]);
            if (av > amax) { amax = av; max_v = x[i]; }
        }
        float d = max_v / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t d_fp16 = SafetensorsLoader::f32_to_fp16(d);
        out[0] = static_cast<uint8_t>(d_fp16 & 0xFFu);
        out[1] = static_cast<uint8_t>((d_fp16 >> 8) & 0xFFu);

        for (uint32_t i = 0; i < 16u; ++i) {
            int q0 = static_cast<int>(std::round(x[i] * id + 8.5f));
            int q1 = static_cast<int>(std::round(x[i + 16u] * id + 8.5f));
            // Exact ggml convention: trunc(x * id + 8.5) clamped to [0, 15]
            q0 = std::clamp(static_cast<int>(x[i] * id + 8.5f), 0, 15);
            q1 = std::clamp(static_cast<int>(x[i + 16u] * id + 8.5f), 0, 15);
            out[2u + i] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

void GGUFLoader::dequantize_row_q4_0(const uint8_t* src, float* dst, uint32_t K) {
    uint32_t nb = K / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* in = src + b * 18u;
        uint16_t d_bits = static_cast<uint16_t>(in[0] | (static_cast<uint16_t>(in[1]) << 8));
        float d = SafetensorsLoader::fp16_to_f32(d_bits);
        for (uint32_t i = 0; i < 16u; ++i) {
            uint8_t qb = in[2u + i];
            int q0 = static_cast<int>(qb & 0xFu) - 8;
            int q1 = static_cast<int>(qb >> 4) - 8;
            dst[b * 32u + i]       = static_cast<float>(q0) * d;
            dst[b * 32u + i + 16u] = static_cast<float>(q1) * d;
        }
    }
}

void GGUFLoader::quantize_matrix_q4_0(const float* src, std::vector<uint8_t>& dst, uint32_t rows, uint32_t K) {
    uint64_t row_bytes = (K / 32ULL) * 18ULL;
    dst.resize(static_cast<size_t>(rows * row_bytes));
    for (uint32_t r = 0; r < rows; ++r) {
        quantize_row_q4_0(src + static_cast<size_t>(r) * K, dst.data() + static_cast<size_t>(r) * row_bytes, K);
    }
}

void GGUFLoader::quantize_row_q4_k(const float* src, uint8_t* dst, uint32_t K) {
    // GGUF Q4_K super-block: 256 weights -> 144 bytes
    uint32_t nb = K / 256u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 256u;
        uint8_t* out = dst + b * 144u;
        std::memset(out, 0, 144);

        float sub_scales[8];
        float sub_mins[8];
        float max_scale = 0.0f;
        float max_min = 0.0f;

        for (uint32_t j = 0; j < 8u; ++j) {
            const float* s = x + j * 32u;
            float mn = s[0], mx = s[0];
            for (uint32_t i = 1; i < 32u; ++i) {
                mn = std::min(mn, s[i]);
                mx = std::max(mx, s[i]);
            }
            float min_neg = std::max(0.0f, -mn); // Q4_K formula: d*sc*q - dmin*m
            float range = mx + min_neg;
            sub_scales[j] = range / 15.0f;
            sub_mins[j]   = min_neg;
            max_scale = std::max(max_scale, sub_scales[j]);
            max_min   = std::max(max_min, sub_mins[j]);
        }

        float d    = max_scale / 63.0f;
        float dmin = max_min / 63.0f;
        uint16_t d_h    = SafetensorsLoader::f32_to_fp16(d);
        uint16_t dmin_h = SafetensorsLoader::f32_to_fp16(dmin);
        out[0] = static_cast<uint8_t>(d_h & 0xFFu);
        out[1] = static_cast<uint8_t>(d_h >> 8);
        out[2] = static_cast<uint8_t>(dmin_h & 0xFFu);
        out[3] = static_cast<uint8_t>(dmin_h >> 8);

        float d_eff    = SafetensorsLoader::fp16_to_f32(d_h);
        float dmin_eff = SafetensorsLoader::fp16_to_f32(dmin_h);

        uint8_t sc_q[8], m_q[8];
        for (uint32_t j = 0; j < 8u; ++j) {
            sc_q[j] = static_cast<uint8_t>(d_eff > 0.0f ? std::clamp(static_cast<int>(std::round(sub_scales[j] / d_eff)), 0, 63) : 0);
            m_q[j]  = static_cast<uint8_t>(dmin_eff > 0.0f ? std::clamp(static_cast<int>(std::round(sub_mins[j] / dmin_eff)), 0, 63) : 0);
        }

        // Pack 6-bit scales/mins into scales[12] at out[4..15] (exact ggml layout)
        uint8_t* sc_out = out + 4;
        for (uint32_t j = 0; j < 4u; ++j) {
            sc_out[j]     = sc_q[j] & 63u;
            sc_out[j + 4] = m_q[j] & 63u;
        }
        for (uint32_t j = 4u; j < 8u; ++j) {
            sc_out[j + 4] = (sc_q[j] & 0xFu) | ((m_q[j] & 0xFu) << 4);
            sc_out[j - 4] |= static_cast<uint8_t>((sc_q[j] >> 4) << 6);
            sc_out[j]     |= static_cast<uint8_t>((m_q[j] >> 4) << 6);
        }

        // Pack 4-bit weights into qs[128] at out[16..143]
        uint8_t* qs = out + 16;
        for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
            uint32_t j0 = chunk * 2u;
            uint32_t j1 = j0 + 1u;
            float sc0 = d_eff * sc_q[j0], mn0 = dmin_eff * m_q[j0];
            float sc1 = d_eff * sc_q[j1], mn1 = dmin_eff * m_q[j1];
            float isc0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
            float isc1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;

            for (uint32_t l = 0; l < 32u; ++l) {
                int q0 = std::clamp(static_cast<int>(std::round((x[chunk * 64u + l] + mn0) * isc0)), 0, 15);
                int q1 = std::clamp(static_cast<int>(std::round((x[chunk * 64u + 32u + l] + mn1) * isc1)), 0, 15);
                qs[chunk * 32u + l] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
            }
        }
    }
}

void GGUFLoader::dequantize_row_q4_k(const uint8_t* src, float* dst, uint32_t K) {
    uint32_t nb = K / 256u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* in = src + b * 144u;
        uint16_t d_h    = static_cast<uint16_t>(in[0] | (static_cast<uint16_t>(in[1]) << 8));
        uint16_t dmin_h = static_cast<uint16_t>(in[2] | (static_cast<uint16_t>(in[3]) << 8));
        float d    = SafetensorsLoader::fp16_to_f32(d_h);
        float dmin = SafetensorsLoader::fp16_to_f32(dmin_h);
        const uint8_t* sc_in = in + 4;
        const uint8_t* qs = in + 16;

        auto get_sm = [&](uint32_t j, uint32_t& sc, uint32_t& m) {
            if (j < 4u) {
                sc = sc_in[j] & 63u;
                m  = sc_in[j + 4u] & 63u;
            } else {
                sc = (sc_in[j + 4u] & 0xFu) | ((sc_in[j - 4u] >> 6) << 4);
                m  = (sc_in[j + 4u] >> 4)   | ((sc_in[j] >> 6) << 4);
            }
        };

        for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
            uint32_t sc0, m0, sc1, m1;
            get_sm(chunk * 2u, sc0, m0);
            get_sm(chunk * 2u + 1u, sc1, m1);
            float d0 = d * sc0, min0 = dmin * m0;
            float d1 = d * sc1, min1 = dmin * m1;
            for (uint32_t l = 0; l < 32u; ++l) {
                uint8_t qb = qs[chunk * 32u + l];
                dst[b * 256u + chunk * 64u + l]       = d0 * float(qb & 0xFu) - min0;
                dst[b * 256u + chunk * 64u + 32u + l] = d1 * float(qb >> 4)   - min1;
            }
        }
    }
}

void GGUFLoader::quantize_matrix_q4_k(const float* src, std::vector<uint8_t>& dst, uint32_t rows, uint32_t K) {
    uint64_t row_bytes = (K / 256ULL) * 144ULL;
    dst.resize(static_cast<size_t>(rows * row_bytes));
    for (uint32_t r = 0; r < rows; ++r) {
        quantize_row_q4_k(src + static_cast<size_t>(r) * K, dst.data() + static_cast<size_t>(r) * row_bytes, K);
    }
}

bool GGUFLoader::write_gguf_v3(const std::string& path, const std::vector<ExportTensor>& tensors) {
    std::ofstream f(u8_to_path(path), std::ios::binary);
    if (!f.is_open()) return false;

    const char magic[4] = {'G', 'G', 'U', 'F'};
    f.write(magic, 4);
    uint32_t version = 3;
    uint64_t tc = tensors.size();
    uint64_t kvc = 0;
    write_val(f, version);
    write_val(f, tc);
    write_val(f, kvc);

    uint64_t rel_off = 0;
    constexpr uint64_t align = 32ULL;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
        rel_off = (rel_off + align - 1ULL) & ~(align - 1ULL);
        offsets.push_back(rel_off);
        write_gguf_str(f, t.name);
        uint32_t nd = static_cast<uint32_t>(t.dims.size());
        write_val(f, nd);
        for (auto d : t.dims) write_val(f, d);
        uint32_t ty = static_cast<uint32_t>(t.type);
        write_val(f, ty);
        write_val(f, rel_off);
        rel_off += t.bytes;
    }

    uint64_t cur = static_cast<uint64_t>(f.tellp());
    uint64_t data_base = (cur + align - 1ULL) & ~(align - 1ULL);
    while (cur < data_base) { char z = 0; f.write(&z, 1); ++cur; }

    for (size_t i = 0; i < tensors.size(); ++i) {
        uint64_t target = data_base + offsets[i];
        while (cur < target) { char z = 0; f.write(&z, 1); ++cur; }
        f.write(reinterpret_cast<const char*>(tensors[i].data), static_cast<std::streamsize>(tensors[i].bytes));
        cur += tensors[i].bytes;
    }
    return static_cast<bool>(f);
}

} // namespace shft
