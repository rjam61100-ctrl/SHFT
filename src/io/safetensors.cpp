#include "io/safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace shft {

namespace {

fs::path u8_to_path(const std::string& s) {
#ifdef _WIN32
    if (s.empty()) return fs::path();
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    if (wlen <= 0) {
        cp = CP_ACP;
        wlen = MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    }
    if (wlen > 0) {
        std::wstring ws(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), ws.data(), wlen);
        return fs::path(ws);
    }
#endif
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

// Minimal zero-dependency JSON parser tailored to Safetensors headers
struct JsonCursor {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) {
            ++pos;
        }
    }
    bool consume(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }
    std::string parse_string() {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return {};
        ++pos;
        std::string out;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                ++pos;
                out.push_back(s[pos++]);
            } else {
                out.push_back(s[pos++]);
            }
        }
        if (pos < s.size() && s[pos] == '"') ++pos;
        return out;
    }
    uint64_t parse_u64() {
        skip_ws();
        uint64_t v = 0;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            v = v * 10 + static_cast<uint64_t>(s[pos] - '0');
            ++pos;
        }
        return v;
    }
    void skip_value() {
        skip_ws();
        if (pos >= s.size()) return;
        char c = s[pos];
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return; }
            while (pos < s.size()) {
                parse_string();
                consume(':');
                skip_value();
                if (!consume(',')) break;
            }
            consume('}');
        } else if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return; }
            while (pos < s.size()) {
                skip_value();
                if (!consume(',')) break;
            }
            consume(']');
        } else {
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
                   !std::isspace(static_cast<unsigned char>(s[pos]))) {
                ++pos;
            }
        }
    }
};

} // namespace

float SafetensorsLoader::bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

uint16_t SafetensorsLoader::f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float SafetensorsLoader::fp16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

uint16_t SafetensorsLoader::f32_to_fp16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t round_mant = mant + 0x00001000u;
    if (round_mant & 0x00800000u) {
        round_mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (round_mant >> 13));
}

bool SafetensorsLoader::open(const std::string& path) {
    entries_.clear();
    fs::path p = u8_to_path(path);
    if (!fs::exists(p)) {
        std::cerr << "[SHFT] Safetensors path does not exist: " << path << "\n";
        return false;
    }
    if (fs::is_directory(p)) {
        std::vector<std::string> files;
        for (const auto& entry : fs::directory_iterator(p)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                auto u8 = entry.path().u8string();
                files.emplace_back(reinterpret_cast<const char*>(u8.data()), u8.size());
            }
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            std::cerr << "[SHFT] No .safetensors files found in directory: " << path << "\n";
            return false;
        }
        for (const auto& f : files) {
            if (!parse_file(f)) return false;
        }
        return true;
    }
    return parse_file(path);
}

bool SafetensorsLoader::parse_file(const std::string& file_path) {
    std::ifstream f(u8_to_path(file_path), std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[SHFT] Failed to open safetensors file: " << file_path << "\n";
        return false;
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (256ULL << 20)) {
        std::cerr << "[SHFT] Invalid safetensors header length: " << hdr_len << "\n";
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!f) return false;

    uint64_t data_base = 8ULL + hdr_len;
    JsonCursor cur{ hdr, 0 };
    if (!cur.consume('{')) return false;

    while (cur.pos < hdr.size()) {
        cur.skip_ws();
        if (cur.pos < hdr.size() && hdr[cur.pos] == '}') break;
        std::string key = cur.parse_string();
        if (!cur.consume(':')) break;

        if (key == "__metadata__") {
            cur.skip_value();
        } else {
            SafetensorsEntry e{};
            e.name = key;
            e.file_path = file_path;
            uint64_t off0 = 0, off1 = 0;
            if (cur.consume('{')) {
                while (cur.pos < hdr.size()) {
                    cur.skip_ws();
                    if (cur.pos < hdr.size() && hdr[cur.pos] == '}') { ++cur.pos; break; }
                    std::string field = cur.parse_string();
                    cur.consume(':');
                    if (field == "dtype") {
                        e.dtype_str = cur.parse_string();
                        if (e.dtype_str == "BF16") e.dtype = WeightDType::BF16;
                        else if (e.dtype_str == "F16") e.dtype = WeightDType::FP16;
                        else e.dtype = WeightDType::FP32;
                    } else if (field == "shape") {
                        if (cur.consume('[')) {
                            while (cur.pos < hdr.size()) {
                                cur.skip_ws();
                                if (cur.pos < hdr.size() && hdr[cur.pos] == ']') { ++cur.pos; break; }
                                e.shape.push_back(cur.parse_u64());
                                cur.consume(',');
                            }
                        }
                    } else if (field == "data_offsets") {
                        if (cur.consume('[')) {
                            off0 = cur.parse_u64();
                            cur.consume(',');
                            off1 = cur.parse_u64();
                            cur.consume(']');
                        }
                    } else {
                        cur.skip_value();
                    }
                    cur.consume(',');
                }
            }
            e.data_begin = data_base + off0;
            e.data_bytes = (off1 >= off0) ? (off1 - off0) : 0;
            entries_.emplace(e.name, std::move(e));
        }
        cur.consume(',');
    }
    return true;
}

bool SafetensorsLoader::has(const std::string& name) const {
    return entries_.find(name) != entries_.end();
}

const SafetensorsEntry* SafetensorsLoader::find(const std::string& name) const {
    auto it = entries_.find(name);
    return it == entries_.end() ? nullptr : &it->second;
}

bool SafetensorsLoader::read_raw(const std::string& name, void* dst, uint64_t dst_bytes) const {
    const auto* e = find(name);
    if (!e || dst_bytes < e->data_bytes) return false;
    std::ifstream f(u8_to_path(e->file_path), std::ios::binary);
    if (!f.is_open()) return false;
    f.seekg(static_cast<std::streamoff>(e->data_begin), std::ios::beg);
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(e->data_bytes));
    return static_cast<bool>(f);
}

bool SafetensorsLoader::read_as_fp32(const std::string& name, std::vector<float>& out) const {
    const auto* e = find(name);
    if (!e) return false;
    uint64_t n = e->numel();
    out.resize(static_cast<size_t>(n));
    if (e->dtype == WeightDType::FP32) {
        return read_raw(name, out.data(), n * sizeof(float));
    }
    std::vector<uint16_t> tmp(static_cast<size_t>(n));
    if (!read_raw(name, tmp.data(), n * sizeof(uint16_t))) return false;
    if (e->dtype == WeightDType::BF16) {
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = bf16_to_f32(tmp[i]);
    } else if (e->dtype == WeightDType::FP16) {
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = fp16_to_f32(tmp[i]);
    }
    return true;
}

std::vector<uint32_t> SafetensorsLoader::discover_layers(std::string& detected_prefix) const {
    std::set<uint32_t> indices;
    const std::vector<std::string> prefixes = {
        "model.language_model.layers.",
        "model.layers.",
        "layers."
    };
    for (const auto& pfx : prefixes) {
        indices.clear();
        for (const auto& [k, _] : entries_) {
            if (k.rfind(pfx, 0) == 0) {
                size_t dot = k.find('.', pfx.size());
                if (dot != std::string::npos) {
                    try {
                        uint32_t idx = static_cast<uint32_t>(std::stoul(k.substr(pfx.size(), dot - pfx.size())));
                        indices.insert(idx);
                    } catch (...) {}
                }
            }
        }
        if (!indices.empty()) {
            detected_prefix = pfx;
            break;
        }
    }
    return std::vector<uint32_t>(indices.begin(), indices.end());
}

} // namespace shft
