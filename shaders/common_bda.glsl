// Common BDA (Buffer Device Address) & Dequantization helpers for SHFT v2.0
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_scalar_block_layout : require

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer FloatBuf {
    float v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Vec4Buf {
    vec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Uvec4Buf {
    uvec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer F16Vec4Buf {
    f16vec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Buf {
    uint v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16Buf {
    uint16_t v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16Buf {
    float16_t v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8Buf {
    uint8_t v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8Buf {
    int8_t v[];
};

// Convert IEEE 754 BF16 (uint16_t) to FP32
float bf16_to_f32(uint16_t bits) {
    return uintBitsToFloat(uint(bits) << 16u);
}

// Convert IEEE 754 FP16 (uint16_t) to FP32
float fp16_bits_to_f32(uint16_t bits) {
    return unpackHalf2x16(uint(bits)).x;
}

// Read a uint16_t from unaligned byte offset in U8Buf (little-endian)
uint16_t read_u16_le(U8Buf b, uint byte_off) {
    uint lo = uint(b.v[byte_off]);
    uint hi = uint(b.v[byte_off + 1u]);
    return uint16_t(lo | (hi << 8u));
}

// Read single element from GGUF Q4_0 row:
// Each block of 32 weights = 18 bytes: [fp16 d (2B), qs[16] (16B)]
// Elements 0..15: low nibble of qs[0..15] - 8
// Elements 16..31: high nibble of qs[0..15] - 8
float load_q4_0_elem(uint64_t base_ptr, uint row, uint col, uint K) {
    uint blocks_per_row = K >> 5u;
    uint blk = col >> 5u;
    uint in_blk = col & 31u;
    uint byte_base = (row * blocks_per_row + blk) * 18u;
    U8Buf buf = U8Buf(base_ptr);
    float d = fp16_bits_to_f32(read_u16_le(buf, byte_base));
    uint qbyte = uint(buf.v[byte_base + 2u + (in_blk & 15u)]);
    int q = (in_blk < 16u) ? int(qbyte & 0xFu) : int(qbyte >> 4u);
    return float(q - 8) * d;
}

// Decode 6-bit scale and min from GGUF Q4_K scales[12] array (matches ggml get_scale_min_k4)
void get_scale_min_k4(uint j, U8Buf buf, uint sc_base, out uint sc, out uint m) {
    if (j < 4u) {
        sc = uint(buf.v[sc_base + j]) & 63u;
        m  = uint(buf.v[sc_base + j + 4u]) & 63u;
    } else {
        uint b_hi = uint(buf.v[sc_base + j + 4u]);
        uint b_s  = uint(buf.v[sc_base + j - 4u]);
        uint b_m  = uint(buf.v[sc_base + j]);
        sc = (b_hi & 0xFu) | ((b_s >> 6u) << 4u);
        m  = (b_hi >> 4u)  | ((b_m >> 6u) << 4u);
    }
}

// Read single element from GGUF Q4_K row:
// Each super-block of 256 weights = 144 bytes:
//   [0..1]: fp16 d, [2..3]: fp16 dmin, [4..15]: scales[12], [16..143]: qs[128]
float load_q4_k_elem(uint64_t base_ptr, uint row, uint col, uint K) {
    uint blocks_per_row = K >> 8u;
    uint blk = col >> 8u;
    uint idx = col & 255u;
    uint byte_base = (row * blocks_per_row + blk) * 144u;
    U8Buf buf = U8Buf(base_ptr);

    float d    = fp16_bits_to_f32(read_u16_le(buf, byte_base));
    float dmin = fp16_bits_to_f32(read_u16_le(buf, byte_base + 2u));

    uint chunk = idx >> 6u;       // 0..3 (each chunk = 64 weights = 32 bytes in qs)
    uint in_chunk = idx & 63u;    // 0..63
    bool is_hi = (in_chunk >= 32u);
    uint is_idx = chunk * 2u + (is_hi ? 1u : 0u); // sub-block 0..7

    uint sc, m;
    get_scale_min_k4(is_idx, buf, byte_base + 4u, sc, m);

    uint qs_byte = uint(buf.v[byte_base + 16u + chunk * 32u + (in_chunk & 31u)]);
    uint q = is_hi ? (qs_byte >> 4u) : (qs_byte & 0xFu);

    return d * float(sc) * float(q) - dmin * float(m);
}

// Generic weight element loader for row-major B[row, col] with stride `row_stride`
float load_weight_elem(uint64_t ptr, uint dtype, uint row, uint col, uint row_stride) {
    if (dtype == 0u) {
        return FloatBuf(ptr).v[row * row_stride + col];
    } else if (dtype == 1u) {
        return float(F16Buf(ptr).v[row * row_stride + col]);
    } else if (dtype == 2u) {
        return bf16_to_f32(U16Buf(ptr).v[row * row_stride + col]);
    } else if (dtype == 3u) {
        return load_q4_0_elem(ptr, row, col, row_stride);
    } else {
        return load_q4_k_elem(ptr, row, col, row_stride);
    }
}
