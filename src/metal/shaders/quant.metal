// Quantized matrix-vector multiply kernels: y = W × x with W stored as raw
// GGUF blocks (row-major, `in_dim / BLOCK` blocks per row).
//
// Each `dot_*` function is a line-by-line translation of the matching
// `block_*` decoder in src/model/dequant.rs (checked against llama.cpp's
// reference): it returns sum_e value(e) * x[e] over one block instead of
// writing value(e). Keep the two in sync.
//
// One thread per output row; buffers: 0 W, 1 x, 2 y, 3 out_dim, 4 in_dim.
// Appended after kernels.metal and iq_tables.metal (one compilation unit).

inline float f16_at(device const uchar* b, uint off) {
    return float(as_type<half>(ushort(ushort(b[off]) | (ushort(b[off + 1]) << 8))));
}
inline ushort u16_at(device const uchar* b, uint off) {
    return ushort(ushort(b[off]) | (ushort(b[off + 1]) << 8));
}
inline uint u32_at(device const uchar* b, uint off) {
    return uint(b[off]) | (uint(b[off + 1]) << 8) | (uint(b[off + 2]) << 16) | (uint(b[off + 3]) << 24);
}
inline float grid_byte(ulong row, uint j) { return float((row >> (8 * j)) & 0xFFul); }
inline float grid_i8(ulong row, uint j) { return float(as_type<char>(uchar((row >> (8 * j)) & 0xFFul))); }
inline float sign_of(uchar bits, uint j) { return (bits & (1u << j)) ? -1.0f : 1.0f; }
inline uint nibble(device const uchar* bytes, uint k) { return (bytes[k / 2] >> (4 * (k % 2))) & 0x0Fu; }

#define QUANT_MATVEC(NAME, BLOCK, BYTES, DOT)                                   \
kernel void NAME(                                                               \
    device const uchar* W  [[buffer(0)]],                                       \
    device const float* x  [[buffer(1)]],                                       \
    device float* y        [[buffer(2)]],                                       \
    constant uint& out_dim [[buffer(3)]],                                       \
    constant uint& in_dim  [[buffer(4)]],                                       \
    uint tid               [[thread_position_in_grid]]                          \
) {                                                                             \
    if (tid >= out_dim) return;                                                 \
    uint nb = in_dim / (BLOCK);                                                 \
    device const uchar* row = W + ulong(tid) * nb * (BYTES);                    \
    float sum = 0.0f;                                                           \
    for (uint i = 0; i < nb; i++) sum += DOT(row + i * (BYTES), x + i * (BLOCK)); \
    y[tid] = sum;                                                               \
}

// ---- float types -------------------------------------------------------

inline float dot_f16(device const uchar* b, device const float* x) { return f16_at(b, 0) * x[0]; }
inline float dot_bf16(device const uchar* b, device const float* x) {
    return as_type<float>(uint(u16_at(b, 0)) << 16) * x[0];
}

// ---- legacy 32-element blocks ------------------------------------------

inline float dot_q4_0(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    for (uint j = 0; j < 16; j++) {
        uchar q = b[2 + j];
        s += float(int(q & 0x0F) - 8) * x[j] + float(int(q >> 4) - 8) * x[j + 16];
    }
    return d * s;
}

inline float dot_q4_1(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), m = f16_at(b, 2), s = 0.0f;
    for (uint j = 0; j < 16; j++) {
        uchar q = b[4 + j];
        s += (float(q & 0x0F) * d + m) * x[j] + (float(q >> 4) * d + m) * x[j + 16];
    }
    return s;
}

inline float dot_q5_0(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    uint qh = u32_at(b, 2);
    for (uint j = 0; j < 16; j++) {
        uchar q = b[6 + j];
        uint lo = uint(q & 0x0F) | (((qh >> j) & 1u) << 4);
        uint hi = uint(q >> 4) | (((qh >> (j + 16)) & 1u) << 4);
        s += float(int(lo) - 16) * x[j] + float(int(hi) - 16) * x[j + 16];
    }
    return d * s;
}

inline float dot_q5_1(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), m = f16_at(b, 2), s = 0.0f;
    uint qh = u32_at(b, 4);
    for (uint j = 0; j < 16; j++) {
        uchar q = b[8 + j];
        uint lo = uint(q & 0x0F) | (((qh >> j) & 1u) << 4);
        uint hi = uint(q >> 4) | (((qh >> (j + 16)) & 1u) << 4);
        s += (float(lo) * d + m) * x[j] + (float(hi) * d + m) * x[j + 16];
    }
    return s;
}

inline float dot_q8_0(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    for (uint j = 0; j < 32; j++) s += float(as_type<char>(b[2 + j])) * x[j];
    return d * s;
}

// ---- K-quants (256-element super-blocks) ---------------------------------

inline float dot_q2_k(device const uchar* b, device const float* x) {
    device const uchar* scales = b;
    device const uchar* qs = b + 16;
    float d = f16_at(b, 80), dmin = f16_at(b, 82), s = 0.0f;
    for (uint half_ = 0; half_ < 2; half_++)
        for (uint shift = 0; shift < 4; shift++)
            for (uint l = 0; l < 32; l++) {
                uint e = half_ * 128 + shift * 32 + l;
                uchar sc = scales[e / 16];
                float q = float((qs[half_ * 32 + l] >> (2 * shift)) & 3);
                s += (d * float(sc & 0x0F) * q - dmin * float(sc >> 4)) * x[e];
            }
    return s;
}

inline float dot_q3_k(device const uchar* b, device const float* x) {
    device const uchar* hmask = b;
    device const uchar* qs = b + 32;
    device const uchar* sc = b + 96;
    float d = f16_at(b, 108), s = 0.0f;
    float scales[16];
    for (uint k = 0; k < 16; k++) {
        uint lo = (sc[k % 8] >> (4 * (k / 8))) & 0x0F;
        uint hi = (sc[8 + k % 4] >> (2 * (k / 4))) & 0x03;
        scales[k] = d * float(int(lo | (hi << 4)) - 32);
    }
    for (uint half_ = 0; half_ < 2; half_++)
        for (uint shift = 0; shift < 4; shift++)
            for (uint l = 0; l < 32; l++) {
                uint e = half_ * 128 + shift * 32 + l;
                int low = int((qs[half_ * 32 + l] >> (2 * shift)) & 3);
                // high bit stored inverted: set means "no -4 offset"
                int high = int((hmask[l] >> (e / 32)) & 1);
                int q = low - (high == 0 ? 4 : 0);
                s += scales[e / 16] * float(q) * x[e];
            }
    return s;
}

inline void scale_min_k4(device const uchar* q, thread uchar* sc, thread uchar* mn) {
    for (uint j = 0; j < 4; j++) {
        sc[j] = q[j] & 0x3F;
        mn[j] = q[4 + j] & 0x3F;
        sc[4 + j] = (q[8 + j] & 0x0F) | ((q[j] >> 2) & 0x30);
        mn[4 + j] = (q[8 + j] >> 4) | ((q[4 + j] >> 2) & 0x30);
    }
}

inline float dot_q4_k(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), dmin = f16_at(b, 2), s = 0.0f;
    uchar sc[8], mn[8];
    scale_min_k4(b + 4, sc, mn);
    device const uchar* qs = b + 16;
    for (uint sb = 0; sb < 8; sb++) {
        float scale = d * float(sc[sb]), mins = dmin * float(mn[sb]);
        uint group = sb / 2, shift = 4 * (sb % 2);
        for (uint l = 0; l < 32; l++) {
            uint q = (qs[group * 32 + l] >> shift) & 0x0F;
            s += (scale * float(q) - mins) * x[sb * 32 + l];
        }
    }
    return s;
}

inline float dot_q5_k(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), dmin = f16_at(b, 2), s = 0.0f;
    uchar sc[8], mn[8];
    scale_min_k4(b + 4, sc, mn);
    device const uchar* qh = b + 16;
    device const uchar* qs = b + 48;
    for (uint sb = 0; sb < 8; sb++) {
        float scale = d * float(sc[sb]), mins = dmin * float(mn[sb]);
        uint group = sb / 2, shift = 4 * (sb % 2);
        for (uint l = 0; l < 32; l++) {
            uint q = ((qs[group * 32 + l] >> shift) & 0x0F) | (((qh[l] >> sb) & 1) << 4);
            s += (scale * float(q) - mins) * x[sb * 32 + l];
        }
    }
    return s;
}

inline float dot_q6_k(device const uchar* b, device const float* x) {
    device const uchar* ql = b;
    device const uchar* qh = b + 128;
    device const uchar* scales = b + 192;
    float d = f16_at(b, 208), s = 0.0f;
    for (uint half_ = 0; half_ < 2; half_++)
        for (uint e_in = 0; e_in < 128; e_in++) {
            uint e = half_ * 128 + e_in;
            uint lo = (ql[half_ * 64 + e_in % 64] >> (4 * (e_in / 64))) & 0x0F;
            uint hi = (qh[half_ * 32 + e_in % 32] >> (2 * (e_in / 32))) & 0x03;
            int q = int(lo | (hi << 4)) - 32;
            s += d * float(as_type<char>(scales[e / 16])) * float(q) * x[e];
        }
    return s;
}

inline float dot_q8_k(device const uchar* b, device const float* x) {
    float d = as_type<float>(u32_at(b, 0)), s = 0.0f;
    for (uint j = 0; j < 256; j++) s += float(as_type<char>(b[4 + j])) * x[j];
    return d * s;
}

// ---- IQ formats ----------------------------------------------------------

constant char iq4_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float dot_iq4_nl(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    for (uint j = 0; j < 16; j++) {
        uchar q = b[2 + j];
        s += float(iq4_values[q & 0x0F]) * x[j] + float(iq4_values[q >> 4]) * x[j + 16];
    }
    return d * s;
}

inline float dot_iq4_xs(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    uint scales_h = u16_at(b, 2);
    device const uchar* scales_l = b + 4;
    device const uchar* qs = b + 8;
    for (uint sb = 0; sb < 8; sb++) {
        uint lo = (scales_l[sb / 2] >> (4 * (sb % 2))) & 0x0F;
        uint hi = (scales_h >> (2 * sb)) & 0x03;
        float dl = d * float(int(lo | (hi << 4)) - 32);
        for (uint j = 0; j < 16; j++) {
            uchar q = qs[sb * 16 + j];
            s += dl * (float(iq4_values[q & 0x0F]) * x[sb * 32 + j] +
                       float(iq4_values[q >> 4]) * x[sb * 32 + j + 16]);
        }
    }
    return s;
}

inline float dot_iq2_xxs(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    for (uint g = 0; g < 8; g++) {
        uint idx = u32_at(b, 2 + 8 * g), aux = u32_at(b, 6 + 8 * g);
        float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        for (uint k = 0; k < 4; k++) {
            ulong row = iq2xxs_grid[(idx >> (8 * k)) & 0xFF];
            uchar signs = ksigns_iq2xs[(aux >> (7 * k)) & 0x7F];
            for (uint j = 0; j < 8; j++) s += db * grid_byte(row, j) * sign_of(signs, j) * x[g * 32 + k * 8 + j];
        }
    }
    return s;
}

inline float dot_iq2_xs(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    device const uchar* scales = b + 66;
    for (uint i = 0; i < 32; i++) {
        uint q = u16_at(b, 2 + 2 * i);
        float db = d * (0.5f + float(nibble(scales, i / 2))) * 0.25f;
        ulong row = iq2xs_grid[q & 511];
        uchar signs = ksigns_iq2xs[q >> 9];
        for (uint j = 0; j < 8; j++) s += db * grid_byte(row, j) * sign_of(signs, j) * x[i * 8 + j];
    }
    return s;
}

inline float dot_iq2_s(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    device const uchar* qs = b + 2;
    device const uchar* signs = b + 34;
    device const uchar* qh = b + 66;
    device const uchar* scales = b + 74;
    for (uint i = 0; i < 32; i++) {
        uint high = (qh[i / 4] >> (2 * (i % 4))) & 0x03;
        ulong row = iq2s_grid[uint(qs[i]) | (high << 8)];
        float db = d * (0.5f + float(nibble(scales, i / 2))) * 0.25f;
        for (uint j = 0; j < 8; j++) s += db * grid_byte(row, j) * sign_of(signs[i], j) * x[i * 8 + j];
    }
    return s;
}

inline float dot_iq3_xxs(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    device const uchar* qs = b + 2;
    for (uint g = 0; g < 8; g++) {
        uint aux = u32_at(b, 66 + 4 * g);
        float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        for (uint k = 0; k < 4; k++) {
            uchar signs = ksigns_iq2xs[(aux >> (7 * k)) & 0x7F];
            for (uint h = 0; h < 2; h++) {
                ulong row = ulong(iq3xxs_grid[qs[g * 8 + k * 2 + h]]);
                for (uint j = 0; j < 4; j++) {
                    uint e = h * 4 + j;
                    s += db * grid_byte(row, j) * sign_of(signs, e) * x[g * 32 + k * 8 + e];
                }
            }
        }
    }
    return s;
}

inline float dot_iq3_s(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    device const uchar* qs = b + 2;
    device const uchar* qh = b + 66;
    device const uchar* signs = b + 74;
    device const uchar* scales = b + 106;
    for (uint g = 0; g < 8; g++) {
        float db = d * float(1 + 2 * nibble(scales, g));
        for (uint k = 0; k < 4; k++) {
            uchar sb = signs[g * 4 + k];
            for (uint h = 0; h < 2; h++) {
                uint i = g * 8 + k * 2 + h;
                uint high = (qh[i / 8] >> (i % 8)) & 1;
                ulong row = ulong(iq3s_grid[uint(qs[i]) | (high << 8)]);
                for (uint j = 0; j < 4; j++) {
                    uint e = h * 4 + j;
                    s += db * grid_byte(row, j) * sign_of(sb, e) * x[g * 32 + k * 8 + e];
                }
            }
        }
    }
    return s;
}

constant float IQ1_DELTA = 0.125f;

inline float dot_iq1_s(device const uchar* b, device const float* x) {
    float d = f16_at(b, 0), s = 0.0f;
    device const uchar* qs = b + 2;
    for (uint g = 0; g < 8; g++) {
        uint qh = u16_at(b, 34 + 2 * g);
        float dl = d * float(2 * ((qh >> 12) & 7) + 1);
        float delta = (qh & 0x8000) == 0 ? IQ1_DELTA : -IQ1_DELTA;
        for (uint k = 0; k < 4; k++) {
            uint idx = uint(qs[g * 4 + k]) | (((qh >> (3 * k)) & 7) << 8);
            ulong row = iq1s_grid[idx];
            for (uint j = 0; j < 8; j++) s += dl * (grid_i8(row, j) + delta) * x[g * 32 + k * 8 + j];
        }
    }
    return s;
}

inline float dot_iq1_m(device const uchar* b, device const float* x) {
    device const uchar* qs = b;
    device const uchar* qh = b + 32;
    uint sc[4] = {u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)};
    ushort d_bits = ushort(((sc[0] & 0xF000) >> 12) | ((sc[1] & 0xF000) >> 8) | ((sc[2] & 0xF000) >> 4) | (sc[3] & 0xF000));
    float d = float(as_type<half>(d_bits)), s = 0.0f;
    for (uint g = 0; g < 8; g++)
        for (uint h = 0; h < 2; h++) {
            uint si = g * 2 + h;
            float dl = d * float(2 * ((sc[si / 4] >> (3 * (si % 4))) & 7) + 1);
            for (uint k = 0; k < 2; k++) {
                uint i = g * 4 + h * 2 + k;
                uint bits = qh[i / 2] >> (4 * (i % 2));
                ulong row = iq1s_grid[uint(qs[i]) | ((bits & 7) << 8)];
                float delta = (bits & 0x08) == 0 ? IQ1_DELTA : -IQ1_DELTA;
                for (uint j = 0; j < 8; j++) s += dl * (grid_i8(row, j) + delta) * x[g * 32 + h * 16 + k * 8 + j];
            }
        }
    return s;
}

// ---- kernels ---------------------------------------------------------------

QUANT_MATVEC(matvec_f16, 1, 2, dot_f16)
QUANT_MATVEC(matvec_bf16, 1, 2, dot_bf16)
QUANT_MATVEC(matvec_q4_0, 32, 18, dot_q4_0)
QUANT_MATVEC(matvec_q4_1, 32, 20, dot_q4_1)
QUANT_MATVEC(matvec_q5_0, 32, 22, dot_q5_0)
QUANT_MATVEC(matvec_q5_1, 32, 24, dot_q5_1)
QUANT_MATVEC(matvec_q8_0, 32, 34, dot_q8_0)
QUANT_MATVEC(matvec_q2_k, 256, 84, dot_q2_k)
QUANT_MATVEC(matvec_q3_k, 256, 110, dot_q3_k)
QUANT_MATVEC(matvec_q4_k, 256, 144, dot_q4_k)
QUANT_MATVEC(matvec_q5_k, 256, 176, dot_q5_k)
QUANT_MATVEC(matvec_q6_k, 256, 210, dot_q6_k)
QUANT_MATVEC(matvec_q8_k, 256, 292, dot_q8_k)
QUANT_MATVEC(matvec_iq4_nl, 32, 18, dot_iq4_nl)
QUANT_MATVEC(matvec_iq4_xs, 256, 136, dot_iq4_xs)
QUANT_MATVEC(matvec_iq2_xxs, 256, 66, dot_iq2_xxs)
QUANT_MATVEC(matvec_iq2_xs, 256, 74, dot_iq2_xs)
QUANT_MATVEC(matvec_iq2_s, 256, 82, dot_iq2_s)
QUANT_MATVEC(matvec_iq3_xxs, 256, 98, dot_iq3_xxs)
QUANT_MATVEC(matvec_iq3_s, 256, 110, dot_iq3_s)
QUANT_MATVEC(matvec_iq1_s, 256, 50, dot_iq1_s)
QUANT_MATVEC(matvec_iq1_m, 256, 56, dot_iq1_m)
