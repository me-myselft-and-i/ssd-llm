//! GGUF tensor dequantization to f32.
//!
//! Block layouts follow llama.cpp's `ggml-quants.c` (`dequantize_row_*`) and
//! the `gguf` Python package's `quants.py`. The unit tests compare against
//! values produced by that package.
//!
//! Layout notes that are easy to get wrong:
//! - Within a 32-element group, the low nibbles of 16 bytes hold elements
//!   0..16 and the high nibbles hold elements 16..32. Elements are not
//!   interleaved as (2j, 2j+1).
//! - Q2_K stores `scales`, `qs`, then `d`, `dmin` at the end of the block;
//!   Q3_K and Q6_K also store `d` last. Q4_K and Q5_K store `d`, `dmin` first.

use crate::model::gguf::GgmlType;
use crate::model::iq_tables::*;
use anyhow::{bail, ensure, Result};

const QK_K: usize = 256;

#[inline]
fn f16(b: &[u8], off: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

/// Dequantize `n_elements` values of type `dtype` from `data`.
///
/// Fails for types that have no decoder, rather than returning zeros: a
/// model with silently zeroed weights produces fluent-looking garbage.
pub fn dequantize(data: &[u8], dtype: GgmlType, n_elements: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n_elements];
    dequantize_into(data, dtype, &mut out)?;
    Ok(out)
}

/// Dequantize `out.len()` values of type `dtype` from `data` into `out`.
pub fn dequantize_into(data: &[u8], dtype: GgmlType, out: &mut [f32]) -> Result<()> {
    let (block, size) = (dtype.block_size(), dtype.type_size());
    let decode = block_decoder(dtype)?;
    let n_elements = out.len();
    ensure!(
        n_elements.is_multiple_of(block),
        "{dtype:?} tensor has {n_elements} elements, not a multiple of the block size {block}"
    );
    let n_blocks = n_elements / block;
    ensure!(
        data.len() >= n_blocks * size,
        "{dtype:?} tensor data is {} bytes, expected {}",
        data.len(),
        n_blocks * size
    );
    // Blocks are independent: large tensors are decoded on several threads.
    // Plain float types are converted in one tight loop per chunk rather
    // than one call per value.
    let floats = float_decoder(dtype);
    crate::parallel::par_rows_by(out, block, n_elements * 4, |first, dst| {
        let src = &data[first * size..];
        if let Some(convert) = floats {
            convert(&src[..dst.len() * size], dst);
            return;
        }
        for (src, dst) in src.chunks_exact(size).zip(dst.chunks_exact_mut(block)) {
            decode(src, dst);
        }
    });
    Ok(())
}

/// Converts a run of F32, F16 or BF16 values.
fn float_decoder(dtype: GgmlType) -> Option<BlockDecoder> {
    Some(match dtype {
        GgmlType::F32 => |b, o| {
            for (o, b) in o.iter_mut().zip(b.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*b);
            }
        },
        GgmlType::F16 => |b, o| {
            for (o, b) in o.iter_mut().zip(b.as_chunks::<2>().0) {
                *o = half::f16::from_bits(u16::from_le_bytes(*b)).to_f32();
            }
        },
        GgmlType::BF16 => |b, o| {
            for (o, b) in o.iter_mut().zip(b.as_chunks::<2>().0) {
                *o = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16);
            }
        },
        _ => return None,
    })
}

/// Bytes occupied by `n_elements` values of `dtype` (a whole number of blocks).
pub fn row_bytes(dtype: GgmlType, n_elements: usize) -> usize {
    n_elements / dtype.block_size() * dtype.type_size()
}

type BlockDecoder = fn(&[u8], &mut [f32]);

fn block_decoder(dtype: GgmlType) -> Result<BlockDecoder> {
    Ok(match dtype {
        GgmlType::F32 => |b, o| o[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        GgmlType::F16 => |b, o| o[0] = f16(b, 0),
        GgmlType::BF16 => {
            |b, o| o[0] = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
        }
        GgmlType::Q4_0 => block_q4_0,
        GgmlType::Q4_1 => block_q4_1,
        GgmlType::Q5_0 => block_q5_0,
        GgmlType::Q5_1 => block_q5_1,
        GgmlType::Q8_0 => block_q8_0,
        GgmlType::Q2_0 => block_q2_0,
        GgmlType::Q2K => block_q2_k,
        GgmlType::Q3K => block_q3_k,
        GgmlType::Q4K => block_q4_k,
        GgmlType::Q5K => block_q5_k,
        GgmlType::Q6K => block_q6_k,
        GgmlType::Q8K => block_q8_k,
        GgmlType::IQ4NL => block_iq4_nl,
        GgmlType::IQ4XS => block_iq4_xs,
        GgmlType::IQ2XXS => block_iq2_xxs,
        GgmlType::IQ2XS => block_iq2_xs,
        GgmlType::IQ2S => block_iq2_s,
        GgmlType::IQ3XXS => block_iq3_xxs,
        GgmlType::IQ3S => block_iq3_s,
        GgmlType::IQ1S => block_iq1_s,
        GgmlType::IQ1M => block_iq1_m,
        other => bail!(
            "tensor type {other:?} is not supported yet; \
             use a GGUF file in another quantization (F16, BF16, Q*_0/1, Q*_K, IQ1..IQ4)"
        ),
    })
}

/// Q8_K (292 B, llama.cpp's internal activation format): d (f32), qs[256] (i8),
/// bsums[16] (i16, only used by integer dot products).
fn block_q8_k(b: &[u8], y: &mut [f32]) {
    let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    for j in 0..256 {
        y[j] = (b[4 + j] as i8) as f32 * d;
    }
}

/// Q2_0 (18 B, 64 elements): d (f16), qs[16] with four 2-bit codes per
/// byte, lowest bits first. y = (q - 1) * d, so codes mean -1, 0, +1, +2.
fn block_q2_0(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for (j, y) in y.iter_mut().enumerate().take(64) {
        let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 0x03;
        *y = (q as i32 - 1) as f32 * d;
    }
}

/// Q4_0: d (f16), qs[16]. y = (q - 8) * d
fn block_q4_0(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = ((q & 0x0F) as i32 - 8) as f32 * d;
        y[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
    }
}

/// Q4_1: d, m (f16), qs[16]. y = q * d + m
fn block_q4_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (f16(b, 0), f16(b, 2));
    for j in 0..16 {
        let q = b[4 + j];
        y[j] = (q & 0x0F) as f32 * d + m;
        y[j + 16] = (q >> 4) as f32 * d + m;
    }
}

/// Q5_0: d (f16), qh (u32 LE, bit i = 5th bit of element i), qs[16]. y = (q - 16) * d
fn block_q5_0(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    for j in 0..16 {
        let q = b[6 + j];
        let lo = (q & 0x0F) as u32 | (((qh >> j) & 1) << 4);
        let hi = (q >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
        y[j] = (lo as i32 - 16) as f32 * d;
        y[j + 16] = (hi as i32 - 16) as f32 * d;
    }
}

/// Q5_1: d, m (f16), qh (u32 LE), qs[16]. y = q * d + m
fn block_q5_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (f16(b, 0), f16(b, 2));
    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    for j in 0..16 {
        let q = b[8 + j];
        let lo = (q & 0x0F) as u32 | (((qh >> j) & 1) << 4);
        let hi = (q >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
        y[j] = lo as f32 * d + m;
        y[j + 16] = hi as f32 * d + m;
    }
}

/// Q8_0: d (f16), qs[32] (i8). y = q * d
fn block_q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for j in 0..32 {
        y[j] = (b[2 + j] as i8) as f32 * d;
    }
}

/// Q2_K (84 B): scales[16] (lo nibble scale, hi nibble min), qs[64], d, dmin.
fn block_q2_k(b: &[u8], y: &mut [f32]) {
    let (scales, qs) = (&b[0..16], &b[16..80]);
    let (d, dmin) = (f16(b, 80), f16(b, 82));
    for half in 0..2 {
        for shift in 0..4 {
            for l in 0..32 {
                let e = half * 128 + shift * 32 + l;
                let sc = scales[e / 16];
                let q = (qs[half * 32 + l] >> (2 * shift)) & 3;
                y[e] = d * (sc & 0x0F) as f32 * q as f32 - dmin * (sc >> 4) as f32;
            }
        }
    }
}

/// Q3_K (110 B): hmask[32], qs[64], scales[12] (16 × 6-bit signed), d.
fn block_q3_k(b: &[u8], y: &mut [f32]) {
    let (hmask, qs, sc) = (&b[0..32], &b[32..96], &b[96..108]);
    let d = f16(b, 108);
    let mut scales = [0.0f32; 16];
    for (k, s) in scales.iter_mut().enumerate() {
        let lo = (sc[k % 8] >> (4 * (k / 8))) & 0x0F;
        let hi = (sc[8 + k % 4] >> (2 * (k / 4))) & 0x03;
        *s = d * ((lo | (hi << 4)) as i32 - 32) as f32;
    }
    for half in 0..2 {
        for shift in 0..4 {
            for l in 0..32 {
                let e = half * 128 + shift * 32 + l;
                let low = ((qs[half * 32 + l] >> (2 * shift)) & 3) as i32;
                // The high bit is stored inverted: set means "no -4 offset".
                let high = (hmask[l] >> (e / 32)) & 1;
                let q = low - if high == 0 { 4 } else { 0 };
                y[e] = scales[e / 16] * q as f32;
            }
        }
    }
}

/// 6-bit scales and mins of Q4_K/Q5_K, packed in 12 bytes.
pub(crate) fn scale_min_k4(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for j in 0..4 {
        sc[j] = s[j] & 0x3F;
        mn[j] = s[4 + j] & 0x3F;
        sc[4 + j] = (s[8 + j] & 0x0F) | ((s[j] >> 2) & 0x30);
        mn[4 + j] = (s[8 + j] >> 4) | ((s[4 + j] >> 2) & 0x30);
    }
    (sc, mn)
}

/// Q4_K (144 B): d, dmin, scales[12], qs[128]. 8 sub-blocks of 32.
fn block_q4_k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (f16(b, 0), f16(b, 2));
    let (sc, mn) = scale_min_k4(&b[4..16]);
    let qs = &b[16..144];
    for sb in 0..8 {
        let (scale, min) = (d * sc[sb] as f32, dmin * mn[sb] as f32);
        let (group, shift) = (sb / 2, 4 * (sb % 2));
        for l in 0..32 {
            let q = (qs[group * 32 + l] >> shift) & 0x0F;
            y[sb * 32 + l] = scale * q as f32 - min;
        }
    }
}

/// Q5_K (176 B): d, dmin, scales[12], qh[32], qs[128].
fn block_q5_k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (f16(b, 0), f16(b, 2));
    let (sc, mn) = scale_min_k4(&b[4..16]);
    let (qh, qs) = (&b[16..48], &b[48..176]);
    for sb in 0..8 {
        let (scale, min) = (d * sc[sb] as f32, dmin * mn[sb] as f32);
        let (group, shift) = (sb / 2, 4 * (sb % 2));
        for l in 0..32 {
            let q = ((qs[group * 32 + l] >> shift) & 0x0F) | (((qh[l] >> sb) & 1) << 4);
            y[sb * 32 + l] = scale * q as f32 - min;
        }
    }
}

/// Q6_K (210 B): ql[128], qh[64], scales[16] (i8), d.
fn block_q6_k(b: &[u8], y: &mut [f32]) {
    let (ql, qh, scales) = (&b[0..128], &b[128..192], &b[192..208]);
    let d = f16(b, 208);
    for half in 0..2 {
        for e_in in 0..128 {
            let e = half * 128 + e_in;
            // low 4 bits: 64 bytes per half, low nibbles first, then high
            let lo = (ql[half * 64 + e_in % 64] >> (4 * (e_in / 64))) & 0x0F;
            // high 2 bits: 32 bytes per half, 4 shifts
            let hi = (qh[half * 32 + e_in % 32] >> (2 * (e_in / 32))) & 0x03;
            let q = (lo | (hi << 4)) as i32 - 32;
            y[e] = d * (scales[e / 16] as i8) as f32 * q as f32;
        }
    }
}

/// Non-linear 4-bit codebook shared by IQ4_NL and IQ4_XS.
const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// IQ4_NL (18 B): d, qs[16] (indices into `IQ4_VALUES`).
fn block_iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = d * IQ4_VALUES[(q & 0x0F) as usize] as f32;
        y[j + 16] = d * IQ4_VALUES[(q >> 4) as usize] as f32;
    }
}

/// IQ4_XS (136 B): d, scales_h (u16), scales_l[4], qs[128]. 8 sub-blocks of 32.
fn block_iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let scales_h = u16::from_le_bytes([b[2], b[3]]);
    let (scales_l, qs) = (&b[4..8], &b[8..136]);
    for sb in 0..8 {
        let lo = (scales_l[sb / 2] >> (4 * (sb % 2))) & 0x0F;
        let hi = ((scales_h >> (2 * sb)) & 0x03) as u8;
        let dl = d * ((lo | (hi << 4)) as i32 - 32) as f32;
        for j in 0..16 {
            let q = qs[sb * 16 + j];
            y[sb * 32 + j] = dl * IQ4_VALUES[(q & 0x0F) as usize] as f32;
            y[sb * 32 + j + 16] = dl * IQ4_VALUES[(q >> 4) as usize] as f32;
        }
    }
}

/// Byte `j` of a packed grid row.
#[inline]
fn grid_byte(row: u64, j: usize) -> f32 {
    ((row >> (8 * j)) & 0xFF) as f32
}

#[inline]
fn sign(bits: u8, j: usize) -> f32 {
    if bits & (1 << j) != 0 {
        -1.0
    } else {
        1.0
    }
}

#[inline]
fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// 4-bit sub-block scales of IQ2_XS/IQ2_S/IQ3_S: entry k is nibble k%2 of byte k/2.
#[inline]
fn nibble(bytes: &[u8], k: usize) -> u8 {
    (bytes[k / 2] >> (4 * (k % 2))) & 0x0F
}

/// IQ2_XXS (66 B): d, then 8 × (u32 grid indices, u32 signs+scale) per 32 elements.
fn block_iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for g in 0..8 {
        let (idx, aux) = (u32_at(b, 2 + 8 * g), u32_at(b, 6 + 8 * g));
        let db = d * (0.5 + (aux >> 28) as f32) * 0.25;
        for k in 0..4 {
            let row = IQ2XXS_GRID[((idx >> (8 * k)) & 0xFF) as usize];
            let signs = KSIGNS_IQ2XS[((aux >> (7 * k)) & 0x7F) as usize];
            for j in 0..8 {
                y[g * 32 + k * 8 + j] = db * grid_byte(row, j) * sign(signs, j);
            }
        }
    }
}

/// IQ2_XS (74 B): d, qs[32] (u16: 9-bit grid index, 7-bit sign index), scales[8].
fn block_iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let scales = &b[66..74];
    for i in 0..32 {
        let q = u16_at(b, 2 + 2 * i);
        let db = d * (0.5 + nibble(scales, i / 2) as f32) * 0.25;
        let row = IQ2XS_GRID[(q & 511) as usize];
        let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
        for j in 0..8 {
            y[i * 8 + j] = db * grid_byte(row, j) * sign(signs, j);
        }
    }
}

/// IQ2_S (82 B): d, qs[32], signs[32], qh[8] (2 high index bits each), scales[8].
fn block_iq2_s(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
    for i in 0..32 {
        let high = ((qh[i / 4] >> (2 * (i % 4))) & 0x03) as usize;
        let row = IQ2S_GRID[qs[i] as usize | (high << 8)];
        let db = d * (0.5 + nibble(scales, i / 2) as f32) * 0.25;
        for j in 0..8 {
            y[i * 8 + j] = db * grid_byte(row, j) * sign(signs[i], j);
        }
    }
}

/// IQ3_XXS (98 B): d, qs[64] (grid indices, 4 values each), 8 × u32 signs+scale.
fn block_iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let qs = &b[2..66];
    for g in 0..8 {
        let aux = u32_at(b, 66 + 4 * g);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for k in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * k)) & 0x7F) as usize];
            for h in 0..2 {
                let row = IQ3XXS_GRID[qs[g * 8 + k * 2 + h] as usize] as u64;
                for j in 0..4 {
                    let e = h * 4 + j;
                    y[g * 32 + k * 8 + e] = db * grid_byte(row, j) * sign(signs, e);
                }
            }
        }
    }
}

/// IQ3_S (110 B): d, qs[64], qh[8] (9th index bit), signs[32], scales[4].
fn block_iq3_s(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    for g in 0..8 {
        let db = d * (1 + 2 * nibble(scales, g) as u32) as f32;
        for k in 0..4 {
            let sb = signs[g * 4 + k];
            for h in 0..2 {
                let i = g * 8 + k * 2 + h;
                let high = ((qh[i / 8] >> (i % 8)) & 1) as usize;
                let row = IQ3S_GRID[qs[i] as usize | (high << 8)] as u64;
                for j in 0..4 {
                    let e = h * 4 + j;
                    y[g * 32 + k * 8 + e] = db * grid_byte(row, j) * sign(sb, e);
                }
            }
        }
    }
}

const IQ1_DELTA: f32 = 0.125;

/// IQ1 grid entries are signed bytes (-1, 0, 1).
#[inline]
fn grid_i8(row: u64, j: usize) -> f32 {
    ((row >> (8 * j)) as u8 as i8) as f32
}

/// IQ1_S (50 B): d, qs[32] (low 8 index bits), qh[8] (u16: 3 index bits × 4, 3-bit scale, delta sign).
fn block_iq1_s(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let qs = &b[2..34];
    for g in 0..8 {
        let qh = u16_at(b, 34 + 2 * g);
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 == 0 {
            IQ1_DELTA
        } else {
            -IQ1_DELTA
        };
        for k in 0..4 {
            let idx = qs[g * 4 + k] as usize | ((((qh >> (3 * k)) & 7) as usize) << 8);
            let row = IQ1S_GRID[idx];
            for j in 0..8 {
                y[g * 32 + k * 8 + j] = dl * (grid_i8(row, j) + delta);
            }
        }
    }
}

/// IQ1_M (56 B): qs[32], qh[16] (2 × (3 index bits + delta sign) per byte),
/// scales[8] (4 × u16: four 3-bit scales each, plus 4 bits of the f16 `d`).
fn block_iq1_m(b: &[u8], y: &mut [f32]) {
    let (qs, qh) = (&b[0..32], &b[32..48]);
    let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
    let d_bits =
        (sc[0] & 0xF000) >> 12 | (sc[1] & 0xF000) >> 8 | (sc[2] & 0xF000) >> 4 | (sc[3] & 0xF000);
    let d = half::f16::from_bits(d_bits).to_f32();
    for g in 0..8 {
        for h in 0..2 {
            let s = g * 2 + h;
            let dl = d * (2 * ((sc[s / 4] >> (3 * (s % 4))) & 7) + 1) as f32;
            for k in 0..2 {
                let i = g * 4 + h * 2 + k;
                let bits = qh[i / 2] >> (4 * (i % 2));
                let row = IQ1S_GRID[qs[i] as usize | (((bits & 7) as usize) << 8)];
                let delta = if bits & 0x08 == 0 {
                    IQ1_DELTA
                } else {
                    -IQ1_DELTA
                };
                for j in 0..8 {
                    y[g * 32 + h * 16 + k * 8 + j] = dl * (grid_i8(row, j) + delta);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "dequant_fixtures.rs"]
pub(crate) mod fixtures;

/// Test helpers shared with the quantized matvec tests.
#[cfg(test)]
pub(crate) mod test_util {
    use super::fixtures::Fixture;
    use crate::model::gguf::GgmlType;

    pub fn ggml_type(name: &str) -> GgmlType {
        (0..=30)
            .map(GgmlType::from_u32)
            .find(|t| format!("{t:?}") == name)
            .unwrap_or_else(|| panic!("no GgmlType named {name}"))
    }

    pub fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// A `rows × fixture.n_elements` matrix whose row r is the fixture's
    /// blocks rotated left by r, plus an input vector.
    pub fn matrix(f: &Fixture, rows: usize) -> (GgmlType, Vec<u8>, Vec<f32>, usize) {
        let t = ggml_type(f.dtype);
        let bytes = hex(f.bytes);
        let size = t.type_size();
        let blocks: Vec<&[u8]> = bytes.chunks_exact(size).collect();
        let mut w = Vec::new();
        for r in 0..rows {
            for i in 0..blocks.len() {
                w.extend_from_slice(blocks[(i + r) % blocks.len()]);
            }
        }
        let x = (0..f.n_elements)
            .map(|i| ((i * 37 % 101) as f32 / 101.0) - 0.4)
            .collect();
        (t, w, x, f.n_elements)
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{BLOCK_SIZES, FIXTURES};
    use super::test_util::{ggml_type, hex};
    use super::*;

    #[test]
    fn test_matches_llama_cpp_reference() {
        for f in FIXTURES {
            let t = ggml_type(f.dtype);
            let y = dequantize(&hex(f.bytes), t, f.n_elements)
                .unwrap_or_else(|e| panic!("{}: {e}", f.dtype));
            assert_eq!(y.len(), f.n_elements, "{}", f.dtype);

            let tol = |want: f64| 1e-5 + 1e-5 * want.abs();
            let sum: f64 = y.iter().map(|&v| v as f64).sum();
            let weighted: f64 = y
                .iter()
                .enumerate()
                .map(|(i, &v)| (i + 1) as f64 * v as f64)
                .sum();
            assert!(
                (sum - f.sum).abs() <= tol(f.sum) * f.n_elements as f64,
                "{}: sum {sum} vs {}",
                f.dtype,
                f.sum
            );
            assert!(
                (weighted - f.weighted_sum).abs() <= tol(f.weighted_sum) * f.n_elements as f64,
                "{}: element order differs (weighted sum {weighted} vs {})",
                f.dtype,
                f.weighted_sum
            );
            for (k, &want) in f.every_13th.iter().enumerate() {
                let got = y[k * 13];
                assert!(
                    (got - want).abs() <= 1e-6 + 1e-6 * want.abs(),
                    "{}: element {} = {got}, reference {want}",
                    f.dtype,
                    k * 13
                );
            }
        }
    }

    #[test]
    fn test_block_sizes_match_llama_cpp() {
        for &(name, block, size) in BLOCK_SIZES {
            let t = ggml_type(name);
            assert_eq!((t.block_size(), t.type_size()), (block, size), "{name}");
        }
    }

    #[test]
    fn test_float_types_convert_every_value() {
        // Integers in -128..128 times powers of two: at most 8 significant
        // bits, exact in all three types.
        let want: Vec<f32> = (0..1000)
            .map(|i| ((i % 256) as f32 - 128.0) * 2f32.powi(i / 256 - 2))
            .collect();
        let f32s: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16s: Vec<u8> = want
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let bf16s: Vec<u8> = want
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        for (dtype, data) in [
            (GgmlType::F32, &f32s),
            (GgmlType::F16, &f16s),
            (GgmlType::BF16, &bf16s),
        ] {
            assert_eq!(dequantize(data, dtype, 1000).unwrap(), want, "{dtype:?}");
            // A part, as a matrix row is decoded.
            assert_eq!(dequantize(data, dtype, 7).unwrap(), want[..7], "{dtype:?}");
        }
    }

    #[test]
    fn test_q2_0_codes_low_bits_first() {
        // d = 2.0; byte 0xE4 = 0b11_10_01_00 holds codes 0, 1, 2, 3 for
        // elements 0..4, which mean -1, 0, +1, +2.
        let mut b = vec![0x00, 0x40];
        b.extend([0xE4u8; 15]);
        b.push(0x1B); // reversed: codes 3, 2, 1, 0
        let y = dequantize(&b, GgmlType::Q2_0, 64).unwrap();
        assert_eq!(GgmlType::Q2_0.type_size(), 18);
        assert_eq!(&y[..4], &[-2.0, 0.0, 2.0, 4.0]);
        assert_eq!(&y[56..60], &[-2.0, 0.0, 2.0, 4.0]);
        assert_eq!(&y[60..], &[4.0, 2.0, 0.0, -2.0]);
    }

    #[test]
    fn test_q4_0_nibble_order() {
        // d = 1.0; byte j = (hi << 4) | lo with lo = j, hi = 15 - j.
        let mut b = vec![0x00, 0x3C];
        b.extend((0..16u8).map(|j| ((15 - j) << 4) | j));
        let y = dequantize(&b, GgmlType::Q4_0, 32).unwrap();
        for j in 0..16 {
            assert_eq!(
                y[j],
                j as f32 - 8.0,
                "element {j} comes from the low nibble"
            );
            assert_eq!(
                y[j + 16],
                (15 - j) as f32 - 8.0,
                "element {} from the high nibble",
                j + 16
            );
        }
    }

    #[test]
    fn test_unsupported_type_is_an_error_not_zeros() {
        let err = dequantize(&[0u8; 40], GgmlType::Q8_1, 32).unwrap_err();
        assert!(err.to_string().contains("not supported"), "{err}");
    }

    #[test]
    fn test_q8_k() {
        // Not a file format (no gguf reference); layout per ggml-common.h block_q8_K.
        let mut b = 0.5f32.to_le_bytes().to_vec();
        b.extend((0..256).map(|j| (j as i8).wrapping_sub(100) as u8));
        b.extend([0u8; 32]);
        let y = dequantize(&b, GgmlType::Q8K, 256).unwrap();
        for (j, v) in y.iter().enumerate() {
            assert_eq!(*v, ((j as i8).wrapping_sub(100)) as f32 * 0.5);
        }
    }

    #[test]
    fn test_short_data_and_partial_blocks_are_errors() {
        assert!(dequantize(&[0u8; 100], GgmlType::Q4K, 256).is_err());
        assert!(dequantize(&[0u8; 144], GgmlType::Q4K, 200).is_err());
    }
}
