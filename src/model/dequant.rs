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
    let (block, size) = (dtype.block_size(), dtype.type_size());
    let decode: fn(&[u8], &mut [f32]) = match dtype {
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
        GgmlType::Q2K => block_q2_k,
        GgmlType::Q3K => block_q3_k,
        GgmlType::Q4K => block_q4_k,
        GgmlType::Q5K => block_q5_k,
        GgmlType::Q6K => block_q6_k,
        GgmlType::IQ4NL => block_iq4_nl,
        GgmlType::IQ4XS => block_iq4_xs,
        other => bail!(
            "tensor type {other:?} is not supported yet; \
             use a GGUF file quantized as F16, BF16, Q8_0, Q4_0/1, Q5_0/1, Q2_K..Q6_K or IQ4_NL/XS"
        ),
    };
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
    let mut out = vec![0.0f32; n_elements];
    for (src, dst) in data.chunks_exact(size).zip(out.chunks_exact_mut(block)) {
        decode(src, dst);
    }
    Ok(out)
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
fn scale_min_k4(s: &[u8]) -> ([u8; 8], [u8; 8]) {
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

#[cfg(test)]
#[path = "dequant_fixtures.rs"]
mod fixtures;

#[cfg(test)]
mod tests {
    use super::fixtures::{BLOCK_SIZES, FIXTURES};
    use super::*;

    fn ggml_type(name: &str) -> GgmlType {
        (0..=30)
            .map(GgmlType::from_u32)
            .find(|t| format!("{t:?}") == name)
            .unwrap_or_else(|| panic!("no GgmlType named {name}"))
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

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
        let err = dequantize(&[0u8; 66], GgmlType::IQ2XXS, 256).unwrap_err();
        assert!(err.to_string().contains("not supported"), "{err}");
    }

    #[test]
    fn test_short_data_and_partial_blocks_are_errors() {
        assert!(dequantize(&[0u8; 100], GgmlType::Q4K, 256).is_err());
        assert!(dequantize(&[0u8; 144], GgmlType::Q4K, 200).is_err());
    }
}
