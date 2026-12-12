//! Dot products computed straight from quantized rows, without decoding the
//! row into an f32 buffer first. For the K-quant formats large models are
//! stored in, decoding dominates the cost of a matrix-vector product.
//!
//! The kernels are written with AVX2 intrinsics and chosen at runtime (the
//! default x86-64 target only allows SSE2). Elsewhere `dot` declines and
//! callers decode the row instead: a portable version of these kernels was
//! measured slower than that.

use crate::model::gguf::GgmlType;

/// An input vector plus what the kernels precompute from it once: the sum
/// of each 32-value sub-block (Q4_K's per-sub-block minimums multiply it).
pub struct Prepared<'a> {
    x: &'a [f32],
    sums32: Vec<f32>,
}

impl<'a> Prepared<'a> {
    pub fn new(x: &'a [f32]) -> Self {
        Self {
            x,
            sums32: x.chunks(32).map(|c| c.iter().sum()).collect(),
        }
    }
}

/// Whether `dot` has a kernel for `dtype` on this CPU.
pub fn supports(dtype: GgmlType) -> bool {
    matches!(dtype, GgmlType::Q4K | GgmlType::Q6K) && has_avx2()
}

/// `row · x` for one row of `dtype` covering `x.len()` values (a whole
/// number of 256-value blocks), or `None` if there is no kernel for the type
/// on this CPU.
pub fn dot(dtype: GgmlType, row: &[u8], p: &Prepared) -> Option<f32> {
    if !supports(dtype) || !p.x.len().is_multiple_of(256) {
        return None;
    }
    let blocks = p.x.len() / 256;
    #[cfg(target_arch = "x86_64")]
    {
        match dtype {
            GgmlType::Q4K => {
                assert!(row.len() >= blocks * 144);
                // SAFETY: AVX2/FMA are present (`supports`), `row` holds
                // `blocks` Q4_K blocks and x / sums32 cover them.
                return Some(unsafe { avx2::q4k(&row[..blocks * 144], p.x, &p.sums32) });
            }
            GgmlType::Q6K => {
                assert!(row.len() >= blocks * 210);
                // SAFETY: as above, for `blocks` Q6_K blocks.
                return Some(unsafe { avx2::q6k(&row[..blocks * 210], p.x) });
            }
            _ => {}
        }
    }
    let _ = (row, blocks);
    None
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVX2.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

fn f16_at(b: &[u8], off: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::f16_at;
    use crate::model::dequant::scale_min_k4;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// 8 bytes at `p` as 8 i32 lanes.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bytes8(p: *const u8) -> __m256i {
        // SAFETY: the caller guarantees 8 readable bytes at `p`.
        unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)) }
    }

    /// Q4_K block (144 B): d, dmin, 12 bytes of 6-bit scales/mins, 128 bytes
    /// of nibbles. Byte group g (32 bytes) holds sub-block 2g in its low
    /// nibbles and 2g+1 in its high nibbles; value = d·scale·q − dmin·min.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `row` is whole Q4_K blocks and `x`,
    /// `sums32` cover 256 and 8 values per block.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q4k(row: &[u8], x: &[f32], sums32: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mut mins = 0.0f32;
        let low = _mm256_set1_epi32(0x0F);
        for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
            let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
            let (sc, mn) = scale_min_k4(&b[4..16]);
            let xb = &x[bi * 256..][..256];
            for g in 0..4 {
                let q = &b[16 + g * 32..][..32];
                let (mut a_lo, mut a_hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                for c in 0..4 {
                    // SAFETY: q has 32 bytes, xb 256 values; offsets stay inside.
                    unsafe {
                        let v = bytes8(q.as_ptr().add(c * 8));
                        let lo = _mm256_cvtepi32_ps(_mm256_and_si256(v, low));
                        let hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4));
                        let x_lo = _mm256_loadu_ps(xb.as_ptr().add(64 * g + c * 8));
                        let x_hi = _mm256_loadu_ps(xb.as_ptr().add(64 * g + 32 + c * 8));
                        a_lo = _mm256_fmadd_ps(lo, x_lo, a_lo);
                        a_hi = _mm256_fmadd_ps(hi, x_hi, a_hi);
                    }
                }
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[2 * g] as f32), a_lo, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[2 * g + 1] as f32), a_hi, acc);
                let s = &sums32[bi * 8 + 2 * g..];
                mins += dmin * (mn[2 * g] as f32 * s[0] + mn[2 * g + 1] as f32 * s[1]);
            }
        }
        hsum(acc) - mins
    }

    /// Q6_K block (210 B): ql[128] low nibbles, qh[64] high 2-bit pairs, 16
    /// signed 8-bit scales (one per 16 values), d. Each half of 128 values
    /// has four quarters of 32: quarter j takes its low nibble from
    /// ql[(j & 1)·32 + l] shifted by 4·(j >> 1), and its high bits from
    /// qh[l] shifted by 2·j. Value = d·scale·(q − 32).
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `row` is whole Q6_K blocks and `x`
    /// covers 256 values per block.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q6k(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let (m4, m2, off) = (
            _mm256_set1_epi32(0x0F),
            _mm256_set1_epi32(0x03),
            _mm256_set1_epi32(32),
        );
        for (bi, b) in row.as_chunks::<210>().0.iter().enumerate() {
            let d = f16_at(b, 208);
            let scales = &b[192..208];
            for half in 0..2 {
                let ql = &b[half * 64..][..64];
                let qh = &b[128 + half * 32..][..32];
                for j in 0..4 {
                    let lo_bytes = &ql[(j & 1) * 32..][..32];
                    let lo_shift = _mm_cvtsi32_si128(4 * (j as i32 >> 1));
                    let hi_shift = _mm_cvtsi32_si128(2 * j as i32);
                    let xq = &x[bi * 256 + half * 128 + j * 32..][..32];
                    for part in 0..2 {
                        let mut a = _mm256_setzero_ps();
                        for c in 0..2 {
                            let l = part * 16 + c * 8;
                            // SAFETY: lo_bytes and qh have 32 bytes, xq 32
                            // values; l + 8 <= 32.
                            unsafe {
                                let lo = _mm256_and_si256(
                                    _mm256_srl_epi32(bytes8(lo_bytes.as_ptr().add(l)), lo_shift),
                                    m4,
                                );
                                let hi = _mm256_and_si256(
                                    _mm256_srl_epi32(bytes8(qh.as_ptr().add(l)), hi_shift),
                                    m2,
                                );
                                let q = _mm256_sub_epi32(
                                    _mm256_or_si256(lo, _mm256_slli_epi32(hi, 4)),
                                    off,
                                );
                                let xv = _mm256_loadu_ps(xq.as_ptr().add(l));
                                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), xv, a);
                            }
                        }
                        let s = d * scales[half * 8 + j * 2 + part] as i8 as f32;
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(s), a, acc);
                    }
                }
            }
        }
        hsum(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dequant::fixtures::FIXTURES;
    use crate::model::dequant::test_util::matrix;
    use crate::model::dequant::{dequantize, row_bytes};

    /// Fused dots must match decoding the row and taking the dot product, on
    /// blocks quantized by llama.cpp's reference implementation.
    #[test]
    fn test_fused_dot_matches_dequantize_then_dot() {
        if !supports(GgmlType::Q4K) {
            eprintln!("skipping: no AVX2 on this CPU");
            return;
        }
        let mut checked = 0;
        for f in FIXTURES.iter().filter(|f| matches!(f.dtype, "Q4K" | "Q6K")) {
            let (dtype, w, x, cols) = matrix(f, 3);
            let rb = row_bytes(dtype, cols);
            let p = Prepared::new(&x);
            for r in 0..3 {
                let row = &w[r * rb..(r + 1) * rb];
                let want: f32 = dequantize(row, dtype, cols)
                    .unwrap()
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum();
                let got = dot(dtype, row, &p).unwrap();
                let tol = 1e-4 * want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= tol,
                    "{dtype:?} row {r}: {got} vs {want}"
                );
                checked += 1;
            }
        }
        assert!(checked >= 6, "expected Q4_K and Q6_K fixtures");
    }

    #[test]
    fn test_unsupported_types_decline() {
        let x = [0.0f32; 256];
        assert!(dot(GgmlType::Q8_0, &[0; 272], &Prepared::new(&x)).is_none());
        assert!(!supports(GgmlType::F32));
    }
}
