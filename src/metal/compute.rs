//! Metal Compute Pipeline for Apple Silicon GPU acceleration
//!
//! Provides GPU-accelerated matrix operations using Metal compute shaders.
//! Falls back to optimized CPU SIMD paths when Metal is unavailable or for small tensors.
//!
//! v1.14: Added Q3_K and Q5_K dequantization (CPU + Metal GPU shaders).
//! v0.3: Added Metal shader compilation, GPU dispatch for matvec/rmsnorm/softmax,
//!       and quantized Q4_0/Q8_0 on-GPU dequant+matmul kernels.

use crate::cuda::CudaGpu;
use crate::metal::gpu::MetalGpu;
use crate::model::gguf::GgmlType;
use tracing::{debug, info, warn};

/// Threshold below which CPU is faster than GPU dispatch overhead
const GPU_DISPATCH_THRESHOLD: usize = 4096;

/// Metal compute context for GPU-accelerated operations
pub struct MetalCompute {
    available: bool,
    /// Pre-compiled shader library path
    shader_lib: Option<String>,
    /// Real Metal GPU context (v0.4)
    gpu: Option<MetalGpu>,
    /// NVIDIA CUDA backend, used when Metal is absent (Windows/Linux).
    cuda: Option<&'static CudaGpu>,
}

unsafe impl Send for MetalCompute {}
unsafe impl Sync for MetalCompute {}

impl MetalCompute {
    /// Process-wide compute context, created on first use. Creating one is
    /// expensive on macOS (it probes the GPU and compiles shaders), so the
    /// inference loops use this instead of `new()` per token.
    pub fn shared() -> Option<&'static MetalCompute> {
        static SHARED: std::sync::OnceLock<Option<MetalCompute>> = std::sync::OnceLock::new();
        SHARED.get_or_init(Self::new).as_ref()
    }

    /// Check if Metal is available on this system
    pub fn is_available() -> bool {
        #[cfg(target_os = "macos")]
        {
            std::process::Command::new("system_profiler")
                .arg("SPDisplaysDataType")
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).contains("Metal"))
                .unwrap_or(false)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// Create a compute context: Metal on macOS, otherwise the CUDA backend
    /// when an NVIDIA GPU is usable. `None` means CPU only.
    pub fn new() -> Option<Self> {
        if !Self::is_available() {
            if let Some(cuda) = CudaGpu::global() {
                return Some(Self {
                    available: false,
                    shader_lib: None,
                    gpu: None,
                    cuda: Some(cuda),
                });
            }
            warn!("Metal not available, falling back to CPU");
            return None;
        }

        // Try to compile Metal shaders
        let shader_lib = Self::compile_shaders();

        // Try to initialize real GPU dispatch via metal-rs
        let gpu = MetalGpu::new();
        if gpu.is_some() {
            info!("Metal GPU acceleration ready (metal-rs pipelines compiled)");
        } else if shader_lib.is_some() {
            info!("Metal GPU acceleration ready (shaders compiled, CPU dispatch)");
        } else {
            info!("Metal GPU available (using CPU SIMD)");
        }

        Some(Self {
            available: true,
            shader_lib,
            gpu,
            cuda: None,
        })
    }

    /// Compile Metal shaders to a .metallib
    fn compile_shaders() -> Option<String> {
        let shader_src = crate::metal::gpu::shader_source();
        let tmp_dir = std::env::temp_dir().join("ssd-llm-metal");
        let _ = std::fs::create_dir_all(&tmp_dir);

        let metal_path = tmp_dir.join("kernels.metal");
        let air_path = tmp_dir.join("kernels.air");
        let lib_path = tmp_dir.join("kernels.metallib");

        // Write shader source
        if std::fs::write(&metal_path, shader_src).is_err() {
            return None;
        }

        // Compile to .air (Metal IR)
        let status = std::process::Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-c",
                metal_path.to_str()?,
                "-o",
                air_path.to_str()?,
            ])
            .output();

        match status {
            Ok(output) if output.status.success() => {
                debug!("Metal shaders compiled to AIR");
            }
            Ok(output) => {
                warn!(
                    "Metal shader compilation failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                return None;
            }
            Err(e) => {
                warn!("xcrun not found: {}", e);
                return None;
            }
        }

        // Link to .metallib
        let status = std::process::Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metallib",
                air_path.to_str()?,
                "-o",
                lib_path.to_str()?,
            ])
            .output();

        match status {
            Ok(output) if output.status.success() => {
                info!("Metal shader library built: {}", lib_path.display());
                Some(lib_path.to_string_lossy().to_string())
            }
            _ => None,
        }
    }

    /// Check if GPU dispatch is beneficial for this operation size
    pub fn should_use_gpu(&self, elements: usize) -> bool {
        self.available && self.shader_lib.is_some() && elements >= GPU_DISPATCH_THRESHOLD
    }

    /// GPU-accelerated matrix-vector multiply (falls back to SIMD CPU)
    pub fn matvec_f32(&self, w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        #[cfg(target_os = "macos")]
        if let Some(ref gpu) = self.gpu {
            if gpu.should_dispatch(out_dim * in_dim) {
                return gpu.matvec_f32(w, x, out_dim, in_dim);
            }
        }
        self.matvec_f32_offload(w, x, out_dim, in_dim)
    }

    /// Batched projection for prefill (see [`matmul_f32_cpu`]): CUDA when
    /// active and the weight fits in VRAM, multi-threaded CPU otherwise.
    pub fn matmul_f32(
        &self,
        w: &[f32],
        xs: &[f32],
        n_tok: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Vec<f32> {
        if let Some(cuda) = self.cuda {
            if let Some(y) = cuda.matmul_f32(w, xs, n_tok, out_dim, in_dim) {
                return y;
            }
        }
        matmul_f32_cpu(w, xs, n_tok, out_dim, in_dim)
    }

    /// Batched SwiGLU FFN for prefill; `xs` and the result are token-major
    /// n_tok × n_embd.
    pub fn feed_forward_batched_f32(
        &self,
        xs: &[f32],
        n_tok: usize,
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        n_embd: usize,
    ) -> Vec<f32> {
        if let Some(cuda) = self.cuda {
            if let Some(y) = cuda.feed_forward_batched_f32(xs, n_tok, w_gate, w_up, w_down, n_embd)
            {
                return y;
            }
        }
        feed_forward_batched_f32_cpu(xs, n_tok, w_gate, w_up, w_down, n_embd)
    }

    /// Matrix-vector multiply on a discrete GPU (CUDA) when one is active and
    /// the weight can be kept resident in VRAM; CPU SIMD otherwise. Never uses
    /// Metal, so callers that were CPU-only on macOS stay CPU-only there.
    pub fn matvec_f32_offload(
        &self,
        w: &[f32],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Vec<f32> {
        if let Some(cuda) = self.cuda {
            if let Some(y) = cuda.matvec_f32(w, x, out_dim, in_dim) {
                return y;
            }
        }
        matvec_f32_simd(w, x, out_dim, in_dim)
    }

    /// Quantized matrix-vector multiply: Metal kernel when available and the
    /// matrix is large enough, otherwise the CPU decoder. Supports every type
    /// `model::dequant` can decode.
    pub fn matvec_quantized(
        &self,
        w_raw: &[u8],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        dtype: GgmlType,
    ) -> anyhow::Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(ref gpu) = self.gpu {
            if gpu.should_dispatch(out_dim * in_dim) {
                if let Some(y) = gpu.matvec_quantized(dtype, w_raw, x, out_dim, in_dim) {
                    return Ok(y);
                }
            }
        }
        matvec_quantized_cpu(w_raw, x, out_dim, in_dim, dtype)
    }

    pub fn rmsnorm_f32(&self, x: &mut [f32], weight: &[f32], eps: f32) {
        #[cfg(target_os = "macos")]
        if let Some(ref gpu) = self.gpu {
            if gpu.should_dispatch(x.len()) {
                gpu.rmsnorm_f32(x, weight, eps);
                return;
            }
        }
        rmsnorm_f32_fast(x, weight, eps);
    }

    pub fn softmax_f32(&self, x: &mut [f32]) {
        #[cfg(target_os = "macos")]
        if let Some(ref gpu) = self.gpu {
            if gpu.should_dispatch(x.len()) {
                gpu.softmax_f32(x);
                return;
            }
        }
        softmax_f32_fast(x);
    }

    /// GPU-accelerated flash attention: fused QK scoring + online softmax + V accumulation
    /// Returns attention output [n_head × head_dim] computed entirely on GPU.
    pub fn flash_attention_f32(
        &self,
        q_heads: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        seq_len: usize,
        window_start: usize,
        window_end: usize,
    ) -> Option<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(ref gpu) = self.gpu {
            // Only dispatch to GPU if sequence length justifies the overhead
            if seq_len >= 4 {
                return Some(gpu.flash_attention_f32(
                    q_heads,
                    k_cache,
                    v_cache,
                    n_head,
                    n_head_kv,
                    head_dim,
                    seq_len,
                    window_start,
                    window_end,
                ));
            }
        }
        let _ = (
            q_heads,
            k_cache,
            v_cache,
            n_head,
            n_head_kv,
            head_dim,
            seq_len,
            window_start,
            window_end,
        );
        None
    }

    /// Whether GPU dispatch is active (Metal or CUDA)
    pub fn has_gpu(&self) -> bool {
        self.gpu.is_some() || self.cuda.is_some()
    }

    /// The CUDA backend, if this context uses one.
    pub fn cuda(&self) -> Option<&'static CudaGpu> {
        self.cuda
    }

    /// Get path to compiled shader library
    pub fn shader_library_path(&self) -> Option<&str> {
        self.shader_lib.as_deref()
    }

    /// Fused QKV projection: compute Q, K, V in a single GPU dispatch.
    /// Falls back to 3 separate CPU matvecs when GPU is unavailable or tensors are small.
    /// Returns (Q, K, V) vectors.
    pub fn fused_qkv_f32(
        &self,
        wq: &[f32],
        wk: &[f32],
        wv: &[f32],
        x: &[f32],
        q_dim: usize,
        kv_dim: usize,
        n_embd: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        #[cfg(target_os = "macos")]
        {
            if let Some(gpu) = &self.gpu {
                return gpu.fused_qkv_f32(wq, wk, wv, x, q_dim, kv_dim, n_embd);
            }
        }
        if let Some(cuda) = self.cuda {
            if let Some(qkv) = cuda.qkv_f32(wq, wk, wv, x, q_dim, kv_dim, n_embd) {
                return qkv;
            }
        }
        // CPU fallback
        fused_qkv_f32_cpu(wq, wk, wv, x, q_dim, kv_dim, n_embd)
    }

    /// Fused QKV projection + RoPE. Returns (Q_rope, K_rope, V).
    /// GPU path computes projection and RoPE in a single dispatch.
    /// CPU fallback does projection + separate RoPE application.
    pub fn fused_qkv_rope_f32(
        &self,
        wq: &[f32],
        wk: &[f32],
        wv: &[f32],
        x: &[f32],
        q_dim: usize,
        kv_dim: usize,
        n_embd: usize,
        head_dim: usize,
        position: usize,
        theta_base: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        #[cfg(target_os = "macos")]
        {
            if let Some(gpu) = &self.gpu {
                return gpu.fused_qkv_rope_f32(
                    wq, wk, wv, x, q_dim, kv_dim, n_embd, head_dim, position, theta_base,
                );
            }
        }
        if let Some(cuda) = self.cuda {
            // Projections on the GPU; RoPE is a few KB of work, done on the CPU.
            if let Some((mut q, mut k, v)) = cuda.qkv_f32(wq, wk, wv, x, q_dim, kv_dim, n_embd) {
                rope_f32_multi_head(&mut q, head_dim, q_dim / head_dim, position, theta_base);
                rope_f32_multi_head(&mut k, head_dim, kv_dim / head_dim, position, theta_base);
                return (q, k, v);
            }
        }
        // CPU fallback
        fused_qkv_rope_f32_cpu(
            wq, wk, wv, x, q_dim, kv_dim, n_embd, head_dim, position, theta_base,
        )
    }

    /// Fused post-attention residual add + FFN RMSNorm.
    ///
    /// Performs `hidden += attn_output` then returns `rmsnorm(hidden, weight)`.
    /// GPU: two Metal dispatches. CPU: in-place add + norm + clone.
    /// Eliminates the hidden_state clone and a separate RMSNorm call per layer.
    pub fn fused_post_attn_norm_f32(
        &self,
        hidden: &mut [f32],
        attn_output: &[f32],
        norm_weight: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        #[cfg(target_os = "macos")]
        if let Some(ref gpu) = self.gpu {
            if gpu.should_dispatch(hidden.len()) {
                return gpu.fused_post_attn_norm_f32(hidden, attn_output, norm_weight, eps);
            }
        }
        // CPU fallback
        fused_post_attn_norm_f32_cpu(hidden, attn_output, norm_weight, eps)
    }

    /// Fused RMSNorm + Output Projection: logits = W_out × rmsnorm(hidden_state)
    /// GPU path computes inv_rms then fused norm+matmul in two back-to-back dispatches.
    /// CPU fallback normalizes in-place then does standard matvec.
    pub fn fused_rmsnorm_linear_f32(
        &self,
        x: &[f32],
        norm_weight: &[f32],
        out_weight: &[f32],
        vocab_size: usize,
        n_embd: usize,
    ) -> Vec<f32> {
        #[cfg(target_os = "macos")]
        {
            if let Some(gpu) = &self.gpu {
                if vocab_size * n_embd >= GPU_DISPATCH_THRESHOLD {
                    return gpu.fused_rmsnorm_linear_f32(
                        x,
                        norm_weight,
                        out_weight,
                        vocab_size,
                        n_embd,
                    );
                }
            }
        }
        if let Some(cuda) = self.cuda {
            // Norm on the CPU (n_embd floats), vocabulary projection on the GPU.
            let mut x_norm = x.to_vec();
            rmsnorm_f32_fast(&mut x_norm, norm_weight, 1e-5);
            if let Some(logits) = cuda.matvec_f32(out_weight, &x_norm, vocab_size, n_embd) {
                return logits;
            }
        }
        // CPU fallback
        fused_rmsnorm_linear_f32_cpu(x, norm_weight, out_weight, vocab_size, n_embd)
    }
}

/// SIMD-friendly matrix-vector multiply.
/// On aarch64 each row uses NEON intrinsics; elsewhere a 16-lane accumulator
/// that the compiler vectorizes. Large matrices are split by rows across CPU
/// cores, since a single core cannot use the memory bandwidth on its own.
pub fn matvec_f32_simd(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    par_rows(&mut y, out_dim * in_dim, |first, ys| {
        let rows = ys.len();
        let lo = (first * in_dim).min(w.len());
        let hi = ((first + rows) * in_dim).min(w.len());
        let part = matvec_f32_kernel(&w[lo..hi], x, rows, in_dim);
        ys.copy_from_slice(&part);
    });
    y
}

#[inline]
fn matvec_f32_kernel(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    #[cfg(target_arch = "aarch64")]
    {
        super::neon::matvec_f32_neon(w, x, out_dim, in_dim)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        matvec_f32_simd_scalar(w, x, out_dim, in_dim)
    }
}

#[cfg(test)]
use crate::parallel::PAR_MIN_WORK;
pub(crate) use crate::parallel::{par_rows, par_rows_by};

/// Batched projection: `xs` holds `n_tok` token vectors (token-major,
/// n_tok × in_dim); returns token-major n_tok × out_dim with y_t = W × x_t.
/// Each weight row is dotted with every token while it is in L1 cache, so
/// the weights are read from memory once per batch instead of once per token.
pub fn matmul_f32_cpu(
    w: &[f32],
    xs: &[f32],
    n_tok: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    // Output is computed row-major by weight row (out_dim × n_tok), then
    // transposed, so threads own disjoint weight rows.
    let mut by_row = vec![0.0f32; out_dim * n_tok];
    par_rows_by(&mut by_row, n_tok, out_dim * in_dim * n_tok, |first, ys| {
        for (i, yr) in ys.chunks_mut(n_tok).enumerate() {
            let r = first + i;
            let row = &w[r * in_dim..(r + 1) * in_dim];
            for (t, y) in yr.iter_mut().enumerate() {
                *y = dot_f32_lanes(row, &xs[t * in_dim..(t + 1) * in_dim]);
            }
        }
    });
    let mut y = vec![0.0f32; n_tok * out_dim];
    for r in 0..out_dim {
        for t in 0..n_tok {
            y[t * out_dim + r] = by_row[r * n_tok + t];
        }
    }
    y
}

/// CPU batched SwiGLU FFN: W_down × (silu(W_gate × x) ⊙ (W_up × x)) per token.
pub fn feed_forward_batched_f32_cpu(
    xs: &[f32],
    n_tok: usize,
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    n_embd: usize,
) -> Vec<f32> {
    let n_ff = w_gate.len() / n_embd.max(1);
    let mut gate = matmul_f32_cpu(w_gate, xs, n_tok, n_ff, n_embd);
    let up = matmul_f32_cpu(w_up, xs, n_tok, n_ff, n_embd);
    for (g, u) in gate.iter_mut().zip(&up) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
    matmul_f32_cpu(w_down, &gate, n_tok, n_embd, n_ff)
}

/// Portable matvec: 16 independent accumulators per row, which LLVM turns
/// into SIMD registers on any target.
pub fn matvec_f32_simd_scalar(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for (i, y_val) in y.iter_mut().enumerate() {
        let row_start = i * in_dim;
        if row_start + in_dim > w.len() {
            continue;
        }
        *y_val = dot_f32_lanes(&w[row_start..row_start + in_dim], &x[..in_dim]);
    }
    y
}

#[inline]
pub(crate) fn dot_f32_lanes(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 16;
    let mut acc = [0.0f32; L];
    let (ac, ar) = a.as_chunks::<L>();
    let (bc, br) = b.as_chunks::<L>();
    let tail: f32 = ar.iter().zip(br).map(|(p, q)| p * q).sum();
    for (pa, pb) in ac.iter().zip(bc) {
        for k in 0..L {
            acc[k] += pa[k] * pb[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Fast RMS normalization with fused multiply.
/// v1.27: On aarch64, delegates to NEON intrinsics.
pub fn rmsnorm_f32_fast(x: &mut [f32], weight: &[f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        super::neon::rmsnorm_f32_neon(x, weight, eps);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        rmsnorm_f32_fast_scalar(x, weight, eps);
    }
}

/// Fused residual add + RMS normalization.
/// Computes x[i] += residual[i], then RMSNorm(x, weight) in-place.
/// Saves one memory pass vs separate add + rmsnorm.
/// On GPU: single dispatch for add+sumsq, then normalize.
/// On CPU: fused scalar loop.
pub fn fused_residual_rmsnorm_f32(x: &mut [f32], residual: &[f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), residual.len());
    debug_assert_eq!(x.len(), weight.len());

    // Fused scalar path: add residual and compute sum_sq in one pass
    let n = x.len();
    let mut sum_sq = 0.0f32;
    for (i, xi) in x.iter_mut().enumerate() {
        let val = *xi + residual.get(i).copied().unwrap_or(0.0);
        *xi = val;
        sum_sq += val * val;
    }
    let inv_rms = 1.0 / (sum_sq / n as f32 + eps).sqrt();
    for (i, val) in x.iter_mut().enumerate() {
        *val *= inv_rms * weight.get(i).copied().unwrap_or(1.0);
    }
}

/// Fused QKV projection on CPU: compute Q, K, V from a single input vector.
/// Equivalent to 3 separate matvec calls but expressed as a single function
/// for symmetry with the GPU kernel.
pub fn fused_qkv_f32_cpu(
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    x: &[f32],
    q_dim: usize,
    kv_dim: usize,
    n_embd: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q = matvec_f32_simd(wq, x, q_dim, n_embd);
    let k = matvec_f32_simd(wk, x, kv_dim, n_embd);
    let v = matvec_f32_simd(wv, x, kv_dim, n_embd);
    (q, k, v)
}

/// Apply RoPE in-place across multiple heads (CPU).
/// Each head of `head_dim` elements gets rotary embeddings applied to dimension pairs.
pub fn rope_f32_multi_head(
    x: &mut [f32],
    head_dim: usize,
    n_heads: usize,
    position: usize,
    theta_base: f32,
) {
    let half_dim = head_dim / 2;
    // The rotation depends only on the position and the pair index, so
    // compute it once for all heads.
    let rot: Vec<(f32, f32)> = (0..half_dim)
        .map(|i| {
            let freq = 1.0 / theta_base.powf(2.0 * i as f32 / head_dim as f32);
            (position as f32 * freq).sin_cos()
        })
        .collect();
    for h in 0..n_heads {
        let base = h * head_dim;
        for (i, &(sin_val, cos_val)) in rot.iter().enumerate() {
            let idx0 = base + i * 2;
            let idx1 = idx0 + 1;
            if idx1 < x.len() {
                let x0 = x[idx0];
                let x1 = x[idx1];
                x[idx0] = x0 * cos_val - x1 * sin_val;
                x[idx1] = x0 * sin_val + x1 * cos_val;
            }
        }
    }
}

/// Fused QKV projection + RoPE on CPU: compute Q, K, V and apply RoPE to Q and K.
pub fn fused_qkv_rope_f32_cpu(
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    x: &[f32],
    q_dim: usize,
    kv_dim: usize,
    n_embd: usize,
    head_dim: usize,
    position: usize,
    theta_base: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = matvec_f32_simd(wq, x, q_dim, n_embd);
    let mut k = matvec_f32_simd(wk, x, kv_dim, n_embd);
    let v = matvec_f32_simd(wv, x, kv_dim, n_embd);
    let n_head_q = q_dim / head_dim;
    let n_head_kv = kv_dim / head_dim;
    rope_f32_multi_head(&mut q, head_dim, n_head_q, position, theta_base);
    rope_f32_multi_head(&mut k, head_dim, n_head_kv, position, theta_base);
    (q, k, v)
}

/// CPU fallback for fused RMSNorm + output projection.
/// Normalizes hidden state, then computes logits via matvec.
/// CPU fallback for fused post-attention residual add + FFN RMSNorm.
///
/// Performs: hidden[i] += attn[i], then returns rmsnorm(hidden) * weight.
pub fn fused_post_attn_norm_f32_cpu(
    hidden: &mut [f32],
    attn_output: &[f32],
    norm_weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let n = hidden.len();
    // Residual add
    for i in 0..n {
        hidden[i] += attn_output[i];
    }
    // RMSNorm → output
    let sum_sq: f32 = hidden.iter().map(|x| x * x).sum();
    let inv_rms = 1.0 / (sum_sq / n as f32 + eps).sqrt();
    hidden
        .iter()
        .zip(norm_weight.iter())
        .map(|(&h, &w)| h * inv_rms * w)
        .collect()
}

pub fn fused_rmsnorm_linear_f32_cpu(
    x: &[f32],
    norm_weight: &[f32],
    out_weight: &[f32],
    vocab_size: usize,
    n_embd: usize,
) -> Vec<f32> {
    // Compute inv_rms
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let inv_rms = 1.0 / (sum_sq / n_embd as f32 + 1e-5).sqrt();

    // Build normalized hidden state: x_norm[i] = x[i] * inv_rms * norm_weight[i]
    let x_norm: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| v * inv_rms * norm_weight.get(i).copied().unwrap_or(1.0))
        .collect();

    // Project to logits
    matvec_f32_simd(out_weight, &x_norm, vocab_size, n_embd)
}

/// Scalar RMS normalization fallback
pub fn rmsnorm_f32_fast_scalar(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let inv_rms = 1.0 / (sum_sq / n as f32 + eps).sqrt();

    for (i, val) in x.iter_mut().enumerate() {
        *val *= inv_rms * weight.get(i).copied().unwrap_or(1.0);
    }
}

/// Numerically stable softmax.
/// v1.27: On aarch64, delegates to NEON intrinsics.
pub fn softmax_f32_fast(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        super::neon::softmax_f32_neon(x);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        softmax_f32_fast_scalar(x);
    }
}

/// Scalar softmax fallback
pub fn softmax_f32_fast_scalar(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max_val = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv_sum;
        }
    }
}

/// Apply RoPE (Rotary Position Embedding) in-place
pub fn rope_f32_fast(x: &mut [f32], head_dim: usize, position: usize, theta_base: f32) {
    let half_dim = head_dim / 2;
    for i in 0..half_dim {
        let freq = 1.0 / theta_base.powf(2.0 * i as f32 / head_dim as f32);
        let angle = position as f32 * freq;
        let (sin_val, cos_val) = angle.sin_cos();
        let idx0 = i * 2;
        let idx1 = idx0 + 1;
        if idx1 < x.len() {
            let x0 = x[idx0];
            let x1 = x[idx1];
            x[idx0] = x0 * cos_val - x1 * sin_val;
            x[idx1] = x0 * sin_val + x1 * cos_val;
        }
    }
}

/// SiLU activation: x * sigmoid(x)
pub fn silu_f32(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// CPU quantized matvec: `W` (out_dim × in_dim, raw GGUF blocks, row-major) × x.
///
/// Each row is decoded with the GGUF dequantizers in `model::dequant`, which
/// are checked against llama.cpp's reference, then dotted with `x`.
pub fn matvec_quantized_cpu(
    w_raw: &[u8],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
    dtype: GgmlType,
) -> anyhow::Result<Vec<f32>> {
    let row_bytes = crate::model::dequant::row_bytes(dtype, in_dim);
    anyhow::ensure!(
        w_raw.len() >= out_dim * row_bytes && x.len() >= in_dim,
        "{dtype:?} matvec: {} weight bytes / {} inputs for a {out_dim}×{in_dim} matrix",
        w_raw.len(),
        x.len()
    );
    let mut y = vec![0.0f32; out_dim];
    let error = std::sync::OnceLock::new();
    par_rows(&mut y, out_dim * in_dim, |first, ys| {
        let mut row = vec![0.0f32; in_dim];
        for (i, y_val) in ys.iter_mut().enumerate() {
            let at = (first + i) * row_bytes;
            if let Err(e) = crate::model::dequant::dequantize_into(&w_raw[at..], dtype, &mut row) {
                let _ = error.set(e);
                return;
            }
            *y_val = dot_f32_lanes(&row, &x[..in_dim]);
        }
    });
    match error.into_inner() {
        Some(e) => Err(e),
        None => Ok(y),
    }
}

/// CPU F16 matvec (fallback for the NEON path on non-aarch64 targets).
pub(crate) fn matvec_f16_cpu(w: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    matvec_quantized_cpu(w, x, out_dim, in_dim, GgmlType::F16)
        .expect("F16 is always supported and sizes are checked by the caller")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matvec_identity() {
        let w = vec![1.0, 0.0, 0.0, 1.0];
        let x = vec![3.0, 4.0];
        let y = matvec_f32_simd(&w, &x, 2, 2);
        assert!((y[0] - 3.0).abs() < 1e-6);
        assert!((y[1] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_matvec_3x2() {
        // [[1,2],[3,4],[5,6]] × [1,1] = [3, 7, 11]
        let w = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = vec![1.0, 1.0];
        let y = matvec_f32_simd(&w, &x, 3, 2);
        assert!((y[0] - 3.0).abs() < 1e-6);
        assert!((y[1] - 7.0).abs() < 1e-6);
        assert!((y[2] - 11.0).abs() < 1e-6);
    }

    #[test]
    fn test_softmax() {
        let mut x = vec![1.0, 2.0, 3.0];
        softmax_f32_fast(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(x[2] > x[1] && x[1] > x[0]);
    }

    #[test]
    fn test_softmax_single() {
        let mut x = vec![42.0];
        softmax_f32_fast(&mut x);
        assert!((x[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_rmsnorm() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let w = vec![1.0, 1.0, 1.0, 1.0];
        rmsnorm_f32_fast(&mut x, &w, 1e-5);
        let rms: f32 = (1.0 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-5;
        let inv_rms = 1.0 / rms.sqrt();
        assert!((x[0] - inv_rms).abs() < 1e-4);
    }

    #[test]
    fn test_silu() {
        let mut x = vec![0.0, 1.0, -1.0];
        silu_f32(&mut x);
        assert!((x[0] - 0.0).abs() < 1e-6); // silu(0) = 0
        assert!(x[1] > 0.5); // silu(1) ≈ 0.731
        assert!(x[2] < 0.0 && x[2] > -0.5); // silu(-1) ≈ -0.269
    }

    /// Expected `W × x` for a fixture matrix, from the reference-checked decoder.
    fn reference_matvec(t: GgmlType, w: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let rb = crate::model::dequant::row_bytes(t, cols);
        (0..rows)
            .map(|r| {
                let row =
                    crate::model::dequant::dequantize(&w[r * rb..(r + 1) * rb], t, cols).unwrap();
                row.iter()
                    .zip(x)
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum::<f64>() as f32
            })
            .collect()
    }

    fn assert_matvec_close(name: &str, got: &[f32], want: &[f32], rel: f32) {
        assert_eq!(got.len(), want.len(), "{name}");
        let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for (r, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= rel * scale,
                "{name} row {r}: got {g}, reference {w}"
            );
        }
    }

    #[test]
    fn test_matvec_quantized_cpu_all_types() {
        use crate::model::dequant::fixtures::FIXTURES;
        use crate::model::dequant::test_util::matrix;
        for f in FIXTURES {
            let (t, w, x, cols) = matrix(f, 4);
            let want = reference_matvec(t, &w, &x, 4, cols);
            let got = matvec_quantized_cpu(&w, &x, 4, cols, t).unwrap();
            assert_matvec_close(f.dtype, &got, &want, 1e-5);
        }
    }

    /// Large enough to be split across threads, with a row count that does
    /// not divide evenly and a width that is not a multiple of 16 lanes.
    #[test]
    fn test_matvec_threaded_matches_reference() {
        let (rows, cols) = (1031, 1000);
        assert!(rows * cols >= PAR_MIN_WORK);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 / 101.0) - 0.4)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
        let want: Vec<f32> = w
            .chunks(cols)
            .map(|r| {
                r.iter()
                    .zip(&x)
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum::<f64>() as f32
            })
            .collect();
        assert_matvec_close("f32", &matvec_f32_simd(&w, &x, rows, cols), &want, 1e-4);

        // Quantized: 1031 rows × 1024 columns of Q8_0.
        let cols = 1024;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
        let rb = crate::model::dequant::row_bytes(GgmlType::Q8_0, cols);
        let raw: Vec<u8> = (0..rows * rb)
            .map(|i| {
                if i % 34 == 1 {
                    0x20
                } else {
                    (i * 7 % 251) as u8
                }
            })
            .collect();
        let got = matvec_quantized_cpu(&raw, &x, rows, cols, GgmlType::Q8_0).unwrap();
        let want = reference_matvec(GgmlType::Q8_0, &raw, &x, rows, cols);
        assert_matvec_close("q8_0", &got, &want, 1e-4);
    }

    #[test]
    fn test_matmul_f32_cpu_matches_matvec_per_token() {
        // Large enough to be split across threads.
        let (out_dim, in_dim, n_tok) = (300, 260, 9);
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i * 37 % 101) as f32 / 101.0) - 0.4)
            .collect();
        let xs: Vec<f32> = (0..n_tok * in_dim)
            .map(|i| ((i % 13) as f32 - 6.0) / 7.0)
            .collect();
        let got = matmul_f32_cpu(&w, &xs, n_tok, out_dim, in_dim);
        for t in 0..n_tok {
            let want = matvec_f32_simd(&w, &xs[t * in_dim..(t + 1) * in_dim], out_dim, in_dim);
            assert_matvec_close(
                &format!("token {t}"),
                &got[t * out_dim..(t + 1) * out_dim],
                &want,
                1e-5,
            );
        }
    }

    #[test]
    fn test_matvec_quantized_cpu_rejects_short_input() {
        assert!(matvec_quantized_cpu(&[0u8; 100], &[0.0; 256], 1, 256, GgmlType::Q4K).is_err());
        assert!(matvec_quantized_cpu(&[0u8; 40], &[0.0; 32], 1, 32, GgmlType::Q8_1).is_err());
    }

    /// Every Metal quantized kernel against the reference decoder. Skips when
    /// there is no Metal GPU, unless SSD_LLM_REQUIRE_METAL is set (CI's macOS
    /// job), so a runner without a GPU can't make this pass by skipping.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_metal_quantized_kernels_all_types() {
        use crate::metal::gpu::QUANT_KERNELS;
        use crate::model::dequant::fixtures::FIXTURES;
        use crate::model::dequant::test_util::matrix;
        let required =
            std::env::var("SSD_LLM_REQUIRE_METAL").is_ok_and(|v| !v.is_empty() && v != "0");
        let Some(gpu) = MetalGpu::new() else {
            assert!(
                !required,
                "SSD_LLM_REQUIRE_METAL is set but no Metal GPU is available"
            );
            eprintln!("skipping: no Metal GPU");
            return;
        };
        let mut tested = 0;
        for f in FIXTURES {
            let (t, w, x, cols) = matrix(f, 4);
            if !QUANT_KERNELS.iter().any(|(k, _)| *k == t) {
                continue;
            }
            let want = reference_matvec(t, &w, &x, 4, cols);
            let got = gpu
                .matvec_quantized(t, &w, &x, 4, cols)
                .unwrap_or_else(|| panic!("{}: Metal kernel declined", f.dtype));
            assert_matvec_close(f.dtype, &got, &want, 1e-3);
            tested += 1;
        }
        assert_eq!(
            tested,
            QUANT_KERNELS.len() - 1,
            "every kernel except Q8_K has a fixture"
        );
    }

    #[test]
    fn test_metal_shader_compilation() {
        // Only on macOS, and only when the Metal shader compiler is installed
        // (recent Xcode versions ship it as a separate "Metal Toolchain" download;
        // without it ssd-llm falls back to CPU kernels).
        let metal_toolchain = std::process::Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "--version"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !metal_toolchain {
            eprintln!("skipping: Metal toolchain not installed (xcodebuild -downloadComponent MetalToolchain)");
            return;
        }
        if MetalCompute::is_available() {
            let metal = MetalCompute::new().unwrap();
            assert!(
                metal.shader_library_path().is_some(),
                "Metal shaders should compile on macOS"
            );
        }
    }

    #[test]
    fn test_fused_residual_rmsnorm_basic() {
        // x = [1, 2, 3], residual = [1, 1, 1] → x_new = [2, 3, 4]
        // rms = sqrt((4+9+16)/3) = sqrt(29/3) ≈ 3.109
        // weight = [1, 1, 1] → output = x_new / rms
        let mut x = vec![1.0f32, 2.0, 3.0];
        let residual = vec![1.0f32, 1.0, 1.0];
        let weight = vec![1.0f32, 1.0, 1.0];
        fused_residual_rmsnorm_f32(&mut x, &residual, &weight, 1e-5);

        let expected_rms = ((4.0 + 9.0 + 16.0) / 3.0f32 + 1e-5).sqrt();
        let inv = 1.0 / expected_rms;
        assert!((x[0] - 2.0 * inv).abs() < 1e-5);
        assert!((x[1] - 3.0 * inv).abs() < 1e-5);
        assert!((x[2] - 4.0 * inv).abs() < 1e-5);
    }

    #[test]
    fn test_fused_residual_rmsnorm_matches_separate() {
        // Verify fused gives same result as separate add + rmsnorm
        let x_orig = vec![0.5f32, -1.2, 3.7, 0.1, -2.5, 1.8, 0.3, -0.9];
        let residual = vec![0.1f32, 0.3, -0.5, 1.0, 0.2, -0.4, 0.8, 0.6];
        let weight = vec![1.0f32, 0.5, 2.0, 1.5, 0.8, 1.2, 0.3, 1.7];
        let eps = 1e-5;

        // Separate path
        let mut x_sep = x_orig.clone();
        for (i, v) in x_sep.iter_mut().enumerate() {
            *v += residual[i];
        }
        rmsnorm_f32_fast_scalar(&mut x_sep, &weight, eps);

        // Fused path
        let mut x_fused = x_orig;
        fused_residual_rmsnorm_f32(&mut x_fused, &residual, &weight, eps);

        for (a, b) in x_sep.iter().zip(x_fused.iter()) {
            assert!((a - b).abs() < 1e-5, "mismatch: separate={a}, fused={b}");
        }
    }

    #[test]
    fn test_fused_residual_rmsnorm_zero_residual() {
        // With zero residual, should match plain rmsnorm
        let mut x_plain = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut x_fused = x_plain.clone();
        let weight = vec![1.0f32; 4];
        let residual = vec![0.0f32; 4];
        let eps = 1e-5;

        rmsnorm_f32_fast_scalar(&mut x_plain, &weight, eps);
        fused_residual_rmsnorm_f32(&mut x_fused, &residual, &weight, eps);

        for (a, b) in x_plain.iter().zip(x_fused.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_fused_qkv_cpu_basic() {
        // 2x3 identity-ish weights, 3-dim input
        let n_embd = 3;
        let q_dim = 2;
        let kv_dim = 2;
        let wq = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]; // picks x[0], x[1]
        let wk = vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; // picks x[1], x[2]
        let wv = vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0]; // x[0]+x[1], x[1]+x[2]
        let x = vec![2.0, 3.0, 5.0];

        let (q, k, v) = fused_qkv_f32_cpu(&wq, &wk, &wv, &x, q_dim, kv_dim, n_embd);
        assert!((q[0] - 2.0).abs() < 1e-6);
        assert!((q[1] - 3.0).abs() < 1e-6);
        assert!((k[0] - 3.0).abs() < 1e-6);
        assert!((k[1] - 5.0).abs() < 1e-6);
        assert!((v[0] - 5.0).abs() < 1e-6);
        assert!((v[1] - 8.0).abs() < 1e-6);
    }

    #[test]
    fn test_fused_qkv_matches_separate() {
        // Verify fused CPU path matches 3 separate matvecs
        let n_embd = 16;
        let q_dim = 8;
        let kv_dim = 4;
        let wq: Vec<f32> = (0..q_dim * n_embd)
            .map(|i| (i % 11) as f32 * 0.1 - 0.5)
            .collect();
        let wk: Vec<f32> = (0..kv_dim * n_embd)
            .map(|i| (i % 7) as f32 * 0.15 - 0.3)
            .collect();
        let wv: Vec<f32> = (0..kv_dim * n_embd)
            .map(|i| (i % 13) as f32 * 0.08 - 0.4)
            .collect();
        let x: Vec<f32> = (0..n_embd).map(|i| (i % 5) as f32 * 0.3 - 0.6).collect();

        let q_sep = matvec_f32_simd(&wq, &x, q_dim, n_embd);
        let k_sep = matvec_f32_simd(&wk, &x, kv_dim, n_embd);
        let v_sep = matvec_f32_simd(&wv, &x, kv_dim, n_embd);

        let (q_fused, k_fused, v_fused) =
            fused_qkv_f32_cpu(&wq, &wk, &wv, &x, q_dim, kv_dim, n_embd);

        for i in 0..q_dim {
            assert!((q_sep[i] - q_fused[i]).abs() < 1e-4, "Q mismatch at {i}");
        }
        for i in 0..kv_dim {
            assert!((k_sep[i] - k_fused[i]).abs() < 1e-4, "K mismatch at {i}");
            assert!((v_sep[i] - v_fused[i]).abs() < 1e-4, "V mismatch at {i}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_fused_qkv_gpu_matches_cpu() {
        let gpu = MetalGpu::new();
        if gpu.is_none() {
            return; // skip on non-macOS
        }
        let gpu = gpu.unwrap();

        let n_embd = 32;
        let q_dim = 16;
        let kv_dim = 8;
        let wq: Vec<f32> = (0..q_dim * n_embd)
            .map(|i| (i % 11) as f32 * 0.1 - 0.5)
            .collect();
        let wk: Vec<f32> = (0..kv_dim * n_embd)
            .map(|i| (i % 7) as f32 * 0.15 - 0.3)
            .collect();
        let wv: Vec<f32> = (0..kv_dim * n_embd)
            .map(|i| (i % 13) as f32 * 0.08 - 0.4)
            .collect();
        let x: Vec<f32> = (0..n_embd).map(|i| (i % 5) as f32 * 0.3 - 0.6).collect();

        let (q_cpu, k_cpu, v_cpu) = fused_qkv_f32_cpu(&wq, &wk, &wv, &x, q_dim, kv_dim, n_embd);
        let (q_gpu, k_gpu, v_gpu) = gpu.fused_qkv_f32(&wq, &wk, &wv, &x, q_dim, kv_dim, n_embd);

        for i in 0..q_dim {
            assert!(
                (q_cpu[i] - q_gpu[i]).abs() < 1e-4,
                "Q gpu mismatch at {i}: cpu={}, gpu={}",
                q_cpu[i],
                q_gpu[i]
            );
        }
        for i in 0..kv_dim {
            assert!((k_cpu[i] - k_gpu[i]).abs() < 1e-4, "K gpu mismatch at {i}");
            assert!((v_cpu[i] - v_gpu[i]).abs() < 1e-4, "V gpu mismatch at {i}");
        }
    }

    #[test]
    fn test_fused_qkv_metal_compute_dispatch() {
        // Test via MetalCompute wrapper (integration)
        let mc = MetalCompute::new();
        if mc.is_none() {
            return;
        }
        let mc = mc.unwrap();

        let n_embd = 16;
        let q_dim = 8;
        let kv_dim = 4;
        let wq: Vec<f32> = (0..q_dim * n_embd).map(|i| (i % 9) as f32 * 0.12).collect();
        let wk: Vec<f32> = (0..kv_dim * n_embd).map(|i| (i % 5) as f32 * 0.2).collect();
        let wv: Vec<f32> = (0..kv_dim * n_embd)
            .map(|i| (i % 7) as f32 * 0.15)
            .collect();
        let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.1).collect();

        let (q, k, v) = mc.fused_qkv_f32(&wq, &wk, &wv, &x, q_dim, kv_dim, n_embd);
        assert_eq!(q.len(), q_dim);
        assert_eq!(k.len(), kv_dim);
        assert_eq!(v.len(), kv_dim);

        // Cross-check with separate matvecs
        let q_ref = matvec_f32_simd(&wq, &x, q_dim, n_embd);
        for i in 0..q_dim {
            assert!(
                (q[i] - q_ref[i]).abs() < 1e-4,
                "MetalCompute QKV Q mismatch at {i}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_fused_residual_rmsnorm_gpu_matches_cpu() {
        // If Metal GPU is available, verify GPU path matches CPU
        let gpu = MetalGpu::new();
        if gpu.is_none() {
            return; // skip on non-macOS
        }
        let gpu = gpu.unwrap();

        let x_orig = vec![0.5f32, -1.2, 3.7, 0.1, -2.5, 1.8, 0.3, -0.9];
        let residual = vec![0.1f32, 0.3, -0.5, 1.0, 0.2, -0.4, 0.8, 0.6];
        let weight = vec![1.0f32, 0.5, 2.0, 1.5, 0.8, 1.2, 0.3, 1.7];
        let eps = 1e-5;

        // CPU path
        let mut x_cpu = x_orig.clone();
        fused_residual_rmsnorm_f32(&mut x_cpu, &residual, &weight, eps);

        // GPU path
        let mut x_gpu = x_orig;
        gpu.fused_residual_rmsnorm_f32(&mut x_gpu, &residual, &weight, eps);

        for (i, (a, b)) in x_cpu.iter().zip(x_gpu.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "index {i}: cpu={a}, gpu={b}");
        }
    }

    #[test]
    fn test_rope_multi_head_matches_single_head() {
        let head_dim = 4;
        let n_heads = 3;
        let position = 7;
        let theta = 10000.0f32;

        let mut x: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| (i as f32 + 1.0) * 0.5)
            .collect();
        let orig = x.clone();

        rope_f32_multi_head(&mut x, head_dim, n_heads, position, theta);

        // Verify each head independently
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..head_dim / 2 {
                let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
                let angle = position as f32 * freq;
                let (sin_val, cos_val) = angle.sin_cos();
                let x0 = orig[base + i * 2];
                let x1 = orig[base + i * 2 + 1];
                let expected0 = x0 * cos_val - x1 * sin_val;
                let expected1 = x0 * sin_val + x1 * cos_val;
                assert!(
                    (x[base + i * 2] - expected0).abs() < 1e-5,
                    "head {h} pair {i}: got {} expected {}",
                    x[base + i * 2],
                    expected0
                );
                assert!((x[base + i * 2 + 1] - expected1).abs() < 1e-5,);
            }
        }
    }

    #[test]
    fn test_rope_multi_head_position_zero() {
        let head_dim = 4;
        let n_heads = 2;
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let orig = x.clone();
        rope_f32_multi_head(&mut x, head_dim, n_heads, 0, 10000.0);
        for i in 0..x.len() {
            assert!(
                (x[i] - orig[i]).abs() < 1e-6,
                "Position 0 should be identity"
            );
        }
    }

    #[test]
    fn test_fused_qkv_rope_cpu_basic() {
        let n_embd = 4;
        let q_dim = 4;
        let kv_dim = 4;
        let head_dim = 4;

        let x = vec![1.0f32; n_embd];
        let w = vec![0.1f32; n_embd * n_embd]; // identity-ish

        let (q, k, v) =
            fused_qkv_rope_f32_cpu(&w, &w, &w, &x, q_dim, kv_dim, n_embd, head_dim, 0, 10000.0);

        // At position 0, RoPE is identity, so q == k == v == plain matvec
        let plain = matvec_f32_simd(&w, &x, q_dim, n_embd);
        for i in 0..q_dim {
            assert!((q[i] - plain[i]).abs() < 1e-6);
            assert!((k[i] - plain[i]).abs() < 1e-6);
            assert!((v[i] - plain[i]).abs() < 1e-6);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_fused_qkv_rope_gpu_matches_cpu() {
        let gpu = MetalGpu::new();
        if gpu.is_none() {
            return;
        }
        let gpu = gpu.unwrap();

        let n_embd = 128;
        let n_head = 4;
        let n_head_kv = 2;
        let head_dim = 32;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let position = 10;
        let theta = 10000.0f32;

        let x: Vec<f32> = (0..n_embd).map(|i| (i as f32 * 0.03).sin()).collect();
        let wq: Vec<f32> = (0..q_dim * n_embd)
            .map(|i| ((i * 7 + 3) as f32 % 13.0 - 6.0) * 0.01)
            .collect();
        let wk: Vec<f32> = (0..kv_dim * n_embd)
            .map(|i| ((i * 11 + 5) as f32 % 13.0 - 6.0) * 0.01)
            .collect();
        let wv: Vec<f32> = (0..kv_dim * n_embd)
            .map(|i| ((i * 13 + 7) as f32 % 13.0 - 6.0) * 0.01)
            .collect();

        let (q_cpu, k_cpu, v_cpu) = fused_qkv_rope_f32_cpu(
            &wq, &wk, &wv, &x, q_dim, kv_dim, n_embd, head_dim, position, theta,
        );
        let (q_gpu, k_gpu, v_gpu) = gpu.fused_qkv_rope_f32(
            &wq, &wk, &wv, &x, q_dim, kv_dim, n_embd, head_dim, position, theta,
        );

        for i in 0..q_dim {
            assert!(
                (q_cpu[i] - q_gpu[i]).abs() < 0.02,
                "Q at {i}: cpu={} gpu={}",
                q_cpu[i],
                q_gpu[i]
            );
        }
        for i in 0..kv_dim {
            assert!(
                (k_cpu[i] - k_gpu[i]).abs() < 0.02,
                "K at {i}: cpu={} gpu={}",
                k_cpu[i],
                k_gpu[i]
            );
        }
        for i in 0..kv_dim {
            assert!(
                (v_cpu[i] - v_gpu[i]).abs() < 0.02,
                "V at {i}: cpu={} gpu={}",
                v_cpu[i],
                v_gpu[i]
            );
        }
    }

    #[test]
    fn test_fused_rmsnorm_linear_cpu_basic() {
        let n_embd = 8;
        let vocab_size = 4;
        let x: Vec<f32> = (0..n_embd).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let norm_weight: Vec<f32> = vec![1.0; n_embd];
        // Simple identity-ish output weight
        let mut out_weight = vec![0.0f32; vocab_size * n_embd];
        for r in 0..vocab_size {
            out_weight[r * n_embd + r] = 1.0;
        }

        let logits =
            fused_rmsnorm_linear_f32_cpu(&x, &norm_weight, &out_weight, vocab_size, n_embd);
        assert_eq!(logits.len(), vocab_size);

        // Compare with separate norm + matvec
        let mut x_norm = x.clone();
        rmsnorm_f32_fast(&mut x_norm, &norm_weight, 1e-5);
        let expected = matvec_f32_simd(&out_weight, &x_norm, vocab_size, n_embd);
        for i in 0..vocab_size {
            assert!(
                (logits[i] - expected[i]).abs() < 1e-5,
                "logit {i}: fused={} expected={}",
                logits[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_fused_rmsnorm_linear_cpu_matches_separate() {
        let n_embd = 64;
        let vocab_size = 32;
        let x: Vec<f32> = (0..n_embd)
            .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.5)
            .collect();
        let norm_weight: Vec<f32> = (0..n_embd).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();
        let out_weight: Vec<f32> = (0..vocab_size * n_embd)
            .map(|i| ((i * 11 + 7) % 19) as f32 * 0.05 - 0.4)
            .collect();

        let fused = fused_rmsnorm_linear_f32_cpu(&x, &norm_weight, &out_weight, vocab_size, n_embd);

        // Separate path
        let mut x_norm = x.clone();
        rmsnorm_f32_fast(&mut x_norm, &norm_weight, 1e-5);
        let separate = matvec_f32_simd(&out_weight, &x_norm, vocab_size, n_embd);

        for i in 0..vocab_size {
            assert!(
                (fused[i] - separate[i]).abs() < 1e-4,
                "logit {i}: fused={} separate={}",
                fused[i],
                separate[i]
            );
        }
    }

    #[test]
    fn test_fused_post_attn_norm_cpu_basic() {
        let n = 64;
        let mut hidden: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
        let attn: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.05).collect();
        let weight: Vec<f32> = (0..n).map(|i| 0.8 + (i % 3) as f32 * 0.1).collect();

        let ffn_input = fused_post_attn_norm_f32_cpu(&mut hidden, &attn, &weight, 1e-5);

        // Verify residual was applied
        for (i, &h) in hidden.iter().enumerate() {
            let expected = i as f32 * 0.1 + (n - i) as f32 * 0.05;
            assert!(
                (h - expected).abs() < 1e-6,
                "hidden[{i}]: got={} expected={}",
                h,
                expected
            );
        }

        // Verify normalization
        assert_eq!(ffn_input.len(), n);
        let sum_sq: f32 = hidden.iter().map(|x| x * x).sum();
        let inv_rms = 1.0 / (sum_sq / n as f32 + 1e-5).sqrt();
        for i in 0..n {
            let expected = hidden[i] * inv_rms * weight[i];
            assert!(
                (ffn_input[i] - expected).abs() < 1e-5,
                "ffn[{i}]: got={} expected={}",
                ffn_input[i],
                expected
            );
        }
    }

    #[test]
    fn test_fused_post_attn_norm_cpu_matches_separate() {
        let n = 128;
        let hidden_orig: Vec<f32> = (0..n)
            .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.5)
            .collect();
        let attn: Vec<f32> = (0..n)
            .map(|i| ((i * 11 + 5) % 17) as f32 * 0.08 - 0.3)
            .collect();
        let weight: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();

        // Fused path
        let mut hidden_fused = hidden_orig.clone();
        let ffn_fused = fused_post_attn_norm_f32_cpu(&mut hidden_fused, &attn, &weight, 1e-5);

        // Separate path
        let mut hidden_sep = hidden_orig.clone();
        for i in 0..n {
            hidden_sep[i] += attn[i];
        }
        let mut ffn_sep = hidden_sep.clone();
        rmsnorm_f32_fast(&mut ffn_sep, &weight, 1e-5);

        for i in 0..n {
            assert!(
                (hidden_fused[i] - hidden_sep[i]).abs() < 1e-6,
                "hidden[{i}]: fused={} separate={}",
                hidden_fused[i],
                hidden_sep[i]
            );
            assert!(
                (ffn_fused[i] - ffn_sep[i]).abs() < 1e-5,
                "ffn[{i}]: fused={} separate={}",
                ffn_fused[i],
                ffn_sep[i]
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_fused_post_attn_norm_gpu_matches_cpu() {
        let gpu = match crate::metal::gpu::MetalGpu::new() {
            Some(g) => g,
            None => return,
        };

        let n = 256;
        let hidden_orig: Vec<f32> = (0..n)
            .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.5)
            .collect();
        let attn: Vec<f32> = (0..n)
            .map(|i| ((i * 11 + 5) % 17) as f32 * 0.08 - 0.3)
            .collect();
        let weight: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();

        // CPU
        let mut hidden_cpu = hidden_orig.clone();
        let ffn_cpu = fused_post_attn_norm_f32_cpu(&mut hidden_cpu, &attn, &weight, 1e-5);

        // GPU
        let mut hidden_gpu = hidden_orig.clone();
        let ffn_gpu = gpu.fused_post_attn_norm_f32(&mut hidden_gpu, &attn, &weight, 1e-5);

        for i in 0..n {
            assert!(
                (hidden_cpu[i] - hidden_gpu[i]).abs() < 0.01,
                "hidden[{i}]: cpu={} gpu={}",
                hidden_cpu[i],
                hidden_gpu[i]
            );
            assert!(
                (ffn_cpu[i] - ffn_gpu[i]).abs() < 0.01,
                "ffn[{i}]: cpu={} gpu={}",
                ffn_cpu[i],
                ffn_gpu[i]
            );
        }
    }

    #[test]
    fn test_fused_post_attn_norm_metal_compute() {
        let mc = match MetalCompute::new() {
            Some(m) => m,
            None => return,
        };
        let n = 128;
        let hidden_orig: Vec<f32> = (0..n)
            .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.5)
            .collect();
        let attn: Vec<f32> = (0..n)
            .map(|i| ((i * 11 + 5) % 17) as f32 * 0.08 - 0.3)
            .collect();
        let weight: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();

        // CPU reference
        let mut hidden_cpu = hidden_orig.clone();
        let ffn_cpu = fused_post_attn_norm_f32_cpu(&mut hidden_cpu, &attn, &weight, 1e-5);

        // MetalCompute path
        let mut hidden_mc = hidden_orig.clone();
        let ffn_mc = mc.fused_post_attn_norm_f32(&mut hidden_mc, &attn, &weight, 1e-5);

        for i in 0..n {
            assert!(
                (hidden_cpu[i] - hidden_mc[i]).abs() < 0.01,
                "hidden[{i}]: cpu={} mc={}",
                hidden_cpu[i],
                hidden_mc[i]
            );
            assert!(
                (ffn_cpu[i] - ffn_mc[i]).abs() < 0.01,
                "ffn[{i}]: cpu={} mc={}",
                ffn_cpu[i],
                ffn_mc[i]
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_fused_rmsnorm_linear_gpu_matches_cpu() {
        let gpu = match crate::metal::gpu::MetalGpu::new() {
            Some(g) => g,
            None => return, // Skip on non-macOS
        };

        let n_embd = 128;
        let vocab_size = 64;
        let x: Vec<f32> = (0..n_embd)
            .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.5)
            .collect();
        let norm_weight: Vec<f32> = (0..n_embd).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();
        let out_weight: Vec<f32> = (0..vocab_size * n_embd)
            .map(|i| ((i * 11 + 7) % 19) as f32 * 0.05 - 0.4)
            .collect();

        let cpu_result =
            fused_rmsnorm_linear_f32_cpu(&x, &norm_weight, &out_weight, vocab_size, n_embd);
        let gpu_result =
            gpu.fused_rmsnorm_linear_f32(&x, &norm_weight, &out_weight, vocab_size, n_embd);

        assert_eq!(cpu_result.len(), gpu_result.len());
        for i in 0..vocab_size {
            assert!(
                (cpu_result[i] - gpu_result[i]).abs() < 0.02,
                "logit {i}: cpu={} gpu={}",
                cpu_result[i],
                gpu_result[i]
            );
        }
    }
}
