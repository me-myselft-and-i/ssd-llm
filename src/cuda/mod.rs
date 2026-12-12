//! NVIDIA CUDA backend (discrete GPUs on Windows and Linux).
//!
//! Built only with `--features cuda`. The CUDA driver and NVRTC are loaded at
//! runtime, so the binary builds without the CUDA Toolkit and still runs (on
//! the CPU) on machines without an NVIDIA GPU.
//!
//! What runs on the GPU: the large matrix-vector products that dominate decode
//! time (fused Q/K/V projection, attention output projection, SwiGLU FFN, and
//! the vocabulary projection). Norms, RoPE, softmax and attention scores stay
//! on the CPU: they touch a few kilobytes, so a PCIe round trip would cost more
//! than the work.
//!
//! Weights live in VRAM in a budgeted cache (see `cache.rs`): either as fp16
//! (the `*_f32` entry points, given decoded weights), or in their original
//! GGUF block layout (the [`QMatrix`] entry points), which for a 4-bit model
//! takes about a quarter of the space. Every entry point returns `None` when
//! the GPU can't (or shouldn't) do the work, and the caller falls back to the
//! existing CPU path.
//!
//! Environment variables:
//! - `SSD_LLM_NO_CUDA=1`      disable the backend
//! - `SSD_LLM_CUDA_DEVICE=N`  device ordinal (default 0)
//! - `SSD_LLM_CUDA_VRAM_MB=N` weight-cache budget (default: free VRAM − 1 GiB)

pub mod cache;

use crate::model::gguf::GgmlType;

/// A weight matrix exactly as stored in a GGUF file (usually quantized):
/// `rows` outputs × `cols` inputs, rows stored one after another.
#[derive(Clone, Copy, Debug)]
pub struct QMatrix<'a> {
    pub data: &'a [u8],
    pub dtype: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl QMatrix<'_> {
    /// Whether `data` holds exactly `rows` rows of `cols` elements.
    pub fn is_well_formed(&self) -> bool {
        let bs = self.dtype.block_size();
        self.rows > 0
            && self.cols > 0
            && bs > 0
            && self.cols.is_multiple_of(bs)
            && crate::model::dequant::row_bytes(self.dtype, self.cols).checked_mul(self.rows)
                == Some(self.data.len())
    }
}

/// Matrices smaller than this many elements stay on the CPU.
#[allow(dead_code)]
pub const MIN_GPU_ELEMENTS: usize = 1 << 16;

#[cfg(feature = "cuda")]
mod backend;
#[cfg(all(test, feature = "cuda"))]
pub(crate) use backend::random_quant_matrix;
#[cfg(feature = "cuda")]
pub use backend::CudaGpu;

#[cfg(not(feature = "cuda"))]
mod stub {
    /// Placeholder when built without the `cuda` feature: never available.
    pub struct CudaGpu {
        _private: (),
    }

    #[allow(dead_code)]
    impl CudaGpu {
        pub fn global() -> Option<&'static CudaGpu> {
            None
        }
        pub fn init_error() -> Option<String> {
            Some("built without the `cuda` feature".into())
        }
        pub fn description(&self) -> String {
            unreachable!()
        }
        pub fn matvec_f32(&self, _: &[f32], _: &[f32], _: usize, _: usize) -> Option<Vec<f32>> {
            None
        }
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        pub fn qkv_f32(
            &self,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
        ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            None
        }
        pub fn matmul_f32(
            &self,
            _: &[f32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn feed_forward_batched_f32(
            &self,
            _: &[f32],
            _: usize,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn feed_forward_f32(
            &self,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        pub fn ensure_resident(&self, _: &[super::QMatrix]) -> bool {
            false
        }
        pub fn project_q(
            &self,
            _: &[super::QMatrix],
            _: &[f32],
            _: usize,
        ) -> Option<Vec<Vec<f32>>> {
            None
        }
        pub fn ffn_q(
            &self,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &[f32],
            _: usize,
        ) -> Option<Vec<f32>> {
            None
        }
        #[allow(clippy::too_many_arguments)]
        pub fn out_ffn_q(
            &self,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &super::QMatrix,
            _: &[f32],
            _: f32,
            _: &[f32],
            _: &mut [f32],
            _: usize,
        ) -> bool {
            false
        }
    }
}
#[cfg(not(feature = "cuda"))]
pub use stub::CudaGpu;
