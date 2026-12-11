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
//! Weights live in VRAM as fp16 in a content-addressed cache (see `cache.rs`).
//! Every entry point returns `None` when the GPU can't (or shouldn't) do the
//! work, and the caller falls back to the existing CPU path.
//!
//! Environment variables:
//! - `SSD_LLM_NO_CUDA=1`      disable the backend
//! - `SSD_LLM_CUDA_DEVICE=N`  device ordinal (default 0)
//! - `SSD_LLM_CUDA_VRAM_MB=N` weight-cache budget (default: free VRAM − 1 GiB)

pub mod cache;

/// Matrices smaller than this many elements stay on the CPU.
#[allow(dead_code)]
pub const MIN_GPU_ELEMENTS: usize = 1 << 16;

#[cfg(feature = "cuda")]
mod backend;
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
    }
}
#[cfg(not(feature = "cuda"))]
pub use stub::CudaGpu;
