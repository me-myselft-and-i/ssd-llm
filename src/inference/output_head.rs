//! The model's output head (final RMSNorm + vocabulary projection), loaded
//! once per generation instead of once per token.
//!
//! The vocabulary projection is the largest single matrix in most models
//! (vocab × n_embd). Dequantizing it for every token cost more than the
//! projection itself. It is now kept as f32 when that fits comfortably in the
//! memory budget; otherwise the quantized bytes are used straight from the
//! mmap and decoded row by row during the matvec, which costs no extra RAM
//! (a 128k-vocabulary 8B model's head is over 2 GB as f32).

use crate::metal::compute::{
    fused_rmsnorm_linear_f32_cpu, matvec_f32_simd, matvec_quantized_cpu, rmsnorm_f32_fast,
    MetalCompute,
};
use crate::model::gguf::{GgmlType, GgufFile};
use crate::ssd::streamer::SsdStreamer;
use tracing::{info, warn};

/// Keep the head as f32 only if it uses at most this fraction of the budget.
const F32_BUDGET_FRACTION: usize = 4;

enum Weight<'a> {
    F32(Vec<f32>),
    Quantized(&'a [u8], GgmlType),
    Missing,
}

pub struct OutputHead<'a> {
    norm: Option<Vec<f32>>,
    weight: Weight<'a>,
    vocab_size: usize,
    n_embd: usize,
}

impl<'a> OutputHead<'a> {
    pub fn load(
        gguf: &GgufFile,
        streamer: &'a SsdStreamer,
        vocab_size: usize,
        n_embd: usize,
    ) -> Self {
        let norm = streamer
            .load_named_tensor_f32(gguf, "output_norm.weight")
            .ok();
        // Models with tied embeddings have no output.weight.
        let tensor = gguf
            .find_tensor("output.weight")
            .or_else(|| gguf.find_tensor("token_embd.weight"));
        let weight = match tensor {
            None => Weight::Missing,
            Some(t) => {
                let f32_bytes = vocab_size * n_embd * 4;
                let fits = f32_bytes <= streamer.budget() / F32_BUDGET_FRACTION;
                let raw = streamer.tensor_bytes(t);
                match raw {
                    Ok(raw) if !fits && t.dtype != GgmlType::F32 => {
                        info!(
                            "Output head {} ({:?}, {:.2} GB as f32) kept quantized",
                            t.name,
                            t.dtype,
                            f32_bytes as f64 / 1e9
                        );
                        Weight::Quantized(raw, t.dtype)
                    }
                    _ => match streamer.load_tensor_f32(t) {
                        Ok(w) => Weight::F32(w),
                        Err(e) => {
                            warn!("Could not load {}: {e}", t.name);
                            Weight::Missing
                        }
                    },
                }
            }
        };
        Self {
            norm,
            weight,
            vocab_size,
            n_embd,
        }
    }

    /// A head that reads the weights straight from the mmap and decodes them
    /// during each matvec. Nothing is copied, so it is cheap to build per call
    /// in code paths that have nowhere to keep a loaded head.
    pub fn streaming(
        gguf: &GgufFile,
        streamer: &'a SsdStreamer,
        vocab_size: usize,
        n_embd: usize,
    ) -> Self {
        let norm = streamer
            .load_named_tensor_f32(gguf, "output_norm.weight")
            .ok();
        let weight = gguf
            .find_tensor("output.weight")
            .or_else(|| gguf.find_tensor("token_embd.weight"))
            .and_then(|t| streamer.tensor_bytes(t).ok().map(|raw| (raw, t.dtype)))
            .map_or(Weight::Missing, |(raw, dtype)| {
                Weight::Quantized(raw, dtype)
            });
        Self {
            norm,
            weight,
            vocab_size,
            n_embd,
        }
    }

    /// Logits for `hidden`: `W_out × rmsnorm(hidden)`.
    pub fn logits(&self, hidden: &[f32], compute: Option<&MetalCompute>) -> Vec<f32> {
        let (vocab, n_embd) = (self.vocab_size, self.n_embd);
        match (&self.weight, &self.norm) {
            (Weight::F32(w), Some(nw)) => match compute {
                Some(c) => c.fused_rmsnorm_linear_f32(hidden, nw, w, vocab, n_embd),
                None => fused_rmsnorm_linear_f32_cpu(hidden, nw, w, vocab, n_embd),
            },
            (Weight::F32(w), None) => matvec_f32_simd(w, hidden, vocab, n_embd),
            (Weight::Quantized(raw, dtype), norm) => {
                let mut x = hidden.to_vec();
                if let Some(nw) = norm {
                    rmsnorm_f32_fast(&mut x, nw, 1e-5);
                }
                let y = match compute {
                    Some(c) => c.matvec_quantized(raw, &x, vocab, n_embd, *dtype),
                    None => matvec_quantized_cpu(raw, &x, vocab, n_embd, *dtype),
                };
                y.unwrap_or_else(|e| {
                    warn!("Output projection failed: {e}");
                    vec![0.0; vocab]
                })
            }
            (Weight::Missing, _) => vec![0.0; vocab],
        }
    }
}
