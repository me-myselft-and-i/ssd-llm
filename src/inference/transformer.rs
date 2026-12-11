//! Transformer forward pass — layer-by-layer streaming inference with KV cache

use crate::inference::attention::multi_head_attention_fused_rope;
use crate::inference::feed_forward::{feed_forward, feed_forward_gpu};
use crate::inference::kv_cache::KvCache;
use crate::inference::lora::LoraManager;
use crate::inference::moe::{self, ExpertWeights, MoeConfig};
use crate::inference::output_head::OutputHead;
use crate::inference::sampler::{MirostatMode, Sampler};
use crate::inference::tokenizer::SimpleTokenizer;
use crate::metal::compute::MetalCompute;
use crate::metal::gpu::MetalGpu;
use crate::model::cache::{CachedLayer, LayerCache};
use crate::model::gguf::GgufFile;
use crate::ssd::prefetch::{PrefetchStrategy, Prefetcher};
use crate::ssd::streamer::SsdStreamer;
use anyhow::{bail, Result};
use std::time::Instant;
use tracing::{debug, info, warn};

/// Default RoPE theta base for standard LLaMA-family models
const DEFAULT_ROPE_THETA: f32 = 10000.0;

pub struct InferenceConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub stop_sequences: Vec<String>,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// Tail-Free Sampling z parameter (0.0 = disabled, 0.95 = typical)
    pub tfs_z: f32,
    /// Mirostat mode: 0 = disabled, 1 = v1, 2 = v2
    pub mirostat: u8,
    /// Mirostat target surprise (tau), default 5.0
    pub mirostat_tau: f32,
    /// Mirostat learning rate (eta), default 0.1
    pub mirostat_eta: f32,
    /// GBNF grammar string for constrained generation (empty = disabled)
    pub grammar: String,
    /// Min-P filtering threshold (0.0 = disabled, 0.05–0.2 typical)
    pub min_p: f32,
    /// Optional seed for reproducible sampling (None = random)
    pub seed: Option<u64>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            max_tokens: 512,
            stop_sequences: Vec::new(),
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            tfs_z: 0.0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            grammar: String::new(),
            min_p: 0.0,
            seed: None,
        }
    }
}

/// Build the appropriate sampler from inference configuration
fn build_sampler(config: &InferenceConfig) -> Sampler {
    let sampler = match config.mirostat {
        1 => Sampler::with_mirostat(
            config.temperature,
            MirostatMode::V1,
            config.mirostat_tau,
            config.mirostat_eta,
        ),
        2 => Sampler::with_mirostat(
            config.temperature,
            MirostatMode::V2,
            config.mirostat_tau,
            config.mirostat_eta,
        ),
        _ => {
            if config.tfs_z > 0.0 && config.tfs_z < 1.0 {
                Sampler::with_tfs(
                    config.temperature,
                    config.top_k,
                    config.top_p,
                    config.tfs_z,
                    config.repetition_penalty,
                    config.frequency_penalty,
                    config.presence_penalty,
                )
            } else {
                Sampler::with_min_p(
                    config.temperature,
                    config.top_k,
                    config.top_p,
                    config.min_p,
                    config.repetition_penalty,
                    config.frequency_penalty,
                    config.presence_penalty,
                )
            }
        }
    };
    if let Some(seed) = config.seed {
        sampler.with_seed(seed)
    } else {
        sampler
    }
}

pub struct GenerationResult {
    pub text: String,
    pub token_count: usize,
    pub tokens_per_sec: f64,
    pub prompt_tokens: usize,
    pub kv_cache_bytes: usize,
}

/// Batch prefill: process multiple tokens through all layers efficiently.
/// Loads each layer once and processes all tokens through it before moving to the next layer.
/// This minimizes SSD reads compared to the per-token approach.
pub fn batch_prefill(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    token_embeddings: &[Vec<f32>], // one embedding per token
    start_position: usize,
    prefetcher: &Prefetcher,
) -> Result<Vec<f32>> {
    batch_prefill_lora(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        token_embeddings,
        start_position,
        prefetcher,
        None,
    )
}

/// Batch prefill with optional LoRA adapter support.
///
/// v1.35: Uses fused Metal GPU kernels for attention (QKV+RoPE) and FFN (SwiGLU).
pub fn batch_prefill_lora(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    token_embeddings: &[Vec<f32>],
    start_position: usize,
    prefetcher: &Prefetcher,
    mut lora: Option<&mut LoraManager>,
) -> Result<Vec<f32>> {
    let n_layers = gguf.n_layers();
    let n_embd = gguf.n_embd() as usize;
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let moe_config = detect_moe_config(gguf);
    let n_tokens = token_embeddings.len();

    if n_tokens == 0 {
        return Ok(vec![0.0f32; n_embd]);
    }

    // Initialize Metal compute once for the entire prefill
    // Shared: creating these per call recompiled shaders for every token on macOS.
    let metal_compute = MetalCompute::shared();
    let metal_gpu = MetalGpu::shared();

    // Initialize hidden states from embeddings
    let mut hidden_states: Vec<Vec<f32>> = token_embeddings.to_vec();
    let prefill_start = std::time::Instant::now();
    let mut load_time = std::time::Duration::ZERO;

    for layer_idx in 0..n_layers {
        // Issue prefetch for next layer(s)
        prefetcher.on_layer_start(layer_idx, n_layers, streamer, gguf, layer_cache);

        // Load layer once
        let load_start = std::time::Instant::now();
        if layer_cache.get(layer_idx).is_none() {
            let mut layer = streamer.load_layer(gguf, layer_idx)?;
            // Apply LoRA adapters to layer weights before caching
            if let Some(ref mut mgr) = lora {
                apply_lora_to_layer(&mut layer, mgr);
            }
            layer_cache.insert(layer_idx, layer);
        }

        load_time += load_start.elapsed();
        let cached = layer_cache.get(layer_idx).unwrap();

        // Without Metal, run the whole prompt through this layer as a batch:
        // each weight is read once per batch instead of once per token.
        if metal_gpu.is_none()
            && moe_config.is_none()
            && prefill_layer_batched(
                cached,
                layer_idx,
                &mut hidden_states,
                kv_cache.layer_mut(layer_idx as usize),
                start_position,
                n_head,
                n_head_kv,
                head_dim,
                metal_compute,
            )
        {
            prefetcher.on_layer_done(layer_idx, streamer, gguf);
            continue;
        }

        // Process ALL tokens through this layer before moving to the next
        for (t, hidden_state) in hidden_states.iter_mut().enumerate().take(n_tokens) {
            let position = start_position + t;

            // 1. RMS Norm (pre-attention)
            let mut attn_input = hidden_state.clone();
            if let Some(norm_w) = find_tensor_in_layer(cached, "attn_norm.weight", layer_idx) {
                rms_norm(&mut attn_input, norm_w);
            }

            // 2. Self-Attention with KV cache (fused QKV + RoPE on GPU)
            if let (Some(wq), Some(wk), Some(wv), Some(wo)) = (
                find_tensor_in_layer(cached, "attn_q.weight", layer_idx),
                find_tensor_in_layer(cached, "attn_k.weight", layer_idx),
                find_tensor_in_layer(cached, "attn_v.weight", layer_idx),
                find_tensor_in_layer(cached, "attn_output.weight", layer_idx),
            ) {
                let kv_layer = kv_cache.layer_mut(layer_idx as usize);
                let attn_output = multi_head_attention_fused_rope(
                    &attn_input,
                    wq,
                    wk,
                    wv,
                    wo,
                    n_head,
                    n_head_kv,
                    head_dim,
                    position,
                    kv_layer,
                    metal_compute,
                    DEFAULT_ROPE_THETA,
                );
                // Fused: residual add + FFN RMSNorm
                let ffn_norm_w = find_tensor_in_layer(cached, "ffn_norm.weight", layer_idx);
                if let Some(norm_w) = ffn_norm_w {
                    let ffn_input = if let Some(mc) = metal_compute {
                        mc.fused_post_attn_norm_f32(hidden_state, &attn_output, norm_w, 1e-5)
                    } else {
                        crate::metal::compute::fused_post_attn_norm_f32_cpu(
                            hidden_state,
                            &attn_output,
                            norm_w,
                            1e-5,
                        )
                    };

                    if let Some(ffn_output) = run_ffn_or_moe_gpu(
                        &ffn_input,
                        cached,
                        layer_idx,
                        moe_config.as_ref(),
                        n_embd,
                        metal_gpu,
                    ) {
                        for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                            *h += f;
                        }
                    }
                } else {
                    for (i, hs) in hidden_state.iter_mut().enumerate() {
                        *hs += attn_output.get(i).copied().unwrap_or(0.0);
                    }
                    let ffn_input = hidden_state.clone();
                    if let Some(ffn_output) = run_ffn_or_moe_gpu(
                        &ffn_input,
                        cached,
                        layer_idx,
                        moe_config.as_ref(),
                        n_embd,
                        metal_gpu,
                    ) {
                        for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                            *h += f;
                        }
                    }
                }
            }
        }

        // Signal layer done for eviction
        prefetcher.on_layer_done(layer_idx, streamer, gguf);
    }

    debug!(
        "Prefill: {} tokens, {:.0} ms loading layers, {:.0} ms compute",
        n_tokens,
        load_time.as_secs_f64() * 1e3,
        (prefill_start.elapsed() - load_time).as_secs_f64() * 1e3
    );

    // Return the last token's hidden state (needed for generation)
    Ok(hidden_states.pop().unwrap_or_else(|| vec![0.0f32; n_embd]))
}

/// One layer of prefill for all prompt tokens at once: batched Q/K/V, output
/// and FFN projections (GPU via CUDA when available, else multi-threaded
/// CPU), with each token's causal attention computed in parallel.
///
/// Returns `false`, changing nothing, if the layer lacks a tensor this path
/// needs; the caller then uses the per-token path.
#[allow(clippy::too_many_arguments)]
fn prefill_layer_batched(
    cached: &CachedLayer,
    layer_idx: u32,
    hidden: &mut [Vec<f32>],
    kv_layer: &mut crate::inference::kv_cache::LayerKvCache,
    start_position: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    compute: Option<&MetalCompute>,
) -> bool {
    use crate::metal::compute::{
        feed_forward_batched_f32_cpu, matmul_f32_cpu, rope_f32_multi_head,
    };
    let t = |name| find_tensor_in_layer(cached, name, layer_idx);
    let (
        Some(attn_norm),
        Some(wq),
        Some(wk),
        Some(wv),
        Some(wo),
        Some(ffn_norm),
        Some(wg),
        Some(wu),
        Some(wd),
    ) = (
        t("attn_norm.weight"),
        t("attn_q.weight"),
        t("attn_k.weight"),
        t("attn_v.weight"),
        t("attn_output.weight"),
        t("ffn_norm.weight"),
        t("ffn_gate.weight"),
        t("ffn_up.weight"),
        t("ffn_down.weight"),
    )
    else {
        return false;
    };
    let n_tok = hidden.len();
    let n_embd = hidden.first().map_or(0, |h| h.len());
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    if n_tok == 0
        || n_embd == 0
        || wq.len() < q_dim * n_embd
        || wk.len() < kv_dim * n_embd
        || wv.len() < kv_dim * n_embd
        || wo.len() < n_embd * q_dim
    {
        return false;
    }
    let matmul = |w: &[f32], xs: &[f32], out: usize, inp: usize| match compute {
        Some(c) => c.matmul_f32(w, xs, n_tok, out, inp),
        None => matmul_f32_cpu(w, xs, n_tok, out, inp),
    };
    let normed = |hidden: &[Vec<f32>], w: &[f32]| -> Vec<f32> {
        let mut xs = Vec::with_capacity(n_tok * n_embd);
        for h in hidden {
            let mut x = h.clone();
            rms_norm(&mut x, w);
            xs.extend_from_slice(&x);
        }
        xs
    };

    // Attention: projections for all tokens, RoPE, append to the KV cache.
    let xs = normed(hidden, attn_norm);
    let mut q = matmul(wq, &xs, q_dim, n_embd);
    let mut k = matmul(wk, &xs, kv_dim, n_embd);
    let v = matmul(wv, &xs, kv_dim, n_embd);
    for i in 0..n_tok {
        let pos = start_position + i;
        rope_f32_multi_head(
            &mut q[i * q_dim..(i + 1) * q_dim],
            head_dim,
            n_head,
            pos,
            DEFAULT_ROPE_THETA,
        );
        rope_f32_multi_head(
            &mut k[i * kv_dim..(i + 1) * kv_dim],
            head_dim,
            n_head_kv,
            pos,
            DEFAULT_ROPE_THETA,
        );
    }
    let base_len = kv_layer.seq_len();
    for i in 0..n_tok {
        kv_layer.append(
            k[i * kv_dim..(i + 1) * kv_dim].to_vec(),
            v[i * kv_dim..(i + 1) * kv_dim].to_vec(),
        );
    }
    // Causal: token i attends to everything cached before it plus itself.
    let mut attn = vec![0.0f32; n_tok * q_dim];
    let kv_ref = &*kv_layer;
    let work = n_tok * (base_len + n_tok) * q_dim;
    crate::metal::compute::par_rows_by(&mut attn, q_dim, work, |first, out| {
        for (j, o) in out.chunks_mut(q_dim).enumerate() {
            let i = first + j;
            let qi = &q[i * q_dim..(i + 1) * q_dim];
            let a = crate::inference::attention::attend_cached(
                qi,
                kv_ref,
                base_len + i + 1,
                n_head,
                n_head_kv,
                head_dim,
            );
            o.copy_from_slice(&a);
        }
    });
    let o = matmul(wo, &attn, n_embd, q_dim);
    for (i, h) in hidden.iter_mut().enumerate() {
        for (hv, ov) in h.iter_mut().zip(&o[i * n_embd..(i + 1) * n_embd]) {
            *hv += ov;
        }
    }

    // Feed-forward.
    let xs = normed(hidden, ffn_norm);
    let f = match compute {
        Some(c) => c.feed_forward_batched_f32(&xs, n_tok, wg, wu, wd, n_embd),
        None => feed_forward_batched_f32_cpu(&xs, n_tok, wg, wu, wd, n_embd),
    };
    for (i, h) in hidden.iter_mut().enumerate() {
        for (hv, fv) in h.iter_mut().zip(&f[i * n_embd..(i + 1) * n_embd]) {
            *hv += fv;
        }
    }
    true
}

/// Run transformer forward pass (public entry point for speculative decoding)
#[allow(clippy::ptr_arg)]
pub fn forward_pass_pub(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    hidden_state: &mut Vec<f32>,
    position: usize,
    prefetcher: &Prefetcher,
) -> Result<()> {
    forward_pass(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        hidden_state,
        position,
        prefetcher,
        None,
    )
}

/// Run transformer forward pass for a single token through all layers (with KV cache).
///
/// v1.35: Uses fused Metal GPU kernels when available:
/// - Fused QKV + RoPE projection (1 dispatch instead of 5)
/// - Fused SwiGLU FFN (1 dispatch instead of 4)
/// - Fused residual + RMSNorm
///   Falls back to CPU SIMD paths transparently when Metal is unavailable.
#[allow(clippy::ptr_arg)]
fn forward_pass(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    hidden_state: &mut Vec<f32>,
    position: usize,
    prefetcher: &Prefetcher,
    mut lora: Option<&mut LoraManager>,
) -> Result<()> {
    let n_layers = gguf.n_layers();
    let n_embd = gguf.n_embd() as usize;
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let moe_config = detect_moe_config(gguf);

    // Initialize Metal compute once for the entire forward pass
    // Shared: creating these per call recompiled shaders for every token on macOS.
    let metal_compute = MetalCompute::shared();
    let metal_gpu = MetalGpu::shared();

    for layer_idx in 0..n_layers {
        // Issue prefetch for next layer(s)
        prefetcher.on_layer_start(layer_idx, n_layers, streamer, gguf, layer_cache);

        // Load layer into cache if not present
        if layer_cache.get(layer_idx).is_none() {
            let mut layer = streamer.load_layer(gguf, layer_idx)?;
            if let Some(ref mut mgr) = lora {
                apply_lora_to_layer(&mut layer, mgr);
            }
            layer_cache.insert(layer_idx, layer);
        }

        let cached = layer_cache.get(layer_idx).unwrap();

        // 1. RMS Norm (pre-attention)
        let mut attn_input = hidden_state.clone();
        if let Some(norm_w) = find_tensor_in_layer(cached, "attn_norm.weight", layer_idx) {
            rms_norm(&mut attn_input, norm_w);
        }

        // 2. Self-Attention with KV cache (fused QKV + RoPE on GPU when available)
        if let (Some(wq), Some(wk), Some(wv), Some(wo)) = (
            find_tensor_in_layer(cached, "attn_q.weight", layer_idx),
            find_tensor_in_layer(cached, "attn_k.weight", layer_idx),
            find_tensor_in_layer(cached, "attn_v.weight", layer_idx),
            find_tensor_in_layer(cached, "attn_output.weight", layer_idx),
        ) {
            let kv_layer = kv_cache.layer_mut(layer_idx as usize);
            let attn_output = multi_head_attention_fused_rope(
                &attn_input,
                wq,
                wk,
                wv,
                wo,
                n_head,
                n_head_kv,
                head_dim,
                position,
                kv_layer,
                metal_compute,
                DEFAULT_ROPE_THETA,
            );
            // Fused: residual add + FFN RMSNorm (eliminates clone + separate norm)
            let ffn_norm_w = find_tensor_in_layer(cached, "ffn_norm.weight", layer_idx);
            if let Some(norm_w) = ffn_norm_w {
                let ffn_input = if let Some(mc) = metal_compute {
                    mc.fused_post_attn_norm_f32(hidden_state, &attn_output, norm_w, 1e-5)
                } else {
                    crate::metal::compute::fused_post_attn_norm_f32_cpu(
                        hidden_state,
                        &attn_output,
                        norm_w,
                        1e-5,
                    )
                };

                // Feed-Forward Network (dense or MoE) — GPU-accelerated
                if let Some(ffn_output) = run_ffn_or_moe_gpu(
                    &ffn_input,
                    cached,
                    layer_idx,
                    moe_config.as_ref(),
                    n_embd,
                    metal_gpu,
                ) {
                    for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                        *h += f;
                    }
                }
            } else {
                // No norm weight: just residual add + run FFN without norm
                for (i, hs) in hidden_state.iter_mut().enumerate() {
                    *hs += attn_output.get(i).copied().unwrap_or(0.0);
                }
                let ffn_input = hidden_state.clone();
                if let Some(ffn_output) = run_ffn_or_moe_gpu(
                    &ffn_input,
                    cached,
                    layer_idx,
                    moe_config.as_ref(),
                    n_embd,
                    metal_gpu,
                ) {
                    for (h, f) in hidden_state.iter_mut().zip(ffn_output.iter()) {
                        *h += f;
                    }
                }
            }
        }

        // Signal layer done for eviction
        prefetcher.on_layer_done(layer_idx, streamer, gguf);
    }

    Ok(())
}

/// Detect MoE configuration from GGUF metadata
pub fn detect_moe_config(gguf: &GgufFile) -> Option<MoeConfig> {
    if gguf.is_moe() {
        let config = MoeConfig::new(gguf.n_experts() as usize, gguf.n_experts_used() as usize);
        if config.validate() {
            info!(
                "MoE model detected: {} experts, {} used per token",
                config.n_experts, config.n_experts_used
            );
            return Some(config);
        }
    }
    None
}

/// Run FFN or MoE-FFN with GPU acceleration when available.
/// For dense FFN: uses fused SwiGLU Metal kernel (1 dispatch vs 4 separate ops).
/// For MoE: uses GPU-accelerated gating + expert dispatch when available.
pub fn run_ffn_or_moe_gpu(
    ffn_input: &[f32],
    cached: &CachedLayer,
    layer_idx: u32,
    moe_config: Option<&MoeConfig>,
    n_embd: usize,
    gpu: Option<&MetalGpu>,
) -> Option<Vec<f32>> {
    // Check for MoE: look for expert tensors and gate
    if let Some(config) = moe_config {
        let gate_key = format!("blk.{}.ffn_gate_inp.weight", layer_idx);
        if let Some(gate_weights) = cached.tensors.get(&gate_key) {
            let mut experts: Vec<Option<ExpertWeights<'_>>> =
                (0..config.n_experts).map(|_| None).collect();
            let mut all_found = true;

            for (expert_idx, slot) in experts.iter_mut().enumerate().take(config.n_experts) {
                let eg = format!("blk.{}.ffn_gate.{}.weight", layer_idx, expert_idx);
                let eu = format!("blk.{}.ffn_up.{}.weight", layer_idx, expert_idx);
                let ed = format!("blk.{}.ffn_down.{}.weight", layer_idx, expert_idx);

                if let (Some(wg), Some(wu), Some(wd)) = (
                    cached.tensors.get(&eg),
                    cached.tensors.get(&eu),
                    cached.tensors.get(&ed),
                ) {
                    *slot = Some(ExpertWeights {
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    });
                } else {
                    all_found = false;
                    break;
                }
            }

            if all_found {
                let expert_refs: Vec<ExpertWeights<'_>> =
                    experts.into_iter().map(|e| e.unwrap()).collect();
                return Some(moe::moe_forward(
                    ffn_input,
                    gate_weights,
                    &expert_refs,
                    config,
                    n_embd,
                ));
            }
        }
    }

    // Standard dense FFN with GPU acceleration
    if let (Some(w_gate), Some(w_up), Some(w_down)) = (
        find_tensor_in_layer(cached, "ffn_gate.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_up.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_down.weight", layer_idx),
    ) {
        Some(feed_forward_gpu(
            ffn_input, w_gate, w_up, w_down, n_embd, gpu,
        ))
    } else {
        None
    }
}

/// Run FFN or MoE-FFN depending on layer tensors (CPU-only legacy path).
/// For MoE: uses gating network to select top-K experts, runs only those.
/// For dense: runs standard SwiGLU FFN.
pub fn run_ffn_or_moe(
    ffn_input: &[f32],
    cached: &CachedLayer,
    layer_idx: u32,
    moe_config: Option<&MoeConfig>,
    n_embd: usize,
) -> Option<Vec<f32>> {
    // Check for MoE: look for expert tensors and gate
    if let Some(config) = moe_config {
        let gate_key = format!("blk.{}.ffn_gate_inp.weight", layer_idx);
        if let Some(gate_weights) = cached.tensors.get(&gate_key) {
            // Collect expert weights
            let mut experts: Vec<Option<ExpertWeights<'_>>> =
                (0..config.n_experts).map(|_| None).collect();
            let mut all_found = true;

            for (expert_idx, slot) in experts.iter_mut().enumerate().take(config.n_experts) {
                let eg = format!("blk.{}.ffn_gate.{}.weight", layer_idx, expert_idx);
                let eu = format!("blk.{}.ffn_up.{}.weight", layer_idx, expert_idx);
                let ed = format!("blk.{}.ffn_down.{}.weight", layer_idx, expert_idx);

                if let (Some(wg), Some(wu), Some(wd)) = (
                    cached.tensors.get(&eg),
                    cached.tensors.get(&eu),
                    cached.tensors.get(&ed),
                ) {
                    *slot = Some(ExpertWeights {
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    });
                } else {
                    all_found = false;
                    break;
                }
            }

            if all_found {
                let expert_refs: Vec<ExpertWeights<'_>> =
                    experts.into_iter().map(|e| e.unwrap()).collect();
                return Some(moe::moe_forward(
                    ffn_input,
                    gate_weights,
                    &expert_refs,
                    config,
                    n_embd,
                ));
            }
        }
    }

    // Standard dense FFN fallback
    if let (Some(w_gate), Some(w_up), Some(w_down)) = (
        find_tensor_in_layer(cached, "ffn_gate.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_up.weight", layer_idx),
        find_tensor_in_layer(cached, "ffn_down.weight", layer_idx),
    ) {
        Some(feed_forward(ffn_input, w_gate, w_up, w_down, n_embd))
    } else {
        None
    }
}

/// Helper: find a tensor in a cached layer by suffix
pub fn find_tensor_in_layer<'a>(
    cached: &'a CachedLayer,
    suffix: &str,
    layer_idx: u32,
) -> Option<&'a Vec<f32>> {
    let full_name = format!("blk.{}.{}", layer_idx, suffix);
    cached.tensors.get(&full_name)
}

/// Apply all LoRA adapters to a cached layer's tensors in-place.
/// This modifies the cached layer so subsequent reads automatically include LoRA deltas.
fn apply_lora_to_layer(cached: &mut CachedLayer, lora: &mut LoraManager) {
    let tensor_names: Vec<String> = cached.tensors.keys().cloned().collect();
    for name in tensor_names {
        if lora.has_weight(&name) {
            if let Some(weight) = cached.tensors.get_mut(&name) {
                lora.apply_to_weight(&name, weight);
            }
        }
    }
}

/// RMS Normalization in-place
#[allow(clippy::ptr_arg)]
pub fn rms_norm(x: &mut Vec<f32>, weight: &[f32]) {
    crate::metal::compute::rmsnorm_f32_fast(x, weight, 1e-5);
}

/// Generate text token by token with KV cache
pub fn generate(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    prompt: &str,
    config: &InferenceConfig,
) -> Result<GenerationResult> {
    let n_embd = gguf.n_embd() as usize;
    let n_layers = gguf.n_layers();
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let vocab_size = gguf.vocab_size() as usize;
    let n_ctx = gguf.n_ctx() as usize;

    if n_embd == 0 || n_layers == 0 {
        bail!("Invalid model: n_embd={}, n_layers={}", n_embd, n_layers);
    }

    info!(
        "Model: arch={}, layers={}, embd={}, heads={}/{}, vocab={}, ctx={}",
        gguf.architecture(),
        n_layers,
        n_embd,
        n_head,
        n_head_kv,
        vocab_size,
        n_ctx
    );

    let prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let sampler = build_sampler(config);

    // Parse grammar if provided
    let grammar_acceptor = if !config.grammar.is_empty() {
        match crate::inference::grammar::parse_grammar(&config.grammar) {
            Ok(g) => Some(crate::inference::grammar::GrammarAcceptor::new(g)),
            Err(e) => {
                warn!("Failed to parse grammar, ignoring: {}", e);
                None
            }
        }
    } else {
        None
    };
    let mut grammar_state = grammar_acceptor;

    // Initialize KV cache
    let mut kv_cache = KvCache::new(n_layers as usize, n_head_kv, head_dim, n_ctx);

    let tokenizer = SimpleTokenizer::from_gguf(gguf);
    let tokens = tokenizer.encode(prompt);
    let prompt_len = tokens.len();
    info!("Prompt tokens: {}", prompt_len);

    let mut generated_tokens = Vec::new();
    let mut hidden_state = vec![0.0f32; n_embd];

    let start = Instant::now();

    // Batch prefill: load embeddings once, process layer-by-layer across all tokens
    {
        // One row per prompt token instead of dequantizing the whole table.
        let token_embeddings: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| embed_token(gguf, streamer, t, n_embd))
            .collect();

        hidden_state = batch_prefill(
            gguf,
            streamer,
            layer_cache,
            &mut kv_cache,
            &token_embeddings,
            0,
            &prefetcher,
        )?;
    }

    let prefill_time = start.elapsed();
    info!(
        "Prefill (batch): {} tokens in {:.2}ms ({:.1} tok/s)",
        prompt_len,
        prefill_time.as_millis(),
        prompt_len as f64 / prefill_time.as_secs_f64()
    );

    // Generation phase (decode). The output head is loaded once, not per token.
    let head = OutputHead::load(gguf, streamer, vocab_size, n_embd);
    let decode_start = Instant::now();
    for pos in tokens.len()..tokens.len() + config.max_tokens {
        if kv_cache.is_full() {
            info!("KV cache full at seq_len={}, stopping", pos);
            break;
        }

        let mut logits = head.logits(&hidden_state, MetalCompute::shared());

        // Apply grammar constraints to logits
        if let Some(ref acceptor) = grammar_state {
            let token_strings: Vec<String> = (0..vocab_size)
                .map(|id| tokenizer.decode(&[id as u32]))
                .collect();
            crate::inference::grammar::apply_grammar_mask(&mut logits, acceptor, &token_strings);
        }

        let token_id = sampler.sample(&logits);

        if token_id == tokenizer.eos_id || token_id == 0 {
            break;
        }

        generated_tokens.push(token_id);

        // Advance grammar state with the generated token
        if let Some(ref mut acceptor) = grammar_state {
            let token_str = tokenizer.decode(&[token_id]);
            acceptor.accept_str(&token_str);
        }

        // Embed new token (one row, not the whole table) and forward
        if let Ok(row) = streamer.load_tensor_row_f32(gguf, "token_embd.weight", token_id as usize)
        {
            if row.len() == n_embd {
                hidden_state = row;
            }
        }

        forward_pass(
            gguf,
            streamer,
            layer_cache,
            &mut kv_cache,
            &mut hidden_state,
            pos,
            &prefetcher,
            None,
        )?;
    }

    let decode_time = decode_start.elapsed();
    let token_count = generated_tokens.len();
    let tokens_per_sec = if decode_time.as_secs_f64() > 0.0 {
        token_count as f64 / decode_time.as_secs_f64()
    } else {
        0.0
    };

    info!(
        "Decode: {} tokens in {:.2}ms ({:.1} tok/s), KV cache: {:.2} MB",
        token_count,
        decode_time.as_millis(),
        tokens_per_sec,
        kv_cache.size_bytes() as f64 / (1024.0 * 1024.0)
    );

    let text = tokenizer.decode(&generated_tokens);

    Ok(GenerationResult {
        text,
        token_count,
        tokens_per_sec,
        prompt_tokens: prompt_len,
        kv_cache_bytes: kv_cache.size_bytes(),
    })
}

/// Embedding of one token: a single dequantized row of `token_embd.weight`
/// (zeros if the token is out of range or the table is missing).
/// Embedding row for `token`, read from the mmap (zeros if unavailable).
pub(crate) fn embed_token(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    token: u32,
    n_embd: usize,
) -> Vec<f32> {
    streamer
        .load_tensor_row_f32(gguf, "token_embd.weight", token as usize)
        .ok()
        .filter(|row| row.len() == n_embd)
        .unwrap_or_else(|| vec![0.0; n_embd])
}

/// Matrix-vector multiplication: hidden_state (n_embd) × weight (vocab_size × n_embd) → logits (vocab_size)
fn matmul_1d(x: &[f32], weight: &[f32], output_dim: usize) -> Vec<f32> {
    crate::metal::compute::matvec_f32_simd(weight, x, output_dim, x.len())
}

/// Streaming generator — yields one token at a time
pub struct StreamingGenerator<'a> {
    gguf: &'a GgufFile,
    streamer: &'a SsdStreamer,
    layer_cache: &'a mut LayerCache,
    kv_cache: KvCache,
    hidden_state: Vec<f32>,
    tokenizer: SimpleTokenizer,
    sampler: Sampler,
    prefetcher: Prefetcher,
    position: usize,
    remaining: usize,
    done: bool,
    /// Loaded on the first token, then reused.
    head: Option<OutputHead<'a>>,
}

impl<'a> StreamingGenerator<'a> {
    /// Get the next generated token as a string, or None if done
    pub fn next_token(&mut self) -> Result<Option<String>> {
        if self.done || self.remaining == 0 {
            return Ok(None);
        }

        if self.kv_cache.is_full() {
            self.done = true;
            return Ok(None);
        }

        let n_embd = self.gguf.n_embd() as usize;
        let vocab_size = self.gguf.vocab_size() as usize;

        let head = self
            .head
            .get_or_insert_with(|| OutputHead::load(self.gguf, self.streamer, vocab_size, n_embd));
        let logits = head.logits(&self.hidden_state, MetalCompute::shared());

        let token_id = self.sampler.sample(&logits);

        if token_id == self.tokenizer.eos_id || token_id == 0 {
            self.done = true;
            return Ok(None);
        }

        let token_text = self.tokenizer.decode_token(token_id);

        // Embed new token (one row, not the whole table) and forward
        if let Ok(row) =
            self.streamer
                .load_tensor_row_f32(self.gguf, "token_embd.weight", token_id as usize)
        {
            if row.len() == n_embd {
                self.hidden_state = row;
            }
        }

        forward_pass(
            self.gguf,
            self.streamer,
            self.layer_cache,
            &mut self.kv_cache,
            &mut self.hidden_state,
            self.position,
            &self.prefetcher,
            None,
        )?;

        self.position += 1;
        self.remaining -= 1;

        Ok(Some(token_text))
    }
}

/// Compute embeddings for input text.
///
/// Runs the full forward pass through all transformer layers, then applies
/// final RMS norm. Returns the last-token hidden state as the embedding vector,
/// optionally L2-normalized.
pub fn embed(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    text: &str,
    normalize: bool,
) -> Result<EmbeddingResult> {
    let n_embd = gguf.n_embd() as usize;
    let n_layers = gguf.n_layers();
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let n_ctx = gguf.n_ctx() as usize;

    if n_embd == 0 || n_layers == 0 {
        bail!("Invalid model: n_embd={}, n_layers={}", n_embd, n_layers);
    }

    let prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let tokenizer = SimpleTokenizer::from_gguf(gguf);
    let tokens = tokenizer.encode(text);
    let prompt_tokens = tokens.len();

    let mut kv_cache = KvCache::new(n_layers as usize, n_head_kv, head_dim, n_ctx);

    // Batch prefill
    let embeddings_data = streamer
        .load_named_tensor_f32(gguf, "token_embd.weight")
        .ok();
    let mut token_embeddings: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
    for &token_id in &tokens {
        let mut emb = vec![0.0f32; n_embd];
        if let Some(ref emb_data) = embeddings_data {
            let s = token_id as usize * n_embd;
            let e = s + n_embd;
            if e <= emb_data.len() {
                emb = emb_data[s..e].to_vec();
            }
        }
        token_embeddings.push(emb);
    }

    let mut hidden_state = batch_prefill(
        gguf,
        streamer,
        layer_cache,
        &mut kv_cache,
        &token_embeddings,
        0,
        &prefetcher,
    )?;

    // Apply final RMS norm
    if let Ok(norm_w) = streamer.load_named_tensor_f32(gguf, "output_norm.weight") {
        rms_norm(&mut hidden_state, &norm_w);
    }

    // Optionally L2-normalize
    if normalize {
        let norm = hidden_state.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for x in &mut hidden_state {
                *x /= norm;
            }
        }
    }

    Ok(EmbeddingResult {
        embedding: hidden_state,
        prompt_tokens,
    })
}

/// Result of embedding extraction
pub struct EmbeddingResult {
    pub embedding: Vec<f32>,
    pub prompt_tokens: usize,
}

/// Create a streaming generator that yields tokens one at a time
pub fn generate_streaming<'a>(
    gguf: &'a GgufFile,
    streamer: &'a SsdStreamer,
    layer_cache: &'a mut LayerCache,
    prompt: &str,
    config: &InferenceConfig,
) -> Result<StreamingGenerator<'a>> {
    let n_embd = gguf.n_embd() as usize;
    let n_layers = gguf.n_layers();
    let n_head = gguf.n_head() as usize;
    let n_head_kv = gguf.n_head_kv() as usize;
    let head_dim = n_embd / n_head;
    let n_ctx = gguf.n_ctx() as usize;

    if n_embd == 0 || n_layers == 0 {
        anyhow::bail!("Invalid model: n_embd={}, n_layers={}", n_embd, n_layers);
    }

    let prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let sampler = build_sampler(config);
    let tokenizer = SimpleTokenizer::from_gguf(gguf);
    let tokens = tokenizer.encode(prompt);

    let mut kv_cache = KvCache::new(n_layers as usize, n_head_kv, head_dim, n_ctx);
    let mut hidden_state = vec![0.0f32; n_embd];

    // Batch prefill — load embedding tensor once, layer-major traversal
    {
        // One row per prompt token instead of dequantizing the whole table.
        let token_embeddings: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| embed_token(gguf, streamer, t, n_embd))
            .collect();

        hidden_state = batch_prefill(
            gguf,
            streamer,
            layer_cache,
            &mut kv_cache,
            &token_embeddings,
            0,
            &prefetcher,
        )?;
    }

    Ok(StreamingGenerator {
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        hidden_state,
        tokenizer,
        sampler,
        prefetcher,
        position: tokens.len(),
        remaining: config.max_tokens,
        done: false,
        head: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 1000.0 - 0.5)
            .collect()
    }

    /// The batched prefill layer must match running the tokens one by one
    /// through the per-token path, including after earlier cached tokens.
    #[test]
    fn test_prefill_layer_batched_matches_per_token() {
        let (n_embd, n_head, n_head_kv, n_ff) = (64, 4, 2, 96);
        let head_dim = n_embd / n_head;
        let kv_dim = n_head_kv * head_dim;
        let mut tensors = std::collections::HashMap::new();
        for (i, (name, n)) in [
            ("attn_norm", n_embd),
            ("attn_q", n_embd * n_embd),
            ("attn_k", kv_dim * n_embd),
            ("attn_v", kv_dim * n_embd),
            ("attn_output", n_embd * n_embd),
            ("ffn_norm", n_embd),
            ("ffn_gate", n_ff * n_embd),
            ("ffn_up", n_ff * n_embd),
            ("ffn_down", n_embd * n_ff),
        ]
        .into_iter()
        .enumerate()
        {
            tensors.insert(format!("blk.0.{name}.weight"), data(n, i as u32 + 1));
        }
        let layer = CachedLayer {
            layer_idx: 0,
            tensors,
            size_bytes: 0,
        };
        let w = |n: &str| find_tensor_in_layer(&layer, n, 0).unwrap();
        let (n_past, n_tok) = (3, 7);
        let tokens: Vec<Vec<f32>> = (0..n_past + n_tok)
            .map(|t| data(n_embd, 100 + t as u32))
            .collect();

        // Reference: every token through the per-token path.
        let mut kv_ref = crate::inference::kv_cache::LayerKvCache::new(n_head_kv, head_dim);
        let mut want = Vec::new();
        for (pos, tok) in tokens.iter().enumerate() {
            let mut h = tok.clone();
            let mut x = h.clone();
            rms_norm(&mut x, w("attn_norm.weight"));
            let a = crate::inference::attention::multi_head_attention_fused_rope(
                &x,
                w("attn_q.weight"),
                w("attn_k.weight"),
                w("attn_v.weight"),
                w("attn_output.weight"),
                n_head,
                n_head_kv,
                head_dim,
                pos,
                &mut kv_ref,
                None,
                DEFAULT_ROPE_THETA,
            );
            let f_in = crate::metal::compute::fused_post_attn_norm_f32_cpu(
                &mut h,
                &a,
                w("ffn_norm.weight"),
                1e-5,
            );
            let f = crate::inference::feed_forward::feed_forward(
                &f_in,
                w("ffn_gate.weight"),
                w("ffn_up.weight"),
                w("ffn_down.weight"),
                n_embd,
            );
            h.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
            want.push(h);
        }

        // Batched: the first n_past tokens one at a time, then the rest as a batch.
        let mut kv = crate::inference::kv_cache::LayerKvCache::new(n_head_kv, head_dim);
        let mut past: Vec<Vec<f32>> = tokens[..n_past].to_vec();
        for (i, h) in past.iter_mut().enumerate() {
            let mut one = vec![h.clone()];
            assert!(prefill_layer_batched(
                &layer, 0, &mut one, &mut kv, i, n_head, n_head_kv, head_dim, None
            ));
            *h = one.pop().unwrap();
        }
        let mut batch: Vec<Vec<f32>> = tokens[n_past..].to_vec();
        assert!(prefill_layer_batched(
            &layer, 0, &mut batch, &mut kv, n_past, n_head, n_head_kv, head_dim, None
        ));
        assert_eq!(kv.seq_len(), n_past + n_tok);
        for (t, got) in past.iter().chain(&batch).enumerate() {
            for (g, w) in got.iter().zip(&want[t]) {
                assert!((g - w).abs() < 1e-4, "token {t}: got {g}, want {w}");
            }
        }
    }

    #[test]
    fn test_prefill_layer_batched_declines_incomplete_layer() {
        let layer = CachedLayer {
            layer_idx: 0,
            tensors: std::collections::HashMap::new(),
            size_bytes: 0,
        };
        let mut kv = crate::inference::kv_cache::LayerKvCache::new(1, 4);
        let mut h = vec![vec![1.0f32; 4]];
        assert!(!prefill_layer_batched(
            &layer, 0, &mut h, &mut kv, 0, 1, 1, 4, None
        ));
        assert_eq!(kv.seq_len(), 0);
        assert_eq!(h[0], vec![1.0f32; 4]);
    }

    #[test]
    fn test_inference_config_default() {
        let config = InferenceConfig::default();
        assert!((config.temperature - 0.7).abs() < 1e-6);
        assert_eq!(config.top_k, 40);
        assert!((config.top_p - 0.9).abs() < 1e-6);
        assert_eq!(config.max_tokens, 512);
        assert!((config.min_p - 0.0).abs() < 1e-6);
        assert!(config.seed.is_none());
        assert!((config.repetition_penalty - 1.0).abs() < 1e-6);
        assert_eq!(config.mirostat, 0);
    }

    #[test]
    fn test_build_sampler_with_min_p() {
        let config = InferenceConfig {
            min_p: 0.1,
            ..Default::default()
        };
        // Should not panic
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }

    #[test]
    fn test_build_sampler_with_seed_deterministic() {
        let config = InferenceConfig {
            seed: Some(42),
            temperature: 1.0,
            ..Default::default()
        };
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        let s1 = build_sampler(&config);
        let s2 = build_sampler(&config);
        let t1: Vec<u32> = (0..10).map(|_| s1.sample(&logits)).collect();
        let t2: Vec<u32> = (0..10).map(|_| s2.sample(&logits)).collect();
        assert_eq!(t1, t2, "Seeded build_sampler should be deterministic");
    }

    #[test]
    fn test_build_sampler_mirostat_mode() {
        let config = InferenceConfig {
            mirostat: 2,
            ..Default::default()
        };
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }

    #[test]
    fn test_build_sampler_tfs() {
        let config = InferenceConfig {
            tfs_z: 0.95,
            ..Default::default()
        };
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }
}
