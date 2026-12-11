//  Metal Compute Shaders for ssd-llm
//  GPU-accelerated kernels for transformer inference on Apple Silicon

#include <metal_stdlib>
using namespace metal;

// ============================================================
// Matrix-Vector Multiply: y = W × x
// W: (out_dim, in_dim), x: (in_dim,), y: (out_dim,)
// Each thread computes one output element
// ============================================================
kernel void matvec_f32(
    device const float* W       [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant uint& out_dim      [[buffer(3)]],
    constant uint& in_dim       [[buffer(4)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid >= out_dim) return;

    float sum = 0.0;
    uint row_offset = tid * in_dim;

    // Process 4 elements at a time for better throughput
    uint i = 0;
    for (; i + 3 < in_dim; i += 4) {
        sum += W[row_offset + i]     * x[i]
             + W[row_offset + i + 1] * x[i + 1]
             + W[row_offset + i + 2] * x[i + 2]
             + W[row_offset + i + 3] * x[i + 3];
    }
    for (; i < in_dim; i++) {
        sum += W[row_offset + i] * x[i];
    }

    y[tid] = sum;
}

// ============================================================
// RMS Normalization
// Phase 1: Compute sum of squares (parallel reduction)
// Phase 2: Normalize with weight
// ============================================================
kernel void rmsnorm_sumsq(
    device const float* x       [[buffer(0)]],
    device float* partial_sums  [[buffer(1)]],
    constant uint& n            [[buffer(2)]],
    uint tid                    [[thread_position_in_grid]],
    uint tcount                 [[threads_per_grid]]
) {
    float sum = 0.0;
    for (uint i = tid; i < n; i += tcount) {
        sum += x[i] * x[i];
    }
    partial_sums[tid] = sum;
}

kernel void rmsnorm_normalize(
    device float* x             [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    constant float& inv_rms     [[buffer(2)]],
    constant uint& n            [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid >= n) return;
    x[tid] = x[tid] * inv_rms * weight[tid];
}

// ============================================================
// Softmax (numerically stable)
// Phase 1: Find max (reduction)
// Phase 2: Compute exp(x - max) and sum
// Phase 3: Normalize by sum
// ============================================================
kernel void softmax_exp(
    device float* x             [[buffer(0)]],
    constant float& max_val     [[buffer(1)]],
    device float* partial_sums  [[buffer(2)]],
    constant uint& n            [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]],
    uint tcount                 [[threads_per_grid]]
) {
    float sum = 0.0;
    for (uint i = tid; i < n; i += tcount) {
        float val = exp(x[i] - max_val);
        x[i] = val;
        sum += val;
    }
    partial_sums[tid] = sum;
}

kernel void softmax_normalize(
    device float* x             [[buffer(0)]],
    constant float& inv_sum     [[buffer(1)]],
    constant uint& n            [[buffer(2)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid >= n) return;
    x[tid] *= inv_sum;
}

// ============================================================
// RoPE (Rotary Position Embedding)
// Applied in-place to pairs of elements
// ============================================================
kernel void rope_f32(
    device float* x             [[buffer(0)]],
    constant uint& head_dim     [[buffer(1)]],
    constant uint& n_heads      [[buffer(2)]],
    constant uint& position     [[buffer(3)]],
    constant float& theta_base  [[buffer(4)]],
    uint tid                    [[thread_position_in_grid]]
) {
    uint half_dim = head_dim / 2;
    uint total_pairs = n_heads * half_dim;
    if (tid >= total_pairs) return;

    uint head = tid / half_dim;
    uint pair = tid % half_dim;
    uint base_idx = head * head_dim + pair * 2;

    float freq = 1.0 / pow(theta_base, float(pair * 2) / float(head_dim));
    float angle = float(position) * freq;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

    float x0 = x[base_idx];
    float x1 = x[base_idx + 1];
    x[base_idx]     = x0 * cos_val - x1 * sin_val;
    x[base_idx + 1] = x0 * sin_val + x1 * cos_val;
}

// ============================================================
// SiLU activation: x * sigmoid(x) = x / (1 + exp(-x))
// ============================================================
kernel void silu_f32(
    device float* x             [[buffer(0)]],
    constant uint& n            [[buffer(1)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid >= n) return;
    float val = x[tid];
    x[tid] = val / (1.0 + exp(-val));
}

// ============================================================
// Element-wise multiply: out = a * b
// ============================================================
kernel void elementwise_mul_f32(
    device const float* a       [[buffer(0)]],
    device const float* b       [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant uint& n            [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid >= n) return;
    out[tid] = a[tid] * b[tid];
}

// ============================================================
// Flash Attention — Fused QK scoring + online softmax + V accumulation
// One thread per query head. Iterates over all KV positions in a single
// pass using the online softmax algorithm (Milakov & Gimelshein, 2018).
//
// Memory layout:
//   q_heads:   [n_head × head_dim]  — pre-projected, RoPE'd query vectors
//   k_cache:   [seq_len × n_head_kv × head_dim] — key cache (row-major)
//   v_cache:   [seq_len × n_head_kv × head_dim] — value cache (row-major)
//   output:    [n_head × head_dim]  — attention output per head
//   params:    {n_head, n_head_kv, head_dim, seq_len, window_start, window_end}
//
// Supports GQA: multiple Q heads share one KV head (kv_group_size = n_head/n_head_kv).
// head_dim must be ≤ 256 (covers all practical LLMs: 64, 80, 96, 128).
// ============================================================
kernel void flash_attention_f32(
    device const float* q_heads  [[buffer(0)]],
    device const float* k_cache  [[buffer(1)]],
    device const float* v_cache  [[buffer(2)]],
    device float* output         [[buffer(3)]],
    constant uint* params        [[buffer(4)]],
    uint tid                     [[thread_position_in_grid]]
) {
    const uint n_head      = params[0];
    const uint n_head_kv   = params[1];
    const uint head_dim    = params[2];
    const uint seq_len     = params[3];
    const uint window_start = params[4];
    const uint window_end  = params[5];

    if (tid >= n_head) return;

    const uint h = tid;
    const uint kv_group_size = max(n_head / n_head_kv, 1u);
    const uint kv_h = h / kv_group_size;
    const float scale = rsqrt(float(head_dim));

    float running_max = -INFINITY;
    float running_sum = 0.0;

    // Per-head output accumulator (head_dim ≤ 256)
    float acc[256];
    for (uint d = 0; d < head_dim && d < 256; d++) {
        acc[d] = 0.0;
    }

    const uint q_off = h * head_dim;
    const uint eff_end = min(window_end, seq_len);
    const uint hd4 = (head_dim / 4) * 4;

    for (uint pos = window_start; pos < eff_end; pos++) {
        // Q · K dot product with 4-wide unrolling
        float dot = 0.0;
        const uint k_off = pos * n_head_kv * head_dim + kv_h * head_dim;
        for (uint d = 0; d < hd4; d += 4) {
            dot += q_heads[q_off + d]     * k_cache[k_off + d]
                 + q_heads[q_off + d + 1] * k_cache[k_off + d + 1]
                 + q_heads[q_off + d + 2] * k_cache[k_off + d + 2]
                 + q_heads[q_off + d + 3] * k_cache[k_off + d + 3];
        }
        for (uint d = hd4; d < head_dim; d++) {
            dot += q_heads[q_off + d] * k_cache[k_off + d];
        }
        const float score = dot * scale;

        // Online softmax update
        const uint v_off = pos * n_head_kv * head_dim + kv_h * head_dim;
        if (score > running_max) {
            const float correction = exp(running_max - score);
            running_sum *= correction;
            for (uint d = 0; d < head_dim && d < 256; d++) {
                acc[d] *= correction;
            }
            running_max = score;
        }

        const float weight = exp(score - running_max);
        running_sum += weight;

        for (uint d = 0; d < head_dim && d < 256; d++) {
            acc[d] += weight * v_cache[v_off + d];
        }
    }

    // Normalize and write output
    const uint out_off = h * head_dim;
    if (running_sum > 0.0) {
        const float inv_sum = 1.0 / running_sum;
        for (uint d = 0; d < head_dim && d < 256; d++) {
            output[out_off + d] = acc[d] * inv_sum;
        }
    } else {
        for (uint d = 0; d < head_dim && d < 256; d++) {
            output[out_off + d] = 0.0;
        }
    }
}

// ============================================================
// Fused Residual Add + RMSNorm
// Phase 1: x[i] += residual[i], then compute partial sum of squares
// Phase 2: normalize x[i] = x[i] * inv_rms * weight[i]
// Saves one full memory pass over the hidden state compared to
// separate residual add + rmsnorm.
// ============================================================
kernel void fused_residual_rmsnorm_sumsq(
    device float* x              [[buffer(0)]],  // in-place: hidden state (modified)
    device const float* residual [[buffer(1)]],  // residual to add
    device float* partial_sums   [[buffer(2)]],  // partial sum-of-squares output
    constant uint& n             [[buffer(3)]],  // vector dimension
    uint tid                     [[thread_position_in_grid]],
    uint tcount                  [[threads_per_grid]]
) {
    float sum = 0.0;
    for (uint i = tid; i < n; i += tcount) {
        float val = x[i] + residual[i];
        x[i] = val;
        sum += val * val;
    }
    partial_sums[tid] = sum;
}

// Phase 2 reuses the existing rmsnorm_normalize kernel (same signature).

// ============================================================
// Fused SwiGLU: out[row] = silu(dot(w_gate[row], x)) * dot(w_up[row], x)
// Each thread computes one output element of the intermediate vector.
// Fuses gate_proj matvec + silu + up_proj matvec + element-wise multiply
// into a single dispatch, halving memory round-trips.
// ============================================================
kernel void fused_swiglu_f32(
    device const float* w_gate   [[buffer(0)]],  // [n_ff, n_embd]
    device const float* w_up     [[buffer(1)]],  // [n_ff, n_embd]
    device const float* x        [[buffer(2)]],  // [n_embd]
    device float* out            [[buffer(3)]],  // [n_ff]
    constant uint& n_ff          [[buffer(4)]],
    constant uint& n_embd        [[buffer(5)]],
    uint tid                     [[thread_position_in_grid]]
) {
    if (tid >= n_ff) return;

    const uint row_off = tid * n_embd;
    float gate_dot = 0.0;
    float up_dot = 0.0;

    // Fused dot products: read x once, accumulate both projections
    for (uint i = 0; i < n_embd; i++) {
        float xi = x[i];
        gate_dot += w_gate[row_off + i] * xi;
        up_dot   += w_up[row_off + i]   * xi;
    }

    // SiLU(gate) * up
    float silu_gate = gate_dot / (1.0 + exp(-gate_dot));
    out[tid] = silu_gate * up_dot;
}

// ============================================================
// Fused QKV Projection + RoPE: compute Q, K, V and apply Rotary
// Position Embeddings in a single dispatch.
// Each thread computes one output element of the combined Q+K+V space,
// then applies RoPE rotation to Q and K elements in-place.
// V elements pass through unchanged.
//
// Buffer layout:
//   wq: [q_dim, n_embd], wk: [kv_dim, n_embd], wv: [kv_dim, n_embd]
//   x:  [n_embd]
//   q_out: [q_dim], k_out: [kv_dim], v_out: [kv_dim]
//   params: {q_dim, kv_dim, n_embd, head_dim, position, theta_base_bits}
//
// RoPE is applied to Q (n_head_q heads) and K (n_head_kv heads).
// For each head, dimension pairs (2i, 2i+1) are rotated by:
//   angle = position * freq, where freq = 1/theta^(2i/head_dim)
// ============================================================
kernel void fused_qkv_rope_f32(
    device const float* wq       [[buffer(0)]],
    device const float* wk       [[buffer(1)]],
    device const float* wv       [[buffer(2)]],
    device const float* x        [[buffer(3)]],
    device float* q_out          [[buffer(4)]],
    device float* k_out          [[buffer(5)]],
    device float* v_out          [[buffer(6)]],
    constant uint* params        [[buffer(7)]],
    uint tid                     [[thread_position_in_grid]]
) {
    const uint q_dim    = params[0];
    const uint kv_dim   = params[1];
    const uint n_embd   = params[2];
    const uint head_dim = params[3];
    const uint position = params[4];
    const float theta_base = as_type<float>(params[5]);

    const uint total = q_dim + kv_dim + kv_dim;
    if (tid >= total) return;

    // Determine which projection and row
    device const float* w;
    uint row;
    uint projection; // 0=Q, 1=K, 2=V

    if (tid < q_dim) {
        w = wq;
        row = tid;
        projection = 0;
    } else if (tid < q_dim + kv_dim) {
        w = wk;
        row = tid - q_dim;
        projection = 1;
    } else {
        w = wv;
        row = tid - q_dim - kv_dim;
        projection = 2;
    }

    // Compute matvec dot product
    const uint row_off = row * n_embd;
    float sum = 0.0;
    uint i = 0;
    for (; i + 3 < n_embd; i += 4) {
        sum += w[row_off + i]     * x[i]
             + w[row_off + i + 1] * x[i + 1]
             + w[row_off + i + 2] * x[i + 2]
             + w[row_off + i + 3] * x[i + 3];
    }
    for (; i < n_embd; i++) {
        sum += w[row_off + i] * x[i];
    }

    // Write result
    device float* out;
    if (projection == 0) {
        out = q_out;
    } else if (projection == 1) {
        out = k_out;
    } else {
        out = v_out;
    }
    out[row] = sum;

    // Apply RoPE to Q and K (V passes through)
    // RoPE works on pairs (2i, 2i+1) within each head.
    // We need to synchronize pairs — each even-index thread handles its pair.
    if (projection == 2) return; // V: no RoPE

    uint dim_in_head = row % head_dim;

    // Only even-indexed dimensions initiate the pair rotation
    // Odd dimensions are handled by their even partner
    if (dim_in_head % 2 != 0) return;

    // Ensure the partner exists
    if (row + 1 >= (projection == 0 ? q_dim : kv_dim)) return;

    uint pair_idx = dim_in_head / 2;
    float freq = 1.0 / pow(theta_base, float(pair_idx * 2) / float(head_dim));
    float angle = float(position) * freq;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

    // Read the pair, rotate, write back
    // Use threadgroup_barrier to ensure both values are written before rotation
    // Actually, since we wrote out[row] above and the partner thread also wrote
    // out[row+1], we need a memory fence. But Metal dispatch doesn't guarantee
    // ordering between threads. So we must compute both dot products here.

    // Recompute the partner's dot product (row+1)
    const uint partner_row = row + 1;
    const uint partner_row_off = partner_row * n_embd;
    float sum1 = 0.0;
    uint j = 0;
    for (; j + 3 < n_embd; j += 4) {
        sum1 += w[partner_row_off + j]     * x[j]
              + w[partner_row_off + j + 1] * x[j + 1]
              + w[partner_row_off + j + 2] * x[j + 2]
              + w[partner_row_off + j + 3] * x[j + 3];
    }
    for (; j < n_embd; j++) {
        sum1 += w[partner_row_off + j] * x[j];
    }

    // Apply rotation: [cos -sin; sin cos] * [x0; x1]
    float x0 = sum;
    float x1 = sum1;
    out[row]     = x0 * cos_val - x1 * sin_val;
    out[row + 1] = x0 * sin_val + x1 * cos_val;
}

// ============================================================
// Fused QKV Projection: compute Q, K, V in a single dispatch
// Each thread computes one output row across all three matrices.
// tid in [0, q_dim + kv_dim + kv_dim) maps to Q, K, or V output.
// Single read of x[] shared across all three projections.
// ============================================================
kernel void fused_qkv_f32(
    device const float* wq       [[buffer(0)]],  // [q_dim, n_embd]
    device const float* wk       [[buffer(1)]],  // [kv_dim, n_embd]
    device const float* wv       [[buffer(2)]],  // [kv_dim, n_embd]
    device const float* x        [[buffer(3)]],  // [n_embd]
    device float* q_out          [[buffer(4)]],  // [q_dim]
    device float* k_out          [[buffer(5)]],  // [kv_dim]
    device float* v_out          [[buffer(6)]],  // [kv_dim]
    constant uint& q_dim         [[buffer(7)]],
    constant uint& kv_dim        [[buffer(8)]],
    constant uint& n_embd        [[buffer(9)]],
    uint tid                     [[thread_position_in_grid]]
) {
    const uint total = q_dim + kv_dim + kv_dim;
    if (tid >= total) return;

    // Determine which projection and row
    device const float* w;
    device float* out;
    uint row;

    if (tid < q_dim) {
        w = wq;
        out = q_out;
        row = tid;
    } else if (tid < q_dim + kv_dim) {
        w = wk;
        out = k_out;
        row = tid - q_dim;
    } else {
        w = wv;
        out = v_out;
        row = tid - q_dim - kv_dim;
    }

    const uint row_off = row * n_embd;
    float sum = 0.0;

    // 4-wide accumulation for throughput
    uint i = 0;
    for (; i + 3 < n_embd; i += 4) {
        sum += w[row_off + i]     * x[i]
             + w[row_off + i + 1] * x[i + 1]
             + w[row_off + i + 2] * x[i + 2]
             + w[row_off + i + 3] * x[i + 3];
    }
    for (; i < n_embd; i++) {
        sum += w[row_off + i] * x[i];
    }

    out[row] = sum;
}

// ============================================================
// Fused MoE Gating: gate logits + softmax + top-K selection
// Single dispatch replaces CPU gating for Mixture of Experts.
// ============================================================

/// Compute gate logits: logits[i] = dot(gate_weights[i], x)
kernel void moe_gate_logits(
    device const float* gate_weights [[buffer(0)]],  // [n_experts, n_embd]
    device const float* x            [[buffer(1)]],   // [n_embd]
    device float* logits             [[buffer(2)]],   // [n_experts]
    constant uint& n_embd            [[buffer(3)]],
    constant uint& n_experts         [[buffer(4)]],
    uint tid                         [[thread_position_in_grid]])
{
    if (tid >= n_experts) return;

    float sum = 0.0f;
    uint base = tid * n_embd;
    uint i = 0;
    for (; i + 3 < n_embd; i += 4) {
        float4 g = float4(gate_weights[base + i],
                          gate_weights[base + i + 1],
                          gate_weights[base + i + 2],
                          gate_weights[base + i + 3]);
        float4 v = float4(x[i], x[i + 1], x[i + 2], x[i + 3]);
        sum += dot(g, v);
    }
    for (; i < n_embd; i++) {
        sum += gate_weights[base + i] * x[i];
    }
    logits[tid] = sum;
}

/// Softmax + top-K selection (single-threaded for small n_experts ≤ 64)
/// Writes sorted top-K indices and re-normalized weights.
kernel void moe_topk_softmax(
    device float* logits             [[buffer(0)]],   // [n_experts] (consumed)
    device uint* top_indices         [[buffer(1)]],   // [n_experts_used]
    device float* top_weights        [[buffer(2)]],   // [n_experts_used]
    constant uint& n_experts         [[buffer(3)]],
    constant uint& n_experts_used    [[buffer(4)]],
    uint tid                         [[thread_position_in_grid]])
{
    if (tid != 0) return;

    // Stable softmax
    float max_val = logits[0];
    for (uint i = 1; i < n_experts; i++) {
        max_val = max(max_val, logits[i]);
    }
    float sum = 0.0f;
    for (uint i = 0; i < n_experts; i++) {
        logits[i] = exp(logits[i] - max_val);
        sum += logits[i];
    }
    if (sum > 0.0f) {
        for (uint i = 0; i < n_experts; i++) {
            logits[i] /= sum;
        }
    }

    // Greedy top-K
    for (uint k = 0; k < n_experts_used; k++) {
        float best = -1.0f;
        uint best_idx = 0;
        for (uint i = 0; i < n_experts; i++) {
            bool used = false;
            for (uint j = 0; j < k; j++) {
                if (top_indices[j] == i) { used = true; break; }
            }
            if (!used && logits[i] > best) {
                best = logits[i];
                best_idx = i;
            }
        }
        top_indices[k] = best_idx;
        top_weights[k] = best;
    }

    // Re-normalize selected weights
    float wsum = 0.0f;
    for (uint k = 0; k < n_experts_used; k++) {
        wsum += top_weights[k];
    }
    if (wsum > 0.0f) {
        for (uint k = 0; k < n_experts_used; k++) {
            top_weights[k] /= wsum;
        }
    }
}

// ============================================================
// Fused MoE Expert FFN: SwiGLU for a single expert, weighted accumulation
// Each thread computes one intermediate dimension element.
// Runs once per selected expert, accumulating into the output buffer.
// ============================================================
kernel void moe_expert_swiglu(
    device const float* x            [[buffer(0)]],   // [n_embd] input
    device const float* w_gate       [[buffer(1)]],   // [n_ff, n_embd]
    device const float* w_up         [[buffer(2)]],   // [n_ff, n_embd]
    device float* intermediate       [[buffer(3)]],   // [n_ff] scratch
    constant uint& n_ff              [[buffer(4)]],
    constant uint& n_embd            [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]])
{
    if (tid >= n_ff) return;

    uint base = tid * n_embd;

    // gate = dot(w_gate[tid], x)
    float gate_val = 0.0f;
    float up_val = 0.0f;
    uint i = 0;
    for (; i + 3 < n_embd; i += 4) {
        float4 xv = float4(x[i], x[i+1], x[i+2], x[i+3]);
        gate_val += dot(float4(w_gate[base+i], w_gate[base+i+1], w_gate[base+i+2], w_gate[base+i+3]), xv);
        up_val   += dot(float4(w_up[base+i],   w_up[base+i+1],   w_up[base+i+2],   w_up[base+i+3]),   xv);
    }
    for (; i < n_embd; i++) {
        gate_val += w_gate[base + i] * x[i];
        up_val   += w_up[base + i]   * x[i];
    }

    // SiLU(gate) * up
    float silu_gate = gate_val / (1.0f + exp(-gate_val));
    intermediate[tid] = silu_gate * up_val;
}

// ============================================================
// Fused RMSNorm + Output Projection: logits = (W_out × rmsnorm(x))
// Two-phase kernel:
//   Phase 1: Parallel reduction to compute sum-of-squares of x
//   Phase 2: Each thread computes one logit = dot(W_out[row], norm(x))
// This eliminates the intermediate normalized hidden state buffer.
// ============================================================

/// Phase 1: Compute sum of squares and element count for RMSNorm,
/// then fuse with output projection in a single dispatch.
/// Each thread computes one output logit, normalizing x on-the-fly.
///
/// For vocab_size up to ~128K this is efficient since each thread
/// reads x once (n_embd typically 4096-8192), and the weight matrix
/// is read in a streaming pattern.
kernel void fused_rmsnorm_linear_f32(
    device const float* x            [[buffer(0)]],   // [n_embd] hidden state
    device const float* norm_weight  [[buffer(1)]],   // [n_embd] RMSNorm weight
    device const float* out_weight   [[buffer(2)]],   // [vocab_size, n_embd] output projection
    device float* logits             [[buffer(3)]],   // [vocab_size] output logits
    constant uint& vocab_size        [[buffer(4)]],
    constant uint& n_embd            [[buffer(5)]],
    constant float& eps              [[buffer(6)]],
    device float* rms_inv            [[buffer(7)]],   // [1] pre-computed inv_rms (0 = needs compute)
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= vocab_size) return;

    // Read pre-computed inv_rms
    float inv_rms = rms_inv[0];

    // Compute dot product: logit = dot(out_weight[tid], rmsnorm(x))
    //   = dot(out_weight[tid], x * inv_rms * norm_weight)
    //   = inv_rms * dot(out_weight[tid] * norm_weight, x)
    // We fuse the norm_weight multiplication into the dot product.
    uint row_off = tid * n_embd;
    float sum = 0.0f;

    uint i = 0;
    for (; i + 3 < n_embd; i += 4) {
        float4 xv = float4(x[i], x[i+1], x[i+2], x[i+3]);
        float4 nw = float4(norm_weight[i], norm_weight[i+1], norm_weight[i+2], norm_weight[i+3]);
        float4 wv = float4(out_weight[row_off+i], out_weight[row_off+i+1],
                           out_weight[row_off+i+2], out_weight[row_off+i+3]);
        sum += dot(wv * nw, xv);
    }
    for (; i < n_embd; i++) {
        sum += out_weight[row_off + i] * norm_weight[i] * x[i];
    }

    logits[tid] = sum * inv_rms;
}

// ============================================================
// Fused Post-Attention Residual + FFN RMSNorm
//
// After attention, the transformer does:
//   hidden_state[i] += attn_output[i]          (residual connection)
//   ffn_input[i] = rmsnorm(hidden_state[i])    (normalize for FFN)
//
// This kernel fuses all three operations (residual add, sum-of-squares,
// normalize+weight) into two phases, eliminating the hidden_state clone
// and saving two full memory passes per transformer layer.
//
// Phase 1: hidden[i] += attn[i], accumulate partial sumsq → partial_sums
// Phase 2: ffn_out[i] = hidden[i] * inv_rms * norm_weight[i]
//          (hidden_state is NOT modified in phase 2, preserving the
//           un-normalized residual for the next residual connection)
// ============================================================

/// Phase 1: residual add + partial sum-of-squares
kernel void fused_post_attn_norm_sumsq(
    device float* hidden         [[buffer(0)]],  // [n_embd] in-place: += attn
    device const float* attn     [[buffer(1)]],  // [n_embd] attention output
    device float* partial_sums   [[buffer(2)]],  // [threads] partial sumsq
    constant uint& n             [[buffer(3)]],  // n_embd
    uint tid                     [[thread_position_in_grid]],
    uint tcount                  [[threads_per_grid]]
) {
    float sum = 0.0;
    for (uint i = tid; i < n; i += tcount) {
        float val = hidden[i] + attn[i];
        hidden[i] = val;
        sum += val * val;
    }
    partial_sums[tid] = sum;
}

/// Phase 2: produce normalized FFN input (hidden_state unchanged)
kernel void fused_post_attn_norm_apply(
    device const float* hidden   [[buffer(0)]],  // [n_embd] (read-only)
    device const float* weight   [[buffer(1)]],  // [n_embd] norm weights
    device float* ffn_out        [[buffer(2)]],  // [n_embd] normalized output
    device const float* rms_inv  [[buffer(3)]],  // [1] precomputed 1/rms
    constant uint& n             [[buffer(4)]],  // n_embd
    uint tid                     [[thread_position_in_grid]],
    uint tcount                  [[threads_per_grid]]
) {
    float inv = rms_inv[0];
    for (uint i = tid; i < n; i += tcount) {
        ffn_out[i] = hidden[i] * inv * weight[i];
    }
}

/// Compute inverse RMS for fused_rmsnorm_linear (single-thread utility kernel)
kernel void compute_inv_rms(
    device const float* x     [[buffer(0)]],   // [n_embd]
    device float* rms_inv     [[buffer(1)]],   // [1] output
    constant uint& n_embd     [[buffer(2)]],
    constant float& eps       [[buffer(3)]],
    uint tid                  [[thread_position_in_grid]]
) {
    if (tid != 0) return;

    float sumsq = 0.0f;
    for (uint i = 0; i < n_embd; i++) {
        sumsq += x[i] * x[i];
    }
    rms_inv[0] = rsqrt(sumsq / float(n_embd) + eps);
}
