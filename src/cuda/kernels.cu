// CUDA kernels for ssd-llm, compiled at runtime with NVRTC.
//
// Weights are stored in VRAM as IEEE fp16 (raw bits in unsigned short) to fit
// twice as many layers in device memory; activations and accumulation are f32.
// No CUDA headers are included so NVRTC needs no include path.

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("{ .reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// dot(row, x) for one fp16 row, computed by a whole warp; result valid in lane 0.
__device__ __forceinline__ float row_dot(const unsigned short* __restrict__ row,
                                         const float* __restrict__ x,
                                         int in_dim, int lane) {
    float sum = 0.0f;
    if ((in_dim & 7) == 0) {
        // 8 halves (16 bytes) per load. Row starts are 16-byte aligned because
        // in_dim % 8 == 0 and device allocations are 256-byte aligned.
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int n8 = in_dim >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 p = row8[i];
            float4 a = x4[2 * i];
            float4 b = x4[2 * i + 1];
            sum += h2f((unsigned short)(p.x & 0xffffu)) * a.x;
            sum += h2f((unsigned short)(p.x >> 16)) * a.y;
            sum += h2f((unsigned short)(p.y & 0xffffu)) * a.z;
            sum += h2f((unsigned short)(p.y >> 16)) * a.w;
            sum += h2f((unsigned short)(p.z & 0xffffu)) * b.x;
            sum += h2f((unsigned short)(p.z >> 16)) * b.y;
            sum += h2f((unsigned short)(p.w & 0xffffu)) * b.z;
            sum += h2f((unsigned short)(p.w >> 16)) * b.w;
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) sum += h2f(row[i]) * x[i];
    }
    return warp_sum(sum);
}

// y[out_dim] = W[out_dim x in_dim] * x[in_dim]; one warp per output row.
extern "C" __global__ void matvec_f16w(const unsigned short* __restrict__ W,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       int out_dim, int in_dim) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (row >= out_dim) return;
    float s = row_dot(W + (size_t)row * in_dim, x, in_dim, lane);
    if (lane == 0) y[row] = s;
}

// SwiGLU first half: out[r] = silu(Wg[r] . x) * (Wu[r] . x); one warp per row.
extern "C" __global__ void swiglu_gate_up_f16w(const unsigned short* __restrict__ Wg,
                                               const unsigned short* __restrict__ Wu,
                                               const float* __restrict__ x,
                                               float* __restrict__ out,
                                               int n_ff, int n_embd) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_ff) return;
    size_t off = (size_t)row * n_embd;
    float g = row_dot(Wg + off, x, n_embd, lane);
    float u = row_dot(Wu + off, x, n_embd, lane);
    if (lane == 0) out[row] = g / (1.0f + __expf(-g)) * u;
}

// Tokens handled per warp by the batched kernels: each weight row is read once
// per tile of this many tokens instead of once per token.
#define TOK_TILE 16

// Batched projection for prefill: Y[t][row] = W[row] . X[t] for n_tok tokens.
// X is token-major (n_tok x in_dim), Y token-major (n_tok x out_dim).
// One warp per (weight row, tile of TOK_TILE tokens); grid.y = token tiles.
extern "C" __global__ void matmul_f16w(const unsigned short* __restrict__ W,
                                       const float* __restrict__ X,
                                       float* __restrict__ Y,
                                       int out_dim, int in_dim, int n_tok) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    int t0 = blockIdx.y * TOK_TILE;
    if (row >= out_dim) return;
    int nt = min(TOK_TILE, n_tok - t0);
    const unsigned short* wr = W + (size_t)row * in_dim;
    const float* xb = X + (size_t)t0 * in_dim;
    float acc[TOK_TILE];
    #pragma unroll
    for (int t = 0; t < TOK_TILE; t++) acc[t] = 0.0f;

    if ((in_dim & 7) == 0) {
        const uint4* row8 = reinterpret_cast<const uint4*>(wr);
        int n8 = in_dim >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 p = row8[i];
            float w0 = h2f((unsigned short)(p.x & 0xffffu)), w1 = h2f((unsigned short)(p.x >> 16));
            float w2 = h2f((unsigned short)(p.y & 0xffffu)), w3 = h2f((unsigned short)(p.y >> 16));
            float w4 = h2f((unsigned short)(p.z & 0xffffu)), w5 = h2f((unsigned short)(p.z >> 16));
            float w6 = h2f((unsigned short)(p.w & 0xffffu)), w7 = h2f((unsigned short)(p.w >> 16));
            #pragma unroll
            for (int t = 0; t < TOK_TILE; t++) {
                if (t < nt) {
                    const float4* x4 = reinterpret_cast<const float4*>(xb + (size_t)t * in_dim);
                    float4 a = x4[2 * i];
                    float4 b = x4[2 * i + 1];
                    acc[t] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w
                            + w4 * b.x + w5 * b.y + w6 * b.z + w7 * b.w;
                }
            }
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) {
            float w = h2f(wr[i]);
            #pragma unroll
            for (int t = 0; t < TOK_TILE; t++)
                if (t < nt) acc[t] += w * xb[(size_t)t * in_dim + i];
        }
    }
    #pragma unroll
    for (int t = 0; t < TOK_TILE; t++) {
        float s = warp_sum(acc[t]);
        if (lane == 0 && t < nt) Y[(size_t)(t0 + t) * out_dim + row] = s;
    }
}

// In place: g[i] = silu(g[i]) * u[i].
extern "C" __global__ void silu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = g[i];
        g[i] = v / (1.0f + __expf(-v)) * u[i];
    }
}
