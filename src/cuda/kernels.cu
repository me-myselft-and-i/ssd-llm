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
