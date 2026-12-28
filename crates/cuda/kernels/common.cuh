// Shared by decode.cu and prefill.cu; the host prepends it after its #defines.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define DT_F32 0
#define DT_F16 1
#define DT_Q4K 12
#define DT_Q5K 13
#define DT_Q6K 14

// Prologue of a matvec/GEMM input: residual update, optional post-norm of a pending branch, pre-norm.
struct Pro {
    int mode;
    const float* in;    // PLAIN: [NT][K]
    const float* xres;  // RESNORM: residual stream [NT][K]
    const float* f;     // RESNORM: pending branch output added after its post-norm (nullable)
    const float* pw;    // post-norm weight for f
    const float* nw;    // pre-norm weight
    float* xout;        // updated residual (written by block 0)
    float eps;
    float scale;        // RESNORM: residual multiplied after the update (0 = 1); Gemma layer_output_scale
    const float* mul;   // epilogue: out = gelu(acc) * mul[t * mul_stride + row] (Gemma per-layer input gate)
    int mul_stride;
};

struct Mat { const u8* q; const u8* sc; const u16* d; int dtype; int rows; int K; };

__device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = l < (int)(blockDim.x >> 5) ? red[l] : 0.f;
    return warp_sum(t);
}
// tanh via exp: tanhf inflated matvec registers enough to halve occupancy
__device__ __forceinline__ float gelu_tanh(float x) {
    const float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    return x - x / (1.f + __expf(2.f * u));
}
__device__ __forceinline__ void mma_k16(int* c, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma_k32(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void q4k_sm(const u8* sc, int j, int& s, int& m) {
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}
__device__ __forceinline__ float q5k_elem(const u8* blk, int j) {
    const int g = j >> 6, w = j & 63, hi = w >= 32, l = w & 31, sub = 2 * g + hi;
    int s, mn;
    q4k_sm(blk + 4, sub, s, mn);
    const u8 qb = blk[48 + g * 32 + l];
    const int q = (hi ? qb >> 4 : qb & 15) | (((blk[16 + l] >> sub) & 1) << 4);
    return h2f(*(const u16*)blk) * s * q - h2f(*(const u16*)(blk + 2)) * mn;
}

// lane holds dims lane*DPL ..; NEOX pairs (i, i+NROT/2) for i < NROT/2 sit in lanes l and l ^ (NROT/2/DPL).
template <int HD_, int NROT_>
__device__ __forceinline__ void norm_rope(float* v, const float* nw, const float* inv_freq, int pos, float eps) {
    constexpr int DPL_ = HD_ / 32;
    const int lane = threadIdx.x & 31;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < DPL_; i++) ss += v[i] * v[i];
    const float rn = rsqrtf(warp_sum(ss) / HD_ + eps);
#pragma unroll
    for (int i = 0; i < DPL_; i++) v[i] *= rn * nw[lane * DPL_ + i];
    constexpr int xo = NROT_ / 2 / DPL_;
#pragma unroll
    for (int i = 0; i < DPL_; i++) {
        const float other = __shfl_xor_sync(0xffffffffu, v[i], xo);
        const int d = lane * DPL_ + i;
        if (d < NROT_) {
            float s, c;
            sincosf((float)pos * inv_freq[d & (NROT_ / 2 - 1)], &s, &c);
            v[i] = d < NROT_ / 2 ? v[i] * c - other * s : other * s + v[i] * c;
        }
    }
}
