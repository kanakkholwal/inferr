typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

// NT, HD, NROT, GQA, MV_LIST and MMV_LIST are prepended by the host at NVRTC compile time.
#ifndef ROWS
#define ROWS 1
#endif
#ifndef SBMAX
#define SBMAX 4
#endif
#define DT_F32 0
#define DT_F16 1
#define DT_Q4K 12
#define DT_Q5K 13
#define DT_Q6K 14

#define PRO_PLAIN 0
#define PRO_RESNORM 1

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

// Q6_K is repacked on upload into planes: q (ql 128B + qh 64B per block), sc (16 x i8), d (f16).
struct Mat { const u8* q; const u8* sc; const u16* d; int dtype; int rows; int K; };
struct Seg { Mat m; float* out; int out_stride; };

// Activations are quantized per 32 values to int8 in shared memory (like ggml q8_1): xq, scale xd,
// and xsum = xd * sum(q) for the Q4_K min term. dp4a then does 4 MACs per instruction.
struct XQ { const int* q; const float* d; const float* s; };

__device__ __forceinline__ u32 byte_of(u32 s, int i) { return (s >> (8 * i)) & 0xFFu; }

__device__ __forceinline__ void q4k_scales(uint4 hd, int g, u32& sa, u32& ma, u32& sb, u32& mb) {
    const u32 s0 = hd.y, s1 = hd.z, s2 = hd.w;
    if (g < 2) {
        const int j = 2 * g;
        sa = byte_of(s0, j) & 63; ma = byte_of(s1, j) & 63;
        sb = byte_of(s0, j + 1) & 63; mb = byte_of(s1, j + 1) & 63;
    } else {
        const int j = 2 * g - 4;
        sa = (byte_of(s2, j) & 0xF) | ((byte_of(s0, j) >> 6) << 4);
        ma = (byte_of(s2, j) >> 4) | ((byte_of(s1, j) >> 6) << 4);
        sb = (byte_of(s2, j + 1) & 0xF) | ((byte_of(s0, j + 1) >> 6) << 4);
        mb = (byte_of(s2, j + 1) >> 4) | ((byte_of(s1, j + 1) >> 6) << 4);
    }
}

// R rows at once; all loads of a batch are issued before any math so ~8 x 16B per lane are in flight.
// 8 lanes per 256-weight superblock, 4 superblocks per warp step.
template <int K, int R>
__device__ __forceinline__ void dot_q4k(const u8* const* rp, const XQ& x, float (*acc)[NT]) {
    constexpr int nb = K / 256, steps = (nb + 3) / 4, SB = R >= SBMAX ? 1 : SBMAX / R;
    const int lane = threadIdx.x & 31, sub = lane >> 3, p = lane & 7, g = p >> 1, half = p & 1;
#pragma unroll
    for (int s0 = 0; s0 < steps; s0 += SB) {
        uint4 hd[R][SB], qs[R][SB];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < SB; j++) {
                const int b = (s0 + j) * 4 + sub;
                if (s0 + j < steps && b < nb) {
                    const u8* blk = rp[r] + b * 144;
                    hd[r][j] = __ldg((const uint4*)blk);
                    qs[r][j] = __ldg((const uint4*)(blk + 16 + p * 16));
                }
            }
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < SB; j++) {
                const int b = (s0 + j) * 4 + sub;
                if (!(s0 + j < steps && b < nb)) continue;
#ifdef LOADONLY
                acc[r][0] += __int_as_float((hd[r][j].x ^ qs[r][j].x ^ qs[r][j].y ^ qs[r][j].z ^ qs[r][j].w) & 0x007FFFFF);
                continue;
#endif
                u32 sa, ma, sb, mb;
                q4k_scales(hd[r][j], g, sa, ma, sb, mb);
                const uint4 q = qs[r][j];
                const float d = h2f(hd[r][j].x & 0xFFFF), dm = h2f(hd[r][j].x >> 16);
                const int e0 = b * 256 + g * 64 + half * 16, ga = b * 8 + 2 * g;
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    const int* xq = x.q + (t * K + e0) / 4;
                    const int4 xl = *(const int4*)xq, xh = *(const int4*)(xq + 8);
                    int il = __dp4a((int)(q.x & 0x0F0F0F0F), xl.x, 0);
                    il = __dp4a((int)(q.y & 0x0F0F0F0F), xl.y, il);
                    il = __dp4a((int)(q.z & 0x0F0F0F0F), xl.z, il);
                    il = __dp4a((int)(q.w & 0x0F0F0F0F), xl.w, il);
                    int ih = __dp4a((int)((q.x >> 4) & 0x0F0F0F0F), xh.x, 0);
                    ih = __dp4a((int)((q.y >> 4) & 0x0F0F0F0F), xh.y, ih);
                    ih = __dp4a((int)((q.z >> 4) & 0x0F0F0F0F), xh.z, ih);
                    ih = __dp4a((int)((q.w >> 4) & 0x0F0F0F0F), xh.w, ih);
                    const float* xd = x.d + t * (K / 32) + ga;
                    float v = d * ((float)sa * xd[0] * (float)il + (float)sb * xd[1] * (float)ih);
                    if (half == 0) {
                        const float* xs = x.s + t * (K / 32) + ga;
                        v -= dm * ((float)ma * xs[0] + (float)mb * xs[1]);
                    }
                    acc[r][t] += v;
                }
            }
    }
}


// Q5_K: Q4_K plus one high bit per value in qh[32] (bit 2g / 2g+1 for the 64-group g).
template <int K, int R>
__device__ __forceinline__ void dot_q5k(const u8* const* rp, const XQ& x, float (*acc)[NT]) {
    constexpr int nb = K / 256, steps = (nb + 3) / 4, SB = R >= SBMAX ? 1 : SBMAX / R;
    const int lane = threadIdx.x & 31, sub = lane >> 3, p = lane & 7, g = p >> 1, half = p & 1;
#pragma unroll
    for (int s0 = 0; s0 < steps; s0 += SB) {
        uint4 hd[R][SB], qs[R][SB], qh[R][SB];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < SB; j++) {
                const int b = (s0 + j) * 4 + sub;
                if (s0 + j < steps && b < nb) {
                    const u8* blk = rp[r] + b * 176;
                    hd[r][j] = __ldg((const uint4*)blk);
                    qh[r][j] = __ldg((const uint4*)(blk + 16 + half * 16));
                    qs[r][j] = __ldg((const uint4*)(blk + 48 + p * 16));
                }
            }
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < SB; j++) {
                const int b = (s0 + j) * 4 + sub;
                if (!(s0 + j < steps && b < nb)) continue;
                u32 sa, ma, sb, mb;
                q4k_scales(hd[r][j], g, sa, ma, sb, mb);
                const u32 qw[4] = {qs[r][j].x, qs[r][j].y, qs[r][j].z, qs[r][j].w};
                const u32 hw[4] = {qh[r][j].x, qh[r][j].y, qh[r][j].z, qh[r][j].w};
                int lo[4], hi[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    lo[k] = (int)((qw[k] & 0x0F0F0F0F) | (((hw[k] >> (2 * g)) & 0x01010101) << 4));
                    hi[k] = (int)(((qw[k] >> 4) & 0x0F0F0F0F) | (((hw[k] >> (2 * g + 1)) & 0x01010101) << 4));
                }
                const float d = h2f(hd[r][j].x & 0xFFFF), dm = h2f(hd[r][j].x >> 16);
                const int e0 = b * 256 + g * 64 + half * 16, ga = b * 8 + 2 * g;
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    const int* xq = x.q + (t * K + e0) / 4;
                    const int4 xl = *(const int4*)xq, xh = *(const int4*)(xq + 8);
                    int il = __dp4a(lo[0], xl.x, 0); il = __dp4a(lo[1], xl.y, il); il = __dp4a(lo[2], xl.z, il); il = __dp4a(lo[3], xl.w, il);
                    int ih = __dp4a(hi[0], xh.x, 0); ih = __dp4a(hi[1], xh.y, ih); ih = __dp4a(hi[2], xh.z, ih); ih = __dp4a(hi[3], xh.w, ih);
                    const float* xd = x.d + t * (K / 32) + ga;
                    float v = d * ((float)sa * xd[0] * (float)il + (float)sb * xd[1] * (float)ih);
                    if (half == 0) {
                        const float* xs = x.s + t * (K / 32) + ga;
                        v -= dm * ((float)ma * xs[0] + (float)mb * xs[1]);
                    }
                    acc[r][t] += v;
                }
            }
    }
}

// Q6_K planes. Lane p of a superblock: ql bytes 16p..16p+15 (half h = p/4); p%4 < 2 covers quads 0,2,
// p%4 >= 2 covers quads 1,3. Each lane's 16 values per quad share one scale.
template <int K, int R>
__device__ __forceinline__ void dot_q6k(const u8* const* qp, const u8* const* scp, const u16* const* dpp, const XQ& x, float (*acc)[NT]) {
    constexpr int nb = K / 256, steps = (nb + 3) / 4, SB = R >= SBMAX ? 1 : SBMAX / R;
    const int lane = threadIdx.x & 31, sub = lane >> 3, p = lane & 7, h = p >> 2;
    const int hiq = (p & 3) >= 2, l0 = ((p & 3) * 16) & 31;
    const int qa = hiq, qb = hiq + 2, sha = 2 * qa, shb = 2 * qb;
#pragma unroll
    for (int s0 = 0; s0 < steps; s0 += SB) {
        uint4 ql[R][SB], qh[R][SB];
        int sc2[R][SB];
        u16 dd[R][SB];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < SB; j++) {
                const int b = (s0 + j) * 4 + sub;
                if (s0 + j < steps && b < nb) {
                    const u8* qbk = qp[r] + b * 192;
                    ql[r][j] = __ldg((const uint4*)(qbk + p * 16));
                    qh[r][j] = __ldg((const uint4*)(qbk + 128 + h * 32 + l0));
                    const signed char* s = (const signed char*)(scp[r] + b * 16 + h * 8 + (l0 >> 4));
                    sc2[r][j] = ((int)__ldg(s + 2 * qa) & 0xFF) | (((int)__ldg(s + 2 * qb) & 0xFF) << 8);
                    dd[r][j] = __ldg(dpp[r] + b);
                }
            }
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < SB; j++) {
                const int b = (s0 + j) * 4 + sub;
                if (!(s0 + j < steps && b < nb)) continue;
#ifdef LOADONLY
                acc[r][0] += __int_as_float((ql[r][j].x ^ ql[r][j].w ^ qh[r][j].x ^ qh[r][j].w ^ sc2[r][j] ^ dd[r][j]) & 0x007FFFFF);
                continue;
#endif
                const float d = h2f(dd[r][j]);
                const float ca = d * (float)(signed char)(sc2[r][j] & 0xFF), cb = d * (float)(signed char)(sc2[r][j] >> 8);
                const u32 qlw[4] = {ql[r][j].x, ql[r][j].y, ql[r][j].z, ql[r][j].w};
                const u32 qhw[4] = {qh[r][j].x, qh[r][j].y, qh[r][j].z, qh[r][j].w};
                int va[4], vb[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    va[k] = __vsub4((qlw[k] & 0x0F0F0F0F) | (((qhw[k] >> sha) & 0x03030303) << 4), 0x20202020);
                    vb[k] = __vsub4(((qlw[k] >> 4) & 0x0F0F0F0F) | (((qhw[k] >> shb) & 0x03030303) << 4), 0x20202020);
                }
                const int ea = b * 256 + h * 128 + qa * 32 + l0, eb = b * 256 + h * 128 + qb * 32 + l0;
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    const int4 xa = *(const int4*)(x.q + (t * K + ea) / 4), xb = *(const int4*)(x.q + (t * K + eb) / 4);
                    int ia = __dp4a(va[0], xa.x, 0); ia = __dp4a(va[1], xa.y, ia); ia = __dp4a(va[2], xa.z, ia); ia = __dp4a(va[3], xa.w, ia);
                    int ib = __dp4a(vb[0], xb.x, 0); ib = __dp4a(vb[1], xb.y, ib); ib = __dp4a(vb[2], xb.z, ib); ib = __dp4a(vb[3], xb.w, ib);
                    const float* xd = x.d + t * (K / 32);
                    acc[r][t] += ca * xd[ea >> 5] * (float)ia + cb * xd[eb >> 5] * (float)ib;
                }
            }
    }
}

// f16 weights (Gemma 4 per-layer matrices): 8 halves per lane per 16B load. Only compiled into the
// EXT matvec variant: in the shared kernel it raised registers and cost Qwen3.5 6% decode.
__device__ __forceinline__ void dot_f16(const u8* q, int row, int K, const XQ& x, float* acc) {
    const int lane = threadIdx.x & 31;
    const signed char* xq = (const signed char*)x.q;
    const u16* w = (const u16*)q + (size_t)row * K;
    for (int i = lane * 8; i < K; i += 256) {
        const uint4 wv = __ldg((const uint4*)(w + i));
        const u32 ww[4] = {wv.x, wv.y, wv.z, wv.w};
        for (int t = 0; t < NT; t++) {
            const signed char* xr = xq + t * K + i;
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) a += h2f(ww[j] & 0xFFFF) * (float)xr[2 * j] + h2f(ww[j] >> 16) * (float)xr[2 * j + 1];
            acc[t] += a * x.d[t * (K / 32) + i / 32];
        }
    }
}

template <int K, int R, bool EXT = false>
__device__ __forceinline__ void dot_rows(int dtype, const Mat* const* m, const int* rows, const XQ& x, float (*acc)[NT]) {
    constexpr int nb = K / 256;
    if (dtype == DT_Q4K) {
        const u8* rp[R];
#pragma unroll
        for (int r = 0; r < R; r++) rp[r] = m[r]->q + (size_t)rows[r] * nb * 144;
        dot_q4k<K, R>(rp, x, acc);
    } else if (dtype == DT_Q5K) {
        const u8* rp[R];
#pragma unroll
        for (int r = 0; r < R; r++) rp[r] = m[r]->q + (size_t)rows[r] * nb * 176;
        dot_q5k<K, R>(rp, x, acc);
    } else if (dtype == DT_Q6K) {
        const u8* qp[R]; const u8* scp[R]; const u16* dp[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const size_t o = (size_t)rows[r] * nb;
            qp[r] = m[r]->q + o * 192; scp[r] = m[r]->sc + o * 16; dp[r] = m[r]->d + o;
        }
        dot_q6k<K, R>(qp, scp, dp, x, acc);
    } else if (EXT && dtype == DT_F16) {
        if constexpr (EXT) for (int r = 0; r < R; r++) dot_f16(m[r]->q, rows[r], K, x, acc[r]);
    } else {
        const int lane = threadIdx.x & 31;
        const signed char* xq = (const signed char*)x.q;
        for (int r = 0; r < R; r++) {
            const float* w = (const float*)m[r]->q + (size_t)rows[r] * K;
            for (int i = lane; i < K; i += 32) {
                const float wv = w[i];
#pragma unroll
                for (int t = 0; t < NT; t++) acc[r][t] += wv * (float)xq[t * K + i] * x.d[t * (K / 32) + i / 32];
            }
        }
    }
}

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

// tanh via exp: tanhf inflated matvec registers enough to halve occupancy
__device__ __forceinline__ float gelu_tanh(float x) {
    const float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    return x - x / (1.f + __expf(2.f * u));
}
__device__ __forceinline__ float act_glu(float g, float u, int mode) { return (mode == 2 ? gelu_tanh(g) : g / (1.f + __expf(-g))) * u; }

__device__ __forceinline__ void ld8(const float* p, float* v) {
    const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Builds the int8 matvec input in shared memory. One vectorized load pass into registers: every
// block runs this before streaming weights, so its latency is paid on every launch.
// Matvec feature flags, each compiled into its own instantiation (shared branches cost registers):
#define MVF_GELU 1    // gate/up epilogue uses GELU (Gemma 4)
#define MVF_EXT 2     // f16 weights, gelu*mul epilogue, optional pre-norm (Gemma 4 per-layer block)
#define MVF_SCALE 4   // residual scale in the prologue (Gemma 4 layer_output_scale)

template <int K, int F = 0>
__device__ void prologue(const Pro& p, signed char* xq, float* xd, float* xs, float* red, int t0 = 0, int t1 = NT, bool wout = blockIdx.x == 0) {
    constexpr int CH = K / 8, PER = (CH + 255) / 256;
    const int tid = threadIdx.x;
    for (int t = t0; t < t1; t++) {
        float v[PER][8];
        if (p.mode == PRO_RESNORM) {
            float f[PER][8];
            float ssf = 0.f;
#pragma unroll
            for (int i = 0; i < PER; i++) {
                const int c = tid + i * 256;
                if (c < CH) {
                    ld8(p.xres + t * K + c * 8, v[i]);
                    if (p.f) ld8(p.f + t * K + c * 8, f[i]);
                    else for (int k = 0; k < 8; k++) f[i][k] = 0.f;
                } else for (int k = 0; k < 8; k++) v[i][k] = f[i][k] = 0.f;
#pragma unroll
                for (int k = 0; k < 8; k++) ssf += f[i][k] * f[i][k];
            }
            const float rf = p.f && p.pw ? rsqrtf(block_sum(ssf, red) / K + p.eps) : 1.f;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < PER; i++) {
                const int c = tid + i * 256;
                if (c < CH) {
                    if (p.f && p.pw) {
                        float w[8]; ld8(p.pw + c * 8, w);
#pragma unroll
                        for (int k = 0; k < 8; k++) v[i][k] += f[i][k] * rf * w[k];
                    } else if (p.f) {
#pragma unroll
                        for (int k = 0; k < 8; k++) v[i][k] += f[i][k];
                    }
                    if constexpr ((F & (MVF_EXT | MVF_SCALE)) != 0) {
                        if (p.scale != 0.f) {
#pragma unroll
                            for (int k = 0; k < 8; k++) v[i][k] *= p.scale;
                        }
                    }
                    if (wout && p.xout) {
                        float* o = p.xout + t * K + c * 8;
                        *(float4*)o = make_float4(v[i][0], v[i][1], v[i][2], v[i][3]);
                        *(float4*)(o + 4) = make_float4(v[i][4], v[i][5], v[i][6], v[i][7]);
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; k++) ss += v[i][k] * v[i][k];
            }
            // nw == null (EXT only): the matvec reads the updated residual itself (Gemma per-layer gate)
            if (!(F & MVF_EXT) || p.nw) {
                const float rn = rsqrtf(block_sum(ss, red) / K + p.eps);
#pragma unroll
                for (int i = 0; i < PER; i++) {
                    const int c = tid + i * 256;
                    if (c < CH) {
                        float w[8]; ld8(p.nw + c * 8, w);
#pragma unroll
                        for (int k = 0; k < 8; k++) v[i][k] *= rn * w[k];
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < PER; i++) {
                const int c = tid + i * 256;
                if (c < CH) ld8(p.in + t * K + c * 8, v[i]);
                else for (int k = 0; k < 8; k++) v[i][k] = 0.f;
            }
        }
        // groups of 32 values = 4 adjacent threads
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int c = tid + i * 256;
            float amax = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) amax = fmaxf(amax, fabsf(v[i][k]));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
            int qv[8], sum = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) { qv[k] = __float2int_rn(v[i][k] * id); sum += qv[k]; }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (c < CH) {
                const u32 lo = (qv[0] & 0xFF) | ((qv[1] & 0xFF) << 8) | ((qv[2] & 0xFF) << 16) | ((u32)(qv[3] & 0xFF) << 24);
                const u32 hi = (qv[4] & 0xFF) | ((qv[5] & 0xFF) << 8) | ((qv[6] & 0xFF) << 16) | ((u32)(qv[7] & 0xFF) << 24);
                *(uint2*)(xq + t * K + c * 8) = make_uint2(lo, hi);
                if ((tid & 3) == 0) { xd[t * (K / 32) + c / 4] = d; xs[t * (K / 32) + c / 4] = d * (float)sum; }
            }
        }
    }
}

__device__ __forceinline__ const Seg* seg_of(const Seg* s, int nseg, int r, int& lr) {
    lr = r;
    int i = 0;
    while (i < nseg - 1 && lr >= s[i].m.rows) { lr -= s[i].m.rows; i++; }
    return s + i;
}

// Warp per output row pair; segments let one launch cover q/k/v/gate. gateup: out = silu(s0 . x) * (s1 . x).
__device__ __forceinline__ void prefetch_l2(const u8* base, int bytes) {
    for (int o = (threadIdx.x & 31) * 128; o < bytes; o += 32 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(base + o));
}

// Pulls a warp's first row into L2 so DRAM streams while the prologue computes norms.
template <int K>
__device__ __forceinline__ void prefetch_row(const Mat& m, int row) {
    constexpr int nb = K / 256;
    if (m.dtype == DT_Q4K) prefetch_l2(m.q + (size_t)row * nb * 144, nb * 144);
    else if (m.dtype == DT_Q5K) prefetch_l2(m.q + (size_t)row * nb * 176, nb * 176);
    else if (m.dtype == DT_Q6K) {
        prefetch_l2(m.q + (size_t)row * nb * 192, nb * 192);
        prefetch_l2(m.sc + (size_t)row * nb * 16, nb * 16);
    }
}

// bid/nblk: (virtual) block index and count, so the megakernel can run this on a persistent grid.
template <int K, int F = 0>
__device__ void matvec_impl(const Pro& p, const Seg* s, int nseg, int gateup, int bid, int nblk, signed char* smem) {
    constexpr bool EXT = (F & MVF_EXT) != 0;
    __shared__ float red[32];
    signed char* xq = smem;
    float* xd = (float*)(xq + NT * K);
    float* xs = xd + NT * (K / 32);
#ifndef NOPREFETCH
    {
        const int w0 = bid * (blockDim.x >> 5) + (threadIdx.x >> 5);
        int tot = s[0].m.rows;
        if (!gateup) for (int i = 1; i < nseg; i++) tot += s[i].m.rows;
        if (w0 < tot) {
            int lr;
            const Seg* sg = seg_of(s, gateup ? 1 : nseg, w0, lr);
            prefetch_row<K>(sg->m, lr);
            if (gateup) prefetch_row<K>(s[1].m, w0);
        }
    }
#endif
#ifndef NOPRO
    prologue<K, F>(p, xq, xd, xs, red, 0, NT, bid == 0);
    __syncthreads();
#endif
    const XQ x = {(const int*)xq, xd, xs};
    int total = s[0].m.rows;
    if (!gateup) for (int i = 1; i < nseg; i++) total += s[i].m.rows;
    const int lane = threadIdx.x & 31;
    const int nwarps = nblk * (blockDim.x >> 5);
    const int wid = bid * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gateup) {
        for (int r = wid; r < total; r += nwarps) {
            float acc[2][NT] = {};
            const Mat* m[2] = {&s[0].m, &s[1].m};
            const int rows[2] = {r, r};
            if (s[0].m.dtype == s[1].m.dtype) dot_rows<K, 2, EXT>(s[0].m.dtype, m, rows, x, acc);
            else { dot_rows<K, 1, EXT>(s[0].m.dtype, m, rows, x, acc); dot_rows<K, 1, EXT>(s[1].m.dtype, m + 1, rows, x, acc + 1); }
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const float g = warp_sum(acc[0][t]), u = warp_sum(acc[1][t]);
                float o;
                if constexpr ((F & MVF_GELU) != 0) o = act_glu(g, u, gateup);
                else o = g / (1.f + __expf(-g)) * u;
                if (lane == 0) s[0].out[t * s[0].out_stride + r] = o;
            }
        }
        return;
    }
    for (int r = wid * ROWS; r < total; r += nwarps * ROWS) {
        int lr[ROWS];
        const Seg* sg[ROWS];
        const Mat* m[ROWS];
        const int n = min(ROWS, total - r);
        bool same = n == ROWS;
#pragma unroll
        for (int k = 0; k < ROWS; k++) {
            sg[k] = seg_of(s, nseg, min(r + k, total - 1), lr[k]);
            m[k] = &sg[k]->m;
            same = same && sg[k]->m.dtype == sg[0]->m.dtype;
        }
        float acc[ROWS][NT] = {};
        if (same) dot_rows<K, ROWS, EXT>(sg[0]->m.dtype, m, lr, x, acc);
        else for (int k = 0; k < n; k++) dot_rows<K, 1, EXT>(sg[k]->m.dtype, m + k, lr + k, x, acc + k);
#pragma unroll
        for (int k = 0; k < ROWS; k++) {
#pragma unroll
            for (int t = 0; t < NT; t++) {
                float v = warp_sum(acc[k][t]);
                if constexpr (EXT) { if (p.mul) v = gelu_tanh(v) * p.mul[t * p.mul_stride + r + k]; }
                if (lane == 0 && k < n) sg[k]->out[t * sg[k]->out_stride + lr[k]] = v;
            }
        }
    }
}

// Segment descriptors live in a device table: a by-value array indexed at runtime is copied to
// per-thread local memory.
#define MV(KK)     extern "C" __global__ void __launch_bounds__(256) matvec_##KK(Pro p, const Seg* __restrict__ s, int nseg, int gateup) {         extern __shared__ int4 smem4[];         matvec_impl<KK>(p, s, nseg, gateup, blockIdx.x, gridDim.x, (signed char*)smem4);     }     extern "C" __global__ void __launch_bounds__(256) matvecx_##KK(Pro p, const Seg* __restrict__ s, int nseg, int gateup) {         extern __shared__ int4 smem4[];         matvec_impl<KK, MVF_EXT | MVF_GELU | MVF_SCALE>(p, s, nseg, gateup, blockIdx.x, gridDim.x, (signed char*)smem4);     }     extern "C" __global__ void __launch_bounds__(256) matvecg_##KK(Pro p, const Seg* __restrict__ s, int nseg, int gateup) {         extern __shared__ int4 smem4[];         matvec_impl<KK, MVF_GELU>(p, s, nseg, gateup, blockIdx.x, gridDim.x, (signed char*)smem4);     }     extern "C" __global__ void __launch_bounds__(256) matvecs_##KK(Pro p, const Seg* __restrict__ s, int nseg, int gateup) {         extern __shared__ int4 smem4[];         matvec_impl<KK, MVF_SCALE>(p, s, nseg, gateup, blockIdx.x, gridDim.x, (signed char*)smem4);     }
MV_LIST


// ---- multi-token path: int8 tensor cores (mma.sync m16n8k32 / m16n8k16) ----
// prep_K quantizes the NT input rows once into global memory; mmv_K then has each warp compute a
// 16-row x 8-token tile over a K slice, and the block's 8 warps (K split 8 ways) reduce in smem.

template <int K>
__device__ void prep_impl(const Pro& p, signed char* xq, float* xd, float* xs) {
    __shared__ float red[32];
    // all prologue features (Gemma residual scale / no pre-norm): prep is tiny, registers don't matter
    prologue<K, MVF_EXT | MVF_SCALE>(p, xq, xd, xs, red, blockIdx.x, blockIdx.x + 1, true);
}

__device__ __forceinline__ void mma_k32(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_k16(int* c, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}

#define NTILE ((NT + 7) / 8)

// acc[nt][4]: C fragment (rows g, g+8; tokens 2*tig, 2*tig+1 of n-tile nt)
template <int K>
__device__ __forceinline__ void mmv_q4k(const u8* __restrict__ rows0, int b0, int b1, const signed char* __restrict__ xq,
                                        const float* xd, const float* xs, float (*acc)[4]) {
    constexpr int nb = K / 256;
    const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const u8* ra = rows0 + (size_t)g * nb * 144;
    const u8* rb = rows0 + (size_t)(g + 8) * nb * 144;
    for (int b = b0; b < b1; b++) {
        const uint4 ha = __ldg((const uint4*)(ra + b * 144)), hb = __ldg((const uint4*)(rb + b * 144));
        const float da = h2f(ha.x & 0xFFFF), dma = h2f(ha.x >> 16), db = h2f(hb.x & 0xFFFF), dmb = h2f(hb.x >> 16);
#pragma unroll
        for (int g64 = 0; g64 < 4; g64++) {
            const u32 wa0 = __ldg((const u32*)(ra + b * 144 + 16 + g64 * 32 + tig * 4));
            const u32 wa1 = __ldg((const u32*)(ra + b * 144 + 16 + g64 * 32 + 16 + tig * 4));
            const u32 wb0 = __ldg((const u32*)(rb + b * 144 + 16 + g64 * 32 + tig * 4));
            const u32 wb1 = __ldg((const u32*)(rb + b * 144 + 16 + g64 * 32 + 16 + tig * 4));
            u32 sa0, ma0, sa1, ma1, sb0, mb0, sb1, mb1;
            q4k_scales(ha, g64, sa0, ma0, sa1, ma1);
            q4k_scales(hb, g64, sb0, mb0, sb1, mb1);
#pragma unroll
            for (int hi = 0; hi < 2; hi++) {
                const int sh = hi * 4;
                const u32 a0 = (wa0 >> sh) & 0x0F0F0F0F, a2 = (wa1 >> sh) & 0x0F0F0F0F;
                const u32 a1 = (wb0 >> sh) & 0x0F0F0F0F, a3 = (wb1 >> sh) & 0x0F0F0F0F;
                const int sub = b * 8 + g64 * 2 + hi;
                const float fa = da * (float)(hi ? sa1 : sa0), fb = db * (float)(hi ? sb1 : sb0);
                const float mna = dma * (float)(hi ? ma1 : ma0), mnb = dmb * (float)(hi ? mb1 : mb0);
#pragma unroll
                for (int nt = 0; nt < NTILE; nt++) {
                    const signed char* xr = xq + (size_t)(nt * 8 + g) * K + sub * 32;
                    const u32 bb0 = *(const u32*)(xr + tig * 4), bb1 = *(const u32*)(xr + 16 + tig * 4);
                    int c[4] = {0, 0, 0, 0};
                    mma_k32(c, a0, a1, a2, a3, bb0, bb1);
                    const int t0 = nt * 8 + tig * 2;
                    const float x0 = xd[t0 * (K / 32) + sub], x1 = xd[(t0 + 1) * (K / 32) + sub];
                    const float s0 = xs[t0 * (K / 32) + sub], s1 = xs[(t0 + 1) * (K / 32) + sub];
                    acc[nt][0] += fa * x0 * (float)c[0] - mna * s0;
                    acc[nt][1] += fa * x1 * (float)c[1] - mna * s1;
                    acc[nt][2] += fb * x0 * (float)c[2] - mnb * s0;
                    acc[nt][3] += fb * x1 * (float)c[3] - mnb * s1;
                }
            }
        }
    }
}


template <int K>
__device__ __forceinline__ void mmv_q5k(const u8* __restrict__ rows0, int b0, int b1, const signed char* __restrict__ xq,
                                        const float* xd, const float* xs, float (*acc)[4]) {
    constexpr int nb = K / 256;
    const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const u8* ra = rows0 + (size_t)g * nb * 176;
    const u8* rb = rows0 + (size_t)(g + 8) * nb * 176;
    for (int b = b0; b < b1; b++) {
        const u8* ba = ra + b * 176;
        const u8* bb = rb + b * 176;
        const uint4 ha = __ldg((const uint4*)ba), hb = __ldg((const uint4*)bb);
        const float da = h2f(ha.x & 0xFFFF), dma = h2f(ha.x >> 16), db = h2f(hb.x & 0xFFFF), dmb = h2f(hb.x >> 16);
        const u32 qha0 = __ldg((const u32*)(ba + 16 + tig * 4)), qha1 = __ldg((const u32*)(ba + 32 + tig * 4));
        const u32 qhb0 = __ldg((const u32*)(bb + 16 + tig * 4)), qhb1 = __ldg((const u32*)(bb + 32 + tig * 4));
#pragma unroll
        for (int g64 = 0; g64 < 4; g64++) {
            const u32 wa0 = __ldg((const u32*)(ba + 48 + g64 * 32 + tig * 4));
            const u32 wa1 = __ldg((const u32*)(ba + 48 + g64 * 32 + 16 + tig * 4));
            const u32 wb0 = __ldg((const u32*)(bb + 48 + g64 * 32 + tig * 4));
            const u32 wb1 = __ldg((const u32*)(bb + 48 + g64 * 32 + 16 + tig * 4));
            u32 sa0, ma0, sa1, ma1, sb0, mb0, sb1, mb1;
            q4k_scales(ha, g64, sa0, ma0, sa1, ma1);
            q4k_scales(hb, g64, sb0, mb0, sb1, mb1);
#pragma unroll
            for (int hi = 0; hi < 2; hi++) {
                const int sh = hi * 4, hs = 2 * g64 + hi;
                const u32 a0 = ((wa0 >> sh) & 0x0F0F0F0F) | (((qha0 >> hs) & 0x01010101) << 4);
                const u32 a2 = ((wa1 >> sh) & 0x0F0F0F0F) | (((qha1 >> hs) & 0x01010101) << 4);
                const u32 a1 = ((wb0 >> sh) & 0x0F0F0F0F) | (((qhb0 >> hs) & 0x01010101) << 4);
                const u32 a3 = ((wb1 >> sh) & 0x0F0F0F0F) | (((qhb1 >> hs) & 0x01010101) << 4);
                const int sub = b * 8 + g64 * 2 + hi;
                const float fa = da * (float)(hi ? sa1 : sa0), fb = db * (float)(hi ? sb1 : sb0);
                const float mna = dma * (float)(hi ? ma1 : ma0), mnb = dmb * (float)(hi ? mb1 : mb0);
#pragma unroll
                for (int nt = 0; nt < NTILE; nt++) {
                    const signed char* xr = xq + (size_t)(nt * 8 + g) * K + sub * 32;
                    const u32 bb0 = *(const u32*)(xr + tig * 4), bb1 = *(const u32*)(xr + 16 + tig * 4);
                    int c[4] = {0, 0, 0, 0};
                    mma_k32(c, a0, a1, a2, a3, bb0, bb1);
                    const int t0 = nt * 8 + tig * 2;
                    const float x0 = xd[t0 * (K / 32) + sub], x1 = xd[(t0 + 1) * (K / 32) + sub];
                    const float s0 = xs[t0 * (K / 32) + sub], s1 = xs[(t0 + 1) * (K / 32) + sub];
                    acc[nt][0] += fa * x0 * (float)c[0] - mna * s0;
                    acc[nt][1] += fa * x1 * (float)c[1] - mna * s1;
                    acc[nt][2] += fb * x0 * (float)c[2] - mnb * s0;
                    acc[nt][3] += fb * x1 * (float)c[3] - mnb * s1;
                }
            }
        }
    }
}

// Q6_K uses k16 mma: its scales cover 16 values, so a k32 tile would mix two scales.
template <int K>
__device__ __forceinline__ void mmv_q6k(const u8* __restrict__ q0, const u8* __restrict__ sc0, const u16* __restrict__ d0, int b0, int b1,
                                        const signed char* __restrict__ xq, const float* xd, float (*acc)[4]) {
    constexpr int nb = K / 256;
    const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const size_t oa = (size_t)g * nb, ob = (size_t)(g + 8) * nb;
    for (int b = b0; b < b1; b++) {
        const u8* qa = q0 + (oa + b) * 192;
        const u8* qb = q0 + (ob + b) * 192;
        const float da = h2f(__ldg(d0 + oa + b)), db = h2f(__ldg(d0 + ob + b));
        const signed char* sca = (const signed char*)(sc0 + (oa + b) * 16);
        const signed char* scb = (const signed char*)(sc0 + (ob + b) * 16);
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int l16 = 0; l16 < 2; l16++) {
                // 16-wide groups: l in [l16*16, l16*16+16), lane takes l = l16*16 + tig*4 .. +3
                const int l = l16 * 16 + tig * 4;
                const u32 qla0 = __ldg((const u32*)(qa + h * 64 + l)), qla1 = __ldg((const u32*)(qa + h * 64 + 32 + l));
                const u32 qha = __ldg((const u32*)(qa + 128 + h * 32 + l));
                const u32 qlb0 = __ldg((const u32*)(qb + h * 64 + l)), qlb1 = __ldg((const u32*)(qb + h * 64 + 32 + l));
                const u32 qhb = __ldg((const u32*)(qb + 128 + h * 32 + l));
#pragma unroll
                for (int quad = 0; quad < 4; quad++) {
                    const u32 la = quad & 1 ? qla1 : qla0, lb = quad & 1 ? qlb1 : qlb0;
                    const int ns = quad >= 2 ? 4 : 0;
                    const u32 a0 = __vsub4(((la >> ns) & 0x0F0F0F0F) | (((qha >> (2 * quad)) & 0x03030303) << 4), 0x20202020);
                    const u32 a1 = __vsub4(((lb >> ns) & 0x0F0F0F0F) | (((qhb >> (2 * quad)) & 0x03030303) << 4), 0x20202020);
                    const int si = h * 8 + l16 + 2 * quad;
                    const float fa = da * (float)__ldg(sca + si), fb = db * (float)__ldg(scb + si);
                    const int e0 = b * 256 + h * 128 + quad * 32 + l16 * 16;  // first element of this 16-group
                    const int sub = e0 >> 5;
#pragma unroll
                    for (int nt = 0; nt < NTILE; nt++) {
                        const u32 bb = *(const u32*)(xq + (size_t)(nt * 8 + g) * K + e0 + tig * 4);
                        int c[4] = {0, 0, 0, 0};
                        mma_k16(c, a0, a1, bb);
                        const int t0 = nt * 8 + tig * 2;
                        const float x0 = xd[t0 * (K / 32) + sub], x1 = xd[(t0 + 1) * (K / 32) + sub];
                        acc[nt][0] += fa * x0 * (float)c[0];
                        acc[nt][1] += fa * x1 * (float)c[1];
                        acc[nt][2] += fb * x0 * (float)c[2];
                        acc[nt][3] += fb * x1 * (float)c[3];
                    }
                }
            }
        }
    }
}

template <int K>
__device__ __forceinline__ void mmv_tile(const Mat& m, int row0, int b0, int b1, const signed char* xq, const float* xd, const float* xs, float (*acc)[4]) {
    constexpr int nb = K / 256;
    if (m.dtype == DT_Q4K) mmv_q4k<K>(m.q + (size_t)row0 * nb * 144, b0, b1, xq, xd, xs, acc);
    else if (m.dtype == DT_Q5K) mmv_q5k<K>(m.q + (size_t)row0 * nb * 176, b0, b1, xq, xd, xs, acc);
    else if (m.dtype == DT_Q6K) mmv_q6k<K>(m.q + (size_t)row0 * nb * 192, m.sc + (size_t)row0 * nb * 16, m.d + (size_t)row0 * nb, b0, b1, xq, xd, acc);
}

// xd/xs staged in smem (read per sub-block by every lane); xq read through L1.
template <int K>
__device__ void mmv_impl(const signed char* xq, const float* xdg, const float* xsg, const Seg* s, int nseg, int gateup) {
    constexpr int nb = K / 256;
    extern __shared__ float mmv_dyn[];   // xd | xs, sized by the host (can exceed 48 KB)
    float* xd = mmv_dyn;
    float* xs = mmv_dyn + NTILE * 8 * (K / 32);
    __shared__ float red[2][8][16][NTILE * 8];
    for (int i = threadIdx.x; i < NTILE * 8 * (K / 32); i += blockDim.x) {
        const bool ok = i < NT * (K / 32);
        xd[i] = ok ? xdg[i] : 0.f;
        xs[i] = ok ? xsg[i] : 0.f;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int b0 = warp * nb / 8, b1 = (warp + 1) * nb / 8;
    int total = s[0].m.rows;
    if (!gateup) for (int i = 1; i < nseg; i++) total += s[i].m.rows;
    const int tiles = total / 16;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        int lr;
        const Seg* sg = seg_of(s, gateup ? 1 : nseg, tile * 16, lr);
        float acc[NTILE][4] = {}, acc2[NTILE][4] = {};
        mmv_tile<K>(sg->m, lr, b0, b1, xq, xd, xs, acc);
        if (gateup) mmv_tile<K>(s[1].m, lr, b0, b1, xq, xd, xs, acc2);
#pragma unroll
        for (int nt = 0; nt < NTILE; nt++) {
            const int t0 = nt * 8 + tig * 2;
            red[0][warp][g][t0] = acc[nt][0]; red[0][warp][g][t0 + 1] = acc[nt][1];
            red[0][warp][g + 8][t0] = acc[nt][2]; red[0][warp][g + 8][t0 + 1] = acc[nt][3];
            if (gateup) {
                red[1][warp][g][t0] = acc2[nt][0]; red[1][warp][g][t0 + 1] = acc2[nt][1];
                red[1][warp][g + 8][t0] = acc2[nt][2]; red[1][warp][g + 8][t0 + 1] = acc2[nt][3];
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * NT; i += blockDim.x) {
            const int r = i / NT, t = i % NT;
            float v = 0.f, u = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) { v += red[0][w][r][t]; if (gateup) u += red[1][w][r][t]; }
            if (gateup) v = act_glu(v, u, gateup);
            sg->out[t * sg->out_stride + lr + r] = v;
        }
        __syncthreads();
    }
}

#define MMV(KK) \
    extern "C" __global__ void prep_##KK(Pro p, signed char* xq, float* xd, float* xs) { prep_impl<KK>(p, xq, xd, xs); } \
    extern "C" __global__ void __launch_bounds__(256) mmv_##KK(const signed char* xq, const float* xd, const float* xs, const Seg* __restrict__ s, int nseg, int gateup) { \
        mmv_impl<KK>(xq, xd, xs, s, nseg, gateup); \
    }
MMV_LIST

// LFM short conv. Ring of `slots` past b*x values per channel, slot = pos % slots, so
// rollback after rejected speculative tokens is free.
struct ConvP { const float* bcx; const float* w; float* ring; float* y; const int* pos; int E; int L; int slots; };

__device__ void shortconv_body(const ConvP& cp, int c) {
    const float* bcx = cp.bcx; const float* w = cp.w; float* ring = cp.ring; float* y = cp.y;
    const int E = cp.E, L = cp.L, slots = cp.slots;
    if (c >= E) return;
    const int pos0 = *cp.pos;
    float wr[16];
    for (int k = 0; k < L; k++) wr[k] = w[c * L + k];
    for (int t = 0; t < NT; t++) {
        const int P = pos0 + t;
        const float* row = bcx + (size_t)t * 3 * E;
        const float bx = row[c] * row[2 * E + c];
        float acc = bx * wr[L - 1];
        for (int j = 1; j < L; j++) {
            const int pp = P - j;
            if (pp < 0) break;
            float v;
            if (pp >= pos0) { const float* r2 = bcx + (size_t)(pp - pos0) * 3 * E; v = r2[c] * r2[2 * E + c]; }
            else v = ring[(size_t)(pp % slots) * E + c];
            acc += v * wr[L - 1 - j];
        }
        y[(size_t)t * E + c] = row[E + c] * acc;
    }
    for (int t = 0; t < NT; t++) {
        const float* row = bcx + (size_t)t * 3 * E;
        ring[(size_t)((pos0 + t) % slots) * E + c] = row[c] * row[2 * E + c];
    }
}

extern "C" __global__ void shortconv(ConvP cp) { shortconv_body(cp, blockIdx.x * blockDim.x + threadIdx.x); }

struct AttnP {
    const float* qkv; int stride;   // per token row of the projection buffer
    int q_hs;                       // floats between consecutive q heads (HD, or 2*HD when the gate is interleaved)
    int k_off, v_off;               // offsets of k and v within a row
    int gate_off; int gate_elem;    // gate: per head at gate_off + h, or per element at q + HD (gate_elem)
    const float* qn; const float* kn;
    const float* inv_freq;          // [NROT/2]
    u16* kc; u16* vc;               // [cap][nkv][HD] f16, slot = pos % cap
    int cap; int window;            // window 0 = full attention
    const int* pos; float eps;
    float* part;                    // [NT][nh][nsplit][HD+2]
    int* counter;                   // [NT][nkv], zero between launches
    float* out;                     // [NT][nh*HD], gated
    int nsplit; int nh; int nkv;
    float scale;                    // logit scale (Gemma 4: 1.0)
    int v_norm;                     // weightless RMS norm on V (Gemma 4)
    int kv_ro;                      // KV-shared layer: no own K/V, read every position from `kc/vc`
};

#ifndef NROT
#define NROT HD
#endif

// Shared memory bytes of attn_body<HD_> (dynamic: head dim 512 with 16 tokens exceeds 48 KB).
#define ATTN_SMEM(HD_) ((GQA * (HD_) * 4) + 2 * (NT * (HD_) * 2) + 2 * (4 * GQA * 4) + (4 * GQA * (HD_) * 4))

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

// Uses warps 0-3; extra warps (megakernel blocks of 256) only join the barriers.
template <int HD_, int NROT_>
__device__ void attn_body(const AttnP& a, int kh, int s, int t, char* sm) {
    constexpr int DPL_ = HD_ / 32;
    float (*qs)[HD_] = (float (*)[HD_])sm;
    u16 (*kn_s)[HD_] = (u16 (*)[HD_])(sm + GQA * HD_ * 4);
    u16 (*vn_s)[HD_] = (u16 (*)[HD_])(sm + GQA * HD_ * 4 + NT * HD_ * 2);
    float (*wm)[GQA] = (float (*)[GQA])(sm + GQA * HD_ * 4 + 2 * NT * HD_ * 2);
    float (*wl)[GQA] = (float (*)[GQA])(sm + GQA * HD_ * 4 + 2 * NT * HD_ * 2 + 4 * GQA * 4);
    float (*wacc)[GQA][HD_] = (float (*)[GQA][HD_])(sm + GQA * HD_ * 4 + 2 * NT * HD_ * 2 + 2 * 4 * GQA * 4);
    __shared__ int last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool aw = warp < 4;
    const int pos0 = *a.pos, P = pos0 + t;
    const float* base = a.qkv;
    __syncthreads();   // previous body's smem reads are done (megakernel loops this body)
    for (int tt = warp; aw && !a.kv_ro && tt <= t; tt += 4) {
        const float* row = base + (size_t)tt * a.stride;
        float k[DPL_], v[DPL_];
#pragma unroll
        for (int i = 0; i < DPL_; i++) {
            k[i] = row[a.k_off + kh * HD_ + lane * DPL_ + i];
            v[i] = row[a.v_off + kh * HD_ + lane * DPL_ + i];
        }
        norm_rope<HD_, NROT_>(k, a.kn, a.inv_freq, pos0 + tt, a.eps);
        if (a.v_norm) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < DPL_; i++) ss += v[i] * v[i];
            const float rn = rsqrtf(warp_sum(ss) / HD_ + a.eps);
#pragma unroll
            for (int i = 0; i < DPL_; i++) v[i] *= rn;
        }
#pragma unroll
        for (int i = 0; i < DPL_; i++) { kn_s[tt][lane * DPL_ + i] = f2h(k[i]); vn_s[tt][lane * DPL_ + i] = f2h(v[i]); }
        if (s == 0 && tt == t) {
            const size_t o = ((size_t)(P % a.cap) * a.nkv + kh) * HD_ + lane * DPL_;
#pragma unroll
            for (int i = 0; i < DPL_; i++) { a.kc[o + i] = f2h(k[i]); a.vc[o + i] = f2h(v[i]); }
        }
    }
    for (int g = warp; aw && g < GQA; g += 4) {
        const float* row = base + (size_t)t * a.stride + (kh * GQA + g) * a.q_hs;
        float q[DPL_];
#pragma unroll
        for (int i = 0; i < DPL_; i++) q[i] = row[lane * DPL_ + i];
        norm_rope<HD_, NROT_>(q, a.qn, a.inv_freq, P, a.eps);
#pragma unroll
        for (int i = 0; i < DPL_; i++) qs[g][lane * DPL_ + i] = q[i];
    }
    __syncthreads();

    const int lo = a.window > 0 ? max(0, P - a.window + 1) : 0;
    const int n = P - lo + 1;
    const int chunk = (n + a.nsplit - 1) / a.nsplit;
    const int pa = lo + s * chunk, pb = min(P + 1, pa + chunk);
    const float scale = a.scale > 0.f ? a.scale : rsqrtf((float)HD_);
    float m[GQA], l[GQA], acc[GQA][DPL_];
#pragma unroll
    for (int g = 0; g < GQA; g++) {
        m[g] = -1e30f; l[g] = 0.f;
#pragma unroll
        for (int i = 0; i < DPL_; i++) acc[g][i] = 0.f;
    }
    for (int p = pa + warp; aw && p < pb; p += 4) {
        float k[DPL_], v[DPL_];
        const u16* kp;
        const u16* vp;
        if (p >= pos0 && !a.kv_ro) { kp = kn_s[p - pos0] + lane * DPL_; vp = vn_s[p - pos0] + lane * DPL_; }
        else {
            const size_t o = ((size_t)(p % a.cap) * a.nkv + kh) * HD_ + lane * DPL_;
            kp = a.kc + o; vp = a.vc + o;
        }
#pragma unroll
        for (int i = 0; i < DPL_; i += 4) {
            const uint2 kr = *(const uint2*)(kp + i), vr = *(const uint2*)(vp + i);
            k[i] = h2f(kr.x & 0xFFFF); k[i + 1] = h2f(kr.x >> 16); k[i + 2] = h2f(kr.y & 0xFFFF); k[i + 3] = h2f(kr.y >> 16);
            v[i] = h2f(vr.x & 0xFFFF); v[i + 1] = h2f(vr.x >> 16); v[i + 2] = h2f(vr.y & 0xFFFF); v[i + 3] = h2f(vr.y >> 16);
        }
#pragma unroll
        for (int g = 0; g < GQA; g++) {
            const float* q = qs[g] + lane * DPL_;
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < DPL_; i++) d += q[i] * k[i];
            const float sc = warp_sum(d) * scale;
            const float mn = fmaxf(m[g], sc);
            const float corr = __expf(m[g] - mn), e = __expf(sc - mn);
            l[g] = l[g] * corr + e;
#pragma unroll
            for (int i = 0; i < DPL_; i++) acc[g][i] = acc[g][i] * corr + e * v[i];
            m[g] = mn;
        }
    }
#pragma unroll
    for (int g = 0; aw && g < GQA; g++) {
        if (lane == 0) { wm[warp][g] = m[g]; wl[warp][g] = l[g]; }
#pragma unroll
        for (int i = 0; i < DPL_; i++) wacc[warp][g][lane * DPL_ + i] = acc[g][i];
    }
    __syncthreads();
    for (int g = 0; g < GQA; g++) {
        float M = -1e30f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][g]);
        for (int d = threadIdx.x; d < HD_; d += blockDim.x) {
            float L = 0.f, A = 0.f;
            for (int w = 0; w < 4; w++) { const float e = __expf(wm[w][g] - M); L += wl[w][g] * e; A += wacc[w][g][d] * e; }
            float* pp = a.part + (((size_t)t * a.nh + kh * GQA + g) * a.nsplit + s) * (HD_ + 2);
            pp[2 + d] = A;
            if (d == 0) { pp[0] = M; pp[1] = L; }
        }
    }
    // last split block for (t, kh) merges all splits and applies the sigmoid gate
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(a.counter + t * a.nkv + kh, 1) == a.nsplit - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int g = 0; g < GQA; g++) {
        const int hq = kh * GQA + g;
        const float* pp = a.part + ((size_t)t * a.nh + hq) * a.nsplit * (HD_ + 2);
        float M = -1e30f;
        for (int sp = 0; sp < a.nsplit; sp++) M = fmaxf(M, __ldcg(pp + sp * (HD_ + 2)));
        for (int d = threadIdx.x; d < HD_; d += blockDim.x) {
            float L = 0.f, A = 0.f;
            for (int sp = 0; sp < a.nsplit; sp++) {
                const float e = __expf(__ldcg(pp + sp * (HD_ + 2)) - M);
                L += __ldcg(pp + sp * (HD_ + 2) + 1) * e;
                A += __ldcg(pp + sp * (HD_ + 2) + 2 + d) * e;
            }
            const float* row = base + (size_t)t * a.stride;
            // gate_elem: 1 per element (Qwen3.5), 0 per head (LFM3), -1 none (Gemma 4)
            const float gl = a.gate_elem > 0 ? row[hq * a.q_hs + HD_ + d] : a.gate_elem == 0 ? row[a.gate_off + hq] : 0.f;
            a.out[(size_t)t * a.nh * HD_ + hq * HD_ + d] = a.gate_elem < 0 ? A / L : A / L / (1.f + __expf(-gl));
        }
    }
    if (threadIdx.x == 0) a.counter[t * a.nkv + kh] = 0;
}

extern "C" __global__ void __launch_bounds__(128) attn(AttnP a) {
    extern __shared__ __align__(16) char attn_sm[];
    attn_body<HD, NROT>(a, blockIdx.x, blockIdx.y, blockIdx.z, attn_sm);
}
#ifdef HD2
// second attention shape (Gemma 4 sliding-window layers: head dim 256 next to 512)
extern "C" __global__ void __launch_bounds__(128) attn2(AttnP a) {
    extern __shared__ __align__(16) char attn_sm[];
    attn_body<HD2, NROT2>(a, blockIdx.x, blockIdx.y, blockIdx.z, attn_sm);
}
#endif

// ---- gated delta net (Qwen3.5 linear attention) ----
// Conv over the qkv projection (kernel GDN_L) with a pos-indexed ring of raw inputs, then SiLU.
struct GConvP { const float* proj; int stride; const float* w; float* ring; float* y; const int* pos; int C; int L; int slots; };

__device__ void gdn_conv_body(const GConvP& gp, int c) {
    const float* proj = gp.proj; const float* w = gp.w; float* ring = gp.ring; float* y = gp.y;
    const int stride = gp.stride, C = gp.C, L = gp.L, slots = gp.slots;
    if (c >= C) return;
    const int pos0 = *gp.pos;
    float wr[8];
    for (int k = 0; k < L; k++) wr[k] = w[c * L + k];
    for (int t = 0; t < NT; t++) {
        const int P = pos0 + t;
        float acc = proj[(size_t)t * stride + c] * wr[L - 1];
        for (int j = 1; j < L; j++) {
            const int pp = P - j;
            if (pp < 0) break;
            const float v = pp >= pos0 ? proj[(size_t)(pp - pos0) * stride + c] : ring[(size_t)(pp % slots) * C + c];
            acc += v * wr[L - 1 - j];
        }
        y[(size_t)t * C + c] = acc / (1.f + __expf(-acc));
    }
    for (int t = 0; t < NT; t++) ring[(size_t)((pos0 + t) % slots) * C + c] = proj[(size_t)t * stride + c];
}

extern "C" __global__ void gdn_conv(GConvP gp) { gdn_conv_body(gp, blockIdx.x * blockDim.x + threadIdx.x); }

struct GdnP {
    const float* conv;      // [NT][C]: q (nk*S) | k (nk*S) | v (nv*S), post-SiLU
    const float* proj; int stride; int a_off; int b_off;   // alpha / beta logits inside the projection rows
    const float* dt; const float* ssm_a;
    float* state;           // [nv][S][S], state[h][j][i] = S[i][j]; holds the committed prefix only
    float* out;             // [NT][nv*S]
    float* log_k;           // [2][NT_MAX][nk][S]  normalized k per step token
    float* log_d;           // [2][NT_MAX][nv][S]  delta per column
    float* log_g;           // [2][NT_MAX][nv]     decay
    const int* commit;      // tokens of the previous step that were accepted
    const int* phase;       // log half written by the previous step is phase ^ 1
    int nk; int nv; float eps; int ntmax;
};

// Block = 4 warps = 4 state columns of one value head; lane holds 4 of the 128 rows.
// Each step first replays the accepted prefix of the previous step's log onto the committed state
// (S = S*g + k*delta, no dots), stores that, then runs its own tokens and logs them uncommitted.
// Rejected speculative tokens are thus dropped for free.
// Warp w handles state column j0 + w of value head hv.
__device__ void gdn_rec_body(const GdnP& p, int hv, int j0) {
    constexpr int S = 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = j0 + warp;
    const int kh = hv % p.nk;
    const int C = (2 * p.nk + p.nv) * S;
    const int ph = *p.phase, n_old = *p.commit;
    const size_t lk = (size_t)p.ntmax * p.nk * S, ld = (size_t)p.ntmax * p.nv * S, lg = (size_t)p.ntmax * p.nv;
    float* col = p.state + ((size_t)hv * S + j) * S + lane * 4;
    float4 sv = *(float4*)col;
    float s4[4] = {sv.x, sv.y, sv.z, sv.w};
    for (int t = 0; t < n_old; t++) {
        const float4 k4 = *(const float4*)(p.log_k + (ph ^ 1) * lk + ((size_t)t * p.nk + kh) * S + lane * 4);
        const float dl = p.log_d[(ph ^ 1) * ld + ((size_t)t * p.nv + hv) * S + j];
        const float g = p.log_g[(ph ^ 1) * lg + (size_t)t * p.nv + hv];
        s4[0] = s4[0] * g + k4.x * dl; s4[1] = s4[1] * g + k4.y * dl;
        s4[2] = s4[2] * g + k4.z * dl; s4[3] = s4[3] * g + k4.w * dl;
    }
    *(float4*)col = make_float4(s4[0], s4[1], s4[2], s4[3]);
    const float scale = rsqrtf((float)S);
    for (int t = 0; t < NT; t++) {
        const float* cr = p.conv + (size_t)t * C;
        const float4 q4 = *(const float4*)(cr + kh * S + lane * 4), k4 = *(const float4*)(cr + p.nk * S + kh * S + lane * 4);
        const float rq = rsqrtf(warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w) + p.eps);
        const float rk = rsqrtf(warp_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w) + p.eps);
        const float q[4] = {q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq};
        const float k[4] = {k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk};
        const float* pr = p.proj + (size_t)t * p.stride;
        const float x = pr[p.a_off + hv] + p.dt[hv];
        const float sp = x > 20.f ? x : log1pf(__expf(x));
        const float decay = __expf(sp * p.ssm_a[hv]);
        const float beta = 1.f / (1.f + __expf(-pr[p.b_off + hv]));
        const float vj = cr[2 * p.nk * S + hv * S + j];
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) { s4[i] *= decay; dot += s4[i] * k[i]; }
        const float delta = (vj - warp_sum(dot)) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) { s4[i] += k[i] * delta; o += s4[i] * q[i]; }
        o = warp_sum(o);
        if (lane == 0) {
            p.out[(size_t)t * p.nv * S + hv * S + j] = o * scale;
            p.log_d[ph * ld + ((size_t)t * p.nv + hv) * S + j] = delta;
        }
        if (j == 0) {
            if (hv < p.nk) *(float4*)(p.log_k + ph * lk + ((size_t)t * p.nk + hv) * S + lane * 4) = make_float4(k[0], k[1], k[2], k[3]);
            if (lane == 0) p.log_g[ph * lg + (size_t)t * p.nv + hv] = decay;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) gdn_rec(GdnP p) { gdn_rec_body(p, blockIdx.x, blockIdx.y * 4); }

struct GNormP { const float* o; const float* proj; int stride; int z_off; const float* w; float* y; int nv; float eps; };

// out = rmsnorm_head(o) * w * silu(z) for (head, token); threads >= 128 only join the reduction.
__device__ void gdn_norm_body(const GNormP& g, int hv, int t) {
    __shared__ float red[32];
    const int i = threadIdx.x;
    const bool act = i < 128;
    const size_t base = (size_t)t * g.nv * 128 + hv * 128;
    const float v = act ? g.o[base + i] : 0.f;
    const float rn = rsqrtf(block_sum(v * v, red) / 128.f + g.eps);
    if (!act) return;
    const float z = g.proj[(size_t)t * g.stride + g.z_off + hv * 128 + i];
    g.y[base + i] = v * rn * g.w[i] * z / (1.f + __expf(-z));
}

extern "C" __global__ void gdn_norm(GNormP g) { gdn_norm_body(g, blockIdx.x, blockIdx.y); }

// One value j (0..255) of a Q5_K superblock.
__device__ __forceinline__ float q5k_elem(const u8* blk, int j) {
    const int g = j >> 6, w = j & 63, hi = w >= 32, l = w & 31, sub = 2 * g + hi;
    const u8* sc = blk + 4;
    int s, mn;
    if (sub < 4) { s = sc[sub] & 63; mn = sc[sub + 4] & 63; }
    else { s = (sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4); mn = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
    const u8 qb = blk[48 + g * 32 + l];
    const int q = (hi ? qb >> 4 : qb & 15) | (((blk[16 + l] >> sub) & 1) << 4);
    return h2f(*(const u16*)blk) * s * q - h2f(*(const u16*)(blk + 2)) * mn;
}

__device__ float deq(const Mat& m, int row, int i) {
    const int nb = m.K >> 8, b = i >> 8, j = i & 255;
    if (m.dtype == DT_Q5K) return q5k_elem(m.q + ((size_t)row * nb + b) * 176, j);
    if (m.dtype == DT_Q4K) {
        const u8* blk = m.q + ((size_t)row * nb + b) * 144;
        const int g = j >> 6, w = j & 63, hi = w >= 32, l = w & 31, sub = 2 * g + hi;
        const u8* sc = blk + 4;
        int s, mn;
        if (sub < 4) { s = sc[sub] & 63; mn = sc[sub + 4] & 63; }
        else { s = (sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4); mn = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
        const u8 qb = blk[16 + g * 32 + l];
        const int nib = hi ? qb >> 4 : qb & 15;
        return h2f(*(const u16*)blk) * s * nib - h2f(*(const u16*)(blk + 2)) * mn;
    }
    if (m.dtype == DT_Q6K) {
        const size_t o = (size_t)row * nb + b;
        const u8* q = m.q + o * 192;
        const int h = j >> 7, jj = j & 127, quad = jj >> 5, l = jj & 31;
        const u8 ql = q[h * 64 + (quad & 1) * 32 + l];
        const int nib = quad >= 2 ? ql >> 4 : ql & 15;
        const int hb = (q[128 + h * 32 + l] >> (2 * quad)) & 3;
        const signed char s = (signed char)m.sc[o * 16 + h * 8 + (l >> 4) + 2 * quad];
        return h2f(m.d[o]) * s * (float)((nib | (hb << 4)) - 32);
    }
    return ((const float*)m.q)[(size_t)row * m.K + i];
}

struct EmbedP { Mat m; const int* tok; float* x; float scale; };

__device__ void embed_body(const EmbedP& e, int t) {
    const int id = e.tok[t];
    for (int i = threadIdx.x; i < e.m.K; i += blockDim.x) e.x[(size_t)t * e.m.K + i] = deq(e.m, id, i) * e.scale;
}

// Gemma 4 per-layer inputs for (layer, token): rmsnorm(projection slice) * w / sqrt2 plus the token's
// per-layer embedding row (Q5_K, one superblock per layer, uploaded by the host) * sqrt(npl) / sqrt2.
struct PleP { const float* proj; const u8* raw; const float* pnw; float* out; int n_layer; int npl; float eps_e; };

extern "C" __global__ void ple_build(PleP p) {
    __shared__ float red[32];
    const int l = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t o = ((size_t)t * p.n_layer + l) * p.npl + i;
    const float v = p.proj[o];
    const float r = rsqrtf(block_sum(v * v, red) / p.npl + p.eps_e);
    const float tab = q5k_elem(p.raw + ((size_t)t * p.n_layer + l) * 176, i);
    p.out[o] = (v * r * p.pnw[i] + tab * sqrtf((float)p.npl)) * 0.70710678f;
}

extern "C" __global__ void embed(EmbedP e) { embed_body(e, blockIdx.x); }

// Greedy pick per logits row (block = row). chain: the last row's pick becomes the next input and
// pos advances, so decode loops replay the graph without any host sync per token.
struct ArgP { const float* logits; int n; int* out_tok; int* tok; int* pos; int* hist; int rows; int chain; int advance; int* commit; int* phase; };

__device__ void argmax_body(const ArgP& a, int row) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* logits = a.logits; const int n = a.n, rows = a.rows, chain = a.chain, advance = a.advance;
    int* out_tok = a.out_tok; int* tok = a.tok; int* pos = a.pos; int* hist = a.hist; int* commit = a.commit; int* phase = a.phase;
    const float* lg = logits + (size_t)row * n;
    float v = -3.4e38f;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float x = lg[i]; if (x > v) { v = x; idx = i; } }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { bv[w] = v; bi[w] = idx; }
    __syncthreads();
    if (w != 0) return;
    v = l < (int)(blockDim.x >> 5) ? bv[l] : -3.4e38f;
    idx = l < (int)(blockDim.x >> 5) ? bi[l] : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (l != 0) return;
    out_tok[row] = idx;
    // GDN log bookkeeping: flip the log half; chained steps commit every token
    if (row == rows - 1) {
        *phase ^= 1;
        if (chain) *commit = advance;
    }
    if (chain && row == rows - 1) {
        const int p = *pos + advance;
        tok[0] = idx;
        hist[p] = idx;
        *pos = p;
    }
}

extern "C" __global__ void argmax_k(ArgP a) { argmax_body(a, blockIdx.x); }

// ---- decode megakernel (NT = 1), opt-in via INFERR_MK=1 ----
// Decision (architecture): kept off. One persistent kernel walks an op list with grid barriers and
// L2-prefetches the next op's rows, but it inherits the worst op's registers (128 LFM3, 255 Qwen3.5)
// so every op runs at 1-2 blocks/SM, and ~120 barriers/token cost what the prefetch saves:
// LFM3 138 vs 145.5 tok/s, Qwen3.5 51.3 vs 58.3 (graphs). Capping regs to 64 spills (98 tok/s).
#define OP_EMBED 1
#define OP_MATVEC 2
#define OP_CONV 3
#define OP_ATTN 4
#define OP_GCONV 5
#define OP_GREC 6
#define OP_GNORM 7
#define OP_ARGMAX 8

struct Op {
    int type; int k; int nseg; int gateup;
    const Seg* segs;
    int nvb;              // virtual blocks (attn: nkv*nsplit; grec: nv*S/8; gnorm: nv)
    int pad;
    unsigned long long blob[30];   // the op's param struct (Pro / ConvP / AttnP / ...)
};

// Sense-reversing barrier on a zeroed counter pair; all blocks are co-resident by construction.
__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned nblk) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(bar, 1) == nblk - 1) {
            bar[0] = 0;
            __threadfence();
            atomicAdd(bar + 1, 1);
        } else {
            while (*gen == g) {}
        }
        __threadfence();
    }
    __syncthreads();
}

template <int K>
__device__ __forceinline__ void prefetch_first(const Seg* s, int nseg, int gateup, int bid) {
    const int w0 = bid * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int tot = s[0].m.rows;
    if (!gateup) for (int i = 1; i < nseg; i++) tot += s[i].m.rows;
    if (w0 >= tot) return;
    int lr;
    const Seg* sg = seg_of(s, gateup ? 1 : nseg, w0, lr);
    prefetch_row<K>(sg->m, lr);
    if (gateup) prefetch_row<K>(s[1].m, w0);
}

#define MVC(KK) case KK: matvec_impl<KK>(*(const Pro*)op.blob, op.segs, op.nseg, op.gateup, bid, nblk, (signed char*)mk_smem); break;
#define MVP(KK) case KK: prefetch_first<KK>(nx.segs, nx.nseg, nx.gateup, bid); break;

#ifndef MK_MINB
#define MK_MINB 1
#endif
#if NT == 1
extern "C" __global__ void __launch_bounds__(256, MK_MINB) mk(const Op* __restrict__ ops, int nops, unsigned* bar) {
    extern __shared__ int4 mk_smem[];
    const int bid = blockIdx.x, nblk = gridDim.x;
    for (int i = 0; i < nops; i++) {
        const Op& op = ops[i];
        switch (op.type) {
        case OP_EMBED:
            if (bid == 0) embed_body(*(const EmbedP*)op.blob, 0);
            break;
        case OP_MATVEC:
            switch (op.k) { MVC_LIST }
            break;
        case OP_CONV: {
            const ConvP& c = *(const ConvP*)op.blob;
            for (int ch = bid * blockDim.x + threadIdx.x; ch < c.E; ch += nblk * blockDim.x) shortconv_body(c, ch);
            break;
        }
        case OP_GCONV: {
            const GConvP& c = *(const GConvP*)op.blob;
            for (int ch = bid * blockDim.x + threadIdx.x; ch < c.C; ch += nblk * blockDim.x) gdn_conv_body(c, ch);
            break;
        }
        case OP_ATTN: {
            const AttnP& a = *(const AttnP*)op.blob;
            for (int vb = bid; vb < op.nvb; vb += nblk) attn_body<HD, NROT>(a, vb % a.nkv, vb / a.nkv, 0, (char*)mk_smem);
            break;
        }
        case OP_GREC: {
            const GdnP& g = *(const GdnP*)op.blob;
            const int per = 128 / (blockDim.x >> 5);   // column blocks per head
            for (int vb = bid; vb < op.nvb; vb += nblk) gdn_rec_body(g, vb / per, (vb % per) * (blockDim.x >> 5));
            break;
        }
        case OP_GNORM: {
            const GNormP& g = *(const GNormP*)op.blob;
            for (int vb = bid; vb < op.nvb; vb += nblk) { gdn_norm_body(g, vb, 0); __syncthreads(); }
            break;
        }
        case OP_ARGMAX:
            if (bid == 0) argmax_body(*(const ArgP*)op.blob, 0);
            break;
        }
        if (i + 1 < nops) {
            const Op& nx = ops[i + 1];
            if (nx.type == OP_MATVEC) {
                switch (nx.k) { MVP_LIST }
            }
            grid_sync(bar, nblk);
        }
    }
}
#endif

extern "C" __global__ void rd_bench(const uint4* __restrict__ a, unsigned long long n, unsigned* out) {
    unsigned acc = 0;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        const uint4 v = __ldg(a + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) out[0] = acc;
}
