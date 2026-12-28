typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

// HD, NROT and GQA are prepended by the host; token count n is a runtime argument everywhere.
#define DT_Q4K 12
#define DT_Q5K 13
#define DT_Q6K 14

__device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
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

struct Mat { const u8* q; const u8* sc; const u16* d; int dtype; int rows; int K; };

__device__ __forceinline__ void q4k_sm(const u8* sc, int j, int& s, int& m) {
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}

// Warp per (row, superblock), lane = 8 consecutive weights -> one 16B store (coalesced 512B per warp).
extern "C" __global__ void deq_f16(Mat m, u16* out) {
    const int nb = m.K >> 8;
    const long long id = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (id >= (long long)m.rows * nb) return;
    const int row = id / nb, b = id % nb;
    const int e0 = lane * 8;
    float v[8];
    if (m.dtype == DT_Q4K || m.dtype == DT_Q5K) {
        const int bs = m.dtype == DT_Q4K ? 144 : 176;
        const u8* blk = m.q + (size_t)id * bs;
        const float d = h2f(*(const u16*)blk), dm = h2f(*(const u16*)(blk + 2));
        const int g = e0 >> 6, w = e0 & 63, hi = w >= 32, l0 = w & 31;
        int s, mn;
        q4k_sm(blk + 4, 2 * g + hi, s, mn);
        const u8* qs = blk + (m.dtype == DT_Q4K ? 16 : 48) + g * 32 + l0;
        const float ds = d * s, dmn = dm * mn;
        for (int i = 0; i < 8; i++) {
            int q = hi ? qs[i] >> 4 : qs[i] & 15;
            if (m.dtype == DT_Q5K) q |= ((blk[16 + l0 + i] >> (2 * g + hi)) & 1) << 4;
            v[i] = ds * q - dmn;
        }
    } else if (m.dtype == DT_Q6K) {
        const u8* q = m.q + (size_t)id * 192;
        const signed char* sc = (const signed char*)(m.sc + (size_t)id * 16);
        const float d = h2f(m.d[id]);
        const int h = e0 >> 7, jj = e0 & 127, quad = jj >> 5, l0 = jj & 31;
        const float c = d * sc[h * 8 + (l0 >> 4) + 2 * quad];
        for (int i = 0; i < 8; i++) {
            const u8 ql = q[h * 64 + (quad & 1) * 32 + l0 + i];
            const int nib = quad >= 2 ? ql >> 4 : ql & 15;
            const int hb = (q[128 + h * 32 + l0 + i] >> (2 * quad)) & 3;
            v[i] = c * (float)((nib | (hb << 4)) - 32);
        }
    } else if (m.dtype == 1) {
        // f16 weights (converted from f32/bf16 on upload): pass through
        *(uint4*)(out + (size_t)row * m.K + b * 256 + e0) = *(const uint4*)((const u16*)m.q + (size_t)row * m.K + b * 256 + e0);
        return;
    } else {
        const float* w = (const float*)m.q + (size_t)row * m.K + b * 256 + e0;
        for (int i = 0; i < 8; i++) v[i] = w[i];
    }
    uint4 o;
    o.x = f2h(v[0]) | ((u32)f2h(v[1]) << 16); o.y = f2h(v[2]) | ((u32)f2h(v[3]) << 16);
    o.z = f2h(v[4]) | ((u32)f2h(v[5]) << 16); o.w = f2h(v[6]) | ((u32)f2h(v[7]) << 16);
    *(uint4*)(out + (size_t)row * m.K + b * 256 + e0) = o;
}

// Prefix of the decode Pro: scale multiplies the updated residual (0 = 1), nw == null skips the pre-norm.
struct Pro { int mode; const float* in; const float* xres; const float* f; const float* pw; const float* nw; float* xout; float eps; float scale; };

// Block per token: residual update (optional post-norm of f), then pre-norm -> fp16 GEMM input.
extern "C" __global__ void prep_f16(Pro p, int K, u16* xh) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    if (p.mode == 0) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) xh[(size_t)t * K + i] = f2h(p.in[(size_t)t * K + i]);
        return;
    }
    float rf = 1.f;
    if (p.f && p.pw) {
        float ss = 0.f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) { const float v = p.f[(size_t)t * K + i]; ss += v * v; }
        rf = rsqrtf(block_sum(ss, red) / K + p.eps);
    }
    const float sc = p.scale != 0.f ? p.scale : 1.f;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = p.xres[(size_t)t * K + i];
        if (p.f) v += p.f[(size_t)t * K + i] * (p.pw ? rf * p.pw[i] : 1.f);
        v *= sc;
        if (p.xout) p.xout[(size_t)t * K + i] = v;
        ss += v * v;
    }
    const float rn = p.nw ? rsqrtf(block_sum(ss, red) / K + p.eps) : 1.f;
    __syncthreads();
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = p.xres[(size_t)t * K + i];
        if (p.f) v += p.f[(size_t)t * K + i] * (p.pw ? rf * p.pw[i] : 1.f);
        v *= sc;
        xh[(size_t)t * K + i] = f2h(p.nw ? v * rn * p.nw[i] : v);
    }
}

__device__ __forceinline__ float gelu_tanh(float x) {
    const float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    return x - x / (1.f + __expf(2.f * u));
}

// in place: g = act(g) * u; act 2 = gelu (Gemma 4), else silu
extern "C" __global__ void silu_mul(float* g, const float* u, long long n, int act) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    g[i] = (act == 2 ? gelu_tanh(a) : a / (1.f + __expf(-a))) * u[i];
}

// Gemma 4 per-layer gate: g[t][i] = gelu(g[t][i]) * inp_pl[t][il * npl + i]
extern "C" __global__ void gelu_mul_pl(float* g, const float* inp_pl, int il, int n_layer, int npl, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * npl) return;
    const int t = i / npl, c = i % npl;
    g[i] = gelu_tanh(g[i]) * inp_pl[((size_t)t * n_layer + il) * npl + c];
}

__device__ __forceinline__ float q5k_elem(const u8* blk, int j) {
    const int g = j >> 6, w = j & 63, hi = w >= 32, l = w & 31, sub = 2 * g + hi;
    int s, mn;
    q4k_sm(blk + 4, sub, s, mn);
    const u8 qb = blk[48 + g * 32 + l];
    const int q = (hi ? qb >> 4 : qb & 15) | (((blk[16 + l] >> sub) & 1) << 4);
    return h2f(*(const u16*)blk) * s * q - h2f(*(const u16*)(blk + 2)) * mn;
}

// Gemma 4 per-layer inputs for (layer, token); same math as decode ple_build.
extern "C" __global__ void ple_build_n(const float* proj, const u8* raw, const float* pnw, float* out, int n_layer, int npl, float eps_e) {
    __shared__ float red[32];
    const int l = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t o = ((size_t)t * n_layer + l) * npl + i;
    const float v = proj[o];
    const float r = rsqrtf(block_sum(v * v, red) / npl + eps_e);
    const float tab = q5k_elem(raw + ((size_t)t * n_layer + l) * 176, i);
    out[o] = (v * r * pnw[i] + tab * sqrtf((float)npl)) * 0.70710678f;
}

extern "C" __global__ void embed_n(Mat m, const int* tok, float* x, float scale) {
    const int t = blockIdx.x, id = tok[t];
    const int nb = m.K >> 8;
    for (int i = threadIdx.x; i < m.K; i += blockDim.x) {
        const int b = i >> 8, j = i & 255;
        float v;
        if (m.dtype == DT_Q6K) {
            const size_t o = (size_t)id * nb + b;
            const u8* q = m.q + o * 192;
            const int h = j >> 7, jj = j & 127, quad = jj >> 5, l = jj & 31;
            const u8 ql = q[h * 64 + (quad & 1) * 32 + l];
            const int nib = quad >= 2 ? ql >> 4 : ql & 15;
            const int hb = (q[128 + h * 32 + l] >> (2 * quad)) & 3;
            v = h2f(m.d[o]) * (float)(signed char)m.sc[o * 16 + h * 8 + (l >> 4) + 2 * quad] * (float)((nib | (hb << 4)) - 32);
        } else {
            const int bs = m.dtype == DT_Q4K ? 144 : 176;
            const u8* blk = m.q + ((size_t)id * nb + b) * bs;
            const int g = j >> 6, w = j & 63, hi = w >= 32, l = w & 31;
            int s, mn;
            q4k_sm(blk + 4, 2 * g + hi, s, mn);
            const u8 qb = blk[(m.dtype == DT_Q4K ? 16 : 48) + g * 32 + l];
            int nib = hi ? qb >> 4 : qb & 15;
            if (m.dtype == DT_Q5K) nib |= ((blk[16 + l] >> (2 * g + hi)) & 1) << 4;
            v = h2f(*(const u16*)blk) * s * nib - h2f(*(const u16*)(blk + 2)) * mn;
        }
        x[(size_t)t * m.K + i] = v * scale;
    }
}

// LFM short conv over n tokens.
extern "C" __global__ void shortconv_n(const float* bcx, const float* w, float* ring, float* y, const int* pos, int E, int L, int slots, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const int pos0 = *pos;
    float wr[16];
    for (int k = 0; k < L; k++) wr[k] = w[c * L + k];
    for (int t = 0; t < n; t++) {
        const int P = pos0 + t;
        const float* row = bcx + (size_t)t * 3 * E;
        float acc = row[c] * row[2 * E + c] * wr[L - 1];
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
    for (int t = max(0, n - slots); t < n; t++) {
        const float* row = bcx + (size_t)t * 3 * E;
        ring[(size_t)((pos0 + t) % slots) * E + c] = row[c] * row[2 * E + c];
    }
}

extern "C" __global__ void gdn_conv_n(const float* proj, int stride, const float* w, float* ring, float* y, const int* pos, int C, int L, int slots, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int pos0 = *pos;
    float wr[8];
    for (int k = 0; k < L; k++) wr[k] = w[c * L + k];
    for (int t = 0; t < n; t++) {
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
    for (int t = max(0, n - slots); t < n; t++) ring[(size_t)((pos0 + t) % slots) * C + c] = proj[(size_t)t * stride + c];
}

struct GdnP {
    const float* conv; const float* proj; int stride; int a_off; int b_off;
    const float* dt; const float* ssm_a; float* state; float* out;
    const int* commit; const int* phase; const float* log_k; const float* log_d; const float* log_g;
    int nk; int nv; float eps; int ntmax; int n;
};

// Per (token, head) scalars and normalized vectors, computed once instead of per state column:
// qk: [n][2][nk][S] (q*rq*scale, k*rk), gb: [n][nv][2] (decay, beta).
extern "C" __global__ void gdn_prep_n(const float* conv, const float* proj, int stride, int a_off, int b_off, const float* dt,
                                      const float* ssm_a, float* qk, float* gb, int nk, int nv, float eps, int n) {
    constexpr int S = 128;
    const int t = blockIdx.x, w = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int C = (2 * nk + nv) * S;
    if (w < 2 * nk) {
        // w < nk: q head w; else k head w - nk (q and k are adjacent in the conv output)
        const float4 v = *(const float4*)(conv + (size_t)t * C + w * S + lane * 4);
        const float r = rsqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) + eps) * (w < nk ? rsqrtf((float)S) : 1.f);
        *(float4*)(qk + ((size_t)t * 2 * nk + w) * S + lane * 4) = make_float4(v.x * r, v.y * r, v.z * r, v.w * r);
    }
    if (blockIdx.y == 0 && threadIdx.x < nv) {
        const int h = threadIdx.x;
        const float* pr = proj + (size_t)t * stride;
        const float x = pr[a_off + h] + dt[h];
        const float sp = x > 20.f ? x : log1pf(__expf(x));
        gb[((size_t)t * nv + h) * 2] = __expf(sp * ssm_a[h]);
        gb[((size_t)t * nv + h) * 2 + 1] = 1.f / (1.f + __expf(-pr[b_off + h]));
    }
}

// Recurrence over n tokens; each warp runs two columns (j, j + 64) as independent chains for ILP.
// First applies any pending decode log, then commits directly (no log).
extern "C" __global__ void __launch_bounds__(128) gdn_rec_n(GdnP p, const float* qk, const float* gb) {
    constexpr int S = 128;
    const int hv = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ja = blockIdx.y * 4 + warp, jb = ja + 64;
    const int kh = hv % p.nk;
    const int C = (2 * p.nk + p.nv) * S;
    float* ca = p.state + ((size_t)hv * S + ja) * S + lane * 4;
    float* cb = p.state + ((size_t)hv * S + jb) * S + lane * 4;
    const float4 va = *(float4*)ca, vb = *(float4*)cb;
    float a4[4] = {va.x, va.y, va.z, va.w}, b4[4] = {vb.x, vb.y, vb.z, vb.w};
    const int ph = *p.phase, n_old = *p.commit;
    const size_t lk = (size_t)p.ntmax * p.nk * S, ld = (size_t)p.ntmax * p.nv * S, lg = (size_t)p.ntmax * p.nv;
    for (int t = 0; t < n_old; t++) {
        const float4 k4 = *(const float4*)(p.log_k + (ph ^ 1) * lk + ((size_t)t * p.nk + kh) * S + lane * 4);
        const float g = p.log_g[(ph ^ 1) * lg + (size_t)t * p.nv + hv];
        const float da = p.log_d[(ph ^ 1) * ld + ((size_t)t * p.nv + hv) * S + ja];
        const float db = p.log_d[(ph ^ 1) * ld + ((size_t)t * p.nv + hv) * S + jb];
        const float k[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
        for (int i = 0; i < 4; i++) { a4[i] = a4[i] * g + k[i] * da; b4[i] = b4[i] * g + k[i] * db; }
    }
    for (int t = 0; t < p.n; t++) {
        const float* qkt = qk + (size_t)t * 2 * p.nk * S;
        const float4 q4 = *(const float4*)(qkt + kh * S + lane * 4), k4 = *(const float4*)(qkt + (p.nk + kh) * S + lane * 4);
        const float2 g2 = *(const float2*)(gb + ((size_t)t * p.nv + hv) * 2);
        const float* vr = p.conv + (size_t)t * C + 2 * p.nk * S + hv * S;
        const float vja = vr[ja], vjb = vr[jb];
        const float q[4] = {q4.x, q4.y, q4.z, q4.w}, k[4] = {k4.x, k4.y, k4.z, k4.w};
        float da = 0.f, db = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) { a4[i] *= g2.x; b4[i] *= g2.x; da += a4[i] * k[i]; db += b4[i] * k[i]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { da += __shfl_xor_sync(0xffffffffu, da, o); db += __shfl_xor_sync(0xffffffffu, db, o); }
        const float dla = (vja - da) * g2.y, dlb = (vjb - db) * g2.y;
        float oa = 0.f, ob = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) { a4[i] += k[i] * dla; b4[i] += k[i] * dlb; oa += a4[i] * q[i]; ob += b4[i] * q[i]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { oa += __shfl_xor_sync(0xffffffffu, oa, o); ob += __shfl_xor_sync(0xffffffffu, ob, o); }
        if (lane == 0) {
            float* out = p.out + (size_t)t * p.nv * S + hv * S;
            out[ja] = oa;
            out[jb] = ob;
        }
    }
    *(float4*)ca = make_float4(a4[0], a4[1], a4[2], a4[3]);
    *(float4*)cb = make_float4(b4[0], b4[1], b4[2], b4[3]);
}

extern "C" __global__ void gdn_norm_n(const float* o, const float* proj, int stride, int z_off, const float* w, float* y, int nv, float eps) {
    __shared__ float red[32];
    const int hv = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = (size_t)t * nv * 128 + hv * 128;
    const float v = o[base + i];
    const float rn = rsqrtf(block_sum(v * v, red) / 128.f + eps);
    const float z = proj[(size_t)t * stride + z_off + hv * 128 + i];
    y[base + i] = v * rn * w[i] * z / (1.f + __expf(-z));
}


struct KvP {
    const float* qkv; int stride; int q_hs; int k_off; int v_off;
    const float* qn; const float* kn; const float* inv_freq;
    u16* kc; u16* vc; int cap; const int* pos; float eps;
    float* q_out;    // [n][nh][HD] normalized + roped
    int nh; int nkv;
    int v_norm;      // weightless RMS norm on V (Gemma 4)
    int kv_write;    // 0 on KV-shared layers: only q heads are processed
};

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

// Warp per (token, head): q heads to q_out, kv heads to the cache.
template <int HD_, int NROT_>
__device__ void kv_rope_body(const KvP& a) {
    constexpr int DPL_ = HD_ / 32;
    const int t = blockIdx.x, h = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int P = *a.pos + t;
    const float* row = a.qkv + (size_t)t * a.stride;
    float v[DPL_];
    if (h < a.nh) {
#pragma unroll
        for (int i = 0; i < DPL_; i++) v[i] = row[h * a.q_hs + lane * DPL_ + i];
        norm_rope<HD_, NROT_>(v, a.qn, a.inv_freq, P, a.eps);
#pragma unroll
        for (int i = 0; i < DPL_; i++) a.q_out[((size_t)t * a.nh + h) * HD_ + lane * DPL_ + i] = v[i];
    } else if (a.kv_write && h < a.nh + a.nkv) {
        const int kh = h - a.nh;
#pragma unroll
        for (int i = 0; i < DPL_; i++) v[i] = row[a.k_off + kh * HD_ + lane * DPL_ + i];
        norm_rope<HD_, NROT_>(v, a.kn, a.inv_freq, P, a.eps);
        const size_t o = ((size_t)(P % a.cap) * a.nkv + kh) * HD_ + lane * DPL_;
#pragma unroll
        float vv[DPL_];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < DPL_; i++) { vv[i] = row[a.v_off + kh * HD_ + lane * DPL_ + i]; ss += vv[i] * vv[i]; }
        const float rv = a.v_norm ? rsqrtf(warp_sum(ss) / HD_ + a.eps) : 1.f;
#pragma unroll
        for (int i = 0; i < DPL_; i++) { a.kc[o + i] = f2h(v[i]); a.vc[o + i] = f2h(vv[i] * rv); }
    }
}

struct AttnN {
    const float* q; const float* qkv; int stride; int q_hs; int gate_off; int gate_elem;
    const u16* kc; const u16* vc; int cap; int window; const int* pos;
    float* out;      // [n][nh*HD_], gated
    int nh; int nkv; int n;
    float scale;     // 0 = 1/sqrt(HD_)
};

#define TQ 8      // tokens per block
#define KC 32     // keys per smem chunk

// Block = (kv head, tile of TQ tokens); 8 warps, warp w owns token t0+w for all GQA heads.
// Scores: lane = key of the smem chunk, q broadcast from smem. P*V: lane = dim group.
// Dynamic smem: ks, vs [KC][HD_+2] (padded against bank conflicts), qs [TQ][GQA][HD_], all fp16.
template <int HD_>
__device__ void attn_n_body(const AttnN& a) {
    constexpr int DPL_ = HD_ / 32;
    extern __shared__ u16 sm[];
    u16* ks = sm;
    u16* vs = ks + KC * (HD_ + 2);
    u16* qs = vs + KC * (HD_ + 2);
    const int kh = blockIdx.x, t0 = blockIdx.y * TQ;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *a.pos;
    const int t = t0 + warp;
    const bool active = t < a.n;
    const int P = pos0 + (active ? t : a.n - 1);
    const int Plast = pos0 + min(t0 + TQ, a.n) - 1;
    const int lo_first = a.window > 0 ? max(0, pos0 + t0 - a.window + 1) : 0;
    const int lo = a.window > 0 ? max(0, P - a.window + 1) : 0;
    const float scale = a.scale > 0.f ? a.scale : rsqrtf((float)HD_);
    for (int g = 0; g < GQA; g++)
        for (int d = lane; d < HD_; d += 32)
            qs[(warp * GQA + g) * HD_ + d] = f2h(active ? a.q[((size_t)t * a.nh + kh * GQA + g) * HD_ + d] * scale : 0.f);
    float acc[GQA][DPL_], m[GQA], l[GQA];
#pragma unroll
    for (int g = 0; g < GQA; g++) {
        m[g] = -1e30f; l[g] = 0.f;
#pragma unroll
        for (int i = 0; i < DPL_; i++) acc[g][i] = 0.f;
    }
    for (int c0 = lo_first; c0 <= Plast; c0 += KC) {
        __syncthreads();
        for (int i = threadIdx.x; i < KC * HD_ / 2; i += blockDim.x) {
            const int r = i / (HD_ / 2), d2 = (i % (HD_ / 2)) * 2, p = c0 + r;
            u32 kv = 0, vv = 0;
            if (p <= Plast) {
                const size_t o = ((size_t)(p % a.cap) * a.nkv + kh) * HD_ + d2;
                kv = *(const u32*)(a.kc + o); vv = *(const u32*)(a.vc + o);
            }
            *(u32*)&ks[r * (HD_ + 2) + d2] = kv; *(u32*)&vs[r * (HD_ + 2) + d2] = vv;
        }
        __syncthreads();
        if (!active || c0 > P) continue;
        const int p = c0 + lane;
        const bool ok = p >= lo && p <= P;
#pragma unroll
        for (int g = 0; g < GQA; g++) {
            const u16* qw = qs + (warp * GQA + g) * HD_;
            const u16* kr = ks + lane * (HD_ + 2);
            float s = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD_; d += 2) {
                const u32 kk = *(const u32*)(kr + d), qq = *(const u32*)(qw + d);
                s += h2f(qq & 0xFFFF) * h2f(kk & 0xFFFF) + h2f(qq >> 16) * h2f(kk >> 16);
            }
            s = ok ? s : -1e30f;
            const float mx = fmaxf(m[g], warp_max(s));
            const float e = ok ? __expf(s - mx) : 0.f;
            const float corr = __expf(m[g] - mx);
            l[g] = l[g] * corr + warp_sum(e);
            m[g] = mx;
#pragma unroll
            for (int i = 0; i < DPL_; i++) acc[g][i] *= corr;
            for (int kk = 0; kk < KC; kk++) {
                const float pk = __shfl_sync(0xffffffffu, e, kk);
                if (pk == 0.f) continue;
                const u16* vr = vs + kk * (HD_ + 2) + lane * DPL_;
#pragma unroll
                for (int i = 0; i < DPL_; i++) acc[g][i] += pk * h2f(vr[i]);
            }
        }
    }
    if (!active) return;
    const float* row = a.qkv + (size_t)t * a.stride;
#pragma unroll
    for (int g = 0; g < GQA; g++) {
        const int hq = kh * GQA + g;
#pragma unroll
        for (int i = 0; i < DPL_; i++) {
            const int d = lane * DPL_ + i;
            const float gl = a.gate_elem > 0 ? row[hq * a.q_hs + HD_ + d] : a.gate_elem == 0 ? row[a.gate_off + hq] : 0.f;
            a.out[(size_t)t * a.nh * HD_ + hq * HD_ + d] = a.gate_elem < 0 ? acc[g][i] / l[g] : acc[g][i] / l[g] / (1.f + __expf(-gl));
        }
    }
}

extern "C" __global__ void kv_rope_n(KvP a) { kv_rope_body<HD, NROT>(a); }
extern "C" __global__ void __launch_bounds__(256) attn_n(AttnN a) { attn_n_body<HD>(a); }
#ifdef HD2
extern "C" __global__ void kv_rope_n2(KvP a) { kv_rope_body<HD2, NROT2>(a); }
extern "C" __global__ void __launch_bounds__(256) attn_n2(AttnN a) { attn_n_body<HD2>(a); }
#endif

extern "C" __global__ void set_int(int* p, int v) { *p = v; }

// GEMM fp16 output [n][rows] -> f32 dst rows with stride ldc
extern "C" __global__ void h2f_strided(const u16* src, int rows, int n, float* dst, int ldc) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    const int t = i / rows, r = i % rows;
    dst[(size_t)t * ldc + r] = h2f(src[i]);
}

// ---- int8 tensor-core GEMM straight from quantized weights (no fp16 scratch) ----
// Activations: int8 per 32 with scale xd and xs = xd * sum(q) (Q4_K/Q5_K min term).

// Block per token: residual/norm like prep_f16 (or plain input), then int8 quantization.
extern "C" __global__ void prep_q8(Pro p, int K, signed char* xq, float* xd, float* xs) {
    __shared__ float red[32];
    const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float rf = 1.f, rn = 1.f;
    if (p.mode != 0) {
        if (p.f && p.pw) {
            float ss = 0.f;
            for (int i = threadIdx.x; i < K; i += blockDim.x) { const float v = p.f[(size_t)t * K + i]; ss += v * v; }
            rf = rsqrtf(block_sum(ss, red) / K + p.eps);
        }
        float ss = 0.f;
        const float sc = p.scale != 0.f ? p.scale : 1.f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float v = p.xres[(size_t)t * K + i];
            if (p.f) v += p.f[(size_t)t * K + i] * (p.pw ? rf * p.pw[i] : 1.f);
            v *= sc;
            if (p.xout) p.xout[(size_t)t * K + i] = v;
            ss += v * v;
        }
        rn = p.nw ? rsqrtf(block_sum(ss, red) / K + p.eps) : 1.f;
    }
    for (int gi = warp; gi < K / 32; gi += blockDim.x >> 5) {
        const int i = gi * 32 + lane;
        float v;
        if (p.mode != 0) {
            v = p.xres[(size_t)t * K + i];
            if (p.f) v += p.f[(size_t)t * K + i] * (p.pw ? rf * p.pw[i] : 1.f);
            if (p.scale != 0.f) v *= p.scale;
            if (p.nw) v *= rn * p.nw[i];
        } else {
            v = p.in[(size_t)t * K + i];
        }
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.f;
        const int q = d > 0.f ? __float2int_rn(v / d) : 0;
        xq[(size_t)t * K + i] = (signed char)q;
        float sum = warp_sum((float)q);
        if (lane == 0) { xd[(size_t)t * (K / 32) + gi] = d; xs[(size_t)t * (K / 32) + gi] = d * sum; }
    }
}

__device__ __forceinline__ void mma_k32(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_k16(int* c, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}

#define MBM 64
#define MBN 64
#define MPAD 16   // smem row stride 272 B: fragment loads hit 32 distinct banks

// Unpacks half a superblock (128 values) of one weight row into int8 + scales.
// Q4_K/Q5_K: values 0..15/31, asc = d*sc, amn = dmin*m per 32. Q6_K: values -32..31, asc per 16.
__device__ __forceinline__ void unpack_half(const Mat& m, int row, int b, int hf, signed char* a, float* asc, float* amn) {
    const int nb = m.K >> 8;
    if (m.dtype == DT_Q6K) {
        const size_t o = (size_t)row * nb + b;
        const u8* q = m.q + o * 192;
        const signed char* sc = (const signed char*)(m.sc + o * 16);
        const float d = h2f(m.d[o]);
        const int h = hf;
        for (int l = 0; l < 32; l += 4) {
            const u32 ql0 = *(const u32*)(q + h * 64 + l), ql1 = *(const u32*)(q + h * 64 + 32 + l), qh = *(const u32*)(q + 128 + h * 32 + l);
            const u32 v0 = __vsub4((ql0 & 0x0F0F0F0F) | ((qh & 0x03030303) << 4), 0x20202020);
            const u32 v1 = __vsub4((ql1 & 0x0F0F0F0F) | (((qh >> 2) & 0x03030303) << 4), 0x20202020);
            const u32 v2 = __vsub4(((ql0 >> 4) & 0x0F0F0F0F) | (((qh >> 4) & 0x03030303) << 4), 0x20202020);
            const u32 v3 = __vsub4(((ql1 >> 4) & 0x0F0F0F0F) | (((qh >> 6) & 0x03030303) << 4), 0x20202020);
            *(u32*)(a + h * 128 + l) = v0;
            *(u32*)(a + h * 128 + 32 + l) = v1;
            *(u32*)(a + h * 128 + 64 + l) = v2;
            *(u32*)(a + h * 128 + 96 + l) = v3;
        }
        for (int i = 0; i < 8; i++) asc[h * 8 + i] = d * (float)sc[h * 8 + i];
        return;
    }
    const int bs = m.dtype == DT_Q4K ? 144 : 176;
    const u8* blk = m.q + ((size_t)row * nb + b) * bs;
    const float d = h2f(*(const u16*)blk), dm = h2f(*(const u16*)(blk + 2));
    const u8* qs = blk + (m.dtype == DT_Q4K ? 16 : 48);
    for (int g = hf * 2; g < hf * 2 + 2; g++) {
        int s1, m1, s2, m2;
        q4k_sm(blk + 4, 2 * g, s1, m1);
        q4k_sm(blk + 4, 2 * g + 1, s2, m2);
        asc[2 * g] = d * s1; amn[2 * g] = dm * m1;
        asc[2 * g + 1] = d * s2; amn[2 * g + 1] = dm * m2;
        for (int l = 0; l < 32; l += 4) {
            const u32 w = *(const u32*)(qs + g * 32 + l);
            u32 lo = w & 0x0F0F0F0F, hi = (w >> 4) & 0x0F0F0F0F;
            if (m.dtype == DT_Q5K) {
                const u32 h = *(const u32*)(blk + 16 + l);
                lo |= ((h >> (2 * g)) & 0x01010101) << 4;
                hi |= ((h >> (2 * g + 1)) & 0x01010101) << 4;
            }
            *(u32*)(a + g * 64 + l) = lo;
            *(u32*)(a + g * 64 + 32 + l) = hi;
        }
    }
}

// out[t][ldc] (rows of W) = int8 GEMM over K; 4 warps as 2x2 of 32x32 warp tiles.
extern "C" __global__ void __launch_bounds__(128) mmq(Mat m, const signed char* xq, const float* xd, const float* xs, int n, float* out, int ldc) {
    __shared__ __align__(16) signed char As[MBM][256 + MPAD];
    __shared__ __align__(16) signed char Bs[MBN][256 + MPAD];
    __shared__ float Asc[MBM][16], Amn[MBM][8], Bd[MBN][8], Bsm[MBN][8];
    const int row0 = blockIdx.x * MBM, tok0 = blockIdx.y * MBN;
    const int K = m.K, nb = K >> 8, K32 = K >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const bool q6 = m.dtype == DT_Q6K;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    for (int b = 0; b < nb; b++) {
        __syncthreads();
        {
            const int r = threadIdx.x >> 1, hf = threadIdx.x & 1;
            if (row0 + r < m.rows) unpack_half(m, row0 + r, b, hf, As[r], Asc[r], Amn[r]);
        }
        for (int i = threadIdx.x; i < MBN * 16; i += 128) {
            const int t = i >> 4, c = i & 15, gt = tok0 + t;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (gt < n) v = *(const uint4*)(xq + (size_t)gt * K + b * 256 + c * 16);
            *(uint4*)&Bs[t][c * 16] = v;
        }
        for (int i = threadIdx.x; i < MBN * 8; i += 128) {
            const int t = i >> 3, s = i & 7, gt = tok0 + t;
            Bd[t][s] = gt < n ? xd[(size_t)gt * K32 + b * 8 + s] : 0.f;
            Bsm[t][s] = gt < n ? xs[(size_t)gt * K32 + b * 8 + s] : 0.f;
        }
        __syncthreads();
#pragma unroll 2
        for (int s = 0; s < 8; s++) {
            float xdv[4][2], xsv[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) { const int t = wn + nt * 8 + tig * 2 + e; xdv[nt][e] = Bd[t][s]; xsv[nt][e] = Bsm[t][s]; }
            u32 bf[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const signed char* br = Bs[wn + nt * 8 + g] + s * 32;
                bf[nt][0] = *(const u32*)(br + tig * 4);
                bf[nt][1] = *(const u32*)(br + 16 + tig * 4);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra = wm + mt * 16 + g, rb = ra + 8;
                const signed char* pa = As[ra] + s * 32;
                const signed char* pb = As[rb] + s * 32;
                const u32 a0 = *(const u32*)(pa + tig * 4), a1 = *(const u32*)(pb + tig * 4);
                const u32 a2 = *(const u32*)(pa + 16 + tig * 4), a3 = *(const u32*)(pb + 16 + tig * 4);
                if (!q6) {
                    const float sa = Asc[ra][s], sb = Asc[rb][s], ma = Amn[ra][s], mb = Amn[rb][s];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        int c[4] = {0, 0, 0, 0};
                        mma_k32(c, a0, a1, a2, a3, bf[nt][0], bf[nt][1]);
                        acc[mt][nt][0] += (float)c[0] * sa * xdv[nt][0] - ma * xsv[nt][0];
                        acc[mt][nt][1] += (float)c[1] * sa * xdv[nt][1] - ma * xsv[nt][1];
                        acc[mt][nt][2] += (float)c[2] * sb * xdv[nt][0] - mb * xsv[nt][0];
                        acc[mt][nt][3] += (float)c[3] * sb * xdv[nt][1] - mb * xsv[nt][1];
                    }
                } else {
                    const float sa0 = Asc[ra][2 * s], sa1 = Asc[ra][2 * s + 1], sb0 = Asc[rb][2 * s], sb1 = Asc[rb][2 * s + 1];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                        mma_k16(c0, a0, a1, bf[nt][0]);
                        mma_k16(c1, a2, a3, bf[nt][1]);
                        acc[mt][nt][0] += ((float)c0[0] * sa0 + (float)c1[0] * sa1) * xdv[nt][0];
                        acc[mt][nt][1] += ((float)c0[1] * sa0 + (float)c1[1] * sa1) * xdv[nt][1];
                        acc[mt][nt][2] += ((float)c0[2] * sb0 + (float)c1[2] * sb1) * xdv[nt][0];
                        acc[mt][nt][3] += ((float)c0[3] * sb0 + (float)c1[3] * sb1) * xdv[nt][1];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int r = row0 + wm + mt * 16 + g + (i >= 2 ? 8 : 0);
                const int t = tok0 + wn + nt * 8 + tig * 2 + (i & 1);
                if (r < m.rows && t < n) out[(size_t)t * ldc + r] = acc[mt][nt][i];
            }
}

// ---- mmq v2: each thread prefetches its own half weight row (16B loads) and the next activation
// tile into registers while the current superblock computes; unpack goes register -> int8 smem.
#define B_V4 ((MBN * 256) / 16 / 128)        // activation uint4 per thread (8)

struct HalfRaw { uint4 v[7]; u32 sc2; u16 d; };

__device__ __forceinline__ void load_half(const Mat& m, int row, int b, int hf, HalfRaw& h) {
    const int nb = m.K >> 8;
    if (m.dtype == DT_Q6K) {
        const size_t o = (size_t)row * nb + b;
        const uint4* q = (const uint4*)(m.q + o * 192);
        h.v[0] = __ldg(q + hf * 4); h.v[1] = __ldg(q + hf * 4 + 1); h.v[2] = __ldg(q + hf * 4 + 2); h.v[3] = __ldg(q + hf * 4 + 3);
        h.v[4] = __ldg(q + 8 + hf * 2); h.v[5] = __ldg(q + 8 + hf * 2 + 1);
        const uint2 s2 = __ldg((const uint2*)(m.sc + o * 16) + hf);
        h.v[6] = make_uint4(s2.x, s2.y, 0, 0);
        h.d = __ldg(m.d + o);
        return;
    }
    const int bs = m.dtype == DT_Q4K ? 144 : 176;
    const uint4* blk = (const uint4*)(m.q + ((size_t)row * nb + b) * bs);
    h.v[0] = __ldg(blk);
    const int qs = m.dtype == DT_Q4K ? 1 : 3;   // qs offset in uint4 units
    for (int i = 0; i < 4; i++) h.v[1 + i] = __ldg(blk + qs + hf * 4 + i);
    if (m.dtype == DT_Q5K) { h.v[5] = __ldg(blk + 1); h.v[6] = __ldg(blk + 2); }
}

__device__ __forceinline__ void unpack_reg(int dt, const HalfRaw& h, int hf, signed char* a, float* asc, float* amn) {
    if (dt == DT_Q6K) {
        const u32* ql = (const u32*)&h.v[0];   // 64 bytes: ql[hf*64 .. +64]
        const u32* qh = (const u32*)&h.v[4];   // 32 bytes: qh[hf*32 .. +32]
        const signed char* sc = (const signed char*)&h.v[6];
        const float d = h2f(h.d);
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const u32 l0 = ql[w], l1 = ql[8 + w], hb = qh[w];
            *(u32*)(a + hf * 128 + w * 4) = __vsub4((l0 & 0x0F0F0F0F) | ((hb & 0x03030303) << 4), 0x20202020);
            *(u32*)(a + hf * 128 + 32 + w * 4) = __vsub4((l1 & 0x0F0F0F0F) | (((hb >> 2) & 0x03030303) << 4), 0x20202020);
            *(u32*)(a + hf * 128 + 64 + w * 4) = __vsub4(((l0 >> 4) & 0x0F0F0F0F) | (((hb >> 4) & 0x03030303) << 4), 0x20202020);
            *(u32*)(a + hf * 128 + 96 + w * 4) = __vsub4(((l1 >> 4) & 0x0F0F0F0F) | (((hb >> 6) & 0x03030303) << 4), 0x20202020);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) asc[hf * 8 + i] = d * (float)sc[i];
        return;
    }
    const u8* hd = (const u8*)&h.v[0];
    const float d = h2f(*(const u16*)hd), dm = h2f(*(const u16*)(hd + 2));
    const u32* qs = (const u32*)&h.v[1];       // 64 bytes: groups 2hf, 2hf+1
    const u32* qh = (const u32*)&h.v[5];       // Q5_K: all 32 qh bytes
#pragma unroll
    for (int gg = 0; gg < 2; gg++) {
        const int g = hf * 2 + gg;
        int s1, m1, s2, m2;
        q4k_sm(hd + 4, 2 * g, s1, m1);
        q4k_sm(hd + 4, 2 * g + 1, s2, m2);
        asc[2 * g] = d * s1; amn[2 * g] = dm * m1;
        asc[2 * g + 1] = d * s2; amn[2 * g + 1] = dm * m2;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const u32 q = qs[gg * 8 + w];
            u32 lo = q & 0x0F0F0F0F, hi = (q >> 4) & 0x0F0F0F0F;
            if (dt == DT_Q5K) {
                lo |= ((qh[w] >> (2 * g)) & 0x01010101) << 4;
                hi |= ((qh[w] >> (2 * g + 1)) & 0x01010101) << 4;
            }
            *(u32*)(a + g * 64 + w * 4) = lo;
            *(u32*)(a + g * 64 + 32 + w * 4) = hi;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) mmq2(Mat m, const signed char* xq, const float* xd, const float* xs, int n, float* out, int ldc) {
    __shared__ __align__(16) signed char As[MBM][256 + MPAD];
    __shared__ __align__(16) signed char Bs[MBN][256 + MPAD];
    __shared__ float Asc[MBM][16], Amn[MBM][8], Bd[MBN][8], Bsm[MBN][8];
    const int row0 = blockIdx.x * MBM, tok0 = blockIdx.y * MBN;
    const int K = m.K, nb = K >> 8, K32 = K >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int dt = m.dtype;
    const bool q6 = dt == DT_Q6K;
    const int my_r = threadIdx.x >> 1, my_hf = threadIdx.x & 1;
    const bool row_ok = row0 + my_r < m.rows;
    HalfRaw hr;
    uint4 rbv[B_V4];
    float bd[4], bs4[4];
    auto load = [&](int b) {
        if (row_ok) load_half(m, row0 + my_r, b, my_hf, hr);
#pragma unroll
        for (int i = 0; i < B_V4; i++) {
            const int idx = threadIdx.x + i * 128, t = idx >> 4, c = idx & 15, gt = tok0 + t;
            rbv[i] = gt < n ? *(const uint4*)(xq + (size_t)gt * K + b * 256 + c * 16) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = threadIdx.x + i * 128, t = idx >> 3, s = idx & 7, gt = tok0 + t;
            bd[i] = gt < n ? xd[(size_t)gt * K32 + b * 8 + s] : 0.f;
            bs4[i] = gt < n ? xs[(size_t)gt * K32 + b * 8 + s] : 0.f;
        }
    };
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    load(0);
    for (int b = 0; b < nb; b++) {
        __syncthreads();
        if (row_ok) unpack_reg(dt, hr, my_hf, As[my_r], Asc[my_r], Amn[my_r]);
#pragma unroll
        for (int i = 0; i < B_V4; i++) {
            const int idx = threadIdx.x + i * 128, t = idx >> 4, c = idx & 15;
            *(uint4*)&Bs[t][c * 16] = rbv[i];
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = threadIdx.x + i * 128, t = idx >> 3, s = idx & 7;
            Bd[t][s] = bd[i]; Bsm[t][s] = bs4[i];
        }
        __syncthreads();
        if (b + 1 < nb) load(b + 1);
#pragma unroll 2
        for (int s = 0; s < 8; s++) {
            float xdv[4][2], xsv[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) { const int t = wn + nt * 8 + tig * 2 + e; xdv[nt][e] = Bd[t][s]; xsv[nt][e] = Bsm[t][s]; }
            u32 bf[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const signed char* br = Bs[wn + nt * 8 + g] + s * 32;
                bf[nt][0] = *(const u32*)(br + tig * 4);
                bf[nt][1] = *(const u32*)(br + 16 + tig * 4);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra_ = wm + mt * 16 + g, rb_ = ra_ + 8;
                const signed char* pa = As[ra_] + s * 32;
                const signed char* pb = As[rb_] + s * 32;
                const u32 a0 = *(const u32*)(pa + tig * 4), a1 = *(const u32*)(pb + tig * 4);
                const u32 a2 = *(const u32*)(pa + 16 + tig * 4), a3 = *(const u32*)(pb + 16 + tig * 4);
                if (!q6) {
                    const float sa = Asc[ra_][s], sb = Asc[rb_][s], ma = Amn[ra_][s], mb = Amn[rb_][s];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        int c[4] = {0, 0, 0, 0};
                        mma_k32(c, a0, a1, a2, a3, bf[nt][0], bf[nt][1]);
                        acc[mt][nt][0] += (float)c[0] * sa * xdv[nt][0] - ma * xsv[nt][0];
                        acc[mt][nt][1] += (float)c[1] * sa * xdv[nt][1] - ma * xsv[nt][1];
                        acc[mt][nt][2] += (float)c[2] * sb * xdv[nt][0] - mb * xsv[nt][0];
                        acc[mt][nt][3] += (float)c[3] * sb * xdv[nt][1] - mb * xsv[nt][1];
                    }
                } else {
                    const float sa0 = Asc[ra_][2 * s], sa1 = Asc[ra_][2 * s + 1], sb0 = Asc[rb_][2 * s], sb1 = Asc[rb_][2 * s + 1];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                        mma_k16(c0, a0, a1, bf[nt][0]);
                        mma_k16(c1, a2, a3, bf[nt][1]);
                        acc[mt][nt][0] += ((float)c0[0] * sa0 + (float)c1[0] * sa1) * xdv[nt][0];
                        acc[mt][nt][1] += ((float)c0[1] * sa0 + (float)c1[1] * sa1) * xdv[nt][1];
                        acc[mt][nt][2] += ((float)c0[2] * sb0 + (float)c1[2] * sb1) * xdv[nt][0];
                        acc[mt][nt][3] += ((float)c0[3] * sb0 + (float)c1[3] * sb1) * xdv[nt][1];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int r = row0 + wm + mt * 16 + g + (i >= 2 ? 8 : 0);
                const int t = tok0 + wn + nt * 8 + tig * 2 + (i & 1);
                if (r < m.rows && t < n) out[(size_t)t * ldc + r] = acc[mt][nt][i];
            }
}
