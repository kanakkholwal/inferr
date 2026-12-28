// HD, NROT and GQA are prepended by the host; token count n is a runtime argument everywhere.

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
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

// Prefill recurrence params; a different layout from decode.cu's GdnP, hence the name.
struct GdnPN {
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
extern "C" __global__ void __launch_bounds__(128) gdn_rec_n(GdnPN p, const float* qk, const float* gb) {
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
