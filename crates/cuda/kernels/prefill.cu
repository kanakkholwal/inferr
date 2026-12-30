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


// prep_f16 for rows too wide for registers: re-reads f and xres per pass.
__device__ void prep_rows(const Pro& p, int K, u16* xh, float* red) {
    const size_t o = (size_t)blockIdx.x * K;
    float rf = 1.f;
    if (p.f && p.pw) {
        float ss = 0.f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) { const float v = p.f[o + i]; ss += v * v; }
        rf = rsqrtf(block_sum(ss, red) / K + p.eps);
    }
    const float sc = p.scale != 0.f ? p.scale : 1.f;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = p.xres[o + i];
        if (p.f) v += p.f[o + i] * (p.pw ? rf * p.pw[i] : 1.f);
        v *= sc;
        if (p.xout) p.xout[o + i] = v;
        ss += v * v;
    }
    const float rn = p.nw ? rsqrtf(block_sum(ss, red) / K + p.eps) : 1.f;
    __syncthreads();
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = p.xres[o + i];
        if (p.f) v += p.f[o + i] * (p.pw ? rf * p.pw[i] : 1.f);
        v *= sc;
        xh[o + i] = f2h(p.nw ? v * rn * p.nw[i] : v);
    }
}

#define PREP_V 16

// Block per token: residual update (optional post-norm of f), then pre-norm -> fp16 GEMM input.
// Rows up to PREP_V * blockDim stay in registers: re-reading f and xres per pass cost 3-5 row reads.
extern "C" __global__ void prep_f16(Pro p, int K, u16* xh) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const size_t o = (size_t)t * K;
    if (p.mode == 0) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) xh[o + i] = f2h(p.in[o + i]);
        return;
    }
    if (K > PREP_V * (int)blockDim.x) { prep_rows(p, K, xh, red); return; }
    float v[PREP_V], ss = 0.f;
#pragma unroll
    for (int j = 0; j < PREP_V; j++) {
        const int i = threadIdx.x + j * blockDim.x;
        v[j] = p.f && i < K ? p.f[o + i] : 0.f;
        ss += v[j] * v[j];
    }
    const float rf = p.f && p.pw ? rsqrtf(block_sum(ss, red) / K + p.eps) : 1.f;
    const float sc = p.scale != 0.f ? p.scale : 1.f;
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < PREP_V; j++) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < K) {
            float x = p.xres[o + i];
            if (p.f) x += v[j] * (p.pw ? rf * p.pw[i] : 1.f);
            x *= sc;
            if (p.xout) p.xout[o + i] = x;
            v[j] = x;
            ss += x * x;
        }
    }
    const float rn = p.nw ? rsqrtf(block_sum(ss, red) / K + p.eps) : 1.f;
#pragma unroll
    for (int j = 0; j < PREP_V; j++) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < K) xh[o + i] = f2h(p.nw ? v[j] * rn * p.nw[i] : v[j]);
    }
}

// FFN gate on fp16 GEMM outputs, written as the next GEMM input: out = act(g) * u (2 = gelu, else silu)
extern "C" __global__ void act_mul_h(const u16* g, const u16* u, u16* out, long long n, int act) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = h2f(g[i]);
    out[i] = f2h((act == 2 ? gelu_tanh(a) : a / (1.f + __expf(-a))) * h2f(u[i]));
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

#define CONV_T 16
#define CONV_LMAX 8

// Conv input at chunk token t: LFM's B*x gate, or the GDN projection itself.
template <bool LFM>
__device__ __forceinline__ float conv_src(const float* s, int stride, int C, int t, int c) {
    const float* r = s + (size_t)t * stride;
    return LFM ? r[c] * r[2 * C + c] : r[c];
}

// Causal depthwise conv, thread per (channel, CONV_T tokens); thread per channel over the whole chunk
// left 16 SMs idle (LFM3 conv 1.1 ms/layer). Window shifts through registers: constant indices only.
template <bool LFM>
__device__ void conv_body(const float* s, int stride, const float* w, const float* ring, float* y, int pos0, int C, int L, int slots, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * CONV_T;
    if (c >= C) return;
    float wr[CONV_LMAX], win[CONV_LMAX];
#pragma unroll
    for (int k = 0; k < CONV_LMAX; k++) {
        const int kk = k - (CONV_LMAX - L);
        wr[k] = kk >= 0 ? w[c * L + kk] : 0.f;
        win[k] = 0.f;
        const int r = t0 - (CONV_LMAX - 1) + k, pp = pos0 + r;
        if (k < CONV_LMAX - 1 && kk >= 0 && pp >= 0)
            win[k] = r >= 0 ? conv_src<LFM>(s, stride, C, r, c) : ring[(size_t)(pp % slots) * C + c];
    }
    const int t1 = min(t0 + CONV_T, n);
    for (int t = t0; t < t1; t++) {
        win[CONV_LMAX - 1] = conv_src<LFM>(s, stride, C, t, c);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < CONV_LMAX; k++) acc += win[k] * wr[k];
        y[(size_t)t * C + c] = LFM ? s[(size_t)t * stride + C + c] * acc : acc / (1.f + __expf(-acc));
#pragma unroll
        for (int k = 0; k < CONV_LMAX - 1; k++) win[k] = win[k + 1];
    }
}

// Ring keeps the last `slots` conv inputs. Separate launch: in the conv kernel it raced with blocks
// still reading the previous chunk's tail from the ring when the chunk is under 64 tokens.
template <bool LFM>
__device__ void conv_ring_body(const float* s, int stride, float* ring, int pos0, int C, int slots, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = max(0, n - slots) + blockIdx.y;
    if (c >= C || t >= n) return;
    ring[(size_t)((pos0 + t) % slots) * C + c] = conv_src<LFM>(s, stride, C, t, c);
}

extern "C" __global__ void shortconv_n(const float* bcx, const float* w, const float* ring, float* y, const int* pos, int E, int L, int slots, int n) {
    conv_body<true>(bcx, 3 * E, w, ring, y, *pos, E, L, slots, n);
}
extern "C" __global__ void shortconv_ring_n(const float* bcx, float* ring, const int* pos, int E, int slots, int n) {
    conv_ring_body<true>(bcx, 3 * E, ring, *pos, E, slots, n);
}
extern "C" __global__ void gdn_conv_n(const float* proj, int stride, const float* w, const float* ring, float* y, const int* pos, int C, int L, int slots, int n) {
    conv_body<false>(proj, stride, w, ring, y, *pos, C, L, slots, n);
}
extern "C" __global__ void gdn_conv_ring_n(const float* proj, int stride, float* ring, const int* pos, int C, int slots, int n) {
    conv_ring_body<false>(proj, stride, ring, *pos, C, slots, n);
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

// Recurrence over n tokens. A column's 128-dim state sits on 8 lanes (16 dims each, float4 m at dim
// (r + 8m) * 4), so its dot products reduce in 3 shuffles; each lane runs 2 columns, a warp 8. Shuffle
// throughput was the limit with columns across all 32 lanes (Qwen3.5: 41k shuffles per token).
// Prefetches the next token's inputs. First applies any pending decode log, then commits.
extern "C" __global__ void __launch_bounds__(128) gdn_rec_n(GdnPN p, const float* qk, const float* gb) {
    constexpr int S = 128, CPL = 2, WPH = S / (4 * CPL);  // columns per lane, warps per head
    const int lane = threadIdx.x & 31, r = lane & 7, grp = lane >> 3;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), hv = gw / WPH, jw = gw % WPH;
    if (hv >= p.nv) return;
    const int kh = hv % p.nk;
    const int C = (2 * p.nk + p.nv) * S;
    int col[CPL];
#pragma unroll
    for (int c = 0; c < CPL; c++) col[c] = jw + WPH * (grp * CPL + c);
    // this lane's 16 dims of a 128-vector, as 4 float4
    auto ld16 = [&](const float* base, float* dst) {
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const float4 v = *(const float4*)(base + (r + 8 * m) * 4);
            dst[4 * m] = v.x; dst[4 * m + 1] = v.y; dst[4 * m + 2] = v.z; dst[4 * m + 3] = v.w;
        }
    };
    auto sum8 = [](float x) {
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        return x;
    };
    float st[CPL][16];
#pragma unroll
    for (int c = 0; c < CPL; c++) ld16(p.state + ((size_t)hv * S + col[c]) * S, st[c]);
    const int ph = *p.phase, n_old = *p.commit;
    const size_t lk = (size_t)p.ntmax * p.nk * S, ld = (size_t)p.ntmax * p.nv * S, lg = (size_t)p.ntmax * p.nv;
    for (int t = 0; t < n_old; t++) {
        float k[16];
        ld16(p.log_k + (ph ^ 1) * lk + ((size_t)t * p.nk + kh) * S, k);
        const float g = p.log_g[(ph ^ 1) * lg + (size_t)t * p.nv + hv];
        const float* dr = p.log_d + (ph ^ 1) * ld + ((size_t)t * p.nv + hv) * S;
#pragma unroll
        for (int c = 0; c < CPL; c++) {
            const float d = dr[col[c]];
#pragma unroll
            for (int i = 0; i < 16; i++) st[c][i] = st[c][i] * g + k[i] * d;
        }
    }
    auto load = [&](int t, float* q, float* k, float2& g2, float* v) {
        const float* qkt = qk + (size_t)t * 2 * p.nk * S;
        ld16(qkt + kh * S, q);
        ld16(qkt + (p.nk + kh) * S, k);
        g2 = *(const float2*)(gb + ((size_t)t * p.nv + hv) * 2);
        const float* vr = p.conv + (size_t)t * C + 2 * p.nk * S + hv * S;
#pragma unroll
        for (int c = 0; c < CPL; c++) v[c] = vr[col[c]];
    };
    float q[16], k[16], nq[16], nk[16], v[CPL], vn[CPL];
    float2 g2, ng2;
    if (p.n > 0) load(0, q, k, g2, v);
    for (int t = 0; t < p.n; t++) {
        if (t + 1 < p.n) load(t + 1, nq, nk, ng2, vn);
        float o[CPL];
#pragma unroll
        for (int c = 0; c < CPL; c++) {
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) { st[c][i] *= g2.x; d += st[c][i] * k[i]; }
            const float dl = (v[c] - sum8(d)) * g2.y;
            float oc = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) { st[c][i] += k[i] * dl; oc += st[c][i] * q[i]; }
            o[c] = sum8(oc);
        }
        if (r == 0) {
            float* out = p.out + (size_t)t * p.nv * S + hv * S;
#pragma unroll
            for (int c = 0; c < CPL; c++) out[col[c]] = o[c];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) { q[i] = nq[i]; k[i] = nk[i]; }
        g2 = ng2;
#pragma unroll
        for (int c = 0; c < CPL; c++) v[c] = vn[c];
    }
#pragma unroll
    for (int c = 0; c < CPL; c++) {
        float* dst = p.state + ((size_t)hv * S + col[c]) * S;
#pragma unroll
        for (int m = 0; m < 4; m++)
            *(float4*)(dst + (r + 8 * m) * 4) = make_float4(st[c][4 * m], st[c][4 * m + 1], st[c][4 * m + 2], st[c][4 * m + 3]);
    }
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
    float* part;     // attn_m key splits > 1: [n][nh][ksplit][HD_+2] (m, l, unnormalized o)
    int ksplit;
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

// ---- tensor-core flash attention (fp16 mma.sync m16n8k16, f32 accumulate) ----
// Block = (kv head, 64/GQA tokens, output-dim slice); 4 warps, warp w owns query rows 16w..16w+15,
// row r = (token t0 + r / GQA, head kh * GQA + r % GQA). Per KV chunk: S = Q K^T and P V on tensor
// cores, online softmax in registers, P reused from the S fragments. Heads wider than 256 split their
// output dims over gridDim.z (each block recomputes S) to bound registers and smem.

__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldm_x4(u32& r0, u32& r1, u32& r2, u32& r3, const u16* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldm_x2(u32& r0, u32& r1, const u16* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldm_x2t(u32& r0, u32& r1, const u16* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ u32 pack_h2(float lo, float hi) { return (u32)f2h(lo) | ((u32)f2h(hi) << 16); }

// 16-byte global -> shared copy that bypasses registers; ok = false zero-fills (no bytes read).
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool ok) {
    const u32 a = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// Mirrored by mma_attn() in prefill/mod.rs. ST = K/V smem stages: 2 overlaps the next chunk's load
// with this chunk's math (one block per SM, so a lone stage stalled on every load); HD 512 has no room.
template <int HD_> struct MmaCfg {
    static constexpr int OD = HD_ > 256 ? 256 : HD_;   // output dims per block
    static constexpr int KCM = HD_ >= 256 ? 16 : 32;   // keys per smem chunk
    static constexpr int ST = HD_ > 256 ? 1 : 2;
    static constexpr int QS = HD_ + 8, VS = OD + 8;     // smem row strides (16B aligned, bank-spread)
    static constexpr int SMEM = (64 * QS + ST * KCM * (QS + VS)) * 2;
};

template <int HD_>
__device__ void attn_m_body(const AttnN& a) {
    using C = MmaCfg<HD_>;
    constexpr int OD = C::OD, KCM = C::KCM, QS = C::QS, VS = C::VS, TQM = 64 / GQA, NJ = KCM / 8, NO = OD / 8;
    extern __shared__ __align__(16) u16 smm[];
    u16* qs = smm;
    u16* ks0 = qs + 64 * QS;
    u16* vs0 = ks0 + C::ST * KCM * QS;
    constexpr int ZS = HD_ / OD;
    const int kh = blockIdx.x, t0 = blockIdx.y * TQM, d0 = (blockIdx.z % ZS) * OD, kz = blockIdx.z / ZS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    const int pos0 = *a.pos;
    const float scale = a.scale > 0.f ? a.scale : rsqrtf((float)HD_);
    for (int i = threadIdx.x; i < 64 * (HD_ / 2); i += blockDim.x) {
        const int r = i / (HD_ / 2), d = (i % (HD_ / 2)) * 2, t = t0 + r / GQA;
        float x0 = 0.f, x1 = 0.f;
        if (r < TQM * GQA && t < a.n) {
            const float* q = a.q + ((size_t)t * a.nh + kh * GQA + r % GQA) * HD_ + d;
            x0 = q[0] * scale; x1 = q[1] * scale;
        }
        *(u32*)&qs[r * QS + d] = pack_h2(x0, x1);
    }
    // this thread's two rows (g, g + 8 within the warp tile)
    int P[2], lo[2]; bool rv[2];
    for (int h = 0; h < 2; h++) {
        const int r = warp * 16 + g + h * 8, t = t0 + r / GQA;
        rv[h] = r < TQM * GQA && t < a.n;
        P[h] = pos0 + (rv[h] ? t : 0);
        lo[h] = a.window > 0 ? max(0, P[h] - a.window + 1) : 0;
    }
    const int Plast = pos0 + min(t0 + TQM, a.n) - 1;
    const int lo_first = a.window > 0 ? max(0, pos0 + t0 - a.window + 1) : 0;
    // this block's keys [cb, ce]: split kz of ksplit, KCM-aligned (decode steps have 1-2 token tiles)
    const int per = ((Plast - lo_first + a.ksplit) / a.ksplit + KCM - 1) / KCM * KCM;
    const int cb = lo_first + kz * per, ce = min(Plast, cb + per - 1);
    float o[NO][4], m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < NO; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    auto load = [&](int c0, int b) {
        u16* ks = ks0 + b * KCM * QS;
        u16* vs = vs0 + b * KCM * VS;
        for (int i = threadIdx.x; i < KCM * (HD_ / 8); i += blockDim.x) {
            const int r = i / (HD_ / 8), d = (i % (HD_ / 8)) * 8, p = c0 + r;
            cp_async16(&ks[r * QS + d], a.kc + ((size_t)(max(p, 0) % a.cap) * a.nkv + kh) * HD_ + d, p <= ce);
        }
        for (int i = threadIdx.x; i < KCM * (OD / 8); i += blockDim.x) {
            const int r = i / (OD / 8), d = (i % (OD / 8)) * 8, p = c0 + r;
            cp_async16(&vs[r * VS + d], a.vc + ((size_t)(max(p, 0) % a.cap) * a.nkv + kh) * HD_ + d0 + d, p <= ce);
        }
        cp_async_commit();
    };
    if (cb <= ce) load(cb, 0);
    for (int c0 = cb, it = 0; c0 <= ce; c0 += KCM, it++) {
        const int b = C::ST == 2 ? it & 1 : 0;
        if (C::ST == 2 && c0 + KCM <= ce) {
            load(c0 + KCM, b ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const u16* ks = ks0 + b * KCM * QS;
        const u16* vs = vs0 + b * KCM * VS;
        float sc[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        const u16* qa = qs + (warp * 16 + (lane & 15)) * QS + (lane >> 4) * 8;
#pragma unroll 4
        for (int kk = 0; kk < HD_; kk += 16) {
            u32 a0, a1, a2, a3;
            ldm_x4(a0, a1, a2, a3, qa + kk);
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                u32 b0, b1;
                ldm_x2(b0, b1, ks + (j * 8 + (lane & 7)) * QS + kk + ((lane >> 3) & 1) * 8);
                mma_f16(sc[j], a0, a1, a2, a3, b0, b1);
            }
        }
        float mx[2] = {m[0], m[1]};
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = e >> 1, p = c0 + j * 8 + 2 * tq + (e & 1);
                const bool ok = rv[h] && p >= lo[h] && p <= P[h] && p <= ce;
                sc[j][e] = ok ? sc[j][e] : -1e30f;
                mx[h] = fmaxf(mx[h], sc[j][e]);
            }
        float rs[2] = {0.f, 0.f}, corr[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
            corr[h] = __expf(m[h] - mx[h]);
            m[h] = mx[h];
        }
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = e >> 1;
                const float pe = sc[j][e] > -1e29f ? __expf(sc[j][e] - m[h]) : 0.f;
                sc[j][e] = pe;
                rs[h] += pe;
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 1);
            rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 2);
            l[h] = l[h] * corr[h] + rs[h];
        }
#pragma unroll
        for (int j = 0; j < NO; j++) { o[j][0] *= corr[0]; o[j][1] *= corr[0]; o[j][2] *= corr[1]; o[j][3] *= corr[1]; }
#pragma unroll
        for (int kk = 0; kk < KCM / 16; kk++) {
            const u32 a0 = pack_h2(sc[2 * kk][0], sc[2 * kk][1]), a1 = pack_h2(sc[2 * kk][2], sc[2 * kk][3]);
            const u32 a2 = pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), a3 = pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
            const u16* vb = vs + (kk * 16 + (lane & 15)) * VS;
#pragma unroll
            for (int j = 0; j < NO; j++) {
                u32 b0, b1;
                ldm_x2t(b0, b1, vb + j * 8);
                mma_f16(o[j], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
        if (C::ST == 1 && c0 + KCM <= ce) load(c0 + KCM, 0);
    }
    if (a.ksplit > 1) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (!rv[h]) continue;
            const int r = warp * 16 + g + h * 8, t = t0 + r / GQA, hq = kh * GQA + r % GQA;
            float* pp = a.part + (((size_t)t * a.nh + hq) * a.ksplit + kz) * (HD_ + 2);
            if (tq == 0 && d0 == 0) { pp[0] = m[h]; pp[1] = l[h]; }
#pragma unroll
            for (int j = 0; j < NO; j++)
#pragma unroll
                for (int e = 0; e < 2; e++) pp[2 + d0 + j * 8 + 2 * tq + e] = o[j][h * 2 + e];
        }
        return;
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (!rv[h]) continue;
        const int r = warp * 16 + g + h * 8, t = t0 + r / GQA, hq = kh * GQA + r % GQA;
        const float* row = a.qkv + (size_t)t * a.stride;
        const float inv = 1.f / l[h];
#pragma unroll
        for (int j = 0; j < NO; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int d = d0 + j * 8 + 2 * tq + e;
                float v = o[j][h * 2 + e] * inv;
                if (a.gate_elem >= 0) {
                    const float gl = a.gate_elem > 0 ? row[hq * a.q_hs + HD_ + d] : row[a.gate_off + hq];
                    v /= 1.f + __expf(-gl);
                }
                a.out[(size_t)t * a.nh * HD_ + hq * HD_ + d] = v;
            }
    }
}

// Merges attn_m's key splits: block per (token, head), thread per dim; applies the gate.
template <int HD_>
__device__ void attn_merge_body(const AttnN& a) {
    const int row = blockIdx.x, t = row / a.nh, hq = row % a.nh;
    const float* pp = a.part + (size_t)row * a.ksplit * (HD_ + 2);
    float M = -1e30f;
    for (int s = 0; s < a.ksplit; s++) M = fmaxf(M, pp[s * (HD_ + 2)]);
    const float* qrow = a.qkv + (size_t)t * a.stride;
    for (int d = threadIdx.x; d < HD_; d += blockDim.x) {
        float L = 0.f, A = 0.f;
        for (int s = 0; s < a.ksplit; s++) {
            const float* q = pp + s * (HD_ + 2);
            const float e = __expf(q[0] - M);
            L += q[1] * e;
            A += q[2 + d] * e;
        }
        float v = A / L;
        if (a.gate_elem >= 0) v /= 1.f + __expf(-(a.gate_elem > 0 ? qrow[hq * a.q_hs + HD_ + d] : qrow[a.gate_off + hq]));
        a.out[(size_t)t * a.nh * HD_ + hq * HD_ + d] = v;
    }
}

extern "C" __global__ void kv_rope_n(KvP a) { kv_rope_body<HD, NROT>(a); }
extern "C" __global__ void attn_mm(AttnN a) { attn_merge_body<HD>(a); }
extern "C" __global__ void __launch_bounds__(256) attn_n(AttnN a) { attn_n_body<HD>(a); }
extern "C" __global__ void __launch_bounds__(128) attn_m(AttnN a) { attn_m_body<HD>(a); }
#ifdef HD2
extern "C" __global__ void kv_rope_n2(KvP a) { kv_rope_body<HD2, NROT2>(a); }
extern "C" __global__ void __launch_bounds__(256) attn_n2(AttnN a) { attn_n_body<HD2>(a); }
extern "C" __global__ void __launch_bounds__(128) attn_m2(AttnN a) { attn_m_body<HD2>(a); }
extern "C" __global__ void attn_mm2(AttnN a) { attn_merge_body<HD2>(a); }
#endif

extern "C" __global__ void set_int(int* p, int v) { *p = v; }

// Seats the bulk path's first generated token like a chained argmax, minus the GDN log bookkeeping
// (bulk commits state directly, so commit stays 0); undoes the phase flip of the unchained argmax.
extern "C" __global__ void seat_tok(const int* out_tok, int* tok, int* pos, int* hist, int* phase, int advance) {
    const int p = *pos + advance;
    tok[0] = out_tok[0];
    hist[p] = out_tok[0];
    *pos = p;
    *phase ^= 1;
}

// GEMM fp16 output [n][rows] -> f32 dst rows with stride ldc
extern "C" __global__ void h2f_strided(const u16* src, int rows, int n, float* dst, int ldc) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    const int t = i / rows, r = i % rows;
    dst[(size_t)t * ldc + r] = h2f(src[i]);
}
