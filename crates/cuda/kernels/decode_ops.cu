// Decode-step mixers and plumbing: short conv, attention, gated delta net, embeddings, argmax.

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

// Uses warps 0-3; any extra warps in the block only join the barriers.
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
    __syncthreads();   // previous body's smem reads are done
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

extern "C" __global__ void rd_bench(const uint4* __restrict__ a, unsigned long long n, unsigned* out) {
    unsigned acc = 0;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        const uint4 v = __ldg(a + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) out[0] = acc;
}
