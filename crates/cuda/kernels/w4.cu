// fp16 tensor-core GEMM that dequantizes K-quant blocks in registers (prefill). Appended to prefill.cu.
// Same numerics class as dequant + cuBLAS fp16 (fp16 products and accumulation, folded into fp32 every
// 128 k) without the fp16 weight scratch pass or the fp16 -> f32 output pass.

#define WK_AS 144   // activation smem row stride in halves: 72 words puts the 4 rows of a 64-bit phase on distinct banks
#define WK_NTH 256  // threads: 8 warps of 32 rows x 64 tokens (each dequantized A fragment feeds 8 mmas)

struct W4P {
    Mat m;              // weights [rows][K], Q4_K / Q5_K / Q6_K
    const u16* x;       // activations [n][K] fp16 (the prep output)
    void* out;          // [n][ldc], f32 or f16
    int ldc; int f16; int n;
};

__device__ __forceinline__ void cp_async8(void* dst, const void* src, bool ok) {
    const u32 a = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(a), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ void mma_h16(u32* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 hsub2(u32 a, u32 b) { u32 r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ u32 hfma2(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) { u32 r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ u32 h2dup(float v) { const u32 h = f2h(v); return h | (h << 16); }

// Bytes b0..b3 of w hold 4 consecutive weights; returns them as fp16 pairs (b0, b1) and (b2, b3) of
// (byte >> sh) & mask, via 1024 + q from the 0x6400 exponent trick minus `bias` (1024 + offset).
__device__ __forceinline__ void unpack4(u32 w, int sh, u32 mask, u32 bias, u32& p0, u32& p1) {
    const u32 v = w >> sh;
    p0 = hsub2((__byte_perm(v, 0, 0x5140) & mask) | 0x64006400u, bias);
    p1 = hsub2((__byte_perm(v, 0, 0x5342) & mask) | 0x64006400u, bias);
}

// BM (weight rows per block) 256 halves activation bytes per FMA, the dominant traffic; 128 gives short
// prompts enough blocks. BN = 8 * NT tokens. ST = cp.async stages of k 128 (half a superblock).
template <int DT, int BM, int NT, int ST_> struct W4Cfg {
    static constexpr int ST = ST_, BN = NT * 8;
    static constexpr int WS = DT == DT_Q4K ? 80 : 112;   // weight smem row bytes per stage
    static constexpr int SB = BM * WS + BN * WK_AS * 2;
    static constexpr int TB = DT == DT_Q6K ? BM * 8 * 2 : BM * 4 * 4;   // decoded scales
    static constexpr int SMEM = ST * SB + TB;
};

// Block = BM rows x BN tokens, 8 warps of BM/8 x BN. out[t][r] = sum_k W[r][k] * x[t][k].
// A thread owns 4 consecutive k per 16-wide mma step (slots tq*2, tq*2+1, 8+tq*2, 9+tq*2); the
// activation fragment uses the same order, so both come from contiguous 32/64-bit shared loads.
template <int DT, int BM, int NT, int ST>
__device__ void w4_body(const W4P& p) {
    using C = W4Cfg<DT, BM, NT, ST>;
    constexpr int MT = BM / 128, BN = C::BN;   // 16-row m-tiles per warp
    extern __shared__ __align__(16) unsigned char sw4[];
    const int K = p.m.K, nb = K >> 8, ns = K >> 7;
    const int tn = (p.n + BN - 1) / BN, tm = (p.m.rows + BM - 1) / BM;
    // groups of 8 row tiles: co-resident blocks share weight tiles and activations in L2
    const int grp = blockIdx.x / (8 * tn), gm = min(8, tm - grp * 8), loc = blockIdx.x - grp * 8 * tn;
    const int r0 = (grp * 8 + loc % gm) * BM, n0 = (loc / gm) * BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
    const int wr = warp * (BM / 8), wn = 0;

    // per-thread load slots, fixed for the whole K loop: 16-byte chunk c of rows rb + 64*it, and
    // activation chunk ca of tokens tb + 32*it (recomputing these per stage dominated the SASS)
    constexpr int WIT = BM * 8 / WK_NTH, AIT = (BN * 16 + WK_NTH - 1) / WK_NTH, BS = DT == DT_Q4K ? 144 : DT == DT_Q5K ? 176 : 192;
    const int c = threadIdx.x & 7, rb = threadIdx.x >> 3;
    const bool wact = DT == DT_Q4K ? c < 5 : c < 7;
    // chunk source: base + kb * stride + hf * hstep
    int coff, stride = BS, hstep;
    const unsigned char* plane = p.m.q;
    if (DT == DT_Q4K) { coff = c == 0 ? 0 : 16 + (c - 1) * 16; hstep = c == 0 ? 0 : 64; }
    else if (DT == DT_Q5K) { coff = c < 3 ? c * 16 : 48 + (c - 3) * 16; hstep = c < 3 ? 0 : 64; }
    else if (c < 4) { coff = c * 16; hstep = 64; }
    else if (c < 6) { coff = 128 + (c - 4) * 16; hstep = 32; }
    else { coff = 0; hstep = 8; stride = 16; plane = p.m.sc; }
    const unsigned char* wsrc[WIT];
    bool wok[WIT];
#pragma unroll
    for (int it = 0; it < WIT; it++) {
        const int row = r0 + rb + (WK_NTH / 8) * it;
        wok[it] = wact && row < p.m.rows;
        wsrc[it] = plane + (size_t)(row < p.m.rows ? row : 0) * nb * stride + coff;
    }
    const int ca = threadIdx.x & 15, tb = threadIdx.x >> 4;
    const u16* asrc[AIT];
    bool aok[AIT];
#pragma unroll
    for (int it = 0; it < AIT; it++) {
        const int tok = n0 + tb + (WK_NTH / 16) * it;
        aok[it] = tok < p.n && tb + (WK_NTH / 16) * it < BN;
        asrc[it] = p.x + (size_t)(tok < p.n ? tok : 0) * K + ca * 8;
    }
    auto load = [&](int s, int b) {
        unsigned char* st = sw4 + b * C::SB;
        const int off = (s >> 1) * stride + (s & 1) * hstep;
        if (wact) {
#pragma unroll
            for (int it = 0; it < WIT; it++) {
                unsigned char* d = st + (rb + (WK_NTH / 8) * it) * C::WS + c * 16;
                if (DT == DT_Q6K && c == 6) cp_async8(d, wsrc[it] + off, wok[it]);
                else cp_async16(d, wsrc[it] + off, wok[it]);
            }
        }
        unsigned char* a = st + BM * C::WS;
#pragma unroll
        for (int it = 0; it < AIT; it++)
            if (BN % 16 == 0 || tb + (WK_NTH / 16) * it < BN)
                cp_async16(a + (tb + (WK_NTH / 16) * it) * WK_AS * 2 + ca * 16, asrc[it] + s * 128, aok[it]);
    };

    unsigned char* tab = sw4 + C::ST * C::SB;
    float f[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++) f[i][j][0] = f[i][j][1] = f[i][j][2] = f[i][j][3] = 0.f;

#pragma unroll
    for (int s = 0; s < C::ST - 1; s++) {
        if (s < ns) load(s, s);
        cp_async_commit();
    }
    // one barrier per stage: it publishes stage s and frees the buffer every warp read in stage s-1,
    // which the next load refills
    for (int s = 0; s < ns; s++) {
        const int b = s % C::ST;
        cp_async_wait<C::ST - 2>();
        __syncthreads();
        if (s + C::ST - 1 < ns) load(s + C::ST - 1, (s + C::ST - 1) % C::ST);
        cp_async_commit();
        const unsigned char* st = sw4 + b * C::SB;
        const u16* a = (const u16*)(st + BM * C::WS);
        const int kb = s >> 1, hf = s & 1;
        // each warp decodes the scales of its own 32 rows: a warp sync instead of a block barrier
        if (DT == DT_Q6K) {
#pragma unroll
            for (int k = 0; k < BM / 32; k++) {
                const int i = wr * 8 + lane + 32 * k, r = i >> 3, j = i & 7, row = r0 + r;
                const float d = row < p.m.rows ? h2f(__ldg(p.m.d + (size_t)row * nb + kb)) : 0.f;
                ((u16*)tab)[i] = f2h(d * (float)(signed char)st[r * C::WS + 96 + j]);
            }
        } else {
#pragma unroll
            for (int k = 0; k < BM / 64; k++) {
                const int i = wr * 4 + lane + 32 * k, r = i >> 2, j = hf * 4 + (i & 3);
                const unsigned char* h = st + r * C::WS;
                int sc, mn;
                q4k_sm(h + 4, j, sc, mn);
                ((u32*)tab)[i] = (u32)f2h(h2f(*(const u16*)h) * sc) | ((u32)f2h(-h2f(*(const u16*)(h + 2)) * mn) << 16);
            }
        }
        __syncwarp();
        u32 c[MT][NT][2];
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
            for (int j = 0; j < NT; j++) c[i][j][0] = c[i][j][1] = 0u;

        if (DT == DT_Q6K) {
            const u32 bias = 0x64206420u;   // 1024 + 32 in both halves
#pragma unroll
            for (int qq = 0; qq < 2; qq++)
#pragma unroll
                for (int kt = 0; kt < 2; kt++) {
                    u32 ql[MT][2], qh[MT][2];
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const unsigned char* w = st + (wr + mt * 16 + g + h * 8) * C::WS;
                            ql[mt][h] = *(const u32*)(w + qq * 32 + kt * 16 + tq * 4);
                            qh[mt][h] = *(const u32*)(w + 64 + kt * 16 + tq * 4);
                        }
#pragma unroll
                    for (int hi = 0; hi < 2; hi++) {
                        const int quad = qq + 2 * hi, e0 = quad * 32 + kt * 16;
                        u32 A[MT][4];
#pragma unroll
                        for (int mt = 0; mt < MT; mt++)
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const u32 u = ((ql[mt][h] >> (4 * hi)) & 0x0F0F0F0Fu) | (((qh[mt][h] >> (2 * quad)) & 0x03030303u) << 4);
                                const u16 sc = ((const u16*)tab)[(wr + mt * 16 + g + h * 8) * 8 + quad * 2 + kt];
                                const u32 s2 = sc | ((u32)sc << 16);
                                u32 p0, p1;
                                unpack4(u, 0, 0x003F003Fu, bias, p0, p1);
                                A[mt][h] = hmul2(p0, s2);
                                A[mt][h + 2] = hmul2(p1, s2);
                            }
#pragma unroll
                        for (int nt = 0; nt < NT; nt++) {
                            const uint2 bv = *(const uint2*)(a + (wn + nt * 8 + g) * WK_AS + e0 + tq * 4);
#pragma unroll
                            for (int mt = 0; mt < MT; mt++) mma_h16(c[mt][nt], A[mt][0], A[mt][1], A[mt][2], A[mt][3], bv.x, bv.y);
                        }
                    }
                }
        } else {
            const int qs0 = DT == DT_Q4K ? 16 : 48;
#pragma unroll
            for (int gp = 0; gp < 2; gp++)
#pragma unroll
                for (int kt = 0; kt < 2; kt++) {
                    // qs byte gp*32 + l: low nibble = sub-block 2gp, high = 2gp+1 (local to this half)
                    u32 w[MT][2], hb[MT][2];
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const unsigned char* row = st + (wr + mt * 16 + g + h * 8) * C::WS;
                            w[mt][h] = *(const u32*)(row + qs0 + gp * 32 + kt * 16 + tq * 4);
                            hb[mt][h] = DT == DT_Q5K ? *(const u32*)(row + 16 + kt * 16 + tq * 4) : 0u;
                        }
#pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        const int jl = 2 * gp + sub, e0 = jl * 32 + kt * 16;
                        u32 A[MT][4];
#pragma unroll
                        for (int mt = 0; mt < MT; mt++)
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const u32 sm = ((const u32*)tab)[(wr + mt * 16 + g + h * 8) * 4 + jl];
                                const u32 s2 = __byte_perm(sm, 0, 0x1010), m2 = __byte_perm(sm, 0, 0x3232);
                                u32 v = (w[mt][h] >> (4 * sub)) & 0x0F0F0F0Fu;
                                if (DT == DT_Q5K) v |= ((hb[mt][h] >> (hf * 4 + jl)) & 0x01010101u) << 4;
                                u32 p0, p1;
                                unpack4(v, 0, 0x001F001Fu, 0x64006400u, p0, p1);
                                A[mt][h] = hfma2(p0, s2, m2);
                                A[mt][h + 2] = hfma2(p1, s2, m2);
                            }
#pragma unroll
                        for (int nt = 0; nt < NT; nt++) {
                            const uint2 bv = *(const uint2*)(a + (wn + nt * 8 + g) * WK_AS + e0 + tq * 4);
#pragma unroll
                            for (int mt = 0; mt < MT; mt++) mma_h16(c[mt][nt], A[mt][0], A[mt][1], A[mt][2], A[mt][3], bv.x, bv.y);
                        }
                    }
                }
        }
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                f[mt][nt][0] += h2f(c[mt][nt][0] & 0xFFFF);
                f[mt][nt][1] += h2f(c[mt][nt][0] >> 16);
                f[mt][nt][2] += h2f(c[mt][nt][1] & 0xFFFF);
                f[mt][nt][3] += h2f(c[mt][nt][1] >> 16);
            }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int row = r0 + wr + mt * 16 + g + (e >> 1) * 8, tok = n0 + wn + nt * 8 + tq * 2 + (e & 1);
                if (row >= p.m.rows || tok >= p.n) continue;
                const size_t o = (size_t)tok * p.ldc + row;
                if (p.f16) ((u16*)p.out)[o] = f2h(f[mt][nt][e]);
                else ((float*)p.out)[o] = f[mt][nt][e];
            }
}

#define W4_ENTRY(dt, name, bm, nt, st)     extern "C" __global__ void __launch_bounds__(WK_NTH) w4_##name##_##bm##_##nt##_##st(W4P p) { w4_body<dt, bm, nt, st>(p); }
#define W4_ALL(bm, nt, st) W4_ENTRY(DT_Q4K, q4k, bm, nt, st) W4_ENTRY(DT_Q5K, q5k, bm, nt, st) W4_ENTRY(DT_Q6K, q6k, bm, nt, st)
W4_ALL(256, 8, 2)
W4_ALL(128, 8, 3)
W4_ALL(256, 6, 2)
W4_ALL(128, 6, 3)
W4_ALL(128, 5, 3)
W4_ALL(128, 4, 2)
