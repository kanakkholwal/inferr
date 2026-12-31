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
    static constexpr int WS = DT == DT_Q4K ? 64 : 96;   // weight smem row bytes per stage (quants only)
    static constexpr int SB = BM * WS + BN * WK_AS * 2;
    static constexpr int TB = 2 * BM * 16;   // decoded scales, 16 B per row-half, double-buffered
    static constexpr int SMEM = ST * SB + TB;
};

// Block = BM rows x BN tokens, 8 warps of BM/8 x BN. out[t][r] = sum_k W[r][k] * x[t][k].
// A thread owns 4 consecutive k per 16-wide mma step (slots tq*2, tq*2+1, 8+tq*2, 9+tq*2); the
// activation fragment uses the same order, so both come from contiguous 32/64-bit shared loads.
template <int DT, int BM, int NT, int ST, bool PART>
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
    // CS chunk slots per row: Q4K's 4 quant chunks fill them, Q5K/Q6K use 6 of 8
    constexpr int CS = DT == DT_Q4K ? 4 : 8, RPI = WK_NTH / CS, WIT = BM / RPI;
    constexpr int AIT = (BN * 16 + WK_NTH - 1) / WK_NTH, BS = DT == DT_Q4K ? 144 : DT == DT_Q5K ? 176 : 192;
    const int c = threadIdx.x % CS, rb = threadIdx.x / CS;
    const bool wact = DT == DT_Q4K || c < 6;
    // chunk source: base + kb * BS + hf * hstep
    int coff, hstep;
    if (DT == DT_Q4K) { coff = 16 + c * 16; hstep = 64; }
    else if (DT == DT_Q5K) { coff = c < 2 ? 16 + c * 16 : 48 + (c - 2) * 16; hstep = c < 2 ? 0 : 64; }
    else if (c < 4) { coff = c * 16; hstep = 64; }
    else { coff = 128 + (c - 4) * 16; hstep = 32; }
    const unsigned char* wsrc[WIT];
    bool wok[WIT];
#pragma unroll
    for (int it = 0; it < WIT; it++) {
        const int row = r0 + rb + RPI * it;
        wok[it] = wact && row < p.m.rows;
        wsrc[it] = p.m.q + (size_t)(row < p.m.rows ? row : 0) * nb * BS + coff;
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
        const int off = (s >> 1) * BS + (s & 1) * hstep;
        if (wact) {
#pragma unroll
            for (int it = 0; it < WIT; it++) cp_async16(st + (rb + RPI * it) * C::WS + c * 16, wsrc[it] + off, wok[it]);
        }
        unsigned char* a = st + BM * C::WS;
#pragma unroll
        for (int it = 0; it < AIT; it++)
            if (BN % 16 == 0 || tb + (WK_NTH / 16) * it < BN)
                cp_async16(a + (tb + (WK_NTH / 16) * it) * WK_AS * 2 + ca * 16, asrc[it] + s * 128, aok[it]);
    };

    unsigned char* tab = sw4 + C::ST * C::SB;
    // PART (the last token tile): mma only the 8-token groups holding real tokens. A separate
    // instantiation: the guard in the full-tile loop cost 10-14% on long prompts.
    const int nact = min(NT, (p.n - n0 + 7) >> 3);
    // Scales stay off the barrier path: a lane decodes 16 B of one row-half (4 Q4K/Q5K (d*sc, -dmin*m)
    // or 8 Q6K d*sc) a stage ahead, from a header fetched to registers a superblock ahead. Products
    // are exact before one fp16 rounding, as before.
    constexpr int RPW = BM / 8, LPR = 32 / RPW, EW = 4 / LPR;
    const int hrow = wr + lane % RPW, hpart = lane / RPW, grow = r0 + hrow;
    const bool hok = grow < p.m.rows;
    const unsigned char* hsrc = DT == DT_Q6K ? p.m.sc + (size_t)(hok ? grow : 0) * nb * 16 : p.m.q + (size_t)(hok ? grow : 0) * nb * BS;
    const u16* dsrc = p.m.d + (size_t)(hok ? grow : 0) * nb;
    auto hdr = [&](int kb, uint4& h, u32& d) {
        h = make_uint4(0u, 0u, 0u, 0u);
        d = 0u;
        if (hok) {
            h = __ldg((const uint4*)(hsrc + (size_t)kb * (DT == DT_Q6K ? 16 : BS)));
            if (DT == DT_Q6K) d = __ldg(dsrc + kb);
        }
    };
    auto decode = [&](int t, const uint4& h, u32 d) {
        u32* dst = (u32*)(tab + (t & 1) * BM * 16 + hrow * 16) + hpart * EW;
        if (DT == DT_Q6K) {
            // int8 -> exact fp16: (0x6400 | (s ^ 0x80)) - 1152
            const u32 d2 = d | (d << 16), w0 = (t & 1) ? h.z : h.x, w1 = (t & 1) ? h.w : h.y;
            const u32 v[4] = {__byte_perm(w0, 0, 0x4140), __byte_perm(w0, 0, 0x4342), __byte_perm(w1, 0, 0x4140), __byte_perm(w1, 0, 0x4342)};
#pragma unroll
            for (int e = 0; e < EW; e++) dst[e] = hmul2(hsub2(v[hpart * EW + e] ^ 0x64806480u, 0x64806480u), d2);
        } else {
            // q4k_sm on bytes: sc[0..11] = h.y, h.z, h.w; half 1 rebuilds 6-bit values from split fields
            const u32 S = (t & 1) ? (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u) : h.y & 0x3F3F3F3Fu;
            const u32 M = (t & 1) ? ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u) : h.z & 0x3F3F3F3Fu;
            const u32 dm = h.x ^ 0x80000000u;   // (d, -dmin)
#pragma unroll
            for (int e = 0; e < EW; e++) {
                const int jl = hpart * EW + e;
                dst[e] = hmul2(hsub2((__byte_perm(S, M, 0x0400 + jl * 0x0101) & 0x00FF00FFu) | 0x64006400u, 0x64006400u), dm);
            }
        }
    };
    uint4 hc, hn = make_uint4(0u, 0u, 0u, 0u);
    u32 dc, dn = 0u;
    hdr(0, hc, dc);
    decode(0, hc, dc);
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
        // next-stage loads go mid-stage, between mma bursts, so their issue and lg throttling overlap
        // tensor work instead of stalling every warp right after the barrier
        if (!(s & 1) && (s >> 1) + 1 < nb) hdr((s >> 1) + 1, hn, dn);
        auto issue = [&]() {
            if (s + C::ST - 1 < ns) load(s + C::ST - 1, (s + C::ST - 1) % C::ST);
            cp_async_commit();
            if (s + 1 < ns) {
                if (s & 1) { hc = hn; dc = dn; }
                decode(s + 1, hc, dc);
            }
        };
        const unsigned char* st = sw4 + b * C::SB;
        const u16* a = (const u16*)(st + BM * C::WS);
        const int hf = s & 1;
        // this stage's scales, written by this warp's lanes last stage (the barrier syncs them)
        const unsigned char* sct = tab + hf * BM * 16;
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
                    if (qq == 0 && kt == 1) issue();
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
                                const u16 sc = ((const u16*)sct)[(wr + mt * 16 + g + h * 8) * 8 + quad * 2 + kt];
                                const u32 s2 = sc | ((u32)sc << 16);
                                u32 p0, p1;
                                unpack4(u, 0, 0x003F003Fu, bias, p0, p1);
                                A[mt][h] = hmul2(p0, s2);
                                A[mt][h + 2] = hmul2(p1, s2);
                            }
#pragma unroll
                        for (int nt = 0; nt < NT; nt++) {
                            if (PART && nt >= nact) break;
                            const uint2 bv = *(const uint2*)(a + (wn + nt * 8 + g) * WK_AS + e0 + tq * 4);
#pragma unroll
                            for (int mt = 0; mt < MT; mt++) mma_h16(c[mt][nt], A[mt][0], A[mt][1], A[mt][2], A[mt][3], bv.x, bv.y);
                        }
                    }
                }
        } else {
            const int qs0 = DT == DT_Q4K ? 0 : 32;
#pragma unroll
            for (int gp = 0; gp < 2; gp++)
#pragma unroll
                for (int kt = 0; kt < 2; kt++) {
                    if (gp == 0 && kt == 1) issue();
                    // qs byte gp*32 + l: low nibble = sub-block 2gp, high = 2gp+1 (local to this half)
                    u32 w[MT][2], hb[MT][2];
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const unsigned char* row = st + (wr + mt * 16 + g + h * 8) * C::WS;
                            w[mt][h] = *(const u32*)(row + qs0 + gp * 32 + kt * 16 + tq * 4);
                            hb[mt][h] = DT == DT_Q5K ? *(const u32*)(row + kt * 16 + tq * 4) : 0u;
                        }
#pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        const int jl = 2 * gp + sub, e0 = jl * 32 + kt * 16;
                        u32 A[MT][4];
#pragma unroll
                        for (int mt = 0; mt < MT; mt++)
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const u32 sm = ((const u32*)sct)[(wr + mt * 16 + g + h * 8) * 4 + jl];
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
                            if (PART && nt >= nact) break;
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
    // Epilogue through a smem [token][row] tile, then 16-byte row-contiguous stores: 64 scalar stores
    // per thread throttled the LSU while nothing else ran on the SM (one block per SM).
    constexpr int TS = BM + 4;   // floats per token row; +4 puts the tq token pairs on distinct banks
    static_assert(BN * TS * 4 <= C::SMEM, "w4 epilogue tile exceeds smem");
    cp_async_wait<0>();
    __syncthreads();
    float* tile = (float*)sw4;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) tile[(wn + nt * 8 + tq * 2 + (e & 1)) * TS + wr + mt * 16 + g + (e >> 1) * 8] = f[mt][nt][e];
    __syncthreads();
    const bool vec = (p.ldc & (p.f16 ? 7 : 3)) == 0 && ((size_t)p.out & 15) == 0;
    if (p.f16) {
        for (int q = threadIdx.x; q < BN * BM / 8; q += WK_NTH) {
            const int t = q / (BM / 8), r = q % (BM / 8) * 8, tok = n0 + t, row = r0 + r;
            if (tok >= p.n) continue;
            const float* v = tile + t * TS + r;
            u16* o = (u16*)p.out + (size_t)tok * p.ldc + row;
            if (vec && row + 8 <= p.m.rows) {
                const float4 a = *(const float4*)v, b = *(const float4*)(v + 4);
                *(uint4*)o = make_uint4(f2h(a.x) | (u32)f2h(a.y) << 16, f2h(a.z) | (u32)f2h(a.w) << 16,
                                        f2h(b.x) | (u32)f2h(b.y) << 16, f2h(b.z) | (u32)f2h(b.w) << 16);
            } else {
                for (int i = 0; i < 8 && row + i < p.m.rows; i++) o[i] = f2h(v[i]);
            }
        }
    } else {
        for (int q = threadIdx.x; q < BN * BM / 4; q += WK_NTH) {
            const int t = q / (BM / 4), r = q % (BM / 4) * 4, tok = n0 + t, row = r0 + r;
            if (tok >= p.n) continue;
            const float* v = tile + t * TS + r;
            float* o = (float*)p.out + (size_t)tok * p.ldc + row;
            if (vec && row + 4 <= p.m.rows) *(float4*)o = *(const float4*)v;
            else
                for (int i = 0; i < 4 && row + i < p.m.rows; i++) o[i] = v[i];
        }
    }
}

template <int BM, int NT> __device__ __forceinline__ bool w4_last_tile(const W4P& p) {
    const int tn = (p.n + NT * 8 - 1) / (NT * 8), tm = (p.m.rows + BM - 1) / BM;
    const int grp = blockIdx.x / (8 * tn), gm = min(8, tm - grp * 8), loc = blockIdx.x - grp * 8 * tn;
    return p.n % (NT * 8) != 0 && loc / gm == tn - 1;   // same block order as w4_body
}
#define W4_ENTRY(dt, name, bm, nt, st)                                                         \
    extern "C" __global__ void __launch_bounds__(WK_NTH) w4_##name##_##bm##_##nt##_##st(W4P p) { \
        if (w4_last_tile<bm, nt>(p)) w4_body<dt, bm, nt, st, true>(p);                         \
        else w4_body<dt, bm, nt, st, false>(p);                                                \
    }
#define W4_ALL(bm, nt, st) W4_ENTRY(DT_Q4K, q4k, bm, nt, st) W4_ENTRY(DT_Q5K, q5k, bm, nt, st) W4_ENTRY(DT_Q6K, q6k, bm, nt, st)
W4_ALL(256, 8, 2)
W4_ALL(128, 8, 3)
W4_ALL(256, 6, 2)
W4_ALL(128, 6, 3)
W4_ALL(128, 5, 3)
W4_ALL(128, 4, 2)
