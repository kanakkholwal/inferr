use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

fn main() -> anyhow::Result<()> {
    let ctx = CudaContext::new(0)?;
    let s = ctx.new_stream()?;
    let src = r#"
// rows of rb bytes; warp reads a row in 512B steps. mode 0: rows interleaved across warps; mode 1: each warp owns a contiguous run of rows
extern "C" __global__ void rows(const unsigned char* __restrict__ a, int nrows, int rb, int mode, unsigned* out) {
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), nw = gridDim.x * (blockDim.x >> 5);
    unsigned acc = 0;
    const int per = (nrows + nw - 1) / nw;
    for (int k = 0; k < per; k++) {
        const int r = mode == 0 ? wid + k * nw : wid * per + k;
        if (r >= nrows) break;
        const unsigned char* row = a + (size_t)r * rb;
#pragma unroll 4
        for (int o = lane * 16; o < rb; o += 512) { const uint4 v = __ldg((const uint4*)(row + o)); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    }
    if (acc == 0x12345678) out[0] = acc;
}

// Q4_K-like: 144B blocks, header + qs per lane (8 lanes per block, 4 blocks per warp step). hdr=0 skips the header load
extern "C" __global__ void q4k(const unsigned char* __restrict__ a, int nrows, int nb, int hdr, unsigned* out) {
    const int lane = threadIdx.x & 31, sub = lane >> 3, p = lane & 7;
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), nw = gridDim.x * (blockDim.x >> 5);
    unsigned acc = 0;
    for (int r = wid; r < nrows; r += nw) {
        const unsigned char* row = a + (size_t)r * nb * 144;
#pragma unroll 4
        for (int b = sub; b < nb; b += 4) {
            const unsigned char* blk = row + b * 144;
            const uint4 q = __ldg((const uint4*)(blk + 16 + p * 16));
            acc ^= q.x ^ q.w;
            if (hdr) { const uint4 h = __ldg((const uint4*)blk); acc ^= h.x; }
        }
    }
    if (acc == 0x12345678) out[0] = acc;
}
// Q6_K planes: q 192B (ql + qh), sc 16B, d 2B. small=0 skips sc/d loads
extern "C" __global__ void q6k(const unsigned char* __restrict__ q, const unsigned char* __restrict__ sc, const unsigned short* __restrict__ d, int nrows, int nb, int small, unsigned* out) {
    const int lane = threadIdx.x & 31, sub = lane >> 3, p = lane & 7, h = p >> 2, l0 = ((p & 3) * 16) & 31;
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), nw = gridDim.x * (blockDim.x >> 5);
    unsigned acc = 0;
    for (int r = wid; r < nrows; r += nw) {
        const size_t o = (size_t)r * nb;
#pragma unroll 4
        for (int b = sub; b < nb; b += 4) {
            const unsigned char* qb = q + (o + b) * 192;
            const uint4 ql = __ldg((const uint4*)(qb + p * 16));
            const uint4 qh = __ldg((const uint4*)(qb + 128 + h * 32 + l0));
            acc ^= ql.x ^ qh.y;
            if (small) { acc ^= __ldg(sc + (o + b) * 16 + h * 8 + (l0 >> 4)) ^ __ldg(sc + (o + b) * 16 + h * 8 + 4) ^ __ldg(d + o + b); }
        }
    }
    if (acc == 0x12345678) out[0] = acc;
}
"#;
    let ptx = compile_ptx_with_opts(
        src,
        CompileOptions {
            arch: Some("sm_86"),
            ..Default::default()
        },
    )?;
    let m = ctx.load_module(ptx)?;
    let f = m.load_function("rows")?;
    let bytes = 192usize << 20;
    let a = s.alloc_zeros::<u8>(bytes)?;
    let mut out = s.alloc_zeros::<u32>(1)?;
    for rb in [1152i32, 1536, 4320, 6144] {
        for mode in [0i32, 1] {
            for grid in [64u32, 256] {
                let nrows = (bytes / rb as usize) as i32;
                let cfg = LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let e0 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                let e1 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                for it in 0..11 {
                    if it == 1 {
                        e0.record(&s)?;
                    }
                    let mut b = s.launch_builder(&f);
                    b.arg(&a).arg(&nrows).arg(&rb).arg(&mode).arg(&mut out);
                    unsafe { b.launch(cfg)? };
                }
                e1.record(&s)?;
                s.synchronize()?;
                let ms = e0.elapsed_ms(&e1)? / 10.0;
                println!(
                    "rb {rb:5} mode {mode} grid {grid:4}: {:.1} GB/s",
                    (nrows as f64 * rb as f64) / (ms as f64 * 1e6)
                );
            }
        }
    }
    let f4 = m.load_function("q4k")?;
    let f6 = m.load_function("q6k")?;
    for nb in [8i32, 30] {
        for hdr in [0i32, 1] {
            let nrows = (bytes / (nb as usize * 144)) as i32;
            let cfg = LaunchConfig {
                grid_dim: (64, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let e0 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let e1 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            for it in 0..11 {
                if it == 1 {
                    e0.record(&s)?;
                }
                let mut b = s.launch_builder(&f4);
                b.arg(&a).arg(&nrows).arg(&nb).arg(&hdr).arg(&mut out);
                unsafe { b.launch(cfg)? };
            }
            e1.record(&s)?;
            s.synchronize()?;
            let ms = e0.elapsed_ms(&e1)? / 10.0;
            println!(
                "q4k nb {nb} hdr {hdr}: {:.1} GB/s",
                (nrows as f64 * nb as f64 * 144.0) / (ms as f64 * 1e6)
            );
        }
    }
    let scb = s.alloc_zeros::<u8>(bytes / 12)?;
    let db = s.alloc_zeros::<u16>(bytes / 192)?;
    for small in [0i32, 1] {
        let nb = 8i32;
        let nrows = (bytes / (nb as usize * 210)) as i32;
        let cfg = LaunchConfig {
            grid_dim: (64, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let e0 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let e1 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        for it in 0..11 {
            if it == 1 {
                e0.record(&s)?;
            }
            let mut b = s.launch_builder(&f6);
            b.arg(&a)
                .arg(&scb)
                .arg(&db)
                .arg(&nrows)
                .arg(&nb)
                .arg(&small)
                .arg(&mut out);
            unsafe { b.launch(cfg)? };
        }
        e1.record(&s)?;
        s.synchronize()?;
        let ms = e0.elapsed_ms(&e1)? / 10.0;
        println!(
            "q6k small {small}: {:.1} GB/s",
            (nrows as f64 * nb as f64 * 210.0) / (ms as f64 * 1e6)
        );
    }
    Ok(())
}
