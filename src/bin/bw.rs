use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

fn main() -> anyhow::Result<()> {
    let ctx = CudaContext::new(0)?;
    let s = ctx.new_stream()?;
    let src = r#"
extern "C" __global__ void rd(const uint4* __restrict__ a, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldg(a + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) out[0] = acc;
}
extern "C" __global__ void nop() {}
"#;
    let ptx = compile_ptx_with_opts(
        src,
        CompileOptions {
            arch: Some("sm_86"),
            ..Default::default()
        },
    )?;
    let m = ctx.load_module(ptx)?;
    let f = m.load_function("rd")?;
    let nop = m.load_function("nop")?;
    let bytes = 512usize << 20;
    let a = s.alloc_zeros::<u8>(bytes)?;
    let mut out = s.alloc_zeros::<u32>(1)?;
    let n = bytes / 16;
    for grid in [64u32, 128, 256, 512, 1024, 2048] {
        for block in [256u32, 512] {
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut run = |s: &std::sync::Arc<cudarc::driver::CudaStream>| -> anyhow::Result<()> {
                let mut b = s.launch_builder(&f);
                b.arg(&a).arg(&n).arg(&mut out);
                unsafe { b.launch(cfg)? };
                Ok(())
            };
            run(&s)?;
            s.synchronize()?;
            let e0 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let e1 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            e0.record(&s)?;
            for _ in 0..10 {
                run(&s)?;
            }
            e1.record(&s)?;
            s.synchronize()?;
            let ms = e0.elapsed_ms(&e1)? / 10.0;
            println!(
                "grid {grid:5} block {block}: {:.1} GB/s",
                bytes as f64 / (ms as f64 * 1e6)
            );
        }
    }
    // launch overhead: 1000 empty kernels eager vs graph
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let e0 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
    let e1 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
    let t = std::time::Instant::now();
    e0.record(&s)?;
    for _ in 0..1000 {
        unsafe { s.launch_builder(&nop).launch(cfg)? };
    }
    e1.record(&s)?;
    s.synchronize()?;
    println!(
        "eager nop: {:.2} us/launch gpu, {:.2} us host",
        e0.elapsed_ms(&e1)?,
        t.elapsed().as_secs_f64() * 1e3
    );
    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    for _ in 0..1000 {
        unsafe { s.launch_builder(&nop).launch(cfg)? };
    }
    let g = s.end_capture(sys::CUgraphInstantiate_flags(0))?.unwrap();
    g.launch()?;
    s.synchronize()?;
    e0.record(&s)?;
    g.launch()?;
    e1.record(&s)?;
    s.synchronize()?;
    println!("graph nop: {:.2} us/launch", e0.elapsed_ms(&e1)?);
    Ok(())
}
