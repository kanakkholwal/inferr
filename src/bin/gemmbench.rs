use cudarc::cublas::{CudaBlas, result::gemm_ex, sys as b};
use cudarc::driver::{CudaContext, DevicePtr, sys};

fn main() -> anyhow::Result<()> {
    let ctx = CudaContext::new(0)?;
    let s = ctx.new_stream()?;
    let blas = CudaBlas::new(s.clone())?;
    for (m, n, k) in [
        (7680usize, 256usize, 2048usize),
        (7680, 512, 2048),
        (2048, 512, 7680),
        (9216, 512, 2560),
    ] {
        let a = s.alloc_zeros::<u16>(m * k)?;
        let x = s.alloc_zeros::<u16>(n * k)?;
        let c32 = s.alloc_zeros::<f32>(m * n)?;
        let c16 = s.alloc_zeros::<u16>(m * n)?;
        let (pa, px, p32, p16) = (
            a.device_ptr(&s).0,
            x.device_ptr(&s).0,
            c32.device_ptr(&s).0,
            c16.device_ptr(&s).0,
        );
        for (name, comp, ct, pc) in [
            (
                "32F",
                b::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                b::cudaDataType::CUDA_R_32F,
                p32,
            ),
            (
                "16F",
                b::cublasComputeType_t::CUBLAS_COMPUTE_16F,
                b::cudaDataType::CUDA_R_16F,
                p16,
            ),
        ] {
            let (al32, be32) = (1f32, 0f32);
            let (al16, be16) = (0x3C00u16, 0u16);
            let run = || unsafe {
                let (al, be): (*const std::ffi::c_void, *const std::ffi::c_void) = if name == "16F"
                {
                    (&al16 as *const u16 as _, &be16 as *const u16 as _)
                } else {
                    (&al32 as *const f32 as _, &be32 as *const f32 as _)
                };
                gemm_ex(
                    *blas.handle(),
                    b::cublasOperation_t::CUBLAS_OP_T,
                    b::cublasOperation_t::CUBLAS_OP_N,
                    m as i32,
                    n as i32,
                    k as i32,
                    al,
                    pa as _,
                    b::cudaDataType::CUDA_R_16F,
                    k as i32,
                    px as _,
                    b::cudaDataType::CUDA_R_16F,
                    k as i32,
                    be,
                    pc as _,
                    ct,
                    m as i32,
                    comp,
                    b::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
                .unwrap();
            };
            for _ in 0..3 {
                run();
            }
            let e0 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let e1 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            e0.record(&s)?;
            for _ in 0..20 {
                run();
            }
            e1.record(&s)?;
            s.synchronize()?;
            let ms = e0.elapsed_ms(&e1)? / 20.0;
            println!(
                "{m}x{n}x{k} {name}: {:.3} ms {:.1} TFLOPS",
                ms,
                2.0 * (m * n * k) as f64 / (ms as f64 * 1e9)
            );
        }
    }
    Ok(())
}
