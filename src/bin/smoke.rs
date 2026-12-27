use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

fn main() -> anyhow::Result<()> {
    let ctx = CudaContext::new(0)?;
    println!("device: {} cc {:?}", ctx.name()?, ctx.compute_capability()?);
    let src = r#"extern "C" __global__ void add(float* o, const float* a, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=a[i]*2.0f;}"#;
    let ptx = compile_ptx_with_opts(
        src,
        CompileOptions {
            arch: Some("sm_86"),
            ..Default::default()
        },
    )?;
    let module = ctx.load_module(ptx)?;
    let f = module.load_function("add")?;
    let s = ctx.default_stream();
    let a = s.clone_htod(&vec![1.5f32; 1024])?;
    let mut o = s.alloc_zeros::<f32>(1024)?;
    let n = 1024i32;
    let mut b = s.launch_builder(&f);
    b.arg(&mut o).arg(&a).arg(&n);
    unsafe { b.launch(LaunchConfig::for_num_elems(1024))? };
    let h = s.clone_dtoh(&o)?;
    println!("ok {}", h[1023]);
    Ok(())
}
