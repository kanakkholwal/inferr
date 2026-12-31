use crate::cpu_ref::vec_f32;
use crate::gguf::{DType, Gguf, TensorInfo};
use crate::model::{Config, LayerKind, t, t_raw};
use anyhow::{Context, Result, bail};
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, DevicePtr,
    DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits, sys,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

// decode kernels: matvec paths first (they define the XQ/Seg types the ops reuse)
const SRC: &str = concat!(
    include_str!("../../kernels/decode_matvec.cu"),
    "\n",
    include_str!("../../kernels/decode_ops.cu")
);
const COMMON: &str = include_str!("../../kernels/common.cuh");
const DT_F16: i32 = 1;
const DT_Q4K: i32 = 12;
const DT_Q5K: i32 = 13;
const DT_Q6K: i32 = 14;
const NSPLIT: i32 = 8;
const CONV_SLOTS: i32 = 32;
const CTL_POS: usize = 0;
const CTL_COMMIT: usize = 1;
const CTL_TOK: usize = 8;
const CTL_OUT: usize = 8 + NT_MAX;
const CTL_LEN: usize = 8 + 2 * NT_MAX;
/// Initial full-attention KV capacity (tokens); doubles on demand up to max_ctx.
const KV_INIT: usize = 1024;
/// VRAM kept free beside GEMM prefill buffers: cuBLAS handle, workspace and lazily loaded kernels
/// measured 8-24 MiB on the 3050 (VERBOSE prints it). A 160 MiB guess had cut Gemma 4 chunks to
/// 32 tokens, so every weight was dequantized 32 times per 1000-token prompt.
const GEMM_RESERVE: usize = 32 << 20;
/// Below this much free VRAM after a prompt the prefill buffers are released for decode.
const PF_RELEASE_BELOW: usize = 128 << 20;
/// Largest tokens-per-step: bounded by matvec shared memory at K = n_ff.
pub const NT_MAX: usize = 16;
/// Prompts up to this length prefill through 16-token graph steps. The GEMM path dequantizes every
/// weight once per chunk, a fixed cost of about four graph steps on LFM3 and Qwen3.5 (measured
/// sweep: graphs won below ~60 tokens, lost from ~74).
pub const GEMM_MIN_TOKENS: usize = 64;
/// Steps with at least this many tokens use the int8 tensor-core path.
fn mma_min() -> usize {
    crate::settings::get().mma_min
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Mat {
    q: u64,
    sc: u64,
    d: u64,
    dtype: i32,
    rows: i32,
    k: i32,
}

impl Mat {
    /// Rows [r0, r0 + n) as their own matrix; rows are contiguous in every weight format.
    fn rows_slice(&self, r0: usize, n: usize) -> Mat {
        let (r0, k) = (r0 as u64, self.k as u64);
        let nb = k / 256;
        let mut m = *self;
        m.rows = n as i32;
        match self.dtype {
            DT_Q4K => m.q += r0 * nb * 144,
            DT_Q5K => m.q += r0 * nb * 176,
            DT_Q6K => {
                m.q += r0 * nb * 192;
                m.sc += r0 * nb * 16;
                m.d += r0 * nb * 2;
            }
            DT_F16 => m.q += r0 * k * 2,
            _ => m.q += r0 * k * 4,
        }
        m
    }
}
unsafe impl DeviceRepr for Mat {}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
struct Seg {
    m: Mat,
    out: u64,
    out_stride: i32,
}
unsafe impl DeviceRepr for Seg {}
unsafe impl ValidAsZeroBits for Seg {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pro {
    mode: i32,
    input: u64,
    xres: u64,
    f: u64,
    pw: u64,
    nw: u64,
    xout: u64,
    eps: f32,
    scale: f32,
    mul: u64,
    mul_stride: i32,
}
unsafe impl DeviceRepr for Pro {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnP {
    qkv: u64,
    stride: i32,
    q_hs: i32,
    k_off: i32,
    v_off: i32,
    gate_off: i32,
    gate_elem: i32,
    qn: u64,
    kn: u64,
    inv_freq: u64,
    kc: u64,
    vc: u64,
    cap: i32,
    window: i32,
    pos: u64,
    eps: f32,
    part: u64,
    counter: u64,
    out: u64,
    nsplit: i32,
    nh: i32,
    nkv: i32,
    scale: f32,
    v_norm: i32,
    kv_ro: i32,
}
unsafe impl DeviceRepr for AttnP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GdnP {
    conv: u64,
    proj: u64,
    stride: i32,
    a_off: i32,
    b_off: i32,
    dt: u64,
    ssm_a: u64,
    state: u64,
    out: u64,
    log_k: u64,
    log_d: u64,
    log_g: u64,
    commit: u64,
    phase: u64,
    nk: i32,
    nv: i32,
    eps: f32,
    ntmax: i32,
}
unsafe impl DeviceRepr for GdnP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ConvP {
    bcx: u64,
    w: u64,
    ring: u64,
    y: u64,
    pos: u64,
    e: i32,
    l: i32,
    slots: i32,
}
unsafe impl DeviceRepr for ConvP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GConvP {
    proj: u64,
    stride: i32,
    w: u64,
    ring: u64,
    y: u64,
    pos: u64,
    c: i32,
    l: i32,
    slots: i32,
}
unsafe impl DeviceRepr for GConvP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GNormP {
    o: u64,
    proj: u64,
    stride: i32,
    z_off: i32,
    w: u64,
    y: u64,
    nv: i32,
    eps: f32,
}
unsafe impl DeviceRepr for GNormP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EmbedP {
    m: Mat,
    tok: u64,
    x: u64,
    scale: f32,
}
unsafe impl DeviceRepr for EmbedP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PleP {
    proj: u64,
    raw: u64,
    pnw: u64,
    out: u64,
    n_layer: i32,
    npl: i32,
    eps_e: f32,
}
unsafe impl DeviceRepr for PleP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ArgP {
    logits: u64,
    n: i32,
    out_tok: u64,
    tok: u64,
    pos: u64,
    hist: u64,
    rows: i32,
    chain: i32,
    advance: i32,
    commit: u64,
    phase: u64,
}
unsafe impl DeviceRepr for ArgP {}

/// Device copy of one weight matrix; Q6_K split into (q, sc, d) planes for aligned loads.
struct DMat {
    _bufs: Vec<CudaSlice<u8>>,
    mat: Mat,
}

impl DMat {
    fn bytes(&self) -> usize {
        let nb = (self.mat.k / 256) as usize * self.mat.rows as usize;
        nb * match self.mat.dtype {
            DT_Q6K => 210,
            DT_Q5K => 176,
            _ => 144,
        }
    }
}

enum Mixer {
    Conv {
        in_proj: DMat,
        out_proj: DMat,
        w: CudaSlice<f32>,
        ring: CudaSlice<f32>,
    },
    Attn {
        wq: DMat,
        /// None on KV-shared layers (Gemma 4), which read layer `src`'s cache
        wk: Option<DMat>,
        wv: Option<DMat>,
        wg: Option<DMat>,
        wo: DMat,
        qn: CudaSlice<f32>,
        kn: Option<CudaSlice<f32>>,
        kv: Option<RefCell<Kv>>,
        src: usize,
        swa: bool,
    },
    Gdn {
        wqkv: DMat,
        wz: DMat,
        walpha: DMat,
        wbeta: DMat,
        wout: DMat,
        conv_w: CudaSlice<f32>,
        ring: CudaSlice<f32>,
        dt: CudaSlice<f32>,
        ssm_a: CudaSlice<f32>,
        norm: CudaSlice<f32>,
        state: CudaSlice<f32>,
        log_k: CudaSlice<f32>,
        log_d: CudaSlice<f32>,
        log_g: CudaSlice<f32>,
    },
}

/// KV cache of one attention layer. Full-attention caches grow on demand (position-major layout
/// makes growth a prefix copy); sliding-window caches are a fixed ring.
struct Kv {
    kc: CudaSlice<u16>,
    vc: CudaSlice<u16>,
    cap: i32,
    /// elements per position (n_head_kv * head dim of this layer)
    kvd: usize,
}

/// Host copy of the sequence state after `tokens` (prompt cache entry).
pub struct Snapshot {
    pub tokens: Vec<u32>,
    bufs: Vec<Vec<u8>>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.len()).sum()
    }
}

/// Sandwich (LFM3): x += pn(mixer(n(x))); x += pn2(ffn(n2(x))). Pre-norm (Qwen): no pn/pn2, and
/// post_attn_norm is the FFN input norm.
struct Layer {
    attn_norm: CudaSlice<f32>,
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: Option<CudaSlice<f32>>,
    post_ffn_norm: Option<CudaSlice<f32>>,
    gate: DMat,
    up: DMat,
    down: DMat,
    mixer: Mixer,
    /// Gemma 4 per-layer input block: gelu(gate . x) * inp_pl -> proj -> post-norm, residual
    ple: Option<(DMat, DMat, CudaSlice<f32>)>,
    out_scale: f32,
}

/// Which branch output a layer leaves for the next prologue to fold into the residual.
#[derive(Clone, Copy)]
enum Tail {
    Ffn,
    /// Gemma 4 per-layer embedding block.
    Ple,
}

// Architecture differences are resolved here once, so the decode and prefill paths only map
// the answers onto their own buffers.
impl Layer {
    /// Residual update left pending: (branch, its post-norm weight, residual scale with 0 = 1).
    fn tail(&self) -> (Tail, Option<&CudaSlice<f32>>, f32) {
        match &self.ple {
            Some((_, _, post)) => (Tail::Ple, Some(post), self.out_scale),
            None => (Tail::Ffn, self.post_ffn_norm.as_ref(), 0.0),
        }
    }

    /// FFN prologue norms: (post-norm of the attention output when separate, pre-FFN norm).
    fn ffn_norms(&self) -> (Option<&CudaSlice<f32>>, &CudaSlice<f32>) {
        match &self.ffn_norm {
            Some(f) => (Some(&self.post_attn_norm), f),
            None => (None, &self.post_attn_norm),
        }
    }
}

/// Gate activation id shared by the decode and prefill kernels: 1 = SiLU, 2 = GELU (Gemma).
fn act_code(c: &Config) -> i32 {
    if c.gelu { 2 } else { 1 }
}

/// One NVRTC build of decode.cu for a fixed tokens-per-step.
struct Kernels {
    _module: Arc<CudaModule>,
    nt: usize,
    matvec: HashMap<usize, CudaFunction>,
    /// Gemma 4 variants, separate instantiations so the shared matvec keeps its registers:
    /// "x" f16/mul/no-norm/scale/gelu, "g" gelu only, "s" residual scale only
    matvecv: HashMap<(char, usize), (CudaFunction, u32)>,
    occ: HashMap<usize, u32>,
    prep: HashMap<usize, CudaFunction>,
    mmv: HashMap<usize, (CudaFunction, u32)>,
    conv: CudaFunction,
    attn: CudaFunction,
    attn2: Option<CudaFunction>,
    ple: Option<CudaFunction>,
    gdn_conv: CudaFunction,
    gdn_rec: CudaFunction,
    gdn_norm: CudaFunction,
    embed: CudaFunction,
    argmax: CudaFunction,
    rd: CudaFunction,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StepKind {
    pub nt: usize,
    /// logits for every token (speculative verify) instead of only the last one
    pub all_logits: bool,
    /// feed the last prediction back as next input and advance pos by nt (decode / prefill)
    pub chain: bool,
}

pub struct CudaModel {
    pub cfg: Config,
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    arch: &'static str,
    nsm: u32,
    kernels: RefCell<HashMap<usize, Rc<Kernels>>>,
    graphs: RefCell<HashMap<StepKind, Rc<CudaGraph>>>,
    layers: Vec<Layer>,
    emb: DMat,
    /// untied LM head; None = tied to emb
    head: Option<DMat>,
    out_norm: CudaSlice<f32>,
    inv_freq_full: CudaSlice<f32>,
    inv_freq_swa: CudaSlice<f32>,
    pl_proj: Option<DMat>,
    pl_norm: Option<CudaSlice<f32>>,
    /// (file mapping, table byte offset, row bytes) of the per-layer embedding table
    ple_map: Option<(memmap2::Mmap, usize, usize)>,
    ple_raw: CudaSlice<u8>,
    inp_pl: CudaSlice<f32>,
    pl_projbuf: CudaSlice<f32>,
    pebuf: CudaSlice<f32>,
    pe2buf: CudaSlice<f32>,
    x: [CudaSlice<f32>; 2],
    fbuf: CudaSlice<f32>,
    obuf: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    ybuf: CudaSlice<f32>,
    /// roped queries for the tensor-core attention of multi-token steps
    qtc: CudaSlice<f32>,
    gconv: CudaSlice<f32>,
    gout: CudaSlice<f32>,
    act: CudaSlice<f32>,
    part: CudaSlice<f32>,
    counter: CudaSlice<i32>,
    logits: CudaSlice<f32>,
    /// control block: pos, commit, input tokens and predictions in one buffer so a host-driven
    /// step is a single upload + single download (each pageable copy costs ~10+ us on WDDM)
    ctl: CudaSlice<i32>,
    ctl_host: RefCell<cudarc::driver::PinnedHostSlice<i32>>,
    hist: CudaSlice<i32>,
    phase: CudaSlice<i32>,
    xq_g: CudaSlice<u8>,
    xd_g: CudaSlice<f32>,
    xs_g: CudaSlice<f32>,
    pub max_ctx: usize,
    pub vram_bytes: usize,
    prof: RefCell<Option<Vec<(&'static str, CudaEvent)>>>,
    desc_host: RefCell<Vec<Seg>>,
    desc_dev: CudaSlice<Seg>,
    dry: Cell<bool>,
    /// GEMM prefill allowed (INFERR_NO_GEMM clears it; pathcheck toggles it).
    gemm: Cell<bool>,
    /// prefill chunk tokens, fixed at load by plan_prefill
    np: Cell<usize>,
    /// K-quant prefill GEMMs dequantize in registers (w4.cu) instead of through the fp16 scratch;
    /// chosen by plan_prefill when VRAM is too tight for the scratch plus useful chunks
    w4: Cell<bool>,
    /// w4.cu for the prompt being prefilled: the plan's choice, or a short prompt (set per bulk call)
    w4_run: Cell<bool>,
    pf: RefCell<Option<prefill::Prefill>>,
    pfk: RefCell<Option<Rc<prefill::PrefillKern>>>,
}

/// Launch unless in the descriptor-registering dry pass; records a profiling mark.
macro_rules! launch {
    ($m:expr, $f:expr, $cfg:expr, $label:expr; $($a:expr),*) => {{
        if !$m.dry.get() {
            let mut b = $m.stream.launch_builder($f);
            $(b.arg($a);)*
            unsafe { b.launch($cfg).with_context(|| $label)? };
            $m.mark($label)?;
        }
        Ok::<(), anyhow::Error>(())
    }};
}

/// 1-D launch covering `n` threads in blocks of `block`.
fn lc1(n: usize, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n as u32).div_ceil(block), 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Launch with an explicit grid, 1-D blocks and no dynamic shared memory.
fn lc(grid: (u32, u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn ptr<T>(s: &CudaSlice<T>, st: &CudaStream) -> u64 {
    s.device_ptr(st).0
}

fn cache_dir() -> std::path::PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    base.join("inferr").join("ptx")
}

/// Writes a compiled PTX to the cache and keeps only the newest 48 entries (each kernel source
/// edit or model shape adds one, ~2-4 MB).
fn cache_store(path: &std::path::Path, ptx: &str) {
    let _ = std::fs::create_dir_all(cache_dir());
    let _ = std::fs::write(path, ptx);
    if let Ok(rd) = std::fs::read_dir(cache_dir()) {
        let mut files: Vec<(std::time::SystemTime, std::path::PathBuf)> = rd
            .flatten()
            .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
            .collect();
        files.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, p) in files.into_iter().skip(48) {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn hash(s: &str) -> u64 {
    // FNV-1a: stable across runs, unlike DefaultHasher's seed guarantees
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

// declared after launch! so the macro is in scope in every child
mod bench;
mod kernels;
mod load;
mod prefill;
mod state;
mod step;
mod weights;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_slice_offsets_every_plane() {
        let m = Mat {
            q: 1000,
            sc: 2000,
            d: 3000,
            dtype: DT_Q6K,
            rows: 10,
            k: 512,
        };
        let s = m.rows_slice(3, 4);
        assert_eq!((s.rows, s.k), (4, 512));
        // 2 superblocks per row: 192 q bytes, 16 scale bytes, one f16 d each
        assert_eq!(
            (s.q, s.sc, s.d),
            (1000 + 3 * 2 * 192, 2000 + 3 * 2 * 16, 3000 + 3 * 2 * 2)
        );
        let q4 = Mat { dtype: DT_Q4K, ..m }.rows_slice(2, 1);
        assert_eq!(q4.q, 1000 + 2 * 2 * 144);
        let f16 = Mat { dtype: DT_F16, ..m }.rows_slice(5, 1);
        assert_eq!(f16.q, 1000 + 5 * 512 * 2);
    }
}
