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

const SRC: &str = include_str!("../kernels/decode.cu");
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
/// VRAM kept free beside GEMM prefill buffers: cuBLAS handle, workspace and lazily loaded kernels.
const GEMM_RESERVE: usize = 160 << 20;
/// Largest tokens-per-step: bounded by matvec shared memory at K = n_ff.
pub const NT_MAX: usize = 16;
/// Steps with at least this many tokens use the int8 tensor-core path.
fn mma_min() -> usize {
    std::env::var("INFERR_MMA_MIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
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

const OP_EMBED: i32 = 1;
const OP_MATVEC: i32 = 2;
const OP_CONV: i32 = 3;
const OP_ATTN: i32 = 4;
const OP_GCONV: i32 = 5;
const OP_GREC: i32 = 6;
const OP_GNORM: i32 = 7;
const OP_ARGMAX: i32 = 8;

/// One megakernel instruction; mirrors `struct Op` in decode.cu (param struct copied into blob).
#[repr(C)]
#[derive(Clone, Copy)]
struct Op {
    ty: i32,
    k: i32,
    nseg: i32,
    gateup: i32,
    segs: u64,
    nvb: i32,
    pad: i32,
    blob: [u64; 30],
}
unsafe impl DeviceRepr for Op {}

fn blob<T: Copy>(v: &T) -> [u64; 30] {
    assert!(std::mem::size_of::<T>() <= 240);
    let mut b = [0u64; 30];
    unsafe {
        std::ptr::copy_nonoverlapping(
            v as *const T as *const u8,
            b.as_mut_ptr() as *mut u8,
            std::mem::size_of::<T>(),
        )
    };
    b
}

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
    mk: Option<(CudaFunction, u32)>,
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
    pf: RefCell<Option<prefill_host::Prefill>>,
    /// megakernel program recorder (Some while building) and per-graph op buffers
    rec: RefCell<Option<Vec<Op>>>,
    mk_bufs: RefCell<Vec<CudaSlice<u8>>>,
    bar: CudaSlice<u32>,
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

impl CudaModel {
    pub fn load(g: &Gguf, max_ctx: usize) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        // Decision (code): keep CUDA lazy module loading. EAGER made first launches fast but loads every
        // cuBLAS kernel into VRAM (~+200 MB); callers warm up instead (Engine::warm_up, gen).
        let ctx = CudaContext::new(0)?;
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let nsm =
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let (maj, min) = ctx.compute_capability()?;
        let arch: &'static str = Box::leak(format!("sm_{maj}{min}").into_boxed_str());

        let mut vram = 0usize;
        let up_mat = |ti: &TensorInfo, vram: &mut usize| -> Result<DMat> {
            let data = g.data(ti);
            let (k, rows) = (ti.dims[0], ti.dims.get(1).copied().unwrap_or(1));
            let mut up = |b: &[u8]| -> Result<CudaSlice<u8>> {
                *vram += b.len();
                Ok(stream.clone_htod(b)?)
            };
            let base = Mat {
                rows: rows as i32,
                k: k as i32,
                ..Default::default()
            };
            Ok(match ti.dtype {
                DType::Q4K | DType::Q5K => {
                    let b = up(data)?;
                    let dtype = if ti.dtype == DType::Q4K {
                        DT_Q4K
                    } else {
                        DT_Q5K
                    };
                    DMat {
                        mat: Mat {
                            q: ptr(&b, &stream),
                            dtype,
                            ..base
                        },
                        _bufs: vec![b],
                    }
                }
                DType::Q6K => {
                    let n = data.len() / 210;
                    let (mut q, mut sc, mut d) = (
                        Vec::with_capacity(n * 192),
                        Vec::with_capacity(n * 16),
                        Vec::with_capacity(n * 2),
                    );
                    for blk in data.chunks_exact(210) {
                        q.extend_from_slice(&blk[..192]);
                        sc.extend_from_slice(&blk[192..208]);
                        d.extend_from_slice(&blk[208..210]);
                    }
                    let (bq, bs, bd) = (up(&q)?, up(&sc)?, up(&d)?);
                    let mat = Mat {
                        q: ptr(&bq, &stream),
                        sc: ptr(&bs, &stream),
                        d: ptr(&bd, &stream),
                        dtype: DT_Q6K,
                        ..base
                    };
                    DMat {
                        mat,
                        _bufs: vec![bq, bs, bd],
                    }
                }
                _ => {
                    // f32 / bf16 matrices are stored as f16: half the bytes, and the matvec reads 16B vectors
                    let bytes: Vec<u8> = vec_f32(g, ti)
                        .iter()
                        .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                        .collect();
                    let b = up(&bytes)?;
                    DMat {
                        mat: Mat {
                            q: ptr(&b, &stream),
                            dtype: DT_F16,
                            ..base
                        },
                        _bufs: vec![b],
                    }
                }
            })
        };
        let up_f32 = |ti: &TensorInfo, vram: &mut usize| -> Result<CudaSlice<f32>> {
            let v = vec_f32(g, ti);
            *vram += v.len() * 4;
            Ok(stream.clone_htod(&v)?)
        };
        let e = cfg.n_embd;
        let mut layers = Vec::new();
        for il in 0..cfg.n_layer {
            let w = |n: &str| t(g, il, n);
            let mixer = match cfg.kinds[il] {
                LayerKind::Gdn => {
                    let (cd, sd) = (cfg.gdn_conv_dim(), cfg.gdn_state);
                    let st = cfg.gdn_vheads * sd * sd;
                    vram += (CONV_SLOTS as usize * cd + st) * 4;
                    Mixer::Gdn {
                        wqkv: up_mat(w("attn_qkv")?, &mut vram)?,
                        wz: up_mat(w("attn_gate")?, &mut vram)?,
                        walpha: up_mat(w("ssm_alpha")?, &mut vram)?,
                        wbeta: up_mat(w("ssm_beta")?, &mut vram)?,
                        wout: up_mat(w("ssm_out")?, &mut vram)?,
                        conv_w: up_f32(w("ssm_conv1d")?, &mut vram)?,
                        ring: stream.alloc_zeros::<f32>(CONV_SLOTS as usize * cd)?,
                        dt: up_f32(t_raw(g, il, "ssm_dt.bias")?, &mut vram)?,
                        ssm_a: up_f32(t_raw(g, il, "ssm_a")?, &mut vram)?,
                        norm: up_f32(w("ssm_norm")?, &mut vram)?,
                        state: stream.alloc_zeros::<f32>(st)?,
                        log_k: stream.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_kheads * sd)?,
                        log_d: stream.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_vheads * sd)?,
                        log_g: stream.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_vheads)?,
                    }
                }
                LayerKind::Conv => {
                    vram += CONV_SLOTS as usize * e * 4;
                    Mixer::Conv {
                        in_proj: up_mat(w("shortconv.in_proj")?, &mut vram)?,
                        out_proj: up_mat(w("shortconv.out_proj")?, &mut vram)?,
                        w: up_f32(w("shortconv.conv")?, &mut vram)?,
                        ring: stream.alloc_zeros::<f32>(CONV_SLOTS as usize * e)?,
                    }
                }
                LayerKind::Attn { swa } => {
                    // sliding-window layers keep a ring of window + slack slots, not the full context
                    let cap = if swa {
                        (cfg.n_swa + 64).min(max_ctx)
                    } else {
                        KV_INIT.min(max_ctx)
                    };
                    let (hd, _) = cfg.attn_dims(swa);
                    let kvd = cfg.n_head_kv * hd;
                    let n = kvd * cap;
                    let src = cfg.kv_src(il);
                    let own = src == il;
                    Mixer::Attn {
                        wq: up_mat(w("attn_q")?, &mut vram)?,
                        wk: if own {
                            Some(up_mat(w("attn_k")?, &mut vram)?)
                        } else {
                            None
                        },
                        wv: if own {
                            Some(up_mat(w("attn_v")?, &mut vram)?)
                        } else {
                            None
                        },
                        wg: match w("attn_gate") {
                            Ok(t) if !cfg.gate_in_q => Some(up_mat(t, &mut vram)?),
                            _ => None,
                        },
                        wo: up_mat(w("attn_output")?, &mut vram)?,
                        qn: up_f32(w("attn_q_norm")?, &mut vram)?,
                        kn: if own {
                            Some(up_f32(w("attn_k_norm")?, &mut vram)?)
                        } else {
                            None
                        },
                        kv: if own {
                            Some(RefCell::new(Kv {
                                kc: stream.alloc_zeros::<u16>(n)?,
                                vc: stream.alloc_zeros::<u16>(n)?,
                                cap: cap as i32,
                                kvd,
                            }))
                        } else {
                            None
                        },
                        src,
                        swa,
                    }
                }
            };
            layers.push(Layer {
                attn_norm: up_f32(w("attn_norm")?, &mut vram)?,
                post_attn_norm: up_f32(w("post_attention_norm")?, &mut vram)?,
                ffn_norm: if cfg.sandwich {
                    Some(up_f32(w("ffn_norm")?, &mut vram)?)
                } else {
                    None
                },
                post_ffn_norm: if cfg.sandwich {
                    Some(up_f32(w("post_ffw_norm")?, &mut vram)?)
                } else {
                    None
                },
                gate: up_mat(w("ffn_gate")?, &mut vram)?,
                up: up_mat(w("ffn_up")?, &mut vram)?,
                down: up_mat(w("ffn_down")?, &mut vram)?,
                mixer,
                ple: if cfg.n_pl > 0 {
                    Some((
                        up_mat(w("inp_gate")?, &mut vram)?,
                        up_mat(w("proj")?, &mut vram)?,
                        up_f32(w("post_norm")?, &mut vram)?,
                    ))
                } else {
                    None
                },
                out_scale: w("layer_output_scale")
                    .map(|t| vec_f32(g, t)[0])
                    .unwrap_or(0.0),
            });
        }
        let emb = up_mat(g.tensor("token_embd.weight")?, &mut vram)?;
        let out_norm = up_f32(g.tensor("output_norm.weight")?, &mut vram)?;
        let head = match g.tensor("output.weight") {
            Ok(ti) => Some(up_mat(ti, &mut vram)?),
            Err(_) => None,
        };
        let hd = cfg.head_dim;
        let factors = g.tensor("rope_freqs.weight").ok().map(|t| vec_f32(g, t));
        let inv = |base: f32, nr: usize, fac: Option<&[f32]>| -> Vec<f32> {
            (0..nr / 2)
                .map(|i| base.powf(-2.0 * i as f32 / nr as f32) / fac.map_or(1.0, |f| f[i]))
                .collect()
        };
        let (_, nr_swa) = cfg.attn_dims(true);
        // Gemma 4 per-layer embedding table stays in the file mapping; rows are uploaded per step
        let npl = cfg.n_pl;
        let (pl_proj, pl_norm, ple_map) = if npl > 0 {
            let tab = g.tensor("per_layer_token_embd.weight")?;
            let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&g.path)?)? };
            let rb = tab.dtype.row_bytes(npl * cfg.n_layer);
            (
                Some(up_mat(g.tensor("per_layer_model_proj.weight")?, &mut vram)?),
                Some(up_f32(g.tensor("per_layer_proj_norm.weight")?, &mut vram)?),
                Some((map, g.data_start + tab.offset, rb)),
            )
        } else {
            (None, None, None)
        };
        let ple_rb = ple_map.as_ref().map_or(0, |m| m.2);
        let nt = NT_MAX;
        let attn_w = if cfg.gate_in_q {
            2 * cfg.q_dim() + 2 * cfg.kv_dim()
        } else {
            cfg.q_dim() + 2 * cfg.kv_dim() + cfg.n_head
        };
        let gdn_w = cfg.gdn_conv_dim() + cfg.gdn_v_dim() + 2 * cfg.gdn_vheads;
        let proj_w = attn_w.max(3 * e).max(gdn_w);
        let kmax = cfg.n_ff.max(e).max(cfg.q_dim()).max(cfg.gdn_v_dim());
        let z = |n: usize| stream.alloc_zeros::<f32>(n);
        let m = CudaModel {
            inv_freq_full: stream.clone_htod(&inv(cfg.rope_base, cfg.n_rot, factors.as_deref()))?,
            inv_freq_swa: stream.clone_htod(&inv(cfg.rope_base_swa, nr_swa, None))?,
            pl_proj,
            pl_norm,
            ple_raw: stream.alloc_zeros::<u8>((nt * ple_rb).max(1))?,
            ple_map,
            inp_pl: z((nt * cfg.n_layer * npl).max(1))?,
            pl_projbuf: z((nt * cfg.n_layer * npl).max(1))?,
            pebuf: z((nt * npl).max(1))?,
            pe2buf: z(nt * e)?,
            x: [z(nt * e)?, z(nt * e)?],
            fbuf: z(nt * e)?,
            obuf: z(nt * e)?,
            proj: z(nt * proj_w)?,
            ybuf: z(nt * cfg.q_dim().max(e).max(cfg.gdn_v_dim()))?,
            gconv: z(nt * cfg.gdn_conv_dim().max(1))?,
            gout: z(nt * cfg.gdn_v_dim().max(1))?,
            act: z(nt * cfg.n_ff)?,
            part: z(nt * cfg.n_head * NSPLIT as usize * (hd + 2))?,
            counter: stream.alloc_zeros::<i32>(nt * cfg.n_head_kv.max(1))?,
            logits: z(nt * cfg.n_vocab)?,
            ctl: stream.alloc_zeros::<i32>(CTL_LEN)?,
            ctl_host: RefCell::new(unsafe { ctx.alloc_pinned::<i32>(CTL_LEN)? }),
            hist: stream.alloc_zeros::<i32>(max_ctx + 8)?,
            phase: stream.alloc_zeros::<i32>(1)?,
            xq_g: stream.alloc_zeros::<u8>(nt.div_ceil(8) * 8 * kmax)?,
            xd_g: z(nt * kmax / 32)?,
            xs_g: z(nt * kmax / 32)?,
            desc_dev: stream.alloc_zeros::<Seg>(4 * 1024)?,
            kernels: RefCell::new(HashMap::new()),
            graphs: RefCell::new(HashMap::new()),
            layers,
            emb,
            head,
            out_norm,
            max_ctx,
            nsm,
            arch,
            vram_bytes: vram,
            prof: RefCell::new(None),
            desc_host: RefCell::new(vec![]),
            dry: Cell::new(false),
            pf: RefCell::new(None),
            rec: RefCell::new(None),
            mk_bufs: RefCell::new(vec![]),
            bar: stream.alloc_zeros::<u32>(2)?,
            cfg,
            ctx,
            stream,
        };
        m.stream.synchronize()?;
        m.kernels(1)?;
        Ok(m)
    }

    fn kernels(&self, nt: usize) -> Result<Rc<Kernels>> {
        if let Some(k) = self.kernels.borrow().get(&nt) {
            return Ok(k.clone());
        }
        let c = &self.cfg;
        let mut ks = self.cfg_ks();
        ks.sort();
        ks.dedup();
        let mv_list: String = ks.iter().map(|k| format!("MV({k}) ")).collect();
        let mmv_list: String = ks.iter().map(|k| format!("MMV({k}) ")).collect();
        let mvc_list: String = ks.iter().map(|k| format!("MVC({k}) ")).collect();
        let mvp_list: String = ks.iter().map(|k| format!("MVP({k}) ")).collect();
        let extra = std::env::var("INFERR_DEFS")
            .unwrap_or_default()
            .replace(';', "\n");
        let src = format!(
            "{extra}\n#define NT {nt}\n#define HD {}\n#define NROT {}\n#define GQA {}\n#define MV_LIST {mv_list}\n#define MMV_LIST {mmv_list}\n#define MVC_LIST {mvc_list}\n#define MVP_LIST {mvp_list}\n{SRC}",
            c.head_dim,
            c.n_rot,
            c.n_head / c.n_head_kv.max(1)
        );
        let (hd2, nr2) = c.attn_dims(true);
        let src = if hd2 != c.head_dim {
            format!(
                "#define HD2 {hd2}
#define NROT2 {nr2}
{src}"
            )
        } else {
            src
        };
        let key = hash(&format!("{}{src}", self.arch));
        let path = cache_dir().join(format!("{key:016x}.ptx"));
        let ptx = match std::fs::read_to_string(&path) {
            Ok(s) => cudarc::nvrtc::Ptx::from_src(s),
            Err(_) => {
                let opts = CompileOptions {
                    arch: Some(self.arch),
                    use_fast_math: Some(false),
                    ..Default::default()
                };
                let ptx = compile_ptx_with_opts(src, opts).context("nvrtc compile")?;
                cache_store(&path, &ptx.to_src());
                ptx
            }
        };
        let module = self.ctx.load_module(ptx)?;
        let mut matvec = HashMap::new();
        let mut matvecv = HashMap::new();
        let mut occ = HashMap::new();
        let mut prep = HashMap::new();
        let mut mmv = HashMap::new();
        let verbose = std::env::var("VERBOSE").is_ok();
        for &k in &ks {
            let smem = Self::mv_smem(nt, k);
            if smem <= 96 * 1024 {
                let f = module.load_function(&format!("matvec_{k}"))?;
                f.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                )?;
                let o = f
                    .occupancy_max_active_blocks_per_multiprocessor(256, smem, None)?
                    .max(1);
                if verbose {
                    eprintln!(
                        "nt={nt} matvec K={k} regs {} smem {smem} blocks/SM {o}",
                        f.num_regs()?
                    );
                }
                occ.insert(k, o);
                matvec.insert(k, f);
                if c.n_pl > 0 {
                    for v in ['x', 'g', 's'] {
                        let fx = module.load_function(&format!("matvec{v}_{k}"))?;
                        fx.set_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
                        let ox = fx
                            .occupancy_max_active_blocks_per_multiprocessor(256, smem, None)?
                            .max(1);
                        if verbose {
                            eprintln!(
                                "nt={nt} matvec{v} K={k} regs {} blocks/SM {ox}",
                                fx.num_regs()?
                            );
                        }
                        matvecv.insert((v, k), (fx, ox));
                    }
                }
            }
            if nt >= 8 {
                let f = module.load_function(&format!("mmv_{k}"))?;
                let dsm = Self::mmv_smem(nt, k);
                f.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    dsm as i32,
                )?;
                let o = f
                    .occupancy_max_active_blocks_per_multiprocessor(256, dsm, None)?
                    .max(1);
                if verbose {
                    eprintln!("nt={nt} mmv K={k} regs {} blocks/SM {o}", f.num_regs()?);
                }
                mmv.insert(k, (f, o));
                prep.insert(k, module.load_function(&format!("prep_{k}"))?);
            }
        }
        let k = Rc::new(Kernels {
            nt,
            matvec,
            matvecv,
            occ,
            prep,
            mmv,
            conv: module.load_function("shortconv")?,
            attn: {
                let f = module.load_function("attn")?;
                f.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    Self::attn_smem(c, nt, c.head_dim) as i32,
                )?;
                f
            },
            attn2: if c.attn_dims(true).0 != c.head_dim {
                let f = module.load_function("attn2")?;
                f.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    Self::attn_smem(c, nt, c.attn_dims(true).0) as i32,
                )?;
                Some(f)
            } else {
                None
            },
            ple: if c.n_pl > 0 {
                Some(module.load_function("ple_build")?)
            } else {
                None
            },
            gdn_conv: module.load_function("gdn_conv")?,
            gdn_rec: module.load_function("gdn_rec")?,
            gdn_norm: module.load_function("gdn_norm")?,
            embed: module.load_function("embed")?,
            argmax: module.load_function("argmax_k")?,
            mk: if nt == 1 {
                let f = module.load_function("mk")?;
                let smem = ks.iter().map(|&k| Self::mv_smem(1, k)).max().unwrap_or(0);
                f.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                )?;
                let occ = f
                    .occupancy_max_active_blocks_per_multiprocessor(256, smem, None)?
                    .max(1);
                if verbose {
                    eprintln!("mk regs {} smem {smem} blocks/SM {occ}", f.num_regs()?);
                }
                Some((f, occ))
            } else {
                None
            },
            rd: module.load_function("rd_bench")?,
            _module: module,
        });
        self.kernels.borrow_mut().insert(nt, k.clone());
        Ok(k)
    }

    fn cfg_ks(&self) -> Vec<usize> {
        let c = &self.cfg;
        let mut ks = vec![c.n_embd, c.n_ff, c.q_dim(), c.n_head * c.attn_dims(true).0];
        if c.gdn_vheads > 0 {
            ks.push(c.gdn_v_dim());
        }
        if c.n_pl > 0 {
            ks.push(c.n_pl);
        }
        ks.sort();
        ks.dedup();
        ks
    }

    /// Dynamic smem of attn_body<hd> (mirrors ATTN_SMEM in decode.cu).
    fn attn_smem(c: &Config, nt: usize, hd: usize) -> usize {
        let gqa = c.n_head / c.n_head_kv.max(1);
        gqa * hd * 4 + 2 * nt * hd * 2 + 2 * 4 * gqa * 4 + 4 * gqa * hd * 4
    }

    fn mmv_smem(nt: usize, k: usize) -> usize {
        2 * nt.div_ceil(8) * 8 * (k / 32) * 4
    }

    fn mv_smem(nt: usize, k: usize) -> usize {
        nt * k + 2 * nt * (k / 32) * 4
    }

    fn ctl_p(&self, off: usize) -> u64 {
        self.p(&self.ctl) + (off * 4) as u64
    }

    /// One upload of (pos, commit, tokens) for a host-driven step.
    pub fn set_step(&self, pos: usize, commit: Option<usize>, toks: &[u32]) -> Result<()> {
        self.upload_ple(toks)?;
        let mut h = self.ctl_host.borrow_mut();
        let hs = h.as_mut_slice()?;
        hs[CTL_POS] = pos as i32;
        let n = match commit {
            Some(c) => {
                hs[CTL_COMMIT] = c as i32;
                CTL_TOK + toks.len()
            }
            None => CTL_TOK + toks.len(),
        };
        for (i, &t) in toks.iter().enumerate() {
            hs[CTL_TOK + i] = t as i32;
        }
        if commit.is_none() {
            // keep the device commit value: upload pos alone, then the tokens
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    self.ctl_p(0),
                    &hs[..1],
                    self.stream.cu_stream(),
                )?;
                cudarc::driver::result::memcpy_htod_async(
                    self.ctl_p(CTL_TOK),
                    &hs[CTL_TOK..n],
                    self.stream.cu_stream(),
                )?;
            }
        } else {
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    self.ctl_p(0),
                    &hs[..n],
                    self.stream.cu_stream(),
                )?
            };
        }
        Ok(())
    }

    /// KV cache owned by attention layer `il` (the source of KV-shared layers).
    fn kv_of(&self, il: usize) -> Result<std::cell::Ref<'_, Kv>> {
        match &self.layers[il].mixer {
            Mixer::Attn { kv: Some(k), .. } => Ok(k.borrow()),
            _ => bail!("layer {il} owns no KV cache"),
        }
    }

    fn p<T>(&self, s: &CudaSlice<T>) -> u64 {
        ptr(s, &self.stream)
    }

    fn seg(&self, m: &DMat, out: u64, stride: usize) -> Seg {
        Seg {
            m: m.mat,
            out,
            out_stride: stride as i32,
        }
    }

    fn mark(&self, label: &'static str) -> Result<()> {
        if let Some(v) = self.prof.borrow_mut().as_mut() {
            let ev = self
                .ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            ev.record(&self.stream)?;
            v.push((label, ev));
        }
        Ok(())
    }

    /// Slot of `segs` in the device descriptor table; new entries are uploaded in stream order.
    fn desc_slot(&self, segs: &[Seg]) -> Result<usize> {
        let mut key = [Seg::default(); 4];
        key[..segs.len()].copy_from_slice(segs);
        let mut d = self.desc_host.borrow_mut();
        if let Some(i) = d.chunks(4).position(|c| c == key) {
            return Ok(i * 4);
        }
        let i = d.len();
        if i + 4 > self.desc_dev.len() {
            bail!("descriptor table full");
        }
        d.extend_from_slice(&key);
        if !self.dry.get() {
            let host = d.clone();
            drop(d);
            self.upload_desc(&host)?;
        }
        Ok(i)
    }

    fn upload_desc(&self, host: &[Seg]) -> Result<()> {
        // pageable source: the driver stages it before returning, and we sync anyway
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.p(&self.desc_dev),
                host,
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(())
    }

    /// Launches `f` with one param struct, or records it as a megakernel op while building a program.
    fn op<T: DeviceRepr + Copy>(
        &self,
        f: &CudaFunction,
        cfg: LaunchConfig,
        label: &'static str,
        ty: i32,
        nvb: i32,
        p: T,
    ) -> Result<()> {
        if let Some(r) = self.rec.borrow_mut().as_mut() {
            r.push(Op {
                ty,
                k: 0,
                nseg: 0,
                gateup: 0,
                segs: 0,
                nvb,
                pad: 0,
                blob: blob(&p),
            });
            return Ok(());
        }
        launch!(self, f, cfg, label; &p)
    }

    fn matvec(
        &self,
        kn: &Kernels,
        pro: Pro,
        segs: &[Seg],
        k: usize,
        gateup: bool,
        label: &'static str,
    ) -> Result<()> {
        let rows: i32 = if gateup {
            segs[0].m.rows
        } else {
            segs.iter().map(|s| s.m.rows).sum()
        };
        let f16 = segs.iter().any(|s| s.m.dtype == DT_F16);
        if kn.nt >= mma_min() && kn.mmv.contains_key(&k) && !(f16 && kn.matvec.contains_key(&k)) {
            let (xq, xd, xs) = (self.p(&self.xq_g), self.p(&self.xd_g), self.p(&self.xs_g));
            let cfg = LaunchConfig {
                grid_dim: (kn.nt as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            launch!(self, &kn.prep[&k], cfg, "prep"; &pro, &xq, &xd, &xs)?;
            let (f, occ) = &kn.mmv[&k];
            let grid = (rows as u32 / 16).min(self.nsm * occ);
            let slot = self.desc_slot(segs)?;
            let sp = self.p(&self.desc_dev) + (slot * std::mem::size_of::<Seg>()) as u64;
            let (nseg, gu) = (
                segs.len() as i32,
                if gateup {
                    if self.cfg.gelu { 2 } else { 1 }
                } else {
                    0
                },
            );
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: Self::mmv_smem(kn.nt, k) as u32,
            };
            return launch!(self, f, cfg, label; &xq, &xd, &xs, &sp, &nseg, &gu);
        }
        let smem = Self::mv_smem(kn.nt, k) as u32;
        let full = f16 || pro.mul != 0 || (pro.mode == 1 && pro.nw == 0);
        let gelu = gateup && self.cfg.gelu;
        let scale = pro.scale != 0.0;
        let variant = if full || (gelu && scale) {
            Some('x')
        } else if gelu {
            Some('g')
        } else if scale {
            Some('s')
        } else {
            None
        };
        let (f, occ) = if let Some(v) = variant {
            let (f, o) = kn
                .matvecv
                .get(&(v, k))
                .with_context(|| format!("no matvec{v} for K={k}"))?;
            (f, *o)
        } else {
            (
                kn.matvec
                    .get(&k)
                    .with_context(|| format!("no matvec for K={k}"))?,
                kn.occ[&k],
            )
        };
        let grid = (rows as u32).div_ceil(8).min(self.nsm * occ);
        let slot = self.desc_slot(segs)?;
        let sp = self.p(&self.desc_dev) + (slot * std::mem::size_of::<Seg>()) as u64;
        let (nseg, gu) = (
            segs.len() as i32,
            if gateup {
                if self.cfg.gelu { 2 } else { 1 }
            } else {
                0
            },
        );
        if let Some(r) = self.rec.borrow_mut().as_mut() {
            r.push(Op {
                ty: OP_MATVEC,
                k: k as i32,
                nseg,
                gateup: gu,
                segs: sp,
                nvb: 0,
                pad: 0,
                blob: blob(&pro),
            });
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        launch!(self, f, cfg, label; &pro, &sp, &nseg, &gu)
    }

    /// Enqueue one forward step over `kind.nt` tokens starting at device `pos`.
    pub fn enqueue_step(&self, kind: StepKind) -> Result<()> {
        let kn = self.kernels(kind.nt)?;
        let nt = kind.nt;
        let c = &self.cfg;
        let e = c.n_embd;
        let eps = c.eps;
        let mut cur = 0usize;
        {
            let (tok, x) = (self.ctl_p(CTL_TOK), self.p(&self.x[cur]));
            let cfg = LaunchConfig {
                grid_dim: (nt as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            self.op(
                &kn.embed,
                cfg,
                "embed",
                OP_EMBED,
                0,
                EmbedP {
                    m: self.emb.mat,
                    tok,
                    x,
                    scale: c.embed_scale,
                },
            )?;
        }
        let npl = c.n_pl;
        if let (Some(plp), Some(pln), Some(fk)) = (&self.pl_proj, &self.pl_norm, kn.ple.as_ref()) {
            // Gemma 4 per-layer inputs: projection of the scaled embedding + the uploaded table rows
            let pro = Pro {
                mode: 0,
                input: self.p(&self.x[cur]),
                ..Default::default()
            };
            self.matvec(
                &kn,
                pro,
                &[self.seg(plp, self.p(&self.pl_projbuf), c.n_layer * npl)],
                e,
                false,
                "ple_proj",
            )?;
            let pp = PleP {
                proj: self.p(&self.pl_projbuf),
                raw: self.p(&self.ple_raw),
                pnw: self.p(pln),
                out: self.p(&self.inp_pl),
                n_layer: c.n_layer as i32,
                npl: npl as i32,
                eps_e: eps * e as f32,
            };
            let cfg = LaunchConfig {
                grid_dim: (c.n_layer as u32, nt as u32, 1),
                block_dim: (npl as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            launch!(self, fk, cfg, "ple_build"; &pp)?;
        }
        let proj = self.p(&self.proj);
        let pos = self.ctl_p(CTL_POS);
        let opt = |o: &Option<CudaSlice<f32>>| o.as_ref().map_or(0, |v| self.p(v));
        // residual update still pending from the previous layer: (branch output, its post-norm, scale)
        let pending = |il: usize| -> (u64, u64, f32) {
            if il == 0 {
                return (0, 0, 0.0);
            }
            let pl = &self.layers[il - 1];
            match &pl.ple {
                Some((_, _, post)) => (self.p(&self.pe2buf), self.p(post), pl.out_scale),
                None => (self.p(&self.fbuf), opt(&pl.post_ffn_norm), 0.0),
            }
        };
        for (il, l) in self.layers.iter().enumerate() {
            let (pf, ppw, psc) = pending(il);
            let pro = Pro {
                mode: 1,
                xres: self.p(&self.x[cur]),
                f: pf,
                pw: ppw,
                nw: self.p(&l.attn_norm),
                xout: self.p(&self.x[cur ^ 1]),
                eps,
                scale: psc,
                ..Default::default()
            };
            cur ^= 1;
            match &l.mixer {
                Mixer::Conv {
                    in_proj,
                    out_proj,
                    w,
                    ring,
                } => {
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(in_proj, proj, 3 * e)],
                        e,
                        false,
                        "in_proj",
                    )?;
                    let (cw, rg, y) = (self.p(w), self.p(ring), self.p(&self.ybuf));
                    let (ei, li, slots) = (e as i32, c.conv_l as i32, CONV_SLOTS);
                    let cfg = LaunchConfig {
                        grid_dim: ((e as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let cp = ConvP {
                        bcx: proj,
                        w: cw,
                        ring: rg,
                        y,
                        pos,
                        e: ei,
                        l: li,
                        slots,
                    };
                    self.op(&kn.conv, cfg, "conv", OP_CONV, 0, cp)?;
                    let pro = Pro {
                        mode: 0,
                        input: y,
                        ..Default::default()
                    };
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(out_proj, self.p(&self.obuf), e)],
                        e,
                        false,
                        "out_proj",
                    )?;
                }
                Mixer::Gdn {
                    wqkv,
                    wz,
                    walpha,
                    wbeta,
                    wout,
                    conv_w,
                    ring,
                    dt,
                    ssm_a,
                    norm,
                    state,
                    log_k,
                    log_d,
                    log_g,
                } => {
                    let (cd, vd, nv) = (c.gdn_conv_dim(), c.gdn_v_dim(), c.gdn_vheads);
                    let stride = cd + vd + 2 * nv;
                    let segs = [
                        self.seg(wqkv, proj, stride),
                        self.seg(wz, proj + (cd * 4) as u64, stride),
                        self.seg(walpha, proj + ((cd + vd) * 4) as u64, stride),
                        self.seg(wbeta, proj + ((cd + vd + nv) * 4) as u64, stride),
                    ];
                    self.matvec(&kn, pro, &segs, e, false, "gdn_proj")?;
                    let (cw, rg, gc) = (self.p(conv_w), self.p(ring), self.p(&self.gconv));
                    let (st_i, cd_i, l_i, slots) =
                        (stride as i32, cd as i32, c.gdn_conv as i32, CONV_SLOTS);
                    let cfg = LaunchConfig {
                        grid_dim: ((cd as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let gcp = GConvP {
                        proj,
                        stride: st_i,
                        w: cw,
                        ring: rg,
                        y: gc,
                        pos,
                        c: cd_i,
                        l: l_i,
                        slots,
                    };
                    self.op(&kn.gdn_conv, cfg, "gdn_conv", OP_GCONV, 0, gcp)?;
                    let gp = GdnP {
                        conv: gc,
                        proj,
                        stride: stride as i32,
                        a_off: (cd + vd) as i32,
                        b_off: (cd + vd + nv) as i32,
                        dt: self.p(dt),
                        ssm_a: self.p(ssm_a),
                        state: self.p(state),
                        out: self.p(&self.gout),
                        log_k: self.p(log_k),
                        log_d: self.p(log_d),
                        log_g: self.p(log_g),
                        commit: self.ctl_p(CTL_COMMIT),
                        phase: self.p(&self.phase),
                        nk: c.gdn_kheads as i32,
                        nv: nv as i32,
                        eps,
                        ntmax: NT_MAX as i32,
                    };
                    let cfg = LaunchConfig {
                        grid_dim: (nv as u32, (c.gdn_state / 4) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // megakernel blocks have 8 warps = 8 columns, so 16 virtual blocks per head
                    self.op(
                        &kn.gdn_rec,
                        cfg,
                        "gdn_rec",
                        OP_GREC,
                        (nv * c.gdn_state / 8) as i32,
                        gp,
                    )?;
                    let (go, nw, y, z_off, nv_i) = (
                        self.p(&self.gout),
                        self.p(norm),
                        self.p(&self.ybuf),
                        cd as i32,
                        nv as i32,
                    );
                    let cfg = LaunchConfig {
                        grid_dim: (nv as u32, nt as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let gn = GNormP {
                        o: go,
                        proj,
                        stride: st_i,
                        z_off,
                        w: nw,
                        y,
                        nv: nv_i,
                        eps,
                    };
                    self.op(&kn.gdn_norm, cfg, "gdn_norm", OP_GNORM, nv as i32, gn)?;
                    let pro = Pro {
                        mode: 0,
                        input: y,
                        ..Default::default()
                    };
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(wout, self.p(&self.obuf), e)],
                        vd,
                        false,
                        "ssm_out",
                    )?;
                }
                Mixer::Attn {
                    wq,
                    wk,
                    wv,
                    wg,
                    wo,
                    qn,
                    kn: knorm,
                    src,
                    swa,
                    ..
                } => {
                    let skv = self.kv_of(*src)?;
                    let (kc, vc, cap) = (&skv.kc, &skv.vc, skv.cap);
                    let (hd, _) = c.attn_dims(*swa);
                    let (qd, kvd) = (c.n_head * hd, c.n_head_kv * hd);
                    let qw = if c.gate_in_q { 2 * qd } else { qd };
                    let own = wk.is_some();
                    let stride = qw
                        + if own { 2 * kvd } else { 0 }
                        + if wg.is_some() { c.n_head } else { 0 };
                    let mut segs = vec![self.seg(wq, proj, stride)];
                    if let (Some(wk), Some(wv)) = (wk, wv) {
                        segs.push(self.seg(wk, proj + (qw * 4) as u64, stride));
                        segs.push(self.seg(wv, proj + ((qw + kvd) * 4) as u64, stride));
                    }
                    if let Some(wg) = wg {
                        segs.push(self.seg(wg, proj + ((qw + 2 * kvd) * 4) as u64, stride));
                    }
                    self.matvec(&kn, pro, &segs, e, false, "qkvg")?;
                    let a = AttnP {
                        qkv: proj,
                        stride: stride as i32,
                        q_hs: if c.gate_in_q {
                            2 * hd as i32
                        } else {
                            hd as i32
                        },
                        k_off: qw as i32,
                        v_off: (qw + kvd) as i32,
                        gate_off: (qw + 2 * kvd) as i32,
                        gate_elem: if c.gate_in_q {
                            1
                        } else if wg.is_some() {
                            0
                        } else {
                            -1
                        },
                        qn: self.p(qn),
                        kn: knorm.as_ref().map_or(0, |k| self.p(k)),
                        inv_freq: if *swa {
                            self.p(&self.inv_freq_swa)
                        } else {
                            self.p(&self.inv_freq_full)
                        },
                        kc: self.p(kc),
                        vc: self.p(vc),
                        cap,
                        window: if *swa { c.n_swa as i32 } else { 0 },
                        pos,
                        eps,
                        part: self.p(&self.part),
                        counter: self.p(&self.counter),
                        out: self.p(&self.ybuf),
                        nsplit: NSPLIT,
                        nh: c.n_head as i32,
                        nkv: c.n_head_kv as i32,
                        scale: c.attn_scale,
                        v_norm: c.v_norm as i32,
                        kv_ro: (!own) as i32,
                    };
                    let f = if hd == c.head_dim {
                        &kn.attn
                    } else {
                        kn.attn2.as_ref().context("attn2 not compiled")?
                    };
                    let cfg = LaunchConfig {
                        grid_dim: (c.n_head_kv as u32, NSPLIT as u32, nt as u32),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: Self::attn_smem(c, nt, hd) as u32,
                    };
                    self.op(f, cfg, "attn", OP_ATTN, c.n_head_kv as i32 * NSPLIT, a)?;
                    let pro = Pro {
                        mode: 0,
                        input: self.p(&self.ybuf),
                        ..Default::default()
                    };
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(wo, self.p(&self.obuf), e)],
                        qd,
                        false,
                        "o_proj",
                    )?;
                }
            }
            let (pw, nw) = match &l.ffn_norm {
                Some(fnorm) => (self.p(&l.post_attn_norm), self.p(fnorm)),
                None => (0, self.p(&l.post_attn_norm)),
            };
            let pro = Pro {
                mode: 1,
                xres: self.p(&self.x[cur]),
                f: self.p(&self.obuf),
                pw,
                nw,
                xout: self.p(&self.x[cur ^ 1]),
                eps,
                ..Default::default()
            };
            cur ^= 1;
            let act = self.p(&self.act);
            self.matvec(
                &kn,
                pro,
                &[self.seg(&l.gate, act, c.n_ff), self.seg(&l.up, act, c.n_ff)],
                e,
                true,
                "gate_up",
            )?;
            let pro = Pro {
                mode: 0,
                input: act,
                ..Default::default()
            };
            self.matvec(
                &kn,
                pro,
                &[self.seg(&l.down, self.p(&self.fbuf), e)],
                c.n_ff,
                false,
                "down",
            )?;
            if let Some((pg, pj, _)) = &l.ple {
                // x2 = x1 + norm(ffn); pe = gelu(gate . x2) * inp_pl[il]; pe2 = proj . pe (residual next prologue)
                let pro = Pro {
                    mode: 1,
                    xres: self.p(&self.x[cur]),
                    f: self.p(&self.fbuf),
                    pw: opt(&l.post_ffn_norm),
                    nw: 0,
                    xout: self.p(&self.x[cur ^ 1]),
                    eps,
                    mul: self.p(&self.inp_pl) + (il * npl * 4) as u64,
                    mul_stride: (c.n_layer * npl) as i32,
                    ..Default::default()
                };
                cur ^= 1;
                self.matvec(
                    &kn,
                    pro,
                    &[self.seg(pg, self.p(&self.pebuf), npl)],
                    e,
                    false,
                    "ple_gate",
                )?;
                let pro = Pro {
                    mode: 0,
                    input: self.p(&self.pebuf),
                    ..Default::default()
                };
                self.matvec(
                    &kn,
                    pro,
                    &[self.seg(pj, self.p(&self.pe2buf), e)],
                    npl,
                    false,
                    "ple_out",
                )?;
            }
        }
        // head: all tokens for verification, else only the last one through the nt=1 kernels
        let last = self.layers.last().unwrap();
        let (hk, off, rows) = if kind.all_logits {
            (kn.clone(), 0, nt)
        } else {
            (self.kernels(1)?, nt - 1, 1)
        };
        let _ = last;
        let (pf, ppw, psc) = pending(self.layers.len());
        let pro = Pro {
            mode: 1,
            xres: self.p(&self.x[cur]) + (off * e * 4) as u64,
            f: pf + (off * e * 4) as u64,
            pw: ppw,
            nw: self.p(&self.out_norm),
            xout: 0,
            eps,
            scale: psc,
            ..Default::default()
        };
        let mut head = self.head.as_ref().unwrap_or(&self.emb).mat;
        head.rows = c.n_vocab as i32;
        let seg = Seg {
            m: head,
            out: self.p(&self.logits),
            out_stride: c.n_vocab as i32,
        };
        self.matvec(&hk, pro, &[seg], e, false, "head")?;
        let (lg, n, ot, tok, hist) = (
            self.p(&self.logits),
            c.n_vocab as i32,
            self.ctl_p(CTL_OUT),
            self.ctl_p(CTL_TOK),
            self.p(&self.hist),
        );
        let (rows_i, chain, adv) = (rows as i32, kind.chain as i32, nt as i32);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cm, ph) = (self.ctl_p(CTL_COMMIT), self.p(&self.phase));
        let ap = ArgP {
            logits: lg,
            n,
            out_tok: ot,
            tok,
            pos,
            hist,
            rows: rows_i,
            chain,
            advance: adv,
            commit: cm,
            phase: ph,
        };
        self.op(&kn.argmax, cfg, "argmax", OP_ARGMAX, 0, ap)
    }

    /// Captured graph for a step kind (built on first use).
    pub fn graph(&self, kind: StepKind) -> Result<Rc<CudaGraph>> {
        if let Some(g) = self.graphs.borrow().get(&kind) {
            return Ok(g.clone());
        }
        // dry pass registers every matvec descriptor so the graph contains no uploads
        self.dry.set(true);
        let r = self.enqueue_step(kind);
        self.dry.set(false);
        r?;
        let host = self.desc_host.borrow().clone();
        self.upload_desc(&host)?;
        let kn = self.kernels(kind.nt)?;
        let mk = kn
            .mk
            .as_ref()
            .filter(|_| std::env::var("INFERR_MK").is_ok_and(|v| v == "1"));
        let g = if let Some((f, occ)) = mk {
            // megakernel: record the step as an op list, run it with one persistent launch
            *self.rec.borrow_mut() = Some(vec![]);
            let r = self.enqueue_step(kind);
            let ops = self.rec.borrow_mut().take().unwrap_or_default();
            r?;
            let bytes: Vec<u8> = ops
                .iter()
                .flat_map(|o| {
                    unsafe {
                        std::slice::from_raw_parts(
                            o as *const Op as *const u8,
                            std::mem::size_of::<Op>(),
                        )
                    }
                    .to_vec()
                })
                .collect();
            let buf = self.stream.clone_htod(&bytes)?;
            let (opp, nops, bar) = (self.p(&buf), ops.len() as i32, self.p(&self.bar));
            self.mk_bufs.borrow_mut().push(buf);
            let smem = self
                .cfg_ks()
                .iter()
                .map(|&k| Self::mv_smem(1, k))
                .max()
                .unwrap_or(0) as u32;
            let cfg = LaunchConfig {
                grid_dim: (self.nsm * occ, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem,
            };
            self.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = launch!(self, f, cfg, "mk"; &opp, &nops, &bar);
            let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0))?;
            r?;
            g
        } else {
            self.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = self.enqueue_step(kind);
            let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0))?;
            r?;
            g
        };
        let g = Rc::new(g.context("empty graph")?);
        g.upload()?;
        self.graphs.borrow_mut().insert(kind, g.clone());
        Ok(g)
    }

    pub fn set_pos(&self, p: usize) -> Result<()> {
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.ctl_p(CTL_POS),
                &[p as i32],
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    /// Grows full-attention KV caches to hold `need` positions; captured graphs are dropped
    /// because they embed the old buffer addresses.
    pub fn ensure_ctx(&self, need: usize) -> Result<()> {
        if need > self.max_ctx {
            bail!("context {need} exceeds max {}", self.max_ctx);
        }
        let mut grew = false;
        for l in &self.layers {
            if let Mixer::Attn {
                kv: Some(kv),
                swa: false,
                ..
            } = &l.mixer
            {
                let mut kv = kv.borrow_mut();
                if (kv.cap as usize) >= need {
                    continue;
                }
                let cap = need
                    .next_power_of_two()
                    .max(2 * kv.cap as usize)
                    .min(self.max_ctx);
                let n = kv.kvd * cap;
                let (kc, vc) = (
                    self.stream.alloc_zeros::<u16>(n)?,
                    self.stream.alloc_zeros::<u16>(n)?,
                );
                let old = kv.cap as usize * kv.kvd * 2;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        self.p(&kc),
                        self.p(&kv.kc),
                        old,
                        self.stream.cu_stream(),
                    )?;
                    cudarc::driver::result::memcpy_dtod_async(
                        self.p(&vc),
                        self.p(&kv.vc),
                        old,
                        self.stream.cu_stream(),
                    )?;
                }
                self.stream.synchronize()?;
                let kvd = kv.kvd;
                *kv = Kv {
                    kc,
                    vc,
                    cap: cap as i32,
                    kvd,
                };
                grew = true;
            }
        }
        if grew {
            self.graphs.borrow_mut().clear();
        }
        Ok(())
    }

    /// Copies the sequence state for positions 0..len to host memory. Valid only when every token
    /// is committed (right after `prefill_bulk`); KV prefixes are contiguous thanks to the
    /// position-major layout, rings and GDN state are copied whole.
    pub fn snapshot(&self, tokens: &[u32]) -> Result<Snapshot> {
        let len = tokens.len();
        let mut bufs: Vec<Vec<u8>> = vec![];
        let mut grab = |ptr: u64, bytes: usize| -> Result<()> {
            let mut v = vec![0u8; bytes];
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(&mut v, ptr, self.stream.cu_stream())?
            };
            bufs.push(v);
            Ok(())
        };
        for l in &self.layers {
            match &l.mixer {
                Mixer::Attn {
                    kv: Some(kv), swa, ..
                } => {
                    let kv = kv.borrow();
                    let slots = if *swa { kv.cap as usize } else { len };
                    let bytes = slots * kv.kvd * 2;
                    grab(self.p(&kv.kc), bytes)?;
                    grab(self.p(&kv.vc), bytes)?;
                }
                Mixer::Attn { kv: None, .. } => {}
                Mixer::Conv { ring, .. } => grab(self.p(ring), ring.len() * 4)?,
                Mixer::Gdn { ring, state, .. } => {
                    grab(self.p(ring), ring.len() * 4)?;
                    grab(self.p(state), state.len() * 4)?;
                }
            }
        }
        self.stream.synchronize()?;
        Ok(Snapshot {
            tokens: tokens.to_vec(),
            bufs,
        })
    }

    /// Restores a snapshot; the next step continues at position `s.tokens.len()`.
    pub fn restore(&self, s: &Snapshot) -> Result<()> {
        self.ensure_ctx(s.tokens.len() + NT_MAX)?;
        let mut it = s.bufs.iter();
        let mut put = |ptr: u64| -> Result<()> {
            let v = it.next().context("snapshot layout mismatch")?;
            unsafe { cudarc::driver::result::memcpy_htod_async(ptr, v, self.stream.cu_stream())? };
            Ok(())
        };
        for l in &self.layers {
            match &l.mixer {
                Mixer::Attn { kv: Some(kv), .. } => {
                    let kv = kv.borrow();
                    put(self.p(&kv.kc))?;
                    put(self.p(&kv.vc))?;
                }
                Mixer::Attn { kv: None, .. } => {}
                Mixer::Conv { ring, .. } => put(self.p(ring))?,
                Mixer::Gdn { ring, state, .. } => {
                    put(self.p(ring))?;
                    put(self.p(state))?;
                }
            }
        }
        self.set_commit(0)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Device bytes held by weights, KV caches and recurrent state (excludes scratch).
    pub fn model_bytes(&self) -> usize {
        let mut kvb = 0;
        for l in &self.layers {
            if let Mixer::Attn { kv: Some(kv), .. } = &l.mixer {
                let kv = kv.borrow();
                kvb += kv.cap as usize * kv.kvd * 4;
            }
        }
        self.vram_bytes + kvb
    }

    /// Number of tokens of the last (verify) step to keep in recurrent GDN state.
    pub fn set_commit(&self, n: usize) -> Result<()> {
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.ctl_p(CTL_COMMIT),
                &[n as i32],
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    /// Clears recurrent state for a new sequence (KV and conv rings are position-indexed).
    pub fn reset_state(&self) -> Result<()> {
        for l in &self.layers {
            if let Mixer::Gdn { state, .. } = &l.mixer {
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        self.p(state),
                        0,
                        state.len() * 4,
                        self.stream.cu_stream(),
                    )?
                };
            }
        }
        self.set_commit(0)
    }

    /// Uploads the per-layer embedding rows of `toks` (Gemma 4); a no-op for other models.
    fn upload_ple(&self, toks: &[u32]) -> Result<()> {
        let Some((map, off, rb)) = &self.ple_map else {
            return Ok(());
        };
        // pageable staging on purpose: the driver copies it before returning, so back-to-back
        // prefill chunks can't overwrite rows a queued copy hasn't read yet (a pinned buffer did)
        let mut hs = vec![0u8; toks.len() * rb];
        for (i, &t) in toks.iter().enumerate() {
            let src = off + t as usize * rb;
            hs[i * rb..(i + 1) * rb].copy_from_slice(&map[src..src + rb]);
        }
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.p(&self.ple_raw),
                &hs,
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    pub fn set_tokens(&self, toks: &[u32]) -> Result<()> {
        self.upload_ple(toks)?;
        let v: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.ctl_p(CTL_TOK),
                &v,
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    /// Predictions of the last step: one per token when all_logits, else one.
    pub fn read_out(&self, n: usize) -> Result<Vec<u32>> {
        let mut h = self.ctl_host.borrow_mut();
        let hs = h.as_mut_slice()?;
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut hs[CTL_OUT..CTL_OUT + n],
                self.ctl_p(CTL_OUT),
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(hs[CTL_OUT..CTL_OUT + n].iter().map(|&v| v as u32).collect())
    }

    pub fn read_hist(&self, from: usize, to: usize) -> Result<Vec<u32>> {
        let mut h = vec![0i32; to - from];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut h,
                self.p(&self.hist) + (from * 4) as u64,
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(h.into_iter().map(|v| v as u32).collect())
    }

    pub fn read_logits(&self, row: usize) -> Result<Vec<f32>> {
        let n = self.cfg.n_vocab;
        let mut h = vec![0f32; n];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut h,
                self.p(&self.logits) + (row * n * 4) as u64,
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(h)
    }

    /// Feed `toks` from position `pos0` in chunks of at most nt_max, chaining predictions on device.
    /// Leaves the first generated token in `tok`/`hist[pos0 + toks.len()]`.
    pub fn prefill(&self, toks: &[u32], pos0: usize, nt_max: usize) -> Result<()> {
        self.ensure_ctx(pos0 + toks.len() + NT_MAX)?;
        if toks.len() > 2 * NT_MAX && self.gemm_viable() {
            return self.prefill_big(toks, pos0);
        }
        if pos0 == 0 {
            self.reset_state()?;
        }
        self.prefill_small(toks, pos0, nt_max)
    }

    /// GEMM prefill only wins with chunks of 64+ tokens; below that graphs are faster
    /// (Gemma 4 at 32-token chunks: 190 vs 316 tok/s).
    pub fn gemm_viable(&self) -> bool {
        if std::env::var_os("INFERR_NO_GEMM").is_some() {
            return false;
        }
        if self.pf.borrow().is_some() {
            return true;
        }
        let (per_tok, wmax) = self.prefill_need();
        let need = 2 * wmax + 64 * per_tok + GEMM_RESERVE;
        let free = self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0);
        if std::env::var_os("VERBOSE").is_some() {
            eprintln!(
                "gemm prefill: {} MiB free, {} MiB needed",
                free >> 20,
                need >> 20
            );
        }
        free > need
    }

    fn prefill_small(&self, toks: &[u32], pos0: usize, nt_max: usize) -> Result<()> {
        self.set_pos(pos0)?;
        let mut i = 0;
        while i < toks.len() {
            let mut n = nt_max.min(toks.len() - i);
            while !n.is_power_of_two() {
                n &= n - 1;
            }
            self.set_tokens(&toks[i..i + n])?;
            self.graph(StepKind {
                nt: n,
                all_logits: false,
                chain: true,
            })?
            .launch()?;
            i += n;
        }
        Ok(())
    }

    /// Run one eager step with events between kernels; returns (label, total ms, count).
    pub fn profile_step(&self, kind: StepKind) -> Result<Vec<(&'static str, f32, usize)>> {
        self.profile(|| self.enqueue_step(kind))
    }

    /// Eagerly runs `f` with events between launches; aggregates ms per label.
    pub fn profile(
        &self,
        f: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<(&'static str, f32, usize)>> {
        *self.prof.borrow_mut() = Some(vec![]);
        self.mark("start")?;
        f()?;
        self.stream.synchronize()?;
        let v = self.prof.borrow_mut().take().unwrap();
        let mut agg: Vec<(&'static str, f32, usize)> = vec![];
        for w in v.windows(2) {
            let ms = w[0].1.elapsed_ms(&w[1].1)?;
            match agg.iter_mut().find(|a| a.0 == w[1].0) {
                Some(a) => {
                    a.1 += ms;
                    a.2 += 1;
                }
                None => agg.push((w[1].0, ms, 1)),
            }
        }
        Ok(agg)
    }

    /// Times the main matvec shapes standalone; prints GB/s against weight bytes.
    pub fn mvbench(&self, nt: usize) -> Result<()> {
        let kn = self.kernels(nt)?;
        let c = &self.cfg;
        let e = c.n_embd;
        let l = &self.layers[0];
        let resn = Pro {
            mode: 1,
            xres: self.p(&self.x[0]),
            f: self.p(&self.fbuf),
            pw: self.p(&l.post_attn_norm),
            nw: self.p(&l.attn_norm),
            xout: self.p(&self.x[1]),
            eps: c.eps,
            ..Default::default()
        };
        let plain = Pro {
            mode: 0,
            input: self.p(&self.act),
            ..Default::default()
        };
        let act = self.p(&self.act);
        let mut head = self.emb.mat;
        head.rows = c.n_vocab as i32;
        let hb = DMat {
            _bufs: vec![],
            mat: head,
        }
        .bytes() as f64;
        let mut cases: Vec<(&str, Pro, Vec<Seg>, usize, bool, f64)> = vec![];
        if let Mixer::Conv { in_proj, .. } = &l.mixer {
            cases.push((
                "in_proj",
                resn,
                vec![self.seg(in_proj, self.p(&self.proj), 3 * e)],
                e,
                false,
                in_proj.bytes() as f64,
            ));
        }
        if let Mixer::Gdn { wqkv, .. } = &l.mixer {
            cases.push((
                "gdn_qkv",
                resn,
                vec![self.seg(wqkv, self.p(&self.proj), wqkv.mat.rows as usize)],
                e,
                false,
                wqkv.bytes() as f64,
            ));
        }
        cases.extend([
            (
                "gate_up",
                resn,
                vec![self.seg(&l.gate, act, c.n_ff), self.seg(&l.up, act, c.n_ff)],
                e,
                true,
                (l.gate.bytes() + l.up.bytes()) as f64,
            ),
            (
                "down_q6k",
                plain,
                vec![self.seg(&l.down, self.p(&self.fbuf), e)],
                c.n_ff,
                false,
                l.down.bytes() as f64,
            ),
            (
                "head",
                resn,
                vec![Seg {
                    m: head,
                    out: self.p(&self.logits),
                    out_stride: c.n_vocab as i32,
                }],
                e,
                false,
                hb,
            ),
        ]);
        for (name, pro, segs, k, gu, b) in cases {
            for _ in 0..3 {
                self.matvec(&kn, pro, &segs, k, gu, "mv")?;
            }
            let e0 = self
                .ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let e1 = self
                .ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let n = 50;
            e0.record(&self.stream)?;
            for _ in 0..n {
                self.matvec(&kn, pro, &segs, k, gu, "mv")?;
            }
            e1.record(&self.stream)?;
            self.stream.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1000.0 / n as f64;
            println!(
                "nt={nt} {name:9} {:8.1} us {:6.1} GB/s ({:.1} MB)",
                us,
                b / us / 1000.0,
                b / 1e6
            );
        }
        let _ = &kn.rd;
        Ok(())
    }
}

#[path = "prefill_host.rs"]
mod prefill_host;
