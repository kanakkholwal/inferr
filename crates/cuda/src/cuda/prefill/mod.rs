use super::*;
use cudarc::cublas::{CudaBlas, sys as bsys};

const SRC_P: &str = concat!(
    include_str!("../../../kernels/prefill.cu"),
    include_str!("../../../kernels/w4.cu")
);
const TQ: u32 = 8;
/// Largest prefill chunk: past ~2k tokens the dequant is amortized and buffers only cost VRAM.
const NP_MAX: usize = 2048;
/// fp16 dequant scratch cap (elements); larger weights are dequantized and multiplied in row
/// slices. High on purpose: slicing Gemma 4's 27M-element matrices into 8M pieces made its GEMMs
/// 1.5x slower (smaller M per call), so it only kicks in for bigger models.
const SCRATCH_MAX: usize = 32 << 20;
const KC: usize = 32;
/// Scratch-plan chunk size under which plan_prefill switches K-quant GEMMs to w4.cu (Gemma 4, 1011
/// tokens: w4 1228 vs 912 tok/s at 128-token chunks, 1343 vs 1295 at 256, even at 384).
const W4_BELOW: usize = 384;
/// Prompts shorter than this use w4.cu even when the scratch fits (see bulk()).
const W4_SHORT: usize = 448;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GdnN {
    conv: u64,
    proj: u64,
    stride: i32,
    a_off: i32,
    b_off: i32,
    dt: u64,
    ssm_a: u64,
    state: u64,
    out: u64,
    commit: u64,
    phase: u64,
    log_k: u64,
    log_d: u64,
    log_g: u64,
    nk: i32,
    nv: i32,
    eps: f32,
    ntmax: i32,
    n: i32,
}
unsafe impl DeviceRepr for GdnN {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvP {
    qkv: u64,
    stride: i32,
    q_hs: i32,
    k_off: i32,
    v_off: i32,
    qn: u64,
    kn: u64,
    inv_freq: u64,
    kc: u64,
    vc: u64,
    cap: i32,
    pos: u64,
    eps: f32,
    q_out: u64,
    nh: i32,
    nkv: i32,
    v_norm: i32,
    kv_write: i32,
}
unsafe impl DeviceRepr for KvP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnN {
    q: u64,
    qkv: u64,
    stride: i32,
    q_hs: i32,
    gate_off: i32,
    gate_elem: i32,
    kc: u64,
    vc: u64,
    cap: i32,
    window: i32,
    pos: u64,
    out: u64,
    nh: i32,
    nkv: i32,
    n: i32,
    scale: f32,
    part: u64,
    ksplit: i32,
}
unsafe impl DeviceRepr for AttnN {}

#[repr(C)]
#[derive(Clone, Copy)]
struct W4P {
    m: Mat,
    x: u64,
    out: u64,
    ldc: i32,
    f16: i32,
    n: i32,
}
unsafe impl DeviceRepr for W4P {}

/// w4.cu entry points: (name, dtype, weight rows per block, 8-token n-tiles, cp.async stages).
pub(super) const W4_VARIANTS: &[(&str, i32, usize, usize, usize)] = &[
    ("w4_q4k_256_8_2", DT_Q4K, 256, 8, 2),
    ("w4_q5k_256_8_2", DT_Q5K, 256, 8, 2),
    ("w4_q6k_256_8_2", DT_Q6K, 256, 8, 2),
    ("w4_q4k_128_8_3", DT_Q4K, 128, 8, 3),
    ("w4_q5k_128_8_3", DT_Q5K, 128, 8, 3),
    ("w4_q6k_128_8_3", DT_Q6K, 128, 8, 3),
    ("w4_q4k_256_6_2", DT_Q4K, 256, 6, 2),
    ("w4_q5k_256_6_2", DT_Q5K, 256, 6, 2),
    ("w4_q6k_256_6_2", DT_Q6K, 256, 6, 2),
    ("w4_q4k_128_6_3", DT_Q4K, 128, 6, 3),
    ("w4_q5k_128_6_3", DT_Q5K, 128, 6, 3),
    ("w4_q6k_128_6_3", DT_Q6K, 128, 6, 3),
    ("w4_q4k_128_5_3", DT_Q4K, 128, 5, 3),
    ("w4_q5k_128_5_3", DT_Q5K, 128, 5, 3),
    ("w4_q6k_128_5_3", DT_Q6K, 128, 5, 3),
    ("w4_q4k_128_4_2", DT_Q4K, 128, 4, 2),
    ("w4_q5k_128_4_2", DT_Q5K, 128, 4, 2),
    ("w4_q6k_128_4_2", DT_Q6K, 128, 4, 2),
];

/// Dynamic smem of a w4_* GEMM; mirrors W4Cfg in w4.cu (stages of bm rows x k 128 plus 8 * nt
/// fp16 activation rows, and the decoded scales).
fn w4_smem(dtype: i32, bm: usize, nt: usize, st: usize) -> u32 {
    let ws = if dtype == DT_Q4K { 80 } else { 112 };
    (st * (bm * ws + nt * 8 * 144 * 2) + bm * 16) as u32
}

/// Large-chunk prefill buffers; shares KV caches, conv rings and GDN state with the decode path.
/// Prefill kernels and cuBLAS handle: built once per model and kept, since reloading the module
/// (a driver JIT) and creating the handle cost more than a short prefill.
pub(super) struct PrefillKern {
    _module: Arc<CudaModule>,
    f: HashMap<&'static str, CudaFunction>,
    blas: CudaBlas,
    attn_smem: u32,
}

/// Prefill activation buffers sized for `np` tokens; dropped after a prompt on a nearly full card.
pub(super) struct Prefill {
    k: Rc<PrefillKern>,
    pub np: usize,
    /// Decision (code): one scratch, same stream. A side stream to overlap dequant with GEMM was
    /// tried: cuBLAS fills every SM so nothing overlapped, and the second buffer cost VRAM.
    scratch: CudaSlice<u16>,
    tmp16: CudaSlice<u16>,
    f16acc: bool,
    xh: CudaSlice<u16>,
    /// f32 GEMM inputs produced between matmuls (conv / attention / GDN outputs)
    y32: CudaSlice<f32>,
    // Decision (code): dequant + cuBLAS fp16 by default; w4.cu (in-register dequant, more accurate) only
    // when VRAM forces small chunks: 203 vs 161 ms on LFM3 at full size. Int8 MMQ lost 3 times (last:
    // 0-5% faster, failed Gemma 4's CPU check at per-256 activation scales). notes/techdebt.md 2026-12-31.
    x: [CudaSlice<f32>; 2],
    fbuf: CudaSlice<f32>,
    obuf: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    /// fp16 up-projection output (the gate output goes to tmp16)
    up16: CudaSlice<u16>,
    gconv: CudaSlice<f32>,
    gout: CudaSlice<f32>,
    qbuf: CudaSlice<f32>,
    /// Gemma 4 per-layer inputs; the projection is written here and normalized in place
    inp_pl: CudaSlice<f32>,
    pebuf: CudaSlice<f32>,
    pe2buf: CudaSlice<f32>,
    ple_raw: CudaSlice<u8>,
    gqk: CudaSlice<f32>,
    ggb: CudaSlice<f32>,
    tok: CudaSlice<i32>,
}

impl Prefill {
    /// Device bytes held by the prefill buffers (excludes cuBLAS and the module).
    fn bytes(&self) -> usize {
        fn b<T>(s: &CudaSlice<T>) -> usize {
            s.len() * std::mem::size_of::<T>()
        }
        b(&self.scratch)
            + b(&self.tmp16)
            + b(&self.xh)
            + b(&self.y32)
            + b(&self.x[0])
            + b(&self.x[1])
            + b(&self.fbuf)
            + b(&self.obuf)
            + b(&self.proj)
            + b(&self.up16)
            + b(&self.gconv)
            + b(&self.gout)
            + b(&self.qbuf)
            + b(&self.inp_pl)
            + b(&self.pebuf)
            + b(&self.pe2buf)
            + b(&self.ple_raw)
            + b(&self.gqk)
            + b(&self.ggb)
            + b(&self.tok)
    }
}

mod buffers;
mod forward;
mod gemm;

impl CudaModel {
    /// Prompt ingestion: GEMM chunks for the bulk, decode graphs for the last <= 16 tokens.
    pub fn prefill_big(&self, toks: &[u32], pos0: usize) -> Result<()> {
        self.bulk(toks, pos0, true)
    }

    /// GEMM-only ingestion of all `toks` from `pos0`. Ends with every token committed (no pending
    /// speculative log), which is the state a prompt-cache snapshot needs.
    pub fn prefill_bulk(&self, toks: &[u32], pos0: usize) -> Result<()> {
        self.bulk(toks, pos0, false)
    }

    /// `head`: also compute the last token's logits and seat the first generated token.
    fn bulk(&self, toks: &[u32], pos0: usize, head: bool) -> Result<()> {
        self.ensure_ctx(pos0 + toks.len() + NT_MAX)?;
        let recurrent = self
            .layers
            .iter()
            .any(|l| matches!(l.mixer, Mixer::Gdn { .. }));
        if !recurrent && !self.gemm_viable() {
            // graph chunks leave a GDN commit pending, which only matters for recurrent models;
            // KV-only models are snapshot-ready either way
            if pos0 == 0 {
                self.reset_state()?;
            }
            return self.prefill_small(toks, pos0, NT_MAX);
        }
        if pos0 == 0 {
            self.reset_state()?;
        }
        let fresh = self.pf.borrow().is_none();
        let free0 = self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0);
        let size = chunk_size(toks.len(), self.np.get().min(self.swa_room()));
        // Decision (code): w4.cu unless the prompt is long and fits one chunk. The dequant pass is a fixed
        // cost per chunk (LFM3 22 ms, Gemma 4 60 ms); cuBLAS only wins once one pass covers 448+
        // tokens (LFM3 933 tok: 4865 vs 4478 tok/s; 301 tok: 3185 vs 4118). Depends on the length only.
        let one_chunk_long = toks.len() >= W4_SHORT && toks.len() <= self.np.get();
        self.w4_run
            .set(self.w4.get() || (!one_chunk_long && !crate::settings::get().no_w4));
        let p = self.prefill_ctx(size)?;
        let mut i = 0;
        while i < toks.len() {
            let n = size.min(toks.len() - i);
            self.set_pos(pos0 + i)?;
            let v: Vec<i32> = toks[i..i + n].iter().map(|&t| t as i32).collect();
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    self.p(&p.tok),
                    &v,
                    self.stream.cu_stream(),
                )?
            };
            if let Some((map, off, rb)) = &self.ple_map {
                let mut raw = vec![0u8; n * rb];
                for (j, &t) in toks[i..i + n].iter().enumerate() {
                    let src = off + t as usize * rb;
                    raw[j * rb..(j + 1) * rb].copy_from_slice(&map[src..src + rb]);
                }
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        self.p(&p.ple_raw),
                        &raw,
                        self.stream.cu_stream(),
                    )?
                };
            }
            let cur = self.prefill_chunk(&p, n)?;
            if head && i + n == toks.len() {
                self.chunk_head(&p, n, cur)?;
            }
            if fresh && i == 0 && crate::settings::get().verbose {
                self.stream.synchronize()?;
                let free1 = self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0);
                let bufs = p.bytes();
                eprintln!(
                    "prefill VRAM: {} MiB total = buffers {} MiB + cuBLAS/runtime {} MiB",
                    free0.saturating_sub(free1) >> 20,
                    bufs >> 20,
                    free0.saturating_sub(free1).saturating_sub(bufs) >> 20
                );
            }
            i += n;
        }
        drop(p);
        // On a nearly full card, keeping the prefill buffers during decode lets WDDM page memory
        // out; rebuilding them for the next prompt costs an allocation.
        if self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0) < PF_RELEASE_BELOW {
            *self.pf.borrow_mut() = None;
        }
        Ok(())
    }

    /// Feed `toks` from position `pos0` in chunks of at most nt_max, chaining predictions on device.
    /// Leaves the first generated token in `tok`/`hist[pos0 + toks.len()]`.
    pub fn prefill(&self, toks: &[u32], pos0: usize, nt_max: usize) -> Result<()> {
        self.ensure_ctx(pos0 + toks.len() + NT_MAX)?;
        if toks.len() > GEMM_MIN_TOKENS && self.gemm_viable() {
            return self.prefill_big(toks, pos0);
        }
        if pos0 == 0 {
            self.reset_state()?;
        }
        self.prefill_small(toks, pos0, nt_max)
    }

    /// GEMM prefill only wins with chunks of 64+ tokens; below that graphs are faster
    /// (Gemma 4 at 32-token chunks: 190 vs 316 tok/s).
    /// Enables or disables GEMM prefill at runtime (graphs are used when disabled).
    pub fn set_gemm(&self, on: bool) {
        self.gemm.set(on);
    }

    /// GEMM prefill is on when the load-time plan allowed 64+ token chunks (see plan_prefill).
    pub fn gemm_viable(&self) -> bool {
        self.gemm.get()
    }

    pub(in crate::cuda) fn prefill_small(
        &self,
        toks: &[u32],
        pos0: usize,
        nt_max: usize,
    ) -> Result<()> {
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
}

/// Tensor-core prefill attention launch shape for head dim `hd`: (output-dim splits, dynamic
/// smem bytes). Mirrors MmaCfg in prefill.cu (64 query rows per block).
fn mma_attn(hd: usize) -> (u32, u32) {
    let od = hd.min(256);
    let kc = if hd >= 256 { 16 } else { 32 };
    let stages = if hd > 256 { 1 } else { 2 };
    let smem = (64 * (hd + 8) + stages * kc * (hd + 8 + od + 8)) * 2;
    ((hd / od) as u32, smem as u32)
}

/// Equal chunks, as few as the planned size allows, rounded up to the 64-row attention tile. A big
/// chunk plus a small tail was slower than an even split (Qwen3.5, 932 tokens: 896+36 1450 tok/s,
/// 512+420 1520) even though both dequantize every weight twice.
fn chunk_size(tokens: usize, plan: usize) -> usize {
    let chunks = tokens.div_ceil(plan.max(1));
    tokens
        .div_ceil(chunks.max(1))
        .next_multiple_of(64)
        .min(plan)
}

#[cfg(test)]
mod tests {
    #[test]
    fn chunks_split_evenly() {
        use super::chunk_size;
        assert_eq!(chunk_size(932, 896), 512);
        assert_eq!(chunk_size(932, 960), 960);
        assert_eq!(chunk_size(100, 2048), 128);
        assert_eq!(chunk_size(2100, 1024), 704);
        assert_eq!(chunk_size(1000, 100), 100); // a plan below the tile is never exceeded
    }
}
