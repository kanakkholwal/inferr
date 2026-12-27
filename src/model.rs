use crate::gguf::{Gguf, TensorInfo};
use anyhow::{Result, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// LFM short convolution: in_proj -> b*x -> causal depthwise conv -> c* -> out_proj
    Conv,
    /// GQA attention with q/k norm and rope.
    Attn { swa: bool },
    /// Gated delta net (Qwen3.5 linear attention).
    Gdn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Lfm3,
    Qwen35,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: Arch,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// rotated dims per head (partial rope when < head_dim)
    pub n_rot: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub n_swa: usize,
    pub conv_l: usize,
    /// LFM3 post-norms on both branches
    pub sandwich: bool,
    /// Qwen3.5: q projection interleaves [q | gate] per head, gate applied per element
    pub gate_in_q: bool,
    // gated delta net
    pub gdn_conv: usize,
    pub gdn_state: usize,
    pub gdn_kheads: usize,
    pub gdn_vheads: usize,
    pub kinds: Vec<LayerKind>,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch_s = g.arch().to_string();
        let arch = match arch_s.as_str() {
            "lfm3" => Arch::Lfm3,
            "qwen35" => Arch::Qwen35,
            _ => bail!("arch {arch_s} not supported yet"),
        };
        let a = |k: &str| format!("{arch_s}.{k}");
        let n_layer = g.u(&a("block_count"))?;
        let tok = g.tensor("token_embd.weight")?;
        let head_dim = g.u(&a("attention.key_length"))?;
        let mut c = Config {
            arch,
            n_embd: g.u(&a("embedding_length"))?,
            n_layer,
            n_ff: g.u(&a("feed_forward_length"))?,
            n_head: g.u(&a("attention.head_count"))?,
            n_head_kv: 0,
            head_dim,
            n_rot: g.u(&a("rope.dimension_count")).unwrap_or(head_dim),
            n_vocab: tok.dims[1],
            eps: g.f(&a("attention.layer_norm_rms_epsilon"))?,
            rope_base: g.f(&a("rope.freq_base"))?,
            rope_base_swa: g.f(&a("rope.freq_base_swa")).unwrap_or(10000.0),
            n_swa: g.u(&a("attention.sliding_window")).unwrap_or(0),
            conv_l: g.u(&a("shortconv.l_cache")).unwrap_or(0),
            sandwich: arch == Arch::Lfm3,
            gate_in_q: arch == Arch::Qwen35,
            gdn_conv: g.u(&a("ssm.conv_kernel")).unwrap_or(0),
            gdn_state: g.u(&a("ssm.state_size")).unwrap_or(0),
            gdn_kheads: g.u(&a("ssm.group_count")).unwrap_or(0),
            gdn_vheads: g.u(&a("ssm.time_step_rank")).unwrap_or(0),
            kinds: vec![],
        };
        match arch {
            Arch::Lfm3 => {
                let kv = g
                    .get(&a("attention.head_count_kv"))
                    .and_then(|v| v.as_arr())
                    .map(|v| v.to_vec())
                    .unwrap_or_default();
                let swa = g
                    .get(&a("attention.sliding_window_pattern"))
                    .and_then(|v| v.as_arr())
                    .map(|v| v.to_vec())
                    .unwrap_or_default();
                for i in 0..n_layer {
                    let nkv = kv.get(i).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    if nkv == 0 {
                        c.kinds.push(LayerKind::Conv);
                    } else {
                        c.n_head_kv = nkv;
                        c.kinds.push(LayerKind::Attn {
                            swa: swa.get(i).and_then(|v| v.as_u64()).unwrap_or(0) != 0,
                        });
                    }
                }
            }
            Arch::Qwen35 => {
                c.n_head_kv = g.u(&a("attention.head_count_kv"))?;
                let interval = g.u(&a("full_attention_interval")).unwrap_or(4);
                for i in 0..n_layer {
                    c.kinds.push(if (i + 1) % interval == 0 {
                        LayerKind::Attn { swa: false }
                    } else {
                        LayerKind::Gdn
                    });
                }
            }
        }
        Ok(c)
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
    /// GDN conv channels: q (kheads*state) + k (same) + v (vheads*state)
    pub fn gdn_conv_dim(&self) -> usize {
        (2 * self.gdn_kheads + self.gdn_vheads) * self.gdn_state
    }
    pub fn gdn_v_dim(&self) -> usize {
        self.gdn_vheads * self.gdn_state
    }
}

pub fn t<'a>(g: &'a Gguf, il: usize, name: &str) -> Result<&'a TensorInfo> {
    g.tensor(&format!("blk.{il}.{name}.weight"))
}

pub fn t_raw<'a>(g: &'a Gguf, il: usize, name: &str) -> Result<&'a TensorInfo> {
    g.tensor(&format!("blk.{il}.{name}"))
}
