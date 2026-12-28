use crate::gguf::{Gguf, TensorInfo};
use crate::model::{Config, LayerKind, t, t_raw};
use crate::quant::dequant_row;
use anyhow::Result;
use rayon::prelude::*;

pub fn vec_f32(g: &Gguf, ti: &TensorInfo) -> Vec<f32> {
    let mut v = vec![0f32; ti.numel()];
    dequant_row(ti.dtype, g.data(ti), &mut v);
    v
}

pub fn matvec(g: &Gguf, w: &TensorInfo, x: &[f32]) -> Vec<f32> {
    let (k, n) = (w.dims[0], w.dims[1]);
    assert_eq!(k, x.len(), "{}", w.name);
    let rb = w.dtype.row_bytes(k);
    let data = g.data(w);
    (0..n)
        .into_par_iter()
        .map_init(
            || vec![0f32; k],
            |buf, r| {
                dequant_row(w.dtype, &data[r * rb..(r + 1) * rb], buf);
                buf.iter().zip(x).map(|(a, b)| a * b).sum()
            },
        )
        .collect()
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * s * b).collect()
}

/// tanh-approximated GELU (ggml_gelu)
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

fn rope_neox(x: &mut [f32], pos: usize, base: f32, factors: Option<&[f32]>) {
    let d = x.len();
    for i in 0..d / 2 {
        let mut theta = pos as f32 * base.powf(-2.0 * i as f32 / d as f32);
        if let Some(f) = factors {
            theta /= f[i];
        }
        let (s, c) = theta.sin_cos();
        let (a, b) = (x[i], x[i + d / 2]);
        x[i] = a * c - b * s;
        x[i + d / 2] = a * s + b * c;
    }
}

/// Slow f32 reference forward: ground truth for the fast backends, not a product path.
pub struct CpuRef<'a> {
    g: &'a Gguf,
    pub cfg: Config,
    conv_state: Vec<Vec<f32>>,
    k_cache: Vec<Vec<Vec<f32>>>,
    gdn_state: Vec<Vec<f32>>,
    v_cache: Vec<Vec<Vec<f32>>>,
    rope_freqs: Option<Vec<f32>>,
    pub pos: usize,
}

impl<'a> CpuRef<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let rope_freqs = g.tensor("rope_freqs.weight").ok().map(|t| vec_f32(g, t));
        let n = cfg.n_layer;
        Ok(CpuRef {
            conv_state: vec![
                vec![
                    0.0;
                    (cfg.conv_l.max(cfg.gdn_conv).max(1) - 1)
                        * cfg.n_embd.max(cfg.gdn_conv_dim())
                ];
                n
            ],
            k_cache: vec![vec![]; n],
            gdn_state: vec![vec![0.0; cfg.gdn_vheads * cfg.gdn_state * cfg.gdn_state]; n],
            v_cache: vec![vec![]; n],
            g,
            cfg,
            rope_freqs,
            pos: 0,
        })
    }

    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let g = self.g;
        let c = self.cfg.clone();
        let e = c.n_embd;
        let emb = g.tensor("token_embd.weight")?;
        let rb = emb.dtype.row_bytes(e);
        let mut x = vec![0f32; e];
        dequant_row(
            emb.dtype,
            &g.data(emb)[token as usize * rb..(token as usize + 1) * rb],
            &mut x,
        );
        let nv = |n: &str| -> Result<Vec<f32>> { Ok(vec_f32(g, g.tensor(n)?)) };
        x.iter_mut().for_each(|v| *v *= c.embed_scale);
        // Gemma 4 per-layer inputs: projection of the scaled embedding (norm per layer slice) plus
        // the token's row of the per-layer embedding table
        let mut inp_pl = vec![];
        if c.n_pl > 0 {
            let npl = c.n_pl;
            let proj = matvec(g, g.tensor("per_layer_model_proj.weight")?, &x);
            let pnw = nv("per_layer_proj_norm.weight")?;
            let tab = g.tensor("per_layer_token_embd.weight")?;
            let trb = tab.dtype.row_bytes(npl * c.n_layer);
            let mut row = vec![0f32; npl * c.n_layer];
            dequant_row(
                tab.dtype,
                &g.data(tab)[token as usize * trb..(token as usize + 1) * trb],
                &mut row,
            );
            let s2 = std::f32::consts::FRAC_1_SQRT_2;
            for l in 0..c.n_layer {
                let sl = &proj[l * npl..(l + 1) * npl];
                let ms = sl.iter().map(|v| v * v).sum::<f32>() / npl as f32;
                let r = 1.0 / (ms + c.eps * e as f32).sqrt();
                for i in 0..npl {
                    inp_pl.push(
                        sl[i] * r * pnw[i] * s2 + row[l * npl + i] * (npl as f32).sqrt() * s2,
                    );
                }
            }
        }
        for il in 0..c.n_layer {
            let w = |n: &str| t(g, il, n);
            let h = rmsnorm(&x, &vec_f32(g, w("attn_norm")?), c.eps);
            let o = match c.kinds[il] {
                LayerKind::Conv => {
                    let bcx = matvec(g, w("shortconv.in_proj")?, &h);
                    let cw = vec_f32(g, w("shortconv.conv")?);
                    let l = c.conv_l;
                    let st = &mut self.conv_state[il];
                    let mut y = vec![0f32; e];
                    for ch in 0..e {
                        let bx = bcx[ch] * bcx[2 * e + ch];
                        let mut acc = bx * cw[ch * l + l - 1];
                        for k in 0..l - 1 {
                            acc += st[k * e + ch] * cw[ch * l + k];
                        }
                        for k in 0..l - 2 {
                            st[k * e + ch] = st[(k + 1) * e + ch];
                        }
                        st[(l - 2) * e + ch] = bx;
                        y[ch] = bcx[e + ch] * acc;
                    }
                    matvec(g, w("shortconv.out_proj")?, &y)
                }
                LayerKind::Attn { swa } => {
                    let (hd, nr) = c.attn_dims(swa);
                    let src = c.kv_src(il);
                    let nq = c.n_head * hd;
                    let qf = matvec(g, w("attn_q")?, &h);
                    let (mut q, qgate) = if c.gate_in_q {
                        let mut q = vec![0f32; nq];
                        let mut gt = vec![0f32; nq];
                        for hh in 0..c.n_head {
                            q[hh * hd..(hh + 1) * hd]
                                .copy_from_slice(&qf[hh * 2 * hd..hh * 2 * hd + hd]);
                            gt[hh * hd..(hh + 1) * hd]
                                .copy_from_slice(&qf[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
                        }
                        (q, Some(gt))
                    } else {
                        (qf, None)
                    };
                    let gate = match w("attn_gate") {
                        Ok(t) if !c.gate_in_q => matvec(g, t, &h),
                        _ => vec![],
                    };
                    let qn = vec_f32(g, w("attn_q_norm")?);
                    let base = if swa { c.rope_base_swa } else { c.rope_base };
                    let fac = if swa {
                        None
                    } else {
                        self.rope_freqs.as_deref()
                    };
                    for hh in q.chunks_mut(hd) {
                        let n = rmsnorm(hh, &qn, c.eps);
                        hh.copy_from_slice(&n);
                        rope_neox(&mut hh[..nr], self.pos, base, fac);
                    }
                    if src == il {
                        let mut k = matvec(g, w("attn_k")?, &h);
                        let mut v = matvec(g, w("attn_v")?, &h);
                        let kn = vec_f32(g, w("attn_k_norm")?);
                        for hh in k.chunks_mut(hd) {
                            let n = rmsnorm(hh, &kn, c.eps);
                            hh.copy_from_slice(&n);
                            rope_neox(&mut hh[..nr], self.pos, base, fac);
                        }
                        if c.v_norm {
                            let ones = vec![1f32; hd];
                            for hh in v.chunks_mut(hd) {
                                let n = rmsnorm(hh, &ones, c.eps);
                                hh.copy_from_slice(&n);
                            }
                        }
                        self.k_cache[il].push(k);
                        self.v_cache[il].push(v);
                    }
                    let tlen = self.pos + 1;
                    let start = if swa { tlen.saturating_sub(c.n_swa) } else { 0 };
                    let grp = c.n_head / c.n_head_kv;
                    let scale = if c.attn_scale > 0.0 {
                        c.attn_scale
                    } else {
                        1.0 / (hd as f32).sqrt()
                    };
                    let mut out = vec![0f32; nq];
                    for hq in 0..c.n_head {
                        let kh = hq / grp;
                        let qh = &q[hq * hd..(hq + 1) * hd];
                        let s: Vec<f32> = (start..tlen)
                            .map(|p| {
                                let kk = &self.k_cache[src][p][kh * hd..(kh + 1) * hd];
                                qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() * scale
                            })
                            .collect();
                        let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let ex: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
                        let sum: f32 = ex.iter().sum();
                        for (i, p) in (start..tlen).enumerate() {
                            let vv = &self.v_cache[src][p][kh * hd..(kh + 1) * hd];
                            for d in 0..hd {
                                out[hq * hd + d] += ex[i] / sum * vv[d];
                            }
                        }
                        for d in 0..hd {
                            let gl = match &qgate {
                                Some(gt) => gt[hq * hd + d],
                                None if gate.is_empty() => continue,
                                None => gate[hq],
                            };
                            out[hq * hd + d] *= 1.0 / (1.0 + (-gl).exp());
                        }
                    }
                    matvec(g, w("attn_output")?, &out)
                }
                LayerKind::Gdn => {
                    let (sd, nk, nv) = (c.gdn_state, c.gdn_kheads, c.gdn_vheads);
                    let cd = c.gdn_conv_dim();
                    let qkv = matvec(g, w("attn_qkv")?, &h);
                    let z = matvec(g, w("attn_gate")?, &h);
                    let beta: Vec<f32> = matvec(g, w("ssm_beta")?, &h)
                        .iter()
                        .map(|b| 1.0 / (1.0 + (-b).exp()))
                        .collect();
                    let alpha = matvec(g, w("ssm_alpha")?, &h);
                    let dt = vec_f32(g, t_raw(g, il, "ssm_dt.bias")?);
                    let ssm_a = vec_f32(g, t_raw(g, il, "ssm_a")?);
                    let cw = vec_f32(g, w("ssm_conv1d")?);
                    let l = c.gdn_conv;
                    let st = &mut self.conv_state[il];
                    let mut cv = vec![0f32; cd];
                    for ch in 0..cd {
                        let mut acc = qkv[ch] * cw[ch * l + l - 1];
                        for k in 0..l - 1 {
                            acc += st[k * cd + ch] * cw[ch * l + k];
                        }
                        for k in 0..l - 2 {
                            st[k * cd + ch] = st[(k + 1) * cd + ch];
                        }
                        st[(l - 2) * cd + ch] = qkv[ch];
                        cv[ch] = acc / (1.0 + (-acc).exp());
                    }
                    let l2 = |v: &mut [f32]| {
                        let ss: f32 = v.iter().map(|x| x * x).sum();
                        let r = 1.0 / (ss + c.eps).sqrt();
                        v.iter_mut().for_each(|x| *x *= r);
                    };
                    let (qa, rest) = cv.split_at_mut(nk * sd);
                    let (ka, va) = rest.split_at_mut(nk * sd);
                    qa.chunks_mut(sd).for_each(l2);
                    ka.chunks_mut(sd).for_each(l2);
                    let sn = vec_f32(g, w("ssm_norm")?);
                    let state = &mut self.gdn_state[il];
                    let scale = 1.0 / (sd as f32).sqrt();
                    let mut o = vec![0f32; nv * sd];
                    for hv in 0..nv {
                        let kh = hv % nk;
                        let (q, k, v) = (
                            &qa[kh * sd..(kh + 1) * sd],
                            &ka[kh * sd..(kh + 1) * sd],
                            &va[hv * sd..(hv + 1) * sd],
                        );
                        let x = alpha[hv] + dt[hv];
                        let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                        let decay = (sp * ssm_a[hv]).exp();
                        // state stored transposed: s[j*sd + i] = S[i][j]
                        let s = &mut state[hv * sd * sd..(hv + 1) * sd * sd];
                        for j in 0..sd {
                            let col = &mut s[j * sd..(j + 1) * sd];
                            col.iter_mut().for_each(|e| *e *= decay);
                            let dot: f32 = col.iter().zip(k).map(|(a, b)| a * b).sum();
                            let delta = (v[j] - dot) * beta[hv];
                            col.iter_mut().zip(k).for_each(|(e, ki)| *e += ki * delta);
                            o[hv * sd + j] =
                                col.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                        let on = rmsnorm(&o[hv * sd..(hv + 1) * sd], &sn, c.eps);
                        for j in 0..sd {
                            let zz = z[hv * sd + j];
                            o[hv * sd + j] = on[j] * zz / (1.0 + (-zz).exp());
                        }
                    }
                    matvec(g, w("ssm_out")?, &o)
                }
            };
            let o = if c.sandwich {
                rmsnorm(&o, &vec_f32(g, w("post_attention_norm")?), c.eps)
            } else {
                o
            };
            for i in 0..e {
                x[i] += o[i];
            }
            let ffn_norm = if c.sandwich {
                "ffn_norm"
            } else {
                "post_attention_norm"
            };
            let h = rmsnorm(&x, &vec_f32(g, w(ffn_norm)?), c.eps);
            let gg = matvec(g, w("ffn_gate")?, &h);
            let uu = matvec(g, w("ffn_up")?, &h);
            let act: Vec<f32> = gg.iter().zip(&uu).map(|(a, b)| if c.gelu { gelu(*a) } else { a / (1.0 + (-a).exp()) } * b).collect();
            let f = matvec(g, w("ffn_down")?, &act);
            let f = if c.sandwich {
                rmsnorm(&f, &vec_f32(g, w("post_ffw_norm")?), c.eps)
            } else {
                f
            };
            for i in 0..e {
                x[i] += f[i];
            }
            if c.n_pl > 0 {
                let npl = c.n_pl;
                let mut pe = matvec(g, w("inp_gate")?, &x);
                for i in 0..npl {
                    pe[i] = gelu(pe[i]) * inp_pl[il * npl + i];
                }
                let pe2 = rmsnorm(
                    &matvec(g, w("proj")?, &pe),
                    &vec_f32(g, w("post_norm")?),
                    c.eps,
                );
                for i in 0..e {
                    x[i] += pe2[i];
                }
            }
            if let Ok(ts) = w("layer_output_scale") {
                let sc = vec_f32(g, ts)[0];
                x.iter_mut().for_each(|v| *v *= sc);
            }
        }
        let h = rmsnorm(&x, &nv("output_norm.weight")?, c.eps);
        let out = g.tensor("output.weight").unwrap_or(emb);
        self.pos += 1;
        let mut logits = matvec(g, out, &h);
        if c.softcap > 0.0 {
            logits
                .iter_mut()
                .for_each(|v| *v = c.softcap * (*v / c.softcap).tanh());
        }
        Ok(logits)
    }
}
