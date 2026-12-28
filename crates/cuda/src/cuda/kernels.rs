use super::*;

impl CudaModel {
    /// NVRTC-compiles `defines` + common.cuh + `body`; PTX is cached on disk by content hash.
    /// `layouts` (CUDA struct, Rust size) become static_asserts, so a param struct drifting apart
    /// between Rust and CUDA fails the compile instead of corrupting kernel arguments.
    pub(super) fn compile_module(
        &self,
        defines: &str,
        body: &str,
        layouts: &[(&str, usize)],
    ) -> Result<Arc<CudaModule>> {
        let asserts: String = layouts
            .iter()
            .map(|(n, sz)| {
                format!(
                    "static_assert(sizeof({n}) == {sz}, \"{n}: Rust and CUDA layouts differ\");\n"
                )
            })
            .collect();
        let src = format!("{defines}\n{COMMON}\n{body}\n{asserts}");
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
        Ok(self.ctx.load_module(ptx)?)
    }

    pub(super) fn kernels(&self, nt: usize) -> Result<Rc<Kernels>> {
        if let Some(k) = self.kernels.borrow().get(&nt) {
            return Ok(k.clone());
        }
        let c = &self.cfg;
        let mut ks = self.cfg_ks();
        ks.sort();
        ks.dedup();
        let mv_list: String = ks.iter().map(|k| format!("MV({k}) ")).collect();
        let mmv_list: String = ks.iter().map(|k| format!("MMV({k}) ")).collect();
        let extra = &crate::settings::get().defs;
        let mut defs = format!(
            "{extra}\n#define NT {nt}\n#define HD {}\n#define NROT {}\n#define GQA {}\n#define MV_LIST {mv_list}\n#define MMV_LIST {mmv_list}\n",
            c.head_dim,
            c.n_rot,
            c.n_head / c.n_head_kv.max(1)
        );
        let (hd2, nr2) = c.attn_dims(true);
        if hd2 != c.head_dim {
            defs += &format!("#define HD2 {hd2}\n#define NROT2 {nr2}\n");
        }
        let module = self.compile_module(&defs, SRC, &decode_layouts())?;
        let mut matvec = HashMap::new();
        let mut matvecv = HashMap::new();
        let mut occ = HashMap::new();
        let mut prep = HashMap::new();
        let mut mmv = HashMap::new();
        let verbose = crate::settings::get().verbose;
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
            rd: module.load_function("rd_bench")?,
            _module: module,
        });
        self.kernels.borrow_mut().insert(nt, k.clone());
        Ok(k)
    }

    pub(super) fn cfg_ks(&self) -> Vec<usize> {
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
    pub(super) fn attn_smem(c: &Config, nt: usize, hd: usize) -> usize {
        let gqa = c.n_head / c.n_head_kv.max(1);
        gqa * hd * 4 + 2 * nt * hd * 2 + 2 * 4 * gqa * 4 + 4 * gqa * hd * 4
    }

    pub(super) fn mmv_smem(nt: usize, k: usize) -> usize {
        2 * nt.div_ceil(8) * 8 * (k / 32) * 4
    }

    pub(super) fn mv_smem(nt: usize, k: usize) -> usize {
        nt * k + 2 * nt * (k / 32) * 4
    }
}

/// Param structs passed by value to decode.cu kernels, mirrored in mod.rs.
fn decode_layouts() -> Vec<(&'static str, usize)> {
    use std::mem::size_of;
    vec![
        ("Mat", size_of::<Mat>()),
        ("Seg", size_of::<Seg>()),
        ("Pro", size_of::<Pro>()),
        ("AttnP", size_of::<AttnP>()),
        ("GdnP", size_of::<GdnP>()),
        ("ConvP", size_of::<ConvP>()),
        ("GConvP", size_of::<GConvP>()),
        ("GNormP", size_of::<GNormP>()),
        ("EmbedP", size_of::<EmbedP>()),
        ("PleP", size_of::<PleP>()),
        ("ArgP", size_of::<ArgP>()),
    ]
}
