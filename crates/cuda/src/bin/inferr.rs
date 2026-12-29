use anyhow::{Context, Result};
use inferr_cuda::cuda::{CudaModel, NT_MAX, StepKind};
use inferr_cuda::{cpu_ref::CpuRef, gguf::Gguf, tokenizer::Tokenizer};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

struct Args {
    cmd: String,
    model: PathBuf,
    prompt: String,
    n: usize,
    nt: usize,
    /// wrap the prompt in the model's chat format
    chat: bool,
    /// prepend BOS to raw prompts
    bos: bool,
    /// verify widths for `spec`
    sizes: Vec<usize>,
    /// print a per-kernel profile in `gen`
    prof: bool,
}

fn parse() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let cmd = it
        .next()
        .context("usage: inferr <gen|spec|check|ref|tok|tmpl|cachetest|pathcheck|mvbench> -m model.gguf (-p text | -f file) [-n N] [--nt N] [--chat] [--bos] [--sizes 1,2,4] [--prof]")?;
    let mut a = Args {
        cmd,
        model: PathBuf::new(),
        prompt: "The capital of France is".into(),
        n: 16,
        nt: NT_MAX,
        chat: false,
        bos: false,
        sizes: vec![2, 4, 8],
        prof: false,
    };
    while let Some(k) = it.next() {
        match k.as_str() {
            "-m" => a.model = it.next().context("-m")?.into(),
            "-p" => a.prompt = it.next().context("-p")?,
            "-f" => a.prompt = std::fs::read_to_string(it.next().context("-f")?)?,
            "-n" => a.n = it.next().context("-n")?.parse()?,
            "--nt" => a.nt = it.next().context("--nt")?.parse()?,
            "--chat" => a.chat = true,
            "--bos" => a.bos = true,
            "--prof" => a.prof = true,
            "--sizes" => {
                a.sizes = it
                    .next()
                    .context("--sizes")?
                    .split(',')
                    .map(|v| v.parse())
                    .collect::<Result<_, _>>()?
            }
            _ => anyhow::bail!("unknown arg {k}"),
        }
    }
    Ok(a)
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn main() -> Result<()> {
    let a = parse()?;
    let g = Gguf::open(&a.model)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let text = if a.chat {
        let cfg = inferr_cuda::model::Config::from_gguf(&g)?;
        let chat = inferr_cuda::chat::ChatFormat::from_gguf(&g, cfg.arch, &tok)?;
        let (head, opener) = chat.render(&[("user".into(), a.prompt.clone())], false)?;
        head + &opener
    } else {
        a.prompt.clone()
    };
    let mut ids = tok.encode(&text);
    if a.bos
        && let Some(b) = tok.bos
    {
        ids.insert(0, b);
    }
    eprintln!("prompt tokens: {}", ids.len());
    match a.cmd.as_str() {
        "tok" => cmd_tok(&a, &g, &tok, &ids),
        "tmpl" => cmd_tmpl(&a, &g, &tok, &ids),
        "ref" => cmd_ref(&a, &g, &tok, &ids),
        "mvbench" => cmd_mvbench(&a, &g, &tok, &ids),
        "check" => cmd_check(&a, &g, &tok, &ids),
        "gen" => cmd_gen(&a, &g, &tok, &ids),
        "spec" => cmd_spec(&a, &g, &tok, &ids),
        "pathcheck" => cmd_pathcheck(&a, &g, &tok, &ids),
        "cachetest" => cmd_cachetest(&a, &g, &tok, &ids),
        c => anyhow::bail!("unknown command {c}"),
    }
}

/// Prints the prompt token ids.
fn cmd_tok(_a: &Args, _g: &Gguf, _tok: &Tokenizer, ids: &[u32]) -> Result<()> {
    {
        println!("{ids:?}");
    }
    Ok(())
}

/// Greedy decode on the f32 CPU reference.
fn cmd_ref(a: &Args, g: &Gguf, tok: &Tokenizer, ids: &[u32]) -> Result<()> {
    {
        let mut m = CpuRef::new(g)?;
        let mut logits = vec![];
        for &t in ids {
            logits = m.forward(t)?;
        }
        for _ in 0..a.n {
            let nt = argmax(&logits);
            print!("{}", tok.decode(&[nt]));
            std::io::stdout().flush()?;
            logits = m.forward(nt)?;
        }
        println!();
    }
    Ok(())
}

/// Matvec kernel bandwidth benchmark.
fn cmd_mvbench(a: &Args, g: &Gguf, _tok: &Tokenizer, _ids: &[u32]) -> Result<()> {
    {
        let m = CudaModel::load(g, 4096)?;
        m.mvbench(a.nt)?;
    }
    Ok(())
}

/// GPU logits vs the CPU reference on the prompt.
fn cmd_check(a: &Args, g: &Gguf, _tok: &Tokenizer, ids: &[u32]) -> Result<()> {
    {
        // compares last-token logits of a chunked GPU prefill against the CPU reference
        let m = CudaModel::load(g, 4096)?;
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let mut gpu = m.read_logits(0)?;
        if m.cfg.softcap > 0.0 {
            let cap = m.cfg.softcap;
            gpu.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        let mut r = CpuRef::new(g)?;
        let mut cpu = vec![];
        for &t in ids {
            cpu = r.forward(t)?;
        }
        let maxd = gpu
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let maxv = cpu.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let (ga, ca) = (argmax(&gpu), argmax(&cpu));
        // an argmax mismatch is only a bug if the CPU reference clearly prefers its token
        let gap = cpu[ca as usize] - cpu[ga as usize];
        println!(
            "nt={} logits max abs diff {maxd:.4} (max |logit| {maxv:.2}); argmax gpu {ga} cpu {ca} (cpu gap {gap:.3})",
            a.nt
        );
    }
    Ok(())
}

/// Prefill + decode timing on the GPU.
fn cmd_gen(a: &Args, g: &Gguf, tok: &Tokenizer, ids: &[u32]) -> Result<()> {
    {
        let t0 = Instant::now();
        let m = CudaModel::load(g, 8192)?;
        m.ensure_ctx(ids.len() + a.n + 32)?;
        eprintln!(
            "load {:.2}s, weights+state+kv {:.1} MiB",
            t0.elapsed().as_secs_f32(),
            m.model_bytes() as f64 / 1048576.0
        );
        let dec = m.graph(StepKind {
            nt: 1,
            all_logits: false,
            chain: true,
        })?;
        for n in [1, 2, 4, 8] {
            if n <= a.nt {
                m.graph(StepKind {
                    nt: n,
                    all_logits: false,
                    chain: true,
                })?;
            }
        }
        // warm-up: first use compiles/loads the prefill module and initializes cuBLAS
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let t1 = Instant::now();
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let pp = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let mut reprefill = 0.0;
        let out = if m.cfg.n_pl > 0 {
            // per-layer embedding rows come from the host, so decode is host-driven (no device feedback)
            let (out, st) = inferr_cuda::spec::generate(&m, ids, a.n, &[1], a.nt)?;
            reprefill = st.prefill_s;
            out
        } else {
            for _ in 1..a.n {
                dec.launch()?;
            }
            m.stream.synchronize()?;
            m.read_hist(ids.len(), ids.len() + a.n)?
        };
        // spec::generate prefills the prompt again inside the timed window; subtract its own timing
        let tg = t2.elapsed().as_secs_f64() - reprefill;
        println!("{}", tok.decode(&out));
        eprintln!(
            "prefill {} tok {:.1} tok/s | decode {} tok {:.1} tok/s",
            ids.len(),
            ids.len() as f64 / pp,
            a.n - 1,
            (a.n - 1) as f64 / tg
        );
        if a.prof {
            let prof = m.profile(|| m.prefill(ids, 0, a.nt))?;
            let tot: f32 = prof.iter().map(|p| p.1).sum();
            eprintln!("profile prefill {} tok:", ids.len());
            for (l, ms, n) in &prof {
                eprintln!("  {l:10} {:8.3} ms  x{n:4}  {:5.1}%", ms, ms / tot * 100.0);
            }
            eprintln!("  total eager {tot:.3} ms");
            for nt in [1usize, a.nt] {
                let kind = StepKind {
                    nt,
                    all_logits: nt > 1,
                    chain: false,
                };
                let _ = m.profile_step(kind)?;
                let prof = m.profile_step(kind)?;
                let tot: f32 = prof.iter().map(|p| p.1).sum();
                eprintln!("profile nt={nt}:");
                for (l, ms, n) in &prof {
                    eprintln!("  {l:10} {:7.3} ms  x{n:3}  {:5.1}%", ms, ms / tot * 100.0);
                }
                eprintln!("  total eager {tot:.3} ms");
            }
        }
    }
    Ok(())
}

/// Speculative vs greedy decoding (outputs must match).
fn cmd_spec(a: &Args, g: &Gguf, tok: &Tokenizer, ids: &[u32]) -> Result<()> {
    {
        let m = CudaModel::load(g, 8192)?;
        m.ensure_ctx(ids.len() + a.n + 32)?;
        let sizes = a.sizes.clone();
        for &n in &sizes {
            m.graph(StepKind {
                nt: n,
                all_logits: true,
                chain: false,
            })?;
        }
        for n in [1, 2, 4, 8, 16] {
            m.graph(StepKind {
                nt: n,
                all_logits: false,
                chain: true,
            })?;
        }
        // plain greedy baseline
        let dec = m.graph(StepKind {
            nt: 1,
            all_logits: false,
            chain: true,
        })?;
        let tp = Instant::now();
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let pf0 = tp.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let (base, base_t) = if m.cfg.n_pl > 0 {
            // Gemma 4 needs host-driven steps (per-layer rows come from the host); minus its prefill
            let (out, _) = inferr_cuda::spec::generate(&m, ids, a.n, &[1], a.nt)?;
            (out, t0.elapsed().as_secs_f64() - pf0)
        } else {
            for _ in 1..a.n {
                dec.launch()?;
            }
            m.stream.synchronize()?;
            let t = t0.elapsed().as_secs_f64();
            (m.read_hist(ids.len(), ids.len() + a.n)?, t)
        };
        m.stream.synchronize()?;
        // speculative (timing includes its own prefill, so subtract a measured prefill)
        // warm-up: first use compiles/loads the prefill module and initializes cuBLAS
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let t1 = Instant::now();
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let pf = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let (out, st) = inferr_cuda::spec::generate(&m, ids, a.n, &sizes, a.nt)?;
        let spec_t = t2.elapsed().as_secs_f64() - pf;
        println!("{}", tok.decode(&out));
        let same = out == base;
        eprintln!(
            "greedy {:.1} tok/s | spec {:.1} tok/s ({:.2}x) | steps {} accepted {}/{} drafted | identical: {same}",
            (a.n - 1) as f64 / base_t,
            a.n as f64 / spec_t,
            base_t / spec_t * a.n as f64 / (a.n - 1) as f64,
            st.steps,
            st.accepted,
            st.drafted
        );
        if !same {
            let i = out.iter().zip(&base).position(|(a, b)| a != b).unwrap_or(0);
            eprintln!(
                "first diff at {i}: spec {:?} base {:?}",
                &out[i..(i + 5).min(out.len())],
                &base[i..(i + 5).min(base.len())]
            );
            // logit gap between the two candidates at the divergence point (single-token path)
            let mut ctx = ids.to_vec();
            ctx.extend_from_slice(&base[..i]);
            m.prefill(&ctx, 0, 1)?;
            m.stream.synchronize()?;
            let lg = m.read_logits(0)?;
            let (a1, b1) = (lg[base[i] as usize], lg[out[i] as usize]);
            let mut s2 = lg.clone();
            s2.sort_by(|a, b| b.total_cmp(a));
            eprintln!(
                "logit base-choice {a1:.4} spec-choice {b1:.4} gap {:.4} (top1 {:.3} top2 {:.3})",
                a1 - b1,
                s2[0],
                s2[1]
            );
        }
    }
    Ok(())
}

/// GEMM prefill vs graph prefill logits.
fn cmd_pathcheck(a: &Args, g: &Gguf, _tok: &Tokenizer, ids: &[u32]) -> Result<()> {
    {
        // GEMM prefill vs graph prefill (already checked against the CPU reference) on the GPU
        let m = CudaModel::load(g, 8192)?;
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let big = m.read_logits(0)?;
        m.set_gemm(false);
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let small = m.read_logits(0)?;
        m.set_gemm(true);
        let d = big
            .iter()
            .zip(&small)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let mx = small.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let (ab, asm) = (argmax(&big), argmax(&small));
        // a flip only matters if the graph path clearly prefers its token
        let gap = small[asm as usize] - small[ab as usize];
        println!(
            "gemm vs graph prefill: logits max diff {d:.4} (max |logit| {mx:.2}); argmax {ab} vs {asm} (gap {gap:.3})"
        );
    }
    Ok(())
}

/// Prompt-cache snapshot/restore timing and exactness.
fn cmd_cachetest(a: &Args, g: &Gguf, _tok: &Tokenizer, ids: &[u32]) -> Result<()> {
    {
        // restore must reproduce the exact state: same suffix path, bit-identical logits
        let m = CudaModel::load(g, 8192)?;
        let split = ids.len() - 40;
        m.prefill_bulk(&ids[..split], 0)?;
        m.stream.synchronize()?;
        let t = Instant::now();
        let snap = m.snapshot(&ids[..split])?;
        let ts = t.elapsed().as_secs_f64();
        m.prefill(&ids[split..], split, a.nt)?;
        m.stream.synchronize()?;
        let la = m.read_logits(0)?;
        let junk: Vec<u32> = ids.iter().rev().take(300).copied().collect();
        m.prefill(&junk, 0, a.nt)?;
        m.stream.synchronize()?;
        let t = Instant::now();
        m.restore(&snap)?;
        let tr = t.elapsed().as_secs_f64();
        m.prefill(&ids[split..], split, a.nt)?;
        m.stream.synchronize()?;
        let lb = m.read_logits(0)?;
        let d = la
            .iter()
            .zip(&lb)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let t = Instant::now();
        m.prefill(ids, 0, a.nt)?;
        m.stream.synchronize()?;
        let tf = t.elapsed().as_secs_f64();
        println!(
            "snapshot {:.1} MiB in {:.1} ms, restore {:.1} ms, full prefill {:.1} ms; logits max diff {d}",
            snap.bytes() as f64 / 1048576.0,
            ts * 1e3,
            tr * 1e3,
            tf * 1e3
        );
    }
    Ok(())
}

/// Built-in chat format vs the GGUF's own template on a sample conversation.
fn cmd_tmpl(a: &Args, g: &Gguf, tok: &Tokenizer, _ids: &[u32]) -> Result<()> {
    let arch = inferr_cuda::model::Config::from_gguf(g)?.arch;
    let msgs: Vec<(String, String)> = vec![
        ("system".into(), "Be brief.".into()),
        ("user".into(), a.prompt.clone()),
        ("assistant".into(), "Paris.".into()),
        ("user".into(), "And Japan?".into()),
    ];
    let (bh, bo) = inferr_cuda::chat::builtin(arch, &msgs, false);
    unsafe { std::env::set_var("INFERR_CHAT_TEMPLATE", "gguf") };
    let gguf = inferr_cuda::chat::ChatFormat::from_gguf(g, arch, tok)?;
    let (jh, jo) = gguf.render(&msgs, false)?;
    let same = bh.clone() + &bo == jh.clone() + &jo;
    println!(
        "--- built-in
{bh}{bo}
--- gguf template
{jh}{jo}
--- identical: {same}"
    );
    Ok(())
}
