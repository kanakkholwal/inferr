use crate::cuda::{CudaModel, NT_MAX, Snapshot, StepKind};
use crate::model::Arch;
use crate::spec::NgramDraft;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// n-gram speculative decoding (greedy only; exact up to numerical near-ties)
    pub spec: bool,
    pub seed: u64,
    /// prompt positions worth a prompt-cache snapshot (e.g. end of the system message)
    pub cache_points: Vec<usize>,
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            max_tokens: 512,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 40,
            spec: true,
            seed: 0x9e3779b97f4a7c15,
            cache_points: vec![],
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    /// tokens restored from a prompt-cache snapshot (subset of reused_tokens)
    pub cached_tokens: usize,
    pub gen_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub steps: usize,
}

/// Request-level generation: prompt-prefix reuse, greedy + n-gram speculation, or sampling.
pub struct Engine {
    pub m: CudaModel,
    /// tokens whose effect is committed in device state, in order from position 0
    ctx: Vec<u32>,
    stops: Vec<u32>,
    sizes: Vec<usize>,
    /// prompt cache in host RAM: (snapshot, last use), LRU-evicted past `cache_cap` bytes
    cache: Vec<(Snapshot, u64)>,
    cache_cap: usize,
    clock: u64,
}

impl Engine {
    pub fn new(m: CudaModel, tok: &Tokenizer) -> Result<Self> {
        let mut stops: Vec<u32> = tok.eos.into_iter().collect();
        for s in ["<|im_end|>", "<|endoftext|>", "<|end|>", "<turn|>"] {
            if let Some(id) = tok.token_id(s) {
                stops.push(id);
            }
        }
        let sizes = vec![1, 2, 4, 8];
        // build graphs up front so the first request doesn't pay capture latency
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
        let mb: usize = std::env::var("INFERR_CACHE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        Ok(Engine {
            m,
            ctx: vec![],
            stops,
            sizes,
            cache: vec![],
            cache_cap: mb << 20,
            clock: 0,
        })
    }

    /// Rendered messages without the generation opener; a prefix of `chat_prompt` for the same
    /// messages, so its token count marks a cacheable boundary (e.g. end of the system message).
    pub fn chat_head(&self, msgs: &[(String, String)], thinking: bool) -> String {
        self.render(msgs, thinking).0
    }

    /// Chat prompt for the supported model families (ChatML for LFM3/Qwen3.5, turns for Gemma 4).
    pub fn chat_prompt(&self, msgs: &[(String, String)], thinking: bool) -> String {
        let (head, opener) = self.render(msgs, thinking);
        head + &opener
    }

    fn render(&self, msgs: &[(String, String)], thinking: bool) -> (String, String) {
        chat_template(self.m.cfg.arch, msgs, thinking)
    }

    fn cache_put(&mut self, snap: Snapshot) {
        if snap.bytes() > self.cache_cap {
            return;
        }
        self.clock += 1;
        self.cache.push((snap, self.clock));
        while self.cache.iter().map(|(s, _)| s.bytes()).sum::<usize>() > self.cache_cap {
            let lru = self
                .cache
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, t))| *t)
                .map(|(i, _)| i)
                .unwrap();
            self.cache.remove(lru);
        }
    }

    /// Runs tiny generations through both prefill paths so the first real request isn't cold.
    pub fn warm_up(&mut self) -> Result<()> {
        let p = GenParams {
            max_tokens: 4,
            spec: true,
            ..Default::default()
        };
        let short: Vec<u32> = (0..8).map(|i| 100 + i).collect();
        let long: Vec<u32> = (0..48).map(|i| 200 + i).collect();
        self.generate(&short, &p, |_| true)?;
        self.generate(&long, &p, |_| true)?;
        self.ctx.clear();
        self.cache.clear();
        Ok(())
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        p: &GenParams,
        mut on_tok: impl FnMut(u32) -> bool,
    ) -> Result<GenStats> {
        let mut st = GenStats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        // continue from committed state when the prompt extends it (chat turns), else restore the
        // longest cached prefix
        let mut start = if !self.ctx.is_empty()
            && self.ctx.len() < prompt.len()
            && prompt.starts_with(&self.ctx)
        {
            self.ctx.len()
        } else {
            0
        };
        if start == 0 {
            let best = self
                .cache
                .iter()
                .enumerate()
                .filter(|(_, (s, _))| {
                    s.tokens.len() < prompt.len() && prompt.starts_with(&s.tokens)
                })
                .max_by_key(|(_, (s, _))| s.tokens.len())
                .map(|(i, _)| i);
            if let Some(i) = best {
                self.clock += 1;
                self.cache[i].1 = self.clock;
                self.m.restore(&self.cache[i].0)?;
                start = self.cache[i].0.tokens.len();
                st.cached_tokens = start;
            }
        }
        st.reused_tokens = start;
        // snapshot at caller boundaries and at the end of the bulk (GEMM) part of long prompts
        // Gemma 4 has no GEMM prefill yet, which snapshots need
        let mut points: Vec<usize> = if self.m.cfg.n_pl > 0 {
            vec![]
        } else {
            p.cache_points
                .iter()
                .copied()
                .filter(|&b| b > start && b + NT_MAX <= prompt.len())
                .collect()
        };
        let bulk_end = prompt.len() - NT_MAX.min(prompt.len());
        if bulk_end > start + 2 * NT_MAX && self.m.cfg.n_pl == 0 {
            points.push(bulk_end);
        }
        points.sort();
        points.dedup();
        for b in points {
            self.m.prefill_bulk(&prompt[start..b], start)?;
            start = b;
            if !self.cache.iter().any(|(s, _)| s.tokens == prompt[..b]) {
                let snap = self.m.snapshot(&prompt[..b])?;
                self.cache_put(snap);
            }
        }
        let m = &self.m;
        m.prefill(&prompt[start..], start, NT_MAX)?;
        let mut pos = prompt.len();
        let mut rng = p.seed;
        let greedy = p.temperature <= 0.0;
        let softcap = m.cfg.softcap;
        let mut last = if greedy {
            m.read_hist(pos, pos + 1)?[0]
        } else {
            sample(&capped(m.read_logits(0)?, softcap), p, &mut rng)
        };
        st.prefill_s = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut ctx: Vec<u32> = prompt.to_vec();
        let mut dr = NgramDraft::new(4);
        if greedy && p.spec {
            for i in 1..=ctx.len() {
                dr.push(&ctx[..i]);
            }
        }
        let max_draft = self.sizes.last().copied().unwrap_or(1) - 1;
        let mut emitted = 0usize;
        // GDN commit count for the previous host-driven step, uploaded with the next step's inputs
        let mut pending: Option<usize> = None;
        'outer: loop {
            emitted += 1;
            let stop = self.stops.contains(&last);
            if !stop && !on_tok(last) {
                break;
            }
            if stop || emitted >= p.max_tokens || pos + NT_MAX + 1 >= m.max_ctx {
                break;
            }
            ctx.push(last);
            if greedy && p.spec {
                dr.push(&ctx);
            }
            let draft = if greedy && p.spec {
                dr.draft(&ctx, max_draft.min(p.max_tokens - emitted))
            } else {
                vec![]
            };
            let n = self
                .sizes
                .iter()
                .copied()
                .find(|&s| s > draft.len())
                .unwrap_or(1);
            let mut toks = vec![last];
            toks.extend_from_slice(&draft[..draft.len().min(n - 1)]);
            while toks.len() < n {
                toks.push(*toks.last().unwrap());
            }
            m.ensure_ctx(pos + n + 1)?;
            m.set_step(pos, pending.take(), &toks)?;
            m.graph(StepKind {
                nt: n,
                all_logits: true,
                chain: false,
            })?
            .launch()?;
            st.steps += 1;
            if !greedy {
                let lg = capped(m.read_logits(0)?, softcap);
                pending = Some(1);
                pos += 1;
                last = sample(&lg, p, &mut rng);
                continue;
            }
            let pred = m.read_out(n)?;
            let mut j = 0;
            while j + 1 < n && pred[j] == toks[j + 1] {
                j += 1;
            }
            pending = Some(j + 1);
            pos += j + 1;
            for &t in &toks[1..=j] {
                emitted += 1;
                if self.stops.contains(&t) || !on_tok(t) {
                    // state already holds tokens past t; drop reuse for safety
                    ctx.clear();
                    break 'outer;
                }
                ctx.push(t);
                dr.push(&ctx);
                if emitted >= p.max_tokens {
                    ctx.clear();
                    break 'outer;
                }
            }
            last = pred[j];
        }
        if let Some(c) = pending {
            m.set_commit(c)?;
        }
        st.gen_tokens = emitted;
        st.decode_s = t1.elapsed().as_secs_f64();
        // device state now covers ctx (the final emitted token was never fed)
        self.ctx = ctx;
        Ok(st)
    }
}

/// Gemma final-logit softcapping (monotonic, so greedy paths skip it).
fn capped(mut lg: Vec<f32>, cap: f32) -> Vec<f32> {
    if cap > 0.0 {
        lg.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
    }
    lg
}

fn sample(logits: &[f32], p: &GenParams, rng: &mut u64) -> u32 {
    let k = p.top_k.clamp(1, logits.len());
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |&a, &b| {
            logits[b as usize].total_cmp(&logits[a as usize])
        });
        idx.truncate(k);
    }
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    let mx = logits[idx[0] as usize];
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i as usize] - mx) / p.temperature).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    let mut cum = 0.0;
    let mut cut = probs.len();
    for (i, pr) in probs.iter_mut().enumerate() {
        *pr /= sum;
        cum += *pr;
        if cum >= p.top_p {
            cut = i + 1;
            break;
        }
    }
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let r = (*rng >> 40) as f32 / (1u64 << 24) as f32 * probs[..cut].iter().sum::<f32>();
    let mut acc = 0.0;
    for i in 0..cut {
        acc += probs[i];
        if r < acc {
            return idx[i];
        }
    }
    idx[cut - 1]
}

/// (rendered messages, generation opener) for a model family. History assistant turns repeat the
/// opener's think block so the next request's prompt extends the cached tokens and skips re-prefill.
pub fn chat_template(arch: Arch, msgs: &[(String, String)], thinking: bool) -> (String, String) {
    let mut s = String::new();
    if arch == Arch::Gemma4 {
        s.push_str("<bos>");
        for (role, content) in msgs {
            let role = if role == "assistant" {
                "model"
            } else {
                role.as_str()
            };
            s.push_str(&format!(
                "<|turn>{role}
{content}<turn|>
"
            ));
        }
        return (
            s,
            "<|turn>model
"
            .into(),
        );
    }
    if arch == Arch::Lfm3 {
        s.push_str("<|startoftext|>");
    }
    let think = match (arch, thinking) {
        (Arch::Qwen35, false) => {
            "<think>

</think>

"
        }
        (Arch::Lfm3, false) => "<think></think>",
        (Arch::Lfm3, true) => "<think>",
        _ => "",
    };
    for (role, content) in msgs {
        let pre = if role == "assistant" && !thinking {
            think
        } else {
            ""
        };
        s.push_str(&format!(
            "<|im_start|>{role}
{pre}{content}<|im_end|>
"
        ));
    }
    (
        s,
        format!(
            "<|im_start|>assistant
{think}"
        ),
    )
}
