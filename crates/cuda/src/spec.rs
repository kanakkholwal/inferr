use crate::cuda::{CudaModel, StepKind};
use anyhow::Result;
use std::collections::HashMap;

/// Suffix-match drafter over the whole context: indexes every n-gram (n = 1..=N) to its latest end.
pub struct NgramDraft {
    n_max: usize,
    index: HashMap<(usize, u64), usize>,
}

fn key(toks: &[u32]) -> u64 {
    toks.iter().fold(0xcbf29ce484222325u64, |h, &t| {
        (h ^ t as u64).wrapping_mul(0x100000001b3)
    })
}

impl NgramDraft {
    pub fn new(n_max: usize) -> Self {
        NgramDraft {
            n_max,
            index: HashMap::new(),
        }
    }

    /// Register position `i` (token ctx[i] just appended) for all n-grams ending at i - 1,
    /// so a later match of that n-gram drafts ctx[i..].
    pub fn push(&mut self, ctx: &[u32]) {
        let i = ctx.len() - 1;
        for n in 1..=self.n_max.min(i) {
            self.index.insert((n, key(&ctx[i - n..i])), i);
        }
    }

    /// Longest-suffix match first; returns up to `max` continuation tokens.
    pub fn draft(&self, ctx: &[u32], max: usize) -> Vec<u32> {
        for n in (1..=self.n_max.min(ctx.len())).rev() {
            if let Some(&start) = self.index.get(&(n, key(&ctx[ctx.len() - n..]))) {
                // n = 1 matches are noisy; require at least 2 tokens of context agreement
                if n < 2 && ctx.len() > 2 {
                    continue;
                }
                let end = (start + max).min(ctx.len());
                if start < end {
                    return ctx[start..end].to_vec();
                }
            }
        }
        vec![]
    }
}

#[derive(Default, Debug)]
pub struct SpecStats {
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// seconds spent on the prompt prefill (up to the first token being read back)
    pub prefill_s: f64,
}

/// Greedy speculative decoding with the n-gram drafter: matches plain greedy except at numerical
/// near-ties where the multi-token verify kernel rounds differently. `sizes`: compiled verify widths.
pub fn generate(
    m: &CudaModel,
    prompt: &[u32],
    n_new: usize,
    sizes: &[usize],
    prefill_nt: usize,
) -> Result<(Vec<u32>, SpecStats)> {
    let mut st = SpecStats::default();
    let mut ctx: Vec<u32> = prompt.to_vec();
    let mut dr = NgramDraft::new(4);
    for i in 1..=ctx.len() {
        dr.push(&ctx[..i]);
    }
    let t0 = std::time::Instant::now();
    m.prefill(prompt, 0, prefill_nt)?;
    let mut last = m.read_hist(prompt.len(), prompt.len() + 1)?[0];
    st.prefill_s = t0.elapsed().as_secs_f64();
    let mut pos = prompt.len();
    let max_draft = sizes.last().copied().unwrap_or(1) - 1;
    let mut out = vec![];
    let mut pending: Option<usize> = None;
    while out.len() < n_new {
        out.push(last);
        ctx.push(last);
        dr.push(&ctx);
        if out.len() >= n_new {
            break;
        }
        let draft = dr.draft(&ctx, max_draft.min(n_new - out.len()));
        let n = sizes
            .iter()
            .copied()
            .find(|&s| s > draft.len())
            .unwrap_or(1);
        let mut toks = vec![last];
        toks.extend_from_slice(&draft[..draft.len().min(n - 1)]);
        while toks.len() < n {
            // pad with a cheap guess; rejected pads cost nothing extra at this width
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
        let pred = m.read_out(n)?;
        st.steps += 1;
        st.drafted += n - 1;
        let mut j = 0;
        while j + 1 < n && pred[j] == toks[j + 1] {
            j += 1;
        }
        st.accepted += j;
        for &t in &toks[1..=j] {
            out.push(t);
            ctx.push(t);
            dr.push(&ctx);
        }
        pos += j + 1;
        last = pred[j];
        // keep only the accepted prefix of this step in recurrent (GDN) state
        pending = Some(j + 1);
    }
    if let Some(c) = pending {
        m.set_commit(c)?;
    }
    out.truncate(n_new);
    Ok((out, st))
}

#[cfg(test)]
mod tests {
    use super::NgramDraft;

    fn feed(toks: &[u32]) -> NgramDraft {
        let mut d = NgramDraft::new(4);
        for i in 1..=toks.len() {
            d.push(&toks[..i]);
        }
        d
    }

    #[test]
    fn drafts_the_continuation_of_a_repeated_phrase() {
        // "a b c d e ... a b" should draft "c d e"
        let ctx = [1, 2, 3, 4, 5, 9, 9, 1, 2];
        assert_eq!(feed(&ctx).draft(&ctx, 3), vec![3, 4, 5]);
    }

    #[test]
    fn no_draft_without_a_two_token_match() {
        let ctx = [1, 2, 3, 4, 7, 3];
        assert!(feed(&ctx).draft(&ctx, 3).is_empty());
    }

    #[test]
    fn draft_never_reads_past_the_context() {
        let ctx = [5, 6, 5, 6];
        let d = feed(&ctx).draft(&ctx, 8);
        assert!(d.len() <= 2 && !d.is_empty(), "{d:?}");
    }
}
