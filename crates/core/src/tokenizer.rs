use crate::gguf::Gguf;
use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// GPT-2 byte-level BPE: bytes mapped to printable chars, regex pre-split.
    ByteLevel,
    /// SentencePiece-style BPE (Gemma 4): spaces become U+2581, merges run over whole lines of
    /// UTF-8 chars, unknown pieces fall back to <0xXX> byte tokens.
    Spm,
}

/// BPE tokenizer built from GGUF vocab + merges (byte-level or SentencePiece-style).
pub struct Tokenizer {
    mode: Mode,
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    /// (left id, right id) -> (merge rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    byte_tok: Vec<Option<u32>>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    re: Regex,
    ignore_merges: bool,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        out[b as usize] = char::from_u32(c).unwrap();
    }
    out
}

const RE_LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const RE_QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const RE_QWEN35: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const RE_LINES: &str = r"[^\n]+|[\n]+";

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let pre = g
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        let (mode, re, ignore_merges) = match (model, pre) {
            ("gemma4", _) => (Mode::Spm, RE_LINES, false),
            ("gpt2", "lfm2" | "llama3" | "llama-bpe") => (Mode::ByteLevel, RE_LLAMA3, true),
            ("gpt2", "qwen35") => (Mode::ByteLevel, RE_QWEN35, false),
            ("gpt2", _) => (Mode::ByteLevel, RE_QWEN2, false),
            _ => bail!("tokenizer model {model} not supported yet"),
        };
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .context("no tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let ids: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut merges = HashMap::new();
        if let Some(m) = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()) {
            for (rank, s) in m.iter().enumerate() {
                let Some((a, b)) = s.as_str().and_then(|s| s.split_once(' ')) else {
                    continue;
                };
                if let (Some(&ia), Some(&ib), Some(&im)) =
                    (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}")))
                {
                    merges.entry((ia, ib)).or_insert((rank as u32, im));
                }
            }
        }
        let is_special: Vec<bool> = types.iter().map(|&t| t == 3 || t == 4).collect();
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| is_special[*i] && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by_key(|(s, _)| Reverse(s.len()));
        let byte_tok = (0..256)
            .map(|b| ids.get(&format!("<0x{b:02X}>")).copied())
            .collect();
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let get = |k: &str| g.get(k).and_then(|v| v.as_u64()).map(|v| v as u32);
        let add_bos = g
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            != 0
            || mode == Mode::Spm;
        Ok(Tokenizer {
            mode,
            tokens,
            ids,
            merges,
            specials,
            is_special,
            byte_tok,
            byte_enc,
            byte_dec,
            re: Regex::new(re)?,
            ignore_merges,
            bos: get("tokenizer.ggml.bos_token_id"),
            eos: get("tokenizer.ggml.eos_token_id"),
            add_bos,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

    /// Encode with special-token parsing (chat templates contain them as text).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut hit: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if hit.is_none_or(|(hp, hs, _)| p < hp || (p == hp && s.len() > hs.len())) {
                        hit = Some((p, s, *id));
                    }
                }
            }
            match hit {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let escaped;
        let text = if self.mode == Mode::Spm {
            escaped = text.replace(' ', "\u{2581}");
            escaped.as_str()
        } else {
            text
        };
        for m in self.re.find_iter(text).flatten() {
            let word: String = match self.mode {
                Mode::ByteLevel => m
                    .as_str()
                    .bytes()
                    .map(|b| self.byte_enc[b as usize])
                    .collect(),
                Mode::Spm => m.as_str().to_string(),
            };
            let whole_newlines = self.mode == Mode::Spm && word.bytes().all(|b| b == b'\n');
            if self.ignore_merges || whole_newlines {
                if let Some(&id) = self.ids.get(&word) {
                    out.push(id);
                    continue;
                }
            }
            self.bpe(&word, out);
        }
    }

    /// Heap-ordered BPE over chars: lowest merge rank first, leftmost on ties (as llama.cpp).
    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        struct Sym {
            id: Option<u32>,
            start: usize,
            end: usize,
            prev: isize,
            next: isize,
            alive: bool,
        }
        let mut syms: Vec<Sym> = vec![];
        for (i, (b, c)) in word.char_indices().enumerate() {
            let e = b + c.len_utf8();
            syms.push(Sym {
                id: self.ids.get(&word[b..e]).copied(),
                start: b,
                end: e,
                prev: i as isize - 1,
                next: i as isize + 1,
                alive: true,
            });
        }
        if let Some(l) = syms.last_mut() {
            l.next = -1;
        }
        let mut heap = BinaryHeap::new();
        let pair = |syms: &Vec<Sym>, l: usize| -> Option<(u32, u32)> {
            let r = syms[l].next;
            if r < 0 {
                return None;
            }
            match (syms[l].id, syms[r as usize].id) {
                (Some(a), Some(b)) => self.merges.get(&(a, b)).copied(),
                _ => None,
            }
        };
        for i in 0..syms.len() {
            if let Some((rank, _)) = pair(&syms, i) {
                heap.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, l))) = heap.pop() {
            if !syms[l].alive {
                continue;
            }
            let Some((cur, merged)) = pair(&syms, l) else {
                continue;
            };
            if cur != rank {
                continue;
            }
            let r = syms[l].next as usize;
            syms[l].id = Some(merged);
            syms[l].end = syms[r].end;
            syms[l].next = syms[r].next;
            syms[r].alive = false;
            if syms[l].next >= 0 {
                let n = syms[l].next as usize;
                syms[n].prev = l as isize;
            }
            if let Some((rk, _)) = pair(&syms, l) {
                heap.push(Reverse((rk, l)));
            }
            if syms[l].prev >= 0 {
                let p = syms[l].prev as usize;
                if let Some((rk, _)) = pair(&syms, p) {
                    heap.push(Reverse((rk, p)));
                }
            }
        }
        let mut i = if syms.is_empty() { -1 } else { 0 };
        while i >= 0 {
            let s = &syms[i as usize];
            match s.id {
                Some(id) => out.push(id),
                None => {
                    for b in word[s.start..s.end].bytes() {
                        let t = match self.mode {
                            Mode::Spm => self.byte_tok[b as usize],
                            Mode::ByteLevel => self
                                .ids
                                .get(&self.byte_enc[b as usize].to_string())
                                .copied(),
                        };
                        if let Some(t) = t {
                            out.push(t);
                        }
                    }
                }
            }
            i = s.next;
        }
    }

    pub fn decode_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else {
            return vec![];
        };
        if self.is_special[id as usize] {
            return t.as_bytes().to_vec();
        }
        match self.mode {
            Mode::ByteLevel => t
                .chars()
                .filter_map(|c| self.byte_dec.get(&c).copied())
                .collect(),
            Mode::Spm => {
                if t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                        return vec![b];
                    }
                }
                t.replace('\u{2581}', " ").into_bytes()
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().flat_map(|&i| self.decode_bytes(i)).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}
