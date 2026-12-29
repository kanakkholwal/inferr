//! Tokenizer parity with llama.cpp: fixtures are `llama-tokenize --ids --no-bos` output.
//! Needs the model files; set INFERR_MODELS (defaults to the airlock models folder) or the
//! test reports what it skipped.

use inferr_core::{gguf::Gguf, tokenizer::Tokenizer};
use std::path::PathBuf;

fn models_dir() -> PathBuf {
    std::env::var_os("INFERR_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("APPDATA").unwrap_or_default())
                .join("com.nexonauts.airlock/models/llm")
        })
}

#[test]
fn matches_llama_tokenize() {
    let fixtures: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/tokenizer.json")).expect("fixture json");
    let mut checked = 0;
    for (file, cases) in fixtures.as_object().unwrap() {
        let path = models_dir().join(file);
        if !path.exists() {
            eprintln!("skipping {file}: not found in {}", models_dir().display());
            continue;
        }
        let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        for case in cases.as_array().unwrap() {
            let text = case[0].as_str().unwrap();
            let want: Vec<u32> = case[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(tok.encode(text), want, "{file}: {text:?}");
            checked += 1;
        }
    }
    eprintln!("{checked} tokenizer cases matched llama.cpp");
}
