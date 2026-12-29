use crate::gguf::Gguf;
use crate::model::Arch;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result};
use minijinja::{Environment, context};

/// How a model's chat prompt is rendered.
pub enum ChatFormat {
    /// Hand-written for the supported families; keeps the think block in history turns so a
    /// follow-up prompt extends the cached tokens (official templates often strip it).
    Builtin(Arch),
    /// The GGUF's own `tokenizer.chat_template` (Jinja), for families without a built-in.
    Jinja {
        env: Box<Environment<'static>>,
        bos: String,
        eos: String,
    },
}

impl ChatFormat {
    /// Built-in when the family has one, unless `INFERR_CHAT_TEMPLATE=gguf` asks for the file's.
    pub fn from_gguf(g: &Gguf, arch: Arch, tok: &Tokenizer) -> Result<Self> {
        let want_gguf = std::env::var("INFERR_CHAT_TEMPLATE").is_ok_and(|v| v == "gguf");
        if !want_gguf && has_builtin(arch) {
            return Ok(ChatFormat::Builtin(arch));
        }
        let src = g
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .context("model has no built-in chat format and no tokenizer.chat_template")?
            .to_string();
        let name = |id: Option<u32>| id.map(|i| tok.decode(&[i])).unwrap_or_default();
        Ok(ChatFormat::Jinja {
            env: Box::new(jinja_env(src)?),
            bos: name(tok.bos),
            eos: name(tok.eos),
        })
    }

    /// (rendered history, generation opener); their concatenation is the prompt.
    pub fn render(&self, msgs: &[(String, String)], thinking: bool) -> Result<(String, String)> {
        match self {
            ChatFormat::Builtin(arch) => Ok(builtin(*arch, msgs, thinking)),
            ChatFormat::Jinja { env, bos, eos } => {
                let messages: Vec<_> = msgs
                    .iter()
                    .map(|(r, c)| context! { role => r, content => c })
                    .collect();
                let t = env.get_template("chat")?;
                let run = |add_gen: bool| {
                    t.render(context! {
                        messages => messages.clone(), add_generation_prompt => add_gen, bos_token => bos,
                        eos_token => eos, enable_thinking => thinking,
                    })
                };
                let (head, full) = (run(false)?, run(true)?);
                Ok(match full.strip_prefix(head.as_str()) {
                    Some(opener) => (head.clone(), opener.to_string()),
                    None => (full, String::new()),
                })
            }
        }
    }
}

fn has_builtin(arch: Arch) -> bool {
    matches!(arch, Arch::Lfm3 | Arch::Qwen35 | Arch::Gemma4)
}

fn jinja_env(src: String) -> Result<Environment<'static>> {
    // `{% generation %}` is an HF extension marking assistant spans for training; it renders nothing
    let tag = regex_lite::Regex::new(r"\{%-?\s*(end)?generation\s*-?%\}").unwrap();
    let src = tag.replace_all(&src, "").into_owned();
    let mut env = Environment::new();
    // HF templates call Python string methods (.strip(), .startswith(), ...)
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_function("strftime_now", |_fmt: String| "2026-01-01".to_string());
    env.add_template_owned("chat", src)?;
    Ok(env)
}

/// (rendered messages, generation opener) for a model family. History assistant turns repeat the
/// opener's think block so the next request's prompt extends the cached tokens and skips re-prefill.
pub fn builtin(arch: Arch, msgs: &[(String, String)], thinking: bool) -> (String, String) {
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
