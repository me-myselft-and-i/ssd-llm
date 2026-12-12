//! GPT-2 style byte-level BPE (`tokenizer.ggml.model = "gpt2"`), as used by
//! Qwen and many other model families.
//!
//! Encoding: special tokens (control and user-defined, e.g. `<|im_start|>`)
//! are matched verbatim first. The text between them is split by the
//! model's pre-tokenizer, each piece's UTF-8 bytes are mapped to printable
//! characters (the GPT-2 byte table), and merges are applied by rank.

use crate::model::gguf::MetadataValue;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;

/// GGUF token types that are never produced by BPE merges.
const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;

pub struct ByteBpeTokenizer {
    id_to_token: Vec<String>,
    /// (left, right) → (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens matched verbatim in the input, longest first.
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    byte_to_id: [u32; 256],
    char_to_byte: HashMap<char, u8>,
    pub eos_id: u32,
}

impl ByteBpeTokenizer {
    /// Build from GGUF tokenizer metadata. Only the `qwen2` pre-tokenizer is
    /// implemented.
    pub fn from_metadata(meta: &HashMap<String, MetadataValue>) -> Result<Self> {
        let model = meta.get("tokenizer.ggml.model").and_then(|v| v.as_string());
        if model != Some("gpt2") {
            bail!("tokenizer model {model:?} is not byte-level BPE (gpt2)");
        }
        let pre = meta
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_string())
            .unwrap_or("default");
        if pre != "qwen2" {
            bail!("pre-tokenizer '{pre}' is not supported (only qwen2)");
        }
        let strings = |key: &str| -> Result<Vec<String>> {
            match meta.get(key) {
                Some(MetadataValue::Array(a)) => Ok(a
                    .iter()
                    .map(|v| v.as_string().unwrap_or_default().to_string())
                    .collect()),
                _ => bail!("GGUF metadata has no {key}"),
            }
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types: Vec<i64> = match meta.get("tokenizer.ggml.token_type") {
            Some(MetadataValue::Array(a)) => a.iter().map(metadata_int).collect(),
            _ => vec![1; tokens.len()],
        };
        let eos_id = meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .context("GGUF metadata has no tokenizer.ggml.eos_token_id")?;
        Self::new(tokens, &types, &merges, eos_id)
    }

    fn new(tokens: Vec<String>, types: &[i64], merges: &[String], eos_id: u32) -> Result<Self> {
        let token_to_id: HashMap<&str, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.as_str(), i as u32))
            .collect();

        let byte_chars = byte_to_char_table();
        let mut byte_to_id = [0u32; 256];
        for (b, c) in byte_chars.iter().enumerate() {
            byte_to_id[b] = *token_to_id
                .get(c.to_string().as_str())
                .with_context(|| format!("vocabulary has no token for byte {b:#04x}"))?;
        }
        let char_to_byte = byte_chars
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();

        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let Some((l, r)) = m.split_once(' ') else {
                continue;
            };
            let merged = format!("{l}{r}");
            if let (Some(&l), Some(&r), Some(&m)) = (
                token_to_id.get(l),
                token_to_id.get(r),
                token_to_id.get(merged.as_str()),
            ) {
                merge_map.entry((l, r)).or_insert((rank as u32, m));
            }
        }

        let is_special: Vec<bool> = (0..tokens.len())
            .map(|i| {
                matches!(
                    types.get(i),
                    Some(&TOKEN_TYPE_CONTROL) | Some(&TOKEN_TYPE_USER_DEFINED)
                )
            })
            .collect();
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|&(i, t)| is_special[i] && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));

        Ok(Self {
            id_to_token: tokens,
            merges: merge_map,
            specials,
            is_special,
            byte_to_id,
            char_to_byte,
            eos_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Id of a token given its exact text, e.g. `<|im_end|>`.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.specials
            .iter()
            .find(|(t, _)| t == text)
            .map(|&(_, id)| id)
            .or_else(|| {
                self.id_to_token
                    .iter()
                    .position(|t| t == text)
                    .map(|i| i as u32)
            })
    }

    /// Encode `text`, recognizing special tokens written in it.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // The earliest special token in `rest` (longest wins on a tie).
            let next = self
                .specials
                .iter()
                .filter_map(|(t, id)| rest.find(t.as_str()).map(|at| (at, t.len(), *id)))
                .min_by_key(|&(at, len, _)| (at, std::cmp::Reverse(len)));
            let (plain, special) = match next {
                Some((at, len, id)) => (&rest[..at], Some((len, id, at))),
                None => (rest, None),
            };
            for piece in split_qwen2(plain) {
                self.bpe(piece.as_bytes(), &mut ids);
            }
            match special {
                Some((len, id, at)) => {
                    ids.push(id);
                    rest = &rest[at + len..];
                }
                None => break,
            }
        }
        ids
    }

    fn bpe(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut syms: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        // Repeatedly apply the lowest-ranked merge, leftmost first.
        loop {
            let best = syms
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(r, m)| (r, i, m)))
                .min_by_key(|&(r, i, _)| (r, i));
            let Some((_, i, merged)) = best else { break };
            syms[i] = merged;
            syms.remove(i + 1);
        }
        out.extend(syms);
    }

    /// The raw bytes a token stands for. Special tokens decode to their text.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return Vec::new();
        };
        if self.is_special[id as usize] {
            return tok.as_bytes().to_vec();
        }
        let mut out = Vec::with_capacity(tok.len());
        for c in tok.chars() {
            match self.char_to_byte.get(&c) {
                Some(&b) => out.push(b),
                None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn metadata_int(v: &MetadataValue) -> i64 {
    match *v {
        MetadataValue::Int32(x) => x as i64,
        MetadataValue::UInt32(x) => x as i64,
        MetadataValue::Int64(x) => x,
        MetadataValue::UInt64(x) => x as i64,
        MetadataValue::Int8(x) => x as i64,
        MetadataValue::UInt8(x) => x as i64,
        MetadataValue::Int16(x) => x as i64,
        MetadataValue::UInt16(x) => x as i64,
        _ => 1,
    }
}

/// Turns streamed token bytes into text, holding back an incomplete UTF-8
/// sequence until the token that completes it arrives.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            // An error with no length is a truncated sequence at the end:
            // keep it for the next token. Anything else is invalid and is
            // emitted lossily.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.pending.len(),
        };
        let text = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        text
    }
}

/// The GPT-2 byte → character table: printable bytes map to themselves, the
/// rest to code points from U+0100 upwards.
fn byte_to_char_table() -> [char; 256] {
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for (b, slot) in table.iter_mut().enumerate() {
        let b = b as u32;
        let cp = if printable(b) {
            b
        } else {
            next += 1;
            next - 1
        };
        *slot = char::from_u32(cp).expect("valid code point");
    }
    table
}

/// Qwen2 pre-tokenizer, a port of llama.cpp's hand-written matcher for
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// (the regex needs look-ahead, which the `regex` crate lacks).
pub fn split_qwen2(text: &str) -> Vec<&str> {
    let cps: Vec<(usize, char)> = text.char_indices().collect();
    let n = cps.len();
    let get = |i: usize| cps.get(i).map(|&(_, c)| c);
    let letter = |c: Option<char>| c.is_some_and(char::is_alphabetic);
    let number = |c: Option<char>| c.is_some_and(char::is_numeric);
    let space = |c: Option<char>| c.is_some_and(char::is_whitespace);
    let other = |c: Option<char>| c.is_some() && !(space(c) || letter(c) || number(c));
    let lower = |c: char| c.to_lowercase().next().unwrap_or(c);

    let mut ends = Vec::new();
    let mut pos = 0;
    while pos < n {
        let c = cps[pos].1;
        let start = pos;

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && pos + 1 < n {
            let c1 = lower(cps[pos + 1].1);
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pos += 2;
            } else if pos + 2 < n
                && matches!(
                    (c1, lower(cps[pos + 2].1)),
                    ('r', 'e') | ('v', 'e') | ('l', 'l')
                )
            {
                pos += 3;
            }
            if pos != start {
                ends.push(pos);
                continue;
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(c == '\r' || c == '\n' || number(Some(c))) && (letter(Some(c)) || letter(get(pos + 1)))
        {
            pos += 1;
            while letter(get(pos)) {
                pos += 1;
            }
            ends.push(pos);
            continue;
        }

        // \p{N}
        if number(Some(c)) {
            pos += 1;
            ends.push(pos);
            continue;
        }

        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        if other(if c == ' ' { get(pos + 1) } else { Some(c) }) {
            if c == ' ' {
                pos += 1;
            }
            while other(get(pos)) {
                pos += 1;
            }
            while matches!(get(pos), Some('\r' | '\n')) {
                pos += 1;
            }
            ends.push(pos);
            continue;
        }

        let mut n_ws = 0;
        let mut last_newline_end = 0;
        while space(get(pos + n_ws)) {
            if matches!(get(pos + n_ws), Some('\r' | '\n')) {
                last_newline_end = pos + n_ws + 1;
            }
            n_ws += 1;
        }
        pos = if last_newline_end > 0 {
            // \s*[\r\n]+
            last_newline_end
        } else if n_ws > 1 && pos + n_ws < n {
            // \s+(?!\S): leave the last space to prefix the next word
            pos + n_ws - 1
        } else if n_ws > 0 {
            // \s+
            pos + n_ws
        } else {
            pos + 1
        };
        ends.push(pos);
    }

    let byte_at = |i: usize| cps.get(i).map_or(text.len(), |&(b, _)| b);
    let mut start = 0;
    ends.into_iter()
        .map(|e| {
            let s = &text[byte_at(start)..byte_at(e)];
            start = e;
            s
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_table_is_a_bijection_with_printable_identity() {
        let t = byte_to_char_table();
        let unique: std::collections::HashSet<char> = t.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(t[b' ' as usize], 'Ġ'); // U+0120, the well-known GPT-2 space
        assert_eq!(t[b'\n' as usize], 'Ċ'); // U+010A
    }

    #[test]
    fn test_split_qwen2_matches_regex_semantics() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            (
                "I'm here, they'LL go",
                &["I", "'m", " here", ",", " they", "'LL", " go"],
            ),
            ("x = 123;", &["x", " =", " ", "1", "2", "3", ";"]),
            ("a  b", &["a", " ", " b"]),
            ("line1\n\n  next", &["line", "1", "\n\n", " ", " next"]),
            ("end  ", &["end", "  "]),
            ("fn(){}\r\n", &["fn", "(){}\r\n"]),
            ("héllo 世界", &["héllo", " 世界"]),
            (" !!", &[" !!"]),
        ];
        for (text, want) in cases {
            assert_eq!(split_qwen2(text), *want, "splitting {text:?}");
        }
    }

    #[test]
    fn test_split_covers_input_exactly() {
        let text = "def f(x):\n    return x**2  # ok\n\n\tdone 'quoted' ünïcode 42";
        assert_eq!(split_qwen2(text).concat(), text);
    }

    /// A small vocabulary: every byte, a few merges, and two special tokens.
    fn tiny() -> ByteBpeTokenizer {
        let table = byte_to_char_table();
        let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
        let mut types = vec![1i64; 256];
        for t in ["he", "ll", "hell", "hello", "Ġw", "Ġwo"] {
            tokens.push(t.to_string());
            types.push(1);
        }
        for t in ["<|im_start|>", "<|im_end|>"] {
            tokens.push(t.to_string());
            types.push(TOKEN_TYPE_CONTROL);
        }
        let merges: Vec<String> = ["h e", "l l", "he ll", "hell o", "Ġ w", "Ġw o"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        ByteBpeTokenizer::new(tokens, &types, &merges, 263).unwrap()
    }

    #[test]
    fn test_bpe_merges_by_rank_and_falls_back_to_bytes() {
        let tok = tiny();
        let ids = tok.encode("hello wo!");
        let pieces: Vec<String> = ids
            .iter()
            .map(|&i| String::from_utf8(tok.token_bytes(i)).unwrap())
            .collect();
        assert_eq!(pieces, ["hello", " wo", "!"]);
        assert_eq!(tok.decode(&ids), "hello wo!");
    }

    #[test]
    fn test_special_tokens_are_matched_verbatim() {
        let tok = tiny();
        let start = tok.token_id("<|im_start|>").unwrap();
        let end = tok.token_id("<|im_end|>").unwrap();
        let ids = tok.encode("<|im_start|>hello<|im_end|>\n");
        assert_eq!(ids.first(), Some(&start));
        assert!(ids.contains(&end));
        assert_eq!(tok.decode(&ids), "<|im_start|>hello<|im_end|>\n");
    }

    #[test]
    fn test_utf8_stream_holds_back_partial_characters() {
        let mut s = Utf8Stream::default();
        let bytes = "é世".as_bytes();
        assert_eq!(s.push(&bytes[..1]), "");
        assert_eq!(s.push(&bytes[1..3]), "é");
        assert_eq!(s.push(&bytes[3..]), "世");
    }
}

/// Checks against a real Qwen vocabulary. Set SSD_LLM_QWEN_GGUF to the first
/// file of a Qwen2/Qwen3 GGUF (only its header is read) and run with
/// `cargo test -- --ignored`.
#[cfg(test)]
mod real_vocab_tests {
    use super::*;

    fn tokenizer() -> Option<ByteBpeTokenizer> {
        let path = std::env::var("SSD_LLM_QWEN_GGUF").ok()?;
        let g = crate::model::gguf::GgufFile::open(std::path::Path::new(&path)).ok()?;
        Some(ByteBpeTokenizer::from_metadata(&g.metadata).unwrap())
    }

    #[test]
    #[ignore = "needs SSD_LLM_QWEN_GGUF"]
    fn test_qwen_vocab_known_ids_and_roundtrip() {
        let Some(tok) = tokenizer() else {
            eprintln!("SSD_LLM_QWEN_GGUF not set");
            return;
        };
        assert_eq!(tok.encode("Hello, world!"), [9707, 11, 1879, 0]);
        assert_eq!(tok.token_id("<|im_start|>"), Some(151644));
        assert_eq!(tok.token_id("<|im_end|>"), Some(151645));
        for text in [
            "<|im_start|>user\nWrite a function.<|im_end|>\n<|im_start|>assistant\n",
            "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
            "Prices: $1,234.56 — 3x faster! I'm sure they'll agree.\r\n\tTabs\tand  spaces  ",
            "Unicode: héllo wörld, 日本語のテキスト, emoji 🚀🎉, Ελληνικά",
        ] {
            let ids = tok.encode(text);
            eprintln!("{} tokens: {:?}", ids.len(), ids);
            assert_eq!(tok.decode(&ids), text);
        }
    }
}
