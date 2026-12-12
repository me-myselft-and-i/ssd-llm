//! Model downloader — fetch GGUF files from Hugging Face Hub
//!
//! Supports:
//! - Direct HuggingFace URLs
//! - Short-form identifiers: `user/repo:filename.gguf`
//! - Progress bar with resumable downloads

use anyhow::{bail, Context, Result};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Default directory for downloaded models
const DEFAULT_MODEL_DIR: &str = "models";

/// Download state for progress tracking
pub struct DownloadProgress {
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub filename: String,
}

/// Parse a model specifier into (repo, filename).
///
/// Formats:
/// - `user/repo:filename.gguf` → ("user/repo", "filename.gguf")
/// - `user/repo` → ("user/repo", auto-detect first GGUF)
/// - Full URL → download directly
pub fn parse_model_spec(spec: &str) -> Result<(String, Option<String>)> {
    if spec.starts_with("http://") || spec.starts_with("https://") {
        // Extract repo and filename from HF URL
        // https://huggingface.co/user/repo/resolve/main/file.gguf
        if let Some(rest) = spec.strip_prefix("https://huggingface.co/") {
            let parts: Vec<&str> = rest.splitn(5, '/').collect();
            if parts.len() >= 5 && parts[2] == "resolve" {
                let repo = format!("{}/{}", parts[0], parts[1]);
                let filename = parts[4].to_string();
                return Ok((repo, Some(filename)));
            }
        }
        bail!(
            "Unsupported URL format. Use: https://huggingface.co/user/repo/resolve/main/file.gguf"
        );
    }

    if let Some((repo, file)) = spec.split_once(':') {
        Ok((repo.to_string(), Some(file.to_string())))
    } else {
        Ok((spec.to_string(), None))
    }
}

/// Build the HuggingFace download URL
fn hf_download_url(repo: &str, filename: &str) -> String {
    format!("https://huggingface.co/{}/resolve/main/{}", repo, filename)
}

/// List GGUF files in a HuggingFace repo via the API
pub fn list_gguf_files(repo: &str) -> Result<Vec<String>> {
    let url = format!("https://huggingface.co/api/models/{}", repo);

    let response = ureq_get(&url)?;
    // Parse the siblings array for .gguf files
    let mut gguf_files = Vec::new();
    // Simple JSON parsing for siblings[].rfilename
    for line in response.split('"') {
        if line.ends_with(".gguf") {
            gguf_files.push(line.to_string());
        }
    }
    gguf_files.sort();
    gguf_files.dedup();
    Ok(gguf_files)
}

/// Simple HTTP GET using std::net (no external HTTP crate dependency)
fn ureq_get(url: &str) -> Result<String> {
    use std::io::BufRead;
    use std::net::TcpStream;

    let (host, path, use_tls) = parse_url(url)?;
    let port = if use_tls { 443 } else { 80 };

    if use_tls {
        // For HTTPS, we shell out to curl since we don't want to add a TLS dependency
        let output = std::process::Command::new("curl")
            .args(["-sL", url])
            .output()
            .context("Failed to execute curl")?;
        if !output.status.success() {
            bail!("curl failed: {}", String::from_utf8_lossy(&output.stderr));
        }
        return Ok(String::from_utf8_lossy(&output.stdout).to_string());
    }

    let addr = format!("{}:{}", host, port);
    let mut stream = TcpStream::connect(&addr)?;
    let request = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: ssd-llm/1.0\r\nConnection: close\r\n\r\n",
        path, host
    );
    stream.write_all(request.as_bytes())?;

    let mut reader = std::io::BufReader::new(stream);
    // Skip headers
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line.trim().is_empty() {
            break;
        }
    }
    let mut body = String::new();
    reader.read_to_string(&mut body)?;
    Ok(body)
}

fn parse_url(url: &str) -> Result<(String, String, bool)> {
    let use_tls = url.starts_with("https://");
    let without_scheme = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .context("Invalid URL")?;
    let (host, path) = without_scheme
        .split_once('/')
        .unwrap_or((without_scheme, ""));
    Ok((host.to_string(), format!("/{}", path), use_tls))
}

/// Download a model file with progress reporting
pub fn download_model(
    repo: &str,
    filename: &str,
    output_dir: &Path,
    force: bool,
) -> Result<PathBuf> {
    let output_path = output_dir.join(filename);

    // Check if already downloaded
    if output_path.exists() && !force {
        println!("✓ Model already exists: {}", output_path.display());
        println!("  Use --force to re-download");
        return Ok(output_path);
    }

    // Create output directory
    fs::create_dir_all(output_dir)?;

    let url = hf_download_url(repo, filename);
    println!("📥 Downloading: {}", url);
    println!("   → {}", output_path.display());

    // Use curl for reliable HTTPS download with progress
    let temp_path = output_path.with_extension("gguf.part");
    let mut args = vec![
        "-L".to_string(),
        "--progress-bar".to_string(),
        "-o".to_string(),
        temp_path.to_string_lossy().to_string(),
    ];

    // Resume partial download if exists
    if temp_path.exists() {
        args.push("-C".to_string());
        args.push("-".to_string());
        println!("   Resuming partial download...");
    }

    args.push(url);

    let status = std::process::Command::new("curl")
        .args(&args)
        .status()
        .context("Failed to execute curl. Is curl installed?")?;

    if !status.success() {
        bail!("Download failed (curl exit code: {:?})", status.code());
    }

    // Rename temp file to final
    fs::rename(&temp_path, &output_path)?;

    // Verify it's a valid GGUF
    let file = fs::File::open(&output_path)?;
    let mut magic = [0u8; 4];
    std::io::BufReader::new(file).read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        fs::remove_file(&output_path)?;
        bail!("Downloaded file is not a valid GGUF file");
    }

    let size = fs::metadata(&output_path)?.len();
    println!(
        "✓ Downloaded: {} ({:.2} GB)",
        filename,
        size as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    Ok(output_path)
}

/// Get default model directory (next to binary or in workspace)
pub fn default_model_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("SSD_LLM_MODEL_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(DEFAULT_MODEL_DIR)
}

/// A model found by [`list_local_models`]: one GGUF file, or all the parts
/// of a model split across several (`name-00001-of-00003.gguf`, ...).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalModel {
    /// The file to open: the model's file, or its first part.
    pub path: PathBuf,
    /// `path` relative to the scanned folder, with `/` separators.
    pub name: String,
    /// Combined size of the files found.
    pub size: u64,
    /// Files found, of how many the model consists of (1 for one file).
    pub parts_found: usize,
    pub parts_total: usize,
}

impl LocalModel {
    pub fn is_complete(&self) -> bool {
        self.parts_found == self.parts_total
    }
}

/// Subfolders deeper than this are not searched.
const MAX_SCAN_DEPTH: usize = 4;

/// The GGUF models in `dir` and its subfolders (hidden folders skipped),
/// sorted by name. The parts of a split model are listed once, by the first
/// part, with their combined size.
pub fn list_local_models(dir: &Path) -> Result<Vec<LocalModel>> {
    let mut files = Vec::new();
    if dir.exists() {
        collect_gguf(dir, 0, &mut files)?;
    }
    let mut models: Vec<LocalModel> = Vec::new();
    let mut split: std::collections::BTreeMap<(PathBuf, String, usize), (u64, usize)> =
        Default::default();
    for (path, size) in files {
        let file_name = path.file_name().unwrap_or_default().to_string_lossy();
        match split_part(&file_name) {
            Some((prefix, _, count)) => {
                let parent = path.parent().unwrap_or(dir).to_path_buf();
                let e = split
                    .entry((parent, prefix.to_string(), count))
                    .or_default();
                e.0 += size;
                e.1 += 1;
            }
            None => models.push(LocalModel {
                name: relative_name(dir, &path),
                path,
                size,
                parts_found: 1,
                parts_total: 1,
            }),
        }
    }
    for ((parent, prefix, count), (size, found)) in split {
        let path = parent.join(format!("{prefix}-00001-of-{count:05}.gguf"));
        models.push(LocalModel {
            name: relative_name(dir, &path),
            path,
            size,
            parts_found: found,
            parts_total: count,
        });
    }
    models.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(models)
}

fn collect_gguf(dir: &Path, depth: usize, out: &mut Vec<(PathBuf, u64)>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            let hidden = entry.file_name().to_string_lossy().starts_with('.');
            if !hidden && depth < MAX_SCAN_DEPTH {
                collect_gguf(&path, depth + 1, out)?;
            }
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            out.push((path, entry.metadata()?.len()));
        }
    }
    Ok(())
}

/// `(prefix, index, count)` for a split model's file name
/// `<prefix>-<index:05>-of-<count:05>.gguf`.
fn split_part(file_name: &str) -> Option<(&str, usize, usize)> {
    let stem = file_name
        .strip_suffix(".gguf")
        .or_else(|| file_name.strip_suffix(".GGUF"))?;
    let (left, count) = stem.rsplit_once("-of-")?;
    let (prefix, index) = left.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if prefix.is_empty() || !digits(index) || !digits(count) {
        return None;
    }
    let (index, count) = (index.parse().ok()?, count.parse().ok()?);
    (1..=count)
        .contains(&index)
        .then_some((prefix, index, count))
}

fn relative_name(dir: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(dir).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_model_spec_with_file() {
        let (repo, file) =
            parse_model_spec("TheBloke/Llama-2-7B-GGUF:llama-2-7b.Q4_0.gguf").unwrap();
        assert_eq!(repo, "TheBloke/Llama-2-7B-GGUF");
        assert_eq!(file, Some("llama-2-7b.Q4_0.gguf".to_string()));
    }

    #[test]
    fn test_parse_model_spec_repo_only() {
        let (repo, file) = parse_model_spec("TheBloke/Llama-2-7B-GGUF").unwrap();
        assert_eq!(repo, "TheBloke/Llama-2-7B-GGUF");
        assert_eq!(file, None);
    }

    #[test]
    fn test_parse_model_spec_url() {
        let (repo, file) = parse_model_spec(
            "https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_0.gguf",
        )
        .unwrap();
        assert_eq!(repo, "TheBloke/Llama-2-7B-GGUF");
        assert_eq!(file, Some("llama-2-7b.Q4_0.gguf".to_string()));
    }

    #[test]
    fn test_parse_url() {
        let (host, path, tls) = parse_url("https://example.com/foo/bar").unwrap();
        assert_eq!(host, "example.com");
        assert_eq!(path, "/foo/bar");
        assert!(tls);
    }

    #[test]
    fn test_default_model_dir() {
        let dir = default_model_dir();
        assert!(!dir.as_os_str().is_empty());
    }

    #[test]
    fn test_hf_download_url() {
        let url = hf_download_url("TheBloke/Llama-2-7B-GGUF", "llama-2-7b.Q4_0.gguf");
        assert_eq!(
            url,
            "https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_0.gguf"
        );
    }

    #[test]
    fn test_list_local_models_empty() {
        let dir = std::env::temp_dir().join("ssd-llm-test-empty-dir");
        let models = list_local_models(&dir).unwrap();
        assert!(models.is_empty());
    }

    #[test]
    fn test_split_part_parses_only_split_names() {
        assert_eq!(
            split_part("Qwen3-Coder-Next-Q4_K_M-00002-of-00004.gguf"),
            Some(("Qwen3-Coder-Next-Q4_K_M", 2, 4))
        );
        for name in [
            "llama-2-7b.Q4_0.gguf",
            "m-1-of-2.gguf",
            "m-00003-of-00002.gguf",
            "m-00000-of-00002.gguf",
            "-00001-of-00002.gguf",
            "m-00001-of-00002.bin",
        ] {
            assert_eq!(split_part(name), None, "{name}");
        }
    }

    /// Files in subfolders are found, a split model is listed once by its
    /// first part with the size of all its parts, a missing part shows as
    /// incomplete, and hidden folders and other files are skipped.
    #[test]
    fn test_list_local_models_finds_subfolders_and_groups_parts() {
        let dir = std::env::temp_dir().join(format!("ssd-llm-test-list-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let write = |rel: &str, len: usize| {
            let p = dir.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, vec![0u8; len]).unwrap();
        };
        write("tiny.gguf", 10);
        write("big/Big-Q4-00001-of-00002.gguf", 100);
        write("big/Big-Q4-00002-of-00002.gguf", 50);
        write("half/Half-00002-of-00003.gguf", 7);
        write("half/Half-00003-of-00003.gguf", 8);
        write(".cache/hidden.gguf", 1);
        write("notes.txt", 1);
        write("big/Big-Q4-00001-of-00002.gguf.part", 1);

        let models = list_local_models(&dir).unwrap();
        let summary: Vec<(&str, u64, usize, usize)> = models
            .iter()
            .map(|m| (m.name.as_str(), m.size, m.parts_found, m.parts_total))
            .collect();
        assert_eq!(
            summary,
            [
                ("big/Big-Q4-00001-of-00002.gguf", 150, 2, 2),
                ("half/Half-00001-of-00003.gguf", 15, 2, 3),
                ("tiny.gguf", 10, 1, 1),
            ]
        );
        assert_eq!(
            models[0].path,
            dir.join("big").join("Big-Q4-00001-of-00002.gguf")
        );
        assert!(models[0].is_complete() && !models[1].is_complete());
        fs::remove_dir_all(&dir).unwrap();
    }
}
