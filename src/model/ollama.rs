//! Find the GGUF file of a model Ollama has downloaded, from its name.
//!
//! Ollama keeps each model as files named by their SHA-256 under
//! `<models>/blobs`, and a manifest per name under
//! `<models>/manifests/<host>/<namespace>/<model>/<tag>` that lists them.
//! The layer with media type `application/vnd.ollama.image.model` is the
//! model's GGUF; other layers hold the vision projector, the prompt
//! template, the license and default parameters.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

const DEFAULT_HOST: &str = "registry.ollama.ai";
const DEFAULT_NAMESPACE: &str = "library";
const DEFAULT_TAG: &str = "latest";
const MODEL_MEDIA_TYPE: &str = "application/vnd.ollama.image.model";

/// A model name as Ollama writes it: `[host/][namespace/]model[:tag]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaName {
    pub host: String,
    pub namespace: String,
    pub model: String,
    pub tag: String,
}

impl OllamaName {
    /// Parse `text` as a model name, or `None` if it can't be one. A name
    /// never ends in `.gguf` and never holds a backslash, so ordinary file
    /// paths are not taken for names.
    pub fn parse(text: &str) -> Option<Self> {
        if text.is_empty() || text.contains('\\') || text.to_ascii_lowercase().ends_with(".gguf") {
            return None;
        }
        let parts: Vec<&str> = text.split('/').collect();
        let (host, namespace, last) = match parts.as_slice() {
            [last] => (DEFAULT_HOST, DEFAULT_NAMESPACE, *last),
            [namespace, last] => (DEFAULT_HOST, *namespace, *last),
            [host, namespace, last] => (*host, *namespace, *last),
            _ => return None,
        };
        let (model, tag) = match last.split_once(':') {
            Some((model, tag)) => (model, tag),
            None => (last, DEFAULT_TAG),
        };
        let ok = |part: &str, extra: &[char]| {
            !part.is_empty()
                && !part.starts_with('.')
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c) || extra.contains(&c))
        };
        // A host may carry a port, as in `localhost:5000/library/model`.
        if !(ok(host, &[':']) && ok(namespace, &[]) && ok(model, &[]) && ok(tag, &[])) {
            return None;
        }
        Some(Self {
            host: host.to_string(),
            namespace: namespace.to_string(),
            model: model.to_string(),
            tag: tag.to_string(),
        })
    }

    /// The name in Ollama's short form, leaving out the default host,
    /// namespace and tag... except the tag, which is always shown.
    pub fn display(&self) -> String {
        let mut name = String::new();
        if self.host != DEFAULT_HOST {
            name.push_str(&self.host);
            name.push('/');
        }
        if self.host != DEFAULT_HOST || self.namespace != DEFAULT_NAMESPACE {
            name.push_str(&self.namespace);
            name.push('/');
        }
        name.push_str(&self.model);
        name.push(':');
        name.push_str(&self.tag);
        name
    }

    fn manifest(&self, models: &Path) -> PathBuf {
        // A port's colon can't be in a Windows file name; Ollama writes it
        // as `%3A` there.
        let host = if cfg!(windows) {
            self.host.replace(':', "%3A")
        } else {
            self.host.clone()
        };
        models
            .join("manifests")
            .join(host)
            .join(&self.namespace)
            .join(&self.model)
            .join(&self.tag)
    }
}

/// Ollama's model folder: `OLLAMA_MODELS` if set, else `~/.ollama/models`.
pub fn models_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("OLLAMA_MODELS").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE")
    } else {
        std::env::var_os("HOME")
    }?;
    Some(PathBuf::from(home).join(".ollama").join("models"))
}

/// The model file named by `arg`. A path to an existing file is returned
/// as it is. Otherwise, if `arg` reads as an Ollama model name, the GGUF
/// Ollama keeps for it is returned along with the name. Anything else is
/// returned unchanged, so the caller reports the missing file as before.
pub fn resolve(arg: &Path) -> Result<(PathBuf, Option<String>)> {
    if arg.exists() {
        return Ok((arg.to_path_buf(), None));
    }
    let Some(name) = arg.to_str().and_then(OllamaName::parse) else {
        return Ok((arg.to_path_buf(), None));
    };
    let Some(models) = models_dir() else {
        bail!(
            "{} is not a file, and Ollama's model folder is unknown (set OLLAMA_MODELS)",
            arg.display()
        );
    };
    let path = model_blob(&name, &models)?;
    tracing::info!("Ollama model {} is {}", name.display(), path.display());
    Ok((path, Some(name.display())))
}

/// The GGUF file of `name` in Ollama's model folder `models`.
pub fn model_blob(name: &OllamaName, models: &Path) -> Result<PathBuf> {
    let manifest = name.manifest(models);
    let text = match std::fs::read_to_string(&manifest) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!(
            "no file or Ollama model named {} (looked for {}); `ollama pull {}` downloads it",
            name.display(),
            manifest.display(),
            name.display()
        ),
        Err(e) => {
            return Err(e).with_context(|| format!("reading {}", manifest.display()));
        }
    };
    let json: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("{} is not a valid manifest", manifest.display()))?;
    let layers = json["layers"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let digests: Vec<&str> = layers
        .iter()
        .filter(|l| l["mediaType"] == MODEL_MEDIA_TYPE)
        .filter_map(|l| l["digest"].as_str())
        .collect();
    let digest = match digests.as_slice() {
        [digest] => *digest,
        [] => bail!(
            "Ollama model {} has no GGUF model layer (it may use a format only Ollama runs)",
            name.display()
        ),
        _ => bail!(
            "Ollama model {} has {} model layers; ssd-llm runs a single GGUF",
            name.display(),
            digests.len()
        ),
    };
    // Digests are `sha256:<hex>`; the blob is named `sha256-<hex>`.
    let Some(("sha256", hex)) = digest.split_once(':') else {
        bail!("unexpected digest {digest} in {}", manifest.display());
    };
    if hex.len() != 64 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("unexpected digest {digest} in {}", manifest.display());
    }
    let blob = models.join("blobs").join(format!("sha256-{hex}"));
    if !blob.is_file() {
        bail!(
            "Ollama model {} lists {}, which is missing; `ollama pull {}` downloads it again",
            name.display(),
            blob.display(),
            name.display()
        );
    }
    Ok(blob)
}

/// Every model in Ollama's model folder `models`, sorted by name, with its
/// GGUF file or why it has none.
pub fn list_models(models: &Path) -> Vec<(OllamaName, Result<PathBuf>)> {
    let dirs = |p: &Path| -> Vec<(String, PathBuf)> {
        let Ok(rd) = std::fs::read_dir(p) else {
            return Vec::new();
        };
        rd.flatten()
            .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
            .collect()
    };
    let mut out = Vec::new();
    for (host, host_dir) in dirs(&models.join("manifests")) {
        // Windows file names can't hold the colon of a port.
        let host = host.replace("%3A", ":");
        for (namespace, ns_dir) in dirs(&host_dir) {
            for (model, model_dir) in dirs(&ns_dir) {
                for (tag, tag_path) in dirs(&model_dir) {
                    if !tag_path.is_file() {
                        continue;
                    }
                    let name = OllamaName {
                        host: host.clone(),
                        namespace: namespace.clone(),
                        model: model.clone(),
                        tag,
                    };
                    let blob = model_blob(&name, models);
                    out.push((name, blob));
                }
            }
        }
    }
    out.sort_by_key(|(name, _)| name.display());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(host: &str, namespace: &str, model: &str, tag: &str) -> OllamaName {
        OllamaName {
            host: host.into(),
            namespace: namespace.into(),
            model: model.into(),
            tag: tag.into(),
        }
    }

    #[test]
    fn test_parse_fills_in_defaults() {
        let lib = |m: &str, t: &str| name(DEFAULT_HOST, DEFAULT_NAMESPACE, m, t);
        assert_eq!(OllamaName::parse("qwen3.5:9b"), Some(lib("qwen3.5", "9b")));
        assert_eq!(
            OllamaName::parse("llama3.2"),
            Some(lib("llama3.2", "latest"))
        );
        assert_eq!(
            OllamaName::parse("someone/my-model:q4_K_M"),
            Some(name(DEFAULT_HOST, "someone", "my-model", "q4_K_M"))
        );
        assert_eq!(
            OllamaName::parse("hf.co/org/repo-GGUF:Q4_K_M"),
            Some(name("hf.co", "org", "repo-GGUF", "Q4_K_M"))
        );
        assert_eq!(
            OllamaName::parse("localhost:5000/team/m:v1"),
            Some(name("localhost:5000", "team", "m", "v1"))
        );
    }

    #[test]
    fn test_parse_rejects_file_paths() {
        for path in [
            "",
            "model.gguf",
            "models/llama-2-7b.Q4_0.GGUF",
            r"C:\models\x",
            "./model",
            "../model",
            "/abs/path/model",
            "a/b/c/d",
            "model:",
            ":tag",
            "a b",
        ] {
            assert_eq!(OllamaName::parse(path), None, "{path}");
        }
    }

    #[test]
    fn test_display_uses_the_short_form() {
        for text in ["qwen3.5:9b", "someone/m:latest", "hf.co/org/repo:Q4"] {
            assert_eq!(OllamaName::parse(text).unwrap().display(), text);
        }
        assert_eq!(
            OllamaName::parse("llama3.2").unwrap().display(),
            "llama3.2:latest"
        );
    }

    /// A model folder in the layout Ollama writes, with `qwen3.5:9b`
    /// holding a projector and a model layer as Ollama's own manifest does.
    fn fake_models(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ssd-llm-ollama-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manifests = dir.join("manifests/registry.ollama.ai/library/qwen3.5");
        std::fs::create_dir_all(&manifests).unwrap();
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        let model = "02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d";
        let projector = "f836f08f921193f4d6b6a6952dba0a6fb116759d26a757bcb395d570d73976ca";
        let manifest = format!(
            r#"{{"schemaVersion":2,"layers":[
              {{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:{projector}","size":9}},
              {{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{model}","size":4}},
              {{"mediaType":"application/vnd.ollama.image.template","digest":"sha256:{projector}","size":1}}]}}"#
        );
        std::fs::write(manifests.join("9b"), manifest).unwrap();
        std::fs::write(dir.join(format!("blobs/sha256-{model}")), b"GGUF").unwrap();
        std::fs::write(dir.join(format!("blobs/sha256-{projector}")), b"projector").unwrap();
        dir
    }

    #[test]
    fn test_model_blob_picks_the_model_layer() {
        let models = fake_models("pick");
        let blob = model_blob(&OllamaName::parse("qwen3.5:9b").unwrap(), &models).unwrap();
        assert_eq!(
            blob.file_name().unwrap(),
            "sha256-02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d"
        );
        assert_eq!(std::fs::read(&blob).unwrap(), b"GGUF");
        std::fs::remove_dir_all(models).unwrap();
    }

    #[test]
    fn test_model_blob_explains_what_is_missing() {
        let models = fake_models("missing");
        let err = model_blob(&OllamaName::parse("qwen3.5:4b").unwrap(), &models).unwrap_err();
        assert!(err.to_string().contains("ollama pull qwen3.5:4b"), "{err}");

        let blob = models
            .join("blobs/sha256-02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d");
        std::fs::remove_file(blob).unwrap();
        let err = model_blob(&OllamaName::parse("qwen3.5:9b").unwrap(), &models).unwrap_err();
        assert!(err.to_string().contains("missing"), "{err}");
        std::fs::remove_dir_all(models).unwrap();
    }

    #[test]
    fn test_list_models_finds_every_tag() {
        let models = fake_models("list");
        // A second model whose manifest lists no model layer.
        let other = models.join("manifests/registry.ollama.ai/someone/emb");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("v1"), r#"{"layers":[]}"#).unwrap();

        let list = list_models(&models);
        let names: Vec<String> = list.iter().map(|(n, _)| n.display()).collect();
        assert_eq!(names, ["qwen3.5:9b", "someone/emb:v1"]);
        assert!(list[0]
            .1
            .as_ref()
            .unwrap()
            .ends_with("sha256-02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d"));
        assert!(list[1].1.is_err());
        assert!(list_models(&models.join("nowhere")).is_empty());
        std::fs::remove_dir_all(models).unwrap();
    }

    #[test]
    fn test_resolve_keeps_existing_files_and_plain_paths() {
        let models = fake_models("resolve");
        let file = models.join("blobs");
        assert_eq!(resolve(&file).unwrap(), (file.clone(), None));
        let missing = Path::new("no-such-model.gguf");
        assert_eq!(resolve(missing).unwrap(), (missing.to_path_buf(), None));
        std::fs::remove_dir_all(models).unwrap();
    }
}
