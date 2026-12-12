//! Models stored as several GGUF files (`name-00001-of-00004.gguf`, ...), as
//! produced by llama.cpp's `gguf-split` for large models. Metadata comes from
//! the first file; tensors are looked up by name across all of them and read
//! straight from the memory-mapped files, still quantized.

use crate::model::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::model::loader::MmapLoader;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct SplitModel {
    /// The first file: all model metadata lives here.
    pub gguf: GgufFile,
    shards: Vec<MmapLoader>,
    tensors: HashMap<String, (usize, TensorInfo)>,
    /// Combined size of all files.
    pub total_bytes: u64,
}

/// A tensor's raw (quantized) bytes and shape, borrowed from the mapping.
#[derive(Clone, Copy)]
pub struct TensorRef<'a> {
    pub dtype: GgmlType,
    /// GGUF order: `dims[0]` is the row length.
    pub dims: &'a [u64],
    pub data: &'a [u8],
}

impl SplitModel {
    /// Open `path`, which may be any one of a split model's files or an
    /// ordinary single-file model.
    pub fn open(path: &Path) -> Result<Self> {
        let first = GgufFile::open(path)?;
        let count = first
            .metadata
            .get("split.count")
            .and_then(|v| v.as_u32())
            .unwrap_or(1)
            .max(1);
        let paths = shard_paths(path, count)?;

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        let mut total_bytes = 0;
        let mut gguf = None;
        for (i, p) in paths.iter().enumerate() {
            let g = if p == path {
                None
            } else {
                Some(GgufFile::open(p).with_context(|| format!("opening {}", p.display()))?)
            };
            let g_ref = g.as_ref().unwrap_or(&first);
            shards.push(MmapLoader::new(p, g_ref.data_offset)?);
            total_bytes += g_ref.file_size;
            for t in &g_ref.tensors {
                tensors.insert(t.name.clone(), (i, t.clone()));
            }
            if i == 0 {
                gguf = g;
            }
        }
        // Keep the metadata of file 1 even if another file was given.
        let gguf = gguf.unwrap_or(first);

        if let Some(want) = gguf
            .metadata
            .get("split.tensors.count")
            .and_then(|v| v.as_u64())
        {
            if tensors.len() as u64 != want {
                bail!(
                    "split model lists {want} tensors but its {} files hold {}",
                    paths.len(),
                    tensors.len()
                );
            }
        }
        Ok(Self {
            gguf,
            shards,
            tensors,
            total_bytes,
        })
    }

    pub fn n_files(&self) -> usize {
        self.shards.len()
    }

    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let (shard, info) = self.tensors.get(name)?;
        let data = self.shards[*shard]
            .get_tensor_data(info.offset, info.size_bytes)
            .ok()?;
        Some(TensorRef {
            dtype: info.dtype,
            dims: &info.dimensions,
            data,
        })
    }
}

/// The files of a model split into `count` parts, given the path of any one
/// of them: `<prefix>-<i:05>-of-<count:05>.gguf`.
pub fn shard_paths(path: &Path, count: u32) -> Result<Vec<PathBuf>> {
    if count <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .context("model path has no file name")?;
    let parsed = name.strip_suffix(".gguf").and_then(|stem| {
        let (left, total) = stem.rsplit_once("-of-")?;
        let (prefix, _index) = left.rsplit_once('-')?;
        let total: u32 = total.parse().ok()?;
        Some((prefix, total))
    });
    match parsed {
        Some((prefix, total)) if total == count => Ok((1..=count)
            .map(|i| path.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
            .collect()),
        _ => bail!(
            "{name} is one file of a {count}-file model, but its name does not follow \
             <name>-00001-of-{count:05}.gguf, so the other files cannot be found"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shard_paths_from_any_part() {
        let p = Path::new("models/q/Qwen3-Coder-Next-Q4_K_M-00003-of-00004.gguf");
        let got = shard_paths(p, 4).unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(
            got[0],
            Path::new("models/q/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf")
        );
        assert_eq!(
            got[3],
            Path::new("models/q/Qwen3-Coder-Next-Q4_K_M-00004-of-00004.gguf")
        );
    }

    #[test]
    fn test_shard_paths_single_file_and_bad_names() {
        let p = Path::new("m.gguf");
        assert_eq!(shard_paths(p, 1).unwrap(), vec![p.to_path_buf()]);
        assert!(shard_paths(p, 4).is_err());
        assert!(shard_paths(Path::new("m-00001-of-00003.gguf"), 4).is_err());
    }
}
