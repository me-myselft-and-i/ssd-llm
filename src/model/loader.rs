//! Lazy mmap-based model loader with memory-mapped file access

use anyhow::{Context, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

/// A memory-mapped model file providing zero-copy access to tensor data
pub struct MmapLoader {
    mmap: Mmap,
    data_offset: u64,
}

impl MmapLoader {
    pub fn new(path: &Path, data_offset: u64) -> Result<Self> {
        let file = File::open(path).context("Failed to open model file")?;
        let mmap = unsafe { Mmap::map(&file)? };

        // Advise the OS that we'll access this sequentially initially
        #[cfg(unix)]
        {
            unsafe {
                libc::madvise(
                    mmap.as_ptr() as *mut libc::c_void,
                    mmap.len(),
                    libc::MADV_SEQUENTIAL,
                );
            }
        }

        Ok(Self { mmap, data_offset })
    }

    /// Get a slice of tensor data at the given offset and size
    pub fn get_tensor_data(&self, offset: u64, size: u64) -> Result<&[u8]> {
        let range = self
            .tensor_range(offset, size)
            .context("Tensor data out of bounds")?;
        Ok(&self.mmap[range])
    }

    /// Validate file offsets before constructing slices or passing pointers to the OS.
    fn tensor_range(&self, offset: u64, size: u64) -> Option<std::ops::Range<usize>> {
        let start = usize::try_from(self.data_offset.checked_add(offset)?).ok()?;
        let end = start.checked_add(usize::try_from(size).ok()?)?;
        (end <= self.mmap.len()).then_some(start..end)
    }

    /// Best-effort prefetch using Unix madvise or Windows PrefetchVirtualMemory.
    pub fn prefetch(&self, offset: u64, size: u64) {
        let Some(range) = self.tensor_range(offset, size).filter(|r| !r.is_empty()) else {
            return;
        };
        #[cfg(unix)]
        {
            let _ = self
                .mmap
                .advise_range(memmap2::Advice::WillNeed, range.start, range.len());
        }
        #[cfg(windows)]
        if let Err(error) = self.prefetch_windows(range) {
            tracing::debug!(%error, "Windows model prefetch hint failed");
        }
    }

    #[cfg(windows)]
    fn prefetch_windows(&self, range: std::ops::Range<usize>) -> std::io::Result<()> {
        use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // The caller validates this range against the live read-only mapping.
        let entry = WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: unsafe { self.mmap.as_ptr().add(range.start) } as *mut _,
            NumberOfBytes: range.len(),
        };
        let result = unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) };
        if result == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    /// Release file pages where supported. Windows leaves reclamation to the OS:
    /// DiscardVirtualMemory is unsuitable for a read-only model mapping.
    pub fn evict(&self, offset: u64, size: u64) {
        let Some(_range) = self.tensor_range(offset, size).filter(|r| !r.is_empty()) else {
            return;
        };
        #[cfg(unix)]
        {
            // Only the file's original, immutable bytes are observable on reload.
            unsafe {
                let _ = self.mmap.unchecked_advise_range(
                    memmap2::UncheckedAdvice::DontNeed,
                    _range.start,
                    _range.len(),
                );
            }
        }
    }

    /// Total file size
    pub fn file_size(&self) -> usize {
        self.mmap.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mapped_tensor_hints_preserve_data_and_reject_invalid_ranges() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0..16384).map(|i| (i % 251) as u8).collect();
        file.write_all(&data).unwrap();
        let loader = MmapLoader::new(file.path(), 32).unwrap();

        // Tensor offsets need not be page-aligned, including on Windows.
        loader.prefetch(3, 9000);
        loader.evict(3, 9000);
        assert_eq!(loader.get_tensor_data(3, 9000).unwrap(), &data[35..9035]);
        assert!(loader.get_tensor_data(u64::MAX, 1).is_err());
        assert!(loader.get_tensor_data(0, u64::MAX).is_err());
        assert!(loader.get_tensor_data(16000, 1000).is_err());
        for (offset, size) in [(u64::MAX, 1), (0, u64::MAX), (16000, 1000), (0, 0)] {
            loader.prefetch(offset, size);
            loader.evict(offset, size);
        }

        #[cfg(windows)]
        loader.prefetch_windows(35..9035).unwrap();
    }
}
