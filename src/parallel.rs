//! Splitting CPU work across threads with `std::thread::scope` (no thread
//! pool dependency). Used by the CPU matvecs, dequantization and fp16
//! conversion for GPU upload.

/// Below this much work (roughly multiply-adds or element operations),
/// starting threads costs more than it saves.
pub const PAR_MIN_WORK: usize = 1 << 18;

/// Number of worker threads: the available cores, capped at 16 because the
/// work is memory-bound well before that. Set SSD_LLM_THREADS to override
/// (1 disables threading).
pub fn cpu_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SSD_LLM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(16)
            })
    })
}

/// Split `out` into contiguous ranges and run `f(first_index, range)` on
/// each, in parallel when `work` is large.
pub fn par_rows<T: Send, F>(out: &mut [T], work: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    par_rows_by(out, 1, work, f)
}

/// Like [`par_rows`], but a row is `row_len` consecutive elements of `out`;
/// chunks never split a row, and `f` receives the index of its first row.
pub fn par_rows_by<T: Send, F>(out: &mut [T], row_len: usize, work: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let row_len = row_len.max(1);
    let rows = out.len() / row_len;
    let threads = if work < PAR_MIN_WORK {
        1
    } else {
        cpu_threads().min(rows.div_ceil(16)).max(1)
    };
    if threads <= 1 {
        f(0, out);
        return;
    }
    let chunk_rows = rows.div_ceil(threads);
    let chunk = chunk_rows * row_len;
    std::thread::scope(|s| {
        let f = &f;
        let mut chunks = out.chunks_mut(chunk).enumerate();
        // Run the first chunk on this thread instead of idling.
        let first = chunks.next();
        for (i, ys) in chunks {
            s.spawn(move || f(i * chunk_rows, ys));
        }
        if let Some((_, ys)) = first {
            f(0, ys);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_rows_by_covers_every_row_once() {
        // Uneven: 1001 rows of 3, enough work to use several threads.
        let mut out = vec![0u32; 1001 * 3];
        par_rows_by(&mut out, 3, PAR_MIN_WORK, |first, chunk| {
            assert_eq!(chunk.len() % 3, 0);
            for (i, row) in chunk.chunks_mut(3).enumerate() {
                row.fill((first + i) as u32 + 1);
            }
        });
        for (r, row) in out.chunks(3).enumerate() {
            assert_eq!(row, [r as u32 + 1; 3]);
        }
    }
}
