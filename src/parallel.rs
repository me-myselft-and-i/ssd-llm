//! Splitting CPU work across a persistent pool of worker threads. Used by
//! the CPU matvecs, dequantization and fp16 conversion for GPU upload.
//!
//! The pool matters: starting and joining 16 threads costs about 2 ms on
//! Windows, and a token of a large MoE model makes hundreds of parallel
//! calls.

use rayon::prelude::*;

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

/// Chunks per worker thread: more, smaller chunks let fast cores take over
/// work from slow ones (hybrid CPUs have both).
const CHUNKS_PER_THREAD: usize = 4;

fn pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cpu_threads())
            .thread_name(|i| format!("ssd-llm-worker-{i}"))
            .build()
            .expect("failed to start the worker thread pool")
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
    let chunk_rows = rows.div_ceil(threads * CHUNKS_PER_THREAD).max(1);
    let chunk = chunk_rows * row_len;
    pool().install(|| {
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, ys)| f(i * chunk_rows, ys));
    });
}

/// Like [`par_rows_by`], for a few heavy items (such as attention heads)
/// rather than many light rows: tasks may hold as little as one item.
pub fn par_items<T: Send, F>(out: &mut [T], item_len: usize, work: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let item_len = item_len.max(1);
    let items = out.len() / item_len;
    let threads = cpu_threads();
    if work < PAR_MIN_WORK || items <= 1 || threads <= 1 {
        f(0, out);
        return;
    }
    let per_task = items.div_ceil(threads);
    pool().install(|| {
        out.par_chunks_mut(per_task * item_len)
            .enumerate()
            .for_each(|(i, ys)| f(i * per_task, ys));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_items_covers_every_item_once() {
        // 32 items of 128, enough work to split: every item written once,
        // with the right index.
        let mut out = vec![0usize; 32 * 128];
        par_items(&mut out, 128, PAR_MIN_WORK, |first, ys| {
            for (j, item) in ys.chunks_mut(128).enumerate() {
                for v in item {
                    *v += first + j + 1;
                }
            }
        });
        for (i, item) in out.chunks(128).enumerate() {
            assert!(item.iter().all(|&v| v == i + 1), "item {i}");
        }
    }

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
