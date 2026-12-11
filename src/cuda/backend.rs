//! cudarc-based implementation of the CUDA backend (feature `cuda`).

use super::cache::{weight_key, WeightCache, WeightKey};
use super::MIN_GPU_ELEMENTS;
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError,
    LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};
use tracing::warn;

const KERNELS: &str = include_str!("kernels.cu");
const THREADS_PER_BLOCK: u32 = 256;
const ROWS_PER_BLOCK: usize = (THREADS_PER_BLOCK / 32) as usize;
/// VRAM left free for activations, the display and other applications.
const VRAM_RESERVE: usize = 1 << 30;
/// Must match TOK_TILE in kernels.cu.
const TOK_TILE: usize = 16;
/// Prompt tokens per batched launch; bounds the activation buffers in VRAM.
const TOKEN_CHUNK: usize = 256;
/// fp16 elements per pinned staging buffer (32 MiB).
const STAGING_ELEMS: usize = 16 << 20;
/// Smallest f32 magnitude that rounds to infinity in fp16.
const F16_OVERFLOW: f32 = 65520.0;

static GLOBAL: OnceLock<Result<CudaGpu, String>> = OnceLock::new();

/// Process-wide CUDA context, kernels and VRAM weight cache.
pub struct CudaGpu {
    name: String,
    compute_capability: (i32, i32),
    total_mem: usize,
    budget: usize,
    inner: Mutex<Inner>,
}

struct Inner {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    matvec: CudaFunction,
    gate_up: CudaFunction,
    matmul: CudaFunction,
    silu_mul: CudaFunction,
    cache: WeightCache<CudaSlice<u16>>,
    /// Tensors that overflow fp16; computed on the CPU so they are not
    /// re-converted on every call.
    rejected: HashSet<WeightKey>,
    /// Pinned buffers for weight uploads; `None` if they could not be
    /// allocated, in which case uploads go through an ordinary `Vec`.
    staging: Option<Staging>,
    /// Set after a driver error; the backend then stays off for the process.
    failed: bool,
}

/// Two reusable page-locked host buffers that weights are converted into on
/// their way to VRAM. Converting into a fresh multi-GB `Vec` instead spends
/// most of the upload time on page faults, and copies from pageable memory
/// go through an extra driver-side bounce. With two buffers, converting one
/// piece overlaps with the copy of the previous one.
struct Staging {
    bufs: [PinnedHostSlice<u16>; 2],
    /// Recorded after the copy out of the matching buffer was queued.
    copied: [CudaEvent; 2],
}

impl Staging {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self, DriverError> {
        // SAFETY: each buffer is written before the part that is copied
        // to the GPU is read.
        let alloc = || unsafe { ctx.alloc_pinned::<u16>(STAGING_ELEMS) };
        let event = || {
            ctx.new_event(Some(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
            ))
        };
        Ok(Self {
            bufs: [alloc()?, alloc()?],
            copied: [event()?, event()?],
        })
    }
}

enum UploadError {
    Driver(DriverError),
    NotFp16,
}

impl CudaGpu {
    /// The shared CUDA backend, initialized on first use. `None` if no usable
    /// NVIDIA GPU / driver / NVRTC was found (see [`CudaGpu::init_error`]).
    pub fn global() -> Option<&'static CudaGpu> {
        GLOBAL.get_or_init(init).as_ref().ok()
    }

    /// Why the backend is unavailable, if it is.
    pub fn init_error() -> Option<String> {
        GLOBAL.get_or_init(init).as_ref().err().cloned()
    }

    /// Human-readable device summary for the startup banner.
    pub fn description(&self) -> String {
        format!(
            "{} (sm_{}{}, {:.1} GiB VRAM, {:.1} GiB weight cache)",
            self.name,
            self.compute_capability.0,
            self.compute_capability.1,
            self.total_mem as f64 / (1u64 << 30) as f64,
            self.budget as f64 / (1u64 << 30) as f64,
        )
    }

    /// y = W × x with W: (out_dim × in_dim). `None` → compute on CPU.
    pub fn matvec_f32(
        &self,
        w: &[f32],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Vec<f32>> {
        let n = out_dim.checked_mul(in_dim)?;
        if n < MIN_GPU_ELEMENTS || w.len() < n || x.len() < in_dim {
            return None;
        }
        let w = &w[..n];
        self.run(|g| {
            let Some(kw) = g.resident(w)? else {
                return Ok(None);
            };
            let x_dev = g.stream.clone_htod(&x[..in_dim])?;
            let mut y_dev = g.stream.alloc_zeros::<f32>(out_dim)?;
            g.launch_matvec(g.weight(&kw), &x_dev, &mut y_dev, out_dim, in_dim)?;
            Ok(Some(g.stream.clone_dtoh(&y_dev)?))
        })
    }

    /// Q, K and V projections of one input vector with a single upload and
    /// sync. `None` → compute on CPU.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn qkv_f32(
        &self,
        wq: &[f32],
        wk: &[f32],
        wv: &[f32],
        x: &[f32],
        q_dim: usize,
        kv_dim: usize,
        n_embd: usize,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let nq = q_dim.checked_mul(n_embd)?;
        let nkv = kv_dim.checked_mul(n_embd)?;
        if nq < MIN_GPU_ELEMENTS
            || wq.len() < nq
            || wk.len() < nkv
            || wv.len() < nkv
            || x.len() < n_embd
        {
            return None;
        }
        let (wq, wk, wv) = (&wq[..nq], &wk[..nkv], &wv[..nkv]);
        self.run(|g| {
            let (Some(kq), Some(kk), Some(kv)) =
                (g.resident(wq)?, g.resident(wk)?, g.resident(wv)?)
            else {
                return Ok(None);
            };
            let x_dev = g.stream.clone_htod(&x[..n_embd])?;
            let mut q = g.stream.alloc_zeros::<f32>(q_dim)?;
            let mut k = g.stream.alloc_zeros::<f32>(kv_dim)?;
            let mut v = g.stream.alloc_zeros::<f32>(kv_dim)?;
            g.launch_matvec(g.weight(&kq), &x_dev, &mut q, q_dim, n_embd)?;
            g.launch_matvec(g.weight(&kk), &x_dev, &mut k, kv_dim, n_embd)?;
            g.launch_matvec(g.weight(&kv), &x_dev, &mut v, kv_dim, n_embd)?;
            Ok(Some((
                g.stream.clone_dtoh(&q)?,
                g.stream.clone_dtoh(&k)?,
                g.stream.clone_dtoh(&v)?,
            )))
        })
    }

    /// SwiGLU FFN: W_down × (silu(W_gate × x) ⊙ (W_up × x)). `None` → CPU.
    pub fn feed_forward_f32(
        &self,
        x: &[f32],
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        n_embd: usize,
    ) -> Option<Vec<f32>> {
        if n_embd == 0 {
            return None;
        }
        let n_ff = w_gate.len() / n_embd;
        let n = n_ff.checked_mul(n_embd)?;
        if n < MIN_GPU_ELEMENTS || w_up.len() < n || w_down.len() < n || x.len() < n_embd {
            return None;
        }
        let (wg, wu, wd) = (&w_gate[..n], &w_up[..n], &w_down[..n]);
        self.run(|g| {
            let (Some(kg), Some(ku), Some(kd)) =
                (g.resident(wg)?, g.resident(wu)?, g.resident(wd)?)
            else {
                return Ok(None);
            };
            let x_dev = g.stream.clone_htod(&x[..n_embd])?;
            let mut mid = g.stream.alloc_zeros::<f32>(n_ff)?;
            let mut out = g.stream.alloc_zeros::<f32>(n_embd)?;
            let cfg = rows_cfg(n_ff);
            let (n_ff_i, n_embd_i) = (n_ff as i32, n_embd as i32);
            let mut b = g.stream.launch_builder(&g.gate_up);
            b.arg(g.weight(&kg))
                .arg(g.weight(&ku))
                .arg(&x_dev)
                .arg(&mut mid)
                .arg(&n_ff_i)
                .arg(&n_embd_i);
            // SAFETY: argument types and order match `swiglu_gate_up_f16w`;
            // every buffer holds at least the rows/cols the kernel indexes.
            unsafe { b.launch(cfg) }?;
            g.launch_matvec(g.weight(&kd), &mid, &mut out, n_embd, n_ff)?;
            Ok(Some(g.stream.clone_dtoh(&out)?))
        })
    }

    /// Batched projection for prefill: for each of `n_tok` token vectors in
    /// `xs` (token-major, n_tok × in_dim), y_t = W × x_t. Returns token-major
    /// n_tok × out_dim. `None` → compute on CPU.
    pub fn matmul_f32(
        &self,
        w: &[f32],
        xs: &[f32],
        n_tok: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Vec<f32>> {
        let n = out_dim.checked_mul(in_dim)?;
        if n < MIN_GPU_ELEMENTS || n_tok == 0 || w.len() < n || xs.len() < n_tok * in_dim {
            return None;
        }
        let w = &w[..n];
        self.run(|g| {
            let Some(kw) = g.resident(w)? else {
                return Ok(None);
            };
            let mut y = Vec::with_capacity(n_tok * out_dim);
            for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                let nt = TOKEN_CHUNK.min(n_tok - t0);
                let x_dev = g.stream.clone_htod(&xs[t0 * in_dim..(t0 + nt) * in_dim])?;
                let mut y_dev = g.stream.alloc_zeros::<f32>(nt * out_dim)?;
                g.launch_matmul(g.weight(&kw), &x_dev, &mut y_dev, out_dim, in_dim, nt)?;
                y.extend(g.stream.clone_dtoh(&y_dev)?);
            }
            Ok(Some(y))
        })
    }

    /// Batched SwiGLU FFN for prefill: `xs` is token-major n_tok × n_embd;
    /// returns token-major n_tok × n_embd. The n_ff-wide intermediate stays
    /// on the GPU. `None` → CPU.
    pub fn feed_forward_batched_f32(
        &self,
        xs: &[f32],
        n_tok: usize,
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        n_embd: usize,
    ) -> Option<Vec<f32>> {
        if n_embd == 0 || n_tok == 0 || xs.len() < n_tok * n_embd {
            return None;
        }
        let n_ff = w_gate.len() / n_embd;
        let n = n_ff.checked_mul(n_embd)?;
        if n < MIN_GPU_ELEMENTS || w_up.len() < n || w_down.len() < n {
            return None;
        }
        let (wg, wu, wd) = (&w_gate[..n], &w_up[..n], &w_down[..n]);
        self.run(|g| {
            let (Some(kg), Some(ku), Some(kd)) =
                (g.resident(wg)?, g.resident(wu)?, g.resident(wd)?)
            else {
                return Ok(None);
            };
            let mut y = Vec::with_capacity(n_tok * n_embd);
            for t0 in (0..n_tok).step_by(TOKEN_CHUNK) {
                let nt = TOKEN_CHUNK.min(n_tok - t0);
                let x_dev = g.stream.clone_htod(&xs[t0 * n_embd..(t0 + nt) * n_embd])?;
                let mut gate = g.stream.alloc_zeros::<f32>(nt * n_ff)?;
                let mut up = g.stream.alloc_zeros::<f32>(nt * n_ff)?;
                let mut out = g.stream.alloc_zeros::<f32>(nt * n_embd)?;
                g.launch_matmul(g.weight(&kg), &x_dev, &mut gate, n_ff, n_embd, nt)?;
                g.launch_matmul(g.weight(&ku), &x_dev, &mut up, n_ff, n_embd, nt)?;
                let len = (nt * n_ff) as i32;
                let mut b = g.stream.launch_builder(&g.silu_mul);
                b.arg(&mut gate).arg(&up).arg(&len);
                let cfg = LaunchConfig {
                    grid_dim: (
                        (nt * n_ff).div_ceil(THREADS_PER_BLOCK as usize) as u32,
                        1,
                        1,
                    ),
                    block_dim: (THREADS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: argument types and order match `silu_mul`; both
                // buffers hold `len` elements.
                unsafe { b.launch(cfg) }?;
                g.launch_matmul(g.weight(&kd), &gate, &mut out, n_embd, n_ff, nt)?;
                y.extend(g.stream.clone_dtoh(&out)?);
            }
            Ok(Some(y))
        })
    }

    /// Lock the context, run `f`, and turn driver errors into a permanent CPU
    /// fallback (with one warning) instead of failing inference.
    fn run<T>(&self, f: impl FnOnce(&mut Inner) -> Result<Option<T>, DriverError>) -> Option<T> {
        let mut g = self.inner.lock().ok()?;
        if g.failed {
            return None;
        }
        g.cache.begin_op();
        let result = g.ctx.bind_to_thread().and_then(|_| f(&mut g));
        match result {
            Ok(v) => v,
            Err(e) => {
                warn!("CUDA error, falling back to CPU for the rest of this run: {e}");
                g.failed = true;
                None
            }
        }
    }
}

impl Inner {
    /// Make `w` resident in VRAM. `Ok(None)` if it can't be cached right now.
    fn resident(&mut self, w: &[f32]) -> Result<Option<WeightKey>, DriverError> {
        let key = weight_key(w);
        if self.rejected.contains(&key) {
            return Ok(None);
        }
        let stream = self.stream.clone();
        let staging = self.staging.as_mut();
        match self
            .cache
            .ensure(key, w.len() * 2, || upload_f16(&stream, staging, w))
        {
            Ok(true) => Ok(Some(key)),
            Ok(false) => Ok(None),
            Err(UploadError::NotFp16) => {
                self.rejected.insert(key);
                Ok(None)
            }
            Err(UploadError::Driver(e)) => Err(e),
        }
    }

    fn weight(&self, key: &WeightKey) -> &CudaSlice<u16> {
        self.cache
            .get(key)
            .expect("weight resident for the current op")
    }

    fn launch_matvec(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(), DriverError> {
        let (out_i, in_i) = (out_dim as i32, in_dim as i32);
        let mut b = self.stream.launch_builder(&self.matvec);
        b.arg(w).arg(x).arg(y).arg(&out_i).arg(&in_i);
        // SAFETY: argument types and order match `matvec_f16w`; w holds
        // out_dim*in_dim elements, x in_dim, y out_dim.
        unsafe { b.launch(rows_cfg(out_dim)) }?;
        Ok(())
    }

    fn launch_matmul(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
        n_tok: usize,
    ) -> Result<(), DriverError> {
        let (out_i, in_i, nt_i) = (out_dim as i32, in_dim as i32, n_tok as i32);
        let mut b = self.stream.launch_builder(&self.matmul);
        b.arg(w).arg(x).arg(y).arg(&out_i).arg(&in_i).arg(&nt_i);
        // SAFETY: argument types and order match `matmul_f16w`; w holds
        // out_dim*in_dim elements, x n_tok*in_dim, y n_tok*out_dim.
        unsafe { b.launch(matmul_cfg(out_dim, n_tok)) }?;
        Ok(())
    }
}

/// One warp per output row, `n_tok.div_ceil(TOK_TILE)` token tiles in y.
fn matmul_cfg(rows: usize, n_tok: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            rows.div_ceil(ROWS_PER_BLOCK) as u32,
            n_tok.div_ceil(TOK_TILE) as u32,
            1,
        ),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// One warp per output row.
fn rows_cfg(rows: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows.div_ceil(ROWS_PER_BLOCK) as u32, 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn upload_f16(
    stream: &Arc<CudaStream>,
    staging: Option<&mut Staging>,
    w: &[f32],
) -> Result<CudaSlice<u16>, UploadError> {
    let Some(st) = staging else {
        let mut h = vec![half::f16::ZERO; w.len()];
        if !to_f16(w, &mut h) {
            return Err(UploadError::NotFp16);
        }
        return stream
            .clone_htod(h.reinterpret_cast())
            .map_err(UploadError::Driver);
    };
    // SAFETY: every element is written by the copies below before use.
    let mut dst = unsafe { stream.alloc::<u16>(w.len()) }.map_err(UploadError::Driver)?;
    for (i, src) in w.chunks(STAGING_ELEMS).enumerate() {
        let slot = i % 2;
        // Wait until the GPU has finished reading this buffer's last piece.
        st.copied[slot].synchronize().map_err(UploadError::Driver)?;
        let buf = st.bufs[slot].as_mut_slice().map_err(UploadError::Driver)?;
        let buf = &mut buf[..src.len()];
        if !to_f16(src, buf.reinterpret_cast_mut()) {
            // Earlier pieces may still be copying out of the staging buffers.
            stream.synchronize().map_err(UploadError::Driver)?;
            return Err(UploadError::NotFp16);
        }
        let at = i * STAGING_ELEMS;
        stream
            .memcpy_htod(&*buf, &mut dst.slice_mut(at..at + src.len()))
            .map_err(UploadError::Driver)?;
        st.copied[slot]
            .record(stream)
            .map_err(UploadError::Driver)?;
    }
    Ok(dst)
}

/// Convert `src` to fp16 in `dst`, in parallel. Returns `false` if a finite
/// value is outside the fp16 range. Only `src` is read, so `dst` may be
/// write-combined memory.
fn to_f16(src: &[f32], dst: &mut [half::f16]) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    let overflow = AtomicBool::new(false);
    crate::parallel::par_rows(dst, src.len() * 8, |first, out| {
        let src = &src[first..first + out.len()];
        if src.iter().any(|v| v.is_finite() && v.abs() >= F16_OVERFLOW) {
            overflow.store(true, Ordering::Relaxed);
            return;
        }
        out.convert_from_f32_slice(src);
    });
    !overflow.into_inner()
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

fn init() -> Result<CudaGpu, String> {
    if std::env::var_os("SSD_LLM_NO_CUDA").is_some_and(|v| !v.is_empty() && v != "0") {
        return Err("disabled by SSD_LLM_NO_CUDA".into());
    }
    add_cuda_dll_dirs();
    // cudarc panics when the driver library can't be loaded (no NVIDIA
    // driver installed); treat that as "no GPU" without printing a panic.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(init_device);
    std::panic::set_hook(prev_hook);
    let gpu = match result {
        Ok(r) => r?,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            return Err(format!("CUDA libraries could not be loaded: {msg}"));
        }
    };
    tracing::debug!("CUDA backend ready: {}", gpu.description());
    Ok(gpu)
}

/// The Windows CUDA installer doesn't always put the toolkit's DLL folder on
/// PATH (CUDA 13 moved the DLLs to `bin\x64`), so NVRTC isn't found even
/// though it's installed. Append `%CUDA_PATH%\bin\x64` and `%CUDA_PATH%\bin`
/// (or the newest default install folder) to this process's PATH before
/// cudarc loads the libraries.
fn add_cuda_dll_dirs() {
    #[cfg(windows)]
    {
        // CUDA_PATH is set by the installer, but terminals opened before the
        // install don't have it: fall back to the newest default v13.x folder.
        let root = std::env::var_os("CUDA_PATH")
            .map(std::path::PathBuf::from)
            .or_else(newest_default_cuda_dir);
        let Some(root) = root else {
            return;
        };
        let mut paths: Vec<_> = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default();
        for dir in [root.join("bin").join("x64"), root.join("bin")] {
            if dir.is_dir() && !paths.contains(&dir) {
                paths.push(dir);
            }
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            // Windows: the environment is guarded by a process-wide lock, so
            // this is sound even with other threads running.
            std::env::set_var("PATH", joined);
        }
    }
}

#[cfg(windows)]
fn newest_default_cuda_dir() -> Option<std::path::PathBuf> {
    let base = std::path::PathBuf::from(std::env::var_os("ProgramFiles")?)
        .join("NVIDIA GPU Computing Toolkit")
        .join("CUDA");
    let version = |name: &str| -> Option<(u32, u32)> {
        let (major, minor) = name.strip_prefix('v')?.split_once('.')?;
        Some((major.parse().ok()?, minor.parse().ok()?))
    };
    std::fs::read_dir(&base)
        .ok()?
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            let v = version(&name)?;
            (v.0 == 13).then_some((v, name))
        })
        .max()
        .map(|(_, name)| base.join(name))
}

fn init_device() -> Result<CudaGpu, String> {
    let ordinal = env_usize("SSD_LLM_CUDA_DEVICE").unwrap_or(0);
    let count = CudaContext::device_count().map_err(|e| format!("CUDA driver: {e}"))?;
    if count <= 0 {
        return Err("no CUDA devices found".into());
    }
    if ordinal >= count as usize {
        return Err(format!(
            "SSD_LLM_CUDA_DEVICE={ordinal} but only {count} device(s) present"
        ));
    }
    let ctx = CudaContext::new(ordinal).map_err(|e| format!("CUDA context: {e}"))?;
    let name = ctx.name().unwrap_or_else(|_| "NVIDIA GPU".into());
    let attr = |a| ctx.attribute(a).map_err(|e| format!("device query: {e}"));
    let cc = (
        attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
    );
    let (free, total) = ctx.mem_get_info().map_err(|e| format!("VRAM query: {e}"))?;

    let module = load_kernels(&ctx, cc)?;
    let load = |n: &str| {
        module
            .load_function(n)
            .map_err(|e| format!("kernel {n}: {e}"))
    };
    let matvec = load("matvec_f16w")?;
    let gate_up = load("swiglu_gate_up_f16w")?;
    let matmul = load("matmul_f16w")?;
    let silu_mul = load("silu_mul")?;

    let budget = env_usize("SSD_LLM_CUDA_VRAM_MB")
        .map(|mb| mb << 20)
        .unwrap_or_else(|| free.saturating_sub(VRAM_RESERVE));
    let stream = ctx.default_stream();
    let staging = Staging::new(&ctx)
        .map_err(|e| warn!("pinned staging buffers unavailable, uploads will be slower: {e}"))
        .ok();

    let gpu = CudaGpu {
        name,
        compute_capability: cc,
        total_mem: total,
        budget,
        inner: Mutex::new(Inner {
            ctx,
            stream,
            _module: module,
            matvec,
            gate_up,
            matmul,
            silu_mul,
            cache: WeightCache::new(budget),
            rejected: HashSet::new(),
            staging,
            failed: false,
        }),
    };
    self_test(&gpu)?;
    Ok(gpu)
}

/// Compile the kernels for this exact GPU. Native code (cubin) is preferred:
/// it loads even when the toolkit's NVRTC is newer than the installed driver,
/// which PTX does not. PTX for the same architecture is the fallback.
fn load_kernels(ctx: &Arc<CudaContext>, cc: (i32, i32)) -> Result<Arc<CudaModule>, String> {
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
    let sm = format!("sm_{}{}", cc.0, cc.1);
    let compute = format!("compute_{}{}", cc.0, cc.1);

    let cubin_err = match compile_cubin(KERNELS, &sm) {
        Ok(bin) => match ctx.load_module(Ptx::from_binary(bin)) {
            Ok(m) => return Ok(m),
            Err(e) => format!("loading {sm} binary: {e}"),
        },
        Err(e) => format!("compiling for {sm}: {e}"),
    };
    warn!("CUDA: {cubin_err}; trying PTX for {compute}");
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture={compute}"), "-std=c++17".into()],
        ..Default::default()
    };
    match compile_ptx_with_opts(KERNELS, opts) {
        Ok(ptx) => ctx.load_module(ptx).map_err(|e| {
            format!(
                "{cubin_err}; loading {compute} PTX: {e} \
                 (if the PTX version is unsupported, update the NVIDIA driver)"
            )
        }),
        Err(e) => Err(format!("NVRTC: {cubin_err}; compiling for {compute}: {e}")),
    }
}

/// Compile CUDA C to a native cubin for `arch` (e.g. `sm_120`) with NVRTC.
/// cudarc's safe API only returns PTX, so this uses its raw bindings.
fn compile_cubin(src: &str, arch: &str) -> Result<Vec<u8>, String> {
    use cudarc::nvrtc::{result, sys};
    use std::ffi::{CStr, CString};

    let src = CString::new(src).map_err(|e| e.to_string())?;
    let prog = result::create_program(&src, None).map_err(|e| format!("{e:?}"))?;
    let options = [
        format!("--gpu-architecture={arch}"),
        "-std=c++17".to_string(),
    ];
    // SAFETY: `prog` is a live program from create_program; it is destroyed
    // exactly once below, and the buffers passed to NVRTC are sized from the
    // matching *Size queries.
    let out = unsafe {
        let compiled = result::compile_program(prog, &options);
        let out = match compiled {
            Ok(()) => {
                let mut size = 0usize;
                sys::nvrtcGetCUBINSize(prog, &mut size)
                    .result()
                    .map_err(|e| format!("{e:?}"))
                    .and_then(|()| {
                        let mut bin = vec![0u8; size];
                        sys::nvrtcGetCUBIN(prog, bin.as_mut_ptr().cast())
                            .result()
                            .map(|()| bin)
                            .map_err(|e| format!("{e:?}"))
                    })
            }
            Err(e) => {
                let log = result::get_program_log(prog)
                    .map(|l| CStr::from_ptr(l.as_ptr()).to_string_lossy().into_owned())
                    .unwrap_or_default();
                Err(format!("{e:?}: {log}"))
            }
        };
        let _ = result::destroy_program(prog);
        out
    };
    out
}

/// Run a matvec and a SwiGLU block on random data and compare with the CPU,
/// so a broken kernel or driver disables the backend instead of producing
/// garbage tokens.
fn self_test(gpu: &CudaGpu) -> Result<(), String> {
    let (rows, cols) = (96usize, 1032usize); // cols % 8 == 0 → vectorized path
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let w2: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let w3: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let close = |a: &[f32], b: &[f32]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(p, q)| (p - q).abs() <= 2e-2 + 2e-2 * q.abs())
    };

    let want = crate::metal::compute::matvec_f32_simd(&w, &x, rows, cols);
    let got = gpu
        .matvec_f32(&w, &x, rows, cols)
        .ok_or("self-test: matvec did not run on the GPU")?;
    if !close(&got, &want) {
        return Err("self-test: GPU matvec does not match the CPU".into());
    }

    // FFN with n_embd = cols, n_ff = rows (w3 reshaped as cols × rows).
    let want = crate::inference::feed_forward::feed_forward(&x, &w, &w2, &w3, cols);
    let got = gpu
        .feed_forward_f32(&x, &w, &w2, &w3, cols)
        .ok_or("self-test: FFN did not run on the GPU")?;
    if !close(&got, &want) {
        return Err("self-test: GPU FFN does not match the CPU".into());
    }

    // Drop the test tensors from VRAM.
    let mut g = gpu.inner.lock().map_err(|_| "self-test: lock poisoned")?;
    g.cache = WeightCache::new(gpu.budget);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::compute::{fused_qkv_f32_cpu, matvec_f32_simd};

    fn gpu() -> Option<&'static CudaGpu> {
        let g = CudaGpu::global();
        if g.is_none() {
            eprintln!(
                "skipping CUDA test: {}",
                CudaGpu::init_error().unwrap_or_default()
            );
        }
        g
    }

    fn data(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 1000.0 - 0.5)
            .collect()
    }

    /// Weights as the GPU stores them (rounded to fp16), so the CPU reference
    /// differs from the GPU only in summation order.
    fn f16r(w: &[f32]) -> Vec<f32> {
        w.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 + 1e-4 * w.abs(),
                "mismatch at {i}: gpu={g} cpu={w}"
            );
        }
    }

    #[test]
    fn test_cuda_matvec_matches_cpu_vectorized_and_scalar_paths() {
        let Some(g) = gpu() else { return };
        // in_dim % 8 == 0 (uint4 path) and in_dim odd (scalar path)
        for (rows, cols) in [(512, 4096), (300, 1001)] {
            let w = data(rows * cols, 1);
            let x = data(cols, 2);
            let got = g.matvec_f32(&w, &x, rows, cols).expect("ran on GPU");
            assert_close(&got, &matvec_f32_simd(&f16r(&w), &x, rows, cols));
        }
    }

    /// A weight larger than one staging buffer, with a partial last piece,
    /// exercises the double-buffered upload.
    #[test]
    fn test_cuda_upload_spanning_staging_buffers() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (4099, 4104);
        assert!(rows * cols > STAGING_ELEMS && (rows * cols) % STAGING_ELEMS != 0);
        let w = data(rows * cols, 11);
        let x = data(cols, 12);
        let got = g.matvec_f32(&w, &x, rows, cols).expect("ran on GPU");
        assert_close(&got, &matvec_f32_simd(&f16r(&w), &x, rows, cols));
    }

    #[test]
    fn test_to_f16_flags_only_finite_values_out_of_range() {
        let ok = [65504.0, -65519.0, f32::INFINITY, f32::NAN, 1.5];
        let mut out = vec![half::f16::ZERO; ok.len()];
        assert!(to_f16(&ok, &mut out));
        assert_eq!(out[0].to_f32(), 65504.0);
        assert_eq!(out[1].to_f32(), -65504.0);
        assert!(out[2].is_infinite() && out[3].is_nan());
        assert_eq!(out[4].to_f32(), 1.5);
        for bad in [65520.0, -1e6] {
            let mut out = [half::f16::ZERO];
            assert!(!to_f16(&[bad], &mut out), "{bad} should not fit in fp16");
        }
    }

    #[test]
    fn test_cuda_qkv_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n_embd, q_dim, kv_dim) = (1024, 1024, 256);
        let (wq, wk, wv) = (
            data(q_dim * n_embd, 3),
            data(kv_dim * n_embd, 4),
            data(kv_dim * n_embd, 5),
        );
        let x = data(n_embd, 6);
        let (q, k, v) = g
            .qkv_f32(&wq, &wk, &wv, &x, q_dim, kv_dim, n_embd)
            .expect("ran on GPU");
        let (cq, ck, cv) = fused_qkv_f32_cpu(
            &f16r(&wq),
            &f16r(&wk),
            &f16r(&wv),
            &x,
            q_dim,
            kv_dim,
            n_embd,
        );
        assert_close(&q, &cq);
        assert_close(&k, &ck);
        assert_close(&v, &cv);
    }

    #[test]
    fn test_cuda_ffn_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n_embd, n_ff) = (512, 1376);
        let (wg, wu, wd) = (
            data(n_ff * n_embd, 7),
            data(n_ff * n_embd, 8),
            data(n_embd * n_ff, 9),
        );
        let x = data(n_embd, 10);
        let got = g
            .feed_forward_f32(&x, &wg, &wu, &wd, n_embd)
            .expect("ran on GPU");
        let want = crate::inference::feed_forward::feed_forward(
            &x,
            &f16r(&wg),
            &f16r(&wu),
            &f16r(&wd),
            n_embd,
        );
        assert_close(&got, &want);
    }

    /// Token counts that are not a multiple of the 16-token tile, and both
    /// the vectorized (in_dim % 8 == 0) and scalar kernel paths.
    #[test]
    fn test_cuda_matmul_matches_cpu() {
        let Some(g) = gpu() else { return };
        for (out_dim, in_dim, n_tok) in [(256, 512, 37), (300, 500, 5), (256, 512, 1)] {
            let w = data(out_dim * in_dim, 11);
            let xs = data(n_tok * in_dim, 12);
            let got = g
                .matmul_f32(&w, &xs, n_tok, out_dim, in_dim)
                .expect("ran on GPU");
            let want =
                crate::metal::compute::matmul_f32_cpu(&f16r(&w), &xs, n_tok, out_dim, in_dim);
            assert_close(&got, &want);
        }
    }

    #[test]
    fn test_cuda_ffn_batched_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n_embd, n_ff, n_tok) = (512, 1376, 20);
        let (wg, wu, wd) = (
            data(n_ff * n_embd, 7),
            data(n_ff * n_embd, 8),
            data(n_embd * n_ff, 9),
        );
        let xs = data(n_tok * n_embd, 10);
        let got = g
            .feed_forward_batched_f32(&xs, n_tok, &wg, &wu, &wd, n_embd)
            .expect("ran on GPU");
        let want = crate::metal::compute::feed_forward_batched_f32_cpu(
            &xs,
            n_tok,
            &f16r(&wg),
            &f16r(&wu),
            &f16r(&wd),
            n_embd,
        );
        // Outputs reach ~3000 here, so compare relative to their scale:
        // GPU and CPU sum in different orders.
        let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5 * scale,
                "mismatch at {i}: gpu={g} cpu={w}"
            );
        }
    }

    #[test]
    fn test_cuda_declines_small_or_short_inputs() {
        let Some(g) = gpu() else { return };
        let w = data(64 * 64, 11);
        let x = data(64, 12);
        assert!(g.matvec_f32(&w, &x, 64, 64).is_none(), "tiny → CPU");
        let w = data(1000, 13);
        let x = data(4096, 14);
        assert!(
            g.matvec_f32(&w, &x, 512, 4096).is_none(),
            "short weight → CPU"
        );
    }
}
