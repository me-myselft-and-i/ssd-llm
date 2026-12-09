# Windows support

This fork supports native 64-bit Windows 10/11 CPU inference with SSD-backed
model loading. WSL is not required. Metal GPU acceleration remains available
on macOS. CUDA, DirectX, and Vulkan inference backends are not implemented.

## Install and build

Install [Rust](https://rustup.rs/) and the **Desktop development with C++**
workload from [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/).
Include the Windows SDK and MSVC x64 build tools. Open a new PowerShell window
after installation. The default `x86_64-pc-windows-msvc` Rust toolchain is the
recommended Windows build environment and is exercised by CI.

```powershell
git clone https://github.com/me-myselft-and-i/ssd-llm.git
Set-Location ssd-llm
git switch codex/windows-support
cargo build --release
.\target\release\ssd-llm.exe --help
```

To install the executable into your Cargo bin directory:

```powershell
cargo install --path .
ssd-llm --help
```

The Windows CI job also uploads `ssd-llm-windows-x64`, containing the release
executable, license, and this guide, to the workflow run's artifacts. Extract the artifact and run
`ssd-llm.exe` from PowerShell.

The prebuilt MSVC executable requires the
[Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
If Windows reports that `VCRUNTIME140.dll` is missing, install that runtime.
Running a prebuilt executable does not require Rust or Visual Studio Build Tools.

## Run a model

The downloader invokes `curl.exe`, supplied by current Windows 10/11 versions.
If downloading fails to start, check `Get-Command curl.exe`.

```powershell
ssd-llm pull 'Qwen/Qwen2-0.5B-Instruct-GGUF:qwen2-0_5b-instruct-q4_0.gguf'
ssd-llm models
ssd-llm info '.\models\qwen2-0_5b-instruct-q4_0.gguf'
ssd-llm run '.\models\qwen2-0_5b-instruct-q4_0.gguf' --memory-budget 2G --prompt 'Explain quantum computing' --max-tokens 32
ssd-llm serve '.\models\qwen2-0_5b-instruct-q4_0.gguf' --memory-budget 2G --host 127.0.0.1 --port 11434 --adaptive-memory --prompt-cache
```

In another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:11434/health
$requestBody = @{ prompt = 'Hello'; num_predict = 16; stream = $false } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:11434/api/generate -Method Post -ContentType 'application/json' -Body $requestBody
```

Press **Ctrl+C** or **Ctrl+Break** in the server's console to stop it gracefully.
When `--prompt-cache` is enabled, shutdown writes the cache file under
`.ssd-llm-cache` in the current directory. Forced process termination cannot
perform this save.

## Configuration discovery

Configuration lookup uses this precedence:

1. The file named by `SSD_LLM_CONFIG`, when set.
2. `ssd-llm.toml` in the current directory.
3. `%APPDATA%\ssd-llm\ssd-llm.toml`.

If `APPDATA` is unavailable, the per-user location falls back to
`%USERPROFILE%\AppData\Roaming\ssd-llm\ssd-llm.toml`.
Use `ssd-llm config` to inspect the discovered configuration and
`ssd-llm config --init` to generate a local file. Use explicit CLI options for
inference settings; this port does not extend the upstream configuration-to-CLI
wiring. Paths containing spaces or Unicode are supported; quote paths in PowerShell.

## Implementation and limits

- Model files are mapped read-only through `memmap2`. Upcoming tensor ranges
  are prefetched with the native `PrefetchVirtualMemory` API. Hints are
  best-effort and invalid/out-of-bounds ranges are ignored.
- Windows controls reclamation of mapped model pages. The Windows eviction
  hook deliberately performs no destructive discard: `DiscardVirtualMemory`
  requires writable pages and cannot safely replace the Unix hint here.
- `GlobalMemoryStatusEx` supplies total and available physical memory. Default
  pressure thresholds are 20%, 10%, and 5% available. Mach-specific snapshot
  categories are zero on Windows. This port adds real Windows measurements;
  it does not finish upstream integration of adaptive cache budgeting.
- KV-cache mappings are released before extending backing files, and files
  are closed before cleanup.
- The layer-cache budget is not a limit on total process RAM. Loaded layers
  are expanded to FP32; embeddings, output weights, KV caches, OS file cache,
  and temporary allocations also consume memory.
- Existing upstream model/quantization and inference limitations still apply.
  For example, the streaming loader currently handles F32, F16, BF16, Q4_0,
  Q8_0, and Q6_K; the compute module's larger quantization menu does not mean
  all of those formats are wired into layer loading.
- The tiny-model smoke test establishes native execution and API transport.
  It does not establish output quality, 70B readiness, or performance for
  models larger than system RAM. Those need separate hardware benchmarks.

## Validate

```powershell
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
python scripts\smoke_test.py --binary target\release\ssd-llm.exe
```

The smoke test uses only Python's standard library. It downloads a 1.2 MB
TinyStories model and checks its SHA-256 before use. It checks user/local/explicit
configuration precedence, Windows profile fallback, paths with spaces and
Unicode, CLI generation, API health, model listing, Ollama generation, OpenAI
chat, and Ctrl+Break shutdown with prompt-cache persistence. The console used
by the Windows test is isolated and hidden.

For offline testing, supply an existing small compatible GGUF model:

```powershell
python scripts\smoke_test.py --binary target\release\ssd-llm.exe --model 'C:\Models\test model.gguf'
```
