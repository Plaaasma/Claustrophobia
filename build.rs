//! Force-link the CUDA libtorch backend when the `nn` feature is enabled AND a
//! CUDA libtorch is present. This is the ONLY thing that makes
//! `tch::Cuda::is_available()` return true: libtorch registers its CUDA backend
//! from a static initializer in `torch_cuda` that the linker would otherwise
//! drop because nothing in `torch-sys`'s Rust surface references it directly.
//!
//! GATING — this build script is a no-op for the default zero-dep build:
//!   * No build-dependencies in the primary path (so the std-only `cargo build`
//!     runs this, hits the `nn`-off `return`, and links nothing extra).
//!   * The optional `nn-tf32` feature compiles a tiny `cc` shim; that is the
//!     only path that pulls a build-dependency, and it is off by default.
//!
//! Windows: `/INCLUDE:?warp_size@cuda@at@@YAHXZ` pins one symbol exported by
//! `torch_cuda.lib` (this is exactly what PyTorch's own TorchConfig.cmake does).
//! Linux: `--no-as-needed` + re-emitting `-ltorch_cuda -lc10_cuda` defeats
//! `ld --as-needed` dropping the 0-referenced `DT_NEEDED`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Declare the custom cfgs (`sm121_engine` emitted by build_sm121, `trt_engine`
    // by build_trt, each on success) so the default/`nn`/Windows builds never
    // warn about an unexpected cfg.
    println!("cargo:rustc-check-cfg=cfg(sm121_engine)");
    println!("cargo:rustc-check-cfg=cfg(trt_engine)");

    // BUILD PROVENANCE (data_audit S3/S7): QUORIDOR_BUILD_SHA = short git HEAD,
    // stamped into shard manifests by `write_samples_stamped` so a shard can be
    // traced to the binary that produced it. MUST run before the `nn` gate
    // below — the std-only build compiles sample.rs too and `env!` would fail
    // unset. Spark boxes are scp-synced (no .git): fall back to "unknown"
    // rather than erroring, and only watch .git files that exist (a
    // rerun-if-changed on a missing path would force a rebuild every run).
    emit_build_sha();

    // DEFAULT (no nn) -> exit immediately: zero effect on the std-only build.
    if std::env::var_os("CARGO_FEATURE_NN").is_none() {
        return;
    }

    // Optional TF32 shim — only under `nn-tf32`. Default/plain-`nn` never hit cc.
    #[cfg(feature = "nn-tf32")]
    build_tf32_shim();

    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // sm_121 custom CUDA engine (`nn-sm121`) — Linux-only, toolchain-gated, NO-OP
    // for the default build / on Windows. Independent of the torch-CUDA link
    // below (it must run even on a CPU-only torch box), so it goes first.
    build_sm121(os.as_str());

    // TensorRT inference shim (`nn-trt`) — Linux-only, degrades to a no-op (no
    // `trt_engine` cfg -> the Rust backend module stays uncompiled and runtime
    // selection falls back to tch) when the TRT headers/libs are absent. Like
    // the sm121 engine it must run even on a CPU-only torch box.
    #[cfg(feature = "nn-trt")]
    build_trt(os.as_str());
    let lib_dir = libtorch_lib_dir();

    // CPU-only nn build (no CUDA libtorch present) -> exit, CPU nn untouched.
    let has_cuda = lib_dir
        .as_ref()
        .map(|d| {
            d.join("torch_cuda.lib").exists()       // windows import lib
                || d.join("libtorch_cuda.so").exists() // linux shared lib
        })
        .unwrap_or(false);
    if !has_cuda {
        return;
    }

    if let Some(d) = &lib_dir {
        println!("cargo:rustc-link-search=native={}", d.display());
    }

    // PIPE shim (`nn-cudagraph`) calls c10::cuda streams/events/graph + the CUDA
    // runtime directly, so the final link needs c10_cuda (torch/lib, already on the
    // search path) and the CUDA runtime import lib (cudart, in $CUDA_PATH/lib/x64).
    // The plain `nn` / `nn-tf32` builds do NOT reference these symbols, so this is
    // gated to the feature and never widens the default link surface.
    #[cfg(feature = "nn-cudagraph")]
    link_pipe_cuda(os.as_str());

    match os.as_str() {
        // Pin torch_cuda.dll's import so its static-init registers the CUDA
        // backend. ?warp_size@cuda@at@@YAHXZ == int at::cuda::warp_size().
        //
        // torch-sys emits `rustc-link-lib=torch_cuda`, but that only reaches the
        // link of targets that actually reference torch-sys. A fully `#[cfg]`-gated
        // -out integration test (e.g. tests/sm121_parity.rs on Windows) compiles to
        // an EMPTY crate that never pulls torch-sys's native libs — yet this build
        // script's `rustc-link-arg` (/INCLUDE) DOES apply to every quoridor target,
        // leaving warp_size forced-but-unresolvable (LNK2001). So pass torch_cuda.lib
        // as a direct link-arg too (resolved via the /LIBPATH emitted above), making
        // the forced symbol resolvable on EVERY quoridor target. Duplicate with
        // torch-sys's copy on normal targets is harmless (the linker dedups).
        "windows" => {
            println!("cargo:rustc-link-arg=torch_cuda.lib");
            println!("cargo:rustc-link-arg=/INCLUDE:?warp_size@cuda@at@@YAHXZ");
        }
        // Defeat ld --as-needed dropping the 0-referenced torch_cuda DT_NEEDED.
        // The libs MUST be emitted as ordered link-ARGS (not `rustc-link-lib`):
        // cargo places `rustc-link-lib` `-l` flags in a separate, earlier group
        // that the linker has already passed under its default `--as-needed`, so
        // `--no-as-needed` never applies to them and the DT_NEEDED is dropped.
        // Passing them as link-args keeps them adjacent to `--no-as-needed`, then
        // we restore `--as-needed` so unrelated system libs are still pruned.
        "linux" => {
            println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
            println!("cargo:rustc-link-arg=-ltorch_cuda");
            println!("cargo:rustc-link-arg=-lc10_cuda");
            println!("cargo:rustc-link-arg=-Wl,--as-needed");
        }
        _ => {}
    }
}

/// Emit `QUORIDOR_BUILD_SHA` (short git HEAD, else "unknown") for the label-
/// convention manifest stamp. Best-effort by design: provenance must never
/// break a build (spark boxes have no .git; CI-less rebuilds mid-edit are
/// stamped with the sha they started from — the stamp is a tracer, not a seal).
fn emit_build_sha() {
    // Re-stamp when HEAD moves: watch .git/HEAD and, when HEAD is a symbolic
    // ref, the branch file it points at — but ONLY files that exist (cargo
    // treats a missing rerun-if-changed path as "always rerun", which would
    // force a per-build recompile on the scp-synced spark boxes).
    let head = PathBuf::from(".git/HEAD");
    if head.exists() {
        println!("cargo:rerun-if-changed=.git/HEAD");
        if let Ok(s) = std::fs::read_to_string(&head) {
            if let Some(r) = s.trim().strip_prefix("ref: ") {
                let branch = PathBuf::from(".git").join(r.trim());
                if branch.exists() {
                    println!("cargo:rerun-if-changed={}", branch.display());
                }
            }
        }
    }
    let sha = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=QUORIDOR_BUILD_SHA={sha}");
}

fn libtorch_lib_dir() -> Option<PathBuf> {
    // NOTE: torch-sys 0.23 does NOT emit `cargo:libtorch_lib`, so this branch is
    // currently inert (kept only in case a future torch-sys exports it). The
    // LOAD-BEARING path below is the `LIBTORCH_USE_PYTORCH` python query, which
    // requires python + an importable `torch` AT BUILD TIME (.cargo/config.toml
    // sets LIBTORCH_USE_PYTORCH=1; on Spark `sparkenv` exports it).
    if let Some(d) = std::env::var_os("DEP_TCH_LIBTORCH_LIB") {
        return Some(PathBuf::from(d));
    }
    if std::env::var_os("LIBTORCH_USE_PYTORCH").is_some() {
        let py = std::env::var("PYTHON")
            .unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() });
        if let Ok(out) = Command::new(py)
            .args([
                "-c",
                "import torch,os;print(os.path.join(os.path.dirname(torch.__file__),'lib'))",
            ])
            .output()
        {
            if out.status.success() {
                let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !p.is_empty() {
                    return Some(PathBuf::from(p));
                }
            }
        }
    }
    std::env::var_os("LIBTORCH").map(|p| PathBuf::from(p).join("lib"))
}

/// Emit the extra link directives the PIPE shim needs: `c10_cuda` (CUDA half of
/// c10) and the CUDA runtime (`cudart`). Only under `nn-cudagraph`.
#[cfg(feature = "nn-cudagraph")]
fn link_pipe_cuda(os: &str) {
    // c10_cuda import lib lives next to torch_cuda in torch/lib (already searched).
    println!("cargo:rustc-link-lib=c10_cuda");
    // CUDA runtime import library (cudaEvent*/cudaStream* come from here).
    if let Some(inc) = cuda_include_dir() {
        // include/ -> ../lib/x64 (Windows) or ../lib64 (Linux).
        if let Some(root) = inc.parent() {
            let candidates = if os == "windows" {
                vec![root.join("lib").join("x64")]
            } else {
                vec![root.join("lib64"), root.join("lib")]
            };
            for c in candidates {
                if c.exists() {
                    println!("cargo:rustc-link-search=native={}", c.display());
                }
            }
        }
    }
    println!("cargo:rustc-link-lib=cudart");
}

/// Compile `csrc/torch_shim.cpp` (TF32 + channels_last + device-props) — only
/// under `nn-tf32`.
#[cfg(feature = "nn-tf32")]
fn build_tf32_shim() {
    println!("cargo:rerun-if-changed=csrc/torch_shim.cpp");
    let py = std::env::var("PYTHON")
        .unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() });
    let mut build = cc::Build::new();
    build.cpp(true).file("csrc/torch_shim.cpp");
    // The optional PIPE shim (CUDA graph + stream double-buffer) compiles into the
    // same static lib, only under `nn-cudagraph`. It needs the CUDA headers to do
    // anything (QUORIDOR_CUDA_SHIM, added below); without them it is all-fail stubs
    // and the Rust side stays on the eager path.
    #[cfg(feature = "nn-cudagraph")]
    {
        println!("cargo:rerun-if-changed=csrc/torch_pipe.cpp");
        build.file("csrc/torch_pipe.cpp");
    }
    if let Ok(out) = Command::new(&py)
        .args([
            "-c",
            "import torch.utils.cpp_extension as e;print('\\n'.join(e.include_paths()))",
        ])
        .output()
    {
        if out.status.success() {
            for inc in String::from_utf8_lossy(&out.stdout).lines() {
                let inc = inc.trim();
                if !inc.is_empty() {
                    build.include(inc);
                }
            }
        }
    }
    // The device-props path (`at::cuda::getDeviceProperties`) needs the CUDA
    // runtime headers, which are NOT in the torch wheel. Add `$CUDA_PATH/include`
    // and define QUORIDOR_CUDA_SHIM ONLY when found; otherwise the shim compiles
    // the no-CUDA stub and the Rust side falls back to `nvidia-smi`.
    if let Some(inc) = cuda_include_dir() {
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        build.include(&inc);
        build.define("QUORIDOR_CUDA_SHIM", None);
    }
    if cfg!(windows) {
        build.flag_if_supported("/std:c++17");
    } else {
        build.flag_if_supported("-std=c++17");
    }
    build.compile("quoridor_torch_shim");
}

/// Compile the sm_121 custom CUDA inference engine (`csrc/sm121/engine.cu`,
/// cuDNN convs + cuBLAS GEMMs) into a static lib and emit its link flags. This
/// runs ONLY under `nn-sm121` (gated on the cargo feature env var), ONLY on
/// Linux, and ONLY when a CUDA-13/sm_121 toolchain is present. On ANY missing
/// piece it is a NO-OP that DEGRADES (does not hard-error): the `sm121_engine`
/// cfg is simply not emitted, so the Rust FFI module stays uncompiled and
/// `select_evaluator` falls back to the torch oracle. The default build and the
/// Windows `nn` build never reach the body (feature off / os guard).
fn build_sm121(os: &str) {
    if std::env::var_os("CARGO_FEATURE_NN_SM121").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed=csrc/sm121/engine.cu");
    println!("cargo:rerun-if-changed=csrc/sm121/engine.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=QUORIDOR_SM121_O2");

    // Linux-only. The Windows `nn` build is unaffected: the feature is off there,
    // and even if forced on this returns before nvcc is ever invoked.
    if os != "linux" {
        println!("cargo:warning=nn-sm121: skipped (target_os={os}; engine is Linux-only)");
        return;
    }

    let cuda = match sm121_cuda_home() {
        Some(c) => c,
        None => {
            println!(
                "cargo:warning=nn-sm121: no CUDA toolkit found (set CUDA_HOME) — \
                 engine disabled, runtime falls back to torch"
            );
            return;
        }
    };
    let nvcc = cuda.join("bin/nvcc");
    if !nvcc.exists() {
        println!(
            "cargo:warning=nn-sm121: nvcc missing at {} — engine disabled, falling back to torch",
            nvcc.display()
        );
        return;
    }

    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR set by cargo");
    let obj = format!("{out_dir}/sm121_engine.o");
    let lib = format!("{out_dir}/libquoridor_sm121.a");
    let inc_cuda = cuda.join("include");
    let inc_sbsa = cuda.join("targets/sbsa-linux/include"); // cublas_v2.h on aarch64

    // nvcc 13.0 has a known sm_121 `-O3` miscompile (llama.cpp #18331); QUORIDOR_SM121_O2
    // forces the safe -O2 path.
    let opt = if std::env::var_os("QUORIDOR_SM121_O2").is_some() { "-O2" } else { "-O3" };

    // Single whole-program `.cu` (no RDC / -dlink trap). cudnn.h is on the default
    // aarch64 system include path (/usr/include/aarch64-linux-gnu).
    let status = Command::new(&nvcc)
        .args([
            "-c",
            "csrc/sm121/engine.cu",
            "-o",
            &obj,
            "-std=c++17",
            opt,
            "-arch=sm_121a",
            "-Xcompiler",
            "-fPIC",
        ])
        .arg(format!("-I{}", inc_cuda.display()))
        .arg(format!("-I{}", inc_sbsa.display()))
        .status();
    if !matches!(&status, Ok(s) if s.success()) {
        println!(
            "cargo:warning=nn-sm121: nvcc compile failed ({status:?}) — engine disabled, \
             falling back to torch"
        );
        return;
    }

    let ar = Command::new("ar").args(["crs", &lib, &obj]).status();
    if !matches!(&ar, Ok(s) if s.success()) {
        println!("cargo:warning=nn-sm121: ar failed ({ar:?}) — engine disabled, falling back to torch");
        return;
    }

    // Link the static engine + the CUDA libs it calls.
    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=quoridor_sm121");
    let lib64 = cuda.join("lib64");
    if lib64.exists() {
        println!("cargo:rustc-link-search=native={}", lib64.display());
    }
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    // cudart/cublas (cublasGemmEx) + cudnn (legacy conv) + libstdc++ for the C++
    // host code in engine.cu. cublasLt/cudnn_graph linked too (harmless, present).
    for l in ["cudart", "cublas", "cublasLt", "cudnn", "cudnn_graph", "stdc++"] {
        println!("cargo:rustc-link-lib={l}");
    }
    // cuDNN 9 dlopens its engine sub-libs at runtime; pin the rpaths so the binary
    // finds them without LD_LIBRARY_PATH (sparkenv also exports it).
    if lib64.exists() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib64.display());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/aarch64-linux-gnu");

    // Engine linked: enable the Rust FFI module + the Sm121 selection branch.
    println!("cargo:rustc-cfg=sm121_engine");
}

/// Compile the TensorRT pipe shim (`csrc/trt_pipe.cpp`) and emit its link flags
/// — ONLY under `nn-trt`, ONLY on Linux, and ONLY when the TensorRT headers +
/// libs and the CUDA runtime headers are all present. On ANY missing piece it
/// DEGRADES (warning, no `trt_engine` cfg): the Rust backend module stays
/// uncompiled and `trt_backend_from_env` reports the backend as not compiled
/// in, so the tch path runs unconditionally. The default build / Windows `nn`
/// build never reach the body (feature off), and even a forced `nn-trt` on
/// Windows exits before cc is invoked.
///
/// Locations (pip-wheel layout per docs/trt_probe.md — no apt packages):
/// * headers: `QUORIDOR_TRT_INCLUDE`, else `$HOME/trt/include` (the TRT OSS
///   headers matching the wheel), else the system include dirs.
/// * libs:    `QUORIDOR_TRT_LIB`, else the `tensorrt_libs` pip package dir
///   (queried via python), else a `~/.local/.../site-packages/tensorrt_libs`
///   glob. The wheel ships only the versioned soname (`libnvinfer.so.11`, no
///   `.so` symlink), so it is linked via `-l:<soname>` and rpath'd.
#[cfg(feature = "nn-trt")]
fn build_trt(os: &str) {
    println!("cargo:rerun-if-changed=csrc/trt_pipe.cpp");
    println!("cargo:rerun-if-env-changed=QUORIDOR_TRT_INCLUDE");
    println!("cargo:rerun-if-env-changed=QUORIDOR_TRT_LIB");

    if os != "linux" {
        println!("cargo:warning=nn-trt: skipped (target_os={os}; TensorRT shim is Linux-only)");
        return;
    }
    let Some(trt_inc) = trt_include_dir() else {
        println!(
            "cargo:warning=nn-trt: TensorRT headers not found (set QUORIDOR_TRT_INCLUDE to a \
             dir containing NvInfer.h, e.g. the TRT OSS include/ matching the pip wheel) — \
             backend disabled, runtime falls back to tch"
        );
        return;
    };
    let Some((trt_lib_dir, nvinfer_soname)) = trt_lib_dir() else {
        println!(
            "cargo:warning=nn-trt: libnvinfer not found (pip wheel `tensorrt_libs` missing? \
             set QUORIDOR_TRT_LIB) — backend disabled, runtime falls back to tch"
        );
        return;
    };
    let Some(cuda) = sm121_cuda_home() else {
        println!(
            "cargo:warning=nn-trt: no CUDA toolkit found (set CUDA_HOME) — backend disabled, \
             runtime falls back to tch"
        );
        return;
    };
    let cuda_inc = cuda.join("include");
    if !cuda_inc.join("cuda_runtime_api.h").exists() {
        println!(
            "cargo:warning=nn-trt: cuda_runtime_api.h missing under {} — backend disabled",
            cuda_inc.display()
        );
        return;
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("csrc/trt_pipe.cpp")
        .include(&trt_inc)
        .include(&cuda_inc)
        .define("QUORIDOR_TRT_SHIM", None)
        .flag_if_supported("-std=c++17");
    if let Err(e) = build.try_compile("quoridor_trt_pipe") {
        println!(
            "cargo:warning=nn-trt: shim compile failed ({e}) — backend disabled, runtime \
             falls back to tch"
        );
        return;
    }

    // Link nvinfer by its exact versioned soname (`-l:` — the wheel has no
    // unversioned symlink) and rpath the wheel dir so the binary runs without
    // LD_LIBRARY_PATH. cudart for the shim's direct cuda* calls.
    println!("cargo:rustc-link-search=native={}", trt_lib_dir.display());
    println!("cargo:rustc-link-arg=-l:{nvinfer_soname}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", trt_lib_dir.display());
    let lib64 = cuda.join("lib64");
    if lib64.exists() {
        println!("cargo:rustc-link-search=native={}", lib64.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib64.display());
    }
    println!("cargo:rustc-link-lib=cudart");

    // Shim linked: enable the Rust backend module + the Trt selection branch.
    println!("cargo:rustc-cfg=trt_engine");
}

/// Locate a dir containing `NvInfer.h`. `QUORIDOR_TRT_INCLUDE` first, then
/// `$HOME/trt/include` (the conventional spot for the TRT OSS headers on the
/// Sparks), then the system include dirs.
#[cfg(feature = "nn-trt")]
fn trt_include_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("QUORIDOR_TRT_INCLUDE") {
        let p = PathBuf::from(d);
        if p.join("NvInfer.h").exists() {
            return Some(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join("trt/include"));
    }
    candidates.push(PathBuf::from("/usr/include/aarch64-linux-gnu"));
    candidates.push(PathBuf::from("/usr/include/x86_64-linux-gnu"));
    candidates.push(PathBuf::from("/usr/include"));
    candidates.push(PathBuf::from("/usr/local/tensorrt/include"));
    candidates.into_iter().find(|p| p.join("NvInfer.h").exists())
}

/// Locate the dir holding `libnvinfer.so*` and return `(dir, soname)`.
/// `QUORIDOR_TRT_LIB` first, then the `tensorrt_libs` pip package (via python),
/// then a `~/.local` site-packages glob.
#[cfg(feature = "nn-trt")]
fn trt_lib_dir() -> Option<(PathBuf, String)> {
    let find_soname = |dir: &PathBuf| -> Option<String> {
        let entries = std::fs::read_dir(dir).ok()?;
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n == "libnvinfer.so" || n.starts_with("libnvinfer.so."))
            .collect();
        // Prefer the shortest name (`libnvinfer.so` > `libnvinfer.so.11` >
        // `libnvinfer.so.11.1.0`) — the soname the runtime loader wants.
        names.sort_by_key(|n| n.len());
        names.into_iter().next()
    };

    if let Some(d) = std::env::var_os("QUORIDOR_TRT_LIB") {
        let p = PathBuf::from(d);
        if let Some(so) = find_soname(&p) {
            return Some((p, so));
        }
    }
    // The tensorrt_libs pip package dir (authoritative for the wheel install).
    let py = std::env::var("PYTHON").unwrap_or_else(|_| "python3".into());
    if let Ok(out) = Command::new(&py)
        .args(["-c", "import tensorrt_libs,os;print(os.path.dirname(tensorrt_libs.__file__))"])
        .output()
    {
        if out.status.success() {
            let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            if let Some(so) = find_soname(&p) {
                return Some((p, so));
            }
        }
    }
    // Last resort: glob the user site-packages.
    if let Some(home) = std::env::var_os("HOME") {
        let base = PathBuf::from(home).join(".local/lib");
        if let Ok(pys) = std::fs::read_dir(&base) {
            for e in pys.filter_map(|e| e.ok()) {
                let p = e.path().join("site-packages/tensorrt_libs");
                if let Some(so) = find_soname(&p) {
                    return Some((p, so));
                }
            }
        }
    }
    None
}

/// Locate a CUDA-13 toolkit root containing `bin/nvcc`. Honors `CUDA_HOME`/
/// `CUDA_PATH`, then the standard `/usr/local/cuda*` symlinks.
fn sm121_cuda_home() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(r) = std::env::var_os(var) {
            let p = PathBuf::from(r);
            if p.join("bin/nvcc").exists() {
                return Some(p);
            }
        }
    }
    for cand in ["/usr/local/cuda-13.0", "/usr/local/cuda-13", "/usr/local/cuda"] {
        let p = PathBuf::from(cand);
        if p.join("bin/nvcc").exists() {
            return Some(p);
        }
    }
    None
}

/// Locate the CUDA toolkit `include` dir (for `cuda_runtime_api.h`). Tries
/// `CUDA_PATH` then `CUDA_HOME`; `None` if neither yields an existing include.
#[cfg(feature = "nn-tf32")]
fn cuda_include_dir() -> Option<PathBuf> {
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(root) = std::env::var_os(var) {
            let inc = PathBuf::from(root).join("include");
            if inc.join("cuda_runtime_api.h").exists() {
                return Some(inc);
            }
        }
    }
    None
}
