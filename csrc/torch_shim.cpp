// libtorch FFI shim — compiled only under the `nn-tf32` feature.
//
// `tch` 0.23 exposes neither a global TF32 / matmul-precision setter, a
// `MemoryFormat`, nor a device-properties accessor, so this tiny shim reaches
// into ATen directly. All entry points are `extern "C"` and pass the opaque
// `at::Tensor*` handle that `torch-sys` uses (`tch::Tensor::as_mut_ptr` /
// `Tensor::from_ptr` on the Rust side).
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/core/grad_mode.h>
#include <string>

// ---- TF32 (fp32-on-CUDA path; no-op once the module runs in fp16) ----------
extern "C" void quoridor_enable_tf32(bool b) {
    at::globalContext().setAllowTF32CuBLAS(b);
    at::globalContext().setAllowTF32CuDNN(b);
    // libtorch 2.10: setAllowTF32CuBLAS alone no longer fully engages cuBLAS
    // TF32 — the float32 matmul precision gate supersedes it. "high" selects
    // TF32 for matmuls; "highest" forces true fp32. Mirror the bool so b=false
    // also restores strict fp32.
    at::globalContext().setFloat32MatmulPrecision(b ? std::string("high")
                                                    : std::string("highest"));
}

// ---- L1: channels_last (NHWC) relayout --------------------------------------
// Reads `t` (still owned by the caller) and returns a NEW owned tensor relaid to
// channels_last so cuDNN benchmark picks the Ada NHWC conv kernels. The caller
// (`Tensor::from_ptr`) takes ownership of the returned tensor.
extern "C" at::Tensor* quoridor_to_channels_last(at::Tensor* t) {
    return new at::Tensor(t->contiguous(at::MemoryFormat::ChannelsLast));
}

// Convert a parameter to channels_last IN PLACE (only 4D conv weights; others
// are left untouched). `set_` repoints the tensor's TensorImpl at the relaid-out
// storage, so the module — which shares that TensorImpl — picks up NHWC weights
// and cuDNN selects true NHWC kernels instead of transposing the input back.
extern "C" void quoridor_param_to_channels_last(at::Tensor* t) {
    if (t->dim() == 4) {
        // `set_` is an in-place op on a leaf param that (still) requires grad;
        // disable autograd for it (the C++ equivalent of `torch.no_grad()`),
        // exactly as PyTorch's own `model.to(memory_format=)` does.
        at::AutoGradMode no_grad(false);
        t->set_(t->contiguous(at::MemoryFormat::ChannelsLast));
    }
}

// ---- Capability detect: compute capability (sm major/minor) -----------------
// `at::cuda::getDeviceProperties` lives in <ATen/cuda/CUDAContext.h>, which
// transitively needs the CUDA runtime headers (cuda_runtime_api.h) — NOT bundled
// in the torch wheel. build.rs defines QUORIDOR_CUDA_SHIM and adds
// $CUDA_PATH/include only when those headers are found; otherwise this returns 0
// and the Rust side falls back to `nvidia-smi --query-gpu=compute_cap`.
#ifdef QUORIDOR_CUDA_SHIM
#include <ATen/cuda/CUDAContext.h>
extern "C" int quoridor_device_sm(int dev, int* major, int* minor) {
    auto* p = at::cuda::getDeviceProperties(dev);
    if (p == nullptr) {
        return 0;
    }
    *major = p->major;
    *minor = p->minor;
    return 1;
}
#else
extern "C" int quoridor_device_sm(int /*dev*/, int* /*major*/, int* /*minor*/) {
    return 0;
}
#endif
