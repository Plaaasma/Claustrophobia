// Optional PIPE-phase shim — compiled ONLY under the `nn-cudagraph` feature AND
// only when the CUDA runtime headers are present (QUORIDOR_CUDA_SHIM). Provides a
// self-contained CUDA forward pipeline that owns its OWN `torch::jit::Module`
// (never marshals tch's CModule across FFI) and adds the two PIPE levers behind a
// single opaque handle:
//
//   L7 CUDA graph  — capture/replay the fixed-shape (b_max) forward + masked
//                    softmax, skipping per-launch overhead. Captured once after a
//                    warmup; runtime n != b_max falls back to an eager forward.
//   L5 stream H2D  — stage input/mask into pinned host buffers and issue the H2D
//                    on a dedicated copy stream, event-gating the compute stream,
//                    with optional double buffering so the copy can overlap.
//
// EVERY entry point is `extern "C"`, wrapped in try/catch, and returns a
// failure code on ANY c10/std error so the Rust side logs once and falls back to
// the eager tch path. Creation returning null, or run returning 0, must NEVER
// crash the process — that is the contract that lets this lever default ON only
// where it is proven green.
//
// When QUORIDOR_CUDA_SHIM is undefined (no CUDA headers) the entry points compile
// to stubs that always fail, so the Rust side uses the eager path unconditionally.

#include <cstdint>

#ifdef QUORIDOR_CUDA_SHIM

#include <torch/script.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/core/grad_mode.h>

#include <cstring>
#include <limits>
#include <vector>

namespace {

// Input/output dims come from the Rust side at create time (encode::PLANES /
// action::ACTION_COUNT) — hardcoding them here silently broke the pipe when the
// encoding grew from 7x9x9/140 to 16x9x9/209 (create threw a shape mismatch,
// the catch returned nullptr with no message, and every box quietly ran eager).
constexpr int64_t H = 9;
constexpr int64_t W = 9;
int64_t PLANES = 16;
int64_t ACTIONS = 209;
#define TENSOR_LEN (PLANES * H * W)

struct Pipe {
    torch::jit::Module module;
    torch::Device device;
    int b_max;
    bool half;
    bool channels_last;
    bool double_buffer;
    bool use_graph;       // graph requested
    bool graph_ready;     // capture succeeded

    // Pinned host staging (float input, bool mask). Double-buffered so the H2D of
    // the next wave can be issued while the current compute is still running.
    torch::Tensor in_host[2];
    torch::Tensor mask_host[2];
    // Device input/mask buffers (eager path), double-buffered to match.
    torch::Tensor in_dev[2];
    torch::Tensor mask_dev[2];
    // Pinned host output (probs (b_max,140) + value (b_max,)).
    torch::Tensor probs_host;
    torch::Tensor value_host;
    int buf;

    // Streams + events (L5). copy_stream issues H2D/D2H; compute_stream runs the
    // forward and waits on the copy event.
    c10::cuda::CUDAStream copy_stream;
    c10::cuda::CUDAStream compute_stream;
    at::cuda::CUDAEvent copy_done;
    at::cuda::CUDAEvent compute_done;

    // Graph (L7): static IO the captured region reads/writes, replayed at b_max.
    at::cuda::CUDAGraph graph;
    torch::Tensor g_in;     // (b_max,7,9,9) device, forward input dtype
    torch::Tensor g_mask;   // (b_max,140) bool device
    torch::Tensor g_probs;  // (b_max,140) float device
    torch::Tensor g_value;  // (b_max,) float device

    Pipe(torch::Device dev)
        : device(dev),
          copy_stream(c10::cuda::getStreamFromPool(false, dev.index())),
          compute_stream(c10::cuda::getStreamFromPool(false, dev.index())) {}
};

// Run the module forward + GPU masked-softmax. Returns probs (n,140 float) and
// writes value (n, float) to `value_out`. Mirrors nn.rs::eval_into exactly so the
// numerics match the eager gate.
torch::Tensor forward_probs(Pipe* p, const torch::Tensor& x, const torch::Tensor& mask,
                            torch::Tensor& value_out) {
    std::vector<torch::jit::IValue> in{x};
    auto out = p->module.forward(in).toTuple();
    int64_t n = x.size(0);
    auto logits = out->elements()[0].toTensor().reshape({n, ACTIONS});
    auto value = out->elements()[1].toTensor().reshape({n});
    double neg_inf = -std::numeric_limits<double>::infinity();
    auto probs = logits.masked_fill(mask, neg_inf).softmax(1, torch::kFloat);
    value_out = value.to(torch::kFloat);
    return probs;
}

// Prepare a device input tensor of the configured dtype/layout from a float
// device tensor (cast to half + relayout to channels_last as configured).
torch::Tensor to_forward_input(Pipe* p, torch::Tensor x) {
    if (p->half) {
        x = x.to(torch::kHalf);
    }
    if (p->channels_last) {
        x = x.contiguous(at::MemoryFormat::ChannelsLast);
    }
    return x;
}

void warm(Pipe* p, int n, int reps) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat).device(p->device);
    auto x0 = torch::zeros({n, PLANES, H, W}, opts);
    auto mask0 = torch::zeros({n, ACTIONS},
                              torch::TensorOptions().dtype(torch::kBool).device(p->device));
    c10::cuda::CUDAStreamGuard guard(p->compute_stream);
    for (int i = 0; i < reps; ++i) {
        torch::Tensor v;
        auto x = to_forward_input(p, x0);
        auto probs = forward_probs(p, x, mask0, v);
        (void)probs;
    }
    p->compute_stream.synchronize();
}

// Attempt CUDA-graph capture of the b_max forward. Best-effort: any throw leaves
// graph_ready=false and the pipe runs eager. Must be called AFTER warm() so the
// cuDNN benchmark algo is cached (capturing an autotune is illegal).
void try_capture(Pipe* p) {
    try {
        auto fopts = torch::TensorOptions()
                         .dtype(p->half ? torch::kHalf : torch::kFloat)
                         .device(p->device);
        p->g_in = torch::zeros({p->b_max, PLANES, H, W}, fopts);
        if (p->channels_last) {
            p->g_in = p->g_in.contiguous(at::MemoryFormat::ChannelsLast);
        }
        p->g_mask = torch::zeros({p->b_max, ACTIONS},
                                 torch::TensorOptions().dtype(torch::kBool).device(p->device));
        p->g_probs = torch::zeros({p->b_max, ACTIONS},
                                  torch::TensorOptions().dtype(torch::kFloat).device(p->device));
        p->g_value = torch::zeros({p->b_max},
                                  torch::TensorOptions().dtype(torch::kFloat).device(p->device));

        // A few forwards on the static input to settle allocator + cuDNN algo.
        {
            c10::cuda::CUDAStreamGuard guard(p->compute_stream);
            for (int i = 0; i < 3; ++i) {
                torch::Tensor v;
                auto probs = forward_probs(p, p->g_in, p->g_mask, v);
                p->g_probs.copy_(probs);
                p->g_value.copy_(v);
            }
            p->compute_stream.synchronize();
        }

        // Capture on the compute stream. ThreadLocal mode: the BatchingServer is
        // multithreaded, so Global capture would trip on another thread's op.
        {
            c10::cuda::CUDAStreamGuard guard(p->compute_stream);
            at::AutoGradMode no_grad(false);
            p->graph.capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
            torch::Tensor v;
            auto probs = forward_probs(p, p->g_in, p->g_mask, v);
            p->g_probs.copy_(probs);
            p->g_value.copy_(v);
            p->graph.capture_end();
            p->compute_stream.synchronize();
        }
        p->graph_ready = true;
    } catch (const std::exception& e) {
        p->graph_ready = false;
        try {
            p->graph.reset();
        } catch (...) {
        }
    }
}

}  // namespace

extern "C" void* quoridor_pipe_create(const char* model_path, int dev, int b_max,
                                      int half, int channels_last, int double_buffer,
                                      int try_graph, int planes, int actions) {
    try {
        if (planes > 0) PLANES = planes;
        if (actions > 0) ACTIONS = actions;
        torch::Device device(torch::kCUDA, dev);
        Pipe* p = new Pipe(device);
        p->module = torch::jit::load(model_path, device);
        p->module.eval();
        p->b_max = b_max;
        p->half = half != 0;
        p->channels_last = channels_last != 0;
        p->double_buffer = double_buffer != 0;
        p->use_graph = try_graph != 0;
        p->graph_ready = false;
        p->buf = 0;

        if (p->half) {
            p->module.to(device, torch::kHalf);
        }
        if (p->channels_last) {
            at::AutoGradMode no_grad(false);
            for (auto t : p->module.parameters()) {
                if (t.dim() == 4) {
                    t.set_(t.contiguous(at::MemoryFormat::ChannelsLast));
                }
            }
        }

        auto pinned = torch::TensorOptions().dtype(torch::kFloat).pinned_memory(true);
        auto pinned_b = torch::TensorOptions().dtype(torch::kBool).pinned_memory(true);
        for (int b = 0; b < 2; ++b) {
            p->in_host[b] = torch::zeros({b_max, PLANES, H, W}, pinned);
            p->mask_host[b] = torch::zeros({b_max, ACTIONS}, pinned_b);
            p->in_dev[b] = torch::zeros(
                {b_max, PLANES, H, W},
                torch::TensorOptions().dtype(torch::kFloat).device(device));
            p->mask_dev[b] = torch::zeros(
                {b_max, ACTIONS}, torch::TensorOptions().dtype(torch::kBool).device(device));
        }
        p->probs_host = torch::zeros({b_max, ACTIONS}, pinned);
        p->value_host = torch::zeros({b_max}, pinned);

        warm(p, b_max, 3);
        warm(p, 1, 2);
        if (p->use_graph) {
            try_capture(p);
        }
        return p;
    } catch (const std::exception& e) {
        fprintf(stderr, "quoridor_pipe_create failed: %s\n", e.what());
        return nullptr;
    } catch (...) {
        fprintf(stderr, "quoridor_pipe_create failed: unknown exception\n");
        return nullptr;
    }
}

// Run one forward over `n` leaves: copy `host_in`/`mask` (caller's pinned buffers)
// through the pipe, forward (graph replay at b_max else eager), masked-softmax,
// and copy (n,140) probs + (n,) value back to `probs_out`/`value_out`.
// Returns 1 on success, 0 on ANY failure (caller falls back to the eager path).
extern "C" int quoridor_pipe_run(void* h, const float* host_in, const uint8_t* mask,
                                 int n, float* probs_out, float* value_out) {
    if (h == nullptr) {
        return 0;
    }
    Pipe* p = static_cast<Pipe*>(h);
    try {
        if (n < 1 || n > p->b_max) {
            return 0;
        }
        at::AutoGradMode no_grad(false);
        int b = p->double_buffer ? (p->buf ^ 1) : 0;
        p->buf = b;

        // Stage caller data into the pinned host buffers.
        std::memcpy(p->in_host[b].data_ptr<float>(), host_in,
                    sizeof(float) * static_cast<size_t>(n) * TENSOR_LEN);
        std::memcpy(p->mask_host[b].data_ptr<bool>(), mask,
                    sizeof(bool) * static_cast<size_t>(n) * ACTIONS);

        bool use_graph = p->graph_ready && n == p->b_max;

        if (use_graph) {
            // Async H2D into the graph's static input on the copy stream, then
            // gate the compute stream on it and replay.
            {
                c10::cuda::CUDAStreamGuard guard(p->copy_stream);
                // g_in may be half / channels_last: copy_ handles dtype + layout.
                p->g_in.copy_(p->in_host[b], /*non_blocking=*/true);
                p->g_mask.copy_(p->mask_host[b], /*non_blocking=*/true);
            }
            p->copy_done.record(p->copy_stream);
            p->copy_done.block(p->compute_stream);
            {
                c10::cuda::CUDAStreamGuard guard(p->compute_stream);
                p->graph.replay();
                // D2H the (full b_max) static outputs; we only read the first n.
                p->probs_host.copy_(p->g_probs, /*non_blocking=*/true);
                p->value_host.copy_(p->g_value, /*non_blocking=*/true);
            }
            p->compute_stream.synchronize();
        } else {
            // Eager path (also stream-overlapped + double-buffered).
            auto in_dev = p->in_dev[b].narrow(0, 0, n);
            auto mask_dev = p->mask_dev[b].narrow(0, 0, n);
            {
                c10::cuda::CUDAStreamGuard guard(p->copy_stream);
                in_dev.copy_(p->in_host[b].narrow(0, 0, n), /*non_blocking=*/true);
                mask_dev.copy_(p->mask_host[b].narrow(0, 0, n), /*non_blocking=*/true);
            }
            p->copy_done.record(p->copy_stream);
            p->copy_done.block(p->compute_stream);
            {
                c10::cuda::CUDAStreamGuard guard(p->compute_stream);
                auto x = to_forward_input(p, in_dev);
                torch::Tensor v;
                auto probs = forward_probs(p, x, mask_dev, v);
                p->probs_host.narrow(0, 0, n).copy_(probs, /*non_blocking=*/true);
                p->value_host.narrow(0, 0, n).copy_(v, /*non_blocking=*/true);
            }
            p->compute_stream.synchronize();
        }

        std::memcpy(probs_out, p->probs_host.data_ptr<float>(),
                    sizeof(float) * static_cast<size_t>(n) * ACTIONS);
        std::memcpy(value_out, p->value_host.data_ptr<float>(),
                    sizeof(float) * static_cast<size_t>(n));
        return 1;
    } catch (const std::exception& e) {
        return 0;
    } catch (...) {
        return 0;
    }
}

// 1 if the graph was captured (replay active at b_max), else 0.
extern "C" int quoridor_pipe_graph_ready(void* h) {
    if (h == nullptr) {
        return 0;
    }
    return static_cast<Pipe*>(h)->graph_ready ? 1 : 0;
}

extern "C" void quoridor_pipe_free(void* h) {
    if (h == nullptr) {
        return;
    }
    Pipe* p = static_cast<Pipe*>(h);
    try {
        if (p->graph_ready) {
            p->graph.reset();
        }
    } catch (...) {
    }
    delete p;
}

#else  // !QUORIDOR_CUDA_SHIM — no CUDA headers: always-fail stubs.

extern "C" void* quoridor_pipe_create(const char*, int, int, int, int, int, int, int, int) {
    return nullptr;
}
extern "C" int quoridor_pipe_run(void*, const float*, const uint8_t*, int, float*, float*) {
    return 0;
}
extern "C" int quoridor_pipe_graph_ready(void*) { return 0; }
extern "C" void quoridor_pipe_free(void*) {}

#endif
