// TensorRT inference backend shim (`nn-trt`) — the probe-green 7x forward path
// on the GB10 Sparks (docs/trt_probe.md). Compiled ONLY when build.rs finds the
// TensorRT headers + libs (QUORIDOR_TRT_SHIM defined); otherwise this TU is the
// always-fail stubs at the bottom and the Rust side never selects the backend.
//
// Contract (mirrors csrc/torch_pipe.cpp's proven 3-function never-crash ABI):
//   create — deserialize a PRE-BUILT `.plan` (engines are built out-of-process by
//            runs/farm/build_trt_engine.sh: champion.pt -> ONNX -> plan, ~13 s,
//            acceptance-gated). Returns NULL on ANY failure so the Rust side
//            logs once and falls back to the tch path.
//   run    — one forward over `n <= b_max` positions. Rust-facing dtypes are
//            EXACTLY the tch path's: f32 input planes + u8 illegal mask in,
//            f32 masked-softmax probs + f32 value out. The fp16 trunk cast and
//            the masked softmax are IN-GRAPH (python/export_trt_onnx.py), so the
//            probs row is `softmax(logits.float() - mask*1e9)` — numerically the
//            same masked_fill(-inf)+softmax the eager tch path computes (illegal
//            entries underflow to exactly 0). Returns 1 on success, 0 on ANY
//            failure.
//   free   — releases the engine + all CUDA state.
//
// Ragged `n in [1, b_max]` is native to the engine's dynamic-shape profile
// (min 1 / opt 256 / max 4096 per the probe) — no fixed-shape replay restriction.
// Dims are read from the ENGINE (never hardcoded — the 7/140 constants in
// torch_pipe.cpp are a documented footgun); Rust asserts they match its
// PLANES/ACTION_COUNT via quoridor_trt_dims before accepting the backend.

#include <cstdint>

#ifdef QUORIDOR_TRT_SHIM

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace nvinfer1;

// Tensor names fixed by python/export_trt_onnx.py.
constexpr const char* T_X = "x";          // (N, planes, 9, 9) f32 input
constexpr const char* T_MASK = "mask";    // (N, actions) f32, 1.0 == illegal
constexpr const char* T_PROBS = "probs";  // (N, actions) f32 masked softmax
constexpr const char* T_VALUE = "value";  // (N,) f32 tanh value

class Logger : public ILogger {
    void log(Severity sev, const char* msg) noexcept override {
        if (sev <= Severity::kWARNING) {
            std::fprintf(stderr, "quoridor-trt: %s\n", msg);
        }
    }
};

struct TrtPipe {
    Logger logger;
    IRuntime* runtime = nullptr;
    ICudaEngine* engine = nullptr;
    IExecutionContext* ctx = nullptr;
    cudaStream_t stream = nullptr;
    int b_max = 0;
    int planes = 0;
    int board = 0;
    int actions = 0;

    // Pinned host staging (b_max rows each).
    float* h_in = nullptr;
    float* h_mask = nullptr;
    float* h_probs = nullptr;
    float* h_value = nullptr;
    // Device buffers the engine's IO tensors are bound to.
    void* d_in = nullptr;
    void* d_mask = nullptr;
    void* d_probs = nullptr;
    void* d_value = nullptr;

    ~TrtPipe() {
        // Context before engine before runtime (TRT 10+ objects are `delete`d).
        delete ctx;
        delete engine;
        delete runtime;
        for (void* d : {d_in, d_mask, d_probs, d_value}) {
            if (d != nullptr) {
                cudaFree(d);
            }
        }
        for (float* h : {h_in, h_mask, h_probs, h_value}) {
            if (h != nullptr) {
                cudaFreeHost(h);
            }
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }
};

// Set the ragged shapes, H2D the staged rows, enqueue, D2H, sync. The pinned
// host buffers are already filled by the caller. Returns false on ANY failure.
bool forward_n(TrtPipe* p, int n) {
    Dims4 xshape{n, p->planes, p->board, p->board};
    Dims2 mshape{n, p->actions};
    if (!p->ctx->setInputShape(T_X, xshape) || !p->ctx->setInputShape(T_MASK, mshape)) {
        return false;
    }
    const size_t in_b = static_cast<size_t>(n) * p->planes * p->board * p->board * sizeof(float);
    const size_t mk_b = static_cast<size_t>(n) * p->actions * sizeof(float);
    if (cudaMemcpyAsync(p->d_in, p->h_in, in_b, cudaMemcpyHostToDevice, p->stream) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpyAsync(p->d_mask, p->h_mask, mk_b, cudaMemcpyHostToDevice, p->stream) !=
        cudaSuccess) {
        return false;
    }
    if (!p->ctx->enqueueV3(p->stream)) {
        return false;
    }
    if (cudaMemcpyAsync(p->h_probs, p->d_probs, mk_b, cudaMemcpyDeviceToHost, p->stream) !=
        cudaSuccess) {
        return false;
    }
    if (cudaMemcpyAsync(p->h_value, p->d_value, static_cast<size_t>(n) * sizeof(float),
                        cudaMemcpyDeviceToHost, p->stream) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(p->stream) == cudaSuccess;
}

}  // namespace

// Deserialize `plan_path` on CUDA device `dev`, sized for batches up to `b_max`.
// Returns an opaque handle, or NULL on ANY failure (missing/corrupt plan, IO
// tensor contract mismatch, b_max above the engine profile, alloc failure) —
// the Rust caller logs once and falls back to the tch path.
extern "C" void* quoridor_trt_create(const char* plan_path, int dev, int b_max) {
    try {
        if (plan_path == nullptr || b_max < 1) {
            return nullptr;
        }
        if (cudaSetDevice(dev) != cudaSuccess) {
            std::fprintf(stderr, "quoridor-trt: cudaSetDevice(%d) failed\n", dev);
            return nullptr;
        }
        std::ifstream f(plan_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "quoridor-trt: cannot open plan %s\n", plan_path);
            return nullptr;
        }
        std::vector<char> blob((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
        if (blob.empty()) {
            std::fprintf(stderr, "quoridor-trt: empty plan %s\n", plan_path);
            return nullptr;
        }

        auto p = std::make_unique<TrtPipe>();
        p->b_max = b_max;
        p->runtime = createInferRuntime(p->logger);
        if (p->runtime == nullptr) {
            return nullptr;
        }
        p->engine = p->runtime->deserializeCudaEngine(blob.data(), blob.size());
        if (p->engine == nullptr) {
            std::fprintf(stderr, "quoridor-trt: deserialize failed (%s)\n", plan_path);
            return nullptr;
        }

        // IO contract: exactly the 4 named tensors, f32, expected ranks. Dims
        // come FROM the engine so nothing is hardcoded.
        for (const char* name : {T_X, T_MASK, T_PROBS, T_VALUE}) {
            bool found = false;
            for (int i = 0; i < p->engine->getNbIOTensors(); ++i) {
                if (std::strcmp(p->engine->getIOTensorName(i), name) == 0) {
                    found = true;
                    break;
                }
            }
            if (!found || p->engine->getTensorDataType(name) != DataType::kFLOAT) {
                std::fprintf(stderr, "quoridor-trt: engine IO tensor %s missing or not f32\n",
                             name);
                return nullptr;
            }
        }
        Dims xd = p->engine->getTensorShape(T_X);
        Dims pd = p->engine->getTensorShape(T_PROBS);
        if (xd.nbDims != 4 || pd.nbDims != 2 || xd.d[2] != xd.d[3]) {
            std::fprintf(stderr, "quoridor-trt: unexpected engine IO ranks\n");
            return nullptr;
        }
        p->planes = static_cast<int>(xd.d[1]);
        p->board = static_cast<int>(xd.d[2]);
        p->actions = static_cast<int>(pd.d[1]);

        // The dynamic profile must cover the requested b_max.
        Dims mx = p->engine->getProfileShape(T_X, 0, OptProfileSelector::kMAX);
        if (mx.nbDims != 4 || mx.d[0] < b_max) {
            std::fprintf(stderr,
                         "quoridor-trt: engine profile max batch %d < requested b_max %d\n",
                         mx.nbDims == 4 ? static_cast<int>(mx.d[0]) : -1, b_max);
            return nullptr;
        }

        p->ctx = p->engine->createExecutionContext();
        if (p->ctx == nullptr) {
            return nullptr;
        }
        if (cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking) != cudaSuccess) {
            return nullptr;
        }

        const size_t in_len = static_cast<size_t>(b_max) * p->planes * p->board * p->board;
        const size_t mk_len = static_cast<size_t>(b_max) * p->actions;
        if (cudaHostAlloc(reinterpret_cast<void**>(&p->h_in), in_len * sizeof(float),
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&p->h_mask), mk_len * sizeof(float),
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&p->h_probs), mk_len * sizeof(float),
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&p->h_value),
                          static_cast<size_t>(b_max) * sizeof(float),
                          cudaHostAllocDefault) != cudaSuccess) {
            return nullptr;
        }
        if (cudaMalloc(&p->d_in, in_len * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&p->d_mask, mk_len * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&p->d_probs, mk_len * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&p->d_value, static_cast<size_t>(b_max) * sizeof(float)) != cudaSuccess) {
            return nullptr;
        }
        if (!p->ctx->setTensorAddress(T_X, p->d_in) ||
            !p->ctx->setTensorAddress(T_MASK, p->d_mask) ||
            !p->ctx->setTensorAddress(T_PROBS, p->d_probs) ||
            !p->ctx->setTensorAddress(T_VALUE, p->d_value)) {
            return nullptr;
        }

        // Warm the lazy-init paths (context scratch, first-enqueue setup) at the
        // ragged extremes so the first real eval pays nothing. Zeroed input +
        // zeroed (all-legal) mask is a valid forward.
        std::memset(p->h_in, 0, in_len * sizeof(float));
        std::memset(p->h_mask, 0, mk_len * sizeof(float));
        if (!forward_n(p.get(), 1) || !forward_n(p.get(), b_max)) {
            std::fprintf(stderr, "quoridor-trt: warmup forward failed\n");
            return nullptr;
        }
        return p.release();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "quoridor-trt: create threw: %s\n", e.what());
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

// Report the engine's IO dims so the Rust side can assert them against its
// compiled PLANES/ACTION_COUNT before accepting the backend. Returns 1 on
// success, 0 on a null handle.
extern "C" int quoridor_trt_dims(void* h, int* planes, int* board, int* actions) {
    if (h == nullptr) {
        return 0;
    }
    TrtPipe* p = static_cast<TrtPipe*>(h);
    if (planes != nullptr) {
        *planes = p->planes;
    }
    if (board != nullptr) {
        *board = p->board;
    }
    if (actions != nullptr) {
        *actions = p->actions;
    }
    return 1;
}

// One forward over `n` positions: `host_in` = n*planes*board^2 f32 NCHW planes,
// `mask` = n*actions u8 (1 == illegal, exactly the tch path's mask bytes).
// Writes n*actions f32 masked-softmax probs and n f32 values. Returns 1 on
// success, 0 on ANY failure.
extern "C" int quoridor_trt_run(void* h, const float* host_in, const uint8_t* mask, int n,
                                float* probs_out, float* value_out) {
    if (h == nullptr) {
        return 0;
    }
    TrtPipe* p = static_cast<TrtPipe*>(h);
    try {
        if (host_in == nullptr || mask == nullptr || probs_out == nullptr ||
            value_out == nullptr || n < 1 || n > p->b_max) {
            return 0;
        }
        const size_t in_len = static_cast<size_t>(n) * p->planes * p->board * p->board;
        const size_t mk_len = static_cast<size_t>(n) * p->actions;
        std::memcpy(p->h_in, host_in, in_len * sizeof(float));
        // Widen the u8 illegal mask to the f32 the in-graph `logits - mask*1e9`
        // consumes (the Rust-facing dtype stays u8, unchanged from the tch path).
        for (size_t i = 0; i < mk_len; ++i) {
            p->h_mask[i] = mask[i] != 0 ? 1.0f : 0.0f;
        }
        if (!forward_n(p, n)) {
            return 0;
        }
        std::memcpy(probs_out, p->h_probs, mk_len * sizeof(float));
        std::memcpy(value_out, p->h_value, static_cast<size_t>(n) * sizeof(float));
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "quoridor-trt: run threw: %s\n", e.what());
        return 0;
    } catch (...) {
        return 0;
    }
}

extern "C" void quoridor_trt_free(void* h) {
    if (h == nullptr) {
        return;
    }
    delete static_cast<TrtPipe*>(h);
}

#else  // !QUORIDOR_TRT_SHIM — no TensorRT at build time: always-fail stubs.

extern "C" void* quoridor_trt_create(const char*, int, int) { return nullptr; }
extern "C" int quoridor_trt_dims(void*, int*, int*, int*) { return 0; }
extern "C" int quoridor_trt_run(void*, const float*, const uint8_t*, int, float*, float*) {
    return 0;
}
extern "C" void quoridor_trt_free(void*) {}

#endif
