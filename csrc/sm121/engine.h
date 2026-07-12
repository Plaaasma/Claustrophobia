/* sm_121 Quoridor inference engine — C ABI surface.
 *
 * QuoridorNet forward (stem + 8 SE residual blocks + policy/value heads) on the
 * Spark GB10 (compute_cap 12.1). Trunk convolutions run through the cuDNN legacy
 * conv API (NHWC, implicit-GEMM / TensorCore); the SE and policy/value head FCs
 * run on cuBLAS (cublasGemmEx) + a handful of custom CUDA kernels. Loads the
 * BN-folded weights exported by python/export_sm121_weights.py.
 *
 * The engine returns RAW policy logits (no softmax, no legal mask) and the
 * tanh value. Masking / stable-softmax / priors recovery stay in the Rust path.
 *
 * No CUDA types cross this boundary — Rust never sees a CUDA header.
 */
#ifndef QUORIDOR_SM121_ENGINE_H
#define QUORIDOR_SM121_ENGINE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QuoridorEngine QuoridorEngine;

/* Create the engine, loading weights.bin (+ optional manifest) from
 * `weights_dir`. `fp32` is a TRI-STATE numeric mode (the name is legacy):
 *     0 = fp16-TC (TensorCore, fp32 accumulate) — speed, opt-in
 *     1 = fp32 (deterministic conv algo) — tight parity, production DEFAULT
 *     2 = tf32-TC
 * Pass the numeric mode, not a 0/1 bool (a bool would silently lose tf32).
 * `b_max` is the largest batch the engine will be asked to serve (buffers +
 * workspace are sized to it). Returns NULL on any failure (caller falls back to
 * torch). */
QuoridorEngine* quoridor_engine_create(const char* weights_dir, int fp32, int b_max);

/* Run the forward pass for `batch` (<= b_max) positions.
 *   input:      batch*7*9*9 f32, NCHW, canonical CHW (host pointer).
 *   out_logits: batch*140 f32 raw logits (host pointer).
 *   out_value:  batch*1   f32 tanh value (host pointer).
 * Returns 0 on success, nonzero on error. */
int quoridor_engine_forward(QuoridorEngine* e, const float* input, int batch,
                            float* out_logits, float* out_value);

void quoridor_engine_destroy(QuoridorEngine* e);

#ifdef __cplusplus
}
#endif

#endif /* QUORIDOR_SM121_ENGINE_H */
