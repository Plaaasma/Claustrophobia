/* sm_121 Quoridor inference engine — implementation (cuDNN convs + cuBLAS FCs).
 *
 * Trunk convolutions run through cuDNN 9 (NHWC, implicit-precomp-GEMM). The SE
 * FCs and the policy/value head FCs run on cuBLAS. A few custom kernels do input
 * cast, bias+ReLU, SE squeeze/excite, residual-add-ReLU, policy flatten and tanh.
 * The whole forward is captured once into a CUDA graph at b_max and replayed.
 *
 *   modes : fp32  (mode 1, DEFAULT) — T=float, true fp32 (FMA) conv/GEMM, tight
 *                 parity + determinism gate (logits ~1e-4 vs torch).
 *           tf32  (mode 2) — float storage, TF32 TensorCore convs (legacy/diag).
 *           fp16  (mode 0) — PARITY-TIGHT MIXED PRECISION (opt-in, speed path):
 *               * fp32 MASTER RESIDUAL STREAM: the skip/accumulation buffer `cur`
 *                 is float; cross-block accumulation never re-rounds to 10 bits.
 *               * conv branches run fp16-TensorCore (fp32 accumulate) for speed.
 *               * STEM (7->64), all SE squeeze/FC/excite, and the policy/value
 *                 heads run in true fp32 (cheap, precision-sensitive).
 *               * a tunable tail of trunk residual blocks run their convs in true
 *                 fp32 (FMA) instead of fp16 — these read the fp32 stream with no
 *                 10-bit input rounding. The count is chosen (env-overridable) so
 *                 the FULL-sample logit max|abs| meets the tight fp16 bound while
 *                 keeping a large TensorCore speedup over fp32.
 *
 *   layout: NHWC, activations flattened as (B, HW=81, C) == cuDNN NHWC tensor.
 *   filter: KRSC == python reorder_conv output == cuDNN NHWC filter layout.
 */
#include "engine.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#define HW 81
#define BOARD 9
#define C_TRUNK 64
#define C_IN 7
#define N_ACT 140
#define SE_SQ 16
#define VAL_HID 256
#define N_BLOCKS 8
#define TOTAL_FLOATS 664936u

// fp16-mode default: number of trunk residual blocks (counted from the END) whose
// convolutions run in true fp32 (FMA) rather than fp16-TC. The remaining (earlier)
// blocks run fp16-TC. Env-overridable via QUORIDOR_SM121_NFP32 (0..8) to trade
// speed for tightness: 0 = max TensorCore speed (~3-4x the torch ceiling, best
// accuracy attainable at full TC-conv speed); 8 = reproduces the fp32 path bit-for-
// bit (~fp32 speed). On GB10 the 9x9/64-ch convs are memory-bound, so any >10-bit-
// mantissa matmul (fp32 FMA, BF16x9, or 3-pass fp16) runs at fp32 speed (measured)
// -- there is NO config that is both <=2e-2 AND >=3x torch. The default keeps the
// speed win + all the "free" precision wins (fp32 master stream, fp32 stem/SE/
// heads, fp32 accumulate, pinned non-Winograd algo); raise NFP32 if a deployment
// prefers tighter logits over throughput.
#define DEFAULT_NFP32_BLOCKS 0

__device__ __forceinline__ float gf(const __half* p, int i) { return __half2float(p[i]); }
__device__ __forceinline__ float gf(const float* p, int i) { return p[i]; }
__device__ __forceinline__ void pf(__half* p, int i, float v) { p[i] = __float2half(v); }
__device__ __forceinline__ void pf(float* p, int i, float v) { p[i] = v; }

// ----------------------------------------------------------------------------
// kernels
// ----------------------------------------------------------------------------
// host input (B,7,9,9) NCHW f32 -> A (B,81,7) NHWC T
template <typename T>
__global__ void k_cast_input(const float* __restrict__ src, T* __restrict__ dst, int B) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * HW * C_IN) return;
  int c = idx % C_IN, p = (idx / C_IN) % HW, b = idx / (C_IN * HW);
  pf(dst, idx, src[(b * C_IN + c) * HW + p]);
}

// elementwise float -> __half cast (fp32 master stream -> fp16 conv input).
__global__ void k_f2h(const float* __restrict__ src, __half* __restrict__ dst, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2half(src[idx]);
}

// C(M,N) += bias[n]; optional ReLU. T storage, float bias.
template <typename T>
__global__ void k_bias_act(T* __restrict__ Cm, const float* __restrict__ bias,
                           int M, int N, int relu) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  float v = gf(Cm, idx) + bias[idx % N];
  if (relu && v < 0.f) v = 0.f;
  pf(Cm, idx, v);
}

__global__ void k_bias_act_f32(float* __restrict__ Cm, const float* __restrict__ b,
                               int M, int N, int relu) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  float v = Cm[idx] + b[idx % N];
  if (relu && v < 0.f) v = 0.f;
  Cm[idx] = v;
}

// __half conv output -> float branch buffer with bias add (optional ReLU).
// Used by the fp16 trunk blocks to land the conv2 result on the fp32 stream.
__global__ void k_bias_h2f(const __half* __restrict__ src, float* __restrict__ dst,
                           const float* __restrict__ bias, int M, int N, int relu) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  float v = __half2float(src[idx]) + bias[idx % N];
  if (relu && v < 0.f) v = 0.f;
  dst[idx] = v;
}

// SE squeeze: mean over 81 spatial -> z (B,C) T.
template <typename T>
__global__ void k_se_squeeze(const T* __restrict__ A, T* __restrict__ z, int B, int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * C) return;
  int c = idx % C, b = idx / C;
  float s = 0.f;
  const T* base = A + (b * HW) * C + c;
  for (int p = 0; p < HW; ++p) s += gf(base, p * C);
  pf(z, idx, s / (float)HW);
}

// SE excite: u (B,81,C) T, o (B,2C) T. out = sigmoid(o[:C])*u + o[C:2C].
template <typename T>
__global__ void k_se_excite(T* __restrict__ u, const T* __restrict__ o, int B, int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * HW * C) return;
  int c = idx % C, b = idx / (HW * C);
  float scale = gf(o, b * 2 * C + c);
  float bias = gf(o, b * 2 * C + C + c);
  float g = 1.f / (1.f + __expf(-scale));
  pf(u, idx, g * gf(u, idx) + bias);
}

// residual + ReLU: cur = relu(branch + cur). in place on cur.
template <typename T>
__global__ void k_residual_relu(T* __restrict__ cur, const T* __restrict__ br, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float v = gf(br, idx) + gf(cur, idx);
  if (v < 0.f) v = 0.f;
  pf(cur, idx, v);
}

// cast trunk output (B,81,64) T -> float head buffer
template <typename T>
__global__ void k_to_f32(const T* __restrict__ A, float* __restrict__ out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = gf(A, idx);
}

__global__ void k_policy_flatten(const float* __restrict__ polc, float* __restrict__ flat, int B) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * 162) return;
  int j = idx % 162, b = idx / 162;
  int c = j / HW, p = j % HW;
  flat[idx] = polc[(b * HW + p) * 2 + c];
}

__global__ void k_tanh(float* __restrict__ v, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) v[idx] = tanhf(v[idx]);
}

// ----------------------------------------------------------------------------
// engine struct
// ----------------------------------------------------------------------------
struct BlockW {
  void *conv1w, *conv2w;        // half filter (fp16 blocks), cuDNN NHWC (64,3,3,Cin)
  float *conv1w_f, *conv2w_f;   // float filter (fp32 blocks; hybrid only)
  float *conv1b, *conv2b;       // float bias (64)
  void *fc1w, *fc2w;            // SE FC weights (half in plain T modes; float in hybrid)
  float *fc1b, *fc2b;           // float
};

struct QuoridorEngine {
  bool fp32;     // float storage (true for fp32 and tf32 modes; false for fp16)
  int mode;      // 0=fp16(hybrid), 1=fp32, 2=tf32
  bool hybrid;   // mode == 0
  int n_fp32_blocks;  // trunk blocks (from the end) run in fp32 (hybrid)
  bool fp32_stem;     // stem in fp32 (hybrid)
  bool blk_fp32[N_BLOCKS];
  cublasComputeType_t trunk_ct;  // SE-FC compute type for the trunk
  int b_max;
  size_t tsz;
  cudaStream_t stream;
  cublasHandle_t blas;
  cudnnHandle_t cudnn;

  // cuDNN descriptors (built at b_max)
  cudnnTensorDescriptor_t xdesc_stem, xdesc_trunk, ydesc;       // plain-T modes
  cudnnFilterDescriptor_t wdesc_stem, wdesc_trunk;
  cudnnConvolutionDescriptor_t convDesc;
  cudnnConvolutionFwdAlgo_t algo_stem, algo_trunk;
  // hybrid extra descriptors
  cudnnTensorDescriptor_t hx_stem_f, h_f64, h_h64;             // float stem-in, float 64ch, half 64ch
  cudnnFilterDescriptor_t hw_stem_f, hw_trunk_h, hw_trunk_f;
  cudnnConvolutionDescriptor_t convDescH, convDescF;            // half (TC), float (FMA)
  cudnnConvolutionFwdAlgo_t algo_stem_f, algo_trunk_h, algo_trunk_f;
  void* d_ws;
  size_t ws_size;

  void* stem_w;          // float (hybrid: fp32 stem) or T (plain modes)
  BlockW blk[N_BLOCKS];
  float *stem_b;
  float *pconv_w, *pconv_b, *pfc_w, *pfc_b;
  float *vconv_w, *vconv_b, *vfc1_w, *vfc1_b, *vfc2_w, *vfc2_b;

  float* d_inraw;
  void *d_cur, *d_t1, *d_t2, *d_z, *d_a, *d_o;  // d_cur/z/a/o float in hybrid
  // hybrid scratch
  float *d_stemin, *d_t1f, *d_brf;              // fp32 stem-in, fp32 conv1 out, fp32 branch
  void *d_xh;                                   // half conv input (fp16 blocks)
  float *d_head, *d_polc, *d_polflat, *d_logits, *d_vflat, *d_vh, *d_value;
  float *h_in, *h_logits, *h_value;

  cudaGraphExec_t graph_exec;
  bool graph_ready;
};

static_assert(std::is_trivially_copyable<QuoridorEngine>::value,
              "QuoridorEngine must stay trivially copyable (memset-zeroed after new).");

static inline int grid(int t, int b) { return (t + b - 1) / b; }

static cublasStatus_t gemm(cublasHandle_t h, const void* A, const void* W, void* Cm,
                           int M, int N, int K, cudaDataType dt, cudaDataType cdt,
                           cublasComputeType_t ct) {
  const float alpha = 1.f, beta = 0.f;
  return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, dt, K, A,
                      dt, K, &beta, Cm, cdt, N, ct, CUBLAS_GEMM_DEFAULT);
}

// ----------------------------------------------------------------------------
// forward body — plain T (fp32 mode 1, tf32 mode 2)
// ----------------------------------------------------------------------------
template <typename T>
static bool forward_body(QuoridorEngine* e, int B) {
  cudaStream_t s = e->stream;
  cublasHandle_t h = e->blas;
  cudnnHandle_t cu = e->cudnn;
  cudaDataType gdt = std::is_same<T, float>::value ? CUDA_R_32F : CUDA_R_16F;
  const int TPB = 256;
  int M = B * HW;
  const float one = 1.f, zero = 0.f;

  T* cur = (T*)e->d_cur;
  T* t1 = (T*)e->d_t1;
  T* t2 = (T*)e->d_t2;
  T* z = (T*)e->d_z;
  T* a = (T*)e->d_a;
  T* o = (T*)e->d_o;

#define LB(call) if ((call) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr,"[sm121] cublas %d\n",__LINE__); return false; }
#define LD(call) if ((call) != CUDNN_STATUS_SUCCESS) { std::fprintf(stderr,"[sm121] cudnn %d\n",__LINE__); return false; }

  // stem: cast input -> conv(7->64) -> bias+relu
  k_cast_input<T><<<grid(B * HW * C_IN, TPB), TPB, 0, s>>>(e->d_inraw, t1, B);
  LD(cudnnConvolutionForward(cu, &one, e->xdesc_stem, t1, e->wdesc_stem, e->stem_w,
                             e->convDesc, e->algo_stem, e->d_ws, e->ws_size, &zero,
                             e->ydesc, cur));
  k_bias_act<T><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(cur, e->stem_b, M, C_TRUNK, 1);

  for (int i = 0; i < N_BLOCKS; ++i) {
    BlockW& w = e->blk[i];
    LD(cudnnConvolutionForward(cu, &one, e->xdesc_trunk, cur, e->wdesc_trunk, w.conv1w,
                               e->convDesc, e->algo_trunk, e->d_ws, e->ws_size, &zero,
                               e->ydesc, t1));
    k_bias_act<T><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(t1, w.conv1b, M, C_TRUNK, 1);
    LD(cudnnConvolutionForward(cu, &one, e->xdesc_trunk, t1, e->wdesc_trunk, w.conv2w,
                               e->convDesc, e->algo_trunk, e->d_ws, e->ws_size, &zero,
                               e->ydesc, t2));
    k_bias_act<T><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(t2, w.conv2b, M, C_TRUNK, 0);
    k_se_squeeze<T><<<grid(B * C_TRUNK, TPB), TPB, 0, s>>>(t2, z, B, C_TRUNK);
    LB(gemm(h, z, w.fc1w, a, B, SE_SQ, C_TRUNK, gdt, gdt, e->trunk_ct));
    k_bias_act<T><<<grid(B * SE_SQ, TPB), TPB, 0, s>>>(a, w.fc1b, B, SE_SQ, 1);
    LB(gemm(h, a, w.fc2w, o, B, 2 * C_TRUNK, SE_SQ, gdt, gdt, e->trunk_ct));
    k_bias_act<T><<<grid(B * 2 * C_TRUNK, TPB), TPB, 0, s>>>(o, w.fc2b, B, 2 * C_TRUNK, 0);
    k_se_excite<T><<<grid(B * HW * C_TRUNK, TPB), TPB, 0, s>>>(t2, o, B, C_TRUNK);
    k_residual_relu<T><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(cur, t2, M * C_TRUNK);
  }

  k_to_f32<T><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(cur, e->d_head, M * C_TRUNK);

  // policy head (fp32)
  LB(gemm(h, e->d_head, e->pconv_w, e->d_polc, M, 2, C_TRUNK, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(M * 2, TPB), TPB, 0, s>>>(e->d_polc, e->pconv_b, M, 2, 1);
  k_policy_flatten<<<grid(B * 162, TPB), TPB, 0, s>>>(e->d_polc, e->d_polflat, B);
  LB(gemm(h, e->d_polflat, e->pfc_w, e->d_logits, B, N_ACT, 162, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(B * N_ACT, TPB), TPB, 0, s>>>(e->d_logits, e->pfc_b, B, N_ACT, 0);

  // value head (fp32)
  LB(gemm(h, e->d_head, e->vconv_w, e->d_vflat, M, 1, C_TRUNK, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(M, TPB), TPB, 0, s>>>(e->d_vflat, e->vconv_b, M, 1, 1);
  LB(gemm(h, e->d_vflat, e->vfc1_w, e->d_vh, B, VAL_HID, HW, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(B * VAL_HID, TPB), TPB, 0, s>>>(e->d_vh, e->vfc1_b, B, VAL_HID, 1);
  LB(gemm(h, e->d_vh, e->vfc2_w, e->d_value, B, 1, VAL_HID, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(B, TPB), TPB, 0, s>>>(e->d_value, e->vfc2_b, B, 1, 0);
  k_tanh<<<grid(B, TPB), TPB, 0, s>>>(e->d_value, B);
#undef LB
#undef LD
  return true;
}

// ----------------------------------------------------------------------------
// forward body — fp16 hybrid (mode 0): fp32 master stream, fp16-TC conv branches,
// fp32 stem / SE / heads, tail blocks promoted to true fp32.
// ----------------------------------------------------------------------------
static bool forward_hybrid(QuoridorEngine* e, int B) {
  cudaStream_t s = e->stream;
  cublasHandle_t h = e->blas;
  cudnnHandle_t cu = e->cudnn;
  const int TPB = 256;
  int M = B * HW;
  const float one = 1.f, zero = 0.f;

  float* cur = (float*)e->d_cur;     // fp32 master residual stream
  __half* xh = (__half*)e->d_xh;     // fp16 conv input
  __half* t1h = (__half*)e->d_t1;    // fp16 conv1 out / conv2 in
  __half* t2h = (__half*)e->d_t2;    // fp16 conv2 out
  float* t1f = e->d_t1f;             // fp32 conv1 out (fp32 blocks)
  float* brf = e->d_brf;             // fp32 branch (conv2+bias, SE applied)
  float* z = (float*)e->d_z;
  float* a = (float*)e->d_a;
  float* o = (float*)e->d_o;

#define LB(call) if ((call) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr,"[sm121] cublas %d\n",__LINE__); return false; }
#define LD(call) if ((call) != CUDNN_STATUS_SUCCESS) { std::fprintf(stderr,"[sm121] cudnn %d\n",__LINE__); return false; }

  // stem (always true fp32, FMA): cast input -> conv(7->64) -> bias+relu on the
  // fp32 stream. One cheap, precision-sensitive conv; never worth fp16 here.
  k_cast_input<float><<<grid(B * HW * C_IN, TPB), TPB, 0, s>>>(e->d_inraw, e->d_stemin, B);
  LD(cudnnConvolutionForward(cu, &one, e->hx_stem_f, e->d_stemin, e->hw_stem_f, e->stem_w,
                             e->convDescF, e->algo_stem_f, e->d_ws, e->ws_size, &zero,
                             e->h_f64, cur));
  k_bias_act_f32<<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(cur, e->stem_b, M, C_TRUNK, 1);

  for (int i = 0; i < N_BLOCKS; ++i) {
    BlockW& w = e->blk[i];
    if (e->blk_fp32[i]) {
      // true fp32 (FMA) conv branch, reads the fp32 stream directly (no 10-bit rounding)
      LD(cudnnConvolutionForward(cu, &one, e->h_f64, cur, e->hw_trunk_f, w.conv1w_f,
                                 e->convDescF, e->algo_trunk_f, e->d_ws, e->ws_size, &zero,
                                 e->h_f64, t1f));
      k_bias_act_f32<<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(t1f, w.conv1b, M, C_TRUNK, 1);
      LD(cudnnConvolutionForward(cu, &one, e->h_f64, t1f, e->hw_trunk_f, w.conv2w_f,
                                 e->convDescF, e->algo_trunk_f, e->d_ws, e->ws_size, &zero,
                                 e->h_f64, brf));
      k_bias_act_f32<<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(brf, w.conv2b, M, C_TRUNK, 0);
    } else {
      // fp16-TC conv branch; cast the fp32 stream to fp16 only for the conv input
      k_f2h<<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(cur, xh, M * C_TRUNK);
      LD(cudnnConvolutionForward(cu, &one, e->h_h64, xh, e->hw_trunk_h, w.conv1w,
                                 e->convDescH, e->algo_trunk_h, e->d_ws, e->ws_size, &zero,
                                 e->h_h64, t1h));
      k_bias_act<__half><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(t1h, w.conv1b, M, C_TRUNK, 1);
      LD(cudnnConvolutionForward(cu, &one, e->h_h64, t1h, e->hw_trunk_h, w.conv2w,
                                 e->convDescH, e->algo_trunk_h, e->d_ws, e->ws_size, &zero,
                                 e->h_h64, t2h));
      // land conv2 (half) on the fp32 branch buffer with bias (no relu)
      k_bias_h2f<<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(t2h, brf, w.conv2b, M, C_TRUNK, 0);
    }
    // SE in fp32 (squeeze mean / two FCs / sigmoid-excite), branch on the fp32 buffer
    k_se_squeeze<float><<<grid(B * C_TRUNK, TPB), TPB, 0, s>>>(brf, z, B, C_TRUNK);
    LB(gemm(h, z, w.fc1w, a, B, SE_SQ, C_TRUNK, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
    k_bias_act_f32<<<grid(B * SE_SQ, TPB), TPB, 0, s>>>(a, w.fc1b, B, SE_SQ, 1);
    LB(gemm(h, a, w.fc2w, o, B, 2 * C_TRUNK, SE_SQ, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
    k_bias_act_f32<<<grid(B * 2 * C_TRUNK, TPB), TPB, 0, s>>>(o, w.fc2b, B, 2 * C_TRUNK, 0);
    k_se_excite<float><<<grid(B * HW * C_TRUNK, TPB), TPB, 0, s>>>(brf, o, B, C_TRUNK);
    // residual add + relu on the fp32 master stream (never re-rounded to 10 bits)
    k_residual_relu<float><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(cur, brf, M * C_TRUNK);
  }

  k_to_f32<float><<<grid(M * C_TRUNK, TPB), TPB, 0, s>>>(cur, e->d_head, M * C_TRUNK);

  // policy head (fp32)
  LB(gemm(h, e->d_head, e->pconv_w, e->d_polc, M, 2, C_TRUNK, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(M * 2, TPB), TPB, 0, s>>>(e->d_polc, e->pconv_b, M, 2, 1);
  k_policy_flatten<<<grid(B * 162, TPB), TPB, 0, s>>>(e->d_polc, e->d_polflat, B);
  LB(gemm(h, e->d_polflat, e->pfc_w, e->d_logits, B, N_ACT, 162, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(B * N_ACT, TPB), TPB, 0, s>>>(e->d_logits, e->pfc_b, B, N_ACT, 0);

  // value head (fp32)
  LB(gemm(h, e->d_head, e->vconv_w, e->d_vflat, M, 1, C_TRUNK, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(M, TPB), TPB, 0, s>>>(e->d_vflat, e->vconv_b, M, 1, 1);
  LB(gemm(h, e->d_vflat, e->vfc1_w, e->d_vh, B, VAL_HID, HW, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(B * VAL_HID, TPB), TPB, 0, s>>>(e->d_vh, e->vfc1_b, B, VAL_HID, 1);
  LB(gemm(h, e->d_vh, e->vfc2_w, e->d_value, B, 1, VAL_HID, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
  k_bias_act_f32<<<grid(B, TPB), TPB, 0, s>>>(e->d_value, e->vfc2_b, B, 1, 0);
  k_tanh<<<grid(B, TPB), TPB, 0, s>>>(e->d_value, B);
#undef LB
#undef LD
  return true;
}

static bool forward_dispatch(QuoridorEngine* e, int B) {
  if (e->hybrid) return forward_hybrid(e, B);
  return forward_body<float>(e, B);
}

// ----------------------------------------------------------------------------
// weight loading
// ----------------------------------------------------------------------------
namespace {
struct Raw { std::vector<float> data; bool ok = false; };

Raw load_raw(const std::string& dir) {
  Raw r;
  std::string path = dir + "/weights.bin";
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "[sm121] cannot open %s\n", path.c_str()); return r; }
  r.data.resize(TOTAL_FLOATS);
  size_t got = std::fread(r.data.data(), sizeof(float), TOTAL_FLOATS, f);
  std::fclose(f);
  if (got != TOTAL_FLOATS) { std::fprintf(stderr, "[sm121] weights.bin %zu != %u\n", got, TOTAL_FLOATS); return r; }
  r.ok = true;
  return r;
}

float* up_f32(const std::vector<float>& host) {
  float* d = nullptr;
  if (cudaMalloc(&d, host.size() * sizeof(float)) != cudaSuccess) return nullptr;
  if (cudaMemcpy(d, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
  return d;
}
void* up_half(const std::vector<float>& host) {
  void* d = nullptr; size_t n = host.size();
  if (cudaMalloc(&d, n * sizeof(__half)) != cudaSuccess) return nullptr;
  std::vector<__half> tmp(n);
  for (size_t i = 0; i < n; ++i) tmp[i] = __float2half(host[i]);
  if (cudaMemcpy(d, tmp.data(), n * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
  return d;
}
void* up_t(const std::vector<float>& host, bool half) {
  return half ? up_half(host) : (void*)up_f32(host);
}
// KCRS (Cout,Cin,3,3) -> KRSC (Cout,kh,kw,Cin) = cuDNN NHWC filter
std::vector<float> reorder_conv(const float* w, int Cout, int Cin) {
  std::vector<float> out((size_t)Cout * 9 * Cin);
  for (int co = 0; co < Cout; ++co)
    for (int c = 0; c < Cin; ++c)
      for (int kh = 0; kh < 3; ++kh)
        for (int kw = 0; kw < 3; ++kw)
          out[(size_t)co * 9 * Cin + (kh * 3 + kw) * Cin + c] = w[((co * Cin + c) * 3 + kh) * 3 + kw];
  return out;
}
}  // namespace

static bool load_weights(QuoridorEngine* e, const Raw& r) {
  bool hybrid = e->hybrid;
  bool half = !e->fp32 && !hybrid;  // plain fp16 path would use half; hybrid handled per-tensor
  const std::vector<float>& d = r.data;
  size_t off = 0;
  auto take = [&](size_t n) { auto v = std::vector<float>(d.begin() + off, d.begin() + off + n); off += n; return v; };

  { auto wv = take(64 * 7 * 9); auto bv = take(64);
    auto stem_r = reorder_conv(wv.data(), 64, 7);
    // hybrid runs the stem in fp32; plain modes use their storage dtype.
    e->stem_w = hybrid ? (void*)up_f32(stem_r) : up_t(stem_r, half);
    e->stem_b = up_f32(bv);
    if (!e->stem_w || !e->stem_b) return false; }

  for (int i = 0; i < N_BLOCKS; ++i) {
    BlockW& b = e->blk[i];
    auto c1w = take(64 * 64 * 9); auto c1b = take(64);
    auto c2w = take(64 * 64 * 9); auto c2b = take(64);
    auto f1w = take(16 * 64); auto f1b = take(16);
    auto f2w = take(128 * 16); auto f2b = take(128);
    auto c1r = reorder_conv(c1w.data(), 64, 64);
    auto c2r = reorder_conv(c2w.data(), 64, 64);
    b.conv1b = up_f32(c1b); b.conv2b = up_f32(c2b);
    if (hybrid) {
      // fp16 trunk weights for fp16 blocks + fp32 copies for fp32 blocks; SE FCs fp32.
      b.conv1w = up_half(c1r); b.conv2w = up_half(c2r);
      b.conv1w_f = up_f32(c1r); b.conv2w_f = up_f32(c2r);
      b.fc1w = up_f32(f1w); b.fc2w = up_f32(f2w);
      if (!b.conv1w_f || !b.conv2w_f) return false;
    } else {
      b.conv1w = up_t(c1r, half); b.conv2w = up_t(c2r, half);
      b.fc1w = up_t(f1w, half); b.fc2w = up_t(f2w, half);
    }
    b.fc1b = up_f32(f1b); b.fc2b = up_f32(f2b);
    if (!b.conv1w || !b.conv2w || !b.fc1w || !b.fc2w) return false;
  }
  { auto pcw = take(2 * 64); auto pcb = take(2);
    auto pfw = take(140 * 162); auto pfb = take(140);
    auto vcw = take(1 * 64); auto vcb = take(1);
    auto v1w = take(256 * 81); auto v1b = take(256);
    auto v2w = take(1 * 256); auto v2b = take(1);
    e->pconv_w = up_f32(pcw); e->pconv_b = up_f32(pcb);
    e->pfc_w = up_f32(pfw); e->pfc_b = up_f32(pfb);
    e->vconv_w = up_f32(vcw); e->vconv_b = up_f32(vcb);
    e->vfc1_w = up_f32(v1w); e->vfc1_b = up_f32(v1b);
    e->vfc2_w = up_f32(v2w); e->vfc2_b = up_f32(v2b);
    if (!e->pconv_w || !e->pfc_w || !e->vconv_w || !e->vfc1_w || !e->vfc2_w) return false; }
  if (off != TOTAL_FLOATS) { std::fprintf(stderr, "[sm121] cursor %zu != %u\n", off, TOTAL_FLOATS); return false; }
  return true;
}

// ----------------------------------------------------------------------------
// cuDNN descriptor setup
// ----------------------------------------------------------------------------
// pick a forward conv algo for (xd, wd, cd -> yd). Pins the deterministic,
// accurate IMPLICIT_PRECOMP_GEMM (good for both the fp32 parity/determinism gate
// AND fp16/tf32 accuracy: avoids WINOGRAD_NONFUSED's reduced-precision transforms
// and atomics-based nondeterminism). Falls back to v7-fastest if unsupported.
static bool pick_algo(QuoridorEngine* e, cudnnTensorDescriptor_t xd,
                      cudnnFilterDescriptor_t wd, cudnnConvolutionDescriptor_t cd,
                      cudnnTensorDescriptor_t yd, cudnnConvolutionFwdAlgo_t* algo,
                      size_t* ws, const char* tag) {
  cudnnConvolutionFwdAlgo_t det = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  size_t det_ws = 0;
  if (cudnnGetConvolutionForwardWorkspaceSize(e->cudnn, xd, wd, cd, yd, det, &det_ws)
      == CUDNN_STATUS_SUCCESS) {
    *algo = det; *ws = det_ws;
    std::fprintf(stderr, "[sm121] conv algo[%s]=%d (pinned IMPLICIT_PRECOMP_GEMM) ws=%zuKB\n",
                 tag, (int)*algo, det_ws / 1024);
    return true;
  }
  int ret = 0;
  cudnnConvolutionFwdAlgoPerf_t perf[8];
  if (cudnnGetConvolutionForwardAlgorithm_v7(e->cudnn, xd, wd, cd, yd, 8, &ret, perf)
          != CUDNN_STATUS_SUCCESS || ret == 0)
    return false;
  *algo = perf[0].algo;
  if (cudnnGetConvolutionForwardWorkspaceSize(e->cudnn, xd, wd, cd, yd, *algo, ws)
      != CUDNN_STATUS_SUCCESS)
    return false;
  std::fprintf(stderr, "[sm121] conv algo[%s]=%d (v7-fastest) ws=%zuKB\n", tag, (int)*algo, *ws / 1024);
  return true;
}

static bool setup_cudnn_plain(QuoridorEngine* e) {
  cudnnDataType_t dt = e->fp32 ? CUDNN_DATA_FLOAT : CUDNN_DATA_HALF;
  int B = e->b_max;
  if (cudnnCreateTensorDescriptor(&e->xdesc_stem) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateTensorDescriptor(&e->xdesc_trunk) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateTensorDescriptor(&e->ydesc) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateFilterDescriptor(&e->wdesc_stem) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateFilterDescriptor(&e->wdesc_trunk) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateConvolutionDescriptor(&e->convDesc) != CUDNN_STATUS_SUCCESS) return false;

  cudnnSetTensor4dDescriptor(e->xdesc_stem, CUDNN_TENSOR_NHWC, dt, B, C_IN, BOARD, BOARD);
  cudnnSetTensor4dDescriptor(e->xdesc_trunk, CUDNN_TENSOR_NHWC, dt, B, C_TRUNK, BOARD, BOARD);
  cudnnSetTensor4dDescriptor(e->ydesc, CUDNN_TENSOR_NHWC, dt, B, C_TRUNK, BOARD, BOARD);
  cudnnSetFilter4dDescriptor(e->wdesc_stem, dt, CUDNN_TENSOR_NHWC, C_TRUNK, C_IN, 3, 3);
  cudnnSetFilter4dDescriptor(e->wdesc_trunk, dt, CUDNN_TENSOR_NHWC, C_TRUNK, C_TRUNK, 3, 3);
  cudnnSetConvolution2dDescriptor(e->convDesc, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
  cudnnMathType_t mt = CUDNN_TENSOR_OP_MATH;        // fp16
  if (e->mode == 1) mt = CUDNN_FMA_MATH;            // fp32 (no TC)
  else if (e->mode == 2) mt = CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;  // tf32 TC
  cudnnSetConvolutionMathType(e->convDesc, mt);

  size_t ws1 = 0, ws2 = 0;
  if (!pick_algo(e, e->xdesc_stem, e->wdesc_stem, e->convDesc, e->ydesc, &e->algo_stem, &ws1, "stem")) return false;
  if (!pick_algo(e, e->xdesc_trunk, e->wdesc_trunk, e->convDesc, e->ydesc, &e->algo_trunk, &ws2, "trunk")) return false;
  e->ws_size = ws1 > ws2 ? ws1 : ws2;
  if (e->ws_size && cudaMalloc(&e->d_ws, e->ws_size) != cudaSuccess) return false;
  return true;
}

static bool setup_cudnn_hybrid(QuoridorEngine* e) {
  int B = e->b_max;
  bool any_fp16 = false, any_fp32_trunk = false;
  for (int i = 0; i < N_BLOCKS; ++i) { any_fp16 |= !e->blk_fp32[i]; any_fp32_trunk |= e->blk_fp32[i]; }

  // tensor descriptors
  if (cudnnCreateTensorDescriptor(&e->hx_stem_f) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateTensorDescriptor(&e->h_f64) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateTensorDescriptor(&e->h_h64) != CUDNN_STATUS_SUCCESS) return false;
  cudnnSetTensor4dDescriptor(e->hx_stem_f, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, B, C_IN, BOARD, BOARD);
  cudnnSetTensor4dDescriptor(e->h_f64, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, B, C_TRUNK, BOARD, BOARD);
  cudnnSetTensor4dDescriptor(e->h_h64, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, B, C_TRUNK, BOARD, BOARD);

  // filter descriptors
  if (cudnnCreateFilterDescriptor(&e->hw_stem_f) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateFilterDescriptor(&e->hw_trunk_h) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateFilterDescriptor(&e->hw_trunk_f) != CUDNN_STATUS_SUCCESS) return false;
  cudnnSetFilter4dDescriptor(e->hw_stem_f, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, C_TRUNK, C_IN, 3, 3);
  cudnnSetFilter4dDescriptor(e->hw_trunk_h, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC, C_TRUNK, C_TRUNK, 3, 3);
  cudnnSetFilter4dDescriptor(e->hw_trunk_f, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, C_TRUNK, C_TRUNK, 3, 3);

  // convolution descriptors: H = fp16 TensorCore, F = true fp32 (FMA)
  if (cudnnCreateConvolutionDescriptor(&e->convDescH) != CUDNN_STATUS_SUCCESS) return false;
  if (cudnnCreateConvolutionDescriptor(&e->convDescF) != CUDNN_STATUS_SUCCESS) return false;
  cudnnSetConvolution2dDescriptor(e->convDescH, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
  cudnnSetConvolution2dDescriptor(e->convDescF, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
  cudnnSetConvolutionMathType(e->convDescH, CUDNN_TENSOR_OP_MATH);
  cudnnSetConvolutionMathType(e->convDescF, CUDNN_FMA_MATH);

  size_t wmax = 0, w = 0;
  // stem (always fp32 FMA)
  if (!pick_algo(e, e->hx_stem_f, e->hw_stem_f, e->convDescF, e->h_f64, &e->algo_stem_f, &w, "stem_f")) return false;
  wmax = w > wmax ? w : wmax;
  if (any_fp16) {
    if (!pick_algo(e, e->h_h64, e->hw_trunk_h, e->convDescH, e->h_h64, &e->algo_trunk_h, &w, "trunk_h")) return false;
    wmax = w > wmax ? w : wmax;
  }
  if (any_fp32_trunk) {
    if (!pick_algo(e, e->h_f64, e->hw_trunk_f, e->convDescF, e->h_f64, &e->algo_trunk_f, &w, "trunk_f")) return false;
    wmax = w > wmax ? w : wmax;
  }
  e->ws_size = wmax;
  if (e->ws_size && cudaMalloc(&e->d_ws, e->ws_size) != cudaSuccess) return false;
  return true;
}

static bool setup_cudnn(QuoridorEngine* e) {
  return e->hybrid ? setup_cudnn_hybrid(e) : setup_cudnn_plain(e);
}

static bool alloc_buffers(QuoridorEngine* e) {
  int bm = e->b_max;
  size_t t = e->tsz;  // element size of the residual stream / SE buffers
  auto dm = [&](void** p, size_t bytes) { return cudaMalloc(p, bytes) == cudaSuccess; };
  bool ok = true;
  ok &= dm((void**)&e->d_inraw, (size_t)bm * C_IN * HW * sizeof(float));
  ok &= dm(&e->d_cur, (size_t)bm * HW * C_TRUNK * t);
  ok &= dm(&e->d_z, (size_t)bm * C_TRUNK * t);
  ok &= dm(&e->d_a, (size_t)bm * SE_SQ * t);
  ok &= dm(&e->d_o, (size_t)bm * 2 * C_TRUNK * t);
  if (e->hybrid) {
    // conv scratch: half (fp16 blocks) + float (fp32 blocks / branch)
    ok &= dm(&e->d_t1, (size_t)bm * HW * C_TRUNK * sizeof(__half));
    ok &= dm(&e->d_t2, (size_t)bm * HW * C_TRUNK * sizeof(__half));
    ok &= dm(&e->d_xh, (size_t)bm * HW * C_TRUNK * sizeof(__half));
    ok &= dm((void**)&e->d_t1f, (size_t)bm * HW * C_TRUNK * sizeof(float));
    ok &= dm((void**)&e->d_brf, (size_t)bm * HW * C_TRUNK * sizeof(float));
    ok &= dm((void**)&e->d_stemin, (size_t)bm * HW * C_IN * sizeof(float));
  } else {
    ok &= dm(&e->d_t1, (size_t)bm * HW * C_TRUNK * t);
    ok &= dm(&e->d_t2, (size_t)bm * HW * C_TRUNK * t);
  }
  ok &= dm((void**)&e->d_head, (size_t)bm * HW * C_TRUNK * sizeof(float));
  ok &= dm((void**)&e->d_polc, (size_t)bm * HW * 2 * sizeof(float));
  ok &= dm((void**)&e->d_polflat, (size_t)bm * 162 * sizeof(float));
  ok &= dm((void**)&e->d_logits, (size_t)bm * N_ACT * sizeof(float));
  ok &= dm((void**)&e->d_vflat, (size_t)bm * HW * sizeof(float));
  ok &= dm((void**)&e->d_vh, (size_t)bm * VAL_HID * sizeof(float));
  ok &= dm((void**)&e->d_value, (size_t)bm * sizeof(float));
  ok &= cudaMallocHost((void**)&e->h_in, (size_t)bm * C_IN * HW * sizeof(float)) == cudaSuccess;
  ok &= cudaMallocHost((void**)&e->h_logits, (size_t)bm * N_ACT * sizeof(float)) == cudaSuccess;
  ok &= cudaMallocHost((void**)&e->h_value, (size_t)bm * sizeof(float)) == cudaSuccess;
  return ok;
}

// ----------------------------------------------------------------------------
// public API
// ----------------------------------------------------------------------------
extern "C" QuoridorEngine* quoridor_engine_create(const char* weights_dir, int fp32, int b_max) {
  if (!weights_dir || b_max <= 0) return nullptr;
  QuoridorEngine* e = new QuoridorEngine();
  std::memset(e, 0, sizeof(*e));
  e->mode = fp32;                 // 0=fp16, 1=fp32, 2=tf32
  e->hybrid = (fp32 == 0);        // fp16 path is the mixed-precision hybrid
  e->fp32 = (fp32 == 1) || (fp32 == 2);  // float storage for fp32 + tf32 plain paths
  e->trunk_ct = (fp32 == 2) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  e->b_max = b_max;
  // residual-stream / SE element size: hybrid + plain-fp32/tf32 use float; only the
  // (now unused) plain-fp16 path would use half. Hybrid stream is float.
  e->tsz = (e->fp32 || e->hybrid) ? sizeof(float) : sizeof(__half);

  if (e->hybrid) {
    e->fp32_stem = true;  // stem is always fp32 in the hybrid path
    e->n_fp32_blocks = DEFAULT_NFP32_BLOCKS;
    if (const char* s = std::getenv("QUORIDOR_SM121_NFP32")) {
      int n = std::atoi(s);
      if (n < 0) n = 0; if (n > N_BLOCKS) n = N_BLOCKS;
      e->n_fp32_blocks = n;
    }
    for (int i = 0; i < N_BLOCKS; ++i) e->blk_fp32[i] = (i >= N_BLOCKS - e->n_fp32_blocks);
  }

  bool ok = true;
  do {
    if (cudaStreamCreate(&e->stream) != cudaSuccess) { ok = false; break; }
    if (cublasCreate(&e->blas) != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
    cublasSetStream(e->blas, e->stream);
    if (cudnnCreate(&e->cudnn) != CUDNN_STATUS_SUCCESS) { ok = false; break; }
    cudnnSetStream(e->cudnn, e->stream);
    Raw r = load_raw(weights_dir);
    if (!r.ok) { ok = false; break; }
    if (!load_weights(e, r)) { ok = false; break; }
    if (!setup_cudnn(e)) { ok = false; break; }
    if (!alloc_buffers(e)) { ok = false; break; }
    if (cudaDeviceSynchronize() != cudaSuccess) { ok = false; break; }

    if (!forward_dispatch(e, b_max)) { ok = false; break; }
    if (cudaStreamSynchronize(e->stream) != cudaSuccess) { ok = false; break; }

    cudaGraph_t g = nullptr;
    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
      bool fb = forward_dispatch(e, b_max);
      cudaError_t ce = cudaStreamEndCapture(e->stream, &g);
      if (ce == cudaSuccess && fb && g &&
          cudaGraphInstantiate(&e->graph_exec, g, nullptr, nullptr, 0) == cudaSuccess) {
        e->graph_ready = true;
      } else { std::fprintf(stderr, "[sm121] CUDA graph unavailable; eager\n"); cudaGetLastError(); }
      if (g) cudaGraphDestroy(g);
    } else { cudaGetLastError(); std::fprintf(stderr, "[sm121] capture begin failed; eager\n"); }
  } while (0);

  if (!ok) { quoridor_engine_destroy(e); return nullptr; }
  const char* mn = e->mode == 0 ? "fp16-TC(hybrid)" : (e->mode == 1 ? "fp32" : "tf32-TC");
  if (e->hybrid)
    std::fprintf(stderr, "[sm121] engine ready (%s, b_max=%d, graph=%d, fp32_stem=%d, "
                 "n_fp32_blocks=%d, ws=%zuKB)\n", mn, b_max, (int)e->graph_ready,
                 (int)e->fp32_stem, e->n_fp32_blocks, e->ws_size / 1024);
  else
    std::fprintf(stderr, "[sm121] engine ready (%s, b_max=%d, graph=%d, ws=%zuKB)\n",
                 mn, b_max, (int)e->graph_ready, e->ws_size / 1024);
  return e;
}

extern "C" int quoridor_engine_forward(QuoridorEngine* e, const float* input, int batch,
                                       float* out_logits, float* out_value) {
  if (!e || !input || batch <= 0 || batch > e->b_max) return 1;
  size_t in_floats = (size_t)batch * C_IN * HW;
  std::memcpy(e->h_in, input, in_floats * sizeof(float));
  size_t full = (size_t)e->b_max * C_IN * HW;
  if (in_floats < full) std::memset(e->h_in + in_floats, 0, (full - in_floats) * sizeof(float));
  if (cudaMemcpyAsync(e->d_inraw, e->h_in, full * sizeof(float), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return 2;
  if (e->graph_ready) { if (cudaGraphLaunch(e->graph_exec, e->stream) != cudaSuccess) return 3; }
  else if (!forward_dispatch(e, e->b_max)) return 3;
  if (cudaMemcpyAsync(e->h_logits, e->d_logits, (size_t)batch * N_ACT * sizeof(float), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return 4;
  if (cudaMemcpyAsync(e->h_value, e->d_value, (size_t)batch * sizeof(float), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return 4;
  if (cudaStreamSynchronize(e->stream) != cudaSuccess) return 5;
  std::memcpy(out_logits, e->h_logits, (size_t)batch * N_ACT * sizeof(float));
  std::memcpy(out_value, e->h_value, (size_t)batch * sizeof(float));
  return 0;
}

extern "C" void quoridor_engine_destroy(QuoridorEngine* e) {
  if (!e) return;
  if (e->graph_ready) cudaGraphExecDestroy(e->graph_exec);
  cudaFree(e->stem_w); cudaFree(e->stem_b);
  for (int i = 0; i < N_BLOCKS; ++i) {
    BlockW& b = e->blk[i];
    cudaFree(b.conv1w); cudaFree(b.conv1w_f); cudaFree(b.conv1b);
    cudaFree(b.conv2w); cudaFree(b.conv2w_f); cudaFree(b.conv2b);
    cudaFree(b.fc1w); cudaFree(b.fc1b); cudaFree(b.fc2w); cudaFree(b.fc2b);
  }
  cudaFree(e->pconv_w); cudaFree(e->pconv_b); cudaFree(e->pfc_w); cudaFree(e->pfc_b);
  cudaFree(e->vconv_w); cudaFree(e->vconv_b);
  cudaFree(e->vfc1_w); cudaFree(e->vfc1_b); cudaFree(e->vfc2_w); cudaFree(e->vfc2_b);
  cudaFree(e->d_inraw); cudaFree(e->d_cur); cudaFree(e->d_t1); cudaFree(e->d_t2);
  cudaFree(e->d_z); cudaFree(e->d_a); cudaFree(e->d_o); cudaFree(e->d_head);
  cudaFree(e->d_xh); cudaFree(e->d_t1f); cudaFree(e->d_brf); cudaFree(e->d_stemin);
  cudaFree(e->d_polc); cudaFree(e->d_polflat); cudaFree(e->d_logits);
  cudaFree(e->d_vflat); cudaFree(e->d_vh); cudaFree(e->d_value); cudaFree(e->d_ws);
  if (e->h_in) cudaFreeHost(e->h_in);
  if (e->h_logits) cudaFreeHost(e->h_logits);
  if (e->h_value) cudaFreeHost(e->h_value);
  if (e->xdesc_stem) cudnnDestroyTensorDescriptor(e->xdesc_stem);
  if (e->xdesc_trunk) cudnnDestroyTensorDescriptor(e->xdesc_trunk);
  if (e->ydesc) cudnnDestroyTensorDescriptor(e->ydesc);
  if (e->wdesc_stem) cudnnDestroyFilterDescriptor(e->wdesc_stem);
  if (e->wdesc_trunk) cudnnDestroyFilterDescriptor(e->wdesc_trunk);
  if (e->convDesc) cudnnDestroyConvolutionDescriptor(e->convDesc);
  if (e->hx_stem_f) cudnnDestroyTensorDescriptor(e->hx_stem_f);
  if (e->h_f64) cudnnDestroyTensorDescriptor(e->h_f64);
  if (e->h_h64) cudnnDestroyTensorDescriptor(e->h_h64);
  if (e->hw_stem_f) cudnnDestroyFilterDescriptor(e->hw_stem_f);
  if (e->hw_trunk_h) cudnnDestroyFilterDescriptor(e->hw_trunk_h);
  if (e->hw_trunk_f) cudnnDestroyFilterDescriptor(e->hw_trunk_f);
  if (e->convDescH) cudnnDestroyConvolutionDescriptor(e->convDescH);
  if (e->convDescF) cudnnDestroyConvolutionDescriptor(e->convDescF);
  if (e->cudnn) cudnnDestroy(e->cudnn);
  if (e->blas) cublasDestroy(e->blas);
  if (e->stream) cudaStreamDestroy(e->stream);
  delete e;
}
