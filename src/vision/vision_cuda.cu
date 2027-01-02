// CUDA-accelerated Qwen4 / Qwen3-VL ViT vision encoder.
// Qwen4 raw-mmproj path streams BF16/F32 mmap weights through a two-slot pinned feeder or keeps a
// converted FP16 resident cache, using cuBLAS Tensor Core FP16->FP32 GEMMs (with pure-CUDA GEMM
// fallback when libcublas is absent) and O(N)-memory tiled online-softmax FlashAttention.
// Other architectures (Gemma4 / Mistral5) keep the legacy per-call scratch implementation.
#include "vision/vision_cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "gpu/cublas_loader.h"

namespace vx::vision {

namespace {

// Dynamic cuBLAS handle wrapper sharing vx::gpu::dlopen_cublas().
struct VisCublas {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int CUDA_R_16F = 2;
  static constexpr int CUDA_R_32F = 0;
  static constexpr int COMPUTE_32F = 68;
  static constexpr int GEMM_DEFAULT_TC = 99;
  static constexpr int MATH_TC = 1;

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  bool tried = false;
  bool ok = false;
  std::mutex mu;

  bool load() {
    std::lock_guard lk(mu);
    if (tried) return ok;
    tried = true;
    lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) return false;
    auto sym = [&](const char* name) { return vx::gpu::dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    return ok;
  }
};

VisCublas& vis_cublas() {
  static VisCublas api;
  return api;
}

// ---- CUDA Kernels ---------------------------------------------------------------------------------------------------

__global__ void vis_f32_to_f16_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half_rn(in[i]);
}

__global__ void vis_add_bias_pos_kernel(float* __restrict__ x,
                                        const float* __restrict__ bias,
                                        const float* __restrict__ pos,
                                        int N, int H) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < N && c < H) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c);
    x[idx] = x[idx] + (bias ? bias[c] : 0.0f) + pos[idx];
  }
}

// Gemma 4 direct RMSNorm (optional weight w_opt, NO +1 offset) -> FP16 and/or FP32
__global__ void __launch_bounds__(256)
vis_rmsnorm_kernel(const float* __restrict__ x,
                   const float* __restrict__ w_opt,
                   int N, int H, float eps,
                   __half* __restrict__ out_f16,
                   float* __restrict__ out_f32) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= N) return;
  const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);
  float sq = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float v = xr[i];
    sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(H);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float val = xr[i] * inv * (w_opt ? w_opt[i] : 1.0f);
    if (out_f16) out_f16[base + static_cast<size_t>(i)] = __float2half_rn(val);
    if (out_f32) out_f32[base + static_cast<size_t>(i)] = val;
  }
}

// Fused dst[r, c] += RMSNorm(sub[r, c], w, eps)
__global__ void __launch_bounds__(256)
vis_rmsnorm_residual_add_kernel(float* __restrict__ dst,
                                const float* __restrict__ sub,
                                const float* __restrict__ w_opt,
                                int N, int H, float eps) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= N) return;
  const float* sr = sub + static_cast<size_t>(r) * static_cast<size_t>(H);
  float* dr = dst + static_cast<size_t>(r) * static_cast<size_t>(H);
  float sq = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float v = sr[i];
    sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dr[i] += sr[i] * inv * (w_opt ? w_opt[i] : 1.0f);
  }
}

// Gemma 4 Vision per-head Q/K RMSNorm + weightless V RMSNorm + 2D Axial RoPE in-place on [N, 3*H].
// `rope_cos` / `rope_sin` layout: [N, DH] = [x(0..DH/4), x(0..DH/4), y(0..DH/4), y(0..DH/4)].
__global__ void __launch_bounds__(128)
vis_g4_qkv_norm_rope_kernel(float* __restrict__ qkv,
                            const float* __restrict__ q_norm_w,
                            const float* __restrict__ k_norm_w,
                            const float* __restrict__ rope_cos,
                            const float* __restrict__ rope_sin,
                            int N, int H, int NH, int DH, float eps) {
  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_v[128];
  __shared__ float s_w[4];
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  if (p >= N || h >= NH) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float* row = qkv + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
  const int ho = h * DH;
  if (tid < DH) {
    s_q[tid] = row[ho + tid];
    s_k[tid] = row[H + ho + tid];
    s_v[tid] = row[2 * H + ho + tid];
  }
  __syncthreads();

  auto rms_head = [&](float* buf, const float* w_opt) {
    float sq = (tid < DH) ? (buf[tid] * buf[tid]) : 0.f;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 4) ? s_w[lane] : 0.f;
      for (int off = 2; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
      if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(DH) + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    if (tid < DH) buf[tid] = buf[tid] * inv * (w_opt ? w_opt[tid] : 1.0f);
    __syncthreads();
  };

  rms_head(s_q, q_norm_w);
  rms_head(s_k, k_norm_w);
  rms_head(s_v, nullptr);

  // 2D Axial RoPE: apply rotate_half separately to X-half [0..spatial) and Y-half [spatial..DH)
  const int spatial = DH >> 1;
  const int nf = spatial >> 1;
  const float* cr = rope_cos + static_cast<size_t>(p) * static_cast<size_t>(DH);
  const float* sr = rope_sin + static_cast<size_t>(p) * static_cast<size_t>(DH);
  auto apply_axial = [&](float* dst_row, const float* buf) {
    if (tid < nf) {
      const float cx = cr[tid], sx = sr[tid];
      const float x0 = buf[tid], x1 = buf[tid + nf];
      dst_row[tid] = x0 * cx - x1 * sx;
      dst_row[tid + nf] = x1 * cx + x0 * sx;

      const float cy = cr[spatial + tid], sy = sr[spatial + tid];
      const float y0 = buf[spatial + tid], y1 = buf[spatial + tid + nf];
      dst_row[spatial + tid] = y0 * cy - y1 * sy;
      dst_row[spatial + tid + nf] = y1 * cy + y0 * sy;
    }
  };
  apply_axial(row + ho, s_q);
  apply_axial(row + H + ho, s_k);
  if (tid < DH) row[2 * H + ho + tid] = s_v[tid];
}

// Gemma 4 Vision fused GeGLU: in [N, 2*FF] ([gate[0..FF), up[FF..2*FF)]) -> out_f16 [N, FF]
__global__ void vis_g4_geglu_to_f16_kernel(const float* __restrict__ in,
                                           __half* __restrict__ out_f16,
                                           int N, int FF) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= N || c >= FF) return;
  const float g = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(c)];
  const float u = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(FF + c)];
  const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
  const float y = 0.5f * g * (1.0f + tanhf(inner)) * u;
  out_f16[static_cast<size_t>(r) * static_cast<size_t>(FF) + static_cast<size_t>(c)] = __float2half_rn(y);
}

// Gemma 4 Vision k x k spatial average pool * sqrt(D) + optional standardize `(h - bias) * scale` -> d_pooled [NM, D]
__global__ void vis_g4_pool_std_kernel(const float* __restrict__ hidden,
                                       const float* __restrict__ std_bias,
                                       const float* __restrict__ std_scale,
                                       float* __restrict__ pooled,
                                       int grid_h, int grid_w, int pool_k, int D) {
  const int tok = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  const int out_h = grid_h / pool_k;
  const int out_w = grid_w / pool_k;
  if (tok >= out_h * out_w || d >= D) return;
  const int oh = tok / out_w;
  const int ow = tok % out_w;
  float sum = 0.f;
  for (int dy = 0; dy < pool_k; ++dy) {
    for (int dx = 0; dx < pool_k; ++dx) {
      const int p = (oh * pool_k + dy) * grid_w + (ow * pool_k + dx);
      sum += hidden[static_cast<size_t>(p) * static_cast<size_t>(D) + static_cast<size_t>(d)];
    }
  }
  float v = (sum / static_cast<float>(pool_k * pool_k)) * sqrtf(static_cast<float>(D));
  if (std_bias && std_scale) v = (v - std_bias[d]) * std_scale[d];
  pooled[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)] = v;
}

__global__ void vis_add_bias_kernel(float* __restrict__ x, const float* __restrict__ bias, int N, int M) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < N && c < M) {
    x[static_cast<size_t>(r) * static_cast<size_t>(M) + static_cast<size_t>(c)] += bias[c];
  }
}

__global__ void vis_add_bias_res_kernel(float* __restrict__ dst_res,
                                        const float* __restrict__ proj,
                                        const float* __restrict__ bias,
                                        int N, int H) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < N && c < H) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c);
    dst_res[idx] += proj[idx] + (bias ? bias[c] : 0.0f);
  }
}

// On-the-fly GPU dequantization kernels for compact Int8Row (-52% RAM/H2D) and Q4_0 (-72% RAM/H2D) vision weights.
__global__ void vis_dequant_int8row_to_f16_kernel(const uint8_t* __restrict__ q,
                                                  const float* __restrict__ s_row,
                                                  __half* __restrict__ out_f16,
                                                  int M, int K) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<size_t>(K));
  const float w = s_row[r] * (static_cast<float>(q[idx]) - 128.0f);
  out_f16[idx] = __float2half_rn(w);
}

__global__ void vis_dequant_q4_0_to_f16_kernel(const uint8_t* __restrict__ q4,
                                               __half* __restrict__ out_f16,
                                               size_t n_blocks) {
  const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk >= n_blocks) return;
  const uint8_t* p = q4 + blk * 18u;
  uint16_t d_bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
  __half* dst = out_f16 + blk * 32u;
  for (int i = 0; i < 16; ++i) {
    const uint8_t b = p[2 + i];
    const float v0 = (static_cast<float>(b & 0x0Fu) - 8.0f) * d;
    const float v1 = (static_cast<float>(b >> 4) - 8.0f) * d;
    dst[i] = __float2half_rn(v0);
    dst[16 + i] = __float2half_rn(v1);
  }
}

// Mistral 5 Pixtral SwiGLU: in [N, 2*FF] ([w1(gate)[0..FF), w3(up)[FF..2*FF)]) -> out_f16 [N, FF]
__global__ void vis_swiglu_to_f16_kernel(const float* __restrict__ in,
                                         __half* __restrict__ out_f16,
                                         int N, int FF) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= N || c >= FF) return;
  const float g = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(c)];
  const float u = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(FF + c)];
  const float silu = g / (1.0f + expf(-g));
  out_f16[static_cast<size_t>(r) * static_cast<size_t>(FF) + static_cast<size_t>(c)] = __float2half_rn(silu * u);
}

// Exact Mistral3PatchMerger F.unfold channel-major gather:
// x [gh * gw, H] -> out_f16 [mh * mw, H * s * s] with idx = c * (s*s) + dy * s + dx.
__global__ void vis_pixtral_unfold_to_f16_kernel(const float* __restrict__ x,
                                                 __half* __restrict__ out_f16,
                                                 int gh, int gw, int s, int H) {
  const int mh_n = gh / s;
  const int mw_n = gw / s;
  const int tok = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (tok >= mh_n * mw_n || c >= H) return;
  const int mh = tok / mw_n;
  const int mw = tok % mw_n;
  const int s2 = s * s;
  __half* dst = out_f16 + static_cast<size_t>(tok) * static_cast<size_t>(H * s2) + static_cast<size_t>(c * s2);
  for (int dy = 0; dy < s; ++dy) {
    for (int dx = 0; dx < s; ++dx) {
      const int p = (mh * s + dy) * gw + (mw * s + dx);
      dst[dy * s + dx] = __float2half_rn(x[static_cast<size_t>(p) * static_cast<size_t>(H) + static_cast<size_t>(c)]);
    }
  }
}

// Exact FP32 LayerNorm -> FP16 (or FP32 if out_f32 != nullptr). One 256-thread CTA per row.
__global__ void __launch_bounds__(256)
vis_layernorm_kernel(const float* __restrict__ x,
                     const float* __restrict__ w,
                     const float* __restrict__ b,
                     int N, int H, float eps,
                     __half* __restrict__ out_f16,
                     float* __restrict__ out_f32) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= N) return;
  const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);

  float sum = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) sum += xr[i];
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = v / static_cast<float>(H);
  }
  __syncthreads();
  const float mean = smem[0];
  __syncthreads();  // prevent WAR hazard on smem[0] before warp 0 writes sq

  float sq = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float d = xr[i] - mean;
    sq += d * d;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(H);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float val = (xr[i] - mean) * inv * w[i] + b[i];
    if (out_f16) out_f16[base + static_cast<size_t>(i)] = __float2half_rn(val);
    if (out_f32) out_f32[base + static_cast<size_t>(i)] = val;
  }
}

__global__ void vis_bias_gelu_to_f16_kernel(const float* __restrict__ in,
                                            const float* __restrict__ bias,
                                            __half* __restrict__ out_f16,
                                            int N, int M, bool tanh_approx) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= N || c >= M) return;
  const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(M) + static_cast<size_t>(c);
  const float x = in[idx] + (bias ? bias[c] : 0.0f);
  float y = 0.f;
  if (tanh_approx) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    y = 0.5f * x * (1.0f + tanhf(inner));
  } else {
    y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
  }
  out_f16[idx] = __float2half_rn(y);
}

// Applies optional bias + 2D Vision RoPE in-place on contiguous QKV [N, 3*H] (Q=[0..H), K=[H..2H), V=[2H..3H)).
// interleaved_pairs=false: half-split NeoX pairs (i, i + DH/2) [Qwen4VL].
// interleaved_pairs=true:  adjacent complex pairs (2*i, 2*i + 1) [Mistral5 / Pixtral native FITQ & GGUF].
__global__ void vis_qkv_bias_rope_kernel(float* __restrict__ qkv,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ rope_cos,
                                         const float* __restrict__ rope_sin,
                                         int N, int H, int NH, int DH,
                                         bool interleaved_pairs) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int i = threadIdx.x;
  if (p >= N || h >= NH) return;
  const int half = DH >> 1;
  float* row = qkv + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
  const int ho = h * DH;
  if (i < half) {
    const float c = rope_cos[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)];
    const float s = rope_sin[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)];
    const int i0 = interleaved_pairs ? (2 * i) : i;
    const int i1 = interleaved_pairs ? (2 * i + 1) : (i + half);
    const float q1 = row[ho + i0] + (bias ? bias[ho + i0] : 0.0f);
    const float q2 = row[ho + i1] + (bias ? bias[ho + i1] : 0.0f);
    row[ho + i0] = q1 * c - q2 * s;
    row[ho + i1] = q2 * c + q1 * s;

    const float k1 = row[H + ho + i0] + (bias ? bias[H + ho + i0] : 0.0f);
    const float k2 = row[H + ho + i1] + (bias ? bias[H + ho + i1] : 0.0f);
    row[H + ho + i0] = k1 * c - k2 * s;
    row[H + ho + i1] = k2 * c + k1 * s;
  }
  if (i < DH && bias) {
    row[2 * H + ho + i] += bias[2 * H + ho + i];
  }
}

// Tiled online-softmax FlashAttention for Vision ViT (bidirectional, O(N) VRAM, exact FP32).
// Each block has 4 warps (128 threads) = 4 query rows for one head `h`, cooperatively tiling K and V
// in shared memory [TILE_K=16, DH] (handles any DH <= 128).
template <int TILE_K>
__global__ void __launch_bounds__(128)
vis_flash_attn_kernel(const float* __restrict__ qkv,
                      float* __restrict__ out,
                      int N, int H, int NH, int DH, float scale) {
  extern __shared__ float smem[];
  float* sK = smem;                     // [TILE_K, DH]
  float* sV = smem + TILE_K * DH;       // [TILE_K, DH]

  const int h = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qi = blockIdx.x * 4 + warp;
  if (h >= NH) return;

  const size_t stride = static_cast<size_t>(3 * H);
  const int ho = h * DH;

  // Up to 4 registers per lane covers DH <= 128 (DH=72 uses 3).
  float qr[4] = {0.f, 0.f, 0.f, 0.f};
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (qi < N) {
    const float* qptr = qkv + static_cast<size_t>(qi) * stride + ho;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = lane + k * 32;
      if (d < DH) qr[k] = qptr[d];
    }
  }

  float m_i = -1e30f;
  float l_i = 0.f;

  for (int kb = 0; kb < N; kb += TILE_K) {
    const int n_tile = min(TILE_K, N - kb);
    // Cooperative load of K and V tile into shared memory
    const int total = n_tile * DH;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int t = idx / DH;
      const int d = idx - t * DH;
      const float* row = qkv + static_cast<size_t>(kb + t) * stride;
      sK[idx] = row[H + ho + d];
      sV[idx] = row[2 * H + ho + d];
    }
    __syncthreads();

    if (qi < N) {
      for (int t = 0; t < n_tile; ++t) {
        const float* kt = sK + t * DH;
        float dot = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int d = lane + k * 32;
          if (d < DH) dot += qr[k] * kt[d];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;

        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        const float* vt = sV + t * DH;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int d = lane + k * 32;
          if (d < DH) acc[k] = acc[k] * alpha + p * vt[d];
        }
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (qi < N) {
    const float inv_l = (l_i > 0.f) ? (1.0f / l_i) : 0.f;
    float* optr = out + static_cast<size_t>(qi) * static_cast<size_t>(H) + ho;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = lane + k * 32;
      if (d < DH) optr[d] = acc[k] * inv_l;
    }
  }
}

// Pure-CUDA tiled FP16*FP16->FP32 GEMM fallback (used only when libcublas is not installed).
// Computes Y[N, M] = X[N, K] @ W[M, K]^T (all row-major).
__global__ void vis_gemm_f16_fallback_kernel(const __half* __restrict__ X,
                                             const __half* __restrict__ W,
                                             float* __restrict__ Y,
                                             int N, int M, int K) {
  __shared__ float sX[16][16];
  __shared__ float sW[16][16];
  const int row = blockIdx.y * 16 + threadIdx.y;
  const int col = blockIdx.x * 16 + threadIdx.x;
  float acc = 0.f;
  for (int kb = 0; kb < K; kb += 16) {
    const int xk = kb + threadIdx.x;
    const int wk = kb + threadIdx.y;
    sX[threadIdx.y][threadIdx.x] = (row < N && xk < K) ? __half2float(X[static_cast<size_t>(row) * K + xk]) : 0.f;
    sW[threadIdx.x][threadIdx.y] = (col < M && wk < K) ? __half2float(W[static_cast<size_t>(col) * K + wk]) : 0.f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc += sX[threadIdx.y][i] * sW[threadIdx.x][i];
    __syncthreads();
  }
  if (row < N && col < M) Y[static_cast<size_t>(row) * M + col] = acc;
}

bool launch_gemm(VisCublas& api, VisCublas::Handle handle, cudaStream_t st,
                 const __half* d_X, const __half* d_W, float* d_Y,
                 int N, int M, int K) {
  if (handle && api.gemm_ex_fn) {
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y[N,M] = X[N,K] @ W[M,K]^T  <=>  Col-major Y_c[M,N] = W_c[K,M]^T @ X_c[K,N]
    const int rc = api.gemm_ex_fn(handle, VisCublas::OP_T, VisCublas::OP_N,
                                  M, N, K, &alpha,
                                  d_W, VisCublas::CUDA_R_16F, K,
                                  d_X, VisCublas::CUDA_R_16F, K,
                                  &beta,
                                  d_Y, VisCublas::CUDA_R_32F, M,
                                  VisCublas::COMPUTE_32F, VisCublas::GEMM_DEFAULT_TC);
    if (rc == 0) return true;
  }
  dim3 blk(16, 16);
  dim3 grd((M + 15) / 16, (N + 15) / 16);
  vis_gemm_f16_fallback_kernel<<<grd, blk, 0, st>>>(d_X, d_W, d_Y, N, M, K);
  return true;
}

struct DevBuf {
  void* ptr = nullptr;
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  bool alloc(size_t bytes) {
    if (bytes == 0) return true;
    return cudaMalloc(&ptr, bytes) == cudaSuccess;
  }
  template <typename T>
  T* as() const { return static_cast<T*>(ptr); }
};

// ---- Phase 2: Neo-style raw mmap streaming / resident GPU cache for Qwen4VL vision --------------------------------

inline size_t vis_up256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

__device__ __forceinline__ unsigned short vis_bf16_bits_to_f16(unsigned short b) {
  const float f = __uint_as_float(static_cast<unsigned>(b) << 16);
  union { __half h; unsigned short u; } cvt;
  cvt.h = __float2half_rn(f);
  return cvt.u;
}

__global__ void vis_bf16_to_f16_inplace_kernel(unsigned short* __restrict__ p, size_t n) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    p[i] = vis_bf16_bits_to_f16(p[i]);
  }
}

__global__ void vis_add_bias_pos2_kernel(float* __restrict__ x,
                                         const float* __restrict__ extra,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ pos,
                                         int N, int H) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < N && c < H) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c);
    float v = x[idx];
    if (extra) v += extra[idx];
    if (bias) v += bias[c];
    if (pos) v += pos[idx];
    x[idx] = v;
  }
}

struct VisLayerLayout {
  size_t ln1_w = 0, ln1_b = 0, qkv_b = 0, out_b = 0, ln2_w = 0, ln2_b = 0, up_b = 0, dn_b = 0;
  size_t qkv_w = 0, out_w = 0, up_w = 0, dn_w = 0;
  size_t total = 0;
};

static VisLayerLayout vis_make_layer_layout(int H, int FF) {
  VisLayerLayout L;
  size_t o = 0;
  auto add = [&](size_t bytes) -> size_t { const size_t r = o; o += vis_up256(bytes); return r; };
  L.ln1_w = add(static_cast<size_t>(H) * 4);
  L.ln1_b = add(static_cast<size_t>(H) * 4);
  L.qkv_b = add(static_cast<size_t>(3) * H * 4);
  L.out_b = add(static_cast<size_t>(H) * 4);
  L.ln2_w = add(static_cast<size_t>(H) * 4);
  L.ln2_b = add(static_cast<size_t>(H) * 4);
  L.up_b = add(static_cast<size_t>(FF) * 4);
  L.dn_b = add(static_cast<size_t>(H) * 4);
  L.qkv_w = add(static_cast<size_t>(3) * H * H * 2);
  L.out_w = add(static_cast<size_t>(H) * H * 2);
  L.up_w = add(static_cast<size_t>(FF) * H * 2);
  L.dn_w = add(static_cast<size_t>(H) * FF * 2);
  L.total = o;
  return L;
}

struct VisLinearSlotLayout {
  size_t w = 0, b = 0, total = 0;
};

static VisLinearSlotLayout vis_make_linear_layout(size_t M, size_t K) {
  VisLinearSlotLayout L;
  L.w = 0;
  L.b = vis_up256(M * K * 2);
  L.total = L.b + vis_up256(M * 4);
  return L;
}

struct VisResidentLayout {
  size_t patch_w0 = 0, patch_w1 = 0;
  size_t layers_base = 0;
  size_t mm0_w = 0, mm0_b = 0, mm2_w = 0, mm2_b = 0;
  size_t total = 0;
  VisLayerLayout layer;
};

static VisResidentLayout vis_make_resident_layout(int H, int n_layer, size_t PD, size_t MD, size_t OD,
                                                  bool has_w1, const VisLayerLayout& layer) {
  VisResidentLayout L;
  L.layer = layer;
  size_t o = 0;
  auto add = [&](size_t bytes) -> size_t { const size_t r = o; o += vis_up256(bytes); return r; };
  L.patch_w0 = add(static_cast<size_t>(H) * PD * 2);
  L.patch_w1 = has_w1 ? add(static_cast<size_t>(H) * PD * 2) : L.patch_w0;
  L.layers_base = o;
  o += layer.total * static_cast<size_t>(std::max(0, n_layer));
  L.mm0_w = add(MD * MD * 2);
  L.mm0_b = add(MD * 4);
  L.mm2_w = add(OD * MD * 2);
  L.mm2_b = add(OD * 4);
  L.total = o;
  return L;
}

struct VisPinnedFeeder {
  static constexpr size_t kHalf = 16ull << 20;
  uint8_t* pin = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t copied[2] = {nullptr, nullptr};
  bool recorded[2] = {false, false};
  int at = 0;
  bool open_ok = false;

  bool open(std::string* err) {
    if (open_ok) return true;
    cudaError_t e = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) { if (err) *err = std::string("vision raw: copy stream failed: ") + cudaGetErrorString(e); return false; }
    for (auto& ev : copied) {
      e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
      if (e != cudaSuccess) { if (err) *err = std::string("vision raw: feeder event failed: ") + cudaGetErrorString(e); return false; }
    }
    e = cudaHostAlloc(reinterpret_cast<void**>(&pin), 2 * kHalf,
                      cudaHostAllocWriteCombined | cudaHostAllocPortable);
    if (e != cudaSuccess) {
      e = cudaHostAlloc(reinterpret_cast<void**>(&pin), 2 * kHalf, cudaHostAllocPortable);
      if (e != cudaSuccess) { if (err) *err = std::string("vision raw: pinned feeder alloc failed: ") + cudaGetErrorString(e); return false; }
    }
    open_ok = true;
    return true;
  }

  bool send(void* dst, const void* src, size_t n, std::string* err) {
    if (n == 0) return true;
    for (size_t o = 0; o < n; o += kHalf) {
      const size_t k = std::min(kHalf, n - o);
      if (recorded[at]) {
        cudaError_t e = cudaEventSynchronize(copied[at]);
        if (e != cudaSuccess) { if (err) *err = std::string("vision raw: feeder wait failed: ") + cudaGetErrorString(e); return false; }
      }
      std::memcpy(pin + static_cast<size_t>(at) * kHalf, static_cast<const uint8_t*>(src) + o, k);
      cudaError_t e = cudaMemcpyAsync(static_cast<uint8_t*>(dst) + o, pin + static_cast<size_t>(at) * kHalf, k,
                                      cudaMemcpyHostToDevice, copy_stream);
      if (e != cudaSuccess) { if (err) *err = std::string("vision raw: H2D failed: ") + cudaGetErrorString(e); return false; }
      e = cudaEventRecord(copied[at], copy_stream);
      if (e != cudaSuccess) { if (err) *err = std::string("vision raw: feeder record failed: ") + cudaGetErrorString(e); return false; }
      recorded[at] = true;
      at ^= 1;
    }
    return true;
  }
};

struct VisionGpuState {
  bool initialized = false;
  int dev = -1;
  cudaStream_t st = nullptr;
  VisCublas::Handle cublas = nullptr;
  VisPinnedFeeder feeder;
  cudaEvent_t slot_ready[2] = {nullptr, nullptr};
  cudaEvent_t slot_done[2] = {nullptr, nullptr};
  cudaEvent_t ev_prep_ready = nullptr;
  cudaEvent_t ev_patch_done = nullptr;
  cudaEvent_t ev_res_ready = nullptr;

  // Workspace pool (activations).
  void* ws_raw = nullptr;
  size_t ws_bytes = 0;
  int ws_cap_p = 0, ws_cap_m = 0;
  int ws_H = 0, ws_FF = 0, ws_MD = 0, ws_OD = 0, ws_PD = 0, ws_dhead = 0;
  float* ws_x = nullptr;
  float* ws_aux = nullptr;
  float* ws_wide = nullptr;
  __half* ws_in = nullptr;
  float* ws_b = nullptr;
  float* ws_ln_w = nullptr;
  float* ws_ln_b = nullptr;
  float* ws_cos = nullptr;
  float* ws_sin = nullptr;

  // Stream-mode weight slots.
  uint8_t* w_slot[2] = {nullptr, nullptr};
  size_t w_slot_bytes = 0;

  // Resident FP16 cache.
  uint8_t* w_res = nullptr;
  size_t w_res_bytes = 0;
  bool resident_ready = false;
  int res_H = 0, res_FF = 0, res_nlayer = 0, res_PD = 0, res_MD = 0, res_OD = 0;
  bool res_has_w1 = false;
  const void* res_key_mm0 = nullptr;
  const void* res_key_layers = nullptr;
  const void* res_key_patch = nullptr;

  int last_mode = -1;
  bool logged_once = false;
  std::mutex mu;
};

static VisionGpuState g_vision_gpu_states[32];

static VisionGpuState& vision_gpu_state_for(int dev) {
  if (dev < 0) dev = 0;
  if (dev >= 32) dev = 31;
  return g_vision_gpu_states[dev];
}

static bool vis_raw_same(const VisionRawTensor& a, const VisionRawTensor& b) {
  return a.data == b.data && a.type == b.type && a.n == b.n;
}

static bool vis_state_init(VisionGpuState& S, int dev, std::string* err) {
  if (S.initialized) return true;
  cudaError_t e = cudaStreamCreateWithFlags(&S.st, cudaStreamNonBlocking);
  if (e != cudaSuccess) { if (err) *err = std::string("vision raw: stream create failed: ") + cudaGetErrorString(e); return false; }
  auto mk = [&](cudaEvent_t& ev) -> bool {
    e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (e != cudaSuccess) { if (err) *err = std::string("vision raw: event create failed: ") + cudaGetErrorString(e); return false; }
    return true;
  };
  if (!mk(S.slot_ready[0]) || !mk(S.slot_ready[1]) || !mk(S.slot_done[0]) || !mk(S.slot_done[1]) ||
      !mk(S.ev_prep_ready) || !mk(S.ev_patch_done) || !mk(S.ev_res_ready)) {
    return false;
  }
  if (!S.feeder.open(err)) return false;
  auto& api = vis_cublas();
  if (api.load() && api.create_fn) {
    VisCublas::Handle h = nullptr;
    if (api.create_fn(&h) == 0) {
      api.set_stream_fn(h, S.st);
      if (api.set_math_fn) api.set_math_fn(h, VisCublas::MATH_TC);
      S.cublas = h;
    }
  }
  S.dev = dev;
  S.initialized = true;
  return true;
}

static bool vis_resident_matches(const VisionGpuState& S, const VisionCudaRequest& req, bool has_w1) {
  return S.resident_ready && S.res_H == req.hidden && S.res_FF == req.inter &&
         S.res_nlayer == req.n_layer && S.res_PD == req.patch_dim && S.res_MD == req.merge_dim &&
         S.res_OD == req.out_dim && S.res_has_w1 == has_w1 &&
         S.res_key_mm0 == req.raw_mm0_w.data &&
         S.res_key_layers == static_cast<const void*>(req.raw_layers) &&
         S.res_key_patch == req.raw_patch_w0.data;
}

static bool vis_ws_ensure(VisionGpuState& S, const VisionCudaRequest& req, int cap_p, int cap_m, std::string* err) {
  if (S.ws_raw && S.ws_cap_p >= cap_p && S.ws_cap_m >= cap_m &&
      S.ws_H == req.hidden && S.ws_FF == req.inter && S.ws_MD == req.merge_dim &&
      S.ws_OD == req.out_dim && S.ws_PD == req.patch_dim && S.ws_dhead == req.d_head) {
    return true;
  }
  if (S.st) (void)cudaStreamSynchronize(S.st);
  if (S.ws_raw) { (void)cudaFree(S.ws_raw); S.ws_raw = nullptr; }
  S.ws_bytes = 0;
  S.ws_x = S.ws_aux = S.ws_wide = S.ws_b = S.ws_ln_w = S.ws_ln_b = S.ws_cos = S.ws_sin = nullptr;
  S.ws_in = nullptr;

  const size_t H = static_cast<size_t>(req.hidden);
  const size_t FF = static_cast<size_t>(req.inter);
  const size_t MD = static_cast<size_t>(req.merge_dim);
  const size_t OD = static_cast<size_t>(req.out_dim);
  const size_t PD = static_cast<size_t>(req.patch_dim);
  const size_t N = static_cast<size_t>(cap_p);
  const size_t NM = static_cast<size_t>(cap_m);
  const size_t x_elems = std::max(N * H, NM * OD);
  const size_t wide_elems = std::max({N * size_t(3) * H, N * FF, NM * MD, NM * OD, N * PD});
  const size_t in_elems = std::max({N * H, N * FF, N * PD, NM * MD});
  const size_t b_elems = std::max({size_t(3) * H, FF, MD, OD});
  const size_t rope_elems = N * static_cast<size_t>(std::max(1, req.d_head / 2));
  const size_t total = vis_up256(x_elems * 4) * 2 + vis_up256(wide_elems * 4) + vis_up256(in_elems * 2) +
                       vis_up256(b_elems * 4) + vis_up256(H * 4) * 2 + vis_up256(rope_elems * 4) * 2;
  void* raw = nullptr;
  cudaError_t e = cudaMalloc(&raw, total);
  if (e != cudaSuccess) {
    size_t fb = 0, tb = 0;
    const bool hf = (cudaMemGetInfo(&fb, &tb) == cudaSuccess);
    if (err) {
      *err = "insufficient free VRAM for vision workspace (" + std::to_string(total) + " bytes, " +
             (hf ? std::to_string(fb) + " bytes free" : std::string("free unknown")) + "): " + cudaGetErrorString(e);
    }
    return false;
  }
  S.ws_raw = raw;
  S.ws_bytes = total;
  S.ws_cap_p = cap_p;
  S.ws_cap_m = cap_m;
  S.ws_H = req.hidden; S.ws_FF = req.inter; S.ws_MD = req.merge_dim;
  S.ws_OD = req.out_dim; S.ws_PD = req.patch_dim; S.ws_dhead = req.d_head;
  size_t off = 0;
  auto take = [&](size_t bytes) -> void* { void* p = static_cast<uint8_t*>(raw) + off; off += vis_up256(bytes); return p; };
  S.ws_x = static_cast<float*>(take(x_elems * 4));
  S.ws_aux = static_cast<float*>(take(x_elems * 4));
  S.ws_wide = static_cast<float*>(take(wide_elems * 4));
  S.ws_in = static_cast<__half*>(take(in_elems * 2));
  S.ws_b = static_cast<float*>(take(b_elems * 4));
  S.ws_ln_w = static_cast<float*>(take(H * 4));
  S.ws_ln_b = static_cast<float*>(take(H * 4));
  S.ws_cos = static_cast<float*>(take(rope_elems * 4));
  S.ws_sin = static_cast<float*>(take(rope_elems * 4));
  return true;
}

static bool vis_slots_ensure(VisionGpuState& S, size_t slot_bytes, std::string* err) {
  if (S.w_slot[0] && S.w_slot[1] && S.w_slot_bytes >= slot_bytes) return true;
  if (S.st) (void)cudaStreamSynchronize(S.st);
  if (S.w_slot[0]) { (void)cudaFree(S.w_slot[0]); S.w_slot[0] = nullptr; }
  if (S.w_slot[1]) { (void)cudaFree(S.w_slot[1]); S.w_slot[1] = nullptr; }
  S.w_slot_bytes = 0;
  cudaError_t e = cudaMalloc(&S.w_slot[0], slot_bytes);
  if (e != cudaSuccess) {
    if (err) *err = std::string("insufficient VRAM for vision stream slots (") + std::to_string(slot_bytes) + " bytes): " + cudaGetErrorString(e);
    return false;
  }
  e = cudaMalloc(&S.w_slot[1], slot_bytes);
  if (e != cudaSuccess) {
    (void)cudaFree(S.w_slot[0]); S.w_slot[0] = nullptr;
    if (err) *err = std::string("insufficient VRAM for vision stream slots (") + std::to_string(slot_bytes) + " bytes): " + cudaGetErrorString(e);
    return false;
  }
  S.w_slot_bytes = slot_bytes;
  return true;
}

static bool vis_prepare_resident(VisionGpuState& S, const VisionCudaRequest& req, const VisResidentLayout& L,
                                 bool has_w1, std::string* err) {
  const auto t0 = std::chrono::steady_clock::now();
  const size_t H = static_cast<size_t>(req.hidden);
  const size_t PD = static_cast<size_t>(req.patch_dim);
  const size_t patch_raw_one = vis_up256(H * PD * 4);
  const size_t patch_raw_total = patch_raw_one * (has_w1 ? 2ull : 1ull);

  if (S.w_res) {
    (void)cudaStreamSynchronize(S.st);
    if (S.feeder.copy_stream) (void)cudaStreamSynchronize(S.feeder.copy_stream);
    (void)cudaFree(S.w_res);
    S.w_res = nullptr;
    S.w_res_bytes = 0;
    S.resident_ready = false;
  }
  cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&S.w_res), L.total);
  if (e != cudaSuccess) {
    if (err) *err = std::string("insufficient VRAM for resident vision weights (") + std::to_string(L.total) + " bytes): " + cudaGetErrorString(e);
    return false;
  }
  S.w_res_bytes = L.total;

  void* tmp = nullptr;
  e = cudaMalloc(&tmp, patch_raw_total);
  if (e != cudaSuccess) {
    if (err) *err = std::string("insufficient VRAM for vision patch staging: ") + cudaGetErrorString(e);
    (void)cudaFree(S.w_res); S.w_res = nullptr; S.w_res_bytes = 0;
    return false;
  }
  uint8_t* res = S.w_res;
  auto send_raw = [&](void* dst, const VisionRawTensor& t) -> bool {
    if (!t.data) { if (err) *err = "vision raw: missing resident tensor"; return false; }
    const size_t bytes = (t.type == 0) ? static_cast<size_t>(t.n) * 4ull
                                       : ((t.type == 1 || t.type == 30) ? static_cast<size_t>(t.n) * 2ull : 0ull);
    if (bytes == 0) { if (err) *err = "vision raw: unsupported tensor type in resident weights"; return false; }
    return S.feeder.send(dst, t.data, bytes, err);
  };
  bool ok = true;
  auto cleanup_fail = [&]() {
    if (S.feeder.copy_stream) (void)cudaStreamSynchronize(S.feeder.copy_stream);
    (void)cudaStreamSynchronize(S.st);
    if (tmp) { (void)cudaFree(tmp); tmp = nullptr; }
    if (S.w_res) { (void)cudaFree(S.w_res); S.w_res = nullptr; S.w_res_bytes = 0; S.resident_ready = false; }
  };

  ok = S.feeder.send(tmp, req.raw_patch_w0.data, H * PD * 4, err);
  if (ok && has_w1) ok = S.feeder.send(static_cast<uint8_t*>(tmp) + patch_raw_one, req.raw_patch_w1.data, H * PD * 4, err);
  for (int l = 0; ok && l < req.n_layer; ++l) {
    const auto& rl = req.raw_layers[l];
    uint8_t* lb = res + L.layers_base + static_cast<size_t>(l) * L.layer.total;
    const auto& ll = L.layer;
    ok = send_raw(lb + ll.ln1_w, rl.ln1_w) && send_raw(lb + ll.ln1_b, rl.ln1_b) &&
         send_raw(lb + ll.qkv_b, rl.qkv_b) && send_raw(lb + ll.out_b, rl.out_b) &&
         send_raw(lb + ll.ln2_w, rl.ln2_w) && send_raw(lb + ll.ln2_b, rl.ln2_b) &&
         send_raw(lb + ll.up_b, rl.up_b) && send_raw(lb + ll.dn_b, rl.dn_b) &&
         send_raw(lb + ll.qkv_w, rl.qkv_w) && send_raw(lb + ll.out_w, rl.out_w) &&
         send_raw(lb + ll.up_w, rl.up_w) && send_raw(lb + ll.dn_w, rl.dn_w);
  }
  if (ok) {
    ok = send_raw(res + L.mm0_w, req.raw_mm0_w) && send_raw(res + L.mm0_b, req.raw_mm0_b) &&
         send_raw(res + L.mm2_w, req.raw_mm2_w) && send_raw(res + L.mm2_b, req.raw_mm2_b);
  }
  if (!ok) { cleanup_fail(); return false; }

  e = cudaEventRecord(S.ev_res_ready, S.feeder.copy_stream);
  if (e != cudaSuccess) { if (err) *err = std::string("vision raw: resident event failed: ") + cudaGetErrorString(e); cleanup_fail(); return false; }
  e = cudaStreamWaitEvent(S.st, S.ev_res_ready, 0);
  if (e != cudaSuccess) { if (err) *err = std::string("vision raw: resident wait failed: ") + cudaGetErrorString(e); cleanup_fail(); return false; }

  auto convert_inplace = [&](uint8_t* base, size_t off, const VisionRawTensor& t) {
    if (t.type == 30) {
      const size_t n = static_cast<size_t>(t.n);
      const unsigned grid = static_cast<unsigned>(std::min<size_t>((n + 255u) / 256u, 4096u));
      if (grid) vis_bf16_to_f16_inplace_kernel<<<grid, 256, 0, S.st>>>(reinterpret_cast<unsigned short*>(base + off), n);
    }
  };
  // Patch F32 -> F16 into resident cache.
  {
    const size_t n_el = H * PD;
    const unsigned grid = static_cast<unsigned>((n_el + 255u) / 256u);
    vis_f32_to_f16_kernel<<<grid, 256, 0, S.st>>>(static_cast<const float*>(tmp),
                                                  reinterpret_cast<__half*>(res + L.patch_w0), n_el);
    if (has_w1) {
      vis_f32_to_f16_kernel<<<grid, 256, 0, S.st>>>(reinterpret_cast<const float*>(static_cast<uint8_t*>(tmp) + patch_raw_one),
                                                    reinterpret_cast<__half*>(res + L.patch_w1), n_el);
    }
  }
  for (int l = 0; l < req.n_layer; ++l) {
    const auto& rl = req.raw_layers[l];
    uint8_t* lb = res + L.layers_base + static_cast<size_t>(l) * L.layer.total;
    convert_inplace(lb, L.layer.qkv_w, rl.qkv_w);
    convert_inplace(lb, L.layer.out_w, rl.out_w);
    convert_inplace(lb, L.layer.up_w, rl.up_w);
    convert_inplace(lb, L.layer.dn_w, rl.dn_w);
  }
  convert_inplace(res, L.mm0_w, req.raw_mm0_w);
  convert_inplace(res, L.mm2_w, req.raw_mm2_w);
  e = cudaGetLastError();
  if (e != cudaSuccess) { if (err) *err = std::string("vision raw: resident convert launch failed: ") + cudaGetErrorString(e); cleanup_fail(); return false; }
  e = cudaStreamSynchronize(S.st);
  if (e != cudaSuccess) { if (err) *err = std::string("vision raw: resident convert failed: ") + cudaGetErrorString(e); cleanup_fail(); return false; }
  (void)cudaFree(tmp);
  tmp = nullptr;

  S.resident_ready = true;
  S.res_H = req.hidden; S.res_FF = req.inter; S.res_nlayer = req.n_layer;
  S.res_PD = req.patch_dim; S.res_MD = req.merge_dim; S.res_OD = req.out_dim;
  S.res_has_w1 = has_w1;
  S.res_key_mm0 = req.raw_mm0_w.data;
  S.res_key_layers = static_cast<const void*>(req.raw_layers);
  S.res_key_patch = req.raw_patch_w0.data;
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[vision-cuda] resident cache ready: %.1f MiB FP16 in %.1f ms\n",
               static_cast<double>(L.total) / 1048576.0, ms);
  return true;
}

static bool vis_raw_forward_qwen4(const VisionCudaRequest& req, std::string* err_out) {
  const auto t_start = std::chrono::steady_clock::now();
  auto fail_early = [&](const std::string& msg) -> bool {
    if (err_out) *err_out = msg;
    (void)cudaGetLastError();
    return false;
  };
  if (!req.raw_layers) return fail_early("vision raw: raw_layers is null");
  if (req.n_patches <= 0 || req.n_merged <= 0 || req.hidden <= 0 || req.inter <= 0 || req.n_layer <= 0)
    return fail_early("vision raw: invalid dimensions");
  if (req.d_head > 128) return fail_early("d_head > 128 not supported by CUDA FlashAttention kernel");

  int prev_dev = -1;
  const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!had_dev) (void)cudaGetLastError();
  if (cudaSetDevice(req.device) != cudaSuccess) return fail_early("cudaSetDevice failed");
  struct DevRestore {
    int prev; bool valid; int cur;
    ~DevRestore() { if (valid && prev != cur) (void)cudaSetDevice(prev); }
  } dev_guard{prev_dev, had_dev, req.device};

  VisionGpuState& S = vision_gpu_state_for(req.device);
  std::lock_guard<std::mutex> state_lk(S.mu);
  if (!vis_state_init(S, req.device, err_out)) return false;
  auto fail_msg = [&](const std::string& msg) -> bool {
    if (err_out) *err_out = msg;
    if (S.feeder.copy_stream) (void)cudaStreamSynchronize(S.feeder.copy_stream);
    if (S.st) (void)cudaStreamSynchronize(S.st);
    (void)cudaGetLastError();
    return false;
  };

  const int H = req.hidden;
  const int FF = req.inter;
  const int NL = req.n_layer;
  const int NH = req.n_head;
  const int DH = req.d_head;
  const int n_patch = req.n_patches;
  const int n_merged = req.n_merged;
  const size_t N = static_cast<size_t>(n_patch);
  const size_t NM = static_cast<size_t>(n_merged);
  const size_t MD = static_cast<size_t>(req.merge_dim);
  const size_t OD = static_cast<size_t>(req.out_dim);
  const size_t PD = static_cast<size_t>(req.patch_dim);
  const bool has_w1 = !vis_raw_same(req.raw_patch_w1, req.raw_patch_w0);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(DH));
  const size_t rope_w = static_cast<size_t>(std::max(1, DH / 2));

  int cap_p = req.ws_max_patches > 0 ? req.ws_max_patches : req.n_patches;
  int cap_m = req.ws_max_merged > 0 ? req.ws_max_merged : req.n_merged;
  if (cap_p < req.n_patches) cap_p = req.n_patches;
  if (cap_m < req.n_merged) cap_m = req.n_merged;
  cap_m = std::max(cap_m, (cap_p + 3) / 4);
  cap_p = std::max(cap_p, 4 * cap_m);
  if (!vis_ws_ensure(S, req, cap_p, cap_m, err_out)) return false;

  const VisLayerLayout layer_L = vis_make_layer_layout(H, FF);
  const VisLinearSlotLayout mm0_L = vis_make_linear_layout(MD, MD);
  const VisLinearSlotLayout mm2_L = vis_make_linear_layout(OD, MD);
  const VisResidentLayout res_L = vis_make_resident_layout(H, NL, PD, MD, OD, has_w1, layer_L);
  const size_t patch_raw_one = vis_up256(static_cast<size_t>(H) * PD * 4);
  const size_t patch_f16_one = vis_up256(static_cast<size_t>(H) * PD * 2);
  const size_t slot_bytes = std::max({layer_L.total, mm0_L.total, mm2_L.total,
                                      patch_raw_one * (has_w1 ? size_t(2) : size_t(1)),
                                      patch_f16_one * (has_w1 ? size_t(2) : size_t(1))});

  // Choose resident vs streaming mode. Free stale allocations first so the free-VRAM
  // check and the resident allocation see all reclaimable memory.
  int mode = req.weights_mode;
  if (mode < 0 || mode > 2) mode = 0;
  const bool res_match = vis_resident_matches(S, req, has_w1);
  bool want_resident = (mode == 2) || (mode == 0 && res_match);
  auto free_slots = [&]() {
    if (!S.w_slot[0] && !S.w_slot[1]) return;
    (void)cudaStreamSynchronize(S.st);
    if (S.feeder.copy_stream) (void)cudaStreamSynchronize(S.feeder.copy_stream);
    if (S.w_slot[0]) (void)cudaFree(S.w_slot[0]);
    if (S.w_slot[1]) (void)cudaFree(S.w_slot[1]);
    S.w_slot[0] = S.w_slot[1] = nullptr;
    S.w_slot_bytes = 0;
  };
  auto free_resident = [&]() {
    if (!S.w_res) return;
    (void)cudaStreamSynchronize(S.st);
    if (S.feeder.copy_stream) (void)cudaStreamSynchronize(S.feeder.copy_stream);
    (void)cudaFree(S.w_res);
    S.w_res = nullptr;
    S.w_res_bytes = 0;
    S.resident_ready = false;
  };
  if (want_resident) {
    free_slots();
    if (!res_match && S.w_res) free_resident();
  } else {
    free_resident();
    if (mode == 0) {
      free_slots();
      size_t fb = 0, tb = 0;
      if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb >= res_L.total + (32ull << 20)) {
        want_resident = true;
      }
    }
  }
  if (want_resident && !res_match) {
    if (!vis_prepare_resident(S, req, res_L, has_w1, err_out)) {
      if (mode == 2) return false;
      want_resident = false;
      if (err_out) err_out->clear();
      (void)cudaGetLastError();
    }
  }
  if (!want_resident && !vis_slots_ensure(S, slot_bytes, err_out)) return false;

  const int mode_tag = want_resident ? 2 : 1;
  if (!S.logged_once || S.last_mode != mode_tag) {
    std::fprintf(stderr, "[vision-cuda] qwen4 raw mode=%s workspace=%.1f MiB resident=%.1f MiB slots=%.1f MiB\n",
                 want_resident ? "resident" : "stream",
                 static_cast<double>(S.ws_bytes) / 1048576.0,
                 static_cast<double>(S.w_res_bytes) / 1048576.0,
                 (2.0 * static_cast<double>(S.w_slot_bytes)) / 1048576.0);
    S.last_mode = mode_tag;
    S.logged_once = true;
  }

  auto send_raw = [&](void* dst, const VisionRawTensor& t) -> bool {
    if (!t.data) return fail_msg("vision raw: missing tensor data");
    const size_t bytes = (t.type == 0) ? static_cast<size_t>(t.n) * 4ull
                                       : ((t.type == 1 || t.type == 30) ? static_cast<size_t>(t.n) * 2ull : 0ull);
    if (bytes == 0) return fail_msg("vision raw: unsupported tensor type");
    return S.feeder.send(dst, t.data, bytes, err_out);
  };
  auto send_host = [&](void* dst, const void* src, size_t bytes) -> bool {
    if (!src || bytes == 0) return true;
    return S.feeder.send(dst, src, bytes, err_out);
  };
  auto convert_linear = [&](uint8_t* base, size_t off, const VisionRawTensor& t) -> bool {
    if (t.type == 1) return true;
    if (t.type != 30) return fail_msg("vision raw: linear weight must be BF16 or F16");
    const size_t n = static_cast<size_t>(t.n);
    const unsigned grid = static_cast<unsigned>(std::min<size_t>((n + 255u) / 256u, 4096u));
    if (grid) vis_bf16_to_f16_inplace_kernel<<<grid, 256, 0, S.st>>>(reinterpret_cast<unsigned short*>(base + off), n);
    return true;
  };
  auto copy_layer_to_slot = [&](int l, uint8_t* dst) -> bool {
    const auto& L = layer_L;
    const auto& rl = req.raw_layers[l];
    return send_raw(dst + L.ln1_w, rl.ln1_w) && send_raw(dst + L.ln1_b, rl.ln1_b) &&
           send_raw(dst + L.qkv_b, rl.qkv_b) && send_raw(dst + L.out_b, rl.out_b) &&
           send_raw(dst + L.ln2_w, rl.ln2_w) && send_raw(dst + L.ln2_b, rl.ln2_b) &&
           send_raw(dst + L.up_b, rl.up_b) && send_raw(dst + L.dn_b, rl.dn_b) &&
           send_raw(dst + L.qkv_w, rl.qkv_w) && send_raw(dst + L.out_w, rl.out_w) &&
           send_raw(dst + L.up_w, rl.up_w) && send_raw(dst + L.dn_w, rl.dn_w);
  };
  auto issue_layer_copy = [&](int l) -> bool {
    const int k = l & 1;
    if (l >= 2) {
      cudaError_t e = cudaStreamWaitEvent(S.feeder.copy_stream, S.slot_done[k], 0);
      if (e != cudaSuccess) return fail_msg(std::string("vision raw: wait slot_done failed: ") + cudaGetErrorString(e));
    }
    if (!copy_layer_to_slot(l, S.w_slot[k])) return false;
    cudaError_t e = cudaEventRecord(S.slot_ready[k], S.feeder.copy_stream);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: record slot_ready failed: ") + cudaGetErrorString(e));
    return true;
  };

  // ---- Prep: upload activations (+ stream patch weights) on the copy stream ----
  if (!send_host(S.ws_wide, req.patches, N * PD * sizeof(float))) return false;
  if (req.pos_emb && !send_host(S.ws_aux, req.pos_emb, N * static_cast<size_t>(H) * sizeof(float))) return false;
  // (pos_emb is always present on Qwen4VL; kernel receives nullptr if absent.)
  if (!send_host(S.ws_cos, req.rope_cos, N * rope_w * sizeof(float))) return false;
  if (!send_host(S.ws_sin, req.rope_sin, N * rope_w * sizeof(float))) return false;
  if (req.raw_patch_b.data && !send_raw(S.ws_b, req.raw_patch_b)) return false;
  if (req.raw_post_ln_w.data && req.raw_post_ln_b.data) {
    if (!send_raw(S.ws_ln_w, req.raw_post_ln_w) || !send_raw(S.ws_ln_b, req.raw_post_ln_b)) return false;
  }
  if (!want_resident) {
    if (!send_raw(S.w_slot[0], req.raw_patch_w0)) return false;
    if (has_w1 && !send_raw(S.w_slot[0] + patch_raw_one, req.raw_patch_w1)) return false;
  }
  cudaError_t e = cudaEventRecord(S.ev_prep_ready, S.feeder.copy_stream);
  if (e != cudaSuccess) return fail_msg(std::string("vision raw: prep event failed: ") + cudaGetErrorString(e));
  e = cudaStreamWaitEvent(S.st, S.ev_prep_ready, 0);
  if (e != cudaSuccess) return fail_msg(std::string("vision raw: prep wait failed: ") + cudaGetErrorString(e));

  auto& api = vis_cublas();

  // ---- Patch embedding: W0 and (optional) W1 as separate FP16 GEMMs, added in FP32 ----
  {
    const size_t n_el = N * PD;
    const unsigned grid = static_cast<unsigned>((n_el + 255u) / 256u);
    vis_f32_to_f16_kernel<<<grid, 256, 0, S.st>>>(S.ws_wide, S.ws_in, n_el);
    if (!want_resident) {
      const size_t n_pw = static_cast<size_t>(H) * PD;
      const unsigned pgrid = static_cast<unsigned>((n_pw + 255u) / 256u);
      vis_f32_to_f16_kernel<<<pgrid, 256, 0, S.st>>>(
          reinterpret_cast<const float*>(S.w_slot[0]),
          reinterpret_cast<__half*>(S.w_slot[1]), n_pw);
      if (has_w1) {
        vis_f32_to_f16_kernel<<<pgrid, 256, 0, S.st>>>(
            reinterpret_cast<const float*>(S.w_slot[0] + patch_raw_one),
            reinterpret_cast<__half*>(S.w_slot[1] + patch_f16_one), n_pw);
      }
    }
    const __half* pw0 = want_resident ? reinterpret_cast<const __half*>(S.w_res + res_L.patch_w0)
                                      : reinterpret_cast<const __half*>(S.w_slot[1]);
    const __half* pw1 = want_resident ? reinterpret_cast<const __half*>(S.w_res + res_L.patch_w1)
                                      : reinterpret_cast<const __half*>(S.w_slot[1] + patch_f16_one);
    launch_gemm(api, S.cublas, S.st, S.ws_in, pw0, S.ws_x, n_patch, H, req.patch_dim);
    if (has_w1) launch_gemm(api, S.cublas, S.st, S.ws_in, pw1, S.ws_wide, n_patch, H, req.patch_dim);
    vis_add_bias_pos2_kernel<<<dim3(static_cast<unsigned>(n_patch), static_cast<unsigned>((H + 255) / 256)), 256, 0, S.st>>>(
        S.ws_x, has_w1 ? S.ws_wide : nullptr,
        req.raw_patch_b.data ? S.ws_b : nullptr,
        req.pos_emb ? S.ws_aux : nullptr, n_patch, H);
  }
  if (!want_resident) {
    e = cudaEventRecord(S.ev_patch_done, S.st);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: patch event failed: ") + cudaGetErrorString(e));
    e = cudaStreamWaitEvent(S.feeder.copy_stream, S.ev_patch_done, 0);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: patch wait failed: ") + cudaGetErrorString(e));
    if (!issue_layer_copy(0)) return false;
  }

  // ---- 27 ViT layers ----
  const unsigned attn_smem = static_cast<unsigned>(2 * 16 * DH * sizeof(float));
  for (int l = 0; l < NL; ++l) {
    const uint8_t* wbase = nullptr;
    if (want_resident) {
      wbase = S.w_res + res_L.layers_base + static_cast<size_t>(l) * layer_L.total;
    } else {
      const int k = l & 1;
      e = cudaStreamWaitEvent(S.st, S.slot_ready[k], 0);
      if (e != cudaSuccess) return fail_msg(std::string("vision raw: wait slot_ready failed: ") + cudaGetErrorString(e));
      wbase = S.w_slot[k];
      const auto& rl = req.raw_layers[l];
      if (!convert_linear(S.w_slot[k], layer_L.qkv_w, rl.qkv_w) ||
          !convert_linear(S.w_slot[k], layer_L.out_w, rl.out_w) ||
          !convert_linear(S.w_slot[k], layer_L.up_w, rl.up_w) ||
          !convert_linear(S.w_slot[k], layer_L.dn_w, rl.dn_w)) return false;
    }
    auto fptr = [&](size_t off) -> const float* { return reinterpret_cast<const float*>(wbase + off); };
    auto hptr = [&](size_t off) -> const __half* { return reinterpret_cast<const __half*>(wbase + off); };
    const auto& L = layer_L;

    vis_layernorm_kernel<<<n_patch, 256, 0, S.st>>>(
        S.ws_x, fptr(L.ln1_w), fptr(L.ln1_b), n_patch, H, req.ln_eps, S.ws_in, nullptr);

    launch_gemm(api, S.cublas, S.st, S.ws_in, hptr(L.qkv_w), S.ws_wide, n_patch, 3 * H, H);
    {
      const int rope_thr = std::min(256, ((DH + 31) / 32) * 32);
      vis_qkv_bias_rope_kernel<<<dim3(static_cast<unsigned>(n_patch), static_cast<unsigned>(NH)), rope_thr, 0, S.st>>>(
          S.ws_wide, fptr(L.qkv_b), S.ws_cos, S.ws_sin, n_patch, H, NH, DH, /*interleaved_pairs=*/false);
    }
    vis_flash_attn_kernel<16><<<dim3(static_cast<unsigned>((n_patch + 3) / 4), static_cast<unsigned>(NH)), 128, attn_smem, S.st>>>(
        S.ws_wide, S.ws_aux, n_patch, H, NH, DH, attn_scale);
    {
      const size_t n_el = N * static_cast<size_t>(H);
      const unsigned grid = static_cast<unsigned>((n_el + 255u) / 256u);
      vis_f32_to_f16_kernel<<<grid, 256, 0, S.st>>>(S.ws_aux, S.ws_in, n_el);
    }

    launch_gemm(api, S.cublas, S.st, S.ws_in, hptr(L.out_w), S.ws_aux, n_patch, H, H);
    vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(n_patch), static_cast<unsigned>((H + 255) / 256)), 256, 0, S.st>>>(
        S.ws_x, S.ws_aux, fptr(L.out_b), n_patch, H);

    vis_layernorm_kernel<<<n_patch, 256, 0, S.st>>>(
        S.ws_x, fptr(L.ln2_w), fptr(L.ln2_b), n_patch, H, req.ln_eps, S.ws_in, nullptr);

    launch_gemm(api, S.cublas, S.st, S.ws_in, hptr(L.up_w), S.ws_wide, n_patch, FF, H);
    vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(n_patch), static_cast<unsigned>((FF + 255) / 256)), 256, 0, S.st>>>(
        S.ws_wide, fptr(L.up_b), S.ws_in, n_patch, FF, req.ffn_gelu_tanh);

    launch_gemm(api, S.cublas, S.st, S.ws_in, hptr(L.dn_w), S.ws_aux, n_patch, H, FF);
    vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(n_patch), static_cast<unsigned>((H + 255) / 256)), 256, 0, S.st>>>(
        S.ws_x, S.ws_aux, fptr(L.dn_b), n_patch, H);

    if (!want_resident) {
      const int k = l & 1;
      e = cudaEventRecord(S.slot_done[k], S.st);
      if (e != cudaSuccess) return fail_msg(std::string("vision raw: record slot_done failed: ") + cudaGetErrorString(e));
      if (l + 1 < NL && !issue_layer_copy(l + 1)) return false;
    }
  }

  // ---- Post LayerNorm ----
  if (req.raw_post_ln_w.data && req.raw_post_ln_b.data) {
    vis_layernorm_kernel<<<n_patch, 256, 0, S.st>>>(
        S.ws_x, S.ws_ln_w, S.ws_ln_b, n_patch, H, req.ln_eps, S.ws_in, nullptr);
  } else {
    const size_t n_el = N * static_cast<size_t>(H);
    const unsigned grid = static_cast<unsigned>((n_el + 255u) / 256u);
    vis_f32_to_f16_kernel<<<grid, 256, 0, S.st>>>(S.ws_x, S.ws_in, n_el);
  }

  // ---- Patch Merger MLP ----
  const __half* mm0_w = nullptr;
  const float* mm0_b = nullptr;
  const __half* mm2_w = nullptr;
  const float* mm2_b = nullptr;
  if (want_resident) {
    mm0_w = reinterpret_cast<const __half*>(S.w_res + res_L.mm0_w);
    mm0_b = reinterpret_cast<const float*>(S.w_res + res_L.mm0_b);
    mm2_w = reinterpret_cast<const __half*>(S.w_res + res_L.mm2_w);
    mm2_b = reinterpret_cast<const float*>(S.w_res + res_L.mm2_b);
  } else {
    // slot 0 was last used by layer NL-1 (if even) or NL-2; slot_done[0] is always recorded for NL>=1.
    e = cudaStreamWaitEvent(S.feeder.copy_stream, S.slot_done[0], 0);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: merger slot0 wait failed: ") + cudaGetErrorString(e));
    if (!send_raw(S.w_slot[0] + mm0_L.w, req.raw_mm0_w) || !send_raw(S.w_slot[0] + mm0_L.b, req.raw_mm0_b)) return false;
    e = cudaEventRecord(S.slot_ready[0], S.feeder.copy_stream);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: merger slot0 record failed: ") + cudaGetErrorString(e));
    e = cudaStreamWaitEvent(S.st, S.slot_ready[0], 0);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: merger slot0 wait failed: ") + cudaGetErrorString(e));
    if (!convert_linear(S.w_slot[0], mm0_L.w, req.raw_mm0_w)) return false;
    mm0_w = reinterpret_cast<const __half*>(S.w_slot[0] + mm0_L.w);
    mm0_b = reinterpret_cast<const float*>(S.w_slot[0] + mm0_L.b);
  }
  launch_gemm(api, S.cublas, S.st, S.ws_in, mm0_w, S.ws_wide, n_merged, req.merge_dim, req.merge_dim);
  vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(n_merged), static_cast<unsigned>((req.merge_dim + 255) / 256)), 256, 0, S.st>>>(
      S.ws_wide, mm0_b, S.ws_in, n_merged, req.merge_dim, req.merger_gelu_tanh);

  if (!want_resident) {
    if (NL > 1) {
      e = cudaStreamWaitEvent(S.feeder.copy_stream, S.slot_done[1], 0);
      if (e != cudaSuccess) return fail_msg(std::string("vision raw: merger slot1 wait failed: ") + cudaGetErrorString(e));
    }
    if (!send_raw(S.w_slot[1] + mm2_L.w, req.raw_mm2_w) || !send_raw(S.w_slot[1] + mm2_L.b, req.raw_mm2_b)) return false;
    e = cudaEventRecord(S.slot_ready[1], S.feeder.copy_stream);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: merger slot1 record failed: ") + cudaGetErrorString(e));
    e = cudaStreamWaitEvent(S.st, S.slot_ready[1], 0);
    if (e != cudaSuccess) return fail_msg(std::string("vision raw: merger slot1 wait failed: ") + cudaGetErrorString(e));
    if (!convert_linear(S.w_slot[1], mm2_L.w, req.raw_mm2_w)) return false;
    mm2_w = reinterpret_cast<const __half*>(S.w_slot[1] + mm2_L.w);
    mm2_b = reinterpret_cast<const float*>(S.w_slot[1] + mm2_L.b);
  }
  launch_gemm(api, S.cublas, S.st, S.ws_in, mm2_w, S.ws_aux, n_merged, req.out_dim, req.merge_dim);
  vis_add_bias_kernel<<<dim3(static_cast<unsigned>(n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, S.st>>>(
      S.ws_aux, mm2_b, n_merged, req.out_dim);

  const cudaError_t launch_err = cudaGetLastError();
  if (launch_err != cudaSuccess) return fail_msg(std::string("vision raw CUDA kernel launch failed: ") + cudaGetErrorString(launch_err));
  if (cudaMemcpyAsync(req.out_embeds, S.ws_aux, NM * OD * sizeof(float), cudaMemcpyDeviceToHost, S.st) != cudaSuccess ||
      cudaStreamSynchronize(S.st) != cudaSuccess) {
    return fail_msg("vision raw CUDA sync/D2H failed");
  }
  if (const char* te = std::getenv("VX_VISION_TIMING"); te && *te && std::strcmp(te, "0") != 0) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    std::fprintf(stderr, "[vision-cuda] %s encode %d patches / %d tokens: %.2f ms\n",
                 want_resident ? "resident" : "stream", n_patch, n_merged, ms);
  }
  return true;
}

bool vision_cuda_forward_impl(const VisionCudaRequest& req, std::string* err_out) {
  if (req.raw_weights && req.vision_arch == VisionArch::Qwen4VL) {
    return vis_raw_forward_qwen4(req, err_out);
  }
  auto fail_msg = [&](const std::string& msg) -> bool {
    if (err_out) *err_out = msg;
    (void)cudaGetLastError();
    return false;
  };
  if (req.d_head > 128) return fail_msg("d_head > 128 not supported by CUDA FlashAttention kernel");

  int prev_dev = -1;
  const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!had_dev) (void)cudaGetLastError();
  if (cudaSetDevice(req.device) != cudaSuccess) return fail_msg("cudaSetDevice failed");
  struct DevRestore {
    int prev;
    bool valid;
    int cur;
    ~DevRestore() { if (valid && prev != cur) (void)cudaSetDevice(prev); }
  } dev_guard{prev_dev, had_dev, req.device};

  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
    return fail_msg("cudaStreamCreateWithFlags failed");
  }
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() { if (s) cudaStreamDestroy(s); }
  } sg{st};

  auto& api = vis_cublas();
  VisCublas::Handle cublas_h = nullptr;
  if (api.load()) {
    if (api.create_fn(&cublas_h) == 0) {
      api.set_stream_fn(cublas_h, st);
      if (api.set_math_fn) api.set_math_fn(cublas_h, VisCublas::MATH_TC);
    } else {
      cublas_h = nullptr;
    }
  }
  struct CublasGuard {
    VisCublas& a;
    VisCublas::Handle h;
    ~CublasGuard() { if (h && a.destroy_fn) a.destroy_fn(h); }
  } cg{api, cublas_h};

  const size_t N = static_cast<size_t>(req.n_patches);
  const size_t NM = static_cast<size_t>(req.n_merged);
  const size_t H = static_cast<size_t>(req.hidden);
  const size_t FF = static_cast<size_t>(req.inter);
  const size_t MD = static_cast<size_t>(req.merge_dim);
  const size_t OD = static_cast<size_t>(req.out_dim);
  const size_t PD = static_cast<size_t>(req.patch_dim);
  const bool is_g4 = (req.vision_arch == VisionArch::Gemma4);
  const bool is_m5 = (req.vision_arch == VisionArch::Mistral5);
  const size_t rope_w = is_g4 ? static_cast<size_t>(req.d_head) : static_cast<size_t>(req.d_head / 2);

  // Compact aliased scratch workspace (reused across QKV / FFN / Merger; freed immediately after encode -> 0 B persistent VRAM).
  const size_t max_wide_f32 = is_m5
                                  ? std::max({N * 3u * H, N * 2u * FF, NM * OD, NM * H, N * PD})
                                  : (is_g4
                                         ? std::max({N * 3u * H, N * 2u * FF, NM * OD, N * PD})
                                         : std::max({N * 3u * H, N * FF, NM * MD, NM * OD, N * PD}));
  const size_t max_in_f16 = is_m5
                                ? std::max({N * H, N * FF, N * PD, NM * MD, NM * OD})
                                : (is_g4
                                       ? std::max({N * H, N * FF, N * PD, NM * H})
                                       : std::max({N * H, N * FF, N * PD, NM * MD}));
  const size_t max_w_f16 = is_m5
                               ? std::max({3u * H * H, 2u * FF * H, H * MD, OD * H, OD * OD, H * PD})
                               : (is_g4
                                      ? std::max({3u * H * H, 2u * FF * H, OD * H, H * PD})
                                      : std::max({3u * H * H, FF * H, MD * MD, OD * MD, H * PD}));
  const size_t max_b_f32 = is_m5
                               ? std::max({3u * H, 2u * FF, OD, H})
                               : (is_g4
                                      ? std::max<size_t>({H, static_cast<size_t>(req.d_head), OD})
                                      : std::max({3u * H, FF, MD, OD}));
  const size_t max_w_q_bytes = (is_m5 && req.weight_quant == VisionWeightQuant::Int8Row)
                                   ? max_w_f16
                                   : ((is_m5 && req.weight_quant == VisionWeightQuant::Q4_0)
                                          ? ((max_w_f16 + 31u) / 32u) * 18u
                                          : 0u);
  const size_t max_w_s_elems = (is_m5 && req.weight_quant == VisionWeightQuant::Int8Row)
                                   ? std::max({3u * H, 2u * FF, OD, H})
                                   : 0u;

  DevBuf d_x, d_aux, d_wide_f32, d_in_f16, d_w_f16, d_w_q, d_w_s, d_b_f32, d_ln_w, d_ln_b, d_cos, d_sin;
  const size_t x_aux_elems = std::max(N * H, NM * OD);
  const struct { DevBuf& buf; const char* name; size_t bytes; } scratch[] = {
      {d_x, "d_x", x_aux_elems * sizeof(float)},
      {d_aux, "d_aux", x_aux_elems * sizeof(float)},
      {d_wide_f32, "d_wide_f32", max_wide_f32 * sizeof(float)},
      {d_in_f16, "d_in_f16", max_in_f16 * sizeof(__half)},
      {d_w_f16, "d_w_f16", max_w_f16 * sizeof(__half)},
      {d_w_q, "d_w_q", max_w_q_bytes},
      {d_w_s, "d_w_s", max_w_s_elems * sizeof(float)},
      {d_b_f32, "d_b_f32", max_b_f32 * sizeof(float)},
      {d_ln_w, "d_ln_w", H * sizeof(float)},
      {d_ln_b, "d_ln_b", H * sizeof(float)},
      {d_cos, "d_cos", N * rope_w * sizeof(float)},
      {d_sin, "d_sin", N * rope_w * sizeof(float)},
  };
  size_t scratch_total = 0;
  for (const auto& a : scratch) scratch_total += a.bytes;
  for (const auto& a : scratch) {
    if (a.buf.alloc(a.bytes)) continue;
    size_t free_b = 0, total_b = 0;
    const bool have_free = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    return fail_msg("insufficient free VRAM for vision scratch workspace (buffer " + std::string(a.name) + " needs " +
                    std::to_string(a.bytes) + " bytes of " + std::to_string(scratch_total) + " total, cudaMemGetInfo free " +
                    (have_free ? std::to_string(free_b) + " bytes" : std::string("unknown")) + ")");
  }

  auto h2d = [&](void* dst, const void* src, size_t bytes) -> bool {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st) == cudaSuccess;
  };

  auto load_w_to_f16 = [&](VisionWeightQuant wq, const uint16_t* w_f16, const uint8_t* w_q, const float* w_s,
                           int M, int K, const char* tag) -> bool {
    const size_t n_el = static_cast<size_t>(M) * static_cast<size_t>(K);
    if (wq == VisionWeightQuant::FP16) {
      if (!w_f16 || !h2d(d_w_f16.ptr, w_f16, n_el * sizeof(uint16_t))) {
        return fail_msg(std::string("cudaMemcpyAsync FP16 weight failed: ") + tag);
      }
      return true;
    }
    if (wq == VisionWeightQuant::Int8Row) {
      if (!w_q || !w_s || !h2d(d_w_q.ptr, w_q, n_el) || !h2d(d_w_s.ptr, w_s, static_cast<size_t>(M) * sizeof(float))) {
        return fail_msg(std::string("cudaMemcpyAsync Int8Row weight failed: ") + tag);
      }
      vis_dequant_int8row_to_f16_kernel<<<static_cast<unsigned>((n_el + 255u) / 256u), 256, 0, st>>>(
          d_w_q.as<uint8_t>(), d_w_s.as<float>(), d_w_f16.as<__half>(), M, K);
      return true;
    }
    if (wq == VisionWeightQuant::Q4_0) {
      const size_t n_blks = n_el / 32u;
      if (!w_q || (n_el & 31u) != 0 || !h2d(d_w_q.ptr, w_q, n_blks * 18u)) {
        return fail_msg(std::string("cudaMemcpyAsync Q4_0 weight failed: ") + tag);
      }
      vis_dequant_q4_0_to_f16_kernel<<<static_cast<unsigned>((n_blks + 255u) / 256u), 256, 0, st>>>(
          d_w_q.as<uint8_t>(), d_w_f16.as<__half>(), n_blks);
      return true;
    }
    return fail_msg("unsupported VisionWeightQuant");
  };

  // Upload RoPE tables once
  if (!h2d(d_cos.ptr, req.rope_cos, N * rope_w * sizeof(float)) ||
      !h2d(d_sin.ptr, req.rope_sin, N * rope_w * sizeof(float))) {
    return fail_msg("cudaMemcpyAsync RoPE failed");
  }

  // 1) Patch embedding: patches[N, PD] (FP32->FP16) @ patch_w[H, PD]^T (+ opt patch_b + opt pos_emb) -> d_x[N, H]
  if (!h2d(d_wide_f32.ptr, req.patches, N * PD * sizeof(float)) ||
      !h2d(d_w_f16.ptr, req.patch_w, H * PD * sizeof(uint16_t)) ||
      (req.patch_b && !h2d(d_b_f32.ptr, req.patch_b, H * sizeof(float))) ||
      (req.pos_emb && !h2d(d_aux.ptr, req.pos_emb, N * H * sizeof(float)))) {
    return fail_msg("cudaMemcpyAsync patch_embed failed");
  }
  {
    const size_t n_el = N * PD;
    vis_f32_to_f16_kernel<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, st>>>(
        d_wide_f32.as<float>(), d_in_f16.as<__half>(), n_el);
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_x.as<float>(),
                req.n_patches, req.hidden, req.patch_dim);
    if (req.pos_emb) {
      dim3 grd(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256));
      vis_add_bias_pos_kernel<<<grd, 256, 0, st>>>(
          d_x.as<float>(), req.patch_b ? d_b_f32.as<float>() : nullptr, d_aux.as<float>(), req.n_patches, req.hidden);
    } else if (req.patch_b) {
      dim3 grd(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256));
      vis_add_bias_kernel<<<grd, 256, 0, st>>>(d_x.as<float>(), d_b_f32.as<float>(), req.n_patches, req.hidden);
    }
  }

  constexpr int kTileK = 16;
  const size_t attn_smem = static_cast<size_t>(2 * kTileK * req.d_head) * sizeof(float);

  if (is_m5) {
    // 2) Mistral 5 / NemoChonk 30L Pixtral ViT:
    //    ln_pre (RMSNorm) -> 30x [RMSNorm + QKV + 2D Pixtral RoPE + BiDir Attn(1/sqrt(DH)) + Wo + RMSNorm + SwiGLU(w1,w3,w2)]
    //    -> pre_mm_projector_norm (RMSNorm) -> Mistral3PatchMerger (F.unfold + merging_layer)
    //    -> vision_language_adapter (w_in -> GELU -> w_out).
    if (req.pre_ln_w) {
      if (!h2d(d_ln_w.ptr, req.pre_ln_w, H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 ln_pre failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, nullptr, d_aux.as<float>());
      std::swap(d_x.ptr, d_aux.ptr);
    }
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(req.d_head));
    const int rope_thr = std::min(256, ((req.d_head + 31) / 32) * 32);

    for (int l = 0; l < req.n_layer; ++l) {
      const auto& lw = req.layers[l];
      const VisionWeightQuant lwq = lw.weight_quant;
      if (!h2d(d_ln_w.ptr, lw.ln1_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 attn_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!load_w_to_f16(lwq, lw.qkv_w.empty() ? nullptr : lw.qkv_w.data(),
                         lw.qkv_q.empty() ? nullptr : lw.qkv_q.data(),
                         lw.qkv_s.empty() ? nullptr : lw.qkv_s.data(),
                         3 * req.hidden, req.hidden, "m5 qkv")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 3 * req.hidden, req.hidden);
      vis_qkv_bias_rope_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>(req.n_head)), rope_thr, 0, st>>>(
          d_wide_f32.as<float>(), nullptr, d_cos.as<float>(), d_sin.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, /*interleaved_pairs=*/true);

      vis_flash_attn_kernel<kTileK><<<dim3(static_cast<unsigned>((req.n_patches + 3) / 4), static_cast<unsigned>(req.n_head)), 128, attn_smem, st>>>(
          d_wide_f32.as<float>(), d_aux.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, attn_scale);
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((N * H + 255) / 256), 256, 0, st>>>(
          d_aux.as<float>(), d_in_f16.as<__half>(), N * H);

      if (!load_w_to_f16(lwq, lw.out_w.empty() ? nullptr : lw.out_w.data(),
                         lw.out_q.empty() ? nullptr : lw.out_q.data(),
                         lw.out_s.empty() ? nullptr : lw.out_s.data(),
                         req.hidden, req.hidden, "m5 wo")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.hidden);
      vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), nullptr, req.n_patches, req.hidden);

      if (!h2d(d_ln_w.ptr, lw.ln2_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 ffn_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!load_w_to_f16(lwq, lw.up_w.empty() ? nullptr : lw.up_w.data(),
                         lw.up_q.empty() ? nullptr : lw.up_q.data(),
                         lw.up_s.empty() ? nullptr : lw.up_s.data(),
                         2 * req.inter, req.hidden, "m5 w1_w3")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 2 * req.inter, req.hidden);
      vis_swiglu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.inter + 255) / 256)), 256, 0, st>>>(
          d_wide_f32.as<float>(), d_in_f16.as<__half>(), req.n_patches, req.inter);

      if (!load_w_to_f16(lwq, lw.dn_w.empty() ? nullptr : lw.dn_w.data(),
                         lw.dn_q.empty() ? nullptr : lw.dn_q.data(),
                         lw.dn_s.empty() ? nullptr : lw.dn_s.data(),
                         req.hidden, req.inter, "m5 w2")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.inter);
      vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), nullptr, req.n_patches, req.hidden);
    }

    // 3) pre_mm_projector_norm (RMSNorm)
    if (req.post_ln_w) {
      if (!h2d(d_ln_w.ptr, req.post_ln_w, H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 pre_mm_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, nullptr, d_aux.as<float>());
      std::swap(d_x.ptr, d_aux.ptr);
    }

    // 4) Mistral3PatchMerger: F.unfold [NM, H*s*s] -> merging_layer [H, H*s*s] -> [NM, H]
    if (req.pool_k > 1 && (req.mm_merger_w || req.mm_merger_q)) {
      vis_pixtral_unfold_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
          d_x.as<float>(), d_in_f16.as<__half>(), req.grid_h, req.grid_w, req.pool_k, req.hidden);
      if (!load_w_to_f16(req.weight_quant, req.mm_merger_w, req.mm_merger_q, req.mm_merger_s,
                         req.hidden, req.merge_dim, "m5 patch_merger")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_merged, req.hidden, req.merge_dim);
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((NM * H + 255u) / 256u), 256, 0, st>>>(
          d_wide_f32.as<float>(), d_in_f16.as<__half>(), NM * H);
    } else {
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((N * H + 255u) / 256u), 256, 0, st>>>(
          d_x.as<float>(), d_in_f16.as<__half>(), N * H);
    }

    // 5) vision_language_adapter: w_in [OD, H] -> GELU(tanh or erf) -> w_out [OD, OD] -> out_embeds [NM, OD]
    if (!load_w_to_f16(req.weight_quant, req.mm0_w, req.mm0_q, req.mm0_s, req.out_dim, req.hidden, "m5 w_in")) {
      return false;
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                req.n_merged, req.out_dim, req.hidden);
    if (req.mm0_b && !h2d(d_b_f32.ptr, req.mm0_b, OD * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 w_in bias failed");
    vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
        d_wide_f32.as<float>(), req.mm0_b ? d_b_f32.as<float>() : nullptr, d_in_f16.as<__half>(),
        req.n_merged, req.out_dim, req.use_gelu_tanh);

    if (!load_w_to_f16(req.weight_quant, req.mm2_w, req.mm2_q, req.mm2_s, req.out_dim, req.out_dim, "m5 w_out")) {
      return false;
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_merged, req.out_dim, req.out_dim);
    if (req.mm2_b) {
      if (!h2d(d_b_f32.ptr, req.mm2_b, OD * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 w_out bias failed");
      vis_add_bias_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
          d_aux.as<float>(), d_b_f32.as<float>(), req.n_merged, req.out_dim);
    }

    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
      return fail_msg(std::string("mistral5 vision CUDA kernel launch failed: ") + cudaGetErrorString(launch_err));
    }
    if (cudaMemcpyAsync(req.out_embeds, d_aux.ptr, NM * OD * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return fail_msg("mistral5 vision CUDA sync/D2H failed");
    }
    return true;
  }

  if (is_g4) {
    // 2) Gemma 4 27L SigLIP Vision layers: RMSNorm + Q/K/V RMSNorm + 2D Axial RoPE + Attn(scale=1.0) + GeGLU + post-norms
    const size_t DH = static_cast<size_t>(req.d_head);
    for (int l = 0; l < req.n_layer; ++l) {
      const auto& lw = req.layers[l];
      if (!h2d(d_ln_w.ptr, lw.ln1_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync g4 input_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!h2d(d_w_f16.ptr, lw.qkv_w.data(), 3u * H * H * sizeof(uint16_t)) ||
          !h2d(d_ln_w.ptr, lw.q_norm_w.data(), DH * sizeof(float)) ||
          !h2d(d_ln_b.ptr, lw.k_norm_w.data(), DH * sizeof(float))) {
        return fail_msg("cudaMemcpyAsync g4 qkv failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 3 * req.hidden, req.hidden);
      vis_g4_qkv_norm_rope_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>(req.n_head)), 128, 0, st>>>(
          d_wide_f32.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(), d_cos.as<float>(), d_sin.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, req.ln_eps);

      // Gemma 4 Vision attention uses scale = 1.0f (Q/K per-head RMSNorm'd)
      vis_flash_attn_kernel<kTileK><<<dim3(static_cast<unsigned>((req.n_patches + 3) / 4), static_cast<unsigned>(req.n_head)), 128, attn_smem, st>>>(
          d_wide_f32.as<float>(), d_aux.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, 1.0f);
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((N * H + 255) / 256), 256, 0, st>>>(
          d_aux.as<float>(), d_in_f16.as<__half>(), N * H);

      if (!h2d(d_w_f16.ptr, lw.out_w.data(), H * H * sizeof(uint16_t)) ||
          !h2d(d_ln_w.ptr, lw.post_attn_norm_w.data(), H * sizeof(float))) {
        return fail_msg("cudaMemcpyAsync g4 attn_out failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.hidden);
      vis_rmsnorm_residual_add_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps);

      // Pre-FFN RMSNorm -> fused gate_up [2*FF, H] -> GeGLU -> down [H, FF] -> post-FFN RMSNorm + residual
      if (!h2d(d_ln_w.ptr, lw.ln2_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync g4 pre_ffn_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!h2d(d_w_f16.ptr, lw.up_w.data(), 2u * FF * H * sizeof(uint16_t))) {
        return fail_msg("cudaMemcpyAsync g4 gate_up failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 2 * req.inter, req.hidden);
      vis_g4_geglu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.inter + 255) / 256)), 256, 0, st>>>(
          d_wide_f32.as<float>(), d_in_f16.as<__half>(), req.n_patches, req.inter);

      if (!h2d(d_w_f16.ptr, lw.dn_w.data(), H * FF * sizeof(uint16_t)) ||
          !h2d(d_ln_w.ptr, lw.post_ffn_norm_w.data(), H * sizeof(float))) {
        return fail_msg("cudaMemcpyAsync g4 ffn_down failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.inter);
      vis_rmsnorm_residual_add_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps);
    }

    // 3) k x k Spatial Avg-Pool * sqrt(H) + optional standardize + weightless RMSNorm -> FP16 -> mm.projection [OD, H]
    const bool has_std = (req.std_bias != nullptr && req.std_scale != nullptr);
    if (has_std && (!h2d(d_ln_w.ptr, req.std_bias, H * sizeof(float)) ||
                    !h2d(d_ln_b.ptr, req.std_scale, H * sizeof(float)))) {
      return fail_msg("cudaMemcpyAsync g4 std_bias/scale failed");
    }
    vis_g4_pool_std_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
        d_x.as<float>(), has_std ? d_ln_w.as<float>() : nullptr, has_std ? d_ln_b.as<float>() : nullptr,
        d_wide_f32.as<float>(), req.grid_h, req.grid_w, req.pool_k, req.hidden);
    vis_rmsnorm_kernel<<<req.n_merged, 256, 0, st>>>(
        d_wide_f32.as<float>(), nullptr, req.n_merged, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

    if (!h2d(d_w_f16.ptr, req.mm2_w, OD * H * sizeof(uint16_t))) {
      return fail_msg("cudaMemcpyAsync g4 projection failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_merged, req.out_dim, req.hidden);
    if (req.mm2_b) {
      if (!h2d(d_b_f32.ptr, req.mm2_b, OD * sizeof(float))) return fail_msg("cudaMemcpyAsync g4 proj bias failed");
      vis_add_bias_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
          d_aux.as<float>(), d_b_f32.as<float>(), req.n_merged, req.out_dim);
    }

    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
      return fail_msg(std::string("gemma4 vision CUDA kernel launch failed: ") + cudaGetErrorString(launch_err));
    }
    if (cudaMemcpyAsync(req.out_embeds, d_aux.ptr, NM * OD * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return fail_msg("gemma4 vision CUDA sync/D2H failed");
    }
    return true;
  }

  // 2) Qwen4VL 27 ViT layers (stream each layer's F16 weights on demand)
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(req.d_head));

  for (int l = 0; l < req.n_layer; ++l) {
    const auto& lw = req.layers[l];

    // LN1 -> d_in_f16[N, H]
    if (!h2d(d_ln_w.ptr, lw.ln1_w.data(), H * sizeof(float)) ||
        !h2d(d_ln_b.ptr, lw.ln1_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ln1 failed");
    }
    vis_layernorm_kernel<<<req.n_patches, 256, 0, st>>>(
        d_x.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(),
        req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

    // QKV GEMM -> d_wide_f32[N, 3H], then bias + 2D Vision RoPE
    if (!h2d(d_w_f16.ptr, lw.qkv_w.data(), 3u * H * H * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.qkv_b.data(), 3u * H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync qkv failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                req.n_patches, 3 * req.hidden, req.hidden);
    {
      const int rope_thr = std::min(256, ((req.d_head + 31) / 32) * 32);
      vis_qkv_bias_rope_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>(req.n_head)), rope_thr, 0, st>>>(
          d_wide_f32.as<float>(), d_b_f32.as<float>(), d_cos.as<float>(), d_sin.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, /*interleaved_pairs=*/false);
    }

    // FlashAttention -> d_aux[N, H], convert to FP16 -> d_in_f16[N, H]
    vis_flash_attn_kernel<kTileK><<<dim3(static_cast<unsigned>((req.n_patches + 3) / 4), static_cast<unsigned>(req.n_head)), 128, attn_smem, st>>>(
        d_wide_f32.as<float>(), d_aux.as<float>(),
        req.n_patches, req.hidden, req.n_head, req.d_head, attn_scale);
    {
      const size_t n_el = N * H;
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, st>>>(
          d_aux.as<float>(), d_in_f16.as<__half>(), n_el);
    }

    // Attention out projection + residual 1 -> d_x[N, H]
    if (!h2d(d_w_f16.ptr, lw.out_w.data(), H * H * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.out_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync attn_out failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_patches, req.hidden, req.hidden);
    vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
        d_x.as<float>(), d_aux.as<float>(), d_b_f32.as<float>(), req.n_patches, req.hidden);

    // LN2 -> d_in_f16[N, H]
    if (!h2d(d_ln_w.ptr, lw.ln2_w.data(), H * sizeof(float)) ||
        !h2d(d_ln_b.ptr, lw.ln2_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ln2 failed");
    }
    vis_layernorm_kernel<<<req.n_patches, 256, 0, st>>>(
        d_x.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(),
        req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

    // FFN up -> d_wide_f32[N, FF] -> bias + GELU -> d_in_f16[N, FF]
    if (!h2d(d_w_f16.ptr, lw.up_w.data(), FF * H * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.up_b.data(), FF * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ffn_up failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                req.n_patches, req.inter, req.hidden);
    vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.inter + 255) / 256)), 256, 0, st>>>(
        d_wide_f32.as<float>(), d_b_f32.as<float>(), d_in_f16.as<__half>(),
        req.n_patches, req.inter, req.use_gelu_tanh);

    // FFN down + residual 2 -> d_x[N, H]
    if (!h2d(d_w_f16.ptr, lw.dn_w.data(), H * FF * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.dn_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ffn_down failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_patches, req.hidden, req.inter);
    vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
        d_x.as<float>(), d_aux.as<float>(), d_b_f32.as<float>(), req.n_patches, req.hidden);
  }

  // 3) Post LayerNorm -> d_in_f16[N, H] (which reinterprets directly as [NM, MD] because patches are in spatial-merge order!)
  if (req.post_ln_w && req.post_ln_b) {
    if (!h2d(d_ln_w.ptr, req.post_ln_w, H * sizeof(float)) ||
        !h2d(d_ln_b.ptr, req.post_ln_b, H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync post_ln failed");
    }
    vis_layernorm_kernel<<<req.n_patches, 256, 0, st>>>(
        d_x.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(),
        req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);
  } else {
    const size_t n_el = N * H;
    vis_f32_to_f16_kernel<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, st>>>(
        d_x.as<float>(), d_in_f16.as<__half>(), n_el);
  }

  // 4) Patch Merger MLP: mm.0[MD, MD] -> bias + GELU(erf) -> mm.2[OD, MD] + bias -> out_embeds[NM, OD]
  if (!h2d(d_w_f16.ptr, req.mm0_w, MD * MD * sizeof(uint16_t)) ||
      !h2d(d_b_f32.ptr, req.mm0_b, MD * sizeof(float))) {
    return fail_msg("cudaMemcpyAsync mm.0 failed");
  }
  launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
              req.n_merged, req.merge_dim, req.merge_dim);
  vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.merge_dim + 255) / 256)), 256, 0, st>>>(
      d_wide_f32.as<float>(), d_b_f32.as<float>(), d_in_f16.as<__half>(),
      req.n_merged, req.merge_dim, /*tanh_approx=*/false);

  if (!h2d(d_w_f16.ptr, req.mm2_w, OD * MD * sizeof(uint16_t)) ||
      !h2d(d_b_f32.ptr, req.mm2_b, OD * sizeof(float))) {
    return fail_msg("cudaMemcpyAsync mm.2 failed");
  }
  launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
              req.n_merged, req.out_dim, req.merge_dim);
  vis_add_bias_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
      d_aux.as<float>(), d_b_f32.as<float>(), req.n_merged, req.out_dim);

  const cudaError_t launch_err = cudaGetLastError();
  if (launch_err != cudaSuccess) {
    return fail_msg(std::string("vision CUDA kernel launch failed: ") + cudaGetErrorString(launch_err));
  }
  if (cudaMemcpyAsync(req.out_embeds, d_aux.ptr, NM * OD * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return fail_msg("vision CUDA sync/D2H failed");
  }
  return true;
}

}  // namespace

void init_cuda_vision_backend() {
  register_cuda_vision_forward(&vision_cuda_forward_impl);
}

bool cuda_vision_has_device() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

}  // namespace vx::vision
