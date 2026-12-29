#pragma once
// Self-contained Volta sm_70 VTQ direct routed-expert decode bridge for dense2 experts.
//
// The QP-packed VTQ arena stores each matrix as pre-swizzled [M=8 x K=128] Quadpair super-tiles, exactly what
// vtq_direct.cuh's direct kernel consumes.  dense2's public API splits gate/up and down into two host calls, so this
// bridge keeps the two-call API while still using the direct HMMA/dp4a kernels for both halves:
//   gate_up : build Groups from cell_ptr, quantize x -> VtqAct128, launch_direct<false> (gate/up entries), then
//             SwiGLU entries -> float hbuf[cell] (ent_dst mapping).
//   down    : rebuild Groups from cell_ptr, quantize hbuf -> VtqAct128 entries, launch_direct<true> with index=ent_dst
//             writing the cell-indexed output rows.
// Scratch is lazily cudaMalloc'ed once per device (fixed capacity: <=1024 cells, H<=2560, ff<=1024) and reused in stream
// order; if a different stream touches the same device scratch, the previous stream is drained first.  Any unsupported
// shape / allocation failure / disabled env returns false so the caller falls back to the existing QP kernels.
#include <cstdlib>
#include <mutex>

#include <cuda_runtime.h>

#include "kern/vtq_direct.cuh"

namespace vx::kern::vtq_dd {

inline constexpr int kMaxCells = 1024;
inline constexpr int kMaxHBlocks = 20;   // H <= 2560
inline constexpr int kMaxFfBlocks = 8;   // ff <= 1024
inline constexpr int kMaxFf = 1024;

struct DirectGroups {
  int32_t n_groups, n_entries;
  unsigned long long grp_ptr[kMaxCells];
  int32_t grp_start[kMaxCells + 1];
  int32_t ent_tok[kMaxCells], ent_dst[kMaxCells];
  int32_t cell_ent[kMaxCells];
};

struct Scratch {
  DirectGroups* G = nullptr;
  vtq_k::VtqAct128* xq = nullptr;
  vtq_k::VtqAct128* hq = nullptr;
  float* gate = nullptr;
  float* up = nullptr;
  cudaStream_t last_stream = nullptr;
  bool failed = false;
};

// ---- Groups prep (block 0 of BeeFast's prep_kernel, groups only; x quantization is a separate kernel below) --------
__global__ void __launch_bounds__(256) vtq_dd_prep_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr,
                                                          int cells, int n_used, DirectGroups* G) {
  constexpr int kPasses = kMaxCells / 256;
  __shared__ uint64_t p[kMaxCells];
  __shared__ int s_start[kMaxCells], s_gi[kMaxCells];
  __shared__ int nb[kMaxCells / 32], nc[kMaxCells / 32];
  const int tid = int(threadIdx.x), lane = tid & 31;
  const int n_rows = hdr->n_rows;
  const int c_lim = cells < kMaxCells ? (cells > 0 ? cells : 0) : kMaxCells;
  for (int t = tid; t < c_lim; t += 256) {
    p[t] = (t / n_used < n_rows) ? cell_ptr[t] : 0ull;  // 0: no cell / padding row / CPU lane
  }
  __syncthreads();
  uint64_t me_p[kPasses];
  int k_p[kPasses], lead_p[kPasses];
  bool head_p[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int t = pass * 256 + tid, w = t >> 5;
    const uint64_t me = (t < c_lim) ? p[t] : 0ull;
    int k = 0, cnt = 0, lead = t;
    if (me) {
#pragma unroll 8
      for (int c = 0; c < c_lim; ++c) {
        const bool eq = (p[c] == me);
        k += (eq && c < t);
        cnt += eq;
        lead = (eq && c < lead) ? c : lead;
      }
    }
    const bool head = (me != 0ull) && (k == 0);
    const unsigned hb = __ballot_sync(0xffffffffu, head);
    int pc = head ? cnt : 0;  // inclusive prefix of group sizes over the warp's leaders
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pc, o);
      if (lane >= o) pc += v;
    }
    if (lane == 31) nb[w] = __popc(hb), nc[w] = pc;
    if (head) s_gi[t] = __popc(hb & ((1u << lane) - 1u)), s_start[t] = pc - cnt;
    me_p[pass] = me;
    k_p[pass] = k;
    lead_p[pass] = lead;
    head_p[pass] = head;
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    if (head_p[pass]) {
      const int t = pass * 256 + tid, w = t >> 5;
      int gi = s_gi[t], st = s_start[t];
      for (int u = 0; u < w; ++u) gi += nb[u], st += nc[u];
      s_gi[t] = gi, s_start[t] = st;
      G->grp_ptr[gi] = me_p[pass];
      G->grp_start[gi] = st;
    }
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int t = pass * 256 + tid;
    if (me_p[pass]) {
      const int e = s_start[lead_p[pass]] + k_p[pass];
      G->ent_tok[e] = t / n_used;
      G->ent_dst[e] = t;
      G->cell_ent[t] = e;
    } else {
      G->cell_ent[t] = -1;
    }
  }
  if (tid == 0) {
    int ng = 0, ne = 0;
    for (int u = 0; u < kMaxCells / 32; ++u) ng += nb[u], ne += nc[u];
    G->n_groups = ng, G->n_entries = ne;
    G->grp_start[ng] = ne;
  }
}

// ---- x -> VtqAct128 (same math as vtq_hc3_quant_x_kernel) ---------------------------------------------------------
__global__ void __launch_bounds__(256) vtq_dd_quant_x_kernel(const exec::WindowHeader* hdr, const float* x, int H,
                                                              int max_rows, vtq_k::VtqAct128* dst) {
  const int n_rows = min(hdr->n_rows, max_rows);
  const int nb = H >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= n_rows * nb) return;
  const int r = idx / nb;
  const int b = idx - r * nb;
  const int lane = threadIdx.x & 31;
  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(r) * H + static_cast<int64_t>(b) * 128 + lane * 4));
  vtq_k::quant_vtq_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
}

// ---- SwiGLU of entry-indexed gate/up -> cell-indexed float hbuf (ent_dst mapping) --------------------------------
__global__ void __launch_bounds__(256) vtq_dd_swiglu_to_hbuf_kernel(const float* __restrict__ gate,
                                                                    const float* __restrict__ up,
                                                                    const int* __restrict__ grp_start,
                                                                    const int* __restrict__ n_groups_ptr,
                                                                    const int* __restrict__ ent_dst,
                                                                    int n_ff, float* __restrict__ hbuf) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int nb = n_ff >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= total_entries * nb) return;
  const int e = idx / nb;
  const int b = idx - e * nb;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const int off = b * 128 + lane * 4;
  const int64_t src = static_cast<int64_t>(e) * n_ff + off;
  const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + src));
  const float4 uv = __ldg(reinterpret_cast<const float4*>(up + src));
  const float4 o = make_float4(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w);
  *reinterpret_cast<float4*>(hbuf + static_cast<int64_t>(cell) * n_ff + off) = o;
}

// ---- cell-indexed float hbuf -> entry-indexed VtqAct128 (same as vtq_hc3_hbuf_entries_kernel) --------------------
__global__ void __launch_bounds__(256) vtq_dd_hbuf_entries_kernel(const float* __restrict__ hbuf,
                                                                  const int* __restrict__ grp_start,
                                                                  const int* __restrict__ n_groups_ptr,
                                                                  const int* __restrict__ ent_dst, int n_ff,
                                                                  vtq_k::VtqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const float* hr = hbuf + static_cast<int64_t>(cell) * n_ff;
  vtq_k::VtqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + b * 128 + lane * 4));
    vtq_k::quant_vtq_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

inline bool env_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_VOLTA_VTQ_DIRECT");
    return e && *e && std::atoi(e) != 0;
  }();
  return on;
}

inline std::mutex& scratch_mutex() {
  static std::mutex m;
  return m;
}

inline bool shapes_ok(const Dims& d, int cells, int& rows_out) {
  if (cells <= 0 || cells > kMaxCells) return false;
  if (d.H <= 0 || d.ff <= 0 || d.n_used <= 0) return false;
  if ((d.H % 128) != 0 || (d.ff % 128) != 0) return false;
  if (d.H > kMaxHBlocks * 128 || d.ff > kMaxFf) return false;
  const int rows = cells / d.n_used;
  if (rows <= 0 || rows > kMaxCells || rows * d.n_used != cells) return false;
  rows_out = rows;
  return true;
}

// Called with scratch_mutex() held.  Lazily allocates one fixed-capacity arena per device and keeps stream order safe.
inline Scratch* scratch_for(int dev, cudaStream_t s) {
  static Scratch table[32];
  if (dev < 0 || dev >= 32) return nullptr;
  Scratch& sc = table[dev];
  if (sc.failed) return nullptr;
  if (!sc.G) {
    const bool okG = cudaMalloc(reinterpret_cast<void**>(&sc.G), sizeof(DirectGroups)) == cudaSuccess;
    const bool okX = cudaMalloc(reinterpret_cast<void**>(&sc.xq),
                                static_cast<size_t>(kMaxCells) * kMaxHBlocks * sizeof(vtq_k::VtqAct128)) == cudaSuccess;
    const bool okH = cudaMalloc(reinterpret_cast<void**>(&sc.hq),
                                static_cast<size_t>(kMaxCells) * kMaxFfBlocks * sizeof(vtq_k::VtqAct128)) == cudaSuccess;
    const bool okG1 = cudaMalloc(reinterpret_cast<void**>(&sc.gate), static_cast<size_t>(kMaxCells) * kMaxFf * sizeof(float)) == cudaSuccess;
    const bool okG2 = cudaMalloc(reinterpret_cast<void**>(&sc.up), static_cast<size_t>(kMaxCells) * kMaxFf * sizeof(float)) == cudaSuccess;
    if (!(okG && okX && okH && okG1 && okG2)) {
      if (sc.G) { cudaFree(sc.G); sc.G = nullptr; }
      if (sc.xq) { cudaFree(sc.xq); sc.xq = nullptr; }
      if (sc.hq) { cudaFree(sc.hq); sc.hq = nullptr; }
      if (sc.gate) { cudaFree(sc.gate); sc.gate = nullptr; }
      if (sc.up) { cudaFree(sc.up); sc.up = nullptr; }
      (void)cudaGetLastError();
      sc.failed = true;
      return nullptr;
    }
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing = s && cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
  if (capturing) return &sc;  // prewarmed at load; never allocate/sync inside graph capture
  if (sc.last_stream && sc.last_stream != s) {
    if (cudaStreamSynchronize(sc.last_stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
  }
  sc.last_stream = s;
  return &sc;
}

inline void prewarm_current_device() {
  if (!env_on()) return;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { (void)cudaGetLastError(); return; }
  std::lock_guard<std::mutex> lk(scratch_mutex());
  (void)scratch_for(dev, nullptr);
}

inline Scratch* lock_scratch(int& dev, cudaStream_t s) {
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return scratch_for(dev, s);
}

template <int VT>
inline void launch_gate_up_direct(int mode, int cells, int64_t slab, const Dims& d, DirectGroups* G, Scratch* sc,
                                  float* hbuf, cudaStream_t s) {
  vtq_k::launch_direct<VT, false>(mode, cells, d.H, d.ff, s, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, sc->xq,
                                  slab, sc->gate, sc->up);
  const unsigned swb = static_cast<unsigned>((static_cast<int64_t>(cells) * (d.ff >> 7) + 7) / 8);
  vtq_dd_swiglu_to_hbuf_kernel<<<swb, 256, 0, s>>>(sc->gate, sc->up, G->grp_start, &G->n_groups, G->ent_dst, d.ff, hbuf);
}

template <int VT>
inline void launch_down_direct(int mode, int cells, int64_t gu_slab, const Dims& d, DirectGroups* G, Scratch* sc,
                               float* out, cudaStream_t s) {
  vtq_k::launch_direct<VT, true>(mode, cells, d.H, d.ff, s, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc->hq,
                                 2 * gu_slab, out, nullptr);
}

// Returns true if the direct path was launched; false means caller must run its existing QP path.
inline bool try_gate_up(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, const float* x,
                        const Dims& d, float* hbuf, int cells, cudaStream_t s) {
  if (!env_on()) return false;
  if (!hdr || !cell_ptr || !x || !hbuf || slab <= 0) return false;
  if (!vx::quant::vtq::is_vtq(type)) return false;
  int rows = 0;
  if (!shapes_ok(d, cells, rows)) return false;
  const int mode = vtq_k::direct_mode(false);
  if (mode == 0) return false;
  std::lock_guard<std::mutex> lk(scratch_mutex());
  int dev = -1;
  Scratch* sc = lock_scratch(dev, s);
  if (!sc) return false;
  vtq_dd_prep_kernel<<<1, 256, 0, s>>>(hdr, cell_ptr, cells, d.n_used, sc->G);
  const unsigned qblks = static_cast<unsigned>((static_cast<int64_t>(rows) * (d.H >> 7) + 7) / 8);
  vtq_dd_quant_x_kernel<<<qblks, 256, 0, s>>>(hdr, x, d.H, rows, sc->xq);
  switch (type) {
#define VTQ_DD_GU(T) \
  case T: launch_gate_up_direct<T>(mode, cells, slab, d, sc->G, sc, hbuf, s); return true;
    VTQ_DD_GU(T_VTQ_T2) VTQ_DD_GU(T_VTQ_T2P5) VTQ_DD_GU(T_VTQ_T3)
    VTQ_DD_GU(T_VTQ_T3P5) VTQ_DD_GU(T_VTQ_T4) VTQ_DD_GU(T_VTQ_T5)
#undef VTQ_DD_GU
    default: return false;
  }
}

inline bool try_down(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, const float* h,
                     const Dims& d, float* out, int cells, cudaStream_t s) {
  if (!env_on()) return false;
  if (!hdr || !cell_ptr || !h || !out || gu_slab <= 0) return false;
  if (!vx::quant::vtq::is_vtq(type)) return false;
  int rows = 0;
  if (!shapes_ok(d, cells, rows)) return false;
  const int mode = vtq_k::direct_mode(true);
  if (mode == 0) return false;
  std::lock_guard<std::mutex> lk(scratch_mutex());
  int dev = -1;
  Scratch* sc = lock_scratch(dev, s);
  if (!sc) return false;
  vtq_dd_prep_kernel<<<1, 256, 0, s>>>(hdr, cell_ptr, cells, d.n_used, sc->G);
  vtq_dd_hbuf_entries_kernel<<<static_cast<unsigned>(cells), 256, 0, s>>>(h, sc->G->grp_start, &sc->G->n_groups,
                                                                         sc->G->ent_dst, d.ff, sc->hq);
  switch (type) {
#define VTQ_DD_DN(T) \
  case T: launch_down_direct<T>(mode, cells, gu_slab, d, sc->G, sc, out, s); return true;
    VTQ_DD_DN(T_VTQ_T2) VTQ_DD_DN(T_VTQ_T2P5) VTQ_DD_DN(T_VTQ_T3)
    VTQ_DD_DN(T_VTQ_T3P5) VTQ_DD_DN(T_VTQ_T4) VTQ_DD_DN(T_VTQ_T5)
#undef VTQ_DD_DN
    default: return false;
  }
}

}  // namespace vx::kern::vtq_dd
