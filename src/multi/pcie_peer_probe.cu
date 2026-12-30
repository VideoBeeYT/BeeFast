// See pcie_peer_probe.h. Adapted from johnfink8/sfnx (MIT); see header attribution.
#include "multi/pcie_peer_probe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace vx::multi {
namespace {

constexpr size_t kProbeBytes = 512u << 10;
constexpr size_t kWords = kProbeBytes / sizeof(unsigned long long);
constexpr int kWarm = 2, kTimed = 7, kBlocks = 20, kThreads = 256;
constexpr unsigned long long kTimeoutNs = 1000000000ull;

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("p2p probe ") + what + ": " + cudaGetErrorString(e));
}

#if defined(__linux__)
bool parse_hex(const std::string& s, unsigned long long& v) {
  // sysfs `resource` fields are "0x"-prefixed; the 'x' must not be read as a digit.
  size_t i = (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 2 : 0;
  if (i >= s.size()) return false;
  v = 0;
  for (; i < s.size(); ++i) {
    const char c = s[i];
    const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
    if (d < 0) return false;
    v = (v << 4) | (unsigned)d;
  }
  return true;
}
bool sysfs_bdf(int dev, std::string& out) {
  char bus[32] = {};
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  unsigned dom = 0, b = 0, d = 0, fn = 0;
  if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &fn) != 4) return false;
  char tmp[32];
  std::snprintf(tmp, sizeof tmp, "%04x:%02x:%02x.%x", dom & 0xffffu, b & 0xffu, d & 0x1fu, fn & 7u);
  out = tmp;
  return true;
}
#endif

__device__ unsigned long long probe_now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned long long probe_word(size_t i, unsigned long long tag) {
  return (tag << 32) | (unsigned long long)i;
}
__global__ void k_probe_write(unsigned long long* dst, size_t n, unsigned long long tag) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    *(volatile unsigned long long*)(dst + i) = probe_word(i, tag);
}
__global__ void k_probe_watch(const unsigned long long* src, size_t n, unsigned long long tag, unsigned long long timeout_ns,
                              unsigned* missing) {
  const unsigned long long t0 = probe_now_ns();
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    while (*(const volatile unsigned long long*)(src + i) != probe_word(i, tag))
      if (probe_now_ns() - t0 > timeout_ns) { atomicAdd(missing, 1u); break; }
}

struct Side {
  int dev = -1;
  unsigned long long *buf = nullptr, *src = nullptr;
  unsigned *missing = nullptr, *missing_host = nullptr;
  cudaStream_t st = nullptr;
};
cudaError_t idle_within_2s(const Side& x) {
  if (cudaSetDevice(x.dev) != cudaSuccess) return cudaGetLastError();
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  for (;;) {
    const cudaError_t e = cudaStreamQuery(x.st);
    if (e != cudaErrorNotReady || std::chrono::steady_clock::now() > end) return e;
  }
}
bool require_idle(const Side& x, const char* what, std::string& why) {
  const cudaError_t e = idle_within_2s(x);
  if (e == cudaErrorNotReady) { why = "card " + std::to_string(x.dev) + ": " + what + " still running 2 s later"; return false; }
  if (e != cudaSuccess) { why = "card " + std::to_string(x.dev) + ": " + what + ": " + cudaGetErrorString(e); return false; }
  return true;
}
void free_side(Side& x) {
  if (x.dev >= 0 && cudaSetDevice(x.dev) == cudaSuccess) {
    if (x.st) (void)cudaStreamDestroy(x.st);
    if (x.buf) (void)cudaFree(x.buf);
    if (x.src) (void)cudaFree(x.src);
    if (x.missing) (void)cudaFree(x.missing);
    if (x.missing_host) (void)cudaFreeHost(x.missing_host);
    (void)cudaGetLastError();
  }
  x = Side{};
}
void free_all(std::vector<Side>& sides) { for (Side& s : sides) free_side(s); }

[[noreturn]] void give_up(std::vector<Side>& sides, const std::string& msg) {
  std::string bad;
  for (const Side& x : sides) {
    if (!x.st) continue;
    const cudaError_t e = idle_within_2s(x);
    if (e == cudaErrorNotReady) bad += "; card " + std::to_string(x.dev) + " had not finished the probe 2 s later";
    else if (e != cudaSuccess) bad += "; card " + std::to_string(x.dev) + " faulted: " + cudaGetErrorString(e);
  }
  if (bad.empty()) throw std::runtime_error(msg);
  std::fprintf(stderr, "[vx] p2p probe: %s%s. Nothing on that card can be freed safely, exiting now (a reset may be needed)\n",
               msg.c_str(), bad.c_str());
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(1);
}

bool probe_pair(Side& from, Side& to, unsigned long long& tag, bool copy, std::string& why, double& us_out) {
  ++tag;
  ck(cudaSetDevice(from.dev), "set from");
  if (copy) {
    k_probe_write<<<kBlocks, kThreads, 0, from.st>>>(from.src, kWords, tag);
    ck(cudaGetLastError(), "source write launch");
  }
  if (!require_idle(from, copy ? "source write" : "earlier writes", why)) return false;
  ck(cudaSetDevice(to.dev), "set to");
  ck(cudaMemsetAsync(to.missing, 0, sizeof(unsigned), to.st), "memset missing");
  k_probe_watch<<<kBlocks, kThreads, 0, to.st>>>(to.buf, kWords, tag, kTimeoutNs, to.missing);
  ck(cudaGetLastError(), "watch launch");
  ck(cudaSetDevice(from.dev), "set from 2");
  const auto t0 = std::chrono::steady_clock::now();
  if (copy) ck(cudaMemcpyPeerAsync(to.buf, to.dev, from.src, from.dev, kProbeBytes, from.st), "memcpy peer");
  else {
    k_probe_write<<<kBlocks, kThreads, 0, from.st>>>(to.buf, kWords, tag);
    ck(cudaGetLastError(), "store launch");
  }
  if (!require_idle(to, "watch", why)) return false;
  const auto t1 = std::chrono::steady_clock::now();
  us_out = std::chrono::duration<double, std::micro>(t1 - t0).count();
  ck(cudaSetDevice(to.dev), "set to 2");
  ck(cudaMemcpyAsync(to.missing_host, to.missing, sizeof(unsigned), cudaMemcpyDeviceToHost, to.st), "missing copy");
  if (!require_idle(to, "missing count", why)) return false;
  if (*to.missing_host != 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "card %d -> %d: %u of %zu words not seen via %s within %llu ms", from.dev, to.dev,
                  *to.missing_host, kWords, copy ? "copy engine" : "kernel stores", kTimeoutNs / 1000000ull);
    why = buf;
    return false;
  }
  return true;
}

}  // namespace

bool pcie_peer_preconditions(int dev, std::string* why_out) {
  std::string why;
#if defined(__linux__)
  cudaDeviceProp prop{};
  const cudaError_t pe = cudaGetDeviceProperties(&prop, dev);
  if (pe != cudaSuccess) { (void)cudaGetLastError(); why = "cudaGetDeviceProperties failed: " + std::string(cudaGetErrorString(pe)); }
  else {
    std::string bdf;
    if (!sysfs_bdf(dev, bdf)) why = "cannot read PCI bus id";
    else {
      const std::string dir = "/sys/bus/pci/devices/" + bdf;
      if (access(dir.c_str(), F_OK) != 0) why = "no sysfs dir " + dir;
      else {
        const std::string link = dir + "/iommu_group";
        struct stat st{};
        if (lstat(link.c_str(), &st) == 0) {
          const std::string tp = link + "/type";
          FILE* f = std::fopen(tp.c_str(), "r");
          char type[64] = {};
          if (!f || !std::fgets(type, sizeof type, f)) { if (f) std::fclose(f); why = "cannot read " + tp; }
          else {
            std::fclose(f);
            std::string t(type);
            while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
            if (t != "identity") why = "card " + std::to_string(dev) + " IOMMU group type '" + t + "' (need iommu=pt / identity)";
          }
        } else if (errno != ENOENT) why = "cannot stat " + link;
        if (why.empty()) {
          const std::string rp = dir + "/resource";
          FILE* f = std::fopen(rp.c_str(), "r");
          if (!f) why = "cannot open " + rp;
          else {
            char line[512] = {}, line2[512] = {};
            if (!std::fgets(line, sizeof line, f) || !std::fgets(line2, sizeof line2, f)) { std::fclose(f); why = "cannot read BAR1 from " + rp; }
            else {
              std::fclose(f);
              char s0[32] = {}, s1[32] = {}, s2[32] = {};
              unsigned long long a = 0, b = 0, fl = 0;
              if (std::sscanf(line2, "%31s %31s %31s", s0, s1, s2) != 3 || !parse_hex(s0, a) || !parse_hex(s1, b) ||
                  !parse_hex(s2, fl) || a == 0 || b < a)
                why = "card " + std::to_string(dev) + ": BAR1 unassigned or malformed in " + rp;
              else {
                const unsigned long long bar1 = b - a + 1;
                if (bar1 < prop.totalGlobalMem)
                  why = "card " + std::to_string(dev) + ": BAR1 " + std::to_string(bar1 >> 20) + " MiB < VRAM " +
                        std::to_string(prop.totalGlobalMem >> 20) + " MiB (peer stores need BAR1 covering VRAM)";
              }
            }
          }
        }
      }
    }
  }
#else
  (void)dev;
  why = "PCIe P2P sysfs preconditions are Linux-only (set VX_TP_P2P_SKIP_PRECHECK=1 to override)";
#endif
  if (!why.empty()) { if (why_out) *why_out = why; return false; }
  return true;
}

bool probe_pcie_peer_stores(const std::vector<int>& devs, std::vector<PciePeerProbeRate>* rates, std::string* why_out) {
  if (rates) rates->clear();
  if (devs.size() < 2) { if (why_out) *why_out = "fewer than 2 devices"; return false; }
  std::vector<Side> sides(devs.size());
  unsigned long long tag = 0;
  try {
    for (size_t i = 0; i < devs.size(); ++i) {
      Side& s = sides[i];
      s.dev = devs[i];
      ck(cudaSetDevice(s.dev), "set device");
      ck(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking), "stream create");
      ck(cudaMalloc(&s.buf, kProbeBytes), "malloc buf");
      ck(cudaMalloc(&s.src, kProbeBytes), "malloc src");
      ck(cudaMalloc(&s.missing, sizeof(unsigned)), "malloc missing");
      ck(cudaMallocHost(&s.missing_host, sizeof(unsigned)), "malloc missing host");
      ck(cudaMemsetAsync(s.buf, 0, kProbeBytes, s.st), "zero buf");
      std::string why;
      if (!require_idle(s, "zero", why)) { if (why_out) *why_out = why; free_all(sides); return false; }
    }
    // watcher self-check: a tag nobody writes must miss every word
    for (Side& s : sides) {
      ++tag;
      ck(cudaSetDevice(s.dev), "set device");
      ck(cudaMemsetAsync(s.missing, 0, sizeof(unsigned), s.st), "memset self");
      k_probe_watch<<<kBlocks, kThreads, 0, s.st>>>(s.buf, kWords, tag, 1000000ull, s.missing);
      ck(cudaGetLastError(), "self watch launch");
      std::string why;
      if (!require_idle(s, "self-check", why)) { if (why_out) *why_out = why; free_all(sides); return false; }
      ck(cudaMemcpyAsync(s.missing_host, s.missing, sizeof(unsigned), cudaMemcpyDeviceToHost, s.st), "self count copy");
      if (!require_idle(s, "self-check count", why)) { if (why_out) *why_out = why; free_all(sides); return false; }
      if (*s.missing_host != kWords) {
        if (why_out) *why_out = "card " + std::to_string(s.dev) + ": watcher passed words nobody wrote";
        free_all(sides);
        return false;
      }
    }
    std::vector<PciePeerProbeRate> out;
    for (size_t a = 0; a < sides.size(); ++a)
      for (size_t b = 0; b < sides.size(); ++b) {
        if (a == b) continue;
        Side& from = sides[a];
        Side& to = sides[b];
        std::vector<double> us;
        for (int r = 0; r < kWarm + kTimed; ++r) {
          double t = 0.0;
          std::string why;
          if (!probe_pair(from, to, tag, false, why, t)) { if (why_out) *why_out = why; free_all(sides); return false; }
          if (r >= kWarm) us.push_back(t);
        }
        double cus = 0.0;
        std::string why;
        if (!probe_pair(from, to, tag, true, why, cus)) { if (why_out) *why_out = "copy: " + why; free_all(sides); return false; }
        std::sort(us.begin(), us.end());
        PciePeerProbeRate r;
        r.from = from.dev;
        r.to = to.dev;
        r.kernel_store_us = us[us.size() / 2];
        r.copy_us = cus;
        out.push_back(r);
      }
    free_all(sides);
    if (rates) *rates = out;
    return true;
  } catch (const std::exception& e) {
    give_up(sides, e.what());
  }
}

}  // namespace vx::multi
