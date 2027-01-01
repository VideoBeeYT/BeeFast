// 16-byte swap packets for two cards joined by a direct link. The card pair
// moves 256 FP32 numbers; here they travel as three-number 16-byte packets.
// Only the 8-byte halves arrive intact when they are aligned; the 16 bytes
// as a whole may be split across two writes, so each 8-byte half carries its
// own 16-bit proof instead of trusting the neighbour. The proof keys on a
// ticket that counts writes, so a packet left over from an earlier round
// holds a different proof and is rejected.
#pragma once

#include <cstdint>

namespace vx::multi {

#ifdef __CUDACC__
#define VX_TP_PACK_HD __host__ __device__ __forceinline__
#else
#define VX_TP_PACK_HD inline
#endif

inline constexpr int kTpPackNumbers = 256;
inline constexpr int kTpPackPackets = 86;

inline constexpr uint32_t kTpPackThirdSalt = 0x5A5Au;

// Mark of one half: the low 16 bits of u XOR (u >> 16) XOR v.
VX_TP_PACK_HD uint32_t tp_pack_mark(uint32_t u, uint32_t v) {
  return (u ^ (u >> 16) ^ v) & 0xFFFFu;
}

// Ticket of a write round: low 16 bits of count + 1, count may wrap.
VX_TP_PACK_HD uint32_t tp_pack_ticket(uint32_t count) {
  return (count + 1u) & 0xFFFFu;
}

struct TpPackWords {
  uint32_t w0;
  uint32_t w1;
  uint32_t w2;
  uint32_t w3;
};

// x, y, z are raw FP32 bits; every bit pattern is carried as is.
VX_TP_PACK_HD TpPackWords tp_pack_make(uint32_t x, uint32_t y, uint32_t z, uint32_t ticket) {
  const uint32_t t = ticket & 0xFFFFu;
  const uint32_t lo = z & 0xFFFFu;
  const uint32_t hi = (z >> 16) & 0xFFFFu;
  TpPackWords p;
  p.w0 = x;
  p.w1 = (lo << 16) | (t ^ tp_pack_mark(x, lo));
  p.w2 = y;
  p.w3 = (hi << 16) | (t ^ kTpPackThirdSalt ^ tp_pack_mark(y, hi));
  return p;
}

// True only when both halves speak for this ticket.
VX_TP_PACK_HD bool tp_pack_fresh(const TpPackWords& a, uint32_t ticket) {
  const uint32_t t = ticket & 0xFFFFu;
  const uint32_t first = (a.w1 & 0xFFFFu) ^ tp_pack_mark(a.w0, (a.w1 >> 16) & 0xFFFFu);
  if (first != t) {
    return false;
  }
  const uint32_t second = (a.w3 & 0xFFFFu) ^ tp_pack_mark(a.w2, (a.w3 >> 16) & 0xFFFFu);
  return second == (t ^ kTpPackThirdSalt);
}

// z put back together; x and y are w0 and w2.
// w3 keeps its upper half; w1's upper half slides down into the low bits.
// The low halves of w1 and w3 are tags and are dropped.
VX_TP_PACK_HD uint32_t tp_pack_third(const TpPackWords& a) {
  return (a.w3 & 0xFFFF0000u) | ((a.w1 >> 16) & 0xFFFFu);
}

}  // namespace vx::multi
