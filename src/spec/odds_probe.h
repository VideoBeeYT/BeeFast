#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vx::spec::odds {

inline constexpr uint32_t kDraftMagic = 0x31445856u;
inline constexpr uint32_t kCheckMagic = 0x31565856u;
inline constexpr int kPlaces = 8;
inline constexpr int kWords = 16;
inline constexpr int kKeep = 32;

struct DraftHead {
  uint32_t magic;
  int32_t req;
  int32_t pos;
  int32_t anchor;
  int32_t places;
};

struct CheckHead {
  uint32_t magic;
  int32_t req;
  int32_t pos;
  int32_t nodes;
  int32_t kept;
  int32_t bonus;
  uint32_t flags;
};

struct CheckRow {
  int32_t token = 0;
  int32_t parent = 0;
  int32_t depth = 0;
  int32_t mode = 0;
  int32_t n = 0;
  int32_t ids[kKeep] = {};
  float p[kKeep] = {};
};

static_assert(sizeof(DraftHead) == 20, "DraftHead must be 20 bytes");
static_assert(sizeof(CheckHead) == 28, "CheckHead must be 28 bytes");
static_assert(sizeof(CheckRow) == 276, "CheckRow must be 276 bytes");

inline void append_bytes(std::vector<unsigned char>& out, size_t offset, const void* src, size_t n) {
  if (n == 0) return;
  std::memcpy(out.data() + offset, src, n);
}

inline std::vector<unsigned char> pack_draft(const DraftHead& head, const int32_t* chosen, const int32_t* words, const float* scores) {
  const int places = head.places;
  const size_t headBytes = sizeof(DraftHead);
  const size_t chosenBytes = (size_t)places * sizeof(int32_t);
  const size_t wordsBytes = (size_t)places * kWords * sizeof(int32_t);
  const size_t scoresBytes = (size_t)places * kWords * kWords * sizeof(float);
  std::vector<unsigned char> out(headBytes + chosenBytes + wordsBytes + scoresBytes);
  append_bytes(out, 0, &head, headBytes);
  size_t off = headBytes;
  append_bytes(out, off, chosen, chosenBytes);
  off += chosenBytes;
  append_bytes(out, off, words, wordsBytes);
  off += wordsBytes;
  // scores: place, then word before, then word here
  for (int p = 0; p < places; ++p) {
    const float* src = scores + ((size_t)p * kWords * kWords);
    append_bytes(out, off, src, (size_t)kWords * kWords * sizeof(float));
    off += (size_t)kWords * kWords * sizeof(float);
  }
  return out;
}

inline std::vector<unsigned char> pack_check(const CheckHead& head, const std::vector<CheckRow>& rows) {
  CheckHead outHead = head;
  outHead.nodes = (int32_t)rows.size();
  const size_t headBytes = sizeof(CheckHead);
  const size_t rowBytes = rows.size() * sizeof(CheckRow);
  std::vector<unsigned char> out(headBytes + rowBytes);
  append_bytes(out, 0, &outHead, headBytes);
  append_bytes(out, headBytes, rows.data(), rowBytes);
  return out;
}

inline std::FILE* sink() {
  static std::FILE* s = []() -> std::FILE* {
    const char* path = std::getenv("VX_DFLASH2_ODDS");
    if (path == nullptr || path[0] == '\0') return nullptr;
    std::FILE* f = std::fopen(path, "ab");
    if (f == nullptr) {
      std::fprintf(stderr, "dflash2: [WARN] cannot open odds sink '%s'\n", path);
      return nullptr;
    }
    return f;
  }();
  return s;
}

inline bool on() {
  return sink() != nullptr;
}

inline void put(const std::vector<unsigned char>& record) {
  std::FILE* f = sink();
  if (f == nullptr || record.empty()) return;
  std::fwrite(record.data(), 1, record.size(), f);
  std::fflush(f);
}

}  // namespace vx::spec::odds
