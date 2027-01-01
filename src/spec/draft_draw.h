#pragma once

#include <cstdint>
#include <cmath>
#include <cstdlib>

#include "spec/philox.h"

namespace vx::spec::draw {
inline constexpr int kWords = 16;
struct Place { int32_t n = 0; int32_t ids[kWords] = {}; double e[kWords] = {}; double S = 0.0; };

// Turns the 16 raw logs into the odds table pick() walks over.
inline int sharpen(const int32_t* words, const float* scores, double tau, Place& q) {
  q.n = 0;
  q.S = 0.0;
  for (int i = 0; i < kWords; ++i) {
    q.ids[i] = 0;
    q.e[i] = 0.0;
  }
  if (!(tau > 0.0)) return 0;

  double best = 0.0;
  bool any = false;
  for (int i = 0; i < kWords; ++i) {
    if (words[i] < 0 || !std::isfinite(scores[i])) continue;
    if (!any || scores[i] > best) best = scores[i];
    any = true;
  }
  if (!any) return 0;

  // Same word twice in one row: its odds add up.
  int32_t ids[kWords] = {};
  double e[kWords] = {};
  int cnt = 0;
  for (int i = 0; i < kWords; ++i) {
    if (words[i] < 0 || !std::isfinite(scores[i])) continue;
    double v = std::exp((scores[i] - best) / tau);
    int j = 0;
    for (; j < cnt; ++j) {
      if (ids[j] == words[i]) {
        e[j] += v;
        break;
      }
    }
    if (j == cnt && cnt < kWords) {
      ids[cnt] = words[i];
      e[cnt] = v;
      ++cnt;
    }
  }

  // Ascending id order, for the binary search in the checker.
  for (int a = 1; a < cnt; ++a) {
    int32_t wi = ids[a];
    double wv = e[a];
    int b = a - 1;
    while (b >= 0 && ids[b] > wi) {
      ids[b + 1] = ids[b];
      e[b + 1] = e[b];
      --b;
    }
    ids[b + 1] = wi;
    e[b + 1] = wv;
  }

  int out = 0;
  double sum = 0.0;
  for (int i = 0; i < cnt; ++i) {
    if (!(e[i] > 0.0)) continue;
    q.ids[out] = ids[i];
    q.e[out] = e[i];
    sum += e[i];
    ++out;
  }
  q.S = sum;
  q.n = out;
  return out;
}

inline int32_t pick(const Place& q, double u) {
  if (q.n <= 0) return -1;
  double target = u * q.S;
  double run = 0.0;
  for (int i = 0; i < q.n; ++i) {
    run += q.e[i];
    if (run > target) return q.ids[i];
  }
  return q.ids[q.n - 1];
}

// Draws one word per place, feeding each draw back as the next row index.
inline int draw_chain(int places, const int32_t* words, const float* scores, double tau, uint64_t seed, int root_pos,
                      int32_t* drawn, Place* qs) {
  for (int i = 0; i < places; ++i) {
    int32_t row = 0;
    if (i > 0) {
      const int32_t* prev = words + (i - 1) * kWords;
      row = -1;
      for (int r = 0; r < kWords; ++r) {
        if (prev[r] == drawn[i - 1]) {
          row = r;
          break;
        }
      }
      if (row < 0) return i;
    }
    int n = sharpen(words + i * kWords, scores + (i * kWords + row) * kWords, tau, qs[i]);
    if (n == 0) return i;
    double u = uniform(seed, root_pos + i + 1, i, 0, Draw::Draft);
    int32_t w = pick(qs[i], u);
    if (w < 0) return i;
    drawn[i] = w;
  }
  return places;
}

inline double tau_from_env(const char* text) {
  if (text == nullptr || text[0] == '\0') return 0.0;
  char* end = nullptr;
  double v = std::strtod(text, &end);
  if (end == nullptr || *end != '\0') return 0.0;
  if (!std::isfinite(v) || !(v > 0.0)) return 0.0;
  return v;
}
}  // namespace vx::spec::draw
