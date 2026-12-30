#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#if defined(__linux__)
#include <ucontext.h>
#endif

namespace vx::gpu {

#if defined(__linux__)

// Two halves of one job alternating on the calling thread, each on its own stack.
class PfTurns {
public:
  static constexpr bool kUsable = true;
  PfTurns() = default;
  PfTurns(const PfTurns&) = delete;
  PfTurns& operator=(const PfTurns&) = delete;

  void run(const std::function<void(int)>& part, const std::function<void(int)>& enter) {
    if (busy_) throw std::logic_error("PfTurns::run nested in itself");
    busy_ = true;
    part_ = part;
    enter_ = enter;
    fail_ = nullptr;
    done_[0] = done_[1] = false;
    try {
      if (!stack_[0]) stack_[0] = std::make_unique_for_overwrite<char[]>(kStack);
      if (!stack_[1]) stack_[1] = std::make_unique_for_overwrite<char[]>(kStack);
      snap(home_);
      arm(ctx_[0], stack_[0].get(), &PfTurns::step0, &home_);
      arm(ctx_[1], stack_[1].get(), &PfTurns::step1, &home_);
      enter_(0);
      hop(home_, ctx_[0]);
    } catch (...) {
      rest();
      throw;
    }
    busy_ = false;
    enter_(0);
    part_ = std::function<void(int)>();
    enter_ = std::function<void(int)>();
    if (fail_) std::rethrow_exception(fail_);
  }

  void turn() {
    if (!busy_) return;
    int k = live_;
    int peer = 1 - k;
    if (done_[peer]) {
      if (fail_) throw std::runtime_error("PfTurns: peer half stopped with an error");
      return;
    }
    enter_(peer);
    hop(ctx_[k], ctx_[peer]);
    live_ = k;
    if (fail_) throw std::runtime_error("PfTurns: peer half stopped with an error");
  }

  static void turn_fn(void* self) { static_cast<PfTurns*>(self)->turn(); }

private:
  static constexpr std::size_t kStack = 8u * 1024u * 1024u;

  static void step0(int lo, int hi) { from(lo, hi)->half(0); }

  static void step1(int lo, int hi) { from(lo, hi)->half(1); }

  void half(int k) noexcept {
    int peer = 1 - k;
    live_ = k;
    try {
      part_(k);
    } catch (...) {
      if (!fail_) fail_ = std::current_exception();
    }
    done_[k] = true;
    if (done_[peer]) return;  // leaving this stack lands on home_ through uc_link
    try {
      enter_(peer);
    } catch (...) {
      if (!fail_) fail_ = std::current_exception();
    }
    try {
      hop(ctx_[k], ctx_[peer]);
    } catch (...) {
      if (!fail_) fail_ = std::current_exception();
    }
  }

  void rest() {
    busy_ = false;
    part_ = std::function<void(int)>();
    enter_ = std::function<void(int)>();
  }

  void snap(ucontext_t& c) {
    if (getcontext(&c) != 0) throw std::runtime_error("PfTurns: snapshot failed");
  }

  void arm(ucontext_t& c, char* stack, void (*step)(int, int), ucontext_t* link) {
    snap(c);
    c.uc_link = link;
    c.uc_stack.ss_sp = stack;
    c.uc_stack.ss_size = kStack;
    makecontext(&c, reinterpret_cast<void (*)()>(step), 2, low(this), high(this));
  }

  static void hop(ucontext_t& from_c, ucontext_t& to_c) {
    if (swapcontext(&from_c, &to_c) != 0) throw std::runtime_error("PfTurns: switch failed");
  }

  static int low(void* p) {
    return static_cast<int>(static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(p)));
  }

  static int high(void* p) {
    std::uintptr_t v = reinterpret_cast<std::uintptr_t>(p);
    return static_cast<int>(static_cast<std::uint32_t>(v >> 32));
  }

  static PfTurns* from(int lo, int hi) {
    std::uintptr_t v = static_cast<std::uintptr_t>(static_cast<std::uint32_t>(lo));
    v |= static_cast<std::uintptr_t>(static_cast<std::uint32_t>(hi)) << 32;
    return reinterpret_cast<PfTurns*>(v);
  }

  std::unique_ptr<char[]> stack_[2]{};
  ucontext_t ctx_[2]{};
  ucontext_t home_{};
  bool busy_ = false;
  bool done_[2] = {false, false};
  int live_ = 0;
  std::exception_ptr fail_;
  std::function<void(int)> part_;
  std::function<void(int)> enter_;
};

#else

// No context swap; a pass stays unbroken.
class PfTurns {
public:
  static constexpr bool kUsable = false;
  void run(const std::function<void(int)>&, const std::function<void(int)>&) {
    throw std::logic_error("PfTurns::run is disabled");
  }
  void turn() {}
  static void turn_fn(void*) {}
};

#endif

}  // namespace vx::gpu
