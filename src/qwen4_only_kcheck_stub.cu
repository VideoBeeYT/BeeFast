// BeeFast Qwen4-only build: tiny replacement for src/gpu/engine_kcheck.cu (5k-line kernel_check TU).
// engine.cu still calls vx::gpu::kcheck_init_device_tables() on device-table init; provide the table copy here.
#include <cuda_runtime.h>
#include "core/error.h"
#include "core/ggml_types.h"
#include "gpu/engine.h"
#include "gpu/engine_tu_tables.cuh"

namespace vx::gpu {
void kcheck_init_device_tables() {
  copy_deq_device_tables_tu();
}
int kernel_check(const gguf::ModelFiles&, const model::ModelBinding&, int, int, bool) {
  std::fprintf(stderr, "[bee-qwen4] gpu kernel_check is not built in the Qwen4-only binary\n");
  return 2;
}
}  // namespace vx::gpu
