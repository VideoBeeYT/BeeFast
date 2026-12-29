// BeeFast Qwen4-only build: link-level stubs for excluded CUDA model backends (mistral5/gemma4) and
// the FITQ2 Qwen4 engine + CUDA vision path. Qwen4 VTQ GGUF serving uses the real GpuBackend/engine.cu path.
// Nothing here is called on the Qwen4 VTQ serve/inspect path; stubs fail loudly if an excluded feature is requested.
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/error.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "serve/backend.h"
#include "gpu/qwen4_fitq2_engine.h"
#include "mistral5/mistral5_engine.h"
#include "mistral5/mistral5_remote_aux.h"
#include "mistral5/vtq_mod/mistral5_pp_remote.h"
#include "mistral5/vtq_mod/mistral5_engine.h"
#include "gemma4/gemma4_engine.h"
#include "vision/vision_cuda.h"

namespace vx {
namespace {
std::unique_ptr<serve::Backend> unsupported_backend(const char* which, std::string& notes) {
  notes = std::string(which) + " backend is not built in the BeeFast Qwen4-only binary";
  return nullptr;
}
int unsupported_cli(const char* which) {
  std::fprintf(stderr, "[bee-qwen4] %s is not built in the Qwen4-only binary\n", which);
  return 2;
}
}  // namespace

namespace mistral5 {
std::unique_ptr<serve::Backend> make_gpu_backend(const gguf::ModelFiles&, const model::ModelBinding&,
                                                 const std::map<std::string, std::string>&, std::string& notes) {
  return unsupported_backend("mistral5", notes);
}
int run_cli_run(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("mistral5 run"); }
int run_cli_prefill(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("mistral5 prefill"); }
int run_cli_kcheck(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("mistral5 kcheck"); }
int run_synthetic_kcheck(int) { return unsupported_cli("mistral5 synthetic kcheck"); }
int run_m5_synthetic_kcheck(int) { return unsupported_cli("mistral5 vtq synthetic kcheck"); }
bool run_m5_aux_worker(const M5AuxWorkerConfig&, std::string* err) { if (err) *err = "mistral5 aux worker not built (bee-qwen4)"; return false; }
namespace vtq_mod {
bool run_m5_pp_worker(const M5PpWorkerConfig&, std::string* err) { if (err) *err = "mistral5 pp worker not built (bee-qwen4)"; return false; }
}  // namespace vtq_mod
}  // namespace mistral5

namespace gemma4 {
std::unique_ptr<serve::Backend> make_gpu_backend(const gguf::ModelFiles&, const model::ModelBinding&,
                                                 const std::map<std::string, std::string>&, std::string& notes) {
  return unsupported_backend("gemma4", notes);
}
int run_cli_run(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("gemma4 run"); }
int run_cli_prefill(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("gemma4 prefill"); }
int run_cli_kcheck(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("gemma4 kcheck"); }
int run_synthetic_kcheck(int) { return unsupported_cli("gemma4 synthetic kcheck"); }
}  // namespace gemma4

namespace qwen4_fitq2 {
std::unique_ptr<serve::Backend> make_gpu_backend(const gguf::ModelFiles&, const model::ModelBinding&,
                                                 const std::map<std::string, std::string>&, std::string& notes) {
  return unsupported_backend("qwen4 FITQ2", notes);
}
int run_cli_run(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("qwen4 FITQ2 run"); }
int run_cli_prefill(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("qwen4 FITQ2 prefill"); }
int run_cli_kcheck(const gguf::ModelFiles&, const model::ModelBinding&, const std::map<std::string, std::string>&) { return unsupported_cli("qwen4 FITQ2 kcheck"); }
}  // namespace qwen4_fitq2

#ifdef VX_HAVE_CUDA
namespace vision {
void init_cuda_vision_backend() {}
bool cuda_vision_has_device() { return false; }
}  // namespace vision
#endif
}  // namespace vx
