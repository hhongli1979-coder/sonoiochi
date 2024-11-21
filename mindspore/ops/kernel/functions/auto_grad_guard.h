//
// Created by jojo on 24-11-21.
//

#ifndef MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_AUTO_GRAD_GUARD_H_
#define MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_AUTO_GRAD_GUARD_H_

#include <string>
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
struct AsyncStatus {
  bool disable_mix_precision{false};
  bool is_jit_compiling{false};
  size_t custom_bprop_cell_count{0};
};

struct OpStatus {
  OpStatus(bool _require_grad, const AsyncStatus &_async_status, std::string device_target) :
      require_grad(_require_grad), async_status(_async_status), device_target(std::move(device_target)) {}
  bool require_grad{false};
  AsyncStatus async_status{};
  std::string device_target{};
};

class OpGlobalStatus {
 public:
  static OpGlobalStatus &Get();

  const OpStatus &op_status() { return status_; }
  void set_run_info(OpStatus &&run_info) { status_ = run_info; }

  bool RequireGrad() const { return status_.require_grad; }
  const std::string &device_target() const { return status_.device_target; }

  void Unset() {
    status_.require_grad = false;
  }

 private:
  OpGlobalStatus();
  ~OpGlobalStatus();
  DISABLE_COPY_AND_ASSIGN(OpGlobalStatus);

  OpStatus status_;
};

class AutoGradGuard {
 public:
  explicit AutoGradGuard(OpStatus &&status) {
    OpGlobalStatus::Get().set_run_info(std::move(status));
  }
  ~AutoGradGuard() {
    OpGlobalStatus::Get().Unset();
  }
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_AUTO_GRAD_GUARD_H_
