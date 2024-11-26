//
// Created by jojo on 24-11-21.
//

#include "kernel/functions/auto_grad_guard.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
OpGlobalStatus &OpGlobalStatus::Get() {
  static OpGlobalStatus instance;
  return instance;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
