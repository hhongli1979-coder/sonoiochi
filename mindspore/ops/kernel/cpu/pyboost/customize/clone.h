//
// Created by jojo on 25-4-14.
//

#ifndef MINDSPORE_MINDSPORE_OPS_KERNEL_CPU_PYBOOST_CUSTOMIZE_CLONE_H_
#define MINDSPORE_MINDSPORE_OPS_KERNEL_CPU_PYBOOST_CUSTOMIZE_CLONE_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr CloneCPUCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_OPS_KERNEL_CPU_PYBOOST_CUSTOMIZE_CLONE_H_
