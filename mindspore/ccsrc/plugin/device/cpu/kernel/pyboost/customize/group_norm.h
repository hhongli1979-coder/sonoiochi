//
// Created by jojo on 1/13/24.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_CUSTOMIZE_GROUP_NORM_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_CUSTOMIZE_GROUP_NORM_H_

#include "ir/tensor.h"
#include "kernel/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr> GroupNormCPUCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor, const Int64ImmPtr &num_groups,
  const std::optional<TensorPtr> &weight_opt_tensor, const std::optional<TensorPtr> &bias_opt_tensor,
  const FP32ImmPtr &eps);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_CUSTOMIZE_GROUP_NORM_H_
