//
// Created by jojo on 1/13/24.
//

#include "plugin/device/cpu/kernel/pyboost/customize/group_norm.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr> GroupNormCPUCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor, const Int64ImmPtr &num_groups,
  const std::optional<TensorPtr> &weight_opt_tensor, const std::optional<TensorPtr> &bias_opt_tensor,
  const FP32ImmPtr &eps) {
  MS_LOG(EXCEPTION) << "CPU GroupNorm not impl";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
