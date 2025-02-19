//
// Created by Jory on 2025/2/18.
//

#ifndef MINDSPORE_ALL_TO_ALL_V_ALL_GATHER_GROUPED_MATMUL_H
#define MINDSPORE_ALL_TO_ALL_V_ALL_GATHER_GROUPED_MATMUL_H

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<tensor::BaseTensorPtr> AllToAllVAllGatherGroupedMatmulAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &x_tensor_list, const ValueTuplePtr &weight_tensor_list,
  const std::optional<ValueTuplePtr> &bias_tensor_list, const std::optional<ValueTuplePtr> &scale_tensor_list,
  const std::optional<ValueTuplePtr> &offset_tensor_list,
  const std::optional<ValueTuplePtr> &antiquant_scale_tensor_list,
  const std::optional<ValueTuplePtr> &antiquant_offset_tensor_list, const std::optional<BaseTensorPtr> &group_list,
  const std::optional<BaseTensorPtr> &spls, const Int64ImmPtr &split_item, const Int64ImmPtr &group_type,
  const std::optional<Int64ImmPtr> &tp_flag, const std::optional<StringImmPtr> &ep_group,
  const std::optional<Int64ImmPtr> &ep_world_size, const std::optional<StringImmPtr> &tp_group,
  const std::optional<Int64ImmPtr> &tp_world_size, const std::optional<Int64ImmPtr> &rank_id);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_ALL_TO_ALL_V_ALL_GATHER_GROUPED_MATMUL_H
