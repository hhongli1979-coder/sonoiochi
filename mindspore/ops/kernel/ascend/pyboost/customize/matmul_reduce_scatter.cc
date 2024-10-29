/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel/ascend/pyboost/customize/matmul_reduce_scatter.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/op_register.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/ascend/pyboost/auto_generate/transpose.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
ValueTuplePtr GetTransposePerm(const BaseTensorPtr &tensor) {
  std::vector<ValuePtr> perm(tensor->shape().size());
  perm[kDim0] = MakeValue(static_cast<int64_t>(kDim1));
  perm[kDim1] = MakeValue(static_cast<int64_t>(kDim0));
  return std::make_shared<ValueTuple>(perm);
}
}  // namespace

tensor::BaseTensorPtr MatmulReduceScatterAscendCustomize(
  const std::shared_ptr<OpRunner> &op,
  const BaseTensorPtr &x1_tensor,
  const BaseTensorPtr &x2_tensor,
  const std::optional<BaseTensorPtr> &bias_tensor,
  const BoolImmPtr &trans_x1,
  const BoolImmPtr &trans_x2,
  const StringImmPtr &group,
  const Int64ImmPtr &rank_size,
  const StringImmPtr &reduce_op,
  const Int64ImmPtr &comm_turn,
  const Int64ImmPtr &stream_mode
) {
  MS_LOG(DEBUG) << "MatmulReduceScatter call start";
  OpRunner::InferOpOutput(op, x1_tensor, x2_tensor, bias_tensor, trans_x1, trans_x2, group, rank_size, reduce_op, comm_turn, stream_mode);
  // ValueTuple to std::vector

  // Convert ValuePtr to c++ scalar
  // Convert ValuePtr to c++ scalar
  auto group_imm = GetValue<std::string>(group);
  auto hccl_inner_comm_name_imm = GetCommName(group_imm);
  auto reduce_op_imm = GetValue<std::string>(reduce_op);
  auto comm_turn_imm = GetValue<int64_t>(comm_turn);
  auto stream_mode_imm = GetValue<int64_t>(stream_mode);
  auto trans_x1_imm = GetValue<bool>(trans_x1);
  auto trans_x2_imm = GetValue<bool>(trans_x2);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x1_tensor, x2_tensor, bias_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  auto device_context = op->device_context();
  BaseTensorPtr x1_tensor_ = x1_tensor;
  if (trans_x1_imm) {
    const auto &device_name = device_context->device_context_key_.device_name_;
    auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
    x1_tensor_ = transpose_op->Call(x1_tensor, GetTransposePerm(x1_tensor));
  }
  BaseTensorPtr x2_tensor_ = x2_tensor;
  if (trans_x2_imm) {
    const auto &device_name = device_context->device_context_key_.device_name_;
    auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
    x2_tensor_ = transpose_op->Call(x2_tensor, GetTransposePerm(x2_tensor));
  }

  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, x1_tensor_, x2_tensor_, bias_tensor, hccl_inner_comm_name_imm, reduce_op_imm, comm_turn_imm, stream_mode_imm]() {
      MS_LOG(DEBUG) << "Run device task MatmulReduceScatter start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, x1_tensor_, x2_tensor_, bias_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      LAUNCH_ACLNN(aclnnMatmulReduceScatter, device_context, op->stream_id(), x1_tensor_, x2_tensor_, nullptr, hccl_inner_comm_name_imm, reduce_op_imm, comm_turn_imm, stream_mode_imm, outputs[0]);
      MS_LOG(DEBUG) << "Run device task MatmulReduceScatter end";
    }
  )
  );
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
