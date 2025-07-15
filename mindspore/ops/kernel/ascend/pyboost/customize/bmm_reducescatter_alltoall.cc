/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include <memory>
#include <string>
#include "kernel/ascend/pyboost/customize/bmm_reducescatter_alltoall.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/ascend/pyboost/auto_generate/transpose.h"
#include "kernel/ascend/acl_ir/op_api_util.h"
 
namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr BatchMatMulReduceScatterAlltoAllAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &x, const TensorPtr &weight, const StringImmPtr &group_ep,
  const Int64ImmPtr &group_ep_worldsize, const StringImmPtr &group_tp, const Int64ImmPtr &group_tp_worldsize,
  const std::optional<TensorPtr> &bias, const Int64ImmPtr &shard_type) {
  auto op_name = op->primitive()->name();
  MS_LOG(DEBUG) << "For " << op_name << ", the pyboost call start";

  OpRunner::InferOpOutput(op, x, weight, group_ep, group_ep_worldsize, group_tp, group_tp_worldsize, bias, shard_type);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x, weight, bias);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // get aclnnBatchMatMulReduceScatterAlltoAll inputs
  auto group_ep_imm = GetValue<std::string>(group_ep);
  auto group_tp_imm = GetValue<std::string>(group_tp);
  auto hccl_inner_comm_ep_name_imm = mindspore::device::ascend::OpApiUtil::GetCommName(group_ep_imm);
  auto hccl_inner_comm_tp_name_imm = mindspore::device::ascend::OpApiUtil::GetCommName(group_tp_imm);
  auto ep_world_size_imm = GetValue<int64_t>(group_ep_worldsize);
  auto tp_world_size_imm = GetValue<int64_t>(group_tp_worldsize);
  MS_LOG(WARNING) << "WZB Debug 1";
  mindspore::device::ascend::OpApiUtil::CheckWorldSize(group_ep_imm, ep_world_size_imm, op_name);
  MS_LOG(WARNING) << "WZB Debug 2";
  mindspore::device::ascend::OpApiUtil::CheckWorldSize(group_tp_imm, tp_world_size_imm, op_name);
  MS_LOG(WARNING) << "WZB Debug 3";
  auto y_shard_type_imm = GetValue<int64_t>(shard_type);

  MS_LOG(WARNING) << "WZB Debug 4";
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, op_name, x, weight, hccl_inner_comm_ep_name_imm, hccl_inner_comm_tp_name_imm, ep_world_size_imm,
     tp_world_size_imm, bias, y_shard_type_imm]() {
      MS_LOG(DEBUG) << "For " << op_name << ", run device task start";
      MS_LOG(WARNING) << "WZB Debug 5";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      MS_LOG(WARNING) << "WZB Debug 6";
      PyBoostUtils::MallocOpInputs(device_context, x, weight, bias);
      MS_LOG(WARNING) << "WZB Debug 7";
      // 咨询一下这里可选output，是先确定有几个再申请内存，还是直接申请内存就行了
      // 另外还需要确定，outputs的个数是在哪个流程里面确定的
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      MS_LOG(WARNING) << "WZB Debug 8, bias.has_value is " << bias.has_value();
      // const TensorPtr bias_optional = bias.has_value() ? bias.value() : nullptr;
      MS_LOG(WARNING) << "WZB Debug 9, outputs.size() is " << outputs.size();
      MS_LOG(WARNING) << "WZB Debug 11, outputs.size() == kIndex1";
      MS_LOG(WARNING) << "WZB Debug 11, x is " << x;
      MS_LOG(WARNING) << "WZB Debug 11, weight is " << weight;
      MS_LOG(WARNING) << "WZB Debug 11, bias_optional is " << bias_optional;
      MS_LOG(WARNING) << "WZB Debug 11, hccl_inner_comm_ep_name_imm is " << hccl_inner_comm_ep_name_imm;
      MS_LOG(WARNING) << "WZB Debug 11, hccl_inner_comm_tp_name_imm is " << hccl_inner_comm_tp_name_imm;
      MS_LOG(WARNING) << "WZB Debug 11, ep_world_size_imm is " << ep_world_size_imm;
      MS_LOG(WARNING) << "WZB Debug 11, tp_world_size_imm is " << tp_world_size_imm;
      MS_LOG(WARNING) << "WZB Debug 11, y_shard_type_imm is " << y_shard_type_imm;
      MS_LOG(WARNING) << "WZB Debug 11, outputs[0] is " << outputs[0];
      LAUNCH_ACLNN(aclnnBatchMatMulReduceScatterAlltoAll, device_context, op->stream_id(), x, weight, bias,
                   hccl_inner_comm_ep_name_imm, hccl_inner_comm_tp_name_imm, ep_world_size_imm, tp_world_size_imm,
                   y_shard_type_imm, outputs[0]);
      MS_LOG(WARNING) << "WZB Debug 14, aclnnBatchMatMulReduceScatterAlltoAll run end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
