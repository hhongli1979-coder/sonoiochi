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
#include "kernel/ascend/pyboost/customize/alltoall_allgather_bmm.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/ascend/pyboost/auto_generate/transpose.h"
#include "kernel/ascend/acl_ir/op_api_util.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
std::unordered_map<std::string, int64_t> act_type_map = {
  {"None", 0}, {"GeLu", 1}, {"SiLu", 2}, {"ReLu", 3}, {"FastGeLu", 4}
};
}  // namespace

std::vector<tensor::TensorPtr> AlltoAllAllGatherBatchMatMulAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &x, const TensorPtr &weight, const StringImmPtr &group_ep,
  const Int64ImmPtr &group_ep_worldsize, const StringImmPtr &group_tp, const Int64ImmPtr &group_tp_worldsize,
  const std::optional<TensorPtr> &bias, const Int64ImmPtr &shard_type, const std::optional<StringImmPtr> &act_type,
  const BoolImmPtr &need_allgather_out, const BoolImmPtr &need_activation_feature) {
  auto op_name = op->primitive()->name();
  MS_LOG(DEBUG) << "For " << op_name << ", the pyboost call start";

  OpRunner::InferOpOutput(op, x, weight, group_ep, group_ep_worldsize, group_tp, group_tp_worldsize, bias, shard_type,
                          act_type, need_allgather_out, need_activation_feature);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x, weight, bias);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // get aclnnAlltoAllAllGatherBatchMatMul inputs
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
  auto x_shard_type_imm = GetValue<int64_t>(shard_type);
  auto act_type_str_imm = act_type.has_value() ? GetValue<std::string>(act_type.value()) : "None";
  if (act_type_map.find(act_type_str_imm) == act_type_map.end()) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the input act_type should be one of [\"None\", \"GeLu\", \"SiLu\", "
                      << "\"ReLu\", \"FastGeLu\"], but got " << act_type_str_imm << ".";
  }
  auto act_type_imm = act_type_map[act_type_str_imm];
  auto need_allgather_out_imm = GetValue<bool>(need_allgather_out);
  auto need_activation_feature_imm = GetValue<bool>(need_activation_feature);

  MS_LOG(WARNING) << "WZB Debug 4";
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, op_name, x, weight, hccl_inner_comm_ep_name_imm, hccl_inner_comm_tp_name_imm, ep_world_size_imm,
     tp_world_size_imm, bias, x_shard_type_imm, act_type_imm, need_allgather_out_imm, need_activation_feature_imm]() {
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
      if (outputs.size() == kIndex3) {
        MS_LOG(WARNING) << "WZB Debug 10, outputs.size() == kIndex3";
        LAUNCH_ACLNN(aclnnAlltoAllAllGatherBatchMatMul, device_context, op->stream_id(), x, weight, bias,
                      hccl_inner_comm_ep_name_imm, hccl_inner_comm_tp_name_imm, ep_world_size_imm, tp_world_size_imm,
                      x_shard_type_imm, act_type_imm, outputs[0], outputs[1], outputs[2]);
      } else if (outputs.size() == kIndex1) {
        MS_LOG(WARNING) << "WZB Debug 11, outputs.size() == kIndex1";
        MS_LOG(WARNING) << "WZB Debug 11, x is " << x;
        MS_LOG(WARNING) << "WZB Debug 11, weight is " << weight;
        // MS_LOG(WARNING) << "WZB Debug 11, bias_optional is " << bias_optional;
        MS_LOG(WARNING) << "WZB Debug 11, hccl_inner_comm_ep_name_imm is " << hccl_inner_comm_ep_name_imm;
        MS_LOG(WARNING) << "WZB Debug 11, hccl_inner_comm_tp_name_imm is " << hccl_inner_comm_tp_name_imm;
        MS_LOG(WARNING) << "WZB Debug 11, ep_world_size_imm is " << ep_world_size_imm;
        MS_LOG(WARNING) << "WZB Debug 11, tp_world_size_imm is " << tp_world_size_imm;
        MS_LOG(WARNING) << "WZB Debug 11, x_shard_type_imm is " << x_shard_type_imm;
        MS_LOG(WARNING) << "WZB Debug 11, act_type_imm is " << act_type_imm;
        MS_LOG(WARNING) << "WZB Debug 11, outputs[0] is " << outputs[0];
        LAUNCH_ACLNN(aclnnAlltoAllAllGatherBatchMatMul, device_context, op->stream_id(), x, weight, bias,
                      hccl_inner_comm_ep_name_imm, hccl_inner_comm_tp_name_imm, ep_world_size_imm, tp_world_size_imm,
                      x_shard_type_imm, act_type_imm, outputs[0], nullptr, nullptr);
      } else if (need_allgather_out_imm) {
        MS_LOG(WARNING) << "WZB Debug 12, need_allgather_out_imm";
        LAUNCH_ACLNN(aclnnAlltoAllAllGatherBatchMatMul, device_context, op->stream_id(), x, weight, bias,
                      hccl_inner_comm_ep_name_imm, hccl_inner_comm_tp_name_imm, ep_world_size_imm, tp_world_size_imm,
                      x_shard_type_imm, act_type_imm, outputs[0], outputs[1], nullptr);
      } else if (need_activation_feature_imm) {
        MS_LOG(WARNING) << "WZB Debug 13, need_activation_feature_imm";
        LAUNCH_ACLNN(aclnnAlltoAllAllGatherBatchMatMul, device_context, op->stream_id(), x, weight, bias,
                      hccl_inner_comm_ep_name_imm, hccl_inner_comm_tp_name_imm, ep_world_size_imm, tp_world_size_imm,
                      x_shard_type_imm, act_type_imm, outputs[0], nullptr, outputs[1]);
      } else {
        MS_LOG(EXCEPTION) << "For " << op_name << ", the size of outputs must be 1, 2 or 3, but got " << outputs.size();
      }
      MS_LOG(WARNING) << "WZB Debug 14, aclnnAlltoAllAllGatherBatchMatMul run end";
    }));
  return op->outputs();
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
 