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

#include "kernel/ascend/pyboost/customize/fused_deep_moe.h"
#include <cstdint>
#include <memory>
#include <vector>
#include <tuple>
#include <string>
#include "include/common/utils/utils.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "plugin/res_manager/ascend/collective/ascend_collective_comm_lib.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void FusedDeepMoeAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &x, const TensorPtr &expert_ids,
  const TensorPtr &gmm1_permuted_weight, const TensorPtr &gmm1_permuted_weight_scale,
  const TensorPtr &gmm2_weight, const TensorPtr &gmm2_weight_scale, const Int64ImmPtr &moe_expert_num,
  const std::optional<TensorPtr> &expert_smooth_scales, const std::optional<TensorPtr> &expert_scales,
  const std::optional<StringImmPtr> &group_ep, const Int64ImmPtr &ep_rank_size, const Int64ImmPtr &ep_rank_id,
  const Int64ImmPtr &share_expert_num, const Int64ImmPtr &share_expert_rank_num,
  const Int64ImmPtr &quant_mode, const Int64ImmPtr &global_bs) {
  OpRunner::InferOpOutput(op, x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale,
                          gmm2_weight, gmm2_weight_scale, moe_expert_num, expert_smooth_scales,
                          expert_scales, group_ep, ep_rank_size, ep_rank_id, share_expert_num,
                          share_expert_rank_num, quant_mode, global_bs);
  // Convert ValuePtr to c++ scalar
  int64_t moe_expert_num_imm = GetValue<int64_t>(moe_expert_num);
  std::string group_ep_str = group_ep.has_value() ? GetValue<std::string>(group_ep.value()) : kHcclWorldGroup;
  std::string group_ep_imm = device::ascend::OpApiUtil::GetCommName(group_ep_str);
  int64_t ep_rank_size_imm = GetValue<int64_t>(ep_rank_size);
  int64_t ep_rank_id_imm = GetValue<int64_t>(ep_rank_id);
  int64_t share_expert_num_imm = GetValue<int64_t>(share_expert_num);
  int64_t share_expert_rank_num_imm = GetValue<int64_t>(share_expert_rank_num);
  int64_t quant_mode_imm = GetValue<int64_t>(quant_mode);
  int64_t global_bs_imm = GetValue<int64_t>(global_bs);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x, expert_ids, gmm1_permuted_weight, 
                                gmm1_permuted_weight_scale, gmm2_weight, gmm2_weight_scale, expert_smooth_scales, expert_scales);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale, gmm2_weight, gmm2_weight_scale,
     expert_smooth_scales, expert_scales, group_ep_imm, ep_rank_size_imm, ep_rank_id_imm, moe_expert_num_imm,
     share_expert_num_imm, share_expert_rank_num_imm, quant_mode_imm, global_bs_imm]() {
      MS_LOG(DEBUG) << "Run device task FusedDeepMoe start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale, 
                                    gmm2_weight, gmm2_weight_scale, expert_smooth_scales, expert_scales);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), outputs);
      LAUNCH_ACLNN(aclnnFusedDeepMoe, device_context, op->stream_id(), x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale, 
                   gmm2_weight, gmm2_weight_scale, expert_smooth_scales, expert_scales, group_ep_imm, ep_rank_size_imm, ep_rank_id_imm,
                   moe_expert_num_imm, share_expert_num_imm, share_expert_rank_num_imm, quant_mode_imm, global_bs_imm, outputs[0]);
      MS_LOG(DEBUG) << "Run device task FusedDeepMoe end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
