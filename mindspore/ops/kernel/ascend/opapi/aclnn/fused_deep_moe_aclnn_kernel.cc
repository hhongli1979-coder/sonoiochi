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
#include "kernel/ascend/opapi/aclnn/fused_deep_moe_aclnn_kernel.h"

#include <algorithm>
#include <vector>
#include <string>

#include "ir/tensor.h"
#include "plugin/res_manager/ascend/collective/ascend_collective_comm_lib.h"

namespace mindspore {
namespace kernel {
namespace fused_deep_moe {
namespace {

constexpr size_t kInputSize = 16;

constexpr size_t kX = 0;
constexpr size_t kExpertIds = 1;
constexpr size_t kGmm1PermutedWeight = 2;
constexpr size_t kGmm1PermutedWeightScale = 3;
constexpr size_t kGmm2Weight = 4;
constexpr size_t kGmm2WeightScale = 5;
constexpr size_t kExpertSmoothScales = 7;
constexpr size_t kExpertScales = 8;
constexpr size_t kGroupEp = 9;
constexpr size_t kEpRankSize = 10;
constexpr size_t kEpRankId = 11;
constexpr size_t kMoeExpertNum = 6;
constexpr size_t kShareExpertNum = 12;
constexpr size_t kShareExpertRankNum = 13;
constexpr size_t kQuantMode = 14;
constexpr size_t kGlobalBs = 15;

constexpr size_t kOutput = 0;
}  // namespace

void FusedDeepMoeAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs) {
  if (inputs.size() != kInputSize) {
    MS_LOG(EXCEPTION) << "For FusedDeepMoe, the input size should be equal to " << kInputSize << ", but got "
                      << inputs.size();
  }
  moe_expert_num_ = inputs[kMoeExpertNum]->GetValueWithCheck<int64_t>();

  auto group_ep = inputs[kGroupEp]->GetOptionalValueWithCheck<std::string>();
  group_ep_ = group_ep.has_value() ? OpApiUtil::GetCommName(group_ep.value()) : OpApiUtil::GetCommName(kHcclWorldGroup);
  auto ep_rank_size = inputs[kEpRankSize]->GetOptionalValueWithCheck<int64_t>();
  ep_rank_size_ = ep_rank_size.has_value() ? ep_rank_size.value() : 1;
  auto ep_rank_id = inputs[kEpRankId]->GetOptionalValueWithCheck<int64_t>();
  ep_rank_id_ = ep_rank_id.has_value() ? ep_rank_id.value() : 0;
  auto share_expert_num = inputs[kShareExpertNum]->GetOptionalValueWithCheck<int64_t>();
  share_expert_num_ = share_expert_num.has_value() ? share_expert_num.value() : 1;
  auto share_expert_rank_num = inputs[kShareExpertRankNum]->GetOptionalValueWithCheck<int64_t>();
  share_expert_rank_num_ = share_expert_rank_num.has_value() ? share_expert_rank_num.value() : 0;
  auto quant_mode = inputs[kQuantMode]->GetOptionalValueWithCheck<int64_t>();
  quant_mode_ = quant_mode.has_value() ? quant_mode.value() : 0;
  auto global_bs = inputs[kGlobalBs]->GetOptionalValueWithCheck<int64_t>();
  global_bs_ = global_bs.has_value() ? global_bs.value() : 0;

  GetWorkspaceForResize(inputs[kX], inputs[kExpertIds], inputs[kGmm1PermutedWeight], inputs[kGmm1PermutedWeightScale], 
                        inputs[kGmm2Weight], inputs[kGmm2WeightScale], inputs[kExpertSmoothScales], inputs[kExpertScales], 
                        group_ep_, ep_rank_size_, ep_rank_id_, moe_expert_num_, share_expert_num_, 
                        share_expert_rank_num_, quant_mode_, global_bs_, outputs[kOutput]);
}

bool FusedDeepMoeAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                const std::vector<KernelTensor *> &workspace,
                                const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  RunOp(stream_ptr, workspace, inputs[kX], inputs[kExpertIds], inputs[kGmm1PermutedWeight], inputs[kGmm1PermutedWeightScale], 
        inputs[kGmm2Weight], inputs[kGmm2WeightScale], inputs[kExpertSmoothScales], inputs[kExpertScales], group_ep_, 
        ep_rank_size_, ep_rank_id_, moe_expert_num_, share_expert_num_, share_expert_rank_num_, quant_mode_, global_bs_, outputs[kOutput]);

  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(FusedDeepMoe, FusedDeepMoeAscend);
}  // namespace fused_deep_moe
}  // namespace kernel
}  // namespace mindspore
