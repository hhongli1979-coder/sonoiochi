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
#include "kernel/ascend/opapi/aclnn/all_to_all_v_all_gather_grouped_matmul_aclnn_kernel.h"
#include <string>
#include "include/common/utils/utils.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "ir/tensor.h"
#include "plugin/device/ascend/acl_ir/op_api_util.h"
namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputXIdx = 0;
constexpr size_t kInputWeightIdx = 1;
constexpr size_t kInputBiasIdx = 2;
constexpr size_t kInputScaleIdx = 3;
constexpr size_t kInputOffsetIdx = 4;
constexpr size_t kInputAntiquantScaleIdx = 5;
constexpr size_t kInputAntiquantOffsetIdx = 6;
// offset idx
constexpr size_t kInputOffsetGroupList = 0;
constexpr size_t kInputOffsetSpls = 1;
constexpr size_t kInputOffsetSplitItem = 2;
constexpr size_t kInputOffsetGroupType = 3;
constexpr size_t kInputOffsetTpFlag = 4;
constexpr size_t kInputOffsetEpGroup = 5;
constexpr size_t kInputOffsetEpWorldSize = 6;
constexpr size_t kInputOffsetTpGroup = 7;
constexpr size_t kInputOffsetTpWorldSize = 8;

std::vector<std::vector<KernelTensor *>> DealWithGroupedMatmulListTensors(const std::vector<int64_t> &group_info,
                                                                          const std::vector<int64_t> &start_idxs,
                                                                          const std::vector<KernelTensor *> &inputs) {
  // x, weight, bias, scale, offset, antiquant_scale, antiquant_offset would be list[tensor] or None
  std::vector<std::vector<KernelTensor *>> list_inputs{};
  for (size_t i = 0; i < kIndex7; i++) {
    std::vector<KernelTensor *> input_i{};
    if (group_info[i] > 0) {
      input_i.assign(inputs.begin() + start_idxs[i], inputs.begin() + start_idxs[i + 1]);
    }
    (void)list_inputs.emplace_back(std::move(input_i));
  }
  return list_inputs;
}
}  // namespace

void AllToAllVAllGatherGroupedMatmulAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                             const std::vector<KernelTensor *> &outputs) {
  group_info_ = GetValue<std::vector<int64_t>>(primitive_->GetAttr("group_info"));
  start_idxs_.clear();
  (void)start_idxs_.emplace_back(0);
  int64_t cur_end_idx = 0;
  for (size_t i = 0; i < kIndex7; ++i) {
    cur_end_idx += (group_info_[i] == 0 ? 1 : group_info_[i]);
    (void)start_idxs_.emplace_back(cur_end_idx);
  }

  auto list_inputs = DealWithGroupedMatmulListTensors(group_info_, start_idxs_, inputs);
  auto group_list_tensor = inputs.at(inputs.size() - kIndex10);
  // TODO(jiaorui): enable tensor
  //   auto spls_tensor = inputs.at(inputs.size() - kIndex9);

  auto split_item_tensor = inputs.at(inputs.size() - kIndex8);
  MS_EXCEPTION_IF_NULL(split_item_tensor);
  split_item_ = split_item_tensor->GetValueWithCheck<int64_t>();

  auto group_type_tensor = inputs.at(inputs.size() - kIndex7);
  MS_EXCEPTION_IF_NULL(group_type_tensor);
  group_type_ = group_type_tensor->GetValueWithCheck<int64_t>();

  auto tp_flag_tensor = inputs.at(inputs.size() - kIndex6);
  MS_EXCEPTION_IF_NULL(tp_flag_tensor);
  tp_flag_ = tp_flag_tensor->GetValueWithCheck<int64_t>();

  auto ep_group_tensor = inputs.at(inputs.size() - kIndex5);
  MS_EXCEPTION_IF_NULL(ep_group_tensor);
  auto ep_group = tp_flag_tensor->GetValueWithCheck<std::string>();
  ep_group_ = mindspore::device::ascend::OpApiUtil::GetCommName(ep_group);

  auto ep_world_size_tensor = inputs.at(inputs.size() - kIndex4);
  MS_EXCEPTION_IF_NULL(ep_world_size_tensor);
  ep_world_size_ = ep_world_size_tensor->GetValueWithCheck<int64_t>();

  auto tp_group_tensor = inputs.at(inputs.size() - kIndex3);
  MS_EXCEPTION_IF_NULL(tp_group_tensor);
  auto tp_group = tp_group_tensor->GetValueWithCheck<std::string>();
  tp_group_ = mindspore::device::ascend::OpApiUtil::GetCommName(tp_group);

  auto tp_world_size_tensor = inputs.at(inputs.size() - kIndex2);
  MS_EXCEPTION_IF_NULL(tp_world_size_tensor);
  tp_world_size_ = tp_world_size_tensor->GetValueWithCheck<int64_t>();

  GetWorkspaceForResize(list_inputs[kInputXIdx], list_inputs[kInputWeightIdx], list_inputs[kInputBiasIdx],
                        list_inputs[kInputScaleIdx], list_inputs[kInputOffsetIdx], list_inputs[kInputAntiquantScaleIdx],
                        list_inputs[kInputAntiquantOffsetIdx], group_list_tensor, split_item_, group_type_, outputs);
}

bool AllToAllVAllGatherGroupedMatmulAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                                   const std::vector<KernelTensor *> &workspace,
                                                   const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto list_inputs = DealWithGroupedMatmulListTensors(group_info_, start_idxs_, inputs);
  auto group_list_tensor = inputs.at(inputs.size() - kIndex10);
  RunOp(stream_ptr, workspace, list_inputs[kInputXIdx], list_inputs[kInputWeightIdx], list_inputs[kInputBiasIdx],
        list_inputs[kInputScaleIdx], list_inputs[kInputOffsetIdx], list_inputs[kInputAntiquantScaleIdx],
        list_inputs[kInputAntiquantOffsetIdx], group_list_tensor, split_item_, group_type_, outputs);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AllToAllVAllGatherGroupedMatmul, AllToAllVAllGatherGroupedMatmulAscend);
}  // namespace kernel
}  // namespace mindspore
