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
#include "kernel/ascend/opapi/aclnn/all_to_all_v_grouped_matmul_aclnn_kernel.h"
#include <string>
#include "include/common/utils/utils.h"
#include "plugin/device/ascend/acl_ir/op_api_util.h"
namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputGMMXIdx = 0;
constexpr size_t kInputGMMWeightIdx = 1;
constexpr size_t kInputExpertTokenNum = 2;
constexpr size_t kInputMMXIdx = 3;
constexpr size_t kInputMMWeightIdx = 4;

// offset idx
constexpr size_t kInputOffsetTransMMWeight = 1;
constexpr size_t kInputOffsetTransGMMWeight = 2;
constexpr size_t kInputOffsetRecvCounts = 3;
constexpr size_t kInputOffsetSendCounts = 4;
constexpr size_t kInputOffsetWorldSize = 5;
constexpr size_t kInputOffsetGroup = 6;
}  // namespace

void AllToAllVGroupedMatmulAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                    const std::vector<KernelTensor *> &outputs) {
  auto group_tensor = inputs.at(inputs.size() - kInputOffsetGroup);
  MS_EXCEPTION_IF_NULL(group_tensor);
  auto group = group_tensor->GetValueWithCheck<std::string>();
  group_ = mindspore::device::ascend::OpApiUtil::GetCommName(group);

  auto world_size_tensor = inputs.at(inputs.size() - kInputOffsetWorldSize);
  MS_EXCEPTION_IF_NULL(world_size_tensor);
  world_size_ = world_size_tensor->GetValueWithCheck<int64_t>();

  auto send_counts_tensor = inputs.at(inputs.size() - kInputOffsetSendCounts);
  MS_EXCEPTION_IF_NULL(send_counts_tensor);
  send_counts_ = send_counts_tensor->GetValueWithCheck<std::vector<int64_t>>();

  auto recv_counts_tensor = inputs.at(inputs.size() - kInputOffsetRecvCounts);
  MS_EXCEPTION_IF_NULL(recv_counts_tensor);
  recv_counts_ = recv_counts_tensor->GetValueWithCheck<std::vector<int64_t>>();

  auto transpose_gmm_weight_tensor = inputs.at(inputs.size() - kInputOffsetTransGMMWeight);
  MS_EXCEPTION_IF_NULL(transpose_gmm_weight_tensor);
  trans_gmm_weight_ = transpose_gmm_weight_tensor->GetValueWithCheck<bool>();

  auto transpose_mm_weight_tensor = inputs.at(inputs.size() - kInputOffsetTransMMWeight);
  MS_EXCEPTION_IF_NULL(transpose_mm_weight_tensor);
  trans_mm_weight_ = transpose_mm_weight_tensor->GetValueWithCheck<bool>();

  GetWorkspaceForResize(inputs[kInputGMMXIdx], inputs[kInputGMMWeightIdx], inputs[kInputExpertTokenNum],
                        inputs[kInputMMXIdx], inputs[kInputMMWeightIdx], group_, world_size_, send_counts_,
                        recv_counts_, trans_gmm_weight_, trans_mm_weight_, outputs);
}

bool AllToAllVGroupedMatmulAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &workspace,
                                          const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  RunOp(stream_ptr, workspace, inputs[kInputGMMXIdx], inputs[kInputGMMWeightIdx], inputs[kInputExpertTokenNum],
        inputs[kInputMMXIdx], inputs[kInputMMWeightIdx], group_, world_size_, send_counts_, recv_counts_,
        trans_gmm_weight_, trans_mm_weight_, outputs);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AllToAllVGroupedMatmul, AllToAllVGroupedMatmulAscend);
}  // namespace kernel
}  // namespace mindspore
