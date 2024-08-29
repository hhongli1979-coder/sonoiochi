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
#include <cstdint>
#include <string>
#include "include/common/utils/utils.h"
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "kernel/ascend/opapi/aclnn/all_to_all_all_gather_batchmatmul_aclnn_kernel.cc"
namespace mindspore {
namespace kernel {
void AlltoAllAllGatherBatchMatmulAscend::InitializeCommunicationAttributes() {
  group_ep_ = GetRequiredAttr<std::string>(kAttrGroupEp);
  group_tp_ = GetRequiredAttr<std::string>(kAttrGroupTp);
  hccl_inner_comm_ep_name_ = GetCommName(group_ep_);
  hccl_inner_comm_tp_name_ = GetCommName(group_tp_);
  ep_world_size_ = GetRequiredAttr<int64_t>(kAttrEpWorldSize);
  tp_world_size_ = GetRequiredAttr<int64_t>(kAttrTpWorldSize);
  x_shard_type_ = GetRequiredAttr<int64_t>(kAttrXShardType);
  act_type_ = GetRequiredAttr<int64_t>(kAttrActType);
  transpose_weight_ = GetRequiredAttr<bool>(kAttrTransposeWeight);
}

void AlltoAllAllGatherBatchMatmulAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                          const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);

  InitializeCommunicationAttributes();

  // support weight transposition
  input_x_ = std::pair<KernelTensor *, bool>(inputs[kIndex0], false);
  input_weight_ = std::pair<KernelTensor *, bool>(inputs[kIndex1], transpose_weight_);
  GetWorkSpaceForResize(input_x_, input_weight_, nullptr, hccl_inner_comm_ep_name_, hccl_inner_comm_tp_name_,
                        ep_world_size_, tp_world_size_, x_shard_type_, act_type_, stream_mode_,
                        outputs[kIndex0], outputs[kIndex1], outputs[kIndex2]);
}

bool AlltoAllAllGatherBatchMatmulAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                                const std::vector<KernelTensor *> &workspace,
                                                const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);

  input_x_.first = inputs[kIndex0];
  input_weight_.first = inputs[kIndex1];
  RunOp(stream_ptr, workspace, input_x_, input_weight_, nullptr, hccl_inner_comm_ep_name_, hccl_inner_comm_tp_name_,
        ep_world_size_, tp_world_size_, x_shard_type_, act_type_, stream_mode_,
        outputs[kIndex0], outputs[kIndex1], outputs[kIndex2]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AlltoAllAllGatherBatchMatmul, AlltoAllAllGatherBatchMatmulAscend);
}  // namespace kernel
}  // namespace mindspore
/*
1. #include部分相比于allgathermatmul，少一个，确认下是否需要补充
2. 两个函数注意是否与接口对齐
3. 输入是否调用std::pair
*/