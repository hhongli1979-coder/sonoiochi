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
#include "kernel/ascend/opapi/aclnn/matmul_reduce_scatter_aclnn_kernel.h"
#include "mindspore/ccsrc/transform/acl_ir/op_api_util.h"
#include "mindspore/ops/common/index_enum.h"

namespace mindspore {
namespace kernel {
void MatmulReduceScatterAscend::InitializeInputs(const std::vector<KernelTensor *> &inputs) {
  trans_input_ = inputs[mindspore::ops::common::kMatmulReduceScatterInputTransInputIndex]->GetValueWithCheck<bool>();
  trans_x2_ = inputs[mindspore::ops::common::kMatmulReduceScatterInputTransX2Index]->GetValueWithCheck<bool>();
  input_ =
    std::pair<KernelTensor *, bool>(inputs[mindspore::ops::common::kMatmulReduceScatterInputInputIndex], trans_input_);
  x2_ = std::pair<KernelTensor *, bool>(inputs[mindspore::ops::common::kMatmulReduceScatterInputX2Index], trans_x2_);
  group_ = inputs[mindspore::ops::common::kMatmulReduceScatterInputGroupIndex]->GetValueWithCheck<std::string>();
  hccl_inner_comm_name_ = mindspore::transform::OpApiUtil::GetCommName(group_);
  reduce_op_ = inputs[mindspore::ops::common::kMatmulReduceScatterInputReduceOpIndex]->GetValueWithCheck<std::string>();
  comm_turn_ = inputs[mindspore::ops::common::kMatmulReduceScatterInputCommTurnIndex]->GetValueWithCheck<int64_t>();
}

void MatmulReduceScatterAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);
  InitializeInputs(inputs);
  GetWorkspaceForResize(input_, x2_, nullptr, hccl_inner_comm_name_, reduce_op_, comm_turn_, stream_mode_,
                        outputs[mindspore::ops::common::kMatmulReduceScatterOutputYIndex]);
}

bool MatmulReduceScatterAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &workspace,
                                       const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // The following two lines are nessisary; deleting them will cause an error: "Sync default stream failed."
  input_.first = inputs[mindspore::ops::common::kMatmulReduceScatterInputInputIndex];
  x2_.first = inputs[mindspore::ops::common::kMatmulReduceScatterInputX2Index];
  RunOp(stream_ptr, workspace, input_, x2_, nullptr, hccl_inner_comm_name_, reduce_op_, comm_turn_, stream_mode_,
        outputs[mindspore::ops::common::kMatmulReduceScatterOutputYIndex]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(MatmulReduceScatter, MatmulReduceScatterAscend);
}  // namespace kernel
}  // namespace mindspore
