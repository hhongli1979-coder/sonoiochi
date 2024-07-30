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
#include "plugin/device/ascend/kernel/opapi/aclnn/matmul_all_reduce_aclnn_kernel.h"
namespace mindspore {
namespace kernel {
void MatMulAllReduceAscend::InitializeCommonAttributes() {
  trans_a_ = GetRequiredAttr<bool>(kAttrIsTransA);
  trans_b_ = GetRequiredAttr<bool>(kAttrIsTransB);
  group_ = GetRequiredAttr<std::string>(kAttrGroup);
  hccl_inner_comm_name_ = GetCommName(group_);
  comm_turn_ = GetRequiredAttr<int64_t>(kAttrCommTurn);
  reduce_op_ = GetRequiredAttr<std::string>(kAttrReduceOp);
  if (comm_turn_ != 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', comm_turn must be 0, but got " << comm_turn_;
  }
}

void MatMulAllReduceAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);

  auto shape_a = inputs[kIndex0]->GetShapeVector();
  auto shape_b = inputs[kIndex1]->GetShapeVector();
  bool is_shape_a_valid = (shape_a.size() == kIndex2 || shape_a.size() == kIndex3);
  bool is_shape_b_valid = (shape_b.size() == kIndex2);
  if (!is_shape_a_valid || !is_shape_b_valid) {
    MS_LOG(EXCEPTION) << "X1 can be 2D or 3D, X2 must be 2D, but got X1 shape: " << shape_a
                      << ", X2 shape: " << shape_b;
  }
  InitializeCommonAttributes();
  // Support B matrix transposition
  input_a_ = std::pair<KernelTensor *, bool>(inputs[kIndex0], trans_a_);
  input_b_ = std::pair<KernelTensor *, bool>(inputs[kIndex1], trans_b_);
  GetWorkspaceForResize(input_a_, input_b_, bias_, hccl_inner_comm_name_, reduce_op_, comm_turn_, stream_mode_,
                        outputs[kIndex0]);
}

bool MatMulAllReduceAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &workspace,
                                   const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);

  input_a_.first = inputs[kIndex0];
  input_b_.first = inputs[kIndex1];
  ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, input_a_, input_b_, bias_, hccl_inner_comm_name_, reduce_op_,
                                      comm_turn_, stream_mode_, outputs[kIndex0]));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(MatMulAllReduce, MatMulAllReduceAscend);
}  // namespace kernel
}  // namespace mindspore
