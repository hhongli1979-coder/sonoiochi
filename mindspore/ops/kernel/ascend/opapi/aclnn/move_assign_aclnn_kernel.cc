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
#include "kernel/ascend/opapi/aclnn/move_assign_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "transform/graph_ir/op_adapter_base.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
void MoveAssignAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1]);
}

bool MoveAssignAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto to = transform::ConvertKernelTensor<int64_t>(inputs[kIndex2]);
  if (to == kToAscend) {
    // Map input host to device
    // auto right_value_addr = map_function(inputs[kIndex0])
    // auto left_value_addr = map_function(inputs[kIndex1])
  } else if (to == kToCpu) {
    // Map output device to host
    // auto right_value_addr = map_function(inputs[kIndex0])
    // auto left_value_addr = map_function(inputs[kIndex1])
  }
//  RunOp(stream_ptr, workspace, right_value_addr, left_value_addr);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(MoveAssign, MoveAssignAscend);
}  // namespace kernel
}  // namespace mindspore
