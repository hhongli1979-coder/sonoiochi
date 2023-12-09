/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/kernel/opapi/aclnn/argmaxwithvalue_aclnn_kernel.h"
#include <utility>

namespace mindspore {
namespace kernel {
void ArgMaxWithValueAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                     const std::vector<KernelTensor *> &outputs) {
  const auto &attrs = primitive()->attrs();
  axis_ = GetValue<int64_t>(attrs.at("axis"));
  keepDim_ = GetValue<bool>(attrs.at("keep_dims"));
  auto return_value = GEN_EXECUTOR(op_type_, inputs[0], axis_, keepDim_, outputs[kIndex1], outputs[kIndex0]);
  UpdateWorkspace(return_value);
}

bool ArgMaxWithValueAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &workspace,
                                           const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  ParseGenExecutor(GEN_EXECUTOR(op_type_, inputs[0], axis_, keepDim_, outputs[kIndex1], outputs[kIndex0]));
  RunOp(stream_ptr, workspace);
  return true;
}

// Cannot exit normally.
// MS_ACLLNN_KERNEL_FACTORY_REG(ArgMaxWithValue, ArgMaxWithValueAclnnKernelMod);
}  // namespace kernel
}  // namespace mindspore
