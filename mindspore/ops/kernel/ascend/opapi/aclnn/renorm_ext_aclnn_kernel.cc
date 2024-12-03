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
#include "kernel/ascend/opapi/aclnn/renorm_ext_aclnn_kernel.h"
#include <vector>
#include <memory>
#include <functional>
#include <limits>

#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "kernel/ascend/acl_ir/op_api_convert.h"

namespace mindspore {
namespace kernel {

void RenormExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  const auto &input_shape = inputs[kIndex0]->GetShapeVector();
  auto p = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex1]);
  dim_ = device::ascend::ConvertKernelTensor<int64_t>(inputs[kIndex2]);
  auto maxnorm = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex3]);

  int64_t tensor_dim = input_shape.size();
  if (tensor_dim <= 0) {
    tensor_dim = 1;
  }
  if (dim_ < 0) {
    dim_ += tensor_dim;
  }
  GetWorkspaceForResize(inputs[kIndex0], p, dim_, maxnorm, outputs[kIndex0]);
}

bool RenormExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto p = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex1]);
  auto maxnorm = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex3]);

  RunOp(stream_ptr, workspace, inputs[kIndex0], p, dim_, maxnorm, outputs[kIndex0]);

  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(RenormExt, RenormExtAscend);
}  // namespace kernel
}  // namespace mindspore
