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
#include "mindspore/ops/kernel/ascend/opapi/aclnn/ctc_loss_grad_ext_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

using namespace mindspore::transform;

namespace mindspore {
namespace kernel {
void CTCLossGradExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &outputs) {
  const auto inputLengths_vector = inputs[kIndex3]->GetOptionalValueWithCheck<std::vector<int64_t>>();
  if (inputLengths_vector.has_value()) {
    inputLengths_vector_ = inputLengths_vector.value();
  } else {
    inputLengths_vector_ = std::vector<int64_t>{};
  }
  const auto targetLengths_vector = inputs[kIndex4]->GetOptionalValueWithCheck<std::vector<int64_t>>();
  if (targetLengths_vector.has_value()) {
    targetLengths_vector_ = targetLengths_vector.value();
  } else {
    targetLengths_vector_ = std::vector<int64_t>{};
  }
  auto blank = transform::ConvertKernelTensor<int64_t>(inputs[kIndex7]);
  auto zeroInfinity = transform::ConvertKernelTensor<bool>(inputs[kIndex9]);

  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputLengths_vector_, targetLengths_vector_,
                        inputs[kIndex5], inputs[kIndex6], blank, zeroInfinity, outputs[kIndex0]);
}

bool CTCLossGradExtAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &workspace,
                                 const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto blank = transform::ConvertKernelTensor<int64_t>(inputs[kIndex7]);
  auto zeroInfinity = transform::ConvertKernelTensor<bool>(inputs[kIndex9]);
  RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputLengths_vector_,
        targetLengths_vector_, inputs[kIndex5], inputs[kIndex6], blank, zeroInfinity, outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(CTCLossGradExt, CTCLossGradExtAscend);
}  // namespace kernel
}  // namespace mindspore
