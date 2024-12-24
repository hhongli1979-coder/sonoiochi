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
#include "mindspore/ops/kernel/ascend/opapi/aclnn/ctc_loss_ext_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "mindspore/ccsrc/transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "transform/acl_ir/acl_helper.h"

// using namespace mindspore::transform;

namespace mindspore {
namespace kernel {
void CTCLossExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  // MS_LOG(ERROR) << "Start aclnn workspace resize+++++++++++++++++++" ;
  auto blank = transform::ConvertKernelTensor<int64_t>(inputs[kIndex4]);
  auto zeroInfinity = transform::ConvertKernelTensor<bool>(inputs[kIndex6]);
  const auto inputLengths_vector = inputs[kIndex2]->GetOptionalValueWithCheck<std::vector<int64_t>>();
  if (inputLengths_vector.has_value()) {
    inputLengths_vector_ = inputLengths_vector.value();
  } else {
    inputLengths_vector_ = std::vector<int64_t>{};
  }
  const auto targetLengths_vector = inputs[kIndex3]->GetOptionalValueWithCheck<std::vector<int64_t>>();
  if (targetLengths_vector.has_value()) {
    targetLengths_vector_ = targetLengths_vector.value();
  } else {
    targetLengths_vector_ = std::vector<int64_t>{};
  }
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputLengths_vector_, targetLengths_vector_, blank,
                        zeroInfinity, outputs[kIndex0], outputs[kIndex1]);
  // MS_LOG(ERROR) << "End aclnn workspace resize+++++++++++++++++++" ;
}

bool CTCLossExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  // MS_LOG(ERROR) << "Start CTCLossExtAscend::Launch+++++++++++++++++++" ;  
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto blank = transform::ConvertKernelTensor<int64_t>(inputs[kIndex4]);
  auto zeroInfinity = transform::ConvertKernelTensor<bool>(inputs[kIndex6]);
  RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], inputLengths_vector_, targetLengths_vector_, blank,
        zeroInfinity, outputs[kIndex0], outputs[kIndex1]);
  // MS_LOG(ERROR) << "End CTCLossExtAscend::Launch+++++++++++++++++++" ;   
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(CTCLossExt, CTCLossExtAscend);
}  // namespace kernel
}  // namespace mindspore
