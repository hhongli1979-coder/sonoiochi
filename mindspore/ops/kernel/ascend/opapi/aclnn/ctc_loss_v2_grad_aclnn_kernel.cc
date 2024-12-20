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
#include "mindspore/ops/kernel/ascend/opapi/aclnn/ctc_loss_v2_grad_aclnn_kernel.h"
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
using namespace mindspore::transform;
namespace {
std::vector<int64_t> ConvertToInt64Vector(KernelTensor *input_tensor) {
  auto dtype_id = input_tensor->dtype_id();
  std::vector<int64_t> convertedIndex;

  switch (dtype_id) {
    case kNumberTypeInt64: {
      auto index = ConvertKernelTensor<std::vector<int64_t>>(input_tensor);
      convertedIndex.assign(index.begin(), index.end());
      break;
    }
    case kNumberTypeInt32: {
      auto index = ConvertKernelTensor<std::vector<int32_t>>(input_tensor);
      convertedIndex.assign(index.begin(), index.end());
      break;
    }
    case kNumberTypeInt16: {
      auto index = ConvertKernelTensor<std::vector<int16_t>>(input_tensor);
      convertedIndex.assign(index.begin(), index.end());
      break;
    }
    case kNumberTypeInt8: {
      auto index = ConvertKernelTensor<std::vector<int8_t>>(input_tensor);
      convertedIndex.assign(index.begin(), index.end());
      break;
    }
    case kNumberTypeUInt8: {
      auto index = ConvertKernelTensor<std::vector<uint8_t>>(input_tensor);
      convertedIndex.assign(index.begin(), index.end());
      break;
    }
    default:
      MS_LOG(EXCEPTION) << "ConvertToInt64Vector only supports int32, int64, int16, int8, and uint8, but got "
                        << TypeIdToString(dtype_id);
  }

  return convertedIndex;
}
}  // namespace

void CTCLossV2GradAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &outputs) {
  std::vector<int64_t> inputLengths_vector = ConvertToInt64Vector(inputs[kIndex3]);
  std::vector<int64_t> targetlengths_vector = ConvertToInt64Vector(inputs[kIndex4]);
  auto blank_ = ConvertKernelTensor<int64_t>(inputs[kIndex7]);
  auto reduction_ = ConvertKernelTensor<int64_t>(inputs[kIndex8]);
  auto zeroInfinity_ = ConvertKernelTensor<bool>(inputs[kIndex9]);

  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputLengths_vector, targetlengths_vector,
                        inputs[kIndex5], inputs[kIndex6], blank_, reduction_, zeroInfinity_, outputs[kIndex0]);
}

bool CTCLossV2GradAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &workspace,
                                 const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  std::vector<int64_t> inputLengths_vector = ConvertToInt64Vector(inputs[kIndex3]);
  std::vector<int64_t> targetlengths_vector = ConvertToInt64Vector(inputs[kIndex4]);

  RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputLengths_vector, targetlengths_vector,
        inputs[kIndex5], inputs[kIndex6], blank_, zeroInfinity_, outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(CTCLossV2Grad, CTCLossV2GradAscend);
}  // namespace kernel
}  // namespace mindspore
