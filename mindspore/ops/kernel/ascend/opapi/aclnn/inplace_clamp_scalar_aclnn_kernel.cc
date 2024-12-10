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
#include "kernel/ascend/opapi/aclnn/inplace_clamp_scalar_aclnn_kernel.h"
#include <vector>
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {

void InplaceClampScalarAclnnKernelMod::GetScalarVal(TypeId dtype_id, KernelTensor *input) {
  switch (dtype_id) {
    case kNumberTypeInt64: {
      value_i_ = transform::ConvertKernelTensor<int64_t>(input);
      break;
    }
    case kNumberTypeInt32: {
      value_i_ = static_cast<int64_t>(transform::ConvertKernelTensor<int32_t>(input));
      break;
    }
    case kNumberTypeInt16: {
      value_i_ = static_cast<int64_t>(transform::ConvertKernelTensor<int16_t>(input));
      break;
    }
    case kNumberTypeInt8: {
      value_i_ = static_cast<int64_t>(transform::ConvertKernelTensor<int8_t>(input));
      break;
    }
    case kNumberTypeUInt8: {
      value_i_ = static_cast<int64_t>(transform::ConvertKernelTensor<uint8_t>(input));
      break;
    }
    case kNumberTypeFloat64: {
      value_d_ = static_cast<double>(transform::ConvertKernelTensor<double>(input));
      break;
    }
    case kNumberTypeFloat16: {
      value_d_ = static_cast<double>(transform::ConvertKernelTensor<int16_t>(input));
      break;
    }
    default:
      value_d_ = static_cast<double>(transform::ConvertKernelTensor<float>(input));
      break;
  }
}

void InplaceClampScalarAclnnKernelMod::CreateScalarByInputs(const std::vector<KernelTensor *> &inputs) {
  auto dtype_id = inputs[kIndex0]->dtype_id();
  auto min_dtype_id = inputs[kIndex1]->dtype_id();
  auto max_dtype_id = inputs[kIndex2]->dtype_id();
  value_i_ = 0;
  value_d_ = 0;
  GetScalarVal(min_dtype_id, inputs[kIndex1]);
  if (value_i_ == 0) {
    MAKE_SCALAR(value_d_, dtype_id, min_);
  } else {
    MAKE_SCALAR(value_i_, dtype_id, min_);
  }
  value_i_ = 0;
  value_d_ = 0;
  GetScalarVal(max_dtype_id, inputs[kIndex1]);
  if (value_i_ == 0) {
    MAKE_SCALAR(value_d_, dtype_id, max_);
  } else {
    MAKE_SCALAR(value_i_, dtype_id, max_);
  }
}

void InplaceClampScalarAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                        const std::vector<KernelTensor *> &outputs) {
  CreateScalarByInputs(inputs);
  GetWorkspaceForResize(inputs[kIndex0], min_, max_, inputs[kIndex0]);
}

bool InplaceClampScalarAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                              const std::vector<KernelTensor *> &workspace,
                                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  RunOp(stream_ptr, workspace, inputs[kIndex0], min_, max_, inputs[kIndex0]);
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(InplaceClampScalar, InplaceClampScalarAclnnKernelMod);
}  // namespace kernel
}  // namespace mindspore
