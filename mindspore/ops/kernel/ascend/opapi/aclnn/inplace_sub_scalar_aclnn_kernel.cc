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
#include "kernel/ascend/opapi/aclnn/inplace_sub_scalar_aclnn_kernel.h"
#include <vector>
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {

namespace {
bool IsBool(const KernelTensor *input) { return input->dtype_id() == kNumberTypeBool; }

bool IsFloat(const KernelTensor *input) {
  return input->dtype_id() >= kNumberTypeFloat && input->dtype_id() <= kNumberTypeBFloat16;
}
}  // namespace

void InplaceSubScalarAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                      const std::vector<KernelTensor *> &outputs) {
  auto alpha_dtype_id = inputs[kIndex2]->dtype_id();
  if (alpha_dtype_id == kNumberTypeBool && (!IsBool(inputs[kIndex0]) || !IsBool(inputs[kIndex1]))) {
    MS_EXCEPTION(TypeError) << "For InplaceSubScalar, Boolean alpha only supported for Boolean results.";
  }
  if (IsFloat(inputs[kIndex2]) && (!IsFloat(inputs[kIndex0]) || !IsFloat(inputs[kIndex1]))) {
    MS_EXCEPTION(TypeError)
      << "For InplaceSubScalar, For integral input tensors, argument alpha must not be a floating point number";
  }
  switch (alpha_dtype_id) {
    case kNumberTypeBool: {
      auto alpha_value = inputs[kIndex2]->GetValueWithCheck<bool>();
      MAKE_SCALAR(alpha_value, alpha_dtype_id, alpha_);
      break;
    }
    case kNumberTypeFloat32: {
      auto alpha_value = inputs[kIndex2]->GetValueWithCheck<float>();
      MAKE_SCALAR(alpha_value, alpha_dtype_id, alpha_);
      break;
    }
    case kNumberTypeFloat64: {
      auto alpha_value = inputs[kIndex2]->GetValueWithCheck<double>();
      MAKE_SCALAR(alpha_value, alpha_dtype_id, alpha_);
      break;
    }
    case kNumberTypeInt64: {
      auto alpha_value = inputs[kIndex2]->GetValueWithCheck<int64_t>();
      MAKE_SCALAR(alpha_value, alpha_dtype_id, alpha_);
      break;
    }
    default:
      MS_LOG(EXCEPTION) << "SubScalar only support bool, float32, float64 and int64, but got " << alpha_dtype_id;
  }
  other_ = transform::ConvertKernelTensor<ScalarPtr>(inputs[kIndex1]);
  GetWorkspaceForResize(inputs[kIndex0], other_, alpha_);
}

bool InplaceSubScalarAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                            const std::vector<KernelTensor *> &workspace,
                                            const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  RunOp(stream_ptr, workspace, inputs[kIndex0], other_, alpha_);
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(InplaceSubScalar, InplaceSubScalarAclnnKernelMod);
}  // namespace kernel
}  // namespace mindspore
