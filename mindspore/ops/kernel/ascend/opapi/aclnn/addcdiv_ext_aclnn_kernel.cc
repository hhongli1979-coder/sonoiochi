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
#include "mindspore/ops/kernel/ascend/opapi/aclnn/addcdiv_ext_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {

void AddcdivExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
    ScalarPtr value = nullptr;
    auto value_dtype_id = inputs[kIndex3]->dtype_id();
    switch (value_dtype_id)
    {
      case kNumberTypeInt64:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<int64_t>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeInt64, value);
        break;
      }
      case kNumberTypeFloat64:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<double>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeFloat64, value);
        break;
      }
      case kNumberTypeFloat32:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<float>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeFloat32, value);
        break;
      }
      case kNumberTypeFloat16:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<float16>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeFloat16, value);
        break;
      }
    }
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], value, outputs[kIndex0]);
}

bool AddcdivExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  ScalarPtr value = nullptr;
    auto value_dtype_id = inputs[kIndex0]->dtype_id();
    switch (value_dtype_id)
    {
      case kNumberTypeInt64:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<int64_t>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeInt64, value);
        break;
      }
      case kNumberTypeFloat64:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<double>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeFloat64, value);
        break;
      }
      case kNumberTypeFloat32:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<float>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeFloat32, value);
        break;
      }
      case kNumberTypeFloat16:{
        auto value_dtype_value = inputs[kIndex3]->GetValueWithCheck<float16>();
        MAKE_SCALAR(value_dtype_value, kNumberTypeFloat16, value);
        break;
      }
    }

  RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], value, outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AddcdivExt, AddcdivExtAscend);
}  // namespace kernel
}  // namespace mindspore

    