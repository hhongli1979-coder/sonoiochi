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
#include "plugin/device/ascend/kernel/opapi/aclnn/view/strided_slice_view.h"

#include "mindspore/core/ops/view/stridedslice_strides_calc.h"
#include "mindspore/core/ops/view/view_strides_calculator.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace kernel {

ops::OldTensorInfoPtr GetOldTensorInfo(const KernelTensor *tensor) {
  if (tensor->tensor_storage_info() == nullptr) {
    auto old_strides = ops::GetOriStrides(tensor->GetShapeVector());
    return std::make_shared<ops::OldTensorInfo>(tensor->GetShapeVector(), old_strides, tensor->GetShapeVector(),
                                                old_strides, 0);
  } else {
    auto storage_info = tensor->tensor_storage_info();
    return std::make_shared<ops::OldTensorInfo>(storage_info->shape, storage_info->strides, storage_info->ori_shape,
                                                storage_info->ori_strides, storage_info->storage_offset);
  }
}

void StridedSliceView::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {}

bool StridedSliceView::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  ops::OldTensorInfoPtr old_info = GetOldTensorInfo(inputs[kIndex0]);
  auto begin = inputs[kIndex1]->GetValueWithCheck<std::vector<int64_t>>();
  auto end = inputs[kIndex2]->GetValueWithCheck<std::vector<int64_t>>();
  auto step = inputs[kIndex3]->GetValueWithCheck<std::vector<int64_t>>();
  if (IsDynamic(step) || begin.size() != end.size() || begin.size() != step.size() || ops::HasZero(step)) {
    return true;
  }
  auto shape = inputs[kIndex0]->GetShapeVector();
  auto size = shape.size();
  auto new_info = ops::StridesCalc(old_info, size, &shape, &begin, &end, &step);
  outputs[kIndex0]->set_tensor_storage_info(new_info[0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(StridedSliceView, StridedSliceView);
}  // namespace kernel
}  // namespace mindspore
