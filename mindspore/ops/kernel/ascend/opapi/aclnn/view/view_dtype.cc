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
#include "kernel/ascend/opapi/aclnn/view/view_dtype.h"

#include "kernel/ascend/opapi/aclnn/view/view_utils.h"
#include "mindspore/ops/view/view_dtype_strides_calc.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace kernel {

void ViewDtypeAscend::UpdateOutputTensorInfo(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &outputs) {
  MS_LOG(WARNING) << "liuzihan debug view aclnn";
  auto input_tensor = inputs[kIndex0];
  ops::OldTensorInfoPtr old_info = GetOldTensorInfo(input_tensor);
  auto ori_dtype = input_tensor->dtype_id();
  auto target_dtype = static_cast<TypeId>(inputs[kIndex1]->GetValueWithCheck<int64_t>());
  info_ = ops::ViewDtypeStridesCalc(old_info, ori_dtype, target_dtype);
  auto old_tensor_info = TensorStorageInfo(old_info->old_shape, old_info->old_strides, old_info->ori_shape, old_info->ori_strides, true);
  MS_LOG(WARNING) << "liuzihan debug old tensor info " << old_tensor_info.ToString();

  MS_LOG(WARNING) << "liuzihan debug new tensor info " << info_[0]->ToString();
  outputs[kIndex0]->set_tensor_storage_info(info_[0]);
  GEN_EXECUTOR_FOR_VIEW(op_type_, inputs, outputs);
}

void ViewDtypeAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  UpdateOutputTensorInfo(inputs, outputs);
}

bool ViewDtypeAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                           const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(ViewDtype, ViewDtypeAscend);
}  // namespace kernel
}  // namespace mindspore
