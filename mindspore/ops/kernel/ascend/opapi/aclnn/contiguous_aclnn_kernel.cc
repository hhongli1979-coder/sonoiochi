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
#include "kernel/ascend/opapi/aclnn/contiguous_aclnn_kernel.h"
#include "view/view_dtype_strides_calc.h"
#include "kernel/ascend/opapi/aclnn/view/view_utils.h"

namespace mindspore {
namespace kernel {

void UpdateOutputTensorInfo(const std::vector<KernelTensor *> &inputs,
                                              const std::vector<KernelTensor *> &outputs) {
  ops::OldTensorInfoPtr old_info = GetOldTensorInfo(outputs[kIndex0]);
  auto storage_offset = old_info->old_offset;
  auto shape = inputs[kIndex1]->GetValueWithCheck<std::vector<int64_t>>();
  auto new_strides = ops::GetOriStrides(shape);
  auto newStorageInfo = std::make_shared<TensorStorageInfo>(
    shape, new_strides, storage_offset, old_info->ori_shape, old_info->ori_strides, ops::IsContiguous(shape, new_strides));
  MS_LOG(WARNING) << "liuzihan debug transpose view new tensor info " << newStorageInfo->ToString();
  outputs[kIndex0]->set_tensor_storage_info(newStorageInfo);
}

void ContiguousAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  MS_LOG(WARNING) << "liuzihan debug contiguous call";
  ops::OldTensorInfoPtr old_info = GetOldTensorInfo(outputs[kIndex0]);
  MS_LOG(WARNING) << "liuzihan debug ccontiguous output strides " << old_info->ori_strides[0] << " " << old_info->ori_strides[1];
  ops::OldTensorInfoPtr input_info = GetOldTensorInfo(inputs[kIndex0]);
  MS_LOG(WARNING) << "liuzihan debug ccontiguous input strides " << input_info->ori_strides[0] << " " << input_info->ori_strides[1];

  GetWorkspaceForResize(outputs[kIndex0], inputs[kIndex0]);
}

bool ContiguousAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  ops::OldTensorInfoPtr old_info = GetOldTensorInfo(outputs[kIndex0]);
  MS_LOG(WARNING) << "liuzihan debug launch ccontiguous output strides " << old_info->ori_strides[0] << " " << old_info->ori_strides[1];
  ops::OldTensorInfoPtr input_info = GetOldTensorInfo(inputs[kIndex0]);
  MS_LOG(WARNING) << "liuzihan debug launch ccontiguous input strides " << input_info->ori_strides[0] << " " << input_info->ori_strides[1];

  RunOp(stream_ptr, workspace, outputs[kIndex0], inputs[kIndex0]);
  // UpdateOutputTensorInfo(inputs, outputs);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(Contiguous, ContiguousAscend);
}  // namespace kernel
}  // namespace mindspore
