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
#include "plugin/device/ascend/kernel/opapi/aclnn/transpose_aclnn_kernel.h"
#include "ops/view/view_strides_calculator.h"

namespace mindspore {
namespace kernel {
namespace {
void GetPermValue(const std::vector<int64_t> &perm, std::vector<int64_t> *input_perm) {
  input_perm->clear();
  for (size_t j = 0; j < perm.size(); j++) {
    auto p = (perm[j] >= 0) ? perm[j] : (perm.size() + perm[j]);
    if (p < 0) {
      MS_LOG(EXCEPTION) << "the perm value must be in [-" << perm.size() << ", " << (perm.size() - 1) << "], but got "
                        << perm;
    }
    input_perm->push_back(p);
  }
}

// TODO :override form view_strides_calculator.h  consider move it to common
ops::OldTensorInfoPtr GetOldTensorInfo(const KernelTensor *tensor) {
  if (tensor->storage_info() == nullptr) {
    auto old_strides = ops::GetOriStrides(tensor->GetShapeVector());
    return std::make_shared<ops::OldTensorInfo>(tensor->GetShapeVector(), old_strides, tensor->GetShapeVector(),
                                                old_strides, 0);
  } else {
    auto storage_info = tensor->storage_info();
    return std::make_shared<ops::OldTensorInfo>(storage_info->shape, storage_info->strides, storage_info->ori_shape,
                                                storage_info->ori_strides, storage_info->storage_offset);
  }
}
}  // namespace

bool TransposeAscend::StridesCalc(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  auto perm = inputs[kIndex1]->GetValueWithCheck<std::vector<int64_t>>();
  std::vector<int64_t> input_perm;
  GetPermValue(perm, &input_perm);
  auto input = inputs[kIndex0];
  auto old_tensor_info = GetOldTensorInfo(input);
  auto old_shape = old_tensor_info->old_shape;
  auto old_strides = old_tensor_info->old_strides;
  auto old_storage_offset = old_tensor_info->old_offset;
  auto &dims = input_perm;
  const auto ndim = old_shape.size();
  if (ndim != dims.size()) {
    return false;
  }

  ShapeVector new_shape(ndim);
  std::vector<int64_t> new_strides(ndim);
  std::vector<bool> seen_dims(ndim, false);

  for (size_t i = 0; i < ndim; i++) {
    const auto wrap_dim = ops::DynamicDimWrap(dims[i], ndim);
    if (seen_dims[wrap_dim]) {
      return false;
    }
    seen_dims[wrap_dim] = true;
    new_shape[i] = old_shape[wrap_dim];
    new_strides[i] = old_strides[wrap_dim];
  }

  bool is_contiguouts = ops::IsContiguous(new_shape, new_strides);
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, old_storage_offset, old_tensor_info->ori_shape,
                                        old_tensor_info->ori_strides, is_contiguouts);
  outputs[kIndex0]->set_storage_info(new_storage_info);
  return true;
}

bool TransposeAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  bool ret = this->StridesCalc(inputs, outputs);
  return ret;
}

MS_ACLLNN_KERNEL_FACTORY_REG(Transpose, TransposeAscend);
}  // namespace kernel
}  // namespace mindspore
