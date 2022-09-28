/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/sparse_slice_grad_cpu_kernel.h"
#include <algorithm>
#include <complex>
#include <map>
#include <utility>
#include <string>
#include "kernel/common_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/eigen/eigen_common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kIndicesShapeSize = 2;
constexpr size_t kValuesShapeSize = 1;
constexpr size_t kInputsNum = 4;
constexpr size_t kOutputsNum = 1;
constexpr char kKernelName[] = "SparseSliceGrad";
}  // namespace

void SparseSliceGradCpuKernelMod::CheckParam(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputsNum, kKernelName);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputsNum, kKernelName);
}

void SparseSliceGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  CheckParam(kernel_node);

  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  auto backprop_val_grad_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  if (backprop_val_grad_shape.size() != kValuesShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', it requires 'brackprop_val_gard' must be a " << kValuesShapeSize
                      << "-D Tensor, but got " << backprop_val_grad_shape.size() << "-D";
  }
  auto indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  if (indices_shape.size() != kIndicesShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', it requires 'indices' must be a " << kIndicesShapeSize
                      << "-D Tensor, but got " << indices_shape.size() << "-D";
  }
  auto start_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 2);
  if (start_shape.size() != kValuesShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', it requires 'start' must be a " << kValuesShapeSize
                      << "-D Tensor, but got " << start_shape.size() << "-D";
  }
  auto new_indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 3);
  if (new_indices_shape.size() != kIndicesShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', it requires 'new_indices' must be a " << kIndicesShapeSize
                      << "-D Tensor, but got " << new_indices_shape.size() << "-D";
  }
  if (AnfAlgo::IsShapesDynamic({backprop_val_grad_shape, indices_shape})) {
    return;
  }
  if (backprop_val_grad_shape.size() != 1 || backprop_val_grad_shape[0] != new_indices_shape[0]) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', it requires 'backprop_val_grad' must be a 1-D Tensor and the first dimension length "
                         "must be equal to the first length of 'new_indices', but got 'backprop_val_grad' shape: "
                      << Vector2Str(backprop_val_grad_shape)
                      << " and 'new_indices' shape: " << Vector2Str(new_indices_shape);
  }
  indices_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex1);
  if (indices_dtype_ != kNumberTypeInt64) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dtype of 'indices' must be int64 but got "
                  << TypeIdToType(indices_dtype_)->ToString();
  }
  new_indices_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex3);
  if (new_indices_dtype_ != kNumberTypeInt64) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dtype of 'new_indices' must be int64 but got "
                  << TypeIdToType(new_indices_dtype_)->ToString();
  }
  start_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex2);
  if (start_dtype_ != kNumberTypeInt64) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dtype of 'start' must be int64 but got "
                  << TypeIdToType(start_dtype_)->ToString();
  }
  backprop_grad_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex0);
  brackprop_val_gard_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, kIndex0);
  indices_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kIndex1);
  start_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kIndex2);
  new_indices_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kIndex3);
  indices_num_ = indices_shape_[1];
  new_indices_num_ = brackprop_val_gard_shape_[1];
}

bool SparseSliceGradCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs) {
  switch (backprop_grad_dtype_) {
    case kNumberTypeUInt8: {
      LaunchKernel<uint8_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt8: {
      LaunchKernel<int8_t>(inputs, outputs);
      break;
    }
    case kNumberTypeUInt16: {
      LaunchKernel<uint16_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt16: {
      LaunchKernel<int16_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt32: {
      LaunchKernel<int32_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt64: {
      LaunchKernel<int64_t>(inputs, outputs);
      break;
    }
    case kNumberTypeFloat16: {
      LaunchKernel<float16>(inputs, outputs);
      break;
    }
    case kNumberTypeFloat32: {
      LaunchKernel<float>(inputs, outputs);
      break;
    }
    case kNumberTypeFloat64: {
      LaunchKernel<double>(inputs, outputs);
      break;
    }
    case kNumberTypeComplex64: {
      LaunchKernel<std::complex<float>>(inputs, outputs);
      break;
    }
    case kNumberTypeComplex128: {
      LaunchKernel<std::complex<double>>(inputs, outputs);
      break;
    }
    default: {
      MS_EXCEPTION(TypeError) << "For SparseSliceGrad, the output dtype error.";
    }
  }
  return true;
}

template <typename T>
void SparseSliceGradCpuKernelMod::GradCompute(T *backprop_val_grad, int64_t *indices, int64_t *start,
                                              int64_t *new_indices, T *y_grad) {
  const int64_t input_nnz = indices_shape_[0];
  auto *y_grad_vec = static_cast<T *>(y_grad);
  memset(y_grad_vec, 0, sizeof(T) * input_nnz);
  auto *backprop_val_grad_vec = static_cast<T *>(backprop_val_grad);
  const auto indices_mat = (EigenTensor(indices_shape_, indices)).matrix<int64_t>();
  const auto new_indices_mat = (EigenTensor(new_indices_shape_, new_indices)).matrix<int64_t>();
  EigenTensor start_ET(start_shape_, start);
  const auto start_flat = start_ET.flat<int64_t>();
  int64_t j = 0;
  const int num_dims = indices_shape_[1];
  for (int64_t i = 0; i < input_nnz && j < brackprop_val_gard_shape_[0]; ++i) {
    bool is_same = true;
    for (int d = 0; d < num_dims; ++d) {
      const int64_t indices_value = indices_mat(i, d);
      const int64_t new_indices_value = new_indices_mat(j, d);
      const int64_t offset = start_flat(d);
      if (indices_value != new_indices_value + offset) {
        is_same = false;
        break;
      }
    }
    if (is_same) {
      y_grad_vec[i] = *(backprop_val_grad_vec + j);
      ++j;
    }
  }
}

template <typename T>
void SparseSliceGradCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                               const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputsNum, kernel_name_);
  auto backprop_val_grad_addr = static_cast<T *>(inputs[0]->addr);
  auto indices_addr = static_cast<int64_t *>(inputs[1]->addr);
  auto start_addr = static_cast<int64_t *>(inputs[2]->addr);
  auto new_indices_addr = static_cast<int64_t *>(inputs[3]->addr);
  auto y_grad_addr = static_cast<T *>(outputs[0]->addr);

  GradCompute<T>(backprop_val_grad_addr, indices_addr, start_addr, new_indices_addr, y_grad_addr);
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseSliceGrad, SparseSliceGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
