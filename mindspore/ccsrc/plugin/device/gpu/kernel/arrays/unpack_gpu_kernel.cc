/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/arrays/unpack_gpu_kernel.h"
#include <algorithm>
#include "kernel/common_utils.h"
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/hal/device/gpu_common.h"

namespace mindspore {
namespace kernel {
template <typename T>
using Complex = mindspore::utils::Complex<T>;
bool UnpackFwdGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  constexpr size_t input_num = 3;
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), input_num, kernel_name_);
  if (kernel_name_ != prim::kPrimStack->name()) {
    MS_LOG(ERROR) << "For 'Stack', the kernel name must be 'Stack', but got " << kernel_name_;
    return false;
  }
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For 'Stack', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  input_type_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).dtype);
  kernel_func_ = func_list_[index].second;
  return true;
}

int UnpackFwdGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }

  input_num_ = inputs.size() - 2;
  axis_ = inputs[input_num_]->GetValueWithCheck<int64_t>();
  auto input_shape = inputs[kIndex0]->GetDeviceShapeVector();
  if (axis_ < 0) {
    axis_ += SizeToInt(input_shape.size());
  }
  output_num_ = input_shape[axis_];
  outputs_host_.resize(output_num_);

  for (size_t i = 0; i < output_num_; i++) {
    size_t _size = 1;
    auto _shape = outputs[i]->GetDeviceShapeVector();
    is_null_input_ = CHECK_SHAPE_NULL(_shape, kernel_name_, "output");
    if (is_null_input_) {
      return KRET_OK;
    }
    for (size_t j = 0; j < _shape.size(); j++) {
      _size *= static_cast<size_t>(_shape[j]);
    }
    output_size_list_.push_back(_size * input_type_size_);
  }
  workspace_size_list_.push_back(sizeof(void *) * output_num_);

  is_null_input_ = CHECK_SHAPE_NULL(input_shape, kernel_name_, "input");
  if (is_null_input_) {
    return KRET_OK;
  }
  for (size_t i = 0; i < input_shape.size(); i++) {
    input_size_ *= static_cast<size_t>(input_shape[i]);
    if (i > IntToSize(axis_)) {
      dims_after_axis_ *= static_cast<size_t>(input_shape[i]);
    }
  }

  return KRET_OK;
}

template <typename T>
bool UnpackFwdGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &workspace,
                                         const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  if (is_null_input_) {
    return true;
  }
  T *input = GetDeviceAddress<T>(inputs, 0);
  T **outputs_array = GetDeviceAddress<T *>(workspace, 0);
  for (size_t i = 0; i < outputs.size(); i++) {
    outputs_host_[i] = GetDeviceAddress<T>(outputs, i);
  }
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(outputs_array,  // NOLINT
                    outputs_host_.data(), sizeof(T *) * output_num_, cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr)),
    "Unpack opt cudaMemcpyAsync outputs failed");
  auto status = UnpackKernel(input_size_, output_num_, dims_after_axis_, outputs_array, input,
                             reinterpret_cast<cudaStream_t>(stream_ptr));
  CHECK_CUDA_STATUS(status, kernel_name_);
  return true;
}

std::vector<std::pair<KernelAttr, UnpackFwdGpuKernelMod::UnpackFunc>> UnpackFwdGpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt8)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt8),
   UnpackFwdGpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt16),
   UnpackFwdGpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt32),
   UnpackFwdGpuKernelMod::LaunchKernel<int>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt64),
   UnpackFwdGpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt8)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt8),
   UnpackFwdGpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeBool)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeBool),
   UnpackFwdGpuKernelMod::LaunchKernel<bool>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt16),
   UnpackFwdGpuKernelMod::LaunchKernel<uint16_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt32)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt32),
   UnpackFwdGpuKernelMod::LaunchKernel<uint32_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt64),
   UnpackFwdGpuKernelMod::LaunchKernel<uint64_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat16),
   UnpackFwdGpuKernelMod::LaunchKernel<half>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat32),
   UnpackFwdGpuKernelMod::LaunchKernel<float>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat64),
   UnpackFwdGpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeComplex64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeComplex64),
   UnpackFwdGpuKernelMod::LaunchKernel<Complex<float>>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeComplex128),
   UnpackFwdGpuKernelMod::LaunchKernel<Complex<double>>}};

std::vector<KernelAttr> UnpackFwdGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, UnpackFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Stack, UnpackFwdGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
