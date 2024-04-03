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

#include "plugin/device/gpu/kernel/arrays/pack_gpu_kernel.h"
#include <algorithm>
#include "kernel/common_utils.h"
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/hal/device/gpu_common.h"

namespace mindspore {
namespace kernel {
template <typename T>
using Complex = mindspore::utils::Complex<T>;
bool PackFwdGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto output_num = outputs.size();
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs must be 1, but got " << output_num;
  }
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
  kernel_func_ = func_list_[index].second;
  return true;
}

int PackFwdGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }

  input_num_ = inputs.size() - 1;
  axis_ = inputs[input_num_]->GetValueWithCheck<int64_t>();
  if (axis_ < 0) {
    auto input_shape = inputs.at(kIndex0)->GetShapeVector();
    axis_ += (SizeToInt(input_shape.size()) + 1);
  }
  auto input_format = mindspore::FormatEnumToString(inputs[0]->format());
  std::string origin_data_format = kOpFormat_DEFAULT;
  if (primitive_->HasAttr(kAttrFormat)) {
    origin_data_format = GetValue<std::string>(primitive_->GetAttr(kAttrFormat));
  }
  axis_ = AxisTransform(origin_data_format, input_format, axis_);

  inputs_host_.resize(input_num_);
  dims_behind_axis_ = 1;
  for (size_t i = 0; i < input_num_; i++) {
    size_t input_size = 1;
    auto input_shape = inputs.at(i)->GetShapeVector();
    for (size_t j = 0; j < input_shape.size(); j++) {
      input_size *= static_cast<size_t>(input_shape[j]);
      if (i == 0 && j >= IntToSize(axis_)) {
        dims_behind_axis_ *= static_cast<size_t>(input_shape[j]);
      }
    }
  }
  workspace_size_list_.push_back(sizeof(int) * input_num_);
  auto output_shape = outputs.at(kIndex0)->GetShapeVector();
  output_size_ = 1;
  for (size_t i = 0; i < output_shape.size(); i++) {
    output_size_ *= static_cast<size_t>(output_shape[i]);
  }
  return KRET_OK;
}

template <typename T>
bool PackFwdGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &workspace,
                                       const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  T *output = GetDeviceAddress<T>(outputs, 0);
  T **inputs_array = GetDeviceAddress<T *>(workspace, 0);
  for (size_t i = 0; i < inputs.size(); i++) {
    inputs_host_[i] = GetDeviceAddress<T>(inputs, i);
  }
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(inputs_array,  // NOLINT
                    inputs_host_.data(), sizeof(T *) * input_num_, cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr)),
    "Stack opt cudaMemcpyAsync inputs failed");
  output_size_ = output_size_list_[0] / sizeof(T);
  auto status = PackKernel(output_size_, input_num_, dims_behind_axis_, inputs_array, output,
                           reinterpret_cast<cudaStream_t>(stream_ptr));
  CHECK_CUDA_STATUS(status, kernel_name_);
  return true;
}

std::vector<std::pair<KernelAttr, PackFwdGpuKernelMod::PackFunc>> PackFwdGpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt8)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt8),
   PackFwdGpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt16),
   PackFwdGpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt32),
   PackFwdGpuKernelMod::LaunchKernel<int>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt64),
   PackFwdGpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt8)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt8),
   PackFwdGpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeBool)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeBool),
   PackFwdGpuKernelMod::LaunchKernel<bool>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt16),
   PackFwdGpuKernelMod::LaunchKernel<uint16_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt32)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt32),
   PackFwdGpuKernelMod::LaunchKernel<uint32_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeUInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt64),
   PackFwdGpuKernelMod::LaunchKernel<uint64_t>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat16),
   PackFwdGpuKernelMod::LaunchKernel<half>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat32),
   PackFwdGpuKernelMod::LaunchKernel<float>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat64),
   PackFwdGpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeComplex64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeComplex64),
   PackFwdGpuKernelMod::LaunchKernel<Complex<float>>},
  {KernelAttr()
     .AddAllSameAttr(true, 1)
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeComplex128),
   PackFwdGpuKernelMod::LaunchKernel<Complex<double>>}};

std::vector<KernelAttr> PackFwdGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, PackFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Stack, PackFwdGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
