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

#include "plugin/device/gpu/kernel/arrays/argmaxandminwithvalue_gpu_kernel.h"
#include <utility>
#include "ops/op_utils.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
bool ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                                     const std::vector<KernelTensor *> &workspace,
                                                     const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  T *input = GetDeviceAddress<T>(inputs, 0);
  T *output = GetDeviceAddress<T>(outputs, 1);
  S *index = GetDeviceAddress<S>(outputs, 0);
  auto bound = static_cast<S>(bound_);
  auto status = CalGeneralReduction(small_, input, bound, outer_size_, inner_size_, index, output,
                                    reinterpret_cast<cudaStream_t>(stream_ptr));
  CHECK_CUDA_STATUS(status, kernel_name_);
  return true;
}
std::vector<std::pair<KernelAttr, ArgMaxAndMinWithValueGpuKernelMod::ArgMaxAndMinFunc>>
  ArgMaxAndMinWithValueGpuKernelMod::func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<int8_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<int64_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<uint8_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<int64_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<int16_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<int32_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<uint16_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt32),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<uint32_t, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<double, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<float, int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
     &ArgMaxAndMinWithValueGpuKernelMod::LaunchKernel<half, int32_t>}};

bool ArgMaxAndMinWithValueGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
  if (kernel_name_ != "ArgMaxWithValue" && kernel_name_ != "ArgMinWithValue") {
    MS_EXCEPTION(ArgumentError) << "The kernel must be either ArgMaxWithValue or ArgMinWithValue.";
  }

  // Check inputs and outputs size.
  if (inputs.size() != kInputNum) {
    MS_EXCEPTION(ArgumentError)
      << "For kernel mod[ArgMaxAndMinWithValueGpuKernelMod], the size of input should be 1, but got " << inputs.size();
  }
  if (outputs.size() != kOutputNum) {
    MS_EXCEPTION(ArgumentError)
      << "For kernel mod[ArgMaxAndMinWithValueGpuKernelMod], the size of output should be 2, but got "
      << outputs.size();
  }

  small_ = (kernel_name_ == "ArgMinWithValue") ? true : false;
  return true;
}
void ArgMaxAndMinWithValueGpuKernelMod::ResetResource() {
  kernel_name_ = "";
  axis_ = 0;
  input_size_ = 0;
  output_size_ = 0;
  bound_ = 0;
  outer_size_ = 0;
  inner_size_ = 0;
  output_size_list_.clear();
  workspace_size_list_.clear();
}

bool ArgMaxAndMinWithValueGpuKernelMod::InitSize(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(inputs[0]);
  auto shape = Convert2SizeTClipNeg(inputs[0]->GetShapeVector());
  MS_EXCEPTION_IF_NULL(outputs[0]);
  auto output_shape = Convert2SizeTClipNeg(outputs[0]->GetShapeVector());
  int64_t dims = SizeToLong(shape.size());
  axis_ = GetValue<int64_t>(primitive_->GetAttr("axis"));
  is_zero_dim_ = (dims == 0);

  if (is_zero_dim_) {
    if (axis_ != -1 && axis_ != 0) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the 'axis' must be in the range [-1, "
                               << "0], but got " << axis_;
    }
  } else {
    if (axis_ < -dims || axis_ >= dims) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the 'axis' must be in the range [-" << dims << ","
                               << dims << "), but got " << axis_;
    }
  }

  if (axis_ < 0) {
    axis_ += dims;
  }
  size_t input_element_num = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
  if (input_element_num == 0) {
    return true;
  }
  auto T_size = UnitSizeInBytes(inputs[0]->type_id());
  auto S_size = UnitSizeInBytes(outputs[0]->type_id());
  input_size_ = T_size;
  for (auto x : shape) {
    input_size_ *= x;
  }
  output_size_ = S_size;
  for (auto x : output_shape) {
    output_size_ *= x;
  }

  bound_ = is_zero_dim_ ? 1 : axis_;
  outer_size_ = 1;
  for (int64_t i = axis_ - 1; i >= 0; i--) {
    outer_size_ *= shape[i];
  }
  inner_size_ = 1;
  for (int64_t i = axis_ + 1; i < dims; i++) {
    inner_size_ *= shape[i];
  }

  output_size_list_.clear();
  output_size_list_.push_back(output_size_);
  output_size_list_.push_back(output_size_ / S_size * T_size);
  return true;
}

int ArgMaxAndMinWithValueGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                              const std::vector<KernelTensor *> &outputs) {
  auto input_shape = inputs.at(kIndex0)->GetShapeVector();
  if (CheckNullInput(input_shape)) {
    MS_EXCEPTION(ValueError) << kernel_name_ << " cannot deal with empty input. Please try other inputs.";
  }
  if (!InitSize(inputs, outputs)) {
    return KRET_RESIZE_FAILED;
  }
  return KRET_OK;
}

std::vector<KernelAttr> ArgMaxAndMinWithValueGpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list;
  if (support_list.empty()) {
    (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                         [](const std::pair<KernelAttr, ArgMaxAndMinFunc> &pair) { return pair.first; });
  }
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, ArgMaxWithValue, ArgMaxAndMinWithValueGpuKernelMod);
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, ArgMinWithValue, ArgMaxAndMinWithValueGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
