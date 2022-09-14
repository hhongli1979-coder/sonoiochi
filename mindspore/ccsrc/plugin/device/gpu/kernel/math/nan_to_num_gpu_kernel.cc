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

#include "plugin/device/gpu/kernel/math/nan_to_num_gpu_kernel.h"
#include "mindspore/core/ops/nan_to_num.h"

namespace mindspore {
namespace kernel {
bool NanToNumGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  auto kernel_ptr = std::dynamic_pointer_cast<ops::NanToNum>(base_operator);
  if (!kernel_ptr) {
    MS_LOG(ERROR) << "cast NanToNum ops failed!";
    return false;
  }
  kernel_name_ = base_operator->name();
  nan_value_ = kernel_ptr->get_nan_value();
  posinf_value_ = kernel_ptr->get_posinf_value();
  neginf_value_ = kernel_ptr->get_neginf_value();

  size_t input_num = inputs.size();
  if (input_num != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 1, but got " << input_num;
  }
  size_t output_num = outputs.size();
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be 1, but got " << output_num;
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = kernel_attr_[index].second;

  type_id_size_ = abstract::TypeIdSize(inputs.at(kIndex0)->GetDtype());
  return true;
}

int NanToNumGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs,
                                 const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost); ret != KRET_OK) {
    return ret;
  }
  auto shape = inputs.at(kIndex0)->GetShapeVector();
  is_null_input_ = CHECK_SHAPE_NULL(shape, kernel_name_, "input");
  if (is_null_input_) {
    return KRET_OK;
  }
  input_size_ = type_id_size_ * SizeOf(shape);
  return KRET_OK;
}

bool NanToNumGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                  const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  cuda_stream_ = stream_ptr;
  return kernel_func_(this, inputs, outputs);
}

template <typename T>
bool NanToNumGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  if (is_null_input_) {
    return true;
  }
  T *input = GetDeviceAddress<T>(inputs, 0);
  T *output = GetDeviceAddress<T>(outputs, 0);

  CalNanToNum(input_size_ / sizeof(T), input, output, static_cast<T>(nan_value_), static_cast<T>(posinf_value_),
              static_cast<T>(neginf_value_), reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

std::vector<KernelAttr> NanToNumGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(kernel_attr_.begin(), kernel_attr_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, NanToNumOpFunc> &item) { return item.first; });
  return support_list;
}

std::vector<std::pair<KernelAttr, NanToNumGpuKernelMod::NanToNumOpFunc>> NanToNumGpuKernelMod::kernel_attr_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &NanToNumGpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &NanToNumGpuKernelMod::LaunchKernel<half>},
};

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, NanToNum, NanToNumGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
