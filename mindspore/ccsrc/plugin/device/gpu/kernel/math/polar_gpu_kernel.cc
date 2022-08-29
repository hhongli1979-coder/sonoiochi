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

#include "plugin/device/gpu/kernel/math/polar_gpu_kernel.h"
#include <complex>

namespace mindspore {
namespace kernel {
constexpr size_t kPolarInputNum = 2;
constexpr size_t kZero = 0;
constexpr size_t kOne = 1;
bool PolarGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                       const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr_ = std::dynamic_pointer_cast<ops::Polar>(base_operator);
  kernel_name_ = kernel_ptr_->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', valid gpu kernel does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  std::vector<int64_t> input_shape = std::vector<int64_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  input_elements_ = std::accumulate(input_shape.begin(), input_shape.end(), 1, std::multiplies<size_t>());
  matrix_row_ = input_shape[kZero];
  matrix_col_ = input_shape[kZero];
  unit_input_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  unit_output_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(kIndex0).first);
  unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  return true;
}

int PolarGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                              const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs,
                              const std::map<uint32_t, tensor::TensorPtr> &) {
  for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  ResetResource();
  /***
  std::vector<int64_t> output_shape = std::vector<int64_t>(outputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                                           outputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  size_t output_elements_ = std::accumulate(output_shape.begin(), output_shape.end(), 1, std::multiplies<int64_t>());
  if (output_elements_ == 0) {
    is_null_input_ = true;
  }

  size_t input_size = input_elements_ * input_elements_;
  size_t output_size = output_elements_ * output_elements_;
  input_size_list_.push_back(input_size);
  output_size_list_.push_back(output_size);
  ***/

  std::vector<int64_t> clo_shape = std::vector<int64_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                                        inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  std::vector<int64_t> row_shape = std::vector<int64_t>(inputs.at(kIndex1)->GetDeviceShapeAdaptively().begin(),
                                                        inputs.at(kIndex1)->GetDeviceShapeAdaptively().end());
  if (clo_shape.size() != 1 || row_shape.size() != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'x1' and 'x2' should be 1-D.";
    return KRET_RESIZE_FAILED;
  }
  input_elements_ = clo_shape[0] + row_shape[0];
  output_elements_ = clo_shape[0] * row_shape[0];
  matrix_row_ = clo_shape[0];
  matrix_col_ = row_shape[0];
  int64_t input_size = input_elements_ * unit_size_;
  int64_t output_size = output_elements_ * unit_size_;
  input_size_list_.push_back(input_size);
  output_size_list_.push_back(output_size);

  return KRET_OK;
}

template <typename T, typename S>
bool PolarGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                     const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs) {
  cout <<"222222222222";
  T *abs = GetDeviceAddress<T>(inputs, 0);
  T *angle = GetDeviceAddress<T>(inputs, 1);
  S *output = GetDeviceAddress<S>(outputs, 0);
  T *workspace = GetDeviceAddress<T>(workspace,0);
  CalPolar(input_elements_, abs, angle, matrix_row_, matrix_col_, output, device_id_,
                        reinterpret_cast<cudaStream_t>(cuda_stream_));
  }
  cout <<"222222222222";
  return True;
  
}

std::vector<std::pair<KernelAttr, PolarGpuKernelMod::Polarfunc>> PolarGpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeComplex64),
   &PolarGpuKernelMod::LaunchKernel<float, complex<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeComplex128),
   &PolarGpuKernelMod::LaunchKernel<double, complex<double>}};

std::vector<KernelAttr> PolarGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, Polarfunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Polar,PolarGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
