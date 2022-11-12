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

#include "plugin/device/gpu/kernel/sparse_grad/sparse_fill_empty_rows_grad_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"

namespace mindspore {
namespace kernel {
bool SparseFillEmptyRowsGradGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                               const std::vector<KernelTensorPtr> &inputs,
                                               const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr_ = std::dynamic_pointer_cast<ops::SparseFillEmptyRowsGrad>(base_operator);
  kernel_name_ = kernel_ptr_->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  if (inputs.size() != kInputsNum || outputs.size() != kOutputsNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input and output must be " << kInputsNum << " and " << kOutputsNum
                  << ", but got " << inputs.size() << " and " << outputs.size();
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_EXCEPTION(TypeError) << "For '" << kernel_ptr_->name()
                            << "', it does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int SparseFillEmptyRowsGradGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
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
  reverse_map_shape_ = std::vector<int64_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                            inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  int64_t reverse_map_dims = reverse_map_shape_.size();
  if (reverse_map_dims != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'reverse_index_map' must be 1-D, but got "
                  << reverse_map_dims << "-D.";
    return false;
  }
  std::vector<int64_t> grad_values_shape = std::vector<int64_t>(inputs.at(kIndex1)->GetDeviceShapeAdaptively().begin(),
                                                                inputs.at(kIndex1)->GetDeviceShapeAdaptively().end());
  int64_t grad_values_dims = grad_values_shape.size();
  if (grad_values_dims != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'grad_values' must be 1-D, but got "
                  << grad_values_dims << "-D.";
    return false;
  }
  reverse_map_shape_ = inputs[kIndex0]->GetShapeVector();
  reverse_map_num_ = reverse_map_shape_[0];
  grad_values_shapes_ = inputs[kIndex1]->GetShapeVector();
  grad_values_num_ = grad_values_shapes_[0];
  dvalues_shapes_ = outputs[kIndex0]->GetShapeVector();
  dvalues_num_ = dvalues_shapes_[0];
  if (dvalues_num_ == 0) {
    is_null_input_ = true;
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto output_dvalues_type = kernel_attr.GetOutputAttr(kIndex0).first;
  auto output_ddefault_value_type = kernel_attr.GetOutputAttr(kIndex1).first;
  auto reverse_map_type = kernel_attr.GetInputAttr(kIndex0).first;
  auto grad_values_type = kernel_attr.GetInputAttr(kIndex1).first;

  output_dvalues_size_ = dvalues_num_ * abstract::TypeIdSize(output_dvalues_type);
  output_ddefault_value_size_ = abstract::TypeIdSize(output_ddefault_value_type);
  reverse_map_size_ = reverse_map_num_ * abstract::TypeIdSize(reverse_map_type);
  grad_values_size_ = grad_values_num_ * abstract::TypeIdSize(grad_values_type);

  input_size_list_.push_back(reverse_map_size_);
  input_size_list_.push_back(grad_values_size_);
  output_size_list_.push_back(output_dvalues_size_);
  output_size_list_.push_back(output_ddefault_value_size_);
  return KRET_OK;
}

template <typename T>
bool SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                       const std::vector<AddressPtr> &workspace,
                                                       const std::vector<AddressPtr> &outputs, void *cuda_stream) {
  int64_t *reverse_index_map = GetDeviceAddress<int64_t>(inputs, 0);
  T *grad_values = GetDeviceAddress<T>(inputs, 1);
  T *d_values = GetDeviceAddress<T>(outputs, 0);
  T *d_default_value = GetDeviceAddress<T>(outputs, 1);
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemsetAsync(static_cast<void *>(d_default_value), 0, outputs[kIndex1]->size,
                                                    reinterpret_cast<cudaStream_t>(cuda_stream)),
                                    "SparseFillEmptyRowsGradGpuKernelMod cudaMemSet Failed");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemsetAsync(static_cast<void *>(d_values), 0, outputs[kIndex0]->size,
                                                    reinterpret_cast<cudaStream_t>(cuda_stream)),
                                    "SparseFillEmptyRowsGradGpuKernelMod cudaMemSet Failed");
  CalFillRowsGrad(reverse_map_num_, grad_values_num_, reverse_index_map, grad_values, d_values, d_default_value,
                  device_id_, reinterpret_cast<cudaStream_t>(cuda_stream));
  return true;
}

template <typename T>
using Complex = mindspore::utils::Complex<T>;
std::vector<std::pair<KernelAttr, SparseFillEmptyRowsGradGpuKernelMod::SparseFillEmptyRowsGradFunc>>
  SparseFillEmptyRowsGradGpuKernelMod::func_list_ = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt8)
       .AddOutputAttr(kNumberTypeInt8)
       .AddOutputAttr(kNumberTypeInt8),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<int8_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt16)
       .AddOutputAttr(kNumberTypeInt16)
       .AddOutputAttr(kNumberTypeInt16),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<int16_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt32),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<int>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt8)
       .AddOutputAttr(kNumberTypeUInt8)
       .AddOutputAttr(kNumberTypeUInt8),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<uint8_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt16)
       .AddOutputAttr(kNumberTypeUInt16)
       .AddOutputAttr(kNumberTypeUInt16),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<uint16_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeFloat16),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<half>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeFloat64),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeComplex64)
       .AddOutputAttr(kNumberTypeComplex64)
       .AddOutputAttr(kNumberTypeComplex64),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<Complex<float>>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeComplex128)
       .AddOutputAttr(kNumberTypeComplex128)
       .AddOutputAttr(kNumberTypeComplex128),
     &SparseFillEmptyRowsGradGpuKernelMod::LaunchKernel<Complex<double>>}};

std::vector<KernelAttr> SparseFillEmptyRowsGradGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseFillEmptyRowsGradFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseFillEmptyRowsGrad, SparseFillEmptyRowsGradGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
