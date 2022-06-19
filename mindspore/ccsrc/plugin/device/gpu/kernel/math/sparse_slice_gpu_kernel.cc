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

#include "plugin/device/gpu/kernel/math/sparse_slice_gpu_kernel.h"

namespace mindspore {
namespace kernel {
bool SparseSliceGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs) {
  constexpr size_t inputs_num = 5;
  constexpr size_t outputs_num = 3;
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), inputs_num, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), outputs_num, kernel_name_);
  kernel_name_ = base_operator->GetPrim()->name();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << kernel_name_ << " does not support this kernel data type: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int SparseSliceGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs,
                                          const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  auto indices_shape = inputs.at(kIndex0)->GetShapeVector();
  auto indices_size = std::accumulate(indices_shape.begin(), indices_shape.end(), 1, std::multiplies<size_t>());
  unit_size_ = abstract::TypeIdSize(inputs.at(kIndex0)->GetDtype());
  input_size_list_.push_back(indices_size * unit_size_);
  input_nnz_ = indices_shape[0];
  num_dim_ = indices_shape[1];

  auto values_shape = inputs.at(kIndex1)->GetShapeVector();
  auto values_size = std::accumulate(values_shape.begin(), values_shape.end(), 1, std::multiplies<int64_t>());
  size_t unit_size_ = abstract::TypeIdSize(inputs.at(kIndex1)->GetDtype());
  input_size_list_.push_back(values_size * unit_size_);

  auto x_shape = inputs.at(kIndex2)->GetShapeVector();
  auto x_size = std::accumulate(x_shape.begin(), x_shape.end(), 1, std::multiplies<int64_t>());
  size_t unit_size_ = abstract::TypeIdSize(inputs.at(kIndex2)->GetDtype());
  input_size_list_.push_back(x_size * unit_size_);

  auto start_shape = inputs.at(kIndex3)->GetShapeVector();
  auto start_size = std::accumulate(start_shape.begin(), start_shape.end(), 1, std::multiplies<int64_t>());
  size_t unit_size_ = abstract::TypeIdSize(inputs.at(kIndex3)->GetDtype());
  input_size_list_.push_back(start_size * unit_size_);

  auto end_shape = inputs.at(kIndex4)->GetShapeVector();
  auto end_size = std::accumulate(end_shape.begin(), end_shape.end(), 1, std::multiplies<int64_t>());
  size_t unit_size_ = abstract::TypeIdSize(inputs.at(kIndex4)->GetDtype());
  input_size_list_.push_back(end_size * unit_size_);

  auto y_indices_shape = outputs.at(kIndex0)->GetShapeVector();
  auto y_indices_size = std::accumulate(y_indices_shape.begin(), y_indices_shape.end(), 1, std::multiplies<int64_t>());
  size_t unit_size_ = abstract::TypeIdSize(outputs.at(kIndex0)->GetDtype());
  output_size_list_.push_back(y_indices_size * unit_size_);

  auto y_values_shape = outputs.at(kIndex1)->GetShapeVector();
  auto y_values_size = std::accumulate(y_values_shape.begin(), y_values_shape.end(), 1, std::multiplies<int64_t>());
  size_t unit_size_ = abstract::TypeIdSize(outputs.at(kIndex1)->GetDtype());
  output_size_list_.push_back(y_values_size * unit_size_);

  auto out_shape = outputs.at(kIndex2)->GetShapeVector();
  auto out_size = std::accumulate(out_shape.begin(), out_shape.end(), 1, std::multiplies<int64_t>());
  size_t unit_size_ = abstract::TypeIdSize(outputs.at(kIndex2)->GetDtype());
  output_size_list_.push_back(out_size * unit_size_);

  return ret;
}

template <typename DataType, typename IndexType>
bool SparseSliceGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                 const std::vector<AddressPtr> &workspace,
                                                 const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  MS_EXCEPTION_IF_NULL(cuda_stream);
  auto indices_ptr = GetDeviceAddress<IndexType>(inputs, kIndex0);
  auto values_ptr = GetDeviceAddress<DataType>(inputs, kIndex1);
  auto x_ptr = GetDeviceAddress<IndexType>(inputs, kIndex2);
  auto start_ptr = GetDeviceAddress<IndexType>(inputs, kIndex3);
  auto size_ptr = GetDeviceAddress<IndexType>(inputs, kIndex4);
  auto y_indices_ptr = GetDeviceAddress<IndexType>(outputs, kIndex0);
  auto y_values_ptr = GetDeviceAddress<DataType>(outputs, kIndex1);
  auto out_shape_ptr = GetDeviceAddress<IndexType>(outputs, kIndex2);

  bool is_nullptr = (indices_ptr == nullptr) || (values_ptr == nullptr) || (x_ptr == nullptr) ||
                    (start_ptr == nullptr) || (size_ptr == nullptr) ||  (y_indices_ptr == nullptr) ||
                    (y_values_ptr == nullptr) || (out_shape_ptr == nullptr);
  if (is_nullptr) {
    return false;
  }

  SparseSlice(indices_ptr, values_ptr, x_ptr, start_ptr, size_ptr, y_indices_ptr, y_values_ptr,
                    out_shape_ptr, input_nnz_, num_dim_, device_id_, cuda_stream);
  return true;
}

std::vector<std::pair<KernelAttr, SparseSliceGpuKernelMod::SparseSliceLaunchFunc>>
  SparseSliceGpuKernelMod::func_list_ = {{
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<int64_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<int32_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<int16_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt8)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<int8_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<uint16_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUint8)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<uint8_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<float, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<half, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSliceGpuKernelMod::LaunchKernel<double, int64_t>},
  }};

std::vector<KernelAttr> SparseSliceGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, SparseSliceGpuKernelMod::SparseSliceLaunchFunc> &pair) {
      return pair.first;
    });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseSlice, SparseSliceGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
