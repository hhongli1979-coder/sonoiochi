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

#include "plugin/device/gpu/kernel/math/cross_gpu_kernel.h"
namespace mindspore {
namespace kernel {
bool CrossGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::Cross>(base_operator);
  kernel_name_ = base_operator->GetPrim()->name();

  auto tensor_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(tensor_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_ptr;
    return false;
  }
  dim = kernel_ptr->get_dim();
  t_size_ = abstract::TypeIdSize(inputs[kIndex0]->GetDtype());
  kernel_func_ = func_list_[index].second;
  return true;
}

int CrossGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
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
  input_shape_x1 = std::vector<int64_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                        inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  input_shape_x2 = std::vector<int64_t>(inputs.at(kIndex1)->GetDeviceShapeAdaptively().begin(),
                                        inputs.at(kIndex1)->GetDeviceShapeAdaptively().end());
  input_elements_x1 = std::accumulate(input_shape_x1.begin(), input_shape_x1.end(), 1, std::multiplies<int64_t>());
  input_elements_x2 = std::accumulate(input_shape_x2.begin(), input_shape_x2.end(), 1, std::multiplies<int64_t>());
  size_t input_size_x1 = input_elements_x1 * t_size_;
  size_t input_size_x2 = input_elements_x2 * t_size_;

  for (size_t i = dim + 1; i < input_shape_x1.size(); ++i) {
    strides *= input_shape_x1[i];
  }

  const size_t input1_data_dim = input_shape_x1.size();
  const size_t n = input_shape_x1.size();
  std::vector<size_t> position_in_dims(input1_data_dim);
  std::vector<size_t> stride_(n);
  size_t stride_tmp = 1;
  for (int64_t i = static_cast<int64_t>(n - 1); i >= 0; i--) {
    stride_[LongToSize(i)] = stride_tmp;
    stride_tmp *= input_shape_x1[LongToSize(i)];
  }

  size_t index_in_curr_dim = 0;
  size_t input1_data_start = 0;
  for (int64_t i = 0; i < static_cast<int64_t>(input1_data_dim); i++) {
    if (i == static_cast<int64_t>(dim)) continue;
    position_in_dims[LongToSize(i)] = index_in_curr_dim % input_shape_x1[LongToSize(i)];
    input1_data_start += (index_in_curr_dim % input_shape_x1[LongToSize(i)]) * stride_[LongToSize(i)];
    index_in_curr_dim = index_in_curr_dim / input_shape_x1[LongToSize(i)];
  }
  size_t start = 0;
  size_t total = static_cast<size_t>(input_elements_x1);
  while (start < total) {
    start++;
    for (size_t i = 0; i < input1_data_dim; i++) {
      if (i == static_cast<size_t>(dim)) {
        continue;
      }
      position_in_dims[i]++;
      input1_data_start += stride_[i];
      if (static_cast<int64_t>(position_in_dims[i]) == input_shape_x1[i]) {
        input1_data_start -= position_in_dims[i] * stride_[i];
        position_in_dims[i] = 0;
      } else {
        break;
      }
    }
    offsets.push_back(static_cast<int64_t>(input1_data_start));
  }

  input_size_list_.push_back(input_size_x1);
  input_size_list_.push_back(input_size_x2);
  output_size_list_.push_back(input_size_x1);
  workspace_size_list_.push_back(offsets.size() * sizeof(int64_t));
  return KRET_OK;
}

void CrossGpuKernelMod::ResetResource() noexcept {
  strides = 1;
  offsets.clear();
  input_elements_x1 = 0;
  input_elements_x2 = 0;
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

template <typename T>
bool CrossGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  T *input_x1 = GetDeviceAddress<T>(inputs, kIndex0);
  T *input_x2 = GetDeviceAddress<T>(inputs, kIndex1);
  T *output = GetDeviceAddress<T>(outputs, kIndex0);
  auto offsets_ptr = GetDeviceAddress<int64_t>(workspace, kIndex0);
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(offsets_ptr, offsets.data(), offsets.size() * sizeof(int64_t), cudaMemcpyHostToDevice, cuda_stream),
    "cudaMemcpyAsync offsets variable failed.");
  CalCross(input_elements_x1, output, input_x1, input_x2, strides, offsets_ptr, device_id_, cuda_stream);
  return true;
}

std::vector<std::pair<KernelAttr, CrossGpuKernelMod::CrossFunc>> CrossGpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &CrossGpuKernelMod::LaunchKernel<double>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &CrossGpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &CrossGpuKernelMod::LaunchKernel<half>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
   &CrossGpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
   &CrossGpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   &CrossGpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &CrossGpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
   &CrossGpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
   &CrossGpuKernelMod::LaunchKernel<uint16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
   &CrossGpuKernelMod::LaunchKernel<uint32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
   &CrossGpuKernelMod::LaunchKernel<uint64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddInputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &CrossGpuKernelMod::LaunchKernel<Complex<float>>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &CrossGpuKernelMod::LaunchKernel<Complex<double>>},
};

std::vector<KernelAttr> CrossGpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, CrossFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Cross, CrossGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
